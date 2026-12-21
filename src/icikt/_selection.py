# A modified Clear BSD License
#
# Copyright (c) 2021, Praneeth S. Bhatt, Robert M. Flight, Hunter N.B. Moseley
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted (subject to the limitations in the disclaimer
# below) provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its contributors
#   may be used to endorse or promote products derived from this software
#   without specific prior written permission.
#
# * If the source code is used in a published work, then proper citation of the
#   source code must be included with the published work.
#
# NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
# THIS LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
# CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
# BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
# IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
#
"""Select the pairs of sample columns to compare."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence
import dataclasses
import functools
import itertools
from typing import Any, TypeAlias, TypeGuard

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _validation

Indices: TypeAlias = Sequence[int] | NDArray[np.integer[Any]]
ColumnSelection: TypeAlias = (
    int
    | float
    | np.integer[Any]
    | np.floating[Any]
    | Indices
    | tuple[Indices, Indices]
    | _validation.LabeledMatrix
)
LabelSelection: TypeAlias = (
    Hashable
    | Sequence[Hashable]
    | NDArray[Any]
    | tuple[Iterable[Hashable], Iterable[Hashable]]
    | _validation.LabeledMatrix
)


def _is_sample_sequence(
    selection: object,
) -> TypeGuard[Sequence[Any] | NDArray[Any]]:
    """Identify a sample sequence, reserving tuples for explicit pairs."""
    return isinstance(selection, (Sequence, np.ndarray)) and not isinstance(
        selection, (str, bytes, tuple)
    )


def _pair_columns(table: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
    """Read explicit pairs by row, regardless of the table's column names."""
    if table.ndim != 2 or table.shape[1] != 2:
        raise ValueError("include_only pair tables must have two columns")
    return table[:, 0], table[:, 1]


def label_positions(
    selection: LabelSelection, labels: tuple[Hashable, ...]
) -> int | list[int] | tuple[list[int], list[int]]:
    """Translate the sample labels in a selection to column positions.

    A tuple always holds two sequences of labels. Wrap a tuple label in a
    list to select all comparisons involving that sample.
    """
    positions = {label: index for index, label in enumerate(labels)}

    def position(label: Hashable) -> int:
        try:
            return positions[label]
        except KeyError as exc:
            raise KeyError(
                f"include_only label {label!r} is not a sample label"
            ) from exc
        except TypeError as exc:
            raise TypeError(
                f"include_only label {label!r} is not hashable"
            ) from exc

    if _is_sample_sequence(selection):
        return [position(label) for label in selection]
    if not isinstance(selection, tuple):
        return position(selection)
    if len(selection) != 2 or not all(
        isinstance(group, Iterable) and not isinstance(group, (str, bytes))
        for group in selection
    ):
        raise ValueError(
            "include_only must contain two sequences of sample labels"
        )
    first, second = (
        [position(label) for label in group] for group in selection
    )
    return first, second


@dataclasses.dataclass(frozen=True, slots=True)
class PairSelection:
    """Count selected pairs and iterate over them again without revalidation."""

    count: int
    batches: Callable[[int], Iterator[NDArray[np.intp]]]

    def repeated(self, size: int) -> NDArray[np.bool_]:
        """Identify samples used in multiple pairs, counting a diagonal once."""
        uses = np.zeros(size, dtype=np.intp)
        for first, second in self.batches(_defaults.PAIR_BATCH_SIZE):
            np.add.at(uses, first, 1)
            np.add.at(uses, second[first != second], 1)
        return uses > 1

    def labels(
        self,
        samples: tuple[Hashable, ...],
        axis: int,
        *,
        extra: tuple[Hashable, ...] = (),
    ) -> tuple[Hashable, ...]:
        """Translate one side of each pair and append any relative diagonal."""
        selected = (
            samples[i]
            for batch in self.batches(_defaults.PAIR_BATCH_SIZE)
            for i in batch[axis].tolist()
        )
        return tuple(itertools.chain(selected, extra))


def _fill_gap(
    target: NDArray[np.intp],
    first: int,
    remaining: range | NDArray[np.intp],
    offset: int,
) -> int:
    """Fill whole unselected rows together, or one partial row at a boundary."""
    width = len(remaining)
    row, skip = divmod(offset, width)
    rows = target.shape[1] // width
    if skip or not rows:
        count = min(target.shape[1], width - skip)
        target[0, :count] = first + row
        target[1, :count] = remaining[skip : skip + count]
        return count
    count = rows * width
    block = target[:, :count].reshape(2, rows, width)
    block[0] = np.arange(first + row, first + row + rows)[:, None]
    block[1] = remaining
    return count


def _sample_batches(
    size: int,
    columns: range | NDArray[np.intp],
    total: int,
    limit: int,
) -> Iterator[NDArray[np.intp]]:
    """Yield up to limit pairs in each two-row array, diagonals last.

    Each selected column follows a gap of zero or more unselected columns.
    Pair the gap with the remaining selections, then the selected column
    with every later column. A batch boundary can split either group.
    """
    index = first = offset = diagonal = 0
    for start in range(0, total, limit):
        length = min(limit, total - start)
        pairs = np.empty((2, length), dtype=np.intp)
        used = 0
        while used < length and index < len(columns):
            column = int(columns[index])
            width = len(columns) - index
            gap = (column - first) * width
            end = gap + size - column - 1
            if offset < gap:
                count = min(gap - offset, length - used)
                count = _fill_gap(
                    pairs[:, used : used + count],
                    first,
                    columns[index:],
                    offset,
                )
            else:
                count = min(end - offset, length - used)
                right = column + 1 + offset - gap
                pairs[0, used : used + count] = column
                pairs[1, used : used + count] = np.arange(right, right + count)
            used += count
            offset += count
            if offset == end:
                index += 1
                first = column + 1
                offset = 0
        if used < length:
            stop = diagonal + length - used
            pairs[:, used:] = columns[diagonal:stop]
            diagonal = stop
        yield pairs


def _index_array(values: object) -> NDArray[Any]:
    """Keep booleans and integers distinct in mixed Python sequences."""
    if isinstance(values, np.ndarray):
        return values
    return np.asarray(values, dtype=object)


def _explicit_pairs(
    size: int, selection: tuple[Any, ...], *, include_diagonal: bool
) -> NDArray[np.intp]:
    """Resolve indices before deduplicating pairs in full comparison order."""
    message = (
        "include_only must contain two one-dimensional sequences of equal "
        "length, or one sample paired with a nonempty sequence"
    )
    try:
        first, second = map(_index_array, selection)
    except ValueError as exc:
        raise ValueError(message) from exc
    if first.ndim != 1 or second.ndim != 1:
        raise ValueError(message)
    if first.size != second.size and min(first.size, second.size) != 1:
        raise ValueError(message)

    pairs = np.empty((2, max(first.size, second.size)), dtype=np.intp)
    for row, indices in enumerate((first, second)):
        if indices.dtype.kind in "iu":
            if np.any(indices >= size) or np.any(indices < -size):
                raise IndexError(
                    f"include_only index out of bounds for {size} columns"
                )
            pairs[row] = indices
        else:
            pairs[row] = [
                _validation.column_index(value, size, allow_float=False)
                for value in indices
            ]
    pairs[pairs < 0] += size
    pairs.sort(axis=0)
    diagonal = pairs[0] == pairs[1]
    if not include_diagonal and diagonal.any():
        raise ValueError(
            "include_only compares a sample with itself, but diag_good "
            "replaces self-comparisons with relative counts. Pass "
            "diag_good=False to compute them."
        )
    if pairs.shape[1] < 2:
        return pairs
    order = np.lexsort((pairs[1], pairs[0], diagonal))
    ordered = pairs[:, order]
    distinct = np.any(ordered[:, 1:] != ordered[:, :-1], axis=0)
    return ordered[:, np.r_[True, distinct]]


def select_pairs(
    size: int,
    selection: ColumnSelection | LabelSelection | None,
    *,
    include_diagonal: bool,
    labels: tuple[Hashable, ...] | None = None,
) -> PairSelection:
    """Validate the selection and count comparisons before allocating output.

    Resolve table rows and labels before interpreting the selection as
    explicit pairs or as samples to compare with every other column.
    """
    if isinstance(selection, _validation.LabeledMatrix):
        selection = _pair_columns(selection.to_numpy())
    elif isinstance(selection, np.ndarray) and selection.ndim != 1:
        selection = _pair_columns(selection)
    if labels is not None and selection is not None:
        selection = label_positions(selection, labels)
    if isinstance(selection, tuple):
        pairs = _explicit_pairs(
            size, selection, include_diagonal=include_diagonal
        )
        count = pairs.shape[1]

        def batches(limit: int) -> Iterator[NDArray[np.intp]]:
            for start in range(0, count, limit):
                yield pairs[:, start : start + limit]

        return PairSelection(count, batches)

    if selection is None:
        columns: range | NDArray[np.intp] = range(size)
    elif _is_sample_sequence(selection):
        selected = {
            _validation.column_index(value, size, allow_float=False)
            for value in selection
        }
        columns = np.array(sorted(selected), dtype=np.intp)
    else:
        columns = np.array(
            [_validation.column_index(selection, size)], dtype=np.intp
        )
    count = len(columns)
    total = count * (size - count) + count * (count - 1) // 2
    if include_diagonal:
        total += count
    return PairSelection(
        total, functools.partial(_sample_batches, size, columns, total)
    )
