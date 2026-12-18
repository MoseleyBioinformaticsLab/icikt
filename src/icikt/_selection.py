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

from collections.abc import Hashable, Iterable, Sequence
from typing import Any, TypeAlias, TypeGuard

import numpy as np
from numpy.typing import NDArray

from icikt import _validation

Indices: TypeAlias = Sequence[int] | NDArray[np.integer[Any]]
ColumnSelection: TypeAlias = (
    int
    | float
    | np.integer[Any]
    | np.floating[Any]
    | Indices
    | tuple[Indices, Indices]
)
LabelSelection: TypeAlias = (
    Hashable
    | Sequence[Hashable]
    | NDArray[Any]
    | tuple[Iterable[Hashable], Iterable[Hashable]]
)


def _is_sample_sequence(
    selection: object,
) -> TypeGuard[Sequence[Any] | NDArray[Any]]:
    """Identify a sample sequence, reserving tuples for explicit pairs."""
    if isinstance(selection, np.ndarray):
        if selection.ndim != 1:
            raise ValueError(
                "include_only sample arrays must be one-dimensional"
            )
        return True
    return isinstance(selection, Sequence) and not isinstance(
        selection, (str, bytes, tuple)
    )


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


def _sample_pairs(
    size: int, columns: NDArray[np.intp], *, include_diagonal: bool
) -> NDArray[np.intp]:
    """Generate pairs involving sorted, distinct columns in all-pairs order.

    For each selected column, first pair the preceding unselected columns
    with all remaining selected columns. Then pair the selected column
    with every later column. This visits each requested pair once and
    skips pairs between unselected columns.
    """
    count = len(columns)
    total = count * (size - count) + count * (count - 1) // 2
    if include_diagonal:
        total += count
    pairs = np.empty((2, total), dtype=np.intp)
    first = start = 0
    for index, column in enumerate(columns):
        if first < column:
            remaining = columns[index:]
            stop = start + (column - first) * len(remaining)
            block = pairs[:, start:stop].reshape(
                2, column - first, len(remaining)
            )
            block[0] = np.arange(first, column)[:, None]
            block[1] = remaining
            start = stop
        first = column + 1
        stop = start + size - first
        pairs[0, start:stop] = column
        pairs[1, start:stop] = np.arange(first, size)
        start = stop
    if include_diagonal:
        pairs[:, start:] = columns
    return pairs


def column_pairs(
    size: int, selection: object, *, include_diagonal: bool
) -> NDArray[np.integer[Any]]:
    """Return two rows of sample indices with one comparison per column.

    Validate the selection, which callers may pass unchecked.
    """
    if isinstance(selection, tuple):
        message = (
            "include_only must contain two one-dimensional index sequences "
            "of equal length"
        )
        try:
            first, second = map(np.asarray, selection)
        except ValueError as exc:
            raise ValueError(message) from exc
        if first.ndim != 1 or first.shape != second.shape:
            raise ValueError(message)
        for indices in (first, second):
            if indices.size and not np.issubdtype(indices.dtype, np.integer):
                raise TypeError("include_only requires integer column indices")
            if np.any(indices >= size) or np.any(indices < -size):
                raise IndexError(
                    f"include_only index out of bounds for {size} columns"
                )
        pairs = np.array((first, second), dtype=np.intp)
        pairs[pairs < 0] += size
        if not include_diagonal and np.any(pairs[0] == pairs[1]):
            raise ValueError(
                "include_only compares a sample with itself, but diag_good "
                "replaces self-comparisons with relative counts. Pass "
                "diag_good=False to compute them."
            )
        return pairs

    if selection is None:
        columns = np.arange(size, dtype=np.intp)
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
    return _sample_pairs(size, columns, include_diagonal=include_diagonal)
