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
"""Select the pairs of sample columns to compare.

``select_pairs()`` turns the ``include_only`` argument of the analysis functions
into a ``PairSelection``. Users can name single samples, lists of samples or
explicit pairs, by position for arrays and by label for tables.

A ``PairSelection`` stores explicit pairs after removing duplicates. For a
sample selection it generates pairs in batches on demand. It also draws
random pairs for timing estimates, counts how often each sample is used,
and labels the rows of long tables. The ``_pairs`` extension generates the
indices.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, Sequence
import dataclasses
from typing import Any, TypeAlias, TypeGuard

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _validation

try:
    import icikt._pairs as _extension
except ImportError as exc:
    msg = (
        "Could not load the icikt._pairs extension. Reinstall icikt "
        "or rebuild it from the project root with 'python -m pip install -e .'."
    )
    raise ImportError(msg) from exc

store_ici = _extension.store_ici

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
    """Identify a sample sequence, reserving tuples for explicit pairs.

    Args:
        selection: Value passed as ``include_only``.

    Returns:
        True for a NumPy array or a sequence other than text and tuples.
    """
    return isinstance(selection, (Sequence, np.ndarray)) and not isinstance(
        selection, (str, bytes, tuple)
    )


def _pair_columns(table: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
    """Read explicit pairs by row, regardless of the table's column names.

    Args:
        table: Array with one pair of samples per row.

    Returns:
        Two arrays containing the first and second columns, respectively.

    Raises:
        ValueError: If the array does not have two dimensions and two columns.
    """
    if table.ndim != 2 or table.shape[1] != 2:
        raise ValueError("include_only pair tables must have two columns")
    return table[:, 0], table[:, 1]


def label_positions(
    selection: LabelSelection, labels: tuple[Hashable, ...]
) -> int | list[int] | tuple[list[int], list[int]]:
    """Translate the sample labels in a selection to column positions.

    A tuple always holds two sequences of labels. Wrap a tuple label in a
    list to select all comparisons involving that sample.

    Args:
        selection: One label, a sequence of labels, or a tuple of two sequences
            with the first and second labels of explicit pairs.
        labels: Sample labels in column order.

    Returns:
        The column positions in the same structure as the selection.

    Raises:
        KeyError: If a label is not a sample label.
        TypeError: If a label is not hashable.
        ValueError: If a tuple does not hold two sequences of labels.
    """
    positions = {label: index for index, label in enumerate(labels)}

    def position(label: Hashable) -> int:
        """Find the column position of one label.

        Args:
            label: Label from the selection.

        Returns:
            The zero-based column position.

        Raises:
            KeyError: If the label is not a sample label.
            TypeError: If the label is not hashable.
        """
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
    """Count selected pairs and iterate over them again without revalidation.

    Attributes:
        count: Number of selected pairs.
        size: Number of samples.
        include_diagonal: Whether samples can be compared with themselves.
        columns: Sorted positions of the samples to compare with every other
            sample. None for all samples or explicit pairs.
        explicit: Two-row array of explicit pairs, or None.
    """

    count: int
    size: int
    include_diagonal: bool
    columns: NDArray[np.intp] | None = None
    explicit: NDArray[np.intp] | None = None

    def batches(self, limit: int) -> Iterator[NDArray[np.intp]]:
        """Iterate independently over the selection with diagonals last.

        Args:
            limit: Maximum number of pairs per batch.

        Returns:
            An iterator over two-row index arrays with one pair per column.
            Pairs of distinct samples have the smaller index first and
            are sorted by first index, then second. Self-comparisons
            follow in sample order.
        """
        if self.explicit is None:
            return _extension.sample_batches(
                self.size, self.columns, self.count, limit
            )
        pairs = self.explicit
        return (
            pairs[:, start : start + limit]
            for start in range(0, self.count, limit)
        )

    def sample(self, limit: int) -> NDArray[np.intp]:
        """Draw distinct pairs reproducibly without enumerating the triangle.

        For explicit pairs, draw column positions from the stored array.
        For a sample selection, temporarily order the selected samples
        first. Each selected sample contributes a pair with every later
        sample and optionally itself. Cumulative counts locate the sampled
        pairs in O(size) space. Return indices in the original numbering.

        Args:
            limit: Maximum number of pairs to draw.

        Returns:
            A two-row index array with one pair per column. If no more than
            ``limit`` pairs are selected, it contains all of them.
        """
        if self.count <= limit:
            return next(self.batches(limit), np.empty((2, 0), dtype=np.intp))
        offsets = np.random.default_rng(0).choice(
            self.count, limit, replace=False
        )
        if self.explicit is not None:
            return self.explicit[:, offsets]

        count = self.size if self.columns is None else len(self.columns)
        width = self.size if self.include_diagonal else self.size - 1
        ends = np.cumsum(np.arange(width, width - count, -1, dtype=np.int64))
        rows = np.searchsorted(ends, offsets, side="right")
        pairs = np.array(
            [rows, self.size - (ends[rows] - offsets)], dtype=np.intp
        )
        if self.columns is not None:
            remaining = np.ones(self.size, dtype=bool)
            remaining[self.columns] = False
            order = np.concatenate((self.columns, np.flatnonzero(remaining)))
            pairs = order[pairs]
            pairs.sort(axis=0)
        return pairs

    def repeated(self) -> NDArray[np.bool_] | None:
        """Identify columns to cache, using None for exhaustive comparisons.

        Returns:
            A boolean vector marking the samples used in more than one pair, or
            None if every sample is compared with every other.
        """
        width = self.size + 1 if self.include_diagonal else self.size - 1
        return self.uses() > 1 if self.count < self.size * width // 2 else None

    def uses(self) -> NDArray[np.intp]:
        """Count each sample's selected pairs, including its diagonal once.

        For a sample selection, each listed sample pairs with every other
        sample. An unlisted sample pairs only with listed ones. Only an
        explicit pair selection requires scanning the pairs.

        Returns:
            The number of selected pairs for each sample.
        """
        if self.explicit is None:
            selected = self.size if self.include_diagonal else self.size - 1
            if self.columns is None:
                return np.full(self.size, selected, dtype=np.intp)
            uses = np.full(self.size, self.columns.size, dtype=np.intp)
            uses[self.columns] = selected
            return uses

        return _extension.pair_uses(self.size, self.explicit)

    def labels(
        self,
        samples: tuple[Hashable, ...],
        *,
        batch: NDArray[np.intp] | None = None,
        relative_diagonal: bool = False,
    ) -> tuple[tuple[Hashable, ...], tuple[Hashable, ...]]:
        """Translate both endpoints, reusing a complete batch if available.

        Args:
            samples: Sample labels in column order.
            batch: Two-row index array that already contains every selected
                pair, or None to generate the pairs.
            relative_diagonal: Whether to append each sample paired with itself
                for the relative counts of an ICI Kendall table.

        Returns:
            The labels of the first and of the second sample in each row.
        """
        return _extension.pair_labels(
            samples,
            self.count,
            _defaults.PAIR_BATCH_SIZE,
            self.columns,
            self.explicit if batch is None else batch,
            relative_diagonal,
        )


def _index_array(values: object) -> NDArray[Any]:
    """Keep booleans and integers distinct in mixed Python sequences.

    Args:
        values: One side of the explicit pairs.

    Returns:
        The input array itself, or an object array for other sequences.
    """
    if isinstance(values, np.ndarray):
        return values
    return np.asarray(values, dtype=object)


def _explicit_pairs(
    size: int, selection: tuple[Any, ...], *, include_diagonal: bool
) -> NDArray[np.intp]:
    """Resolve indices before deduplicating pairs in full comparison order.

    Args:
        size: Number of samples.
        selection: Tuple with the first and second indices of the pairs.
        include_diagonal: Whether samples can be compared with themselves.

    Returns:
        A two-row array with each unordered pair once and the smaller index
        first. Self-comparisons come last.

    Raises:
        TypeError: If an index is not an integer.
        ValueError: If the two sides cannot be paired, or a self-comparison is
            not allowed.
        IndexError: If an index is out of bounds.
    """
    message = (
        "include_only must contain two one-dimensional sequences of equal "
        "length, or one sample paired with a nonempty sequence"
    )
    try:
        first, second = map(_index_array, selection)
        pairs = _extension.explicit_pairs(size, first, second, include_diagonal)
    except ValueError as exc:
        raise ValueError(message) from exc
    if pairs is None:
        raise ValueError(
            "include_only compares a sample with itself, but diag_good "
            "replaces self-comparisons with relative counts. Pass "
            "diag_good=False to compute them."
        )
    return pairs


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

    Args:
        size: Number of samples.
        selection: Samples or explicit pairs to compare, or None for every pair.
        include_diagonal: Whether to include self-comparisons.
        labels: Sample labels in column order if the selection uses labels, or
            None if it uses positions.

    Returns:
        The selected pairs, each counted once.

    Raises:
        TypeError: If the selection or one of its labels has an unsupported
            type.
        ValueError: If the selection has an invalid shape, a scalar index is not
            a whole number, or a self-comparison is not allowed.
        IndexError: If an index is out of bounds.
        KeyError: If a label is not a sample label.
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
        return PairSelection(
            pairs.shape[1], size, include_diagonal, explicit=pairs
        )

    if selection is None:
        columns = None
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
    count = size if columns is None else len(columns)
    total = count * (size - count) + count * (count - 1) // 2
    if include_diagonal:
        total += count
    return PairSelection(total, size, include_diagonal, columns=columns)
