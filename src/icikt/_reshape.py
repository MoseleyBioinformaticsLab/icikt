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
"""Convert between labeled correlation matrices and long tables."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
import itertools
import operator
from typing import Any, Protocol, TypeAlias

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _results
from icikt import _validation

_Labels: TypeAlias = tuple[Hashable, ...]
_Real: TypeAlias = np.integer[Any] | np.floating[Any]


class _NamedTable(Protocol):
    """Table supporting access to individual columns by name."""

    @property
    def columns(self) -> Iterable[Hashable]:
        """Column names in order."""
        ...

    def __getitem__(self, name: str, /) -> Any:
        """Return the named column."""
        ...


def _axis(labels: Iterable[Hashable]) -> _Labels:
    """Keep labels in first-appearance order without coercing mixed types."""
    ordered = tuple(dict.fromkeys(labels))
    for label in ordered:
        try:
            missing = label is None or bool(operator.ne(label, label))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Sample labels must have definite equality"
            ) from exc
        if missing:
            raise ValueError("Sample labels must not be missing")
    return ordered


def cor_matrix_to_long(
    matrix: (
        NDArray[_Real]
        | _validation.LabeledMatrix
        | _results.ICIKendallTauResult
        | _results.KendallTauResult
        | _results.CorrelationTestResult
        | _results.CorrelationMatrix
    ),
) -> _results.CorrelationTable:
    """Stack every cell of a correlation matrix in column order.

    Like R's ``cor_matrix_2_long_df()``, this includes both directions and
    the diagonal. A matrix result contributes its entire coefficient array,
    including zeros for skipped pairs. For selected comparisons only,
    pass ``return_matrix=False`` to the correlation function.

    Args:
        matrix: Two-dimensional numeric array, labeled table, or matrix
            result. Arrays use zero-based row and column positions.
            Tables use their index and columns. Without an index, a
            square table uses its column labels for both axes and a
            rectangular table uses zero-based row positions.

    Returns:
        A :class:`CorrelationTable` with one record per cell, including
        NaNs. The values are a separate float64 array.

    Raises:
        TypeError: If the matrix is nonnumeric or labels are unhashable.
        ValueError: If the input is not two-dimensional or either axis
            has missing, repeated, or incorrectly sized labels.
    """
    if isinstance(matrix, _results.ICIKendallTauResult):
        values = matrix.cor
        rows = columns = matrix.samples
    elif isinstance(matrix, _results.KendallTauResult):
        values = matrix.tau
        rows = columns = matrix.samples
    elif isinstance(matrix, _results.CorrelationTestResult):
        values = matrix.rho
        rows = columns = matrix.samples
    elif isinstance(matrix, _results.CorrelationMatrix):
        values = matrix.cor
        rows, columns = matrix.rows, matrix.columns
    else:
        values, labels = _validation.sample_matrix(matrix)
        height, width = values.shape
        columns = labels if labels is not None else tuple(range(width))
        default = columns if height == width else range(height)
        rows = tuple(getattr(matrix, "index", default))
    if values.shape != (len(rows), len(columns)):
        raise ValueError("Matrix shape must match the row and column labels")
    if _axis(rows) != rows or _axis(columns) != columns:
        raise ValueError("Matrix labels must be unique on each axis")
    return _results.CorrelationTable(
        rows=rows,
        columns=columns,
        s1=rows * len(columns),
        s2=tuple(label for label in columns for _ in rows),
        cor=values.astype(np.float64, copy=False).flatten(order="F"),
    )


def long_to_cor_matrix(
    table: (
        _results.CorrelationTable
        | _results.ICIKendallTauTable
        | _results.KendallTauTable
        | _results.CorrelationTestTable
        | Mapping[str, Any]
        | _NamedTable
    ),
    *,
    is_square: bool | np.bool_ = _defaults.IS_SQUARE,
) -> _results.CorrelationMatrix:
    """Reconstruct a correlation matrix from labeled pairs.

    Like R's ``long_df_2_cor_matrix()``, square output fills missing
    reverse pairs from the supplied triangle. Explicit entries always
    take precedence, even when the two directions differ or one is NaN.
    Missing cells without a reverse value remain NaN.

    Args:
        table: A long correlation result or a mapping or table with
            columns ``s1``, ``s2``, and ``cor``. Each ordered pair must
            appear at most once. Additional columns are ignored.
        is_square: By default use the same labels on both axes. A table
            from a correlation test keeps all samples in input order.
            Otherwise take labels in order of first appearance in ``s1``
            and then ``s2``. Pass False to keep the axes independent and
            leave missing cells unfilled, including reverse pairs.

    Returns:
        A :class:`CorrelationMatrix` with row labels, column labels, and
        a new two-dimensional float64 array.

    Raises:
        TypeError: If labels are unhashable, correlations are nonnumeric,
            or ``is_square`` is not a boolean.
        ValueError: If required columns are absent or repeated, lengths
            differ, labels are missing, or an ordered pair is repeated.
    """
    is_square = _validation.boolean_option(is_square, name="is_square")
    if isinstance(
        table, (_results.CorrelationTable, _results.ICIKendallTauTable)
    ):
        first, second, values = table.s1, table.s2, table.cor
    elif isinstance(table, _results.KendallTauTable):
        first, second, values = table.s1, table.s2, table.tau
    elif isinstance(table, _results.CorrelationTestTable):
        first, second, values = table.s1, table.s2, table.rho
    else:
        names = tuple(
            table
            if isinstance(table, Mapping)
            else getattr(table, "columns", ())
        )
        if any(names.count(name) != 1 for name in ("s1", "s2", "cor")):
            raise ValueError(
                "Expected one column each named 's1', 's2', and 'cor'"
            )
        if isinstance(table["s1"], (str, bytes)) or isinstance(
            table["s2"], (str, bytes)
        ):
            raise TypeError("s1 and s2 must be columns of labels")
        first, second = tuple(table["s1"]), tuple(table["s2"])
        values = np.asarray(table["cor"])
    if len(first) != len(second) or values.shape != (len(first),):
        raise ValueError("s1, s2, and cor must be columns of equal length")
    if values.dtype.kind not in "iuf":
        raise TypeError("cor must have an integer or floating-point dtype")

    if isinstance(table, _results.CorrelationTable):
        rows, columns = table.rows, table.columns
    elif is_square and isinstance(
        table,
        (
            _results.ICIKendallTauTable,
            _results.KendallTauTable,
            _results.CorrelationTestTable,
        ),
    ):
        rows = columns = table.samples
    else:
        rows, columns = _axis(first), _axis(second)
    if is_square:
        rows = columns = _axis(itertools.chain(rows, columns))
    row_index = {label: i for i, label in enumerate(rows)}
    column_index = (
        row_index
        if is_square
        else {label: i for i, label in enumerate(columns)}
    )
    i = np.fromiter(
        map(row_index.__getitem__, first), dtype=np.intp, count=len(first)
    )
    j = np.fromiter(
        map(column_index.__getitem__, second), dtype=np.intp, count=len(second)
    )
    shape = (len(rows), len(columns))
    supplied = np.zeros(shape, dtype=bool)
    supplied[i, j] = True
    if np.count_nonzero(supplied) != len(first):
        raise ValueError("Repeated ordered pair in s1 and s2")
    cor = np.full(shape, np.nan)
    if is_square:
        mirror = ~supplied[j, i]
        cor[j[mirror], i[mirror]] = values[mirror]
    cor[i, j] = values
    return _results.CorrelationMatrix(rows=rows, columns=columns, cor=cor)
