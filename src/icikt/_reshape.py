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
"""Convert between labeled correlation matrices and long tables.

``cor_matrix_to_long()`` lists every cell of a matrix and
``long_to_cor_matrix()`` builds a matrix from labeled pairs. They correspond to
``cor_matrix_2_long_df()`` and ``long_df_2_cor_matrix()`` in the R package
ICIKendallTau. Both accept the results of the correlation functions and labeled
tables such as pandas data frames.

For one row per selected pair, pass ``return_matrix=False`` to the correlation
function. ICI Kendall also adds a row per sample for the relative diagonal
when ``diag_good=True``.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
import itertools
import operator
from typing import Any, Protocol, TypeAlias

import numpy as np

from icikt import _defaults
from icikt import _pairs
from icikt import _results
from icikt import _validation

_Labels: TypeAlias = tuple[Hashable, ...]


class _NamedTable(Protocol):
    """Table supporting access to individual columns by name."""

    @property
    def columns(self) -> Iterable[Hashable]:
        """Return the column names in order.

        Returns:
            One name per column.
        """
        ...

    def __getitem__(self, name: str, /) -> Any:
        """Return the named column.

        Args:
            name: Name of the column.

        Returns:
            The values of the column in row order.
        """
        ...


def _axis(labels: Iterable[Hashable]) -> _Labels:
    """Keep labels in first-appearance order without coercing mixed types.

    Args:
        labels: Sample labels, possibly repeated.

    Returns:
        The distinct labels.

    Raises:
        TypeError: If a label is not hashable.
        ValueError: If a label is missing or has no definite equality.
    """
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
        _validation.RealArray
        | _validation.LabeledMatrix
        | _results.ICIKendallTauResult
        | _results.KendallTauResult
        | _results.CorrelationTestResult
        | _results.CorrelationMatrix
    ),
) -> _results.CorrelationTable:
    """Stack every cell of a correlation matrix in column order.

    Read down each column before advancing to the next. For a square
    matrix this includes the diagonal and both directions of each pair.
    A result from :func:`ici_kendalltau` contributes ``cor`` with any
    scaling and relative diagonal applied. Results from :func:`kt_fast`
    and :func:`cor_fast` contribute ``tau`` and ``rho``, respectively.

    Zeros for skipped pairs are copied along with measured zeros. The
    table omits the ``compared`` mask. For one row per selected pair,
    request ``return_matrix=False`` from the correlation function. Use
    ``diag_good=False`` to omit the extra relative diagonal rows in ICI
    Kendall results.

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
    match matrix:
        case (
            _results.ICIKendallTauResult(cor=values)
            | _results.KendallTauResult(tau=values)
            | _results.CorrelationTestResult(rho=values)
        ):
            rows = columns = matrix.samples
        case _results.CorrelationMatrix(cor=values):
            rows, columns = matrix.rows, matrix.columns
        case _:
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
        s2=_pairs.repeat_labels(columns, len(rows)),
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
    is_square: _validation.Boolean = _defaults.IS_SQUARE,
) -> _results.CorrelationMatrix:
    """Reconstruct a correlation matrix from labeled pairs.

    Each row supplies the cell at row label ``s1`` and column label ``s2``.
    For square output, copy each value to the reverse cell only if that
    ordered pair is absent. An explicit NaN takes precedence over a
    reverse value. Cells with neither a supplied nor a mirrored value
    remain NaN, including skipped pairs and absent diagonal entries.

    Args:
        table: A long result from :func:`ici_kendalltau`, :func:`kt_fast`
            or :func:`cor_fast` supplies ``cor``, ``tau`` or ``rho``,
            respectively. Other tables and mappings must supply ``s1``,
            ``s2`` and ``cor`` columns. Each ordered pair may appear at
            most once. Extra columns are ignored.
        is_square: By default, use the same labels on both axes. Long
            results from correlation tests keep all input samples in
            input order, including those absent from the selected pairs.
            For other inputs, take distinct row labels followed by any
            new column labels. Pass False to keep the axes separate and
            disable mirroring.

            A :class:`CorrelationTable` supplies its original row and
            column labels, even for empty axes. Use False to restore
            a rectangular matrix or different axis orders. For inputs
            without stored axes, infer row and column order from first
            appearances in ``s1`` and ``s2``, respectively.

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
    axes = None
    match table:
        case _results.CorrelationTable(s1=first, s2=second, cor=values):
            axes = table.rows, table.columns
        case (
            _results.ICIKendallTauTable(cor=values)
            | _results.KendallTauTable(tau=values)
            | _results.CorrelationTestTable(rho=values)
        ):
            first, second = table.s1, table.s2
            if is_square:
                axes = table.samples, table.samples
        case _:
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

    rows, columns = axes if axes is not None else (_axis(first), _axis(second))
    if is_square:
        rows = columns = _axis(itertools.chain(rows, columns))
    row_index = {label: i for i, label in enumerate(rows)}
    column_index = (
        row_index
        if is_square
        else {label: i for i, label in enumerate(columns)}
    )
    cor = _pairs.labeled_matrix(
        tuple(first),
        tuple(second),
        np.require(values, dtype=np.float64, requirements="A"),
        row_index,
        column_index,
        is_square,
    )
    return _results.CorrelationMatrix(rows=rows, columns=columns, cor=cor)
