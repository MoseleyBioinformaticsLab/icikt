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
"""Identify missing values and measure completeness for pairs of samples.

``missing_value_mask()`` finds the entries that match the ``global_na`` markers.
``missing_as_nan()`` and ``as_float64()`` then convert a matrix for the Kendall
comparisons without merging or reordering distinct values. The analysis modules
share these functions so that a marker means the same in each of them.

The public ``pairwise_completeness()`` counts the features missing in either
sample of each selected pair. The ``_masking`` extension does the counting.
"""

from __future__ import annotations

from typing import Final, Literal, overload

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _logging
from icikt import _results
from icikt import _selection
from icikt import _validation

try:
    import icikt._masking as _extension
except ImportError as exc:
    msg = (
        "Could not load the icikt._masking extension. Reinstall icikt "
        "or rebuild it from the project root with 'python -m pip install -e .'."
    )
    raise ImportError(msg) from exc

_EXACT_INTEGER_LIMIT: Final = 2**53


def missing_value_mask(
    data: _validation.RealArray,
    markers: _validation.Markers = _defaults.MISSING_MARKERS,
    *,
    include_nan: bool = False,
) -> NDArray[np.bool_]:
    """Mark entries that match any missing-value marker.

    Compare integer data in integer precision so a floating-point marker
    cannot round adjacent observations to the same value.

    Args:
        data: Matrix with features in rows and samples in columns.
        markers: Markers to match across all samples. NaN matches NaNs,
            either infinity matches both signs, and finite values match
            by equality.
        include_nan: Always mark NaNs, even when omitted from ``markers``,
            for censoring and rank ordering.

    Returns:
        A boolean mask with the same shape as ``data``. True marks
        a missing value. The input matrix is unchanged.

    Raises:
        TypeError: If the markers are not an iterable of numeric scalars.
        ValueError: If a marker array is not one-dimensional.
    """
    if markers is _defaults.MISSING_MARKERS:
        return _extension.default_mask(data)

    return _extension.custom_mask(
        data, _validation.missing_markers(markers), include_nan
    )


@overload
def pairwise_completeness(
    data_matrix: _validation.RealArray | _validation.LabeledMatrix,
    *,
    global_na: _validation.Markers = ...,
    include_only: (
        _selection.ColumnSelection | _selection.LabelSelection | None
    ) = ...,
    return_matrix: Literal[True] = ...,
) -> _results.PairwiseCompletenessResult: ...


@overload
def pairwise_completeness(
    data_matrix: _validation.RealArray | _validation.LabeledMatrix,
    *,
    global_na: _validation.Markers = ...,
    include_only: (
        _selection.ColumnSelection | _selection.LabelSelection | None
    ) = ...,
    return_matrix: Literal[False],
) -> _results.PairwiseCompletenessTable: ...


@overload
def pairwise_completeness(
    data_matrix: _validation.RealArray | _validation.LabeledMatrix,
    *,
    global_na: _validation.Markers = ...,
    include_only: (
        _selection.ColumnSelection | _selection.LabelSelection | None
    ) = ...,
    return_matrix: _validation.Boolean,
) -> (
    _results.PairwiseCompletenessResult | _results.PairwiseCompletenessTable
): ...


def pairwise_completeness(
    data_matrix: _validation.RealArray | _validation.LabeledMatrix,
    *,
    global_na: _validation.Markers = _defaults.MISSING_MARKERS,
    include_only: (
        _selection.ColumnSelection | _selection.LabelSelection | None
    ) = None,
    return_matrix: _validation.Boolean = _defaults.RETURN_MATRIX,
) -> _results.PairwiseCompletenessResult | _results.PairwiseCompletenessTable:
    """Count missing features and measure completeness for pairs of samples.

    For each selected pair, count each feature once if its value in
    either or both samples matches a marker. Completeness is the number
    of features unmarked in both samples divided by the total number of
    features. On the diagonal this is the fraction unmarked in one
    sample. With no features the count is zero and the fraction is NaN.

    With the default markers, completeness agrees with the global
    perspective of :func:`ici_kendalltau` wherever tau is defined. The
    local perspective drops jointly missing features from the denominator.
    This function also gives a fraction for constant or entirely missing
    samples, even when tau is undefined.

    Args:
        data_matrix: Two-dimensional integer or floating-point NumPy array
            or labeled table, with features in rows and samples in columns.
            A table must have unique column labels. The input is unchanged.
        global_na: Missing markers, by default NaN, both signs of infinity,
            and zero. Either infinity marks both signs. Only marked entries
            count as missing. If NaN is omitted, NaNs count as observed
            here even though ICI Kendall comparisons still treat them
            as missing. An empty iterable leaves every entry unmarked.
        include_only: Select samples or explicit pairs as in
            :func:`ici_kendalltau` with ``diag_good=False``. By default,
            compare every pair including each sample with itself.
        return_matrix: Return square matrices by default. Pass False
            for one row per selected pair, with self-comparisons last.

    Returns:
        Sample labels, missing counts, completeness fractions, and the
        pairs that were compared, as a :class:`PairwiseCompletenessResult`
        or :class:`PairwiseCompletenessTable`.

    Raises:
        TypeError: If the data, markers, or selection have unsupported types
            or ``return_matrix`` is not a boolean.
        ValueError: If the input, markers, or selection have invalid shapes,
            or the input table repeats a sample label.
        IndexError: If a selected column index is out of bounds.
        KeyError: If a selected label is absent from the table.
    """
    values, labels = _validation.sample_matrix(data_matrix)
    return_matrix = _validation.boolean_option(
        return_matrix, name="return_matrix"
    )
    size = values.shape[1]
    pairs = _selection.select_pairs(
        size, include_only, include_diagonal=True, labels=labels
    )
    _logging.log_message("Processing missing values for pairwise completeness")
    counter = _extension.MissingCounter(
        missing_value_mask(values, global_na), pairs.count
    )
    samples = labels if labels is not None else tuple(range(size))
    limit = _defaults.PAIR_BATCH_SIZE
    batches = _logging.comparison_batches(pairs, "pairwise completeness")
    if not return_matrix or (counter.direct and pairs.count <= limit):
        counts = np.empty(pairs.count, dtype=np.intp)
        fractions = np.empty(pairs.count)
        offset = 0
        batch = None
        for batch in batches:
            rows = slice(offset, offset + batch.shape[1])
            counter.store(*batch, counts[rows], fractions[rows])
            offset += batch.shape[1]
        counter = None

    if not return_matrix:
        if pairs.count > limit:
            batch = None
        s1, s2 = pairs.labels(samples, batch=batch)
        return _results.PairwiseCompletenessTable(
            samples=samples,
            s1=s1,
            s2=s2,
            missingness=counts,
            completeness=fractions,
            compared=np.ones(pairs.count, dtype=bool),
        )

    missingness = np.zeros((size, size), dtype=np.intp)
    completeness = np.zeros((size, size))
    compared = np.zeros((size, size), dtype=bool)
    if counter is not None:
        for first, second in batches:
            counter.store(first, second, missingness, completeness, compared)
    elif batch is not None:
        first, second = batch
        missingness[first, second] = missingness[second, first] = counts
        completeness[first, second] = completeness[second, first] = fractions
        compared[first, second] = compared[second, first] = True
    return _results.PairwiseCompletenessResult(
        samples=samples,
        missingness=missingness,
        completeness=completeness,
        compared=compared,
    )


def as_float64(data: _validation.RealArray) -> NDArray[np.float64]:
    """Convert to float64 while preserving order and ties for Kendall tests.

    Convert directly for float16, float32, float64 and integer arrays
    whose values all have magnitude at most ``2**53``. For wider floats
    or an integer array outside that range, replace all non-NaN values
    with zero-based dense ranks across the entire array. This preserves
    comparisons but can change the spacing of values. NaN stays NaN.

    Args:
        data: Integer or floating-point array of any shape. It is unchanged.

    Returns:
        A float64 array of the same shape. This is ``data`` itself if it already
        holds native float64 values.
    """
    kind = data.dtype.kind
    if kind == "f" and data.dtype.itemsize <= 8:
        return data.astype(np.float64, copy=False)
    if kind in "iu" and (
        not data.size
        or max(-int(data.min()), int(data.max())) <= _EXACT_INTEGER_LIMIT
    ):
        return data.astype(np.float64)
    observed = ~np.isnan(data)
    converted = np.full(data.shape, np.nan)
    converted[observed] = np.unique(data[observed], return_inverse=True)[1]
    return converted


def missing_as_nan(
    data: _validation.RealArray, missing_mask: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """Return float64 values with NaN wherever the mask is true.

    Values convert as in :func:`as_float64`, so the order of observed
    values within each sample is preserved.

    Args:
        data: Matrix with features in rows and samples in columns.
        missing_mask: Boolean mask with the same shape. True marks a
            missing value.

    Returns:
        A float64 matrix with NaN wherever the mask is true. This is
        ``data`` itself if it holds native float64 values and no entry is
        masked. The input matrix is unchanged.
    """
    converted = as_float64(data)
    if missing_mask.any():
        if converted is data:
            converted = data.copy()
        converted[missing_mask] = np.nan
    return converted
