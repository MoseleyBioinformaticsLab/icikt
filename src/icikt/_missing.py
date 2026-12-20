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
"""Identify missing values and prepare samples for each perspective."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Final, Literal, overload, TypeAlias

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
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

_Real: TypeAlias = np.integer[Any] | np.floating[Any]

_EXACT_INTEGER_LIMIT: Final = 2**53


def missing_value_mask(
    data: NDArray[_Real],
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


def _completeness_batches(
    counter: _extension.MissingCounter,
    features: int,
    pairs: _selection.PairSelection,
) -> Iterable[
    tuple[
        NDArray[np.intp],
        NDArray[np.intp],
        NDArray[np.intp],
        NDArray[np.float64],
    ]
]:
    """Reuse one mask for all batches and release it after the last count."""
    for first, second in pairs.batches(_defaults.PAIR_BATCH_SIZE):
        counts = counter.count(first, second)
        fractions = (
            (features - counts) / features
            if features
            else np.full(counts.shape, np.nan)
        )
        yield first, second, counts, fractions


@overload
def pairwise_completeness(
    data_matrix: NDArray[_Real] | _validation.LabeledMatrix,
    *,
    global_na: _validation.Markers = ...,
    include_only: (
        _selection.ColumnSelection | _selection.LabelSelection | None
    ) = ...,
    return_matrix: Literal[True] = ...,
) -> _results.PairwiseCompletenessResult: ...


@overload
def pairwise_completeness(
    data_matrix: NDArray[_Real] | _validation.LabeledMatrix,
    *,
    global_na: _validation.Markers = ...,
    include_only: (
        _selection.ColumnSelection | _selection.LabelSelection | None
    ) = ...,
    return_matrix: Literal[False],
) -> _results.PairwiseCompletenessTable: ...


@overload
def pairwise_completeness(
    data_matrix: NDArray[_Real] | _validation.LabeledMatrix,
    *,
    global_na: _validation.Markers = ...,
    include_only: (
        _selection.ColumnSelection | _selection.LabelSelection | None
    ) = ...,
    return_matrix: bool | np.bool_,
) -> (
    _results.PairwiseCompletenessResult | _results.PairwiseCompletenessTable
): ...


def pairwise_completeness(
    data_matrix: NDArray[_Real] | _validation.LabeledMatrix,
    *,
    global_na: _validation.Markers = _defaults.MISSING_MARKERS,
    include_only: (
        _selection.ColumnSelection | _selection.LabelSelection | None
    ) = None,
    return_matrix: bool | np.bool_ = _defaults.RETURN_MATRIX,
) -> _results.PairwiseCompletenessResult | _results.PairwiseCompletenessTable:
    """Count missing features and measure completeness for pairs of samples.

    A feature counts as missing once if either or both samples match a
    missing marker. Completeness is the fraction of all features unmarked
    in both samples. A selected diagonal entry measures the fraction
    unmarked in that sample. No correlations are computed.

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
            and zero. Only marked entries count as missing. If NaN is
            omitted, NaNs count as observed here even though Kendall
            comparisons still treat them as missing.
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
    features, size = values.shape
    pairs = _selection.select_pairs(
        size, include_only, include_diagonal=True, labels=labels
    )
    batches = _completeness_batches(
        _extension.MissingCounter(
            missing_value_mask(values, global_na), pairs.count
        ),
        features,
        pairs,
    )
    samples = labels if labels is not None else tuple(range(size))
    if not return_matrix:
        if 0 < pairs.count <= _defaults.PAIR_BATCH_SIZE:
            (batch,) = batches
            first, second, missingness, completeness = batch
            s1 = tuple(samples[i] for i in first.tolist())
            s2 = tuple(samples[i] for i in second.tolist())
        else:
            missingness = np.empty(pairs.count, dtype=np.intp)
            completeness = np.empty(pairs.count)
            offset = 0
            for _, _, counts, fractions in batches:
                rows = slice(offset, offset + counts.size)
                missingness[rows] = counts
                completeness[rows] = fractions
                offset += counts.size
            s1 = pairs.labels(samples, 0)
            s2 = pairs.labels(samples, 1)
        return _results.PairwiseCompletenessTable(
            samples=samples,
            s1=s1,
            s2=s2,
            missingness=missingness,
            completeness=completeness,
            compared=np.ones(pairs.count, dtype=bool),
        )

    if pairs.count <= _defaults.PAIR_BATCH_SIZE:
        batches = tuple(batches)
    missingness = np.zeros((size, size), dtype=np.intp)
    completeness = np.zeros((size, size))
    compared = np.zeros((size, size), dtype=bool)
    for first, second, counts, fractions in batches:
        forward = first, second
        reverse = second, first
        missingness[forward] = missingness[reverse] = counts
        completeness[forward] = completeness[reverse] = fractions
        compared[forward] = compared[reverse] = True
    return _results.PairwiseCompletenessResult(
        samples=samples,
        missingness=missingness,
        completeness=completeness,
        compared=compared,
    )


def as_float64(data: NDArray[_Real]) -> NDArray[np.float64]:
    """Return float64 values that keep every distinction between values.

    Floating-point values of at most double precision and integers of
    magnitude at most ``2**53`` convert exactly. Larger integers and
    extended precision values become dense ranks instead, which keeps
    their order. NaN stays NaN. The input is unchanged and is returned
    itself if it already holds native float64 values.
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
    data: NDArray[_Real], missing_mask: NDArray[np.bool_]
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
