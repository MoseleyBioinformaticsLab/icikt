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
"""Compute Kendall's tau-b and its upper bound for pairs of samples."""

from __future__ import annotations

import functools
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _execution
from icikt import _kendall
from icikt import _missing
from icikt import _results
from icikt import _selection
from icikt import _validation

_Real: TypeAlias = np.integer[Any] | np.floating[Any]
_Boolean: TypeAlias = bool | np.bool_
_PairResult: TypeAlias = tuple[float, float, float]
_MatrixResult: TypeAlias = tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]


def ici_kt(
    x: NDArray[_Real],
    y: NDArray[_Real],
    *,
    perspective: _validation.Perspective = _defaults.PAIR_PERSPECTIVE,
    method: _validation.Method = _defaults.METHOD,
    alternative: _validation.Alternative = _defaults.ALTERNATIVE,
    continuity: _Boolean = _defaults.CONTINUITY,
) -> _PairResult:
    """Calculate Kendall's tau-b between two samples with aligned features.

    NaNs share a rank below all observed values, including zeros and
    infinities. Equal values share a rank. Both input vectors are unchanged.

    Args:
        x: One-dimensional vector of feature values for the first sample.
        y: Vector of the same length in the same feature order.
        perspective: ``"local"`` drops features missing from both samples.
            ``"global"`` keeps them. The default matches R's ``ici_kt()``.
        method: How to compute the p-value. ``"asymptotic"`` uses a normal
            approximation with a variance adjusted for ties, as R always does.
            ``"exact"`` uses the permutation distribution of the score.
            It requires samples without ties and becomes slow for large
            samples. ``"auto"`` uses the exact test for samples without
            ties when at most 33 features remain, at most one pair is
            concordant, or at most one is discordant. Otherwise it uses
            the asymptotic test. Two or more missing values in one sample
            count as ties.
        alternative: ``"two-sided"``, ``"less"`` for negative correlation,
            or ``"greater"`` for positive correlation. R spells the
            default ``"two.sided"``.
        continuity: Move the score one unit toward zero before the
            asymptotic test, as R does. This has no effect when ``"auto"``
            selects the exact test.

    Returns:
        A tuple of Kendall's tau-b, its p-value, and the upper bound on
        tau-b given the ties. All three are NaN if either sample has no
        observed values or has only one rank.

    Raises:
        TypeError: If either sample is not a NumPy array with an integer
            or floating-point dtype, or ``continuity`` is not a boolean.
        ValueError: If the perspective, method, or alternative is invalid,
            either array is not one-dimensional, or the vectors have
            different lengths. Also if ``method`` is ``"exact"`` and
            ``continuity`` is true or the remaining features have ties.
    """
    _validation.validate_choice(
        perspective, _validation.Perspective, name="perspective"
    )
    continuity = _validation.inference_options(method, alternative, continuity)
    _validation.validate_vectors(x, y)
    return _compare_vectors(
        x,
        y,
        perspective=perspective,
        method=method,
        alternative=alternative,
        continuity=continuity,
    )


def _compare_vectors(
    x: NDArray[_Real],
    y: NDArray[_Real],
    *,
    perspective: _validation.Perspective,
    method: _validation.Method,
    alternative: _validation.Alternative,
    continuity: bool,
) -> _PairResult:
    """Drop the features the perspective excludes, then compare the samples."""
    if perspective == "local":
        x, y = _missing.drop_jointly_missing(x, y)
    return _kendall.tau_b(
        x, y, method=method, alternative=alternative, continuity=continuity
    )


def ici_kendalltau(
    data_matrix: NDArray[_Real],
    *,
    global_na: _validation.Markers = _defaults.MISSING_MARKERS,
    perspective: _validation.Perspective = _defaults.MATRIX_PERSPECTIVE,
    scale_max: _Boolean = _defaults.SCALE_MAX,
    diag_good: _Boolean = _defaults.RELATIVE_DIAGONAL,
    include_only: _selection.ColumnSelection | None = None,
    method: _validation.Method = _defaults.METHOD,
    alternative: _validation.Alternative = _defaults.ALTERNATIVE,
    continuity: _Boolean = _defaults.CONTINUITY,
    workers: int | Literal["all"] = _defaults.WORKERS,
    chunk_size: int = _defaults.CHUNK_SIZE,
) -> _MatrixResult:
    """Calculate pairwise correlations between columns of a sample matrix.

    In scripts, call this function under ``if __name__ == "__main__"``
    because it starts a process pool even with one worker.

    Args:
        data_matrix: Integer or floating-point matrix of shape
            ``(n_features, n_samples)``. Each column holds one sample.
        global_na: Iterable of integer or floating-point markers. Defaults
            to NaN, both signs of infinity, and zero. Pass an empty
            iterable to disable marker replacement.
        perspective: ``"global"`` uses the marker mask only for diagonal
            counts and passes the original values to each comparison.
            ``"local"`` converts marked values to NaN and drops features
            missing from both samples in each pair. The default matches
            R's ``ici_kendalltau()``.
        scale_max: Divide all correlations by the largest non-NaN maximum
            tau across the selected pairs. Changing the selection can
            change the scale.
        diag_good: Set the output diagonal to each sample's unmarked count
            divided by the largest such count. If false, include
            self-comparisons in the default selection.
        include_only: A zero-based column index selects pairs involving
            that sample. Negative indices count from the end. A single
            index may also be a whole-valued float. A tuple of two
            equal-length sequences of integer indices selects pairs at
            corresponding positions. By default compare all sample pairs.
        method: How to compute each p-value, as in :func:`ici_kt`.
        alternative: Alternative hypothesis, as in :func:`ici_kt`.
        continuity: Continuity correction, as in :func:`ici_kt`.
        workers: Positive worker count or ``"all"`` for all available CPUs.
        chunk_size: Positive number of sample pairs per worker task.

    Returns:
        Four symmetric matrices of shape ``(n_samples, n_samples)`` in input
        column order. The tuple contains the output correlations, raw
        tau-b values, p-values, and maximum tau values.
        Uncomputed entries start at zero. When scaling is disabled, the
        output and raw matrices share the same array, so diagonal updates
        affect both.

    Raises:
        ValueError: If the perspective, method, or alternative is invalid,
            ``method`` is ``"exact"`` and ``continuity`` is true or a
            compared pair has ties, the input is not
            two-dimensional, a marker array is not one-dimensional,
            the worker count or chunk size is nonpositive or an
            unrecognized string, a scalar index is fractional or
            nonfinite, or the ``include_only`` tuple does not contain two
            one-dimensional sequences of equal length.
        TypeError: If the input is not a NumPy array with an integer or
            floating-point dtype, the selection has an unsupported type,
            paired indices contain noninteger values,
            ``global_na`` is not an iterable of numeric scalars,
            ``scale_max``, ``diag_good``, or ``continuity`` is not a
            boolean, or the worker
            count or chunk size has an unsupported type.
        IndexError: If a column index falls outside the input columns.
    """
    _validation.validate_choice(
        perspective, _validation.Perspective, name="perspective"
    )
    continuity = _validation.inference_options(method, alternative, continuity)
    _validation.validate_matrix(data_matrix)
    scale_max = _validation.boolean_option(scale_max, name="scale_max")
    relative_diagonal = _validation.boolean_option(diag_good, name="diag_good")
    workers = _validation.worker_count(workers, name="workers")
    chunk_size = _validation.positive_count(chunk_size, name="chunk_size")
    size = data_matrix.shape[1]
    pairs = _selection.column_pairs(
        size, include_only, include_diagonal=not relative_diagonal
    )

    missing_mask = _missing.missing_value_mask(data_matrix, global_na)
    data = (
        _missing.missing_as_nan(data_matrix, missing_mask)
        if perspective == "local"
        else data_matrix
    )
    pair_results = _execution.map_pairs(
        data,
        pairs.T,
        compare=functools.partial(
            _compare_vectors,
            perspective=perspective,
            method=method,
            alternative=alternative,
            continuity=continuity,
        ),
        workers=workers,
        chunk_size=chunk_size,
    )

    correlations, p_values, tau_maxima = _results.pair_matrices(
        size, pairs, pair_results
    )
    output = _results.output_correlations(
        correlations,
        tau_maxima,
        scale_max=scale_max,
        observed_counts=(
            np.sum(~missing_mask, axis=0) if relative_diagonal else None
        ),
    )
    return output, correlations, p_values, tau_maxima
