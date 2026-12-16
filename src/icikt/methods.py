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

from collections.abc import Sequence
import functools
import itertools
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from icikt import _defaults
from icikt import _execution
from icikt import _validation
from icikt import utility

try:
    import icikt.c_kendall_dis as _kendall
except ImportError as exc:
    msg = (
        "Could not load the icikt.c_kendall_dis extension. Reinstall icikt "
        "or rebuild it from the project root with 'python -m pip install -e .'."
    )
    raise ImportError(msg) from exc


_Real: TypeAlias = np.integer[Any] | np.floating[Any]
_Boolean: TypeAlias = bool | np.bool_
_Indices: TypeAlias = Sequence[int] | NDArray[np.integer[Any]]
_ColumnSelection: TypeAlias = (
    int | float | np.integer[Any] | np.floating[Any] | tuple[_Indices, _Indices]
)
_PairResult: TypeAlias = tuple[float, float, float]


def _sorted_ranks(
    values: NDArray[_Real],
    missing_count: int,
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Return a stable sort order and one-based dense ranks in that order.

    NumPy sorts NaNs last. Move them together to the front and give them
    one rank, preserving the order within every tie group.
    """
    order = np.argsort(values, kind="stable")
    if missing_count:
        order = np.roll(order, missing_count)
    ordered = values[order]
    starts = np.r_[True, ordered[1:] != ordered[:-1]]
    starts[1:missing_count] = False
    return order, starts.cumsum(dtype=np.intp)


def icikt(
    x: NDArray[_Real],
    y: NDArray[_Real],
    perspective: _validation.Perspective = _defaults.PERSPECTIVE,
) -> _PairResult:
    """Calculate Kendall's tau-b between two samples with aligned features.

    NaNs share a rank below all observed values, including zeros and
    infinities. Equal values share a rank. Both input vectors are unchanged.

    Args:
        x: One-dimensional vector of feature values for the first sample.
        y: Vector of the same length in the same feature order.
        perspective: ``"global"`` keeps features missing from both samples.
            ``"local"`` drops jointly missing features.

    Returns:
        A tuple of Kendall's tau-b, its two-sided p-value, and the upper
        bound on tau-b given the ties. All three are NaN if either sample
        has no observed values or has only one rank.

        For samples without ties, the test is exact when at most 33
        features remain or there is at most one concordant or at most
        one discordant pair. Otherwise it uses a normal approximation
        with a variance adjusted for ties.

    Raises:
        TypeError: If either sample is not a NumPy array with an integer
            or floating-point dtype.
        ValueError: If the perspective is invalid, either array is not
            one-dimensional, or the vectors have different lengths.
    """
    _validation.validate_perspective(perspective)
    _validation.validate_vectors(x, y)
    return _compare_vectors(x, y, perspective=perspective)


def _compare_vectors(
    x: NDArray[_Real],
    y: NDArray[_Real],
    *,
    perspective: _validation.Perspective,
) -> _PairResult:
    """Compare two validated samples using the requested perspective."""

    def count_rank_ties(
        ranks: NDArray[np.intp],
    ) -> tuple[np.int64, np.float64, np.float64]:
        """Return the tied pair count and two variance terms for dense ranks."""
        count = np.bincount(ranks).astype("int64", copy=False)
        count = count[count > 1]

        return (
            (count * (count - 1) // 2).sum(),
            (count * (count - 1.0) * (count - 2)).sum(),
            (count * (count - 1.0) * (2 * count + 5)).sum(),
        )

    def normal_test_result(z: np.float64) -> tuple[np.float64, float]:
        """Return the z-score and its two-sided normal p-value."""
        prob = 2 * stats.norm.sf(np.abs(z))

        if z.ndim == 0:
            z = z[()]

        return z, prob

    if perspective == "local":
        keep = ~(np.isnan(x) & np.isnan(y))
        x, y = x[keep], y[keep]

    size = x.size
    x_missing = np.count_nonzero(np.isnan(x))
    y_missing = np.count_nonzero(np.isnan(y))
    if size in (x_missing, y_missing):
        return np.nan, np.nan, np.nan

    order, y = _sorted_ranks(y, y_missing)
    order, x = _sorted_ranks(x[order], x_missing)
    y = y[order]

    discordant = _kendall.kendall_dis(x, y)

    group_boundaries = np.r_[True, (x[1:] != x[:-1]) | (y[1:] != y[:-1]), True]
    group_sizes = np.diff(np.nonzero(group_boundaries)[0]).astype(
        "int64", copy=False
    )

    joint_ties = (group_sizes * (group_sizes - 1) // 2).sum()
    x_ties, x_tied_triples, x_tie_term = count_rank_ties(x)
    y_ties, y_tied_triples, y_tie_term = count_rank_ties(y)

    total_pairs = (size * (size - 1)) // 2

    if total_pairs in (x_ties, y_ties):
        return np.nan, np.nan, np.nan

    score = total_pairs - x_ties - y_ties + joint_ties - 2 * discordant
    tau = score / np.sqrt((total_pairs - x_ties) * (total_pairs - y_ties))
    comparable_pairs = total_pairs - x_ties - y_ties + joint_ties
    tau_max = comparable_pairs / np.sqrt(
        (total_pairs - x_ties) * (total_pairs - y_ties)
    )

    tau = min(1.0, max(-1.0, tau))

    if (x_ties == 0 and y_ties == 0) and (
        size <= 33 or min(discordant, total_pairs - discordant) <= 1
    ):
        p_value = stats.kendalltau(x, y, method="exact").pvalue
    else:
        m = size * (size - 1.0)
        variance = (
            (m * (2 * size + 5) - x_tie_term - y_tie_term) / 18
            + (2 * x_ties * y_ties) / m
            + x_tied_triples * y_tied_triples / (9 * m * (size - 2))
        )
        z_score = score / np.sqrt(variance)
        _, p_value = normal_test_result(z_score)

    return tau, p_value, tau_max


def _column_pairs(
    size: int, selection: _ColumnSelection | None, include_diagonal: bool
) -> NDArray[np.integer[Any]]:
    """Return two rows of sample indices with one comparison per column."""
    if isinstance(selection, tuple):
        message = (
            "includeOnly must contain two one-dimensional index sequences "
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
                raise TypeError("includeOnly requires integer column indices")
            if np.any(indices >= size) or np.any(indices < -size):
                raise IndexError(
                    f"includeOnly index out of bounds for {size} columns"
                )
        return np.array((first, second), dtype=np.intp)

    if selection is not None:
        column = _validation.column_index(selection, size)
        pairs = np.full(
            (2, size if include_diagonal else size - 1), column, dtype=np.intp
        )
        pairs[0, :column] = np.arange(column)
        pairs[1, column : size - 1] = np.arange(column + 1, size)
        return pairs

    pairs = np.empty((2, size * (size - 1) // 2), dtype=np.intp)
    for index, pair in enumerate(itertools.combinations(range(size), 2)):
        pairs[:, index] = pair

    if include_diagonal:
        diagonal = np.tile(np.arange(size), (2, 1))
        pairs = np.concatenate((pairs, diagonal), axis=1)

    return pairs


def iciktArray(  # noqa: N802, PLR0917
    dataArray: NDArray[_Real],  # noqa: N803
    globalNA: _validation.Markers = _defaults.MISSING_MARKERS,  # noqa: N803
    perspective: _validation.Perspective = _defaults.PERSPECTIVE,
    scaleMax: _Boolean = _defaults.SCALE_MAX,  # noqa: N803
    diagGood: _Boolean = _defaults.RELATIVE_DIAGONAL,  # noqa: N803
    chunkSize: int = _defaults.CHUNK_SIZE,  # noqa: N803
    includeOnly: _ColumnSelection | None = None,  # noqa: N803
    nProcess: int | str = _defaults.WORKERS,  # noqa: N803
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Calculate pairwise correlations between columns of a sample matrix.

    In scripts, call this function under ``if __name__ == "__main__"``
    because it starts a process pool even with one worker.

    Args:
        dataArray: Integer or floating-point matrix of shape
            ``(n_features, n_samples)``. Each column holds one sample.
        globalNA: Iterable of integer or floating-point markers. Defaults
            to NaN, both signs of infinity, and zero. Pass an empty
            iterable to disable marker replacement.
        perspective: ``"global"`` uses the marker mask only for diagonal
            counts and passes the original values to each comparison.
            ``"local"`` converts marked values to NaN and drops features
            missing from both samples in each pair.
        scaleMax: Divide all correlations by the largest non-NaN maximum
            tau across the selected pairs. Changing the selection can
            change the scale.
        diagGood: Set the output diagonal to each sample's unmarked count
            divided by the largest such count. If false, include
            self-comparisons in the default selection.
        chunkSize: Positive integer number of sample pairs per worker task.
        includeOnly: A zero-based column index selects pairs involving
            that sample. Negative indices count from the end. A single
            index may also be a whole-valued float. A tuple of two
            equal-length sequences of integer indices selects pairs at
            corresponding positions. By default compare all sample pairs.
        nProcess: Positive worker count or ``"all"`` for all available CPUs.
            Integer strings are accepted. Unrecognized strings issue a
            warning and select one worker.

    Returns:
        Four symmetric matrices of shape ``(n_samples, n_samples)`` in input
        column order. The tuple contains the output correlations, raw
        tau-b values, two-sided p-values, and maximum tau values.
        Uncomputed entries start at zero. When scaling is disabled, the
        output and raw matrices share the same array, so diagonal updates
        affect both.

    Raises:
        ValueError: If the perspective is invalid, the input is not
            two-dimensional, a marker array is not one-dimensional,
            a worker count or chunk size is nonpositive, a scalar index
            is fractional or nonfinite, or the ``includeOnly`` tuple does
            not contain two one-dimensional sequences of equal length.
        TypeError: If the input is not a NumPy array with an integer or
            floating-point dtype, the selection has an unsupported type,
            paired indices contain noninteger values,
            ``globalNA`` is not an iterable of numeric scalars,
            ``scaleMax`` or ``diagGood`` is not a boolean, or the worker
            count or chunk size has an unsupported type.
        IndexError: If a column index falls outside the input columns.
    """
    _validation.validate_perspective(perspective)
    _validation.validate_matrix(dataArray)
    scale_max = _validation.boolean_option(scaleMax, name="scaleMax")
    relative_diagonal = _validation.boolean_option(diagGood, name="diagGood")
    chunk_size = _validation.positive_count(chunkSize, name="chunkSize")
    workers = _validation.worker_count(nProcess)
    size = dataArray.shape[1]
    pair_indices = _column_pairs(
        size, includeOnly, include_diagonal=not relative_diagonal
    )

    data = dataArray
    missing_mask = utility.missing_value_mask(data, globalNA)
    if perspective == "local" and missing_mask.any():
        if np.issubdtype(data.dtype, np.inexact):
            data = data.copy()
        else:
            observed = ~missing_mask
            _, ranks = np.unique(data[observed], return_inverse=True)
            data = np.empty(data.shape, dtype=float)
            data[observed] = ranks
        data[missing_mask] = np.nan

    correlations, p_values, tau_maxima = (
        np.zeros([size, size]),
        np.zeros([size, size]),
        np.zeros([size, size]),
    )

    pair_results = _execution.map_pairs(
        data,
        pair_indices.T,
        compare=functools.partial(_compare_vectors, perspective=perspective),
        workers=workers,
        chunk_size=chunk_size,
    )

    for (first, second), (tau, p_value, tau_max) in zip(
        pair_indices.T, pair_results, strict=True
    ):
        correlations[first, second] = correlations[second, first] = tau
        p_values[first, second] = p_values[second, first] = p_value
        tau_maxima[first, second] = tau_maxima[second, first] = tau_max

    if scale_max:
        scale = np.nanmax(tau_maxima)
        output = correlations / scale
    else:
        output = correlations

    if relative_diagonal:
        observed_counts = np.sum(~missing_mask, axis=0)
        np.fill_diagonal(output, observed_counts / max(observed_counts))

    return output, correlations, p_values, tau_maxima
