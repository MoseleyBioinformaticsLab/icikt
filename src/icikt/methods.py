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

from collections.abc import Iterable, Sequence
import functools
import itertools
import logging
import multiprocessing
from multiprocessing import shared_memory
import os
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy import stats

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
_Perspective: TypeAlias = Literal["global", "local"]
_Indices: TypeAlias = Sequence[int] | NDArray[np.integer[Any]]
_ColumnSelection: TypeAlias = int | float | tuple[_Indices, _Indices]
_PairResult: TypeAlias = tuple[float, float, float]

_shared_buffer: shared_memory.SharedMemory | None = None


def initialize_global_data(data: NDArray[_Real]) -> shared_memory.SharedMemory:
    """Copy a feature-by-sample matrix into shared memory for workers.

    Args:
        data: Numeric matrix with features in rows and samples in columns.

    Returns:
        The shared memory handle. The caller closes and unlinks the
        segment after all workers finish.
    """
    global _shared_buffer
    _shared_buffer = shared_memory.SharedMemory(create=True, size=data.nbytes)
    shared_data = np.ndarray(
        data.shape, dtype=data.dtype, buffer=_shared_buffer.buf
    )
    shared_data[:] = data[:]
    return _shared_buffer


def get_global_data(
    shmName: str, shape: tuple[int, ...], dtype: np.dtype[_Real]
) -> NDArray[_Real]:
    """View the shared sample matrix from a worker process.

    Args:
        shmName: Name of the segment to attach on the worker's first call.
        shape: Feature and sample counts, in that order.
        dtype: Data type used when copying the matrix into shared memory.

    Returns:
        A NumPy view backed by the worker's shared memory segment.
    """
    global _shared_buffer
    if _shared_buffer is None:
        _shared_buffer = shared_memory.SharedMemory(name=shmName)
    return np.ndarray(shape, dtype=dtype, buffer=_shared_buffer.buf)


def icikt_mp_wrapper(
    pairwiseIndices: NDArray[np.integer[Any]],
    perspective: _Perspective,
    shm: shared_memory.SharedMemory,
    shape: tuple[int, ...],
    dtype: np.dtype[_Real],
) -> _PairResult:
    """Compare two columns of the shared matrix in a worker process.

    Args:
        pairwiseIndices: Two zero-based sample indices.
        perspective: How to handle features missing from both samples.
        shm: Shared memory handle for the matrix.
        shape: Feature and sample counts, in that order.
        dtype: Data type of the shared matrix.

    Returns:
        The tau-b, two-sided p-value, and maximum tau from ``icikt``.
    """
    shared_data = get_global_data(shm.name, shape, dtype)
    return icikt(
        shared_data[:, pairwiseIndices[0]],
        shared_data[:, pairwiseIndices[1]],
        perspective,
    )


def icikt(
    x: NDArray[_Real], y: NDArray[_Real], perspective: _Perspective = "global"
) -> _PairResult:
    """Calculate Kendall's tau-b between two samples with aligned features.

    Before ranking, each remaining NaN takes its sample's minimum minus
    0.1. Zeros count as observed values. Equal values share a rank.

    Args:
        x: One-dimensional vector of feature values for the first sample.
        y: Vector of the same length in the same feature order.
        perspective: ``"global"`` keeps features missing from both samples
            and can overwrite NaNs and infinities in the input vectors.
            ``"local"`` drops jointly missing features and works on copies.

    Returns:
        A tuple of Kendall's tau-b, its two-sided p-value, and the upper
        bound on tau-b given the ties. All three are NaN if no features
        remain or either sample has only one rank.

        For samples without ties, the test is exact when at most 33
        features remain or there is at most one concordant or at most
        one discordant pair. Otherwise it uses a normal approximation
        with a variance adjusted for ties.

    Raises:
        ValueError: If either array is not one-dimensional or the vectors
            have different lengths.
    """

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

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError(
            "x and y must be one-dimensional arrays, "
            f"got shapes {x.shape} and {y.shape}"
        )
    if x.size != y.size:
        raise ValueError(
            f"x and y must have the same length, got {x.size} and {y.size}"
        )

    if perspective == "local":
        jointly_missing = np.logical_and(np.isnan(x), np.isnan(y))
        x = x[np.logical_not(jointly_missing)]
        y = y[np.logical_not(jointly_missing)]

    size = x.size
    if not size:
        return np.nan, np.nan, np.nan

    x_fill = np.nanmin(x) - 0.1
    y_fill = np.nanmin(y) - 0.1
    np.nan_to_num(x, copy=False, nan=x_fill)
    np.nan_to_num(y, copy=False, nan=y_fill)

    order = np.argsort(y)
    x, y = x[order], y[order]
    y = np.r_[True, y[1:] != y[:-1]].cumsum(dtype=np.intp)

    order = np.argsort(x, kind="mergesort")
    x, y = x[order], y[order]
    x = np.r_[True, x[1:] != x[:-1]].cumsum(dtype=np.intp)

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

    pairs = np.empty((2, size * (size - 1) // 2), dtype=np.intp)
    for index, pair in enumerate(itertools.combinations(range(size), 2)):
        pairs[:, index] = pair

    if include_diagonal:
        diagonal = np.tile(np.arange(size), (2, 1))
        pairs = np.concatenate((pairs, diagonal), axis=1)

    if type(selection) in (int, float):
        pairs = pairs[:, (pairs[0] == selection) | (pairs[1] == selection)]
    return pairs


def iciktArray(
    dataArray: NDArray[_Real],
    globalNA: Iterable[float] = [float("nan"), float("inf"), 0.0],
    perspective: _Perspective = "global",
    scaleMax: bool = True,
    diagGood: bool = True,
    chunkSize: int = 1,
    includeOnly: _ColumnSelection | None = None,
    nProcess: int | str = 1,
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
        dataArray: Numeric matrix of shape ``(n_features, n_samples)``.
            Each column holds the values of one sample.
        globalNA: Markers for missing values across all samples. Defaults
            to NaN, both signs of infinity, and zero.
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
        chunkSize: Number of sample pairs per worker task.
        includeOnly: A zero-based column index selects pairs involving
            that sample. A tuple of two equal-length sequences of integer
            indices selects pairs at corresponding positions. By default
            compare all sample pairs.
        nProcess: Worker count or ``"all"`` for all available CPUs.

    Returns:
        Four symmetric matrices of shape ``(n_samples, n_samples)`` in input
        column order. The tuple contains the output correlations, raw
        tau-b values, two-sided p-values, and maximum tau values.
        Uncomputed entries start at zero. When scaling is disabled, the
        output and raw matrices share the same array, so diagonal updates
        affect both.

    Raises:
        ValueError: If the ``includeOnly`` tuple does not contain exactly two
            one-dimensional sequences of equal length.
        TypeError: If the sequences contain noninteger indices.
        IndexError: If a paired index falls outside the input columns.
    """
    size = dataArray.shape[1]
    pair_indices = _column_pairs(
        size, includeOnly, include_diagonal=not diagGood
    )

    workers = nProcess
    if isinstance(workers, str):
        if workers == "all":
            workers = os.cpu_count()
        else:
            try:
                workers = int(workers)
            except ValueError:
                logging.warning(
                    "nProcess should have been an integer, or the string "
                    "'all', setting to 1 process."
                )
                workers = 1

    data = dataArray
    missing_mask = utility.setupMissingMatrix(data, globalNA)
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

    shm = initialize_global_data(data)
    try:
        compute_pair = functools.partial(
            icikt_mp_wrapper,
            perspective=perspective,
            shm=shm,
            shape=data.shape,
            dtype=data.dtype,
        )

        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            pair_results = pool.map(
                compute_pair,
                pair_indices.T,
                chunksize=chunkSize,
            )
    finally:
        shm.close()
        shm.unlink()

    for (first, second), (tau, p_value, tau_max) in zip(
        pair_indices.T, pair_results, strict=True
    ):
        correlations[first, second] = correlations[second, first] = tau
        p_values[first, second] = p_values[second, first] = p_value
        tau_maxima[first, second] = tau_maxima[second, first] = tau_max

    if scaleMax:
        scale = np.nanmax(tau_maxima)
        output = correlations / scale
    else:
        output = correlations

    if diagGood:
        observed_counts = np.sum(~missing_mask, axis=0)
        np.fill_diagonal(output, observed_counts / max(observed_counts))

    return output, correlations, p_values, tau_maxima
