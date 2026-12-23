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
"""Compute information-content-informed Kendall correlations.

``ici_kt()`` compares two samples and ``ici_kendalltau()`` compares selected
pairs of columns in a matrix. Both rank missing values below every observed
value and report Kendall's tau-b, its p-value, its upper bound given the ties,
and the completeness of each pair.

``ici_kendalltau()`` coordinates the other modules. ``_validation`` checks the
options, ``_selection`` resolves the pairs, ``_missing`` replaces markers with
NaN, ``_execution`` runs the comparisons from ``_kendall``, and ``_results``
scales and labels the statistics. With ``check_timing=True`` it times a few
pairs instead and estimates the full run.
"""

from __future__ import annotations

from collections.abc import Callable
import functools
from time import perf_counter
from typing import Literal, overload, TypeAlias

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _execution
from icikt import _kendall
from icikt import _logging
from icikt import _missing
from icikt import _results
from icikt import _selection
from icikt import _validation

_Statistics: TypeAlias = tuple[float, float, float, float]
_Batch: TypeAlias = Callable[[NDArray[np.intp]], list[_Statistics]]


def ici_kt(
    x: _validation.RealArray | _validation.LabeledVector,
    y: _validation.RealArray | _validation.LabeledVector,
    *,
    perspective: _validation.Perspective = _defaults.PAIR_PERSPECTIVE,
    method: _validation.Method = _defaults.METHOD,
    alternative: _validation.Alternative = _defaults.ALTERNATIVE,
    continuity: _validation.Boolean = _defaults.CONTINUITY,
    diagnostics: _validation.Boolean = _defaults.DIAGNOSTICS,
) -> _results.ICIKtResult:
    """Calculate Kendall's tau-b between two samples with aligned features.

    Only NaN counts as missing. Within each sample, retained NaNs tie
    below all observed values, including zeros and both infinities.
    Equal observations share a rank. Both input vectors are unchanged.

    Args:
        x: Feature values for the first sample as a one-dimensional NumPy
            array or a labeled vector such as a pandas Series.
        y: Values of the same length in the same feature order. If both
            samples are labeled, their feature labels must be identical.
        perspective: ``"local"`` (default) drops features missing in both
            samples. ``"global"`` keeps them. Both retain features missing
            in just one sample.
        method: How to compute the p-value after filtering. ``"asymptotic"``
            uses a normal approximation with a tie-adjusted variance.
            ``"exact"`` uses the permutation distribution of the score.
            It requires no ties in either retained sample. Two retained
            NaNs in one sample form a tie.

            For untied samples, ``"auto"`` uses the exact test when there
            are at most 33 retained features, at most one concordant
            feature pair, or at most one discordant feature pair. In all
            other defined comparisons it uses the asymptotic test.

            For ``n`` retained features, the exact calculation takes
            ``O(n**3)`` time and ``O(n**2)`` memory in the worst case.
            Strong positive or negative correlations require less work.
        alternative: ``"two-sided"``, ``"less"`` for negative correlation,
            or ``"greater"`` for positive correlation. R spells the
            default ``"two.sided"``.
        continuity: For the asymptotic p-value, move the score (concordant
            minus discordant feature pairs) one unit toward zero if
            nonzero. This leaves tau-b unchanged. The correction is
            ignored when ``"auto"`` selects the exact test.
        diagnostics: Include an :class:`ICIKtDiagnostics` object in
            ``result.diagnostics`` with feature and pair counts, scores,
            variance, and the method used for the p-value.

    Returns:
        An :class:`ICIKtResult` with tau-b, its p-value, its upper bound
        given the ties, and the fraction of retained features observed
        in both samples. All four are NaN if either sample has fewer
        than two distinct ranks after filtering.

    Raises:
        TypeError: If either sample does not hold integer or floating-point
            values, or ``continuity`` or ``diagnostics`` is not a boolean.
        ValueError: If the perspective, method, or alternative is invalid,
            either sample is not one-dimensional, the samples have
            different lengths, or their feature labels differ. Also if
            ``method="exact"`` is combined with ``continuity=True`` or
            encounters ties in a comparison with defined tau-b.
        OverflowError: If more than 3,037,000,500 features remain.
    """
    _validation.validate_choice(
        perspective, _validation.Perspective, name="perspective"
    )
    continuity = _validation.inference_options(method, alternative, continuity)
    diagnostics = _validation.boolean_option(diagnostics, name="diagnostics")
    x_values, y_values = _validation.sample_vectors(x, y)
    (tau, pvalue, tau_max, completeness), details = _kendall.tau_b(
        _missing.as_float64(x_values),
        _missing.as_float64(y_values),
        perspective=perspective,
        method=method,
        alternative=alternative,
        continuity=continuity,
        diagnostics=diagnostics,
    )
    return _results.ICIKtResult(
        tau=tau,
        pvalue=pvalue,
        tau_max=tau_max,
        completeness=completeness,
        diagnostics=details,
    )


def _compare_columns(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    *,
    perspective: _validation.Perspective,
    method: _validation.Method,
    alternative: _validation.Alternative,
    continuity: bool,
) -> _Statistics:
    """Return the four statistics needed for the result matrices.

    Args:
        x: Float64 values of the first sample, with NaN for missing values.
        y: Values of the second sample in the same feature order.
        perspective: ``"local"`` drops jointly missing features and ``"global"``
            keeps them.
        method: Method for the p-value, as in :func:`ici_kt`.
        alternative: Alternative hypothesis, as in :func:`ici_kt`.
        continuity: Whether to correct the asymptotic score for continuity.

    Returns:
        Tau-b, its p-value, its upper bound and the completeness fraction.

    Raises:
        ValueError: If an exact test encounters ties with defined tau-b.
    """
    statistics, _ = _kendall.tau_b(
        x,
        y,
        perspective=perspective,
        method=method,
        alternative=alternative,
        continuity=continuity,
        diagnostics=False,
    )
    return statistics


def _ranked_comparison(
    data: NDArray[np.float64],
    cache_bytes: int | None,
    *,
    repeated: NDArray[np.bool_] | None,
    preload: NDArray[np.intp] | None = None,
    perspective: _validation.Perspective,
    method: _validation.Method,
    alternative: _validation.Alternative,
    continuity: bool,
) -> _Batch:
    """Reuse repeated rankings, bounding rank storage in each worker.

    Each ranking retains two native index vectors. Serial calls keep all
    reusable rankings. Workers limit the number of cached rankings based
    on the size of these vectors, evicting the least recently used first.
    When no ranking fits, distinct samples use direct pair counting and
    self-comparisons use a temporary ranking.

    Args:
        data: Float64 matrix with one sample per column and NaN for missing
            values.
        cache_bytes: Memory for cached rankings, or None for no limit.
        repeated: Boolean vector marking samples in more than one pair, or None
            if the selection is exhaustive.
        preload: Samples to rank immediately, so that timing calls can measure
            the ranking separately.
        perspective: ``"local"`` drops jointly missing features and ``"global"``
            keeps them.
        method: Method for the p-value, as in :func:`ici_kt`.
        alternative: Alternative hypothesis, as in :func:`ici_kt`.
        continuity: Whether to correct the asymptotic score for continuity.

    Returns:
        A function that takes one pair of sample indices per row and returns the
        four statistics of each pair in order.
    """
    columns = data.T
    capacity = None
    if cache_bytes is not None:
        rank_bytes = 2 * data.shape[0] * np.dtype(np.intp).itemsize
        capacity = cache_bytes // max(1, rank_bytes)

    def rank(i: int) -> _kendall.KendallRanks:
        """Rank one sample.

        Args:
            i: Column index of the sample.

        Returns:
            The ranking, with missing values below every observed value.
        """
        return _kendall.KendallRanks(columns[i], allow_missing=True)

    samples = None
    cached = functools.lru_cache(maxsize=capacity)(rank)
    if preload is not None:
        for index in preload:
            cached(int(index))
    elif repeated is None and cache_bytes is None:
        samples = tuple(rank(i) for i in range(len(columns)))
    elif capacity == 0:
        repeated = np.zeros(len(columns), dtype=bool)

    def lookup(i: int) -> _kendall.KendallRanks:
        """Get a ranking, caching it only if other pairs need it.

        Args:
            i: Column index of the sample.

        Returns:
            The cached or newly computed ranking.
        """
        if repeated is None or repeated[i]:
            return cached(i)
        return rank(i)

    def direct(i: int, j: int) -> _Statistics:
        """Compare two samples without storing their rankings.

        Args:
            i: Column index of the first sample.
            j: Column index of the second sample.

        Returns:
            Tau-b, its p-value, its upper bound and the completeness fraction.

        Raises:
            ValueError: If an exact test encounters ties with defined tau-b.
        """
        return _compare_columns(
            *columns[[i, j]],
            perspective=perspective,
            method=method,
            alternative=alternative,
            continuity=continuity,
        )

    return functools.partial(
        _kendall.ici_batch,
        samples=samples,
        rank=lookup,
        repeated=repeated,
        direct=direct,
        method=method,
        alternative=alternative,
        continuity=continuity,
        local=perspective == "local",
    )


def _estimate_timing(
    values: _validation.RealArray,
    pairs: _selection.PairSelection,
    *,
    global_na: _validation.Markers,
    workers: int | Literal["all"],
    chunk_size: int | Literal["auto"],
    compare: functools.partial[_Statistics],
    prepare: functools.partial[_Batch] | None,
) -> _results.ICIKendallTauTiming:
    """Measure reusable ranks once and scale comparison work separately.

    Args:
        values: Input matrix with one sample per column.
        pairs: Pairs selected for the full run.
        global_na: Missing-value markers.
        workers: Maximum worker count, or ``"all"``.
        chunk_size: Maximum number of pairs per task, or ``"auto"``.
        compare: Function that compares two columns, used without a factory.
        prepare: Factory for a batch function that reuses rankings, or None.

    Returns:
        The measured time of the sampled pairs and the estimated times of a full
        run. All times are zero if no pairs are selected.

    Raises:
        TypeError: If the markers are not an iterable of numeric scalars.
        ValueError: If a marker array is not one-dimensional or the exact test
            is requested for a sampled pair with ties and defined tau-b.
    """
    sample = pairs.sample(_defaults.TIMING_PAIRS)
    _logging.log_message(
        f"Timing ICI Kendall correlations ({sample.shape[1]} of {pairs.count})"
    )
    columns = np.unique(sample)
    sample = np.searchsorted(columns, sample)
    subset = values[:, columns]
    mask = _missing.missing_value_mask(subset, global_na)
    data = _missing.missing_as_nan(subset, mask)
    count = pairs.count
    workers, chunk_size = _execution.pool_size(count, workers, chunk_size)
    if not count:
        return _results.ICIKendallTauTiming(
            sampled_pairs=0,
            total_pairs=0,
            workers=0,
            sample_seconds=0.0,
            serial_seconds=0.0,
            parallel_seconds=0.0,
        )

    tested = sample.shape[1]
    rank_seconds = 0.0
    rank_factor = 1.0
    if prepare is None:
        start = perf_counter()
        for indices in sample.T:
            compare(*data[:, indices].T)
    else:
        repeated = pairs.repeated()
        preload = None
        if repeated is None:
            rank_factor = pairs.size / len(columns)
        else:
            reusable = np.count_nonzero(repeated)
            repeated = repeated[columns]
            preload = np.flatnonzero(repeated)
            if preload.size:
                rank_factor = reusable / preload.size
        start = perf_counter()
        compute = prepare(data, None, repeated=repeated, preload=preload)
        ready = perf_counter()
        rank_seconds = ready - start
        start = ready
        compute(sample.T)
    comparison_seconds = perf_counter() - start
    serial = rank_seconds * rank_factor + comparison_seconds * (count / tested)

    def longest_task_load(size: int) -> int:
        """Count pairs on the busiest worker for equal-cost comparisons.

        Args:
            size: Number of pairs in the batch.

        Returns:
            The largest number of pairs that one worker compares.
        """
        rounds, tail = divmod(size, workers * chunk_size)
        return rounds * chunk_size + min(chunk_size, tail)

    batches, tail = divmod(count, _defaults.PAIR_BATCH_SIZE)
    load = batches * longest_task_load(_defaults.PAIR_BATCH_SIZE)
    load += longest_task_load(tail)
    return _results.ICIKendallTauTiming(
        sampled_pairs=tested,
        total_pairs=count,
        workers=workers,
        sample_seconds=rank_seconds + comparison_seconds,
        serial_seconds=serial,
        parallel_seconds=serial * (load / count),
    )


@overload
def ici_kendalltau(
    data_matrix: _validation.RealArray | _validation.LabeledMatrix,
    *,
    global_na: _validation.Markers = ...,
    perspective: _validation.Perspective = ...,
    scale_max: _validation.Boolean = ...,
    diag_good: _validation.Boolean = ...,
    include_only: (
        _selection.ColumnSelection | _selection.LabelSelection | None
    ) = ...,
    method: _validation.Method = ...,
    alternative: _validation.Alternative = ...,
    continuity: _validation.Boolean = ...,
    workers: int | Literal["all"] = ...,
    chunk_size: int | Literal["auto"] = ...,
    check_timing: Literal[False] = ...,
    return_matrix: Literal[True] = ...,
) -> _results.ICIKendallTauResult: ...


@overload
def ici_kendalltau(
    data_matrix: _validation.RealArray | _validation.LabeledMatrix,
    *,
    global_na: _validation.Markers = ...,
    perspective: _validation.Perspective = ...,
    scale_max: _validation.Boolean = ...,
    diag_good: _validation.Boolean = ...,
    include_only: (
        _selection.ColumnSelection | _selection.LabelSelection | None
    ) = ...,
    method: _validation.Method = ...,
    alternative: _validation.Alternative = ...,
    continuity: _validation.Boolean = ...,
    workers: int | Literal["all"] = ...,
    chunk_size: int | Literal["auto"] = ...,
    check_timing: Literal[False] = ...,
    return_matrix: Literal[False],
) -> _results.ICIKendallTauTable: ...


@overload
def ici_kendalltau(
    data_matrix: _validation.RealArray | _validation.LabeledMatrix,
    *,
    global_na: _validation.Markers = ...,
    perspective: _validation.Perspective = ...,
    scale_max: _validation.Boolean = ...,
    diag_good: _validation.Boolean = ...,
    include_only: (
        _selection.ColumnSelection | _selection.LabelSelection | None
    ) = ...,
    method: _validation.Method = ...,
    alternative: _validation.Alternative = ...,
    continuity: _validation.Boolean = ...,
    workers: int | Literal["all"] = ...,
    chunk_size: int | Literal["auto"] = ...,
    check_timing: Literal[False] = ...,
    return_matrix: _validation.Boolean,
) -> _results.ICIKendallTauResult | _results.ICIKendallTauTable: ...


@overload
def ici_kendalltau(
    data_matrix: _validation.RealArray | _validation.LabeledMatrix,
    *,
    global_na: _validation.Markers = ...,
    perspective: _validation.Perspective = ...,
    scale_max: _validation.Boolean = ...,
    diag_good: _validation.Boolean = ...,
    include_only: (
        _selection.ColumnSelection | _selection.LabelSelection | None
    ) = ...,
    method: _validation.Method = ...,
    alternative: _validation.Alternative = ...,
    continuity: _validation.Boolean = ...,
    workers: int | Literal["all"] = ...,
    chunk_size: int | Literal["auto"] = ...,
    check_timing: Literal[True],
    return_matrix: _validation.Boolean = ...,
) -> _results.ICIKendallTauTiming: ...


@overload
def ici_kendalltau(
    data_matrix: _validation.RealArray | _validation.LabeledMatrix,
    *,
    global_na: _validation.Markers = ...,
    perspective: _validation.Perspective = ...,
    scale_max: _validation.Boolean = ...,
    diag_good: _validation.Boolean = ...,
    include_only: (
        _selection.ColumnSelection | _selection.LabelSelection | None
    ) = ...,
    method: _validation.Method = ...,
    alternative: _validation.Alternative = ...,
    continuity: _validation.Boolean = ...,
    workers: int | Literal["all"] = ...,
    chunk_size: int | Literal["auto"] = ...,
    check_timing: _validation.Boolean,
    return_matrix: _validation.Boolean = ...,
) -> (
    _results.ICIKendallTauResult
    | _results.ICIKendallTauTable
    | _results.ICIKendallTauTiming
): ...


def ici_kendalltau(
    data_matrix: _validation.RealArray | _validation.LabeledMatrix,
    *,
    global_na: _validation.Markers = _defaults.MISSING_MARKERS,
    perspective: _validation.Perspective = _defaults.MATRIX_PERSPECTIVE,
    scale_max: _validation.Boolean = _defaults.SCALE_MAX,
    diag_good: _validation.Boolean = _defaults.RELATIVE_DIAGONAL,
    include_only: (
        _selection.ColumnSelection | _selection.LabelSelection | None
    ) = None,
    method: _validation.Method = _defaults.METHOD,
    alternative: _validation.Alternative = _defaults.ALTERNATIVE,
    continuity: _validation.Boolean = _defaults.CONTINUITY,
    workers: int | Literal["all"] = _defaults.WORKERS,
    chunk_size: int | Literal["auto"] = _defaults.CHUNK_SIZE,
    check_timing: _validation.Boolean = _defaults.CHECK_TIMING,
    return_matrix: _validation.Boolean = _defaults.RETURN_MATRIX,
) -> (
    _results.ICIKendallTauResult
    | _results.ICIKendallTauTable
    | _results.ICIKendallTauTiming
):
    """Calculate ICI Kendall's tau-b between pairs of sample columns.

    Within each sample, retained missing values share the lowest rank.
    A comparison uses every unordered pair of retained features to
    calculate tau-b. A sample pair with fewer than two distinct ranks
    in either sample has NaN for all four statistics, as in :func:`ici_kt`.

    The default runs in the calling process. When requesting multiple
    workers in a script, put the call under ``if __name__ == "__main__":``
    so spawned workers can import the script safely. Use one worker
    when reading a script from standard input.

    Args:
        data_matrix: Integer or floating-point values with one feature
            per row and one sample per column, as a NumPy array or a table
            with ``columns`` and ``to_numpy()``, such as a pandas or polars
            DataFrame. A table's column labels must be unique.
        global_na: Numeric markers to apply to every column. By default
            NaN, both signs of infinity and zero are marked. Either
            infinity in the marker list matches both signs. An empty
            iterable marks nothing. If NaN is omitted, existing NaNs
            count as unmarked in ``keep`` and on the relative diagonal
            but remain missing in comparisons.
        perspective: ``"global"`` (default) retains every feature.
            ``"local"`` drops features missing in both samples of the
            current pair. Both retain features missing in just one sample.
        scale_max: Divide every computed tau-b by one common divisor,
            the largest defined ``tau_max`` among the selected pairs.
            The result is ``cor``. Changing the selection can change this
            divisor. Scaling leaves ``raw``, p-values and relative diagonal
            entries unchanged. If all bounds are NaN, no scaling occurs.
        diag_good: By default, fill the ``cor`` and ``raw`` diagonals with
            each sample's unmarked count divided by the largest count
            across all input samples, even for an empty selection. See
            :class:`ICIKendallTauResult` for the other diagonal values.
            Pass False to compute selected self-comparisons instead.
        include_only: By default compare every pair of distinct samples
            and, if ``diag_good=False``, each sample with itself. A single
            sample, list or one-dimensional array selects pairs involving
            at least one listed sample. For example, ``[0, 1]`` also pairs
            columns 0 and 1 with every other column. Repeated samples
            have no effect. An empty list selects no comparisons.

            To select specific pairs, pass a two-column NumPy array or
            table with one pair per row, or a tuple of two sequences
            paired by position. Use equal lengths or pair one element
            with a nonempty sequence. For example, ``([0], [1, 2])``
            compares column 0 only with columns 1 and 2.
            Repeated and reversed pairs are computed once. Explicit
            self-comparisons require ``diag_good=False``.

            For a NumPy ``data_matrix``, use zero-based integer indices.
            Negative indices count from the end. A scalar index may also
            be a whole-valued float. For a labeled ``data_matrix``, use
            sample labels, even when numeric. Wrap a tuple label in a list.
        method: How to compute each p-value, as in :func:`ici_kt`.
        alternative: Alternative hypothesis, as in :func:`ici_kt`.
        continuity: Continuity correction, as in :func:`ici_kt`.
        workers: Maximum worker count, one by default. Pass ``"all"`` to
            use the logical CPU count reported by ``os.cpu_count()``.
            The limit is capped at 61 on Windows and at the number of
            chunks in the largest batch (up to 16,384 pairs). If only
            one worker is needed, the call uses no pool or shared memory.
        chunk_size: Maximum number of sample pairs per worker task, or
            ``"auto"`` for about 64 tasks per worker per full batch. With
            one worker the value is validated but has no effect.
        check_timing: Time up to five distinct selected pairs in the
            calling process and return an :class:`ICIKendallTauTiming`.
            Sampling uses a fixed seed and leaves the global random
            state unchanged. No pool or output matrices are created.
            Only sampled pairs are checked for ties in exact tests.
            Scaling and output format do not affect the estimates.
        return_matrix: Return square matrices by default. Pass False for
            one row per selected pair, followed by the relative diagonal
            for all samples when ``diag_good=True``.

    Returns:
        An :class:`ICIKendallTauResult` or :class:`ICIKendallTauTable`
        with pairwise statistics, sample labels, a boolean mask of
        unmarked input entries and comparison time in seconds.
        With ``check_timing=True``, return :class:`ICIKendallTauTiming`.

    Raises:
        ValueError: If an inference option or perspective is invalid,
            ``method="exact"`` is combined with ``continuity=True`` or
            encounters ties in a pair with defined tau-b, or the input
            or marker array has the wrong dimensions. Also if a sample
            label repeats, a worker or chunk limit is invalid, a scalar
            index is fractional or nonfinite, or ``include_only`` has
            an invalid shape, pairs sequences of incompatible lengths or
            explicitly selects a self-comparison with ``diag_good=True``.
        TypeError: If the input does not hold integer or floating-point
            values, the selection has an unsupported type, index sequences
            contain noninteger values, ``global_na`` is not an iterable of
            numeric scalars, ``scale_max``, ``diag_good``, ``return_matrix``,
            ``check_timing``, or ``continuity`` is not a boolean, or the worker
            count or chunk size has an unsupported type.
        IndexError: If a column index falls outside the input columns.
        KeyError: If a table has no sample with a selected label.
        OverflowError: If a comparison retains more than 3,037,000,500
            features.
        RuntimeError: If a worker cannot import the calling script or
            exits unexpectedly.
    """
    _validation.validate_choice(
        perspective, _validation.Perspective, name="perspective"
    )
    continuity = _validation.inference_options(method, alternative, continuity)
    values, labels = _validation.sample_matrix(data_matrix)
    scale_max = _validation.boolean_option(scale_max, name="scale_max")
    relative_diagonal = _validation.boolean_option(diag_good, name="diag_good")
    check_timing = _validation.boolean_option(check_timing, name="check_timing")
    return_matrix = _validation.boolean_option(
        return_matrix, name="return_matrix"
    )
    workers = _validation.count_or_keyword(workers, "all", name="workers")
    chunk_size = _validation.count_or_keyword(
        chunk_size, "auto", name="chunk_size"
    )
    size = values.shape[1]
    pairs = _selection.select_pairs(
        size,
        include_only,
        include_diagonal=not relative_diagonal,
        labels=labels,
    )

    compare = functools.partial(
        _compare_columns,
        perspective=perspective,
        method=method,
        alternative=alternative,
        continuity=continuity,
    )
    prepare = None
    if pairs.count > 1 and values.shape[0] <= _kendall.MAX_RANK_SIZE:
        prepare = functools.partial(
            _ranked_comparison,
            perspective=perspective,
            method=method,
            alternative=alternative,
            continuity=continuity,
        )
    if check_timing:
        return _estimate_timing(
            values,
            pairs,
            global_na=global_na,
            workers=workers,
            chunk_size=chunk_size,
            compare=compare,
            prepare=prepare,
        )

    _logging.log_message(
        "Processing missing values for ICI Kendall correlations"
    )
    missing_mask = _missing.missing_value_mask(values, global_na)
    prepared = _missing.missing_as_nan(values, missing_mask)
    results = _results.KendallAccumulator(
        labels if labels is not None else tuple(range(size)),
        pairs,
        scale_max=scale_max,
        relative_diagonal=relative_diagonal,
        return_matrix=return_matrix,
    )
    start = perf_counter()
    if prepare is not None:
        prepare = functools.partial(prepare, repeated=pairs.repeated())
    with _execution.pair_mapper(
        prepared,
        pairs.count,
        compare=compare,
        workers=workers,
        chunk_size=chunk_size,
        prepare=prepare,
    ) as compute:
        run_time = perf_counter() - start
        for batch in _logging.comparison_batches(
            pairs, "ICI Kendall correlations"
        ):
            start = perf_counter()
            statistics = compute(batch.T)
            run_time += perf_counter() - start
            results.store(batch, statistics)
            del statistics
        start = perf_counter()
    run_time += perf_counter() - start
    del prepared, compute
    _logging.log_message("Assembling ICI Kendall results")
    keep = np.logical_not(missing_mask, out=missing_mask).T
    return results.finish(keep, run_time if pairs.count else 0.0)
