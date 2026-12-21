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
"""Ordinary correlations with complete-case or pairwise deletion."""

from __future__ import annotations

from collections.abc import Hashable
import dataclasses
from time import perf_counter
from typing import Any, Literal, overload, TypeAlias

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _kendall
from icikt import _masking
from icikt import _missing
from icikt import _pearson
from icikt import _results
from icikt import _selection
from icikt import _spearman
from icikt import _validation

_Array: TypeAlias = NDArray[np.integer[Any] | np.floating[Any]]
_Vector: TypeAlias = _Array | _validation.LabeledVector
_Boolean: TypeAlias = bool | np.bool_
_Method: TypeAlias = Literal["pearson", "spearman"]
_Selection: TypeAlias = (
    _selection.ColumnSelection | _selection.LabelSelection | None
)


def _missing_policy(use: str) -> str:
    """Resolve a full policy name or an unambiguous prefix as in R."""
    policies = (
        "everything",
        "all.obs",
        "complete.obs",
        "pairwise.complete.obs",
    )
    if isinstance(use, str):
        matches = [name for name in policies if name.startswith(use)]
        if len(matches) == 1:
            return matches[0]
    raise ValueError(f"Invalid use {use!r}. Choose from {', '.join(policies)}.")


@overload
def kt_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = ...,
    *,
    use: str = ...,
    alternative: _validation.Alternative = ...,
    continuity: _Boolean = ...,
    return_matrix: Literal[True] = ...,
) -> _results.KendallTauResult: ...


@overload
def kt_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = ...,
    *,
    use: str = ...,
    alternative: _validation.Alternative = ...,
    continuity: _Boolean = ...,
    return_matrix: Literal[False],
) -> _results.KendallTauTable: ...


@overload
def kt_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = ...,
    *,
    use: str = ...,
    alternative: _validation.Alternative = ...,
    continuity: _Boolean = ...,
    return_matrix: _Boolean,
) -> _results.KendallTauResult | _results.KendallTauTable: ...


def kt_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = None,
    *,
    use: str = _defaults.USE,
    alternative: _validation.Alternative = _defaults.ALTERNATIVE,
    continuity: _Boolean = _defaults.CONTINUITY,
    return_matrix: _Boolean = _defaults.RETURN_MATRIX,
) -> _results.KendallTauResult | _results.KendallTauTable:
    """Calculate ordinary Kendall's tau-b for two vectors or a sample matrix.

    Only NaN counts as missing. Zero and both infinities retain their
    ranks. The p-value uses a normal approximation with a tie correction.
    All comparisons run in the calling process.

    Args:
        x: Numeric NumPy array or labeled table with features in rows and
            samples in columns. With ``y``, pass a one-dimensional array
            or labeled vector instead.
        y: Second vector of the same length. When both vectors are labeled,
            their feature labels must match in order. Two vectors give
            samples 0 and 1, including both self-comparisons.
        use: Missing-value policy. As in R's ``kt_fast()``, ``"everything"``
            and ``"all.obs"`` give NaN for all statistics if any input is
            missing. ``"complete.obs"`` drops rows missing in any sample.
            ``"pairwise.complete.obs"`` drops rows separately for each
            pair, using only its two samples. Unique prefixes also work.
        alternative: ``"two-sided"``, ``"less"`` for negative correlation,
            or ``"greater"`` for positive correlation.
        continuity: Move the score one unit toward zero for the p-value.
        return_matrix: Return square matrices by default. Pass False for
            one row per unordered pair, with self-comparisons last.

    Returns:
        A :class:`KendallTauResult` or :class:`KendallTauTable` with tau,
        p-values, observation counts, sample identifiers and elapsed time.

    Raises:
        TypeError: If data are nonnumeric or unsupported, or a boolean
            option is not a boolean.
        ValueError: If a policy or alternative is invalid, input dimensions
            or vector labels disagree, or a table repeats a sample label.
    """
    return_matrix = _validation.boolean_option(
        return_matrix, name="return_matrix"
    )
    result = _compare(
        x,
        y,
        use=use,
        method="kendall",
        alternative=alternative,
        continuity=continuity,
        include_only=None,
        return_matrix=return_matrix,
    )
    if not return_matrix:
        s1, s2 = result.pairs.labels(result.samples)
        return _results.KendallTauTable(
            samples=result.samples,
            s1=s1,
            s2=s2,
            tau=result.coefficient,
            pvalue=result.pvalue,
            n_values=result.n_values,
            run_time=result.run_time,
        )
    return _results.KendallTauResult(
        samples=result.samples,
        tau=result.coefficient,
        pvalue=result.pvalue,
        n_values=result.n_values,
        run_time=result.run_time,
    )


@overload
def cor_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = ...,
    *,
    use: str = ...,
    method: _Method = ...,
    alternative: _validation.Alternative = ...,
    continuity: _Boolean = ...,
    include_only: _Selection = ...,
    return_matrix: Literal[True] = ...,
) -> _results.CorrelationTestResult: ...


@overload
def cor_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = ...,
    *,
    use: str = ...,
    method: _Method = ...,
    alternative: _validation.Alternative = ...,
    continuity: _Boolean = ...,
    include_only: _Selection = ...,
    return_matrix: Literal[False],
) -> _results.CorrelationTestTable: ...


@overload
def cor_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = ...,
    *,
    use: str = ...,
    method: _Method = ...,
    alternative: _validation.Alternative = ...,
    continuity: _Boolean = ...,
    include_only: _Selection = ...,
    return_matrix: _Boolean,
) -> _results.CorrelationTestResult | _results.CorrelationTestTable: ...


def cor_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = None,
    *,
    use: str = _defaults.USE,
    method: _Method = _defaults.CORRELATION_METHOD,
    alternative: _validation.Alternative = _defaults.ALTERNATIVE,
    continuity: _Boolean = _defaults.CONTINUITY,
    include_only: _Selection = None,
    return_matrix: _Boolean = _defaults.RETURN_MATRIX,
) -> _results.CorrelationTestResult | _results.CorrelationTestTable:
    """Calculate Pearson or Spearman correlations and test for zero correlation.

    Only NaN counts as missing. Each pair needs at least three observations
    and two nonconstant samples. Infinities make Pearson results undefined
    but retain their ranks for Spearman. Comparisons run in the calling
    process.

    Args:
        x: Numeric NumPy matrix or labeled table with features in rows and
            samples in columns. With ``y``, pass a one-dimensional array
            or labeled vector instead.
        y: Second vector of the same length. When both vectors are labeled,
            their feature labels must match in order. Two vectors give
            samples 0 and 1, so ``cor_fast(x, y).rho[0, 1]`` is their
            correlation.
        use: As in :func:`kt_fast`, ``"everything"`` and ``"all.obs"`` give
            NaN for all selected statistics if any input is missing.
            ``"complete.obs"`` drops rows missing in any sample, even
            unselected ones. ``"pairwise.complete.obs"`` drops rows missing
            in either sample of each pair. Unique prefixes also work.
        method: ``"pearson"`` tests the linear correlation using Student's
            t distribution. ``"spearman"`` correlates average ranks after
            filtering. With no ties it uses exact permutation probabilities
            through nine observations and the AS 89 approximation from
            10 through 1,290. Larger or tied samples use a t approximation.
        alternative: ``"two-sided"``, ``"less"`` for negative correlation,
            or ``"greater"`` for positive correlation.
        continuity: Apply R's continuity correction only to the Spearman
            t approximation. The reported coefficient is unchanged.
        include_only: Select samples or explicit pairs as in
            :func:`ici_kendalltau` with ``diag_good=False``. Use labels
            for tables and zero-based positions for arrays. By default,
            compare every pair including each sample with itself.
        return_matrix: Return square matrices by default. Pass False for
            one row per selected pair, with self-comparisons last.

    Returns:
        A :class:`CorrelationTestResult` or :class:`CorrelationTestTable`
        with coefficients, p-values, counts, selected pairs and elapsed time.

    Raises:
        TypeError: If data or selections have unsupported types, or a
            boolean option is not a boolean.
        ValueError: If a method, policy, alternative or shape is invalid,
            vector labels disagree, or a table repeats a sample label.
        IndexError: If a selected column index is out of bounds.
        KeyError: If a selected label is absent from the table.
    """
    _validation.validate_choice(method, _Method, name="method")
    return_matrix = _validation.boolean_option(
        return_matrix, name="return_matrix"
    )
    result = _compare(
        x,
        y,
        use=use,
        method=method,
        alternative=alternative,
        continuity=continuity,
        include_only=include_only,
        return_matrix=return_matrix,
    )
    if not return_matrix:
        s1, s2 = result.pairs.labels(result.samples)
        return _results.CorrelationTestTable(
            samples=result.samples,
            s1=s1,
            s2=s2,
            rho=result.coefficient,
            pvalue=result.pvalue,
            n_values=result.n_values,
            compared=result.compared(),
            run_time=result.run_time,
        )
    return _results.CorrelationTestResult(
        samples=result.samples,
        rho=result.coefficient,
        pvalue=result.pvalue,
        n_values=result.n_values,
        compared=result.compared(),
        run_time=result.run_time,
    )


@dataclasses.dataclass(slots=True)
class _Comparisons:
    """Keep the selection alongside the final matrix or table columns."""

    samples: tuple[Hashable, ...]
    pairs: _selection.PairSelection
    coefficient: NDArray[np.float64]
    pvalue: NDArray[np.float64]
    n_values: NDArray[np.intp]
    mask: NDArray[np.bool_] | None
    run_time: float = 0.0

    def compared(self) -> NDArray[np.bool_]:
        """Only a partially selected matrix has skipped cells."""
        if self.mask is None:
            return np.ones(self.coefficient.shape, dtype=bool)
        return self.mask


def _reuse_kendall_orders(missing: NDArray[np.bool_]) -> bool:
    """Avoid full row permutations when few observations can be reused.

    For tall matrices averaging fewer than two observations per row,
    sorting the compact pairs usually costs less than keeping two
    full-length index vectors per sample.
    """
    features = missing.shape[1]
    return (
        features < _defaults.SPARSE_MIN_ROWS
        or missing.size - np.count_nonzero(missing) >= 2 * features
    )


def _compare(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None,
    *,
    use: str,
    method: _Method | Literal["kendall"],
    alternative: _validation.Alternative,
    continuity: _Boolean,
    include_only: _Selection,
    return_matrix: bool,
) -> _Comparisons:
    """Apply the missing-value policy before ranking or centering each pair."""
    policy = _missing_policy(use)
    _validation.validate_choice(
        alternative, _validation.Alternative, name="alternative"
    )
    continuity = _validation.boolean_option(continuity, name="continuity")
    columns: _Array | tuple[_Array, _Array]
    if y is None:
        if not isinstance(x, (np.ndarray, _validation.LabeledMatrix)):
            raise TypeError("Provide a sample matrix or two vectors")
        data, labels = _validation.sample_matrix(x)
        if method == "kendall":
            data = _missing.as_float64(data)
        columns = data.T
        missing = np.isnan(columns)
    else:
        if not isinstance(x, (np.ndarray, _validation.LabeledVector)):
            raise TypeError("Provide two vectors when y is given")
        left, right = _validation.sample_vectors(x, y)
        if method == "kendall":
            left, right = _missing.as_float64(left), _missing.as_float64(right)
        columns = (left, right)
        missing = np.empty((2, left.size), dtype=bool)
        np.isnan(left, out=missing[0])
        np.isnan(right, out=missing[1])
        labels = None

    size, features = missing.shape
    samples = labels if labels is not None else tuple(range(size))
    pairs = _selection.select_pairs(
        size, include_only, include_diagonal=True, labels=labels
    )
    has_missing = missing.any()
    pairwise = policy == "pairwise.complete.obs" and has_missing
    reuse_orders = True
    filtering_start = None
    if pairwise and method == "kendall":
        filtering_start = perf_counter()
        if np.array_equal(missing, np.broadcast_to(missing[0], missing.shape)):
            pairwise = False
            policy = "complete.obs"
        else:
            reuse_orders = _reuse_kendall_orders(missing)
    if has_missing and not pairwise:
        if policy == "complete.obs":
            if isinstance(columns, tuple):
                columns = _masking.complete_pair(
                    columns[0], columns[1], missing[0], missing[1]
                )
                del missing
                features = columns[0].size
            else:
                rows = _masking.complete_rows(missing.T)
                del missing
                columns = columns[:, rows]
                features = rows.size
                del rows
        else:
            features = 0

    filtering_time = (
        perf_counter() - filtering_start if filtering_start is not None else 0.0
    )
    shape = (size, size) if return_matrix else (pairs.count,)
    coefficients = np.zeros(shape)
    pvalues = np.zeros(shape)
    counts = np.zeros(shape, dtype=np.intp)
    partial = return_matrix and pairs.count < size * (size + 1) // 2
    mask = np.zeros(shape, dtype=bool) if partial else None
    result = _Comparisons(samples, pairs, coefficients, pvalues, counts, mask)
    result.run_time = filtering_time
    if not features and mask is None:
        coefficients.fill(np.nan)
        pvalues.fill(np.nan)
        return result

    pearson_batch = None
    ranks = None
    spearman_orders = None
    kendall_ranks = None
    if method == "pearson" and features and pairs.count:
        start = perf_counter()
        pearson_batch = _pearson.prepare_batch(
            columns, missing if pairwise else None, alternative
        )
        result.run_time += perf_counter() - start
    elif method == "spearman" and features >= 3 and pairs.count > 1:
        start = perf_counter()
        cache = _spearman.rank_cache(
            columns, pairs, missing if pairwise else None
        )
        if isinstance(cache, dict):
            spearman_orders = cache
        else:
            ranks = cache
        result.run_time += perf_counter() - start
    elif (
        method == "kendall"
        and size
        and features <= _kendall.MAX_RANK_SIZE
        and reuse_orders
    ):
        start = perf_counter()
        kendall_ranks = [
            _kendall.KendallRanks(column, allow_missing=pairwise)
            for column in columns
        ]
        result.run_time += perf_counter() - start
    offset = 0
    for first, second in pairs.batches(_defaults.PAIR_BATCH_SIZE):
        forward = first, second
        reverse = second, first
        if mask is not None:
            mask[forward] = mask[reverse] = True
            if not features:
                coefficients[forward] = coefficients[reverse] = np.nan
                pvalues[forward] = pvalues[reverse] = np.nan
                continue
        if return_matrix:
            coefficient = np.empty(first.size)
            pvalue = np.empty(first.size)
            n_values = np.empty(first.size, dtype=np.intp)
        else:
            rows = slice(offset, offset + first.size)
            coefficient = coefficients[rows]
            pvalue = pvalues[rows]
            n_values = counts[rows]
            offset += first.size
        start = perf_counter()
        if pearson_batch is not None:
            pearson_batch(first, second, coefficient, pvalue, n_values)
        else:
            for index, (i, j) in enumerate(zip(first, second, strict=True)):
                if kendall_ranks is not None:
                    coefficient[index], pvalue[index], n_values[index] = (
                        kendall_ranks[i].tau_b(
                            kendall_ranks[j], alternative, continuity
                        )
                    )
                    continue
                if spearman_orders is not None:
                    n_values[index], pair = spearman_orders[i].pair(
                        spearman_orders[j]
                    )
                    coefficient[index], pvalue[index] = _spearman.from_ranks(
                        pair, alternative=alternative, continuity=continuity
                    )
                    continue
                a, b = columns[i], columns[j]
                if pairwise:
                    a, b = _masking.complete_pair(a, b, missing[i], missing[j])
                n_values[index] = a.size
                if method == "pearson":
                    coefficient[index], pvalue[index] = _pearson.pearson(
                        a, b, alternative=alternative
                    )
                elif ranks is not None and a.size >= 3:
                    coefficient[index], pvalue[index] = _spearman.from_ranks(
                        ranks.pair(i, j, a, b),
                        alternative=alternative,
                        continuity=continuity,
                    )
                elif method == "spearman":
                    coefficient[index], pvalue[index] = _spearman.spearman(
                        a, b, alternative=alternative, continuity=continuity
                    )
                elif i == j:
                    diagonal = _kendall.KendallRanks(a)
                    coefficient[index], pvalue[index], _ = diagonal.tau_b(
                        diagonal, alternative, continuity
                    )
                    del diagonal
                else:
                    (coefficient[index], pvalue[index], _, _), _ = (
                        _kendall.tau_b(
                            a,
                            b,
                            perspective="global",
                            method="asymptotic",
                            alternative=alternative,
                            continuity=continuity,
                            diagnostics=False,
                        )
                    )
        result.run_time += perf_counter() - start
        if return_matrix:
            coefficients[forward] = coefficients[reverse] = coefficient
            pvalues[forward] = pvalues[reverse] = pvalue
            counts[forward] = counts[reverse] = n_values
    return result
