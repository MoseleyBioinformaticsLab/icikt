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
"""Calculate ordinary correlations with complete-case or pairwise deletion.

``kt_fast()`` calculates Kendall correlations and ``cor_fast()`` calculates
Pearson or Spearman correlations. Unlike the ICI Kendall functions, they treat
only NaN as missing and never rank missing values. The ``use`` policy decides
whether missing values are dropped for all samples, dropped for each pair, or
make the results NaN.

Both functions share ``_compare()``, which applies the policy and passes the
selected pairs to the batch functions from ``_kendall``, ``_pearson`` or
``_spearman``. All comparisons run in the calling process.
"""

from __future__ import annotations

from collections.abc import Hashable
import dataclasses
import functools
from time import perf_counter
from typing import Literal, overload, TypeAlias

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _kendall
from icikt import _logging
from icikt import _masking
from icikt import _missing
from icikt import _pairs
from icikt import _pearson
from icikt import _results
from icikt import _selection
from icikt import _spearman
from icikt import _validation

_Vector: TypeAlias = _validation.RealArray | _validation.LabeledVector
_Selection: TypeAlias = (
    _selection.ColumnSelection | _selection.LabelSelection | None
)


@dataclasses.dataclass(slots=True)
class _Comparisons:
    """Keep the selection alongside the final matrix or table columns.

    Attributes:
        samples: Sample labels, or positions for unlabeled input.
        pairs: Selected pairs, including self-comparisons.
        coefficient: Correlations as a square matrix or a table column.
        pvalue: P-values in the same layout.
        n_values: Observation counts in the same layout.
        mask: Boolean matrix of the compared pairs, or None if every entry of
            the output holds a comparison.
        run_time: Comparison time in seconds.
    """

    samples: tuple[Hashable, ...]
    pairs: _selection.PairSelection
    coefficient: NDArray[np.float64]
    pvalue: NDArray[np.float64]
    n_values: NDArray[np.intp]
    mask: NDArray[np.bool_] | None
    run_time: float

    def compared(self) -> NDArray[np.bool_]:
        """Mark which entries of the output hold a comparison.

        Returns:
            A boolean array in the layout of the statistics. Only a matrix with
            a partial selection has False entries.
        """
        if self.mask is None:
            return np.ones(self.coefficient.shape, dtype=bool)
        return self.mask


def _reuse_kendall_orders(missing: NDArray[np.bool_]) -> bool:
    """Avoid full row permutations when few observations can be reused.

    For tall matrices averaging fewer than two observations per feature,
    sorting the compact pairs usually costs less than keeping two
    full-length index vectors per sample.

    Args:
        missing: Boolean mask with one sample per row and one feature per
            column.

    Returns:
        True if ranking every sample once is likely to be faster.
    """
    features = missing.shape[1]
    return (
        features < _defaults.SPARSE_MIN_ROWS
        or missing.size - np.count_nonzero(missing)
        >= features * _defaults.KENDALL_MIN_MEAN_OBSERVATIONS
    )


def _compare(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None,
    *,
    use: str,
    method: _validation.CorrelationMethod | Literal["kendall"],
    alternative: _validation.Alternative,
    continuity: _validation.Boolean,
    include_only: _Selection,
    return_matrix: bool,
) -> _Comparisons:
    """Apply the missing-value policy before ranking or centering each pair.

    Args:
        x: Sample matrix, or the first vector if ``y`` is given.
        y: Second vector, or None.
        use: Missing-value policy or an unambiguous prefix of one.
        method: Correlation to calculate.
        alternative: Alternative hypothesis.
        continuity: Whether to correct the Kendall normal approximation
            and the Spearman t approximation for continuity.
        include_only: Samples or pairs to compare, or None for all pairs.
        return_matrix: Whether to fill square matrices instead of table columns.

    Returns:
        The statistics, selected pairs and comparison time.

    Raises:
        TypeError: If the data, selection or ``continuity`` has an unsupported
            type.
        ValueError: If an option or shape is invalid, vector labels disagree, or
            a table repeats a sample label.
        IndexError: If a selected column index is out of bounds.
        KeyError: If a selected label is absent from the table.
    """
    policy = _validation.missing_policy(use)
    _validation.validate_choice(
        alternative, _validation.Alternative, name="alternative"
    )
    continuity = _validation.boolean_option(continuity, name="continuity")
    columns: (
        _validation.RealArray
        | tuple[_validation.RealArray, _validation.RealArray]
    )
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
    analysis = f"{method.capitalize()} correlations"
    _logging.log_message(f"Processing missing values for {analysis}")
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
    result = _Comparisons(
        samples, pairs, coefficients, pvalues, counts, mask, filtering_time
    )
    if not features:
        _logging.log_message(f"No usable observations for {analysis}")
        if mask is None:
            coefficients.fill(np.nan)
            pvalues.fill(np.nan)
        else:
            for first, second in pairs.batches(_defaults.PAIR_BATCH_SIZE):
                forward = first, second
                reverse = second, first
                mask[forward] = mask[reverse] = True
                coefficients[forward] = coefficients[reverse] = np.nan
                pvalues[forward] = pvalues[reverse] = np.nan
        return result

    batch = None
    if method == "pearson" and pairs.count:
        start = perf_counter()
        batch = _pearson.prepare_batch(
            columns, missing if pairwise else None, alternative
        )
        result.run_time += perf_counter() - start
    elif method == "spearman" and features >= 3 and pairs.count > 1:
        start = perf_counter()
        batch = _spearman.prepare_batch(
            columns,
            pairs,
            missing if pairwise else None,
            alternative,
            continuity=continuity,
        )
        result.run_time += perf_counter() - start
    elif (
        method == "kendall"
        and size
        and features <= _kendall.MAX_RANK_SIZE
        and reuse_orders
    ):
        start = perf_counter()
        ranks = tuple(
            _kendall.KendallRanks(column, allow_missing=pairwise)
            for column in columns
        )
        batch = functools.partial(
            _kendall.kendall_batch,
            ranks,
            alternative=alternative,
            continuity=continuity,
        )
        result.run_time += perf_counter() - start
    if batch is None:

        def compare(i: int, j: int) -> tuple[float, float, int]:
            """Compare one pair without prepared samples.

            Args:
                i: Index of the first sample.
                j: Index of the second sample.

            Returns:
                The correlation, its p-value and the number of observations.
            """
            a, b = columns[i], columns[j]
            if pairwise:
                a, b = _masking.complete_pair(a, b, missing[i], missing[j])
            if method == "pearson":
                value, probability = _pearson.pearson(
                    a, b, alternative=alternative
                )
            elif method == "spearman":
                value, probability = _spearman.spearman(
                    a, b, alternative=alternative, continuity=continuity
                )
            elif i == j:
                diagonal = _kendall.KendallRanks(a)
                value, probability, _ = diagonal.tau_b(
                    diagonal, alternative, continuity
                )
            else:
                (value, probability, _, _), _ = _kendall.tau_b(
                    a,
                    b,
                    perspective="global",
                    method="asymptotic",
                    alternative=alternative,
                    continuity=continuity,
                    diagnostics=False,
                )
            return value, probability, a.size

        batch = functools.partial(
            _pairs.scalar_batch, size=size, compare=compare
        )

    offset = 0
    for first, second in _logging.comparison_batches(pairs, analysis):
        if return_matrix:
            coefficient, pvalue, n_values = coefficients, pvalues, counts
        else:
            rows = slice(offset, offset + first.size)
            coefficient = coefficients[rows]
            pvalue = pvalues[rows]
            n_values = counts[rows]
            offset += first.size
        start = perf_counter()
        batch(first, second, coefficient, pvalue, n_values, compared=mask)
        result.run_time += perf_counter() - start
    return result


@overload
def kt_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = ...,
    *,
    use: str = ...,
    alternative: _validation.Alternative = ...,
    continuity: _validation.Boolean = ...,
    return_matrix: Literal[True] = ...,
) -> _results.KendallTauResult: ...


@overload
def kt_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = ...,
    *,
    use: str = ...,
    alternative: _validation.Alternative = ...,
    continuity: _validation.Boolean = ...,
    return_matrix: Literal[False],
) -> _results.KendallTauTable: ...


@overload
def kt_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = ...,
    *,
    use: str = ...,
    alternative: _validation.Alternative = ...,
    continuity: _validation.Boolean = ...,
    return_matrix: _validation.Boolean,
) -> _results.KendallTauResult | _results.KendallTauTable: ...


def kt_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = None,
    *,
    use: str = _defaults.USE,
    alternative: _validation.Alternative = _defaults.ALTERNATIVE,
    continuity: _validation.Boolean = _defaults.CONTINUITY,
    return_matrix: _validation.Boolean = _defaults.RETURN_MATRIX,
) -> _results.KendallTauResult | _results.KendallTauTable:
    """Calculate ordinary Kendall's tau-b for two vectors or a sample matrix.

    Only NaN counts as missing. Zero and both infinities retain their
    ranks. Each pair needs at least two retained rows and two distinct
    values in each sample. Otherwise tau-b and its p-value are NaN.
    The p-value uses a normal approximation with a tie correction.
    All comparisons run in the calling process.

    Args:
        x: Two-dimensional integer or floating-point NumPy array or
            labeled table with features in rows and samples in columns.
            With ``y``, pass a one-dimensional array or labeled vector.
        y: Second vector of the same length. When both vectors are labeled,
            their feature labels must match in order. Two vectors give
            samples 0 and 1, including both self-comparisons.
        use: Missing-value policy. As in R's ``kt_fast()``, ``"everything"``
            and ``"all.obs"`` give NaN for every coefficient and p-value
            and zero for every count if any input is NaN.
            ``"complete.obs"`` drops rows with a NaN in any sample.
            ``"pairwise.complete.obs"`` drops rows with a NaN in either
            sample of each pair. Unique prefixes also work.
        alternative: ``"two-sided"``, ``"less"`` for negative correlation,
            or ``"greater"`` for positive correlation.
        continuity: Move the score (concordant minus discordant feature
            pairs) one unit toward zero if nonzero. This affects only
            the p-value.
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
    method: _validation.CorrelationMethod = ...,
    alternative: _validation.Alternative = ...,
    continuity: _validation.Boolean = ...,
    include_only: _Selection = ...,
    return_matrix: Literal[True] = ...,
) -> _results.CorrelationTestResult: ...


@overload
def cor_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = ...,
    *,
    use: str = ...,
    method: _validation.CorrelationMethod = ...,
    alternative: _validation.Alternative = ...,
    continuity: _validation.Boolean = ...,
    include_only: _Selection = ...,
    return_matrix: Literal[False],
) -> _results.CorrelationTestTable: ...


@overload
def cor_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = ...,
    *,
    use: str = ...,
    method: _validation.CorrelationMethod = ...,
    alternative: _validation.Alternative = ...,
    continuity: _validation.Boolean = ...,
    include_only: _Selection = ...,
    return_matrix: _validation.Boolean,
) -> _results.CorrelationTestResult | _results.CorrelationTestTable: ...


def cor_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = None,
    *,
    use: str = _defaults.USE,
    method: _validation.CorrelationMethod = _defaults.CORRELATION_METHOD,
    alternative: _validation.Alternative = _defaults.ALTERNATIVE,
    continuity: _validation.Boolean = _defaults.CONTINUITY,
    include_only: _Selection = None,
    return_matrix: _validation.Boolean = _defaults.RETURN_MATRIX,
) -> _results.CorrelationTestResult | _results.CorrelationTestTable:
    """Calculate Pearson or Spearman correlations and test for zero correlation.

    Only NaN counts as missing. Each pair needs at least three retained
    rows and two distinct values in each sample. Otherwise the coefficient
    and p-value are NaN. A retained infinity also makes both Pearson
    statistics NaN. Spearman ranks infinities in numeric order.
    Comparisons run in the calling process.

    Args:
        x: Two-dimensional integer or floating-point NumPy array or
            labeled table with features in rows and samples in columns.
            With ``y``, pass a one-dimensional array or labeled vector.
        y: Second vector of the same length. When both vectors are labeled,
            their feature labels must match in order. Two vectors give
            samples 0 and 1, so ``cor_fast(x, y).rho[0, 1]`` is their
            correlation.
        use: As in :func:`kt_fast`, ``"everything"`` and ``"all.obs"`` give
            NaN coefficients and p-values and zero counts for every
            selected pair if any input is NaN. ``"complete.obs"`` drops
            rows with a NaN in any sample. Both rules check all columns,
            even those outside the selection. ``"pairwise.complete.obs"``
            drops rows with a NaN in either sample of each pair. Unique
            prefixes also work.
        method: ``"pearson"`` tests the linear correlation using Student's
            t distribution. ``"spearman"`` ranks the retained rows within
            each sample, averages the ranks of ties and computes Pearson's
            correlation of the ranks. Untied pairs use exact permutation
            p-values through nine rows and the AS 89 approximation from
            10 through 1,290. Larger or tied samples use a t approximation.
        alternative: ``"two-sided"``, ``"less"`` for negative correlation,
            or ``"greater"`` for positive correlation.
        continuity: Apply R's continuity correction only to the Spearman
            t approximation. With ``n`` retained rows, replace ``rho``
            in the test statistic by
            ``rho + (1 - rho) / (1 + n * (n**2 - 1) / 6)``. The reported
            coefficient is unchanged.
        include_only: Select samples or explicit pairs as in
            :func:`ici_kendalltau` with ``diag_good=False``. Use labels
            for tables and zero-based positions for arrays. For two
            vectors, use 0 and 1 even if the vectors are labeled. By
            default compare every pair including each sample with itself.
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
    _validation.validate_choice(
        method, _validation.CorrelationMethod, name="method"
    )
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
