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
"""Define the named results of every analysis.

The correlation and completeness functions return square matrices or a
long table of sample pairs. Their frozen dataclasses prevent reassignment
of fields. The arrays and dictionaries stored in those fields remain
mutable. The class docstrings describe the axes, labels and interpretation
of zeros and NaNs.

The private ``KendallAccumulator`` collects the statistics of
``ici_kendalltau()`` in batches, then scales them and fills the diagonal.
"""

from __future__ import annotations

from collections.abc import Hashable
import dataclasses
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from icikt import _selection


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ICIKtDiagnostics:
    """Counts and test details for one sample pair after feature filtering.

    Each unordered pair of retained features is concordant, discordant,
    or tied in at least one sample. Both marginal tie counts include
    pairs tied in both samples. Thus the number of feature pairs with
    no ties is ``total_pairs - x_ties - y_ties + joint_ties``, equal
    to ``concordant + discordant``.

    Attributes:
        retained: Number of features used in the comparison.
        complete: Number of retained features observed in both samples.
        total_pairs: Number of unordered pairs of retained features.
        concordant: Pairs ordered the same way in both samples.
        discordant: Pairs ordered oppositely in the two samples.
        x_ties: Pairs tied in the first sample.
        y_ties: Pairs tied in the second sample.
        joint_ties: Pairs tied in both samples.
        score: Concordant minus discordant pairs.
        adjusted_score: Score after any continuity correction. Exact
            tests leave the score unchanged.
        variance: Null variance of the score, accounting for ties.
        z_score: Adjusted score divided by the square root of the
            variance. Only the asymptotic test uses it for the p-value.
        method: Method used for the p-value, including when selected
            automatically. If tau is undefined, the counts and scores
            are still available, the variance and z-score are NaN, and
            the method is None.
    """

    retained: int
    complete: int
    total_pairs: int
    concordant: int
    discordant: int
    x_ties: int
    y_ties: int
    joint_ties: int
    score: int
    adjusted_score: int
    variance: float
    z_score: float
    method: Literal["exact", "asymptotic"] | None


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ICIKtResult:
    """Statistics for one pair of samples, returned by :func:`ici_kt`.

    All four statistics are NaN without a warning if either sample has
    fewer than two distinct ranks after filtering. A retained missing
    value and a single observed value give two distinct ranks.

    Attributes:
        tau: Kendall's tau-b.
        pvalue: P-value for the chosen method and alternative.
        tau_max: Upper bound on the absolute value of tau-b for the
            observed tie counts. It uses the same denominator as tau-b
            and replaces the numerator ``concordant - discordant`` with
            ``concordant + discordant``.
        completeness: Fraction of features observed in both samples. The
            denominator includes all features in the global perspective
            and excludes jointly missing features in the local perspective.
        diagnostics: Pair counts and test details if requested, else None.
    """

    tau: float
    pvalue: float
    tau_max: float
    completeness: float
    diagnostics: ICIKtDiagnostics | None = None


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CorrelationMatrix:
    """Labeled array returned by :func:`long_to_cor_matrix`.

    A cell is NaN if its supplied value is NaN or if no value is
    available after any mirroring.

    Attributes:
        rows: Sample identifiers down the first axis.
        columns: Sample identifiers along the second axis.
        cor: Float64 array of shape ``(len(rows), len(columns))``.
    """

    rows: tuple[Hashable, ...]
    columns: tuple[Hashable, ...]
    cor: NDArray[np.float64]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CorrelationTable:
    """All cells of a matrix in column order from :func:`cor_matrix_to_long`.

    ``rows`` and ``columns`` describe the axes of the original matrix.
    ``s1``, ``s2`` and ``cor`` each have one entry per cell, so each has
    length ``len(rows) * len(columns)``.

    Attributes:
        rows: Original row labels, retained even with no columns.
        columns: Original column labels, retained even with no rows.
        s1: Row identifier of each cell.
        s2: Column identifier of each cell.
        cor: One-dimensional array of values aligned with ``s1`` and ``s2``.
    """

    rows: tuple[Hashable, ...]
    columns: tuple[Hashable, ...]
    s1: tuple[Hashable, ...]
    s2: tuple[Hashable, ...]
    cor: NDArray[np.float64]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ICIKendallTauTiming:
    """Comparison time estimates from :func:`ici_kendalltau`.

    Times exclude input preparation and result assembly. The parallel
    estimate assumes equal comparison costs and perfect scheduling.
    Pool startup, data transfer and repeated ranking across workers
    can make the full run substantially slower. A small sample can
    miss expensive pairs, especially with exact inference.

    Attributes:
        sampled_pairs: Number of distinct sample pairs timed in the
            calling process.
        total_pairs: Number of comparisons selected for a full run.
        workers: Worker limit for the projected run after accounting
            for chunk size and the number of pairs. Zero if no pairs
            were selected.
        sample_seconds: Measured seconds to prepare reusable ranks and
            compare the sampled pairs.
        serial_seconds: Estimated seconds for one worker. The estimate
            scales comparison time by the ratio of selected to timed
            pairs. It projects rank preparation separately using the
            number of columns eligible for reuse.
        parallel_seconds: Estimated seconds for the busiest worker
            under the chosen chunk and worker limits, accounting for
            the final partial batch.
    """

    sampled_pairs: int
    total_pairs: int
    workers: int
    sample_seconds: float
    serial_seconds: float
    parallel_seconds: float

    @property
    def seconds_per_pair(self) -> float:
        """Mean measured seconds per sampled pair.

        Returns:
            ``sample_seconds / sampled_pairs``, including rank preparation,
            or zero if no pairs were sampled.
        """
        return (
            self.sample_seconds / self.sampled_pairs
            if self.sampled_pairs
            else 0.0
        )

    @property
    def parallel_minutes(self) -> float:
        """Estimated parallel time in minutes.

        Returns:
            ``parallel_seconds`` divided by 60.
        """
        return self.parallel_seconds / 60

    @property
    def parallel_hours(self) -> float:
        """Estimated parallel time in hours.

        Returns:
            ``parallel_seconds`` divided by 3,600.
        """
        return self.parallel_minutes / 60

    @property
    def parallel_days(self) -> float:
        """Estimated parallel time in 24-hour days.

        Returns:
            ``parallel_seconds`` divided by 86,400.
        """
        return self.parallel_hours / 24


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ICIKendallTauResult:
    """Pairwise statistics and sample information from :func:`ici_kendalltau`.

    Each pairwise matrix is symmetric with shape ``(n_samples, n_samples)``
    in input column order and has its own storage. Skipped pairs have
    zero entries and ``compared=False``. Computed pairs have
    ``compared=True`` even when tau-b is zero or undefined. Undefined
    comparisons give NaN for every statistic, as in :class:`ICIKtResult`.

    With ``diag_good=True``, the diagonal summarizes all input samples
    without computing self-comparisons. An entry is unmarked if it
    matches no marker in ``global_na``. Both ``cor`` and ``raw`` hold each
    sample's unmarked count divided by the largest such count, or NaN if
    no sample has an unmarked value. The ``pvalue`` diagonal is zero, the
    ``tau_max`` diagonal is one, and the ``compared`` diagonal is false.
    The ``completeness`` diagonal divides each sample's unmarked count by
    the total number of features, or is NaN if there are no features.

    Attributes:
        samples: A table's column labels or an array's zero-based
            column positions, used on both axes.
        cor: For computed pairs, ``raw`` divided by the largest defined
            ``tau_max`` across those pairs if scaling is enabled.
            Otherwise the same values as ``raw``.
        raw: Unscaled Kendall's tau-b for computed pairs.
        pvalue: P-values for the chosen method and alternative, computed
            before scaling.
        tau_max: Pair-specific bounds on absolute tau-b, as in
            :class:`ICIKtResult` (``taumax`` in R).
        completeness: Fraction of retained features observed in both
            samples for each comparison, as in :class:`ICIKtResult`.
        compared: Boolean matrix marking computed sample pairs.
        keep: Boolean matrix of shape ``(n_samples, n_features)``.
            Each row marks the entries of one input column that match
            no marker in ``global_na``. Includes all samples and features
            before pair selection and local filtering.
        run_time: Elapsed seconds for the comparisons, including pool
            startup and shutdown when parallel. Excludes input preparation
            and result assembly. Zero when no pairs were selected.
    """

    samples: tuple[Hashable, ...]
    cor: NDArray[np.float64]
    raw: NDArray[np.float64]
    pvalue: NDArray[np.float64]
    tau_max: NDArray[np.float64]
    completeness: NDArray[np.float64]
    compared: NDArray[np.bool_]
    keep: NDArray[np.bool_]
    run_time: float


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ICIKendallTauTable:
    """Long-form results from :func:`ici_kendalltau`.

    Pairs of distinct samples appear once, earlier sample first, sorted
    by first column position and then second. Diagonal rows come last.
    Skipped pairs are absent. Undefined statistics are NaN. Each statistic
    is a one-dimensional array aligned with ``s1`` and ``s2``. Scaling and
    diagonal values follow :class:`ICIKendallTauResult`.

    Attributes:
        samples: All column labels or zero-based positions in input order.
        s1: First sample identifier in each row.
        s2: Second sample identifier in each row.
        cor: Output correlations, scaled across all computed pairs
            if requested.
        raw: Unscaled Kendall's tau-b for computed pairs.
        pvalue: P-values for the chosen method and alternative.
        tau_max: Pair-specific bounds on absolute tau-b.
        completeness: Fraction of retained features observed in both samples.
        compared: True for computed pairs, including self-comparisons.
            False for the relative diagonal rows added for every sample
            with ``diag_good=True``.
        keep: Boolean mask of unmarked entries, one row per input sample
            and one column per feature, before local filtering.
        run_time: Elapsed seconds for comparisons, including pool startup
            and shutdown when parallel.
    """

    samples: tuple[Hashable, ...]
    s1: tuple[Hashable, ...]
    s2: tuple[Hashable, ...]
    cor: NDArray[np.float64]
    raw: NDArray[np.float64]
    pvalue: NDArray[np.float64]
    tau_max: NDArray[np.float64]
    completeness: NDArray[np.float64]
    compared: NDArray[np.bool_]
    keep: NDArray[np.bool_]
    run_time: float


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class KendallTauResult:
    """Ordinary Kendall correlations from :func:`kt_fast`.

    The symmetric matrices have one row and column per sample, including
    actual self-comparisons. Tau and its p-value are NaN for fewer than
    two observations or a constant sample.

    Attributes:
        samples: Column labels or zero-based positions in input order.
        tau: Kendall's tau-b.
        pvalue: Asymptotic p-values adjusted for ties.
        n_values: Observation counts after applying the missing-value
            policy. Zero when the policy excludes the entire input.
        run_time: Seconds spent preparing and comparing pairs, including
            pairwise filtering. Excludes input validation and filtering
            under ``"complete.obs"``.
    """

    samples: tuple[Hashable, ...]
    tau: NDArray[np.float64]
    pvalue: NDArray[np.float64]
    n_values: NDArray[np.intp]
    run_time: float


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class KendallTauTable:
    """Ordinary Kendall comparisons from :func:`kt_fast` in long form.

    Each pair appears once in input column order, earlier sample first.
    Self-comparisons come last. Each statistic is a one-dimensional array
    with the same values as the corresponding :class:`KendallTauResult`
    entries, including undefined statistics and their observation counts.

    Attributes:
        samples: Column labels or zero-based positions in input order.
        s1: First sample identifier in each row.
        s2: Second sample identifier in each row.
        tau: Kendall's tau-b.
        pvalue: Asymptotic p-values adjusted for ties.
        n_values: Observation counts after applying the missing-value policy.
        run_time: Seconds spent preparing and comparing pairs, including
            pairwise filtering.
    """

    samples: tuple[Hashable, ...]
    s1: tuple[Hashable, ...]
    s2: tuple[Hashable, ...]
    tau: NDArray[np.float64]
    pvalue: NDArray[np.float64]
    n_values: NDArray[np.intp]
    run_time: float


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CorrelationTestResult:
    """Symmetric Pearson or Spearman matrices from :func:`cor_fast`.

    Each matrix has one row and column per input sample. Unselected
    entries are zero. Use ``compared`` to distinguish these from measured
    zeros. A selected pair with fewer than three retained rows or a
    constant sample has NaN for both statistics, as does a Pearson
    comparison with a retained infinity.

    Attributes:
        samples: Column labels or zero-based positions in input order.
        rho: Pearson's r or Spearman's rho, according to ``method``.
        pvalue: P-values for the chosen method and alternative.
        n_values: Observation counts after applying the missing-value
            policy. Zero when the policy excludes the entire input.
        compared: Boolean matrix marking selected pairs, including those
            with undefined statistics.
        run_time: Seconds spent preparing and comparing pairs, including
            pairwise filtering. Excludes input validation and filtering
            under ``"complete.obs"``.
    """

    samples: tuple[Hashable, ...]
    rho: NDArray[np.float64]
    pvalue: NDArray[np.float64]
    n_values: NDArray[np.intp]
    compared: NDArray[np.bool_]
    run_time: float


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CorrelationTestTable:
    """Selected Pearson or Spearman comparisons from :func:`cor_fast`.

    Each pair appears once in input column order, earlier sample first.
    Self-comparisons come last. The statistics are one-dimensional arrays
    with the same values as the corresponding :class:`CorrelationTestResult`
    entries, including undefined statistics and their observation counts.

    Attributes:
        samples: All column labels or zero-based positions in input order.
        s1: First sample identifier in each row.
        s2: Second sample identifier in each row.
        rho: Pearson's r or Spearman's rho, according to ``method``.
        pvalue: P-values for the chosen method and alternative.
        n_values: Observation counts after applying the missing-value policy.
        compared: Boolean array, true for every row.
        run_time: Seconds spent preparing and comparing pairs, including
            pairwise filtering.
    """

    samples: tuple[Hashable, ...]
    s1: tuple[Hashable, ...]
    s2: tuple[Hashable, ...]
    rho: NDArray[np.float64]
    pvalue: NDArray[np.float64]
    n_values: NDArray[np.intp]
    compared: NDArray[np.bool_]
    run_time: float


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PairwiseCompletenessResult:
    """Symmetric sample-by-sample matrices from :func:`pairwise_completeness`.

    The matrices follow input column order. Unselected entries are zero.
    Use ``compared`` to distinguish skipped pairs from measured zeros.

    Attributes:
        samples: Column labels of a table or zero-based positions of an array.
        missingness: Count of features marked in either or both samples
            of the pair. Each feature counts at most once.
        completeness: Fraction of all features unmarked in both samples.
            NaN for selected pairs when the input has no features.
        compared: Boolean matrix that is true for each selected pair.
    """

    samples: tuple[Hashable, ...]
    missingness: NDArray[np.intp]
    completeness: NDArray[np.float64]
    compared: NDArray[np.bool_]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PairwiseCompletenessTable:
    """Long-form results from :func:`pairwise_completeness`.

    Each selected pair appears once in input column order, with the
    earlier sample first. Pairs of distinct samples are sorted by first
    column position, then second. Self-comparisons come last. Skipped
    pairs are absent. Counts and fractions are one-dimensional arrays
    aligned with ``s1`` and ``s2``.

    Attributes:
        samples: All column labels or zero-based positions in input order.
        s1: First sample identifier in each row.
        s2: Second sample identifier in each row.
        missingness: Count of features marked in either or both samples
            of the pair. Each feature counts at most once.
        completeness: Fraction of all features unmarked in both samples.
            NaN when the input has no features.
        compared: Boolean array, true for every row.
    """

    samples: tuple[Hashable, ...]
    s1: tuple[Hashable, ...]
    s2: tuple[Hashable, ...]
    missingness: NDArray[np.intp]
    completeness: NDArray[np.float64]
    compared: NDArray[np.bool_]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class LeftCensorshipResult:
    """Counts and p-value from :func:`test_left_censorship`.

    Attributes:
        trials: Number of observed values whose feature is missing in
            at least one other sample of the same class, summed over
            classes.
        successes: Number of trials strictly below their sample's median.
        pvalue: Probability of at least ``successes`` successes in ``trials``
            independent trials with success probability 0.5. NaN without
            a warning if there are no trials.
        class_counts: Mapping from class label to ``(trials, successes)``
            in order of first appearance among the columns. Includes
            ``(0, 0)`` for classes with no trials.
    """

    trials: int
    successes: int
    pvalue: float
    class_counts: dict[Hashable, tuple[int, int]]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class RankOrderResult:
    """Retained features in one sample class from :func:`rank_order_data`.

    Attributes:
        features: Row labels of ``original``, or zero-based input positions.
        samples: Column labels of ``original``, or zero-based input positions.
        original: Values in input order with missing entries set to NaN.
            Integer matrices with missing entries convert to float64,
            which may round large integers after ranking.
        ordered: Values from ``original`` with the highest median ranks
            at the top and the samples with the most missing entries
            on the left.
        n_na: Number of samples missing each feature, in ``original`` row
            order.
        median_rank: Median of the ranks assigned to each feature across
            the class, including ranks of missing entries, in ``original``
            row order.
        row_order: Zero-based indices of ``ordered`` rows in ``original``.
        column_order: Zero-based indices of ``ordered`` columns in
            ``original``. Together the indices give
            ``ordered = original[np.ix_(row_order, column_order)]``.
    """

    features: tuple[Hashable, ...]
    samples: tuple[Hashable, ...]
    original: NDArray[np.integer[Any] | np.floating[Any]]
    ordered: NDArray[np.integer[Any] | np.floating[Any]]
    n_na: NDArray[np.intp]
    median_rank: NDArray[np.float64]
    row_order: NDArray[np.intp]
    column_order: NDArray[np.intp]


class KendallAccumulator:
    """Write ordered batches into their final locations before scaling.

    Attributes:
        samples: Sample labels, or positions for unlabeled input.
        pairs: Selected pairs of samples.
        scale_max: Whether to divide all computed correlations by the
            largest defined ``tau_max``.
        relative_diagonal: Whether to fill the diagonal with relative counts.
        return_matrix: Whether to build square matrices instead of table
            columns.
        raw: Tau-b as a square matrix or a table column.
        pvalue: P-values in the same layout.
        tau_max: Upper bounds on tau-b in the same layout.
        completeness: Completeness fractions in the same layout.
        compared: Boolean array marking the compared pairs.
        offset: Number of pairs stored so far.
        maximum: Largest defined ``tau_max`` so far, or NaN.
    """

    def __init__(
        self,
        samples: tuple[Hashable, ...],
        pairs: _selection.PairSelection,
        *,
        scale_max: bool,
        relative_diagonal: bool,
        return_matrix: bool,
    ) -> None:
        """Allocate the output for every selected pair.

        Args:
            samples: Sample labels, or positions for unlabeled input.
            pairs: Selected pairs of samples.
            scale_max: Whether to divide all computed correlations by the
                largest defined ``tau_max``.
            relative_diagonal: Whether to fill the diagonal with relative
                counts.
            return_matrix: Whether to build square matrices instead of table
                columns.
        """
        self.samples = samples
        self.pairs = pairs
        self.scale_max = scale_max
        self.relative_diagonal = relative_diagonal
        self.return_matrix = return_matrix
        size = len(samples)
        length = pairs.count + (size if relative_diagonal else 0)
        shape = (size, size) if return_matrix else (length,)
        self.raw = np.zeros(shape)
        self.pvalue = np.zeros(shape)
        self.tau_max = np.zeros(shape)
        self.completeness = np.zeros(shape)
        self.compared = np.zeros(shape, dtype=bool)
        self.offset = 0
        self.maximum = np.nan

    def store(
        self,
        batch: NDArray[np.intp],
        statistics: list[tuple[float, float, float, float]],
    ) -> None:
        """Store one batch and retain the largest defined tau-b bound.

        Args:
            batch: Two-row array of sample indices with one pair per column.
            statistics: Tau-b, p-value, upper bound on tau-b and
                completeness for each pair in batch order.

        Raises:
            ValueError: If the batch and the statistics differ in length.
        """
        self.maximum = _selection.store_ici(
            batch,
            statistics,
            self.raw,
            self.pvalue,
            self.tau_max,
            self.completeness,
            self.compared,
            self.maximum,
            self.offset,
        )
        self.offset += batch.shape[1]

    def finish(
        self, keep: NDArray[np.bool_], run_time: float
    ) -> ICIKendallTauResult | ICIKendallTauTable:
        """Scale all selected pairs together before adding relative counts.

        Args:
            keep: Boolean matrix of unmarked entries with one sample per row.
            run_time: Comparison time in seconds.

        Returns:
            Matrices or a table, depending on ``return_matrix``. They share
            memory with this object, so it should not be used afterwards.
        """
        size = len(self.samples)
        cor = self.raw.copy()
        if self.scale_max and not np.isnan(self.maximum):
            cor /= self.maximum
        if self.relative_diagonal:
            feature_count = keep.shape[1]
            observed_counts = keep.sum(axis=1)
            largest = observed_counts.max(initial=0)
            relative = observed_counts / largest if largest else np.nan
            diagonal = (
                np.diag_indices(size)
                if self.return_matrix
                else slice(self.offset, None)
            )
            cor[diagonal] = self.raw[diagonal] = relative
            self.pvalue[diagonal] = 0
            self.tau_max[diagonal] = 1
            self.completeness[diagonal] = (
                observed_counts / feature_count if feature_count else np.nan
            )

        if not self.return_matrix:
            s1, s2 = self.pairs.labels(
                self.samples, relative_diagonal=self.relative_diagonal
            )
            return ICIKendallTauTable(
                samples=self.samples,
                s1=s1,
                s2=s2,
                cor=cor,
                raw=self.raw,
                pvalue=self.pvalue,
                tau_max=self.tau_max,
                completeness=self.completeness,
                compared=self.compared,
                keep=keep,
                run_time=run_time,
            )

        return ICIKendallTauResult(
            samples=self.samples,
            cor=cor,
            raw=self.raw,
            pvalue=self.pvalue,
            tau_max=self.tau_max,
            completeness=self.completeness,
            compared=self.compared,
            keep=keep,
            run_time=run_time,
        )
