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
"""Named results of sample comparisons and the censoring test."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
import dataclasses
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ICIKtDiagnostics:
    """Counts and test details for one comparison after perspective filtering.

    Each unordered pair of retained features is concordant, discordant,
    or tied in at least one sample. Both marginal tie counts include
    pairs tied in both samples.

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

    All four statistics are NaN, without a warning, if either sample has no
    observed values or only one rank after features are dropped for the
    perspective. This includes empty and single-feature samples.

    Attributes:
        tau: Kendall's tau-b.
        pvalue: P-value for the chosen method and alternative.
        tau_max: Upper bound on tau-b given the ties.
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
class ICIKendallTauResult:
    """Pairwise statistics and sample information from :func:`ici_kendalltau`.

    Each pairwise matrix is symmetric with shape ``(n_samples, n_samples)``
    in input column order and has its own storage. Skipped pairs are zero,
    as in R. Use ``compared`` to tell them apart from a measured zero. A
    NaN marks a statistic that is undefined for a compared pair, as
    described in :class:`ICIKtResult`.

    With a relative diagonal, the ``cor`` and ``raw`` diagonals hold each
    sample's unmarked count divided by the largest such count, or NaN if
    no sample has an unmarked value. The ``pvalue`` diagonal is zero, the
    ``tau_max`` diagonal is one, and the ``compared`` diagonal is false.
    The ``completeness`` diagonal divides each sample's unmarked count by
    the total number of features, or is NaN if there are no features.

    Attributes:
        samples: Labels of the rows and columns: a table's column labels
            or a NumPy array's column positions.
        cor: Output correlations, scaled if requested.
        raw: Kendall's tau-b.
        pvalue: P-values for the chosen method and alternative.
        tau_max: Upper bounds on tau-b given the ties, ``taumax`` in R.
        completeness: Fraction of retained features observed in both
            samples for each comparison, as in :class:`ICIKtResult`.
        compared: Boolean matrix that is true for each compared pair.
        keep: Boolean matrix of shape ``(n_samples, n_features)``.
            Each row marks the entries of one input column that match
            no marker in ``global_na``. Includes all samples and features
            before pair selection and local filtering.
        run_time: Elapsed seconds for the comparisons, including worker
            startup and shutdown. Excludes input preparation and result
            assembly. Zero when no pairs were selected.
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
class PairwiseCompletenessResult:
    """Symmetric sample-by-sample matrices from :func:`pairwise_completeness`.

    The matrices follow input column order. Unselected entries are zero.
    Use ``compared`` to distinguish skipped pairs from measured zeros.

    Attributes:
        samples: Column labels of a table or zero-based positions of an array.
        missingness: Number of features marked missing in at least one sample.
        completeness: Fraction of all features unmarked in both samples.
            NaN for selected pairs when the input has no features.
        compared: Boolean matrix that is true for each selected pair.
    """

    samples: tuple[Hashable, ...]
    missingness: NDArray[np.intp]
    completeness: NDArray[np.float64]
    compared: NDArray[np.bool_]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class LeftCensorshipResult:
    """Counts and p-value from :func:`test_left_censorship`.

    Attributes:
        trials: Observed values in features with a missing value, pooled
            over classes.
        successes: Trials strictly below their sample's median.
        pvalue: Exact one-sided binomial p-value for a success probability
            above 0.5. It is NaN, without a warning, if there are no
            trials, for example because nothing is missing.
        class_counts: Trials and successes for each class label, in order
            of first appearance among the columns.
    """

    trials: int
    successes: int
    pvalue: float
    class_counts: dict[Hashable, tuple[int, int]]


def matrix_result(
    samples: tuple[Hashable, ...],
    pairs: NDArray[np.integer[Any]],
    results: Iterable[tuple[float, float, float, float]],
    *,
    scale_max: bool,
    relative_diagonal: bool,
    keep: NDArray[np.bool_],
    run_time: float,
) -> ICIKendallTauResult:
    """Place each pair's statistics symmetrically and derive the output.

    Args:
        samples: Sample labels in column order.
        pairs: Two rows of sample indices with one comparison per column.
        results: Tau-b, p-value, maximum tau, and completeness for each
            comparison, in the same order.
        scale_max: Divide the output by the largest non-NaN maximum tau
            among compared pairs, if any, before filling the diagonal.
        relative_diagonal: Fill the diagonal from counts of unmarked features.
        keep: Unmarked entries with one row per sample.
        run_time: Elapsed seconds for the comparisons.

    Returns:
        The matrices in sample order.
    """
    size = len(samples)
    raw, pvalue, tau_max, completeness = (
        np.zeros((size, size)) for _ in range(4)
    )
    compared = np.zeros((size, size), dtype=bool)

    for (first, second), (tau, p_value, maximum, fraction) in zip(
        pairs.T, results, strict=True
    ):
        raw[first, second] = raw[second, first] = tau
        pvalue[first, second] = pvalue[second, first] = p_value
        tau_max[first, second] = tau_max[second, first] = maximum
        completeness[first, second] = completeness[second, first] = fraction
        compared[first, second] = compared[second, first] = True

    cor = raw.copy()
    maxima = tau_max[compared]
    if scale_max and not np.isnan(maxima).all():
        cor /= np.nanmax(maxima)
    if relative_diagonal:
        feature_count = keep.shape[1]
        observed_counts = keep.sum(axis=1)
        largest = observed_counts.max(initial=0)
        relative = (
            observed_counts / largest if largest else np.full(size, np.nan)
        )
        np.fill_diagonal(cor, relative)
        np.fill_diagonal(raw, relative)
        np.fill_diagonal(pvalue, 0)
        np.fill_diagonal(tau_max, 1)
        np.fill_diagonal(
            completeness,
            observed_counts / feature_count if feature_count else np.nan,
        )

    return ICIKendallTauResult(
        samples=samples,
        cor=cor,
        raw=raw,
        pvalue=pvalue,
        tau_max=tau_max,
        completeness=completeness,
        compared=compared,
        keep=keep,
        run_time=run_time,
    )
