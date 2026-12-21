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
"""Check ICI statistics by comparing every unordered pair of features."""

import collections
from collections.abc import Sequence
import dataclasses
import itertools
import math
from typing import Any, Literal, NamedTuple

import numpy as np
import pytest

import icikt
from icikt import _discordance


class _PairCounts(NamedTuple):
    """Marginal tie counts include pairs tied in both samples."""

    concordant: int
    discordant: int
    x_ties: int
    y_ties: int
    joint_ties: int
    retained: int
    complete: int

    @property
    def completeness(self) -> float:
        return self.complete / self.retained if self.retained else math.nan

    def coefficients(self) -> tuple[float, float]:
        """Return tau-b and its maximum for the observed ties."""
        total = math.comb(self.retained, 2)
        denominator = math.sqrt((total - self.x_ties) * (total - self.y_ties))
        if not denominator:
            return math.nan, math.nan
        return (
            (self.concordant - self.discordant) / denominator,
            (self.concordant + self.discordant) / denominator,
        )


def _compare(a: float, b: float) -> int:
    """All missing values tie below every observed value."""
    if math.isnan(a):
        return 0 if math.isnan(b) else -1
    if math.isnan(b):
        return 1
    return int(a > b) - int(a < b)


def _count_pairs(
    x: Sequence[float],
    y: Sequence[float],
    perspective: Literal["global", "local"],
) -> _PairCounts:
    """Classify feature pairs directly, without sorting or assigning ranks."""
    rows = [
        (a, b)
        for a, b in zip(x, y, strict=True)
        if perspective == "global" or not (math.isnan(a) and math.isnan(b))
    ]
    complete = sum(not (math.isnan(a) or math.isnan(b)) for a, b in rows)
    concordant = discordant = x_ties = y_ties = joint_ties = 0
    for (a, b), (c, d) in itertools.combinations(rows, 2):
        dx = _compare(a, c)
        dy = _compare(b, d)
        if dx == 0 or dy == 0:
            x_ties += dx == 0
            y_ties += dy == 0
            joint_ties += dx == dy == 0
        elif dx == dy:
            concordant += 1
        else:
            discordant += 1

    return _PairCounts(
        concordant, discordant, x_ties, y_ties, joint_ties, len(rows), complete
    )


def _check_pair(
    x: Sequence[float],
    y: Sequence[float],
    perspective: Literal["global", "local"],
) -> _PairCounts:
    """Check the reported counts and coefficients against direct enumeration."""
    counts = _count_pairs(x, y, perspective)
    comparable = counts.concordant + counts.discordant
    tied = counts.x_ties + counts.y_ties - counts.joint_ties
    assert comparable + tied == math.comb(counts.retained, 2), (x, y, counts)

    result = icikt.ici_kt(
        np.array(x, dtype=float),
        np.array(y, dtype=float),
        perspective=perspective,
        diagnostics=True,
    )
    details = result.diagnostics
    assert details is not None
    reported = _PairCounts(
        details.concordant,
        details.discordant,
        details.x_ties,
        details.y_ties,
        details.joint_ties,
        details.retained,
        details.complete,
    )
    assert reported == counts, (x, y)
    assert details.total_pairs == comparable + tied
    assert details.score == counts.concordant - counts.discordant
    assert details.adjusted_score == details.score
    tau, maximum = result.tau, result.tau_max
    assert (tau, maximum) == pytest.approx(
        counts.coefficients(), rel=1e-12, abs=1e-15, nan_ok=True
    ), (x, y, counts)
    if not math.isnan(tau):
        assert 0 < maximum <= 1, (x, y, counts)
        assert abs(tau) <= maximum, (x, y, counts)
        assert result.completeness == counts.completeness, (x, y, counts)
    else:
        assert math.isnan(result.completeness), (x, y, counts)
        assert details.method is None
        assert math.isnan(details.variance)
        assert math.isnan(details.z_score)
    return counts


@pytest.mark.parametrize(
    "perspective, expected, tau, maximum",
    [
        (
            "global",
            _PairCounts(6, 3, 4, 3, 1, 6, 3),
            3 / math.sqrt(132),
            9 / math.sqrt(132),
        ),
        ("local", _PairCounts(3, 3, 3, 2, 1, 5, 3), 0, 6 / math.sqrt(56)),
    ],
    ids=["global", "local"],
)
def test_marginal_and_joint_ties(
    perspective: Literal["global", "local"],
    expected: _PairCounts,
    tau: float,
    maximum: float,
) -> None:
    """The first row adds three concordances and one tie on each axis."""
    x = [math.nan, math.nan, 1, 1, 1, 3]
    y = [math.nan, 1, math.nan, 2, 2, 1]
    counts = _check_pair(x, y, perspective)
    assert counts == expected
    assert counts.coefficients() == pytest.approx((tau, maximum))
    assert counts.completeness == 3 / expected.retained


def test_jointly_missing_tie() -> None:
    """Two shared missing rows add one joint tie and four concordances."""
    x = [math.nan, math.nan, 1, 2]
    y = [math.nan, math.nan, 2, 1]
    global_counts = _check_pair(x, y, "global")
    local_counts = _check_pair(x, y, "local")
    assert global_counts == _PairCounts(4, 1, 1, 1, 1, 4, 2)
    assert local_counts == _PairCounts(0, 1, 0, 0, 0, 2, 2)
    assert global_counts.coefficients() == pytest.approx((3 / 5, 1))
    assert local_counts.coefficients() == (-1, 1)


@pytest.mark.parametrize(
    "y, score, adjusted",
    [
        ([1, 1, 1, 2, 3], 7, 6),
        ([3, 2, 1, 1, 1], -4, -3),
        ([1, 1, 2, 2, 1], 0, 0),
    ],
    ids=["positive", "negative", "balanced"],
)
def test_score_variance(y: list[int], score: int, adjusted: int) -> None:
    """Check the tie correction against the full permutation distribution."""
    x = [1, 1, 1, 2, 3]
    scores = []
    for order in itertools.permutations(y):
        counts = _count_pairs(x, order, "global")
        scores.append(counts.concordant - counts.discordant)
    variance = np.var(scores)
    result = icikt.ici_kt(
        np.array(x), np.array(y), continuity=True, diagnostics=True
    )
    details = result.diagnostics
    assert details is not None
    assert details.method == "asymptotic"
    assert details.score == score
    assert details.adjusted_score == adjusted
    assert details.variance == pytest.approx(variance, rel=1e-14)
    assert details.z_score == pytest.approx(adjusted / math.sqrt(variance))


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_exact_p_values(
    alternative: Literal["two-sided", "less", "greater"],
) -> None:
    """Every ordering of six distinct ranks is equally likely under the null.

    The missing value is the lowest rank rather than a tie, so the exact
    test applies.
    """
    x = [math.nan, -2, 0, 1, 3, 7]
    frequency: collections.Counter[int] = collections.Counter()
    examples: dict[int, tuple[float, ...]] = {}
    for y in itertools.permutations(x):
        counts = _count_pairs(x, y, "global")
        score = counts.concordant - counts.discordant
        frequency[score] += 1
        examples.setdefault(score, y)

    total = math.factorial(len(x))
    for score, y in examples.items():
        greater = sum(n for s, n in frequency.items() if s >= score) / total
        less = sum(n for s, n in frequency.items() if s <= score) / total
        expected = {
            "greater": greater,
            "less": less,
            "two-sided": min(1, 2 * min(greater, less)),
        }[alternative]
        result = icikt.ici_kt(
            np.array(x),
            np.array(y),
            perspective="global",
            method="exact",
            alternative=alternative,
        )
        assert result.pvalue == pytest.approx(expected, rel=1e-12), y


@pytest.mark.parametrize("perspective", ["global", "local"])
def test_counts_against_r(
    r_reference: dict[str, Any], perspective: Literal["global", "local"]
) -> None:
    case = r_reference["vectors"]
    x = np.array(case["x"], dtype=float)
    y = np.array(case["y"], dtype=float)
    counts = _count_pairs(x.tolist(), y.tolist(), perspective)
    expected = case[perspective]
    assert counts.coefficients() == pytest.approx(
        (expected["tau"], expected["tau_max"]), rel=1e-12, abs=1e-15
    )
    assert counts.completeness == pytest.approx(
        expected["completeness"], rel=1e-12
    )


@pytest.mark.parametrize("perspective", ["global", "local"])
def test_short_vectors(perspective: Literal["global", "local"]) -> None:
    """Exhaust all aligned vectors of up to three features over three values."""
    for size in range(4):
        vectors = itertools.product((math.nan, 0, 1), repeat=size)
        for x, y in itertools.product(vectors, repeat=2):
            _check_pair(x, y, perspective)


@pytest.mark.parametrize("perspective", ["global", "local"])
def test_random_vectors(perspective: Literal["global", "local"]) -> None:
    """Exercise larger tie groups, negative observations, and missing rows."""
    rng = np.random.default_rng(1729)
    for size in range(4, 20):
        for _ in range(8):
            x, y = rng.choice([math.nan, -2, 0, 1, 3], size=(2, size))
            _check_pair(x.tolist(), y.tolist(), perspective)


@pytest.mark.parametrize("perspective", ["global", "local"])
def test_rank_invariance(perspective: Literal["global", "local"]) -> None:
    """All four statistics depend only on paired ranks and missingness."""
    rng = np.random.default_rng(42)
    for size in range(4, 20):
        x, y = rng.choice([math.nan, -2, 0, 1, 3], size=(2, size))
        order = rng.permutation(size)
        expected = pytest.approx(
            dataclasses.astuple(
                icikt.ici_kt(x.copy(), y.copy(), perspective=perspective)
            ),
            rel=1e-12,
            abs=1e-15,
            nan_ok=True,
        )
        assert (
            dataclasses.astuple(
                icikt.ici_kt(y.copy(), x.copy(), perspective=perspective)
            )
            == expected
        )
        assert (
            dataclasses.astuple(
                icikt.ici_kt(x[order], y[order], perspective=perspective)
            )
            == expected
        )
        assert (
            dataclasses.astuple(
                icikt.ici_kt(x**3, 2 * y + 1, perspective=perspective)
            )
            == expected
        )


def _tie_sums(values: Sequence[float]) -> tuple[int, int]:
    """Sum the variance terms over tie groups, with NaNs as one group."""
    groups = collections.Counter(
        None if math.isnan(value) else value for value in values
    ).values()
    return (
        sum(t * (t - 1) * (2 * t + 5) for t in groups),
        sum(t * (t - 1) * (t - 2) for t in groups),
    )


def _check_native(x: Sequence[float], y: Sequence[float]) -> None:
    """Match the native statistics with direct pair classification."""
    counts = _count_pairs(x, y, "global")
    x_term, x_triples = _tie_sums(x)
    y_term, y_triples = _tie_sums(y)
    expected = (
        counts.discordant,
        counts.x_ties,
        counts.y_ties,
        counts.joint_ties,
        x_term,
        y_term,
        x_triples,
        y_triples,
        counts.complete,
        counts.retained,
    )
    statistics = _discordance.pair_statistics(
        np.array(x, dtype=float), np.array(y, dtype=float)
    )
    assert statistics == expected, (x, y)


def test_native_short_vectors() -> None:
    """Exhaust aligned vectors of up to four features over three values."""
    for size in range(5):
        vectors = itertools.product((math.nan, 0, 1), repeat=size)
        for x, y in itertools.product(vectors, repeat=2):
            _check_native(x, y)


@pytest.mark.parametrize("levels", [2, 10, None], ids=["2", "10", "untied"])
def test_native_random_vectors(levels: int | None) -> None:
    """Match the pair counter on longer samples with missing values."""
    rng = np.random.default_rng(2718)
    for size in (40, 150, 400):
        if levels is None:
            x, y = rng.random((2, size))
        else:
            x, y = rng.integers(0, levels, (2, size)).astype(float)
        x[rng.random(size) < 0.2] = math.nan
        y[rng.random(size) < 0.2] = math.nan
        _check_native(x.tolist(), y.tolist())


def test_native_signed_zero() -> None:
    """Negative and positive zero tie, as they compare equal."""
    _check_native([0.0, -0.0, 1.0], [-0.0, 0.0, 2.0])


@pytest.mark.parametrize("shared", [0, 1, 8, 16, 17])
def test_native_local_filter(shared: int) -> None:
    """Only jointly missing rows disappear from the two tie distributions."""
    data = np.full((17, 4), np.nan)
    x, y = data[:, 1], data[::-1, 2]
    retained = 17 - shared
    x[:retained] = np.resize([np.nan, 1, 1, -np.inf], retained)
    y[:retained] = np.resize([1, np.nan, 1, -np.inf], retained)
    data.flags.writeable = x.flags.writeable = y.flags.writeable = False
    original = data.copy()

    expected = _discordance.pair_statistics(x[:retained], y[:retained])
    assert _discordance.pair_statistics(x, y, local=True) == expected
    np.testing.assert_array_equal(data, original)


def test_native_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        _discordance.pair_statistics(np.zeros(2), np.zeros(1))


def test_kendall_rank_inputs() -> None:
    """Only compare rankings of equally long, complete samples."""
    with pytest.raises(ValueError, match="complete observations"):
        _discordance.KendallRanks(np.array([1.0, np.nan]))
    ranks = _discordance.KendallRanks(np.zeros(2))
    other = _discordance.KendallRanks(np.zeros(1))
    with pytest.raises(ValueError, match="same length"):
        ranks.tau_b(other, "two-sided", False)
    missing = _discordance.KendallRanks(np.array([np.nan]), allow_missing=True)
    with pytest.raises(ValueError, match="same length"):
        ranks.tau_b(missing, "two-sided", False)


def test_pairwise_rank_subsets() -> None:
    """Match independent complete-case sorts for every pair of short vectors."""
    vectors = np.array(list(itertools.product([np.nan, -np.inf, 1], repeat=3)))
    ranks = [_discordance.KendallRanks(x, allow_missing=True) for x in vectors]
    for i, j in itertools.product(range(len(vectors)), repeat=2):
        x, y = vectors[i], vectors[j]
        keep = ~(np.isnan(x) | np.isnan(y))
        expected, _ = _discordance.tau_b(
            x[keep], y[keep], "asymptotic", "greater", True, False
        )
        actual = ranks[i].tau_b(ranks[j], "greater", True)
        np.testing.assert_equal(actual, (*expected[:2], keep.sum()))


@pytest.mark.parametrize("local", [False, True])
def test_reused_rank_statistics(*, local: bool) -> None:
    """Treat missing ranks separately from negative infinity in either order."""
    vectors = np.array(list(itertools.product([np.nan, -np.inf, 1], repeat=3)))
    ranks = [_discordance.KendallRanks(x, allow_missing=True) for x in vectors]
    for i, j in itertools.product(range(len(vectors)), repeat=2):
        expected, _ = _discordance.tau_b(
            vectors[i], vectors[j], "auto", "less", False, False, local
        )
        actual = ranks[i].statistics(ranks[j], "auto", "less", False, local)
        np.testing.assert_equal(actual, expected)


def test_reused_ranks_exact_after_filtering() -> None:
    """A missing tie can disappear entirely or shrink to a singleton."""
    x = np.array([np.nan, np.nan, np.nan, 2, 1, 3])
    y = np.array([np.nan, np.nan, 1, 2, 3, 4])
    first = _discordance.KendallRanks(x, allow_missing=True)
    second = _discordance.KendallRanks(y, allow_missing=True)
    with pytest.raises(ValueError, match="without ties"):
        first.statistics(second, "exact", "greater", False, False)
    expected = icikt.ici_kt(x, y, method="exact", alternative="greater")
    assert first.statistics(second, "exact", "greater", False, True) == (
        expected.tau,
        expected.pvalue,
        expected.tau_max,
        0.75,
    )


@pytest.mark.skipif(
    np.dtype(np.intp).itemsize < 8, reason="requires 64-bit indices"
)
def test_native_pair_count_limit() -> None:
    """Reject the first unsafe tie group before allocating any work arrays."""
    size = math.isqrt(np.iinfo(np.int64).max) + 2
    values = np.broadcast_to(1.0, (size,))
    with pytest.raises(OverflowError, match="int64 pair counts"):
        _discordance.tau_b(values, values, "auto", "two-sided", False, False)


def test_native_buffers() -> None:
    """Accept read-only and strided float64 views but reject other dtypes."""
    data = np.arange(8.0).reshape(4, 2)
    data.flags.writeable = False
    x, y = data.T

    statistics = _discordance.pair_statistics(x, y[::-1])
    assert statistics == (6, 0, 0, 0, 0, 0, 0, 0, 4, 4)
    with pytest.raises(ValueError, match="dtype mismatch"):
        _discordance.pair_statistics(x.astype(np.float32), y)


def test_native_distribution() -> None:
    """Match the Mahonian tails of every count for up to 40 features."""
    counts = [1]
    for size in range(41):
        if size > 1:
            counts = [
                sum(counts[max(0, k - size + 1) : k + 1])
                for k in range(len(counts) + size - 1)
            ]
        total = size * (size - 1) // 2
        tails = list(itertools.accumulate(counts))
        assert _discordance.discordant_cdf(size, -1) == 0
        assert _discordance.discordant_cdf(size, total) == 1
        for count in range(total):
            assert _discordance.discordant_cdf(size, count) == pytest.approx(
                tails[count] / math.factorial(size), rel=1e-14
            ), (size, count)


def test_native_distribution_limits() -> None:
    """Underflow to zero, and reject sizes whose pair count is unusable."""
    assert _discordance.discordant_cdf(200, 0) == 0
    with pytest.raises(ValueError, match="negative"):
        _discordance.discordant_cdf(-1, 0)
    with pytest.raises(OverflowError):
        _discordance.discordant_cdf(2**33, 0)


def test_kendall_batch_validation() -> None:
    rank = _discordance.KendallRanks(np.arange(4.0))
    short = _discordance.KendallRanks(np.arange(3.0))

    def compare(i=0, j=1, *, other=rank, outputs=1, alternative="two-sided"):
        _discordance.kendall_batch(
            (rank, other),
            np.array([i], dtype=np.intp),
            np.array([j], dtype=np.intp),
            np.empty(1),
            np.empty(outputs),
            np.empty(1, dtype=np.intp),
            alternative,
            False,
        )

    with pytest.raises(ValueError, match="alternative"):
        compare(alternative="unknown")
    with pytest.raises(ValueError, match="one entry"):
        compare(outputs=0)
    with pytest.raises(ValueError, match="same length"):
        compare(other=short)
    with pytest.raises(TypeError, match="prepared Kendall ranks"):
        compare(other=None)
    for i, j in [(-1, 0), (2, 0), (0, -1), (0, 2)]:
        with pytest.raises(IndexError, match="sample index"):
            compare(i, j)


@pytest.mark.parametrize("continuity", [False, True])
@pytest.mark.parametrize("alternative", ["less", "greater", "two-sided"])
def test_kendall_batch_reuses_buffers(alternative, *, continuity) -> None:
    """Alternate scan lengths, rank bounds, missing prefixes and joint ties."""
    data = np.array(
        [
            [1, 1, np.nan, np.nan, 2, 3, 4, np.nan],
            [0, 0, 1, 1, 0, 0, 1, 1],
            [7, 6, 5, 4, 3, 2, 1, 0],
            [1, 1, 1, 1, 1, np.nan, np.nan, 1],
            [np.nan] * 8,
            [-np.inf, 1, 1, 2, 3, 4, 5, np.inf],
        ]
    )[:, ::-1]
    data.flags.writeable = False
    samples = tuple(
        _discordance.KendallRanks(x, allow_missing=True) for x in data
    )
    pairs = list(itertools.product(range(len(samples)), repeat=2))
    first, second = np.array(pairs + pairs[::-1], dtype=np.intp).T
    tau, pvalue = np.empty((2, first.size))
    counts = np.empty(first.size, dtype=np.intp)
    _discordance.kendall_batch(
        samples, first, second, tau, pvalue, counts, alternative, continuity
    )
    for k, (i, j) in enumerate(zip(first, second, strict=True)):
        expected = samples[i].tau_b(samples[j], alternative, continuity)
        np.testing.assert_equal((tau[k], pvalue[k], counts[k]), expected)


def test_ici_batch_validation() -> None:
    rank = _discordance.KendallRanks(np.arange(3.0))

    def run(pairs, other=rank):
        _discordance.ici_batch(
            np.asarray(pairs, dtype=np.intp),
            (rank, other),
            None,
            None,
            None,
            "auto",
            "two-sided",
            False,
            True,
        )

    with pytest.raises(ValueError, match="two sample indices"):
        run([[0]])
    for i, j in [(-1, 0), (2, 0), (0, -1), (0, 2)]:
        with pytest.raises(IndexError):
            run([[i, j]])
    with pytest.raises(TypeError, match="prepared Kendall ranks"):
        run([[0, 1]], None)
    with pytest.raises(ValueError, match="same length"):
        run([[0, 1]], _discordance.KendallRanks(np.arange(4.0)))


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("method", ["auto", "asymptotic"])
def test_ici_batch_reuses_buffers(method, *, local) -> None:
    """Changing missing prefixes must not leave ranks from earlier pairs."""
    data = np.array(
        [
            [0, 1, 2, 3, 4, 5],
            [np.nan, np.nan, 2, 2, 1, 1],
            [np.nan, 2, np.nan, 1, 1, 2],
            [np.nan] * 6,
            [5, 4, 3, 2, 1, 0],
            [np.nan, np.nan, 1, 2, 3, 4],
        ]
    )[:, ::-1]
    data.flags.writeable = False
    samples = tuple(
        _discordance.KendallRanks(x, allow_missing=True) for x in data
    )
    pairs = np.array(
        list(itertools.product(range(len(samples)), repeat=2)), dtype=np.intp
    )[::-1]
    pairs.flags.writeable = False
    options = method, "greater", True, local
    expected = [samples[i].statistics(samples[j], *options) for i, j in pairs]
    actual = _discordance.ici_batch(pairs, samples, None, None, None, *options)
    np.testing.assert_equal(actual, expected)
