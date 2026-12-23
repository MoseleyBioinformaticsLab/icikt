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
# The variance of the score in tau_b() is adapted from
# scipy.stats.kendalltau(), which is distributed under this license:
#
# Copyright (c) 2001-2002 Enthought, Inc.  2003-2019, SciPy Developers.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# 1. Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above
#    copyright notice, this list of conditions and the following
#    disclaimer in the documentation and/or other materials provided
#    with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
"""Count feature pairs and evaluate Kendall's tau-b and its null tails.

Counting discordant pairs takes ``O(n log n)`` time. ``tau_b()`` compares two
samples directly. A ``KendallRanks`` object keeps the ranking of one sample for
repeated use, and ``ici_batch()`` and ``kendall_batch()`` compare many pairs of
rankings. ``_kendall`` is the Python interface to this module.
"""

cimport cython
from libc.math cimport erfc, fabs, NAN, sqrt
from libc.stdint cimport INT32_MAX
from numpy cimport int64_t, intp_t

from icikt._pairs cimport CorrelationOutput

import numpy as np

from icikt import _results


cdef const int64_t MAX_FEATURES = 3037000500
MAX_RANK_SIZE = MAX_FEATURES


ctypedef (
    int64_t, int64_t, int64_t, int64_t, double, double, double, double,
    Py_ssize_t, Py_ssize_t
) _PairStatistics


cdef struct _Ties:
    int64_t pairs
    double term
    double triples


@cython.cdivision(True)
cdef inline void _add_group(_Ties *ties, int64_t size) noexcept nogil:
    """Accumulate the contribution of one tie group to Kendall's variance.

    Args:
        ties: Pointer to the initialized totals for one sample.
        size: Number of features in the group. Zero and one contribute
            nothing.

    Returns:
        No value. Updates the pair count and both variance sums in place.

    Notes:
        For a group of size ``t``, the pair count increases by
        ``t * (t - 1) / 2``. The two floating-point sums increase by
        ``t * (t - 1) * (2 * t + 5)`` and ``t * (t - 1) * (t - 2)``.
        The caller must keep the undivided pair product and the running
        count within the signed 64-bit range. Overflow is unchecked.
    """
    ties.pairs += size * (size - 1) // 2
    ties.term += <double>size * (size - 1) * (2 * size + 5)
    ties.triples += <double>size * (size - 1) * (size - 2)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
cdef intp_t[::1] _missing_first_order(
    const double[:] values, Py_ssize_t *prefix, const double[:] paired=None
):
    """Order features by value with missing observations first.

    Args:
        values: One-dimensional float64 buffer for one sample. Strides
            and read-only buffers are supported.
        prefix: Output pointer for the number of retained NaNs at the
            start of the order.
        paired: Aligned sample of the same length for the first local
            sort. Omit it to keep all features.

    Returns:
        A contiguous ``intp`` vector of original indices. Retained NaNs
        appear first in input order, followed by observed values in
        ascending order with arbitrary order within ties. Positions
        missing in both samples are omitted when ``paired`` is supplied.

    Raises:
        OverflowError: If too many features remain for pair counting.
        MemoryError: If the sort or its temporary arrays exhaust memory.

    Notes:
        Sorting only observed values avoids NumPy's slower sort for
        arrays containing NaNs. A complete sample needs no index mapping.
        Local filtering changes only the missing prefix, so it requires
        neither a separate mask nor copies of the two samples.
    """
    cdef:
        Py_ssize_t size = values.shape[0], missing = 0, i, j = 0, k = 0
        Py_ssize_t dropped = 0
        double[::1] observed
        intp_t[::1] positions, sorted_observed, order

    if paired is not None:
        for i in range(size):
            missing += values[i] != values[i]
            dropped += (values[i] != values[i]) & (paired[i] != paired[i])
    if size - dropped > MAX_FEATURES:
        raise OverflowError("too many features for int64 pair counts")
    if paired is None:
        for i in range(size):
            missing += values[i] != values[i]
    prefix[0] = missing - dropped
    if dropped == size:
        return np.empty(0, dtype=np.intp)
    if not missing:
        return np.asarray(values).argsort()
    observed_values = np.empty(size - missing)
    observed = observed_values
    positions = np.empty(size - missing, dtype=np.intp)
    order = np.empty(size - dropped, dtype=np.intp)
    for i in range(size):
        if values[i] != values[i]:
            if dropped and paired[i] != paired[i]:
                continue
            order[j] = i
            j += 1
        else:
            observed[k] = values[i]
            positions[k] = i
            k += 1
    sorted_observed = observed_values.argsort()
    with nogil:
        for k in range(size - missing):
            order[j + k] = positions[sorted_observed[k]]
    return order


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
cpdef _PairStatistics pair_statistics(
    const double[:] x, const double[:] y, bint local=False
):
    """Count discordant pairs and ties between two samples.

    NaNs in a sample tie below every observed value, including negative
    infinity. A feature missing in only one sample always contributes
    to pair counts.

    Args:
        x: One-dimensional native float64 buffer with one value per
            feature. May be strided or read-only.
        y: Buffer with the same format, length and feature order as ``x``.
        local: Drop features missing in both samples before counting
            pairs. By default, retain all features.

    Returns:
        A ten-element tuple. The first four entries count pairs and
        are exact up to about three billion features. The next four
        are double-precision sums over tie groups of size ``t``.

        * ``[0]`` counts discordant pairs.
        * ``[1]`` and ``[2]`` count ties in ``x`` and ``y``, respectively.
          Each includes the pairs tied in both samples.
        * ``[3]`` counts pairs tied in both samples.
        * ``[4]`` and ``[5]`` sum ``t * (t - 1) * (2 * t + 5)`` for
          ``x`` and ``y``, respectively.
        * ``[6]`` and ``[7]`` sum ``t * (t - 1) * (t - 2)`` in the same
          order.
        * ``[8]`` counts individual features observed in both samples.
        * ``[9]`` counts retained features, including one-sided NaNs.

    Raises:
        TypeError: If a sample does not support the buffer protocol.
        ValueError: If the lengths differ or a buffer has the wrong
            dimension, dtype or byte order.
        OverflowError: If the sample size permits a tie group whose
            undivided pair product exceeds the signed 64-bit range.
        MemoryError: If the working arrays cannot be allocated.

    Notes:
        Assign a rank to each distinct ``y`` value, then visit features
        in ascending ``x`` order. A Fenwick tree counts earlier features
        with ``y`` rank at most the current rank. The remaining earlier
        features are discordant. Insert a whole group of equal ``x``
        values only after querying every member, so ties in either
        sample never count as discordances.

        Within each group, a counter per rank finds joint ties without
        stable sorting. In global mode, the overlap of the two missing
        prefixes gives the jointly missing feature count. In local mode,
        the first sort excludes those features from both rankings.
        Gathering values and ranks into contiguous arrays before the
        scan improves locality. For ``n`` input features and ``r`` retained
        features, time is ``O(n + r log r)`` and extra space is ``O(r)``.

    Examples:
        >>> import numpy as np
        >>> from icikt import _discordance
        >>> x = np.array([np.nan, np.nan, 1.0, 2.0])
        >>> y = np.array([0.0, 0.0, 2.0, 1.0])
        >>> _discordance.pair_statistics(x, y)
        (1, 1, 1, 1, 18.0, 18.0, 0.0, 0.0, 2, 4)
    """
    cdef:
        Py_ssize_t size, y_missing, x_missing, start = 0
        Py_ssize_t k, joint_missing = 0
        intp_t largest = 0
        _Ties y_ties = _Ties(0, 0, 0)
        intp_t[::1] y_order, y_ranks, order, ranks
        double[::1] x_by_y, values

    if y.shape[0] != x.shape[0]:
        raise ValueError("x and y must have the same length")
    if local:
        y_order = _missing_first_order(y, &y_missing, x)
    else:
        y_order = _missing_first_order(y, &y_missing)
    size = y_order.shape[0]
    if not size:
        return 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, 0
    y_ranks = np.empty(size, dtype=np.intp)
    x_by_y = np.empty(size)
    with nogil:
        for k in range(size):
            if k == 0 or k == y_missing or (
                k > y_missing and y[y_order[k]] != y[y_order[k - 1]]
            ):
                _add_group(&y_ties, k - start)
                start = k
                largest += 1
            y_ranks[k] = largest
            x_by_y[k] = x[y_order[k]]
        _add_group(&y_ties, size - start)

    order = _missing_first_order(x_by_y, &x_missing)
    values = np.empty(size)
    ranks = np.empty(size, dtype=np.intp)
    with nogil:
        if y_missing and not local:
            for k in range(x_missing):
                joint_missing += order[k] < y_missing
        for k in range(size):
            values[k] = x_by_y[order[k]]
            ranks[k] = y_ranks[order[k]]
    return _scan(
        values, ranks, largest, y_ties, x_missing,
        size - x_missing - y_missing + joint_missing,
    )


@cython.final
cdef class _Workspace:
    """Keep scratch arrays private to one batch of ranked comparisons."""

    cdef:
        double[::1] values
        intp_t[::1] ranks
        int64_t[::1] tree, seen

    def __cinit__(self):
        """Mark both buffer pairs as unallocated until the first scan."""
        self.values = None
        self.tree = None

    cdef void reserve(self, Py_ssize_t size, intp_t largest) except *:
        """Grow the row and rank buffers independently as needed.

        Args:
            size: Upper bound on the number of retained features.
            largest: Highest possible second-sample rank, starting at one.

        Returns:
            No value. The caller fills the row buffers and clears the
            active part of the Fenwick tree before each scan.

        Raises:
            MemoryError: If the working arrays cannot be allocated.

        Notes:
            Release the smaller buffers before allocating replacements.
            The scan restores all touched joint tie counters to zero,
            including those used to recount second-sample ties.
        """
        if self.values is None or size > self.values.shape[0]:
            self.values = None
            self.ranks = None
            self.values = np.empty(size)
            self.ranks = np.empty(size, dtype=np.intp)
        if self.tree is None or largest >= self.tree.shape[0]:
            self.tree = None
            self.seen = None
            self.tree = np.empty(largest + 1, dtype=np.int64)
            self.seen = np.zeros(largest + 1, dtype=np.int64)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
cdef _PairStatistics _scan(
    const double[::1] values, const intp_t[::1] ranks, intp_t largest,
    _Ties y_ties, Py_ssize_t x_missing, Py_ssize_t complete,
    bint recount_y=False, _Workspace work=None
):
    """Count inversions and joint ties in ascending first-sample order.

    Args:
        values: Sorted first-sample values or dense ranks.
        ranks: Aligned second-sample ranks in the range 1 to largest.
        largest: Number of distinct second-sample ranks.
        y_ties: Second-sample tie totals over the retained rows, or
            zeroed totals when counting them here.
        x_missing: Length of the initial group of missing first values.
        complete: Number of rows observed in both samples.
        recount_y: Rebuild second-sample ties after pairwise deletion.
        work: Optional batch storage reserved through rank largest.

    Returns:
        Counts and variance sums in the order of pair_statistics.

    Raises:
        MemoryError: If the Fenwick tree or joint counters cannot fit.

    Notes:
        Callers supply equally long vectors within the pair count limit.
        Both rank bounds and buffer lengths are unchecked during the scan.
    """
    cdef:
        Py_ssize_t size = values.shape[0], start = 0, stop, i
        intp_t slot
        int64_t earlier = 0, discordant = 0, joint = 0
        _Ties x_ties = _Ties(0, 0, 0)
        int64_t[::1] tree, seen

    if work is None:
        tree = np.zeros(largest + 1, dtype=np.int64)
        seen = np.zeros(largest + 1, dtype=np.int64)
    else:
        tree, seen = work.tree, work.seen
    with nogil:
        if work is not None:
            tree[1:largest + 1] = 0
        if recount_y:
            for i in range(size):
                seen[ranks[i]] += 1
            for i in range(1, largest + 1):
                if seen[i] > 1:
                    _add_group(&y_ties, seen[i])
                seen[i] = 0
        while start < size:
            if start < x_missing:
                stop = x_missing
            else:
                stop = start + 1
                while stop < size and values[stop] == values[start]:
                    stop += 1
            if stop - start > 1:
                _add_group(&x_ties, stop - start)
                for i in range(start, stop):
                    joint += seen[ranks[i]]
                    seen[ranks[i]] += 1
                for i in range(start, stop):
                    seen[ranks[i]] = 0
            for i in range(start, stop):
                discordant += earlier
                slot = ranks[i]
                while slot > 0:
                    discordant -= tree[slot]
                    slot &= slot - 1
            for i in range(start, stop):
                slot = ranks[i]
                while slot <= largest:
                    tree[slot] += 1
                    slot += slot & -slot
            earlier += stop - start
            start = stop

    return (
        discordant,
        x_ties.pairs,
        y_ties.pairs,
        joint,
        x_ties.term,
        y_ties.term,
        x_ties.triples,
        y_ties.triples,
        complete,
        size,
    )


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
@cython.cdivision(True)
cpdef double discordant_cdf(int64_t size, int64_t count):
    """Compute the exact lower tail of the discordant pair count.

    Args:
        size: Number of features in each of two independent samples
            without ties.
        count: Inclusive upper bound on the number of discordant pairs.

    Returns:
        The probability of at most ``count`` discordances under a
        uniform random permutation. It is zero for negative bounds and
        one for bounds at or above ``size * (size - 1) / 2``. Very small
        probabilities can underflow to zero in double precision.

    Raises:
        TypeError: If an argument cannot be converted to an integer.
        ValueError: If ``size`` is negative.
        OverflowError: If an argument or the total number of pairs
            exceeds the signed 64-bit range.
        MemoryError: If the probability array cannot be allocated.

    Notes:
        Discordances are inversions in the relative order of the samples.
        Inserting feature ``j`` at a uniformly chosen position adds zero
        through ``j - 1`` inversions with equal probability. Differences
        of prefix sums give the moving averages of the previous
        probability mass function in place.

        Symmetry gives the upper tail from the lower tail through
        ``total - count - 1``, where ``total`` is the number of pairs.
        For the chosen bound ``k``, keeping only reachable counts through
        ``k`` takes ``O(size * (k + 1))`` time and ``O(k + 1)`` space.
        Near the midpoint these grow cubically and quadratically in ``size``.

    Examples:
        >>> from icikt import _discordance
        >>> _discordance.discordant_cdf(3, 1)
        0.5
    """
    cdef:
        int64_t total, reach, j, i
        bint upper
        double scale, cumulative = 0
        double[::1] mass

    if size < 0:
        raise ValueError("size must not be negative")
    total = (<object>size * (size - 1)) // 2
    if count < 0:
        return 0.0
    if count >= total:
        return 1.0
    upper = count > total - count
    if upper:
        count = total - count - 1
    mass = np.zeros(count + 1)
    mass[0] = 1

    with nogil:
        for j in range(2, size + 1):
            reach = count if j > count else min(count, j * (j - 1) // 2)
            scale = 1.0 / j
            for i in range(1, reach + 1):
                mass[i] += mass[i - 1]
            for i in range(reach, j - 1, -1):
                mass[i] = (mass[i] - mass[i - j]) * scale
            for i in range(min(reach, j - 1), -1, -1):
                mass[i] *= scale
        for i in range(count + 1):
            cumulative += mass[i]

    return 1 - cumulative if upper else cumulative


cdef inline double _pair_product(int64_t left, int64_t right):
    """Multiply two pair counts exactly before rounding to double.

    Args:
        left: Nonnegative pair count from the first sample.
        right: Nonnegative pair count from the second sample.

    Returns:
        The product rounded once to double precision.

    Notes:
        Two signed 32-bit counts always multiply safely in a signed
        64-bit integer. Use Python integers for larger counts to avoid
        overflow and premature rounding of the individual factors.
    """
    if left <= INT32_MAX and right <= INT32_MAX:
        return left * right
    return <object>left * right


cdef double _exact_pvalue(
    int64_t size, int64_t total, int64_t discordant, alternative
):
    """Evaluate the permutation tail for two samples without ties.

    Args:
        size: Number of retained features.
        total: Number of unordered pairs of features.
        discordant: Number of pairs ordered oppositely.
        alternative: Validated direction of the test.

    Returns:
        The inclusive one-sided probability or twice the smaller tail,
        capped at one for a two-sided test.

    Raises:
        MemoryError: If the permutation distribution cannot be allocated.

    Notes:
        Reversing one ordering exchanges concordance and discordance,
        so the same lower-tail calculation serves both directions.
    """
    if alternative == "greater":
        return discordant_cdf(size, discordant)
    if alternative == "less":
        return discordant_cdf(size, total - discordant)
    return min(
        1.0, 2 * discordant_cdf(size, min(discordant, total - discordant))
    )


cdef double _normal_pvalue(double z_score, alternative):
    """Evaluate the normal tail of a standardized Kendall score.

    Args:
        z_score: Signed score after any continuity correction, divided
            by its null standard deviation.
        alternative: Validated direction of the test.

    Returns:
        The lower, upper or two-sided normal probability.

    Notes:
        The complementary error function evaluates small tail areas
        directly, avoiding subtraction from one.
    """
    if alternative == "less":
        return erfc(-z_score / sqrt(2.0)) / 2
    if alternative == "greater":
        return erfc(z_score / sqrt(2.0)) / 2
    return erfc(fabs(z_score) / sqrt(2.0))


def tau_b(
    const double[:] x, const double[:] y, method, alternative,
    bint continuity, bint diagnostics, bint local=False
):
    """Compute Kendall's tau-b and inference from one pass of pair counting.

    Args:
        x: One-dimensional native float64 buffer of features.
            NaNs tie below all observed values.
        y: Buffer of the same format, length and feature order as ``x``.
        method: Validated choice of ``"auto"``, ``"exact"`` or
            ``"asymptotic"``.
        alternative: Validated choice of ``"two-sided"``, ``"less"``
            or ``"greater"``.
        continuity: Move a nonzero asymptotic score one unit toward zero.
        diagnostics: Include counts, scores and the selected test.
        local: Exclude jointly missing features from the counts,
            completeness denominator and sample size used for inference.

    Returns:
        A pair containing ``(tau, pvalue, tau_max, completeness)`` and
        either an ``ICIKtDiagnostics`` instance or ``None``. If either
        sample has fewer than two ranks, all four statistics are NaN
        and the counts remain available.

    Raises:
        TypeError: If a sample does not support the buffer protocol.
        ValueError: If the buffers are incompatible or an exact test is
            requested for a defined coefficient with ties.
        OverflowError: If there are too many features for pair counting.
        MemoryError: If the working arrays cannot be allocated.

    Notes:
        The numerator of tau-b is concordant minus discordant pairs.
        Its upper bound replaces the difference with their sum and
        keeps both marginal tie counts fixed. Only the normal test and
        the optional diagnostics require the tie-adjusted variance.

    Examples:
        >>> import numpy as np
        >>> from icikt import _discordance
        >>> x = np.arange(3.0)
        >>> stats, details = _discordance.tau_b(
        ...     x, x[::-1], "auto", "two-sided", False, True
        ... )
        >>> stats[0], details.discordant, details.method
        (-1.0, 3, 'exact')
    """
    return _inference(
        pair_statistics(x, y, local),
        method, alternative, continuity, diagnostics,
    )


@cython.cdivision(True)
cdef tuple _inference(
    _PairStatistics counts, method, alternative,
    bint continuity, bint diagnostics
):
    """Evaluate tau-b and its null tail from retained feature counts.

    Args:
        counts: Pair counts and tie corrections from pair_statistics.
        method: Validated test selection.
        alternative: Validated direction of the test.
        continuity: Correct the asymptotic score toward zero.
        diagnostics: Include intermediate counts and test statistics.

    Returns:
        The four statistics and optional diagnostics described by tau_b.

    Raises:
        ValueError: If a defined coefficient has ties in an exact test.
        MemoryError: If the exact distribution cannot be allocated.
    """
    cdef:
        int64_t size, total
        int64_t discordant, x_ties, y_ties, joint, comparable, score, adjusted
        Py_ssize_t complete
        double x_term, y_term, x_triples, y_triples, normalization, m
        double variance = NAN, z_score = NAN, tau, p_value
        bint untied, exact

    (
        discordant, x_ties, y_ties, joint, x_term, y_term,
        x_triples, y_triples, complete, size,
    ) = counts
    total = size * (size - 1) // 2
    comparable = total - x_ties - y_ties + joint
    score = comparable - 2 * discordant
    adjusted = score
    selected = None

    if total == x_ties or total == y_ties:
        statistics = (NAN, NAN, NAN, NAN)
    else:
        normalization = sqrt(_pair_product(total - x_ties, total - y_ties))
        tau = min(1.0, max(-1.0, score / normalization))
        untied = x_ties == 0 and y_ties == 0
        if method == "exact" and not untied:
            raise ValueError(
                "The exact test requires samples without ties. "
                "Use method 'auto' or 'asymptotic'."
            )
        exact = method == "exact" or (
            method == "auto"
            and untied
            and (size <= 33 or min(discordant, total - discordant) <= 1)
        )
        if not exact or diagnostics:
            m = size * (size - 1.0)
            variance = (m * (2 * size + 5) - x_term - y_term) / 18
            variance += 2 * _pair_product(x_ties, y_ties) / m
            if x_triples and y_triples:
                variance += x_triples * y_triples / (9 * m * (size - 2))
            if not exact and continuity and score:
                adjusted += -1 if score > 0 else 1
            z_score = adjusted / sqrt(variance)
        if exact:
            selected = "exact"
            p_value = _exact_pvalue(size, total, discordant, alternative)
        else:
            selected = "asymptotic"
            p_value = _normal_pvalue(z_score, alternative)
        statistics = (
            tau, p_value, comparable / normalization, complete / <double>size
        )

    if not diagnostics:
        return statistics, None
    return statistics, _results.ICIKtDiagnostics(
        retained=size,
        complete=complete,
        total_pairs=total,
        concordant=comparable - discordant,
        discordant=discordant,
        x_ties=x_ties,
        y_ties=y_ties,
        joint_ties=joint,
        score=score,
        adjusted_score=adjusted,
        variance=variance,
        z_score=z_score,
        method=selected,
    )


@cython.final
cdef class KendallRanks:
    """Retain a sample's order, dense ranks and marginal tie corrections.

    NaNs share the lowest rank when allowed. Removing jointly missing
    rows changes only the size of that tie group in each sample.
    """

    cdef:
        intp_t[::1] order, ranks
        intp_t largest
        Py_ssize_t missing
        _Ties ties

    @cython.boundscheck(False)
    @cython.wraparound(False)
    def __cinit__(
        self, const double[:] values not None, bint allow_missing=False
    ):
        """Rank one sample in its original feature order.

        Args:
            values: Native float64 vector, possibly strided or read-only.
            allow_missing: Store NaNs below negative infinity so ICI
                comparisons can retain them and ordinary Kendall
                comparisons can skip them.

        Raises:
            ValueError: If the format is wrong or NaNs are disallowed
                and present.
            OverflowError: If the sample is too long for pair counting.
            MemoryError: If sorting or allocating ranks fails.
        """
        cdef Py_ssize_t size = values.shape[0], k, start = 0

        self.order = _missing_first_order(values, &self.missing)
        if self.missing and not allow_missing:
            raise ValueError("Kendall ranks require complete observations")
        self.ranks = np.empty(size, dtype=np.intp)
        with nogil:
            for k in range(size):
                if k == 0 or k == self.missing or (
                    k > self.missing
                    and values[self.order[k]] != values[self.order[k - 1]]
                ):
                    _add_group(&self.ties, k - start)
                    start = k
                    self.largest += 1
                self.ranks[self.order[k]] = self.largest
            _add_group(&self.ties, size - start)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cdef _Ties _retained_ties(self, Py_ssize_t dropped) noexcept nogil:
        """Recalculate marginal ties after shortening the missing prefix.

        Args:
            dropped: Number of jointly missing rows to omit, at most
                the length of this sample's missing prefix.

        Returns:
            Pair count and variance sums for the remaining groups.

        Notes:
            Accumulate in rank order to match an independent sort even
            when large groups make the variance sums inexact in float64.
        """
        cdef:
            Py_ssize_t k, start = self.missing, size = self.order.shape[0]
            _Ties ties = _Ties(0, 0, 0)

        if not dropped:
            return self.ties
        _add_group(&ties, self.missing - dropped)
        for k in range(start + 1, size):
            if self.ranks[self.order[k]] != self.ranks[self.order[k - 1]]:
                _add_group(&ties, k - start)
                start = k
        _add_group(&ties, size - start)
        return ties

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cdef _PairStatistics _counts(
        self, KendallRanks other, bint local, _Workspace work=None
    ):
        """Gather aligned dense ranks for one discordance scan.

        Args:
            other: Second sample in the same original feature order.
            local: Drop jointly missing rows before counting ties.
            work: Optional batch storage for the aligned ranks and scan.

        Returns:
            Counts and variance sums in the order of pair_statistics.

        Raises:
            ValueError: If the numbers of rows differ.
            MemoryError: If the working arrays cannot be allocated.

        Notes:
            Jointly missing rows belong to the first sample's missing
            prefix and have rank one in the second sample if it has any
            missing values. After filtering, the tree can leave rank one
            unused. Dense ranks fit exactly in float64 under the pair
            count limit. A self-comparison has only concordances and
            joint ties, so it needs no tree.
        """
        cdef:
            Py_ssize_t size = self.order.shape[0], k, joint = 0, dropped = 0
            Py_ssize_t complete = size - self.missing
            double[::1] values
            intp_t[::1] ranks
            _Ties ties

        if other.order.shape[0] != size:
            raise ValueError("samples must have the same length")
        if self is other:
            if local:
                dropped = self.missing
            ties = self._retained_ties(dropped)
            return (
                0, ties.pairs, ties.pairs, ties.pairs, ties.term, ties.term,
                ties.triples, ties.triples, complete, size - dropped,
            )

        if work is None:
            values = np.empty(size)
            ranks = np.empty(size, dtype=np.intp)
        else:
            work.reserve(size, other.largest)
            values, ranks = work.values[:size], work.ranks[:size]
        with nogil:
            for k in range(self.missing):
                if other.missing and other.ranks[self.order[k]] == 1:
                    joint += 1
                    if local:
                        dropped += 1
                        continue
                ranks[k - dropped] = other.ranks[self.order[k]]
            for k in range(self.missing, size):
                values[k - dropped] = self.ranks[self.order[k]]
                ranks[k - dropped] = other.ranks[self.order[k]]
            ties = other._retained_ties(dropped)
        complete -= other.missing - joint
        if dropped:
            values = values[:size - dropped]
            ranks = ranks[:size - dropped]
        return _scan(
            values, ranks, other.largest, ties, self.missing - dropped,
            complete, False, work,
        )

    def statistics(
        self, KendallRanks other not None, method, alternative,
        bint continuity, bint local
    ):
        """Evaluate ICI Kendall statistics from reusable sample orders.

        Args:
            other: Second sample over the same original feature rows.
            method: Validated inference method.
            alternative: Validated direction of the test.
            continuity: Correct the asymptotic score toward zero.
            local: Exclude rows missing from both samples.

        Returns:
            Tau-b, p-value, maximum tau and completeness, all NaN if
            either retained sample has fewer than two ranks.

        Raises:
            ValueError: If lengths differ or a defined coefficient has
                ties in an exact test.
            MemoryError: If the scan or inference exhausts memory.
        """
        return _inference(
            self._counts(other, local), method, alternative, continuity, False
        )[0]

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cdef _PairStatistics _complete_counts(
        self, KendallRanks other, _Workspace work=None
    ):
        """Count pairs using only rows observed in both samples.

        Args:
            other: Second sample in the same original feature order.
            work: Optional batch storage for the aligned ranks and scan.

        Returns:
            Counts and variance sums in the order of pair_statistics.
            Both row counts equal the number of complete observations.

        Raises:
            ValueError: If the numbers of rows differ.
            MemoryError: If the working arrays cannot be allocated.

        Notes:
            Skip the missing prefix of the first ordering and omit rows
            whose second rank represents a NaN. The remaining ranks can
            have gaps without changing order or equality. The scan
            reconstructs second-sample tie groups in rank order only
            when observed ties are possible.
        """
        cdef:
            Py_ssize_t size = self.order.shape[0], count = 0, k, row, capacity
            intp_t rank
            double[::1] values
            intp_t[::1] ranks
            _Ties ties = _Ties(0, 0, 0)
            bint tied

        if self is other or not (self.missing or other.missing):
            return self._counts(other, True, work)
        if other.order.shape[0] != size:
            raise ValueError("samples must have the same length")
        capacity = size - max(self.missing, other.missing)
        if not capacity:
            return 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, 0
        if work is None:
            values = np.empty(capacity)
            ranks = np.empty(capacity, dtype=np.intp)
        else:
            work.reserve(capacity, other.largest)
            values, ranks = work.values, work.ranks
        with nogil:
            for k in range(self.missing, size):
                row = self.order[k]
                rank = other.ranks[row]
                if other.missing and rank == 1:
                    continue
                values[count] = self.ranks[row]
                ranks[count] = rank
                count += 1
        tied = other.largest - (other.missing > 0) < size - other.missing
        return _scan(
            values[:count], ranks[:count], other.largest, ties, 0, count,
            tied, work,
        )

    def tau_b(self, KendallRanks other not None, alternative, bint continuity):
        """Compare two aligned samples after pairwise deletion.

        Args:
            other: Second sample ranked over the same rows.
            alternative: Validated direction of the test.
            continuity: Correct the asymptotic score toward zero.

        Returns:
            Kendall's tau-b, the tie-adjusted asymptotic p-value and
            the number of jointly observed rows. Both statistics are
            NaN if either retained sample has fewer than two ranks.

        Raises:
            ValueError: If the numbers of rows differ.
            MemoryError: If the working arrays cannot be allocated.
        """
        cdef _PairStatistics counts = self._complete_counts(other)
        statistics, _ = _inference(
            counts, "asymptotic", alternative, continuity, False
        )
        return statistics[0], statistics[1], counts[9]


def kendall_batch(
    tuple samples not None,
    const intp_t[:] first not None,
    const intp_t[:] second not None,
    coefficients,
    pvalues,
    counts,
    alternative,
    bint continuity,
    compared=None,
):
    """Compute ordinary Kendall tests in selection order.

    Args:
        samples: Tuple of KendallRanks over the same feature rows.
        first: First sample index of each comparison.
        second: Corresponding second sample indices.
        coefficients: Contiguous float64 output for tau-b.
        pvalues: Contiguous float64 output for asymptotic probabilities.
        counts: Contiguous intp output for complete observation counts.
        alternative: One of "two-sided", "less" and "greater".
        continuity: Move a nonzero score one unit toward zero.
        compared: Optional boolean selection mask for matrix outputs.

    Returns:
        No value. Fills both triangles or table rows. Pairs with fewer than
        two distinct retained ranks in either sample keep their counts
        and receive NaN for both statistics.

    Raises:
        TypeError: If a selected sample is not a KendallRanks instance.
        ValueError: If shapes disagree or the alternative is invalid.
        IndexError: If a sample index is outside the tuple.
        MemoryError: If allocating the working arrays fails.

    Notes:
        Each pair retains only rows observed in both samples. Rank
        gathering and inversion counting release the GIL. For p pairs
        of n features, the batch takes O(p n log n) time and O(n)
        additional space. Self-comparisons need no scan buffers.

    Examples:
        >>> import numpy as np
        >>> from icikt import _discordance
        >>> x = np.arange(3.0)
        >>> samples = tuple(map(_discordance.KendallRanks, (x, x[::-1])))
        >>> i = np.array([0], dtype=np.intp)
        >>> tau, p, n = np.empty(1), np.empty(1), np.empty_like(i)
        >>> _discordance.kendall_batch(
        ...     samples, i, i + 1, tau, p, n, "two-sided", False
        ... )
        >>> tau.tolist(), n.tolist()
        ([-1.0], [3])
    """
    cdef:
        CorrelationOutput output
        Py_ssize_t k, i, j, size = len(samples), length = first.shape[0]
        KendallRanks left, right
        _Workspace work = _Workspace()
        _PairStatistics retained

    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("invalid alternative")
    if second.shape[0] != length:
        raise ValueError("expected one entry per comparison")
    output = CorrelationOutput(
        size, length, coefficients, pvalues, counts, compared
    )
    for k in range(length):
        i, j = first[k], second[k]
        if i < 0 or i >= size or j < 0 or j >= size:
            raise IndexError("sample index out of bounds")
        left, right = samples[i], samples[j]
        if left is None or right is None:
            raise TypeError("expected prepared Kendall ranks")
        retained = left._complete_counts(right, work)
        statistics, _ = _inference(
            retained, "asymptotic", alternative, continuity, False
        )
        output.store(k, i, j, statistics[0], statistics[1], retained[9])


def ici_batch(
    const intp_t[:, :] pairs not None,
    tuple samples,
    rank,
    repeated,
    direct,
    method,
    alternative,
    bint continuity,
    bint local,
):
    """Evaluate an ordered batch of information-content-informed comparisons.

    Args:
        pairs: Two-column matrix of nonnegative sample indices.
        samples: Complete tuple of prepared rankings for an exhaustive
            serial call, or None to look up selected samples on demand.
        rank: Callable providing a ranking by index for on-demand calls.
        repeated: Flags for samples eligible for the rank cache, or
            None if every sample is eligible.
        direct: Callable comparing two indices without caching either
            sample when neither ranking can be reused.
        method: Validated choice of "auto", "exact" or "asymptotic".
        alternative: Validated choice of "two-sided", "less" or "greater".
        continuity: Move a nonzero asymptotic score one unit toward zero.
        local: Drop jointly missing features before counting pairs.

    Returns:
        A list of (tau, p-value, maximum tau, completeness) tuples in
        input order. Undefined comparisons give four NaNs.

    Raises:
        TypeError: If a lookup does not supply a KendallRanks instance.
        IndexError: If a sample index is outside the input.
        ValueError: If the index matrix lacks two columns, sample lengths
            differ or an exact test encounters ties in a defined pair.
        MemoryError: If the working arrays or exact distribution cannot fit.

    Notes:
        Scratch arrays belong to this invocation. Gathering ranks and
        counting inversions release the GIL. Each ranked comparison of
        n features needs O(n log n) time and O(n) scratch space before
        inference. A self-comparison uses only one ranking. On-demand
        lookups preserve the caller's eviction order across batches.

    Examples:
        >>> import numpy as np
        >>> from icikt import _discordance
        >>> x = np.arange(3.0)
        >>> ranks = tuple(map(_discordance.KendallRanks, (x, x[::-1])))
        >>> _discordance.ici_batch(
        ...     np.array([[0, 1]], dtype=np.intp), ranks, None, None, None,
        ...     "auto", "two-sided", False, False
        ... )
        [(-1.0, 0.3333333333333333, 1.0, 1.0)]
    """
    cdef:
        Py_ssize_t k, i, j
        KendallRanks left, right
        _Workspace work = _Workspace()
        list results = []

    if pairs.shape[1] != 2:
        raise ValueError("expected two sample indices per comparison")
    for k in range(pairs.shape[0]):
        i, j = pairs[k, 0], pairs[k, 1]
        if i < 0 or j < 0:
            raise IndexError("sample index out of bounds")
        if samples is not None:
            left, right = samples[i], samples[j]
        elif i != j and repeated is not None and not (
            repeated[i] or repeated[j]
        ):
            results.append(direct(i, j))
            continue
        else:
            left = rank(i)
            right = left if i == j else rank(j)
        if left is None or right is None:
            raise TypeError("expected prepared Kendall ranks")
        results.append(_inference(
            left._counts(right, local, work), method, alternative,
            continuity, False,
        )[0])
        del left, right
    return results
