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
"""Count tied and discordant feature pairs and give their null distribution."""

cimport cython
from numpy cimport int64_t, intp_t

import numpy as np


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
cdef tuple _missing_first_order(const double[:] values):
    """Order features by value with missing observations first.

    Args:
        values: One-dimensional float64 buffer for one sample. Strides
            and read-only buffers are supported.

    Returns:
        A pair ``(order, missing)``. The first ``missing`` entries of
        the contiguous ``intp`` index vector give the positions of NaNs
        in input order. The remaining indices sort observed values in
        ascending order, with arbitrary order within ties.

    Raises:
        MemoryError: If the sort or its temporary arrays exhaust memory.

    Notes:
        Sorting only observed values avoids NumPy's slower sort for
        arrays containing NaNs. A complete sample needs no index mapping.
    """
    cdef:
        Py_ssize_t size = values.shape[0], missing = 0, i, j = 0, k = 0
        double[::1] observed
        intp_t[::1] positions, sorted_observed, order

    for i in range(size):
        missing += values[i] != values[i]
    if not missing:
        return np.argsort(np.asarray(values)), 0
    observed = np.empty(size - missing)
    positions = np.empty(size - missing, dtype=np.intp)
    order = np.empty(size, dtype=np.intp)
    for i in range(size):
        if values[i] != values[i]:
            order[j] = i
            j += 1
        else:
            observed[k] = values[i]
            positions[k] = i
            k += 1
    sorted_observed = np.argsort(observed)
    with nogil:
        for k in range(size - missing):
            order[missing + k] = positions[sorted_observed[k]]
    return order, missing


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
def pair_statistics(const double[:] x, const double[:] y):
    """Count discordant pairs and ties between two samples.

    NaNs in a sample tie below every observed value, including negative
    infinity. A feature missing in either sample still contributes to
    pair counts.

    Args:
        x: One-dimensional native float64 buffer with one value per
            feature. May be strided or read-only.
        y: Buffer with the same format, length and feature order as ``x``.

    Returns:
        A nine-element tuple. The first four entries count pairs and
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

    Raises:
        TypeError: If a sample does not support the buffer protocol.
        ValueError: If the lengths differ or a buffer has the wrong
            dimension, dtype or byte order.
        MemoryError: If the working arrays cannot be allocated.

    Notes:
        Assign a rank to each distinct ``y`` value, then visit features
        in ascending ``x`` order. A Fenwick tree counts earlier features
        with ``y`` rank at most the current rank. The remaining earlier
        features are discordant. Insert a whole group of equal ``x``
        values only after querying every member, so ties in either
        sample never count as discordances.

        Within each group, a counter per rank finds joint ties without
        stable sorting. Both sorts place NaNs first, so the overlap of
        their missing prefixes gives the jointly missing feature count.
        Gathering values and ranks into contiguous arrays before the
        scan improves locality. For ``n`` features the calculation takes
        ``O(n log n)`` time and ``O(n)`` extra space.

    Examples:
        >>> import numpy as np
        >>> from icikt import _discordance
        >>> x = np.array([np.nan, np.nan, 1.0, 2.0])
        >>> y = np.array([0.0, 0.0, 2.0, 1.0])
        >>> _discordance.pair_statistics(x, y)
        (1, 1, 1, 1, 18.0, 18.0, 0.0, 0.0, 2)
    """
    cdef:
        Py_ssize_t size = x.shape[0], y_missing, x_missing, start = 0
        Py_ssize_t stop, i, k, joint_missing = 0
        intp_t largest = 0, slot
        int64_t earlier = 0, discordant = 0, joint = 0
        _Ties x_ties = _Ties(0, 0, 0), y_ties = _Ties(0, 0, 0)
        intp_t[::1] y_order, y_ranks, order, ranks
        double[::1] x_by_y, values
        int64_t[::1] tree, seen

    if y.shape[0] != size:
        raise ValueError("x and y must have the same length")
    y_order, y_missing = _missing_first_order(y)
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

    order, x_missing = _missing_first_order(x_by_y)
    values = np.empty(size)
    ranks = np.empty(size, dtype=np.intp)
    tree = np.zeros(largest + 1, dtype=np.int64)
    seen = np.zeros(largest + 1, dtype=np.int64)
    with nogil:
        if y_missing:
            for k in range(x_missing):
                joint_missing += order[k] < y_missing
        for k in range(size):
            values[k] = x_by_y[order[k]]
            ranks[k] = y_ranks[order[k]]
        start = 0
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
        size - x_missing - y_missing + joint_missing,
    )


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
@cython.cdivision(True)
def discordant_cdf(int64_t size, int64_t count):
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
