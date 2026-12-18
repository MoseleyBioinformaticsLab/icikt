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
    """Add a group of ``size`` tied features to the tie statistics."""
    ties.pairs += size * (size - 1) // 2
    ties.term += <double>size * (size - 1) * (2 * size + 5)
    ties.triples += <double>size * (size - 1) * (size - 2)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
cdef tuple _missing_first_order(const double[:] values):
    """Return a sort order with the NaNs first, and the number of NaNs.

    Only the observed values are sorted, because NumPy's fastest sort
    slows down for arrays containing NaN. Ties are in arbitrary order.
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
    """Count the feature pairs that two samples tie or order oppositely.

    NaN marks a missing value. The missing values of a sample tie with
    each other below every observed value. The features are sorted by
    ``y`` and numbered by runs of equal ``y``, then sorted by ``x``. In
    that order, each run of equal ``x`` is compared with all earlier runs
    at once. A Fenwick tree over the ``y`` ranks counts the earlier
    features whose rank is at most the feature's own, and the remaining
    earlier features are discordant with it. A run joins the tree only
    after all of its features have been compared, so ``x`` ties are never
    counted. Equal ``y`` ranks fall within the counted prefix, so ``y``
    ties are not counted either. Within a run, a counter per ``y`` rank
    finds the pairs tied in both samples, so neither sort needs to be
    stable. Both sorts put missing values first, so the missing x
    positions within the missing y prefix identify jointly missing
    features. The sort orders are gathered into contiguous arrays before
    the tree is used, which keeps memory access sequential where
    possible. Time is ``O(n log n)`` and extra space ``O(n)`` for ``n``
    features.

    Args:
        x: Values of the first sample.
        y: Values of the second sample for the same features.

    Returns:
        The numbers of discordant pairs and of pairs tied in ``x``, in
        ``y``, and in both. Then the sums over tie groups of ``t``
        features of ``t * (t - 1) * (2 * t + 5)`` for ``x`` and ``y`` and
        of ``t * (t - 1) * (t - 2)`` for ``x`` and ``y``. The pair counts
        are exact for up to about three billion features. The sums are
        doubles. The final count is the number of features observed
        in both samples.

    Raises:
        ValueError: If the samples differ in length. Cython also raises
            it for arrays that do not hold native float64 values.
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
    """Return the chance of at most ``count`` discordant pairs.

    Two independent samples without ties order their ``size`` features
    in one of ``size!`` equally likely relative orders, and the discordant
    pairs are the inversions of that order. Adding a feature to the end
    adds 0 to ``j - 1`` inversions with equal chance, where ``j`` counts
    the features so far. Each step therefore averages ``j`` shifted copies
    of the previous distribution, as a window sum over its running sum.
    The distribution is symmetric, so a ``count`` above half of the pairs
    uses the complement of the opposite tail. Only the first ``k + 1``
    probabilities are kept, where ``k`` is ``count`` or the opposite
    tail's bound, and the first features cannot reach all of them. Time
    is ``O(size k)`` and extra space ``O(k)``, so both grow with the cube
    and square of ``size`` near the middle of the distribution.

    Args:
        size: Number of features.
        count: Number of discordant pairs.

    Returns:
        The probability in double precision. Values below the smallest
        positive double become zero.

    Raises:
        ValueError: If ``size`` is negative.
        OverflowError: If the number of pairs exceeds the int64 range.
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
