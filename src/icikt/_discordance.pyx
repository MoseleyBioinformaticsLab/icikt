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
"""Count discordant feature pairs and give their null distribution."""

cimport cython
from numpy cimport int64_t, intp_t

import numpy as np


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
def count_discordant(const intp_t[::1] x, const intp_t[::1] y):
    """Count the feature pairs that the two samples order oppositely.

    A pair is discordant when one feature has the smaller ``x`` rank and
    the larger ``y`` rank. Pairs tied in ``x``, in ``y``, or in both are
    not discordant.

    The features arrive in ascending ``x`` order, so each run of equal
    ``x`` ranks follows every feature with a smaller one. Each feature in
    a run is compared with all earlier runs at once. A Fenwick tree over
    ``y`` ranks counts the earlier features whose ``y`` rank is at most
    the feature's own, and the remaining earlier features are discordant
    with it. A run joins the tree only after all of its features have
    been compared, so ``x`` ties are never counted. Equal ``y`` ranks fall
    within the counted prefix, so ``y`` ties are not counted either. The
    order within a run does not matter. Time is ``O(n log r)`` and extra
    space ``O(r)`` for ``n`` features and largest ``y`` rank ``r``.

    Args:
        x: Ranks of the first sample in ascending order.
        y: Ranks of the second sample for the same features, each between
            1 and the number of features.

    Returns:
        The number of discordant pairs, exact for up to ``2**32`` features.

    Raises:
        ValueError: If the samples differ in length, ``x`` is not in
            ascending order, or a ``y`` rank is out of range. Cython also
            raises it for arrays that are not C-contiguous ``numpy.intp``.
    """
    cdef:
        Py_ssize_t size = x.shape[0], start = 0, stop, i
        int64_t largest = 0, slot, earlier = 0, discordant = 0
        int64_t[::1] tree

    if y.shape[0] != size:
        raise ValueError("x and y must have the same length")
    for i in range(size):
        if i and x[i] < x[i - 1]:
            raise ValueError("x must be in ascending order")
        if not 1 <= y[i] <= size:
            raise ValueError("y ranks must be between 1 and the length")
        largest = max(largest, y[i])
    tree = np.zeros(largest + 1, dtype=np.int64)

    with nogil:
        while start < size:
            stop = start
            while stop < size and x[stop] == x[start]:
                discordant += earlier
                slot = y[stop]
                while slot > 0:
                    discordant -= tree[slot]
                    slot &= slot - 1
                stop += 1
            for i in range(start, stop):
                slot = y[i]
                while slot <= largest:
                    tree[slot] += 1
                    slot += slot & -slot
            earlier += stop - start
            start = stop

    return discordant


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
