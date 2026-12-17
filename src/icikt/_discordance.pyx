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
"""Count the discordant feature pairs of two samples from their ranks."""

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
