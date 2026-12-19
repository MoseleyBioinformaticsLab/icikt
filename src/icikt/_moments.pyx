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
"""Compute Pearson and Spearman correlations and their probabilities."""

cimport cython
cimport numpy as cnp
from libc.math cimport (
    copysign, erfc, exp, fabs, frexp, isfinite, ldexp, log, log1p, NAN, sqrt
)

import numpy as np


cdef enum:
    BLOCK = 16
    RANK_BLOCK = 512
    EXACT_LIMIT = 9


cdef const double NEGLIGIBLE = 2.0 ** -56


cdef struct _Sum:
    double value
    double error


cdef inline void _add(_Sum *total, double term) noexcept nogil:
    """Add a term with Kahan compensation."""
    cdef double adjusted = term - total.error
    cdef double updated = total.value + adjusted
    total.error = (updated - total.value) - adjusted
    total.value = updated


cdef struct _Center:
    double scale
    double origin
    double mean


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef _Center _center(const double[:] values) noexcept nogil:
    """Keep the mean relative to a scaled observation to retain small gaps.

    Clamp the power of two to a normal double. Even the smallest subnormal
    then scales to at least 2**-51 if it is the largest magnitude, and the
    largest finite double scales below four.
    """
    cdef:
        Py_ssize_t i, start, size = values.shape[0]
        double largest = 0.0, scale, origin, subtotal
        int exponent
        _Sum total = _Sum(0, 0)

    for i in range(size):
        if not isfinite(values[i]):
            return _Center(0, 0, 0)
        largest = max(largest, fabs(values[i]))
    frexp(largest, &exponent)
    scale = ldexp(1.0, max(-1022, min(1023, -exponent)))
    origin = values[0] * scale
    for start from 0 <= start < size by BLOCK:
        subtotal = 0.0
        for i in range(start, min(start + BLOCK, size)):
            subtotal += values[i] * scale - origin
        _add(&total, subtotal)
    return _Center(scale, origin, total.value / size)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef double _coefficient(const double[:] x, const double[:] y) noexcept nogil:
    """Accumulate both sums of squares and the cross product in one pass.

    Near either endpoint, half the squared distance between unit vectors
    gives the gap from perfect correlation without subtracting large sums.
    """
    cdef:
        Py_ssize_t i, start, size = x.shape[0]
        double sum_xx, sum_yy, sum_xy, subtotal
        _Center left = _center(x)
        _Center right = _center(y)
        _Sum xx = _Sum(0, 0), yy = _Sum(0, 0), xy = _Sum(0, 0)
        _Sum distance = _Sum(0, 0)
        double a, b, rho, sx, sy, difference

    if not left.scale or not right.scale:
        return NAN
    for start from 0 <= start < size by BLOCK:
        sum_xx = sum_yy = sum_xy = 0.0
        for i in range(start, min(start + BLOCK, size)):
            a = (x[i] * left.scale - left.origin) - left.mean
            b = (y[i] * right.scale - right.origin) - right.mean
            sum_xx += a * a
            sum_yy += b * b
            sum_xy += a * b
        _add(&xx, sum_xx)
        _add(&yy, sum_yy)
        _add(&xy, sum_xy)
    if not xx.value or not yy.value:
        return NAN
    rho = xy.value / sqrt(xx.value * yy.value)
    if fabs(rho) <= 0.75:
        return rho
    sx = 1.0 / sqrt(xx.value)
    sy = copysign(1.0 / sqrt(yy.value), rho)
    for start from 0 <= start < size by BLOCK:
        subtotal = 0.0
        for i in range(start, min(start + BLOCK, size)):
            a = (x[i] * left.scale - left.origin) - left.mean
            b = (y[i] * right.scale - right.origin) - right.mean
            difference = a * sx - b * sy
            subtotal += difference * difference
        _add(&distance, subtotal)
    return copysign(1.0 - 0.5 * distance.value, rho)


def pearson(const double[:] x, const double[:] y):
    """Return the correlation of two equal-length float64 vectors.

    Leave both samples unchanged. Return NaN for constant or nonfinite
    samples and for fewer than three observations. The calculation takes
    linear time and constant extra space.
    """
    cdef double rho
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same length")
    if x.shape[0] < 3:
        return NAN
    with nogil:
        rho = _coefficient(x, y)
    return rho


ctypedef fused _Number:
    float
    double
    cnp.longdouble_t
    cnp.int8_t
    cnp.uint8_t
    cnp.int16_t
    cnp.uint16_t
    cnp.int32_t
    cnp.uint32_t
    cnp.int64_t
    cnp.uint64_t


@cython.boundscheck(False)
@cython.wraparound(False)
cdef tuple _midranks(const _Number[:] values, const cnp.intp_t[::1] order):
    """Scatter the centered mean of each run of equal ranks to its positions."""
    cdef:
        Py_ssize_t size = values.shape[0], start = 0, stop, i
        _Number value, last = values[order[size - 1]]
        double[::1] ranks
        double rank
        bint tied = False

    if values[order[0]] == last:
        return None, True
    if _Number is float or _Number is double or _Number is cnp.longdouble_t:
        if last != last:
            return None, True

    result = np.empty(size)
    ranks = result
    with nogil:
        while start < size:
            value = values[order[start]]
            stop = start + 1
            while stop < size and values[order[stop]] == value:
                stop += 1
            tied |= stop - start > 1
            rank = (start - size + stop) * 0.5
            for i in range(start, stop):
                ranks[order[i]] = rank
            start = stop
    return result, tied


def midranks(sample):
    """Return centered average ranks and whether any observations tie.

    Sort the indices and assign each run of equal values its average
    rank minus the sample mean rank. NumPy's stable sort is faster for
    one- and two-byte integers. Only float16 needs widening to float32.
    Constant samples and samples containing NaN have no ranks. Time is
    O(n log n) and extra space O(n).
    """
    cdef:
        cnp.ndarray values = np.asarray(sample)
        int dtype
        Py_ssize_t width
        cnp.NPY_SORTKIND kind = cnp.NPY_QUICKSORT
        const cnp.intp_t[::1] order

    if values.ndim != 1 or not (
        cnp.PyArray_ISFLOAT(values) or cnp.PyArray_ISINTEGER(values)
    ):
        raise ValueError("expected a numeric vector")
    if values.shape[0] < 2:
        return None, True

    if cnp.PyArray_TYPE(values) == cnp.NPY_FLOAT16:
        values = values.astype(np.float32)
    elif not cnp.PyArray_ISBEHAVED_RO(values):
        values = values.astype(values.dtype.newbyteorder("="))
    width = cnp.PyArray_ITEMSIZE(values)
    if width <= 2:
        kind = cnp.NPY_MERGESORT
    order = cnp.PyArray_ArgSort(values, 0, kind)

    dtype = cnp.PyArray_TYPE(values)
    if dtype == cnp.NPY_DOUBLE:
        return _midranks[double](values, order)
    if dtype == cnp.NPY_FLOAT:
        return _midranks[float](values, order)
    if dtype == cnp.NPY_LONGDOUBLE:
        return _midranks[cnp.longdouble_t](values, order)
    if cnp.PyArray_ISUNSIGNED(values):
        if width == 1:
            return _midranks[cnp.uint8_t](values, order)
        if width == 2:
            return _midranks[cnp.uint16_t](values, order)
        if width == 4:
            return _midranks[cnp.uint32_t](values, order)
        return _midranks[cnp.uint64_t](values, order)
    if width == 1:
        return _midranks[cnp.int8_t](values, order)
    if width == 2:
        return _midranks[cnp.int16_t](values, order)
    if width == 4:
        return _midranks[cnp.int32_t](values, order)
    return _midranks[cnp.int64_t](values, order)


@cython.boundscheck(False)
@cython.wraparound(False)
def rank_products(const double[::1] x, const double[::1] y, bint tied):
    """Return the rank cross product and optionally the product of the norms.

    Centered rank products are multiples of 1/4 bounded in magnitude by
    size²/4. A block sums exactly when its length times size² is at most
    2**53. Use four independent sums per block and compensate for
    rounding between blocks.

    Untied samples have known norms, so normally return None for their
    product. If blocks can round, compute the norms in the same order
    as the cross product to preserve perfect correlations.
    """
    cdef:
        Py_ssize_t size = x.shape[0], end = size - size % 4
        Py_ssize_t start, stop, i, j
        double a, b
        bint norms = tied or RANK_BLOCK * <double>size * size > 2.0 ** 53
        double[4] cross, left, right
        _Sum xy = _Sum(0, 0), xx = _Sum(0, 0), yy = _Sum(0, 0)

    if y.shape[0] != size:
        raise ValueError("x and y must have the same length")
    with nogil:
        for start from 0 <= start < end by RANK_BLOCK:
            stop = min(start + RANK_BLOCK, end)
            for j in range(4):
                cross[j] = left[j] = right[j] = 0.0
            for i in range(start, stop, 4):
                for j in range(4):
                    a = x[i + j]
                    b = y[i + j]
                    cross[j] += a * b
                    if norms:
                        left[j] += a * a
                        right[j] += b * b
            _add(&xy, (cross[0] + cross[1]) + (cross[2] + cross[3]))
            if norms:
                _add(&xx, (left[0] + left[1]) + (left[2] + left[3]))
                _add(&yy, (right[0] + right[1]) + (right[2] + right[3]))
        for i in range(end, size):
            _add(&xy, x[i] * y[i])
            if norms:
                _add(&xx, x[i] * x[i])
                _add(&yy, y[i] * y[i])

    return xy.value, sqrt(xx.value * yy.value) if norms else None


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def spearman_cdf(int size):
    """Tabulate the exact lower tail of the squared rank distance.

    Half the distance is the sum of the rank gaps over inversions.
    Swapping an adjacent inverted pair removes its gap from that sum
    and twice its gap from the squared distance.

    Count permutations of each subset by this half-distance. Appending
    a rank adds the sum of its gaps to the larger ranks in the subset.
    Scanning ranks downwards increases this shift by one per larger
    rank at each step. Track the largest reachable half-distance to
    skip empty bins. All counts are bounded by 9!. Each even distance
    shares its cumulative probability with the following odd distance.
    """
    cdef:
        int width, subset, previous, rank, bit, shift, larger, k
        int total = 1, cumulative = 0
        int[1 << EXACT_LIMIT] reach
        cnp.uint32_t[:, ::1] counts
        object probability

    if not 3 <= size <= EXACT_LIMIT:
        raise ValueError("exact Spearman probabilities require 3 to 9 ranks")
    width = size * (size * size - 1) // 6 + 1
    counts = np.zeros((1 << size, width), dtype=np.uint32)
    counts[0, 0] = 1
    reach[0] = 0
    with nogil:
        for subset in range(1, 1 << size):
            larger = shift = 0
            reach[subset] = 0
            for rank in range(size - 1, -1, -1):
                bit = 1 << rank
                if subset & bit:
                    previous = subset ^ bit
                    for k in range(reach[previous] + 1):
                        counts[subset, k + shift] += counts[previous, k]
                    reach[subset] = max(reach[subset], reach[previous] + shift)
                    larger += 1
                shift += larger
        for k in range(2, size + 1):
            total *= k

    probabilities = []
    for k in range(width):
        cumulative += counts[(1 << size) - 1, k]
        probability = cumulative / <double>total
        probabilities.append(probability)
        if k + 1 < width:
            probabilities.append(probability)
    return tuple(probabilities)


@cython.cdivision(True)
def spearman_as89(int size, int distance):
    """Approximate the inclusive lower tail of the squared rank distance.

    Best and Roberts, Algorithm AS 89 (1975), doi:10.2307/2347111.
    Distances are even, so the boundary lies one unit above the observed
    distance. Evaluate the Edgeworth polynomials in Horner form.
    """
    cdef:
        double scale, z, q, first, second, third
        double correction, normal, probability

    if not EXACT_LIMIT < size <= 1290:
        raise ValueError("AS 89 requires 10 to 1290 ranks")
    scale = size * (<double>size * size - 1) / 6
    if not 0 <= distance <= 2 * scale or distance % 2:
        raise ValueError("invalid squared rank distance")
    if distance == 2 * scale:
        return 1.0
    with nogil:
        z = (distance + 1.0 - scale) * sqrt(size - 1) / scale
        q = z * z
        first = 0.2274 - 0.0758 * q
        second = 0.2531 + q * (0.1033 + q * (-0.0879 + q * 0.0072))
        third = -0.0831 + q * (0.0131 - q * 0.00046)
        third = 0.1745 + q * (0.3932 + q * (-0.0151 + q * third))
        correction = (first + (second + third / size) / size) / size
        normal = erfc(-z / sqrt(2.0)) / 2
        probability = normal - z * exp(-q / 2) * correction
    return min(1.0, max(0.0, probability))


@cython.cdivision(True)
cdef double _central(double square, double df) noexcept nogil:
    """Expand the central integral after factoring out r (1 - r²) ** (df/2)."""
    cdef:
        double term = 1.0, order = 1.0
        _Sum total = _Sum(1, 0)

    while term > NEGLIGIBLE:
        term *= square * (df + 2 * order - 1) / (2 * order + 1)
        _add(&total, term)
        order += 1
    return total.value


@cython.cdivision(True)
cdef double _tail(double odds, double df) noexcept nogil:
    """Sum differences between successive continued fraction convergents.

    Let J(k) integrate (u - r) ** k against the unnormalized density
    from r to 1. Integration by parts gives the recurrence
    k (1 - r²) J(k - 1) = (df + 2k) r J(k) + (df + k) J(k + 1).
    Substituting successive ratios into r J(0) + J(1) = (1 - r²) ** (df/2)
    / df gives a fraction with positive numerators. Its convergents
    alternate about the answer, bounding the error by the last step.
    """
    cdef:
        double step = 1.0, ratio = 1.0, order = 1.0
        double width, numerator, product
        _Sum total = _Sum(1, 0)

    while fabs(step) > NEGLIGIBLE:
        width = df + 2 * order
        numerator = order * (df + order - 1) * odds / ((width - 2) * width)
        product = numerator * ratio
        ratio = 1.0 / (1.0 + product)
        step *= -product * ratio
        _add(&total, step)
        order += 1
    return total.value


@cython.cdivision(True)
def student_t(double r, Py_ssize_t df, double density_at_zero):
    """Return the two-sided Student t probability for absolute correlation r.

    For 0 <= r < 1, the null density is proportional to (1 - r²) ** (df/2 - 1).
    Integrate the tails directly outside the central series region to
    avoid cancellation.
    """
    cdef double square, complement, log_base, factor, probability
    if df < 1 or not 0 <= r < 1:
        raise ValueError("expected positive df and r in [0, 1)")
    with nogil:
        square = r * r
        complement = (1 - r) * (1 + r)
        log_base = log1p(-square) if square <= 0.5 else log(complement)
        factor = 2 * density_at_zero * exp(df / 2.0 * log_base)
        if square <= 2.0 / (df + 2.0):
            probability = 1.0 - factor * r * _central(square, df)
        else:
            probability = factor / (df * r) * _tail(complement / square, df)
    return probability
