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
"""Calculate Pearson coefficients without allocating standardized vectors."""

cimport cython
from libc.math cimport copysign, fabs, frexp, isfinite, ldexp, NAN, sqrt


cdef enum:
    BLOCK = 16


cdef struct _Sum:
    double value
    double error


cdef inline void _add(_Sum *total, double term) noexcept nogil:
    """Use Kahan summation across blocks, keeping the inner loop independent."""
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
