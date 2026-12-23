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
"""Compute point and tail probabilities for fair coin flips.

``_censoring`` uses ``upper_tail()`` for the p-value of the left-censoring
test. ``_pearson`` uses ``probability()`` for a constant of Student's t
distribution. Both stay accurate for large counts, where the binomial
coefficients would overflow.
"""

cimport cython
from libc.math cimport exp, fabs, ldexp, log1p, pi, sqrt


cdef enum:
    TERMS_PER_ANCHOR = 64
    SCALE = 512


cdef const double NEGLIGIBLE = 2.0 ** -56
cdef double[16] SMALL_ERRORS = [
    0.0,
    0.08106146679532726,
    0.0413406959554093,
    0.02767792568499834,
    0.020790672103765093,
    0.016644691189821193,
    0.013876128823070748,
    0.01189670994589177,
    0.010411265261972096,
    0.009255462182712733,
    0.00833056343336287,
    0.007573675487951841,
    0.00694284010720953,
    0.006408994188004207,
    0.0059513701127588475,
    0.005554733551962801,
]


@cython.cdivision(True)
cdef inline double _stirling_error(Py_ssize_t count) noexcept nogil:
    """Return the correction to Stirling's log-factorial approximation.

    Args:
        count: Positive integer factorial argument.

    Returns:
        The natural logarithm of the factorial minus
        ``(count + 0.5) * log(count) - count + log(2 * pi) / 2``.

    Notes:
        Entries 1 through 15 tabulate the difference rounded from
        high precision. Above that range the first omitted term in the
        six-term expansion is smaller than 2e-18.
    """
    cdef double inverse_square, total
    if count < 16:
        return SMALL_ERRORS[count]
    inverse_square = 1.0 / (<double>count * count)
    total = -691.0 / 360360
    total = 1.0 / 1188 + inverse_square * total
    total = -1.0 / 1680 + inverse_square * total
    total = 1.0 / 1260 + inverse_square * total
    total = -1.0 / 360 + inverse_square * total
    return (1.0 / 12 + inverse_square * total) / count


@cython.cdivision(True)
cdef double _divergence(Py_ssize_t successes, Py_ssize_t trials) noexcept nogil:
    """Compute the divergence from equal numbers of successes and failures.

    Args:
        successes: Number of successes strictly between zero and trials.
        trials: Number of independent fair coin flips.

    Returns:
        The sum of ``x * log(2 * x / trials)`` over successes and failures.

    Notes:
        Near the mode, subtract the integer counts before converting to
        double. Expand in even powers of their relative difference to
        avoid cancellation between the two logarithmic terms. If the
        relative difference rounds to either endpoint, use the limit
        there. The corresponding mass is already below double range.
    """
    cdef:
        Py_ssize_t failures = trials - successes
        double delta = successes - failures
        double excess = delta / trials
        double square, power, updated, total = 0.0
        int order = 2

    if fabs(excess) > 0.5:
        if fabs(excess) == 1.0:
            return trials * log1p(1.0)
        return trials * 0.5 * (
            (1.0 + excess) * log1p(excess)
            + (1.0 - excess) * log1p(-excess)
        )
    square = excess * excess
    power = square
    while True:
        updated = total + power / (order * (2 * order - 1))
        if updated == total:
            return delta * delta / (2.0 * trials) * (1.0 + total)
        total = updated
        power *= square
        order += 1


@cython.cdivision(True)
cdef double _scaled_mass(
    Py_ssize_t successes, Py_ssize_t trials
) noexcept nogil:
    """Evaluate one binomial mass with a common power-of-two scale.

    Args:
        successes: Number of successes from zero through trials.
        trials: Nonnegative number of independent fair coin flips.

    Returns:
        The point probability multiplied by ``2**SCALE``.

    Notes:
        Loader's saddle-point expansion avoids subtracting large
        log-factorials. Split very negative exponents in half so scaling
        takes effect before the exponential can underflow. This preserves
        small terms that together give a representable tail.
    """
    cdef:
        Py_ssize_t failures = trials - successes
        double exponent, factor, root

    if successes == 0 or failures == 0:
        if trials > SCALE + 1074:
            return 0.0
        return ldexp(1.0, SCALE - <int>trials)
    exponent = (
        _stirling_error(trials)
        - _stirling_error(successes)
        - _stirling_error(failures)
        - _divergence(successes, trials)
    )
    factor = ldexp(sqrt(trials / (2.0 * pi * successes * failures)), SCALE)
    if exponent < -700.0:
        root = exp(0.5 * exponent)
        return (factor * root) * root
    return factor * exp(exponent)


def probability(Py_ssize_t successes, Py_ssize_t trials):
    """Return the probability of exactly the specified number of successes.

    Args:
        successes: Number of successes from zero through trials.
        trials: Nonnegative number of independent fair coin flips.

    Returns:
        The point probability, including one for zero flips.

    Raises:
        ValueError: If either count is negative or successes exceed trials.
        OverflowError: If either count exceeds the platform index range.

    Examples:
        >>> from icikt import _binomial
        >>> round(_binomial.probability(2, 4), 12)
        0.375
    """
    if successes < 0 or successes > trials:
        raise ValueError("expected 0 <= successes <= trials")
    return ldexp(_scaled_mass(successes, trials), -SCALE)


@cython.cdivision(True)
cdef double _decreasing_tail(
    Py_ssize_t start, Py_ssize_t trials
) noexcept nogil:
    """Sum a decreasing sequence of scaled binomial probabilities.

    Args:
        start: First count to include, strictly above half the trials.
        trials: Positive number of independent fair coin flips.

    Returns:
        The unscaled probability of at least ``start`` successes.

    Notes:
        Recompute every 64th term to limit drift in the ratio recurrence.
        Kahan compensation retains small additions to the running total.
        Since successive ratios decrease, the remaining mass after term
        ``t`` is bounded by ``t * ratio / (1 - ratio)``. Stop when that
        bound is at most ``2**-56`` of the sum.
    """
    cdef:
        Py_ssize_t count = start
        double term, ratio, adjusted, updated
        double total = 0.0, error = 0.0
        int _

    while True:
        term = _scaled_mass(count, trials)
        for _ in range(TERMS_PER_ANCHOR):
            adjusted = term - error
            updated = total + adjusted
            error = (updated - total) - adjusted
            total = updated
            if count == trials:
                return ldexp(total, -SCALE)
            ratio = <double>(trials - count) / (count + 1)
            if term * ratio <= NEGLIGIBLE * total * (1.0 - ratio):
                return ldexp(total, -SCALE)
            term *= ratio
            count += 1


def upper_tail(Py_ssize_t successes, Py_ssize_t trials):
    """Return the probability of at least the given number of successes.

    Args:
        successes: Number of successes from zero through trials.
        trials: Nonnegative number of independent fair coin flips.

    Returns:
        The inclusive upper-tail probability for a fair coin.

    Raises:
        ValueError: If either count is negative or successes exceed trials.
        OverflowError: If either count exceeds the platform index range.

    Notes:
        Symmetry gives the central tails directly. Elsewhere sum the
        smaller tail without the GIL and take its complement if needed.
        The sum uses constant space and at most order ``sqrt(trials)``
        terms at double precision.

    Examples:
        >>> from icikt import _binomial
        >>> _binomial.upper_tail(2, 3)
        0.5
    """
    cdef Py_ssize_t failures
    cdef double tail
    if successes < 0 or successes > trials:
        raise ValueError("expected 0 <= successes <= trials")
    if successes == 0:
        return 1.0
    failures = trials - successes
    if successes - failures == 1:
        return 0.5
    if successes == failures or successes - failures == 2:
        tail = ldexp(_scaled_mass(trials // 2, trials), -SCALE - 1)
        return 0.5 + tail if successes == failures else 0.5 - tail
    with nogil:
        if successes > failures:
            tail = _decreasing_tail(successes, trials)
        else:
            tail = 1.0 - _decreasing_tail(failures + 1, trials)
    return tail
