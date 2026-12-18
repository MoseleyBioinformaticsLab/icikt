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
"""Compute upper tail probabilities of the fair-coin binomial distribution."""

from __future__ import annotations

from collections.abc import Iterator
import math
from typing import Final

_TERMS_PER_ANCHOR: Final = 64
_NEGLIGIBLE: Final = 2.0**-56
_SERIES_LIMIT: Final = 0.5
_FIRST_SERIES_COUNT: Final = 16
_STIRLING_SERIES: Final = (
    1 / 12,
    -1 / 360,
    1 / 1260,
    -1 / 1680,
    1 / 1188,
    -691 / 360360,
)


def upper_tail(successes: int, trials: int) -> float:
    """Return the probability of at least ``successes`` in fair coin flips.

    Terms beyond the mode are summed largest first with ``math.fsum()``
    until the rest are below ``2**-56`` of the sum. A tail that includes
    the mode is the complement of the opposite tail. Every 64th term comes
    from Loader's saddle-point expansion, which bounds the rounding drift
    of the ratio recurrence used in between. The time grows with the
    square root of ``trials``.

    Args:
        successes: Nonnegative number of successes.
        trials: Positive number of trials.

    Returns:
        The tail probability.
    """
    if 2 * successes > trials:
        return math.fsum(_decreasing_terms(successes, trials))
    return 1.0 - math.fsum(_decreasing_terms(trials - successes + 1, trials))


def _decreasing_terms(start: int, trials: int) -> Iterator[float]:
    """Yield probabilities from ``start`` successes until the rest are small.

    Since ``2 * start > trials``, each ratio ``r`` between consecutive
    terms is below one and falls, so the terms after ``t`` sum to less than
    ``t * r / (1 - r)``.
    """
    total = 0.0
    for anchor in range(start, trials + 1, _TERMS_PER_ANCHOR):
        term = _probability(anchor, trials)
        for count in range(anchor, min(anchor + _TERMS_PER_ANCHOR, trials + 1)):
            yield term
            total += term
            ratio = (trials - count) / (count + 1)
            if term * ratio <= _NEGLIGIBLE * total * (1.0 - ratio):
                return
            term *= ratio


def _probability(successes: int, trials: int) -> float:
    """Return the probability of exactly ``successes`` in fair coin flips.

    Loader's expansion ``exp(e(n) - e(x) - e(n - x) - d) * sqrt(n / (2 pi x
    (n - x)))`` for ``0 < x < n`` avoids the cancellation of
    log-factorials. ``e`` is the Stirling error and ``d`` the divergence.
    """
    failures = trials - successes
    if not successes or not failures:
        return math.ldexp(1.0, -trials)
    return math.exp(
        _stirling_error(trials)
        - _stirling_error(successes)
        - _stirling_error(failures)
        - _divergence(successes, trials)
    ) * math.sqrt(trials / (math.tau * successes * failures))


def _divergence(successes: int, trials: int) -> float:
    """Return ``x log(2x / n) + (n - x) log(2(n - x) / n)``.

    With ``t = (2x - n) / n`` this is ``n t**2 / 2`` times ``1 + sum(t**(2j
    - 2) / (j (2j - 1)) for j >= 2)``, a series that avoids cancellation
    for ``|t| <= 0.5``.
    """
    excess = (2 * successes - trials) / trials
    if abs(excess) > _SERIES_LIMIT:
        return (
            trials
            / 2
            * (
                (1 + excess) * math.log1p(excess)
                + (1 - excess) * math.log1p(-excess)
            )
        )
    square = excess * excess
    power = square
    order = 2
    total = 0.0
    while (updated := total + power / (order * (2 * order - 1))) != total:
        total = updated
        power *= square
        order += 1
    return (2 * successes - trials) ** 2 / (2 * trials) * (1 + total)


def _stirling_error(count: int) -> float:
    """Return ``log(count!) - log(sqrt(2 pi count) (count / e)**count)``."""
    if count < _FIRST_SERIES_COUNT:
        return _SMALL_STIRLING_ERRORS[count]
    inverse_square = 1.0 / (count * count)
    total = 0.0
    for coefficient in reversed(_STIRLING_SERIES):
        total = coefficient + inverse_square * total
    return total / count


def _small_stirling_errors() -> tuple[float, ...]:
    """Return the Stirling errors of counts below the series range.

    Counting down, ``e(m) - e(m + 1)`` is the sum of positive terms
    ``y**(2j) / (2j + 1)`` for ``j >= 1`` with ``y = 1 / (2m + 1)``.
    """
    errors = [_stirling_error(_FIRST_SERIES_COUNT)]
    for count in range(_FIRST_SERIES_COUNT - 1, 0, -1):
        square = 1.0 / (2 * count + 1) ** 2
        power = square
        odd = 3
        step = 0.0
        while (updated := step + power / odd) != step:
            step = updated
            power *= square
            odd += 2
        errors.append(errors[-1] + step)
    return (math.inf, *reversed(errors[1:]))


_SMALL_STIRLING_ERRORS: Final = _small_stirling_errors()
