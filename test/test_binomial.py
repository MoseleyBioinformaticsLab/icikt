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
import math
import sys

import numpy as np
import pytest

from icikt import _binomial


def _assert_close(actual: float, exact: float) -> None:
    """Allow 2e-15 relative error per unit of ``-log(exact)`` beyond one."""
    tolerance = 2e-15 * max(1.0, -math.log(exact)) * exact
    assert abs(actual - exact) <= tolerance, (actual, exact)


def _exact_tail(successes: int, trials: int) -> float:
    term = math.comb(trials, successes)
    total = 0
    for count in range(successes, trials + 1):
        total += term
        term = term * (trials - count) // (count + 1)
    return total / 2**trials


def test_every_count() -> None:
    """Match exact fractions for every count of up to 80 trials."""
    for trials in range(1, 81):
        for successes in range(trials + 1):
            _assert_close(
                _binomial.upper_tail(successes, trials),
                _exact_tail(successes, trials),
            )


def test_random_counts() -> None:
    """Match exact fractions for counts of up to 1,000 trials."""
    generator = np.random.default_rng(20261217)
    for _ in range(500):
        trials = int(generator.integers(81, 1001))
        successes = int(generator.integers(0, trials + 1))
        _assert_close(
            _binomial.upper_tail(successes, trials),
            _exact_tail(successes, trials),
        )


@pytest.mark.parametrize(
    ("trials", "successes", "reference"),
    [
        (10**6, 497_000, 0.9999999990195758),
        (10**6, 502_500, 2.881270818870302e-07),
        (10**6, 515_000, 4.726203126285792e-198),
        (10**9, 499_996_656, 0.5837610903450884),
        (10**9, 500_079_056, 2.8678713023538903e-07),
        (10**9, 500_474_341, 4.917102793094284e-198),
    ],
)
def test_large_counts(trials: int, successes: int, reference: float) -> None:
    """Match 40-digit references computed with mpmath."""
    _assert_close(_binomial.upper_tail(successes, trials), reference)


@pytest.mark.parametrize("trials", [1, 3, 1001, 10**9 + 1])
def test_upper_half(trials: int) -> None:
    """Return exactly one half for the upper half of an odd number of flips."""
    assert _binomial.upper_tail((trials + 1) // 2, trials) == 0.5


@pytest.mark.parametrize("trials", [1, 52, 1074, 1075, 10**9])
def test_extremes(trials: int) -> None:
    """Return one without successes and a correctly rounded ``2**-trials``."""
    assert _binomial.upper_tail(0, trials) == 1.0
    assert _binomial.upper_tail(trials, trials) == math.ldexp(1.0, -trials)


@pytest.mark.parametrize(
    "successes, trials, units",
    [
        (519_150, 10**6, 539),
        (519_200, 10**6, 12),
        (500_607_157, 10**9, 13),
        (500_608_738, 10**9, 0),
    ],
)
def test_subnormal_tail(successes: int, trials: int, units: int) -> None:
    """Round the whole tail, using 50-digit references in units of 2**-1074."""
    assert _binomial.upper_tail(successes, trials) == units * math.ulp(0.0)


def test_platform_limit() -> None:
    """Avoid overflow in symmetry, ratio and exponent calculations."""
    trials = sys.maxsize
    assert _binomial.upper_tail(trials // 2 + 1, trials) == 0.5
    assert _binomial.upper_tail(1, trials) == 1.0
    assert _binomial.upper_tail(trials - 1, trials) == 0.0
    assert _binomial.probability(1, trials) == 0.0


def test_point_probabilities() -> None:
    """Check the masses used by Pearson, including zero flips."""
    for trials in range(0, 81, 2):
        half = trials // 2
        _assert_close(
            _binomial.probability(half, trials),
            math.comb(trials, half) / 2**trials,
        )


@pytest.mark.parametrize("successes, trials", [(-1, 1), (0, -1), (2, 1)])
def test_invalid_counts(successes: int, trials: int) -> None:
    """Reject out-of-range counts before entering the native recurrence."""
    for operation in (_binomial.probability, _binomial.upper_tail):
        with pytest.raises(ValueError, match="0 <= successes <= trials"):
            operation(successes, trials)
