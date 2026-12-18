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
"""Pearson correlation and inference for a single pair of samples."""

from __future__ import annotations

from collections.abc import Iterator
import functools
import math
from typing import Any, Final, TypeAlias

import numpy as np
from numpy.typing import NDArray

from icikt import _binomial
from icikt import _validation

_Vector: TypeAlias = NDArray[np.integer[Any] | np.floating[Any]]
_NEGLIGIBLE: Final = 2.0**-56


def pearson(
    x: _Vector, y: _Vector, *, alternative: _validation.Alternative
) -> tuple[float, float]:
    """Return Pearson's r and its p-value for aligned, complete vectors.

    Fewer than three observations, constant samples and nonfinite values
    leave both statistics undefined. Near perfect correlation, the squared
    distance between unit vectors preserves the small difference from one.
    """
    if x.size < 3:
        return math.nan, math.nan
    with np.errstate(under="ignore"):
        left = _standardize(x)
        right = _standardize(y)
        if left is None or right is None:
            return math.nan, math.nan
        rho = float(left @ right)
        if abs(rho) > 0.75:
            delta = left - right if rho > 0 else left + right
            rho = math.copysign(1.0 - 0.5 * float(delta @ delta), rho)
    return rho, pvalue(rho, x.size, alternative)


def _standardize(values: _Vector) -> NDArray[np.float64] | None:
    """Center and normalize a nonconstant finite vector to unit length.

    Subtract the integer minimum in unsigned arithmetic so even the full
    signed range fits and differences survive conversion to double. For
    floats, scale by a power of two before removing a common offset to
    keep the mean and sum of squares in range.
    """
    low = values.min()
    high = values.max()
    if low == high or not np.isfinite(low) or not np.isfinite(high):
        return None
    if values.dtype.kind in "iu":
        offsets = np.subtract(values, low, dtype=np.uint64, casting="unsafe")
        centered = offsets.astype(np.float64)
    else:
        exponent = int(np.frexp(max(abs(low), abs(high)))[1])
        centered = np.ldexp(
            values, -exponent, dtype=np.result_type(values.dtype, np.float64)
        )
        centered -= centered[0]
    centered -= centered.mean()
    result = centered.astype(np.float64, copy=False)
    result /= math.sqrt(float(result @ result))
    return result


def pvalue(
    rho: float, size: int, alternative: _validation.Alternative
) -> float:
    """Return the Student t probability with size - 2 degrees of freedom."""
    two_sided = _two_sided(abs(rho), size - 2)
    if alternative == "two-sided":
        return two_sided
    if (rho > 0) == (alternative == "greater"):
        return two_sided / 2
    return 1.0 - two_sided / 2


@functools.lru_cache(maxsize=128)
def _density_at_zero(df: int) -> float:
    """Return 1 / beta(1/2, df/2) using the half-integer gamma identity."""
    half = df // 2
    mass = _binomial.probability(half, 2 * half)
    return half * mass if df % 2 == 0 else 1.0 / (math.pi * mass)


def _two_sided(r: float, df: int) -> float:
    """Integrate the null density proportional to (1 - r²) ** (df/2 - 1).

    Evaluate the central probability by a power series near zero and
    integrate the tails directly elsewhere to avoid cancellation.
    """
    if r == 1.0:
        return 0.0
    square = r * r
    complement = (1 - r) * (1 + r)
    log_base = math.log1p(-square) if square <= 0.5 else math.log(complement)
    factor = 2 * _density_at_zero(df) * math.exp(df / 2 * log_base)
    if square <= 2 / (df + 2):
        return 1.0 - factor * r * math.fsum(_central_terms(square, df))
    return factor / (df * r) * math.fsum(_tail_terms(complement / square, df))


def _central_terms(square: float, df: int) -> Iterator[float]:
    """Expand the central integral after factoring out r (1 - r²) ** (df/2)."""
    term = 1.0
    yield term
    order = 1
    while term > _NEGLIGIBLE:
        term *= square * (df + 2 * order - 1) / (2 * order + 1)
        yield term
        order += 1


def _tail_terms(odds: float, df: int) -> Iterator[float]:
    """Yield differences between successive continued fraction convergents.

    Let J(k) integrate (u - r) ** k against the unnormalized density
    from r to 1. Integration by parts gives the recurrence
    k (1 - r²) J(k - 1) = (df + 2k) r J(k) + (df + k) J(k + 1).
    Substituting successive ratios into r J(0) + J(1) = (1 - r²) ** (df/2)
    / df gives a fraction with positive numerators. Its convergents
    alternate about the answer, bounding the error by the last step.
    """
    step = ratio = 1.0
    yield step
    order = 1
    while abs(step) > _NEGLIGIBLE:
        width = df + 2 * order
        numerator = order * (df + order - 1) * odds / ((width - 2) * width)
        product = numerator * ratio
        ratio = 1.0 / (1.0 + product)
        step *= -product * ratio
        yield step
        order += 1
