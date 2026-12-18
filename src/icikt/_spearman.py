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
"""Spearman rank correlation and inference for one complete pair."""

from __future__ import annotations

import functools
import math
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from icikt import _pearson
from icikt import _validation

_Vector: TypeAlias = NDArray[np.integer[Any] | np.floating[Any]]


def spearman(
    x: _Vector,
    y: _Vector,
    *,
    alternative: _validation.Alternative,
    continuity: bool,
) -> tuple[float, float]:
    """Return Spearman's rho and its p-value for aligned, complete vectors.

    As in R's cor.test(), ties or more than 1,290 observations select
    the Student t approximation. Otherwise use the permutation distribution
    through nine observations and the AS 89 approximation above nine.

    Without ties, scale is twice the squared norm of either centered
    rank vector. Reversing one ranking negates the dot product, so both
    one-sided tests use the same lower tail of the squared distance.
    For the t approximation, R chooses the tail using rho, then tests
    (scale * rho + 1) / (scale + 1) if continuity is requested.
    """
    size = x.size
    if size < 3:
        return math.nan, math.nan
    left, tied_x = _midranks(x)
    right, tied_y = _midranks(y)
    if left is None or right is None:
        return math.nan, math.nan

    product = float(left @ right)
    scale = size * (size**2 - 1) // 6
    tail = alternative
    if alternative == "two-sided":
        tail = "less" if product < 0 else "greater"

    if tied_x or tied_y or size > 1290:
        rho = product / math.sqrt(float(left @ left) * float(right @ right))
        rho = min(1.0, max(-1.0, rho))
        tested = rho + (1 - rho) / (scale + 1) if continuity else rho
        probability = _pearson.pvalue(tested, size, tail)
    else:
        score = int(2 * product)
        rho = score / scale
        distance = scale + score if tail == "less" else scale - score
        if size <= 9:
            probability = _exact_cdf(size)[distance]
        else:
            probability = _edgeworth(size, distance, scale)

    if alternative == "two-sided":
        probability = min(1.0, 2 * probability)
    return rho, probability


def _midranks(values: _Vector) -> tuple[NDArray[np.float64] | None, bool]:
    """Return centered average ranks and whether any values are tied."""
    unique, inverse, counts = np.unique(
        values, return_inverse=True, return_counts=True
    )
    if unique.size == 1 or np.isnan(unique[-1]):
        return None, True
    ranks = counts.cumsum() - (counts + values.size) / 2
    return ranks[inverse], unique.size < values.size


@functools.cache
def _exact_cdf(size: int) -> tuple[float, ...]:
    """Tabulate cumulative probabilities of the sum of squared rank gaps.

    Each subset of ranks fills the first positions of a permutation.
    Appending rank j to a prefix of length i shifts its distribution by
    (i - j) ** 2. The full subset counts every permutation once, without
    enumerating all size! orders. Only sizes three through nine are used.
    """
    width = size * (size**2 - 1) // 3 + 1
    counts = np.zeros((1 << size, width), dtype=np.int64)
    counts[0, 0] = 1
    for subset in range(1, 1 << size):
        position = subset.bit_count() - 1
        for rank in range(size):
            bit = 1 << rank
            if subset & bit:
                gap = (position - rank) ** 2
                counts[subset, gap:] += counts[subset ^ bit, : width - gap]
    total = math.factorial(size)
    return tuple(count / total for count in counts[-1].cumsum().tolist())


def _edgeworth(size: int, distance: int, scale: int) -> float:
    """Approximate the inclusive lower tail of the squared rank distance.

    Best and Roberts, Algorithm AS 89 (1975), doi:10.2307/2347111.
    Distances are even, so the boundary lies one unit above the observed
    distance. Group the Edgeworth correction by inverse powers of size.
    """
    if distance == 2 * scale:
        return 1.0
    z = (distance + 1 - scale) * math.sqrt(size - 1) / scale
    square = z * z
    first = 0.2274 - 0.0758 * square
    second = 0.2531 + 0.1033 * square - 0.0879 * square**2 + 0.0072 * square**3
    third = (
        0.1745
        + 0.3932 * square
        - 0.0151 * square**2
        - 0.0831 * square**3
        + 0.0131 * square**4
        - 0.00046 * square**5
    )
    correction = (first + (second + third / size) / size) / size
    normal = math.erfc(-z / math.sqrt(2)) / 2
    probability = normal - z * math.exp(-square / 2) * correction
    return min(1.0, max(0.0, probability))
