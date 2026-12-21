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
"""Spearman rank correlation and inference for complete observations."""

from __future__ import annotations

import functools
import math
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _moments
from icikt import _pearson
from icikt import _selection
from icikt import _validation

_exact_cdf = functools.cache(_moments.spearman_cdf)
_Vector: TypeAlias = NDArray[np.integer[Any] | np.floating[Any]]
_Ranks: TypeAlias = tuple[NDArray[np.float64] | None, bool]


def rank_cache(
    columns: _Vector | tuple[_Vector, _Vector],
    pairs: _selection.PairSelection,
    missing: NDArray[np.bool_] | None,
) -> _moments.SpearmanRanks | dict[int, _moments.SpearmanOrder]:
    """Reuse full rankings or sort orders for changing pairwise subsets.

    Preparing orders pays off when each selected column participates in
    multiple comparisons. For a few short pairs the setup dominates.
    Very sparse, tall inputs need less memory with compact pair sorts.
    A shared missing mask always permits reusing complete rankings.
    """
    size = len(columns)
    uses = None
    if pairs.count < size * (size + 1) // 2:
        uses = pairs.uses(size)
    repeated = None if uses is None else uses > 1
    if missing is None:
        return _moments.SpearmanRanks(size, None, repeated)

    features = missing.shape[1]
    observed = features - np.count_nonzero(missing, axis=1)
    small = (
        features < _defaults.SPEARMAN_ORDER_MIN_ROWS
        and pairs.count < _defaults.SPEARMAN_ORDER_MIN_PAIRS
    )
    if small or (uses is not None and (uses == 1).any()):
        return _moments.SpearmanRanks(size, observed, repeated)

    selected = range(size) if uses is None else np.flatnonzero(uses)
    counts = observed if uses is None else observed[selected]
    sparse = (
        features >= _defaults.SPARSE_MIN_ROWS
        and counts.mean() < features * _defaults.SPEARMAN_MIN_OBSERVED_FRACTION
    )
    if sparse or (
        counts.min() == counts.max()
        and all(
            np.array_equal(missing[i], missing[selected[0]])
            for i in selected[1:]
        )
    ):
        return _moments.SpearmanRanks(size, observed, repeated)
    return {i: _moments.SpearmanOrder(columns[i]) for i in selected}


def spearman(
    x: _Vector,
    y: _Vector,
    *,
    alternative: _validation.Alternative,
    continuity: bool,
) -> tuple[float, float]:
    """Return Spearman's rho and its p-value for aligned, complete vectors."""
    if x.size < 3:
        return math.nan, math.nan
    return from_ranks(
        (_moments.midranks(x), _moments.midranks(y)),
        alternative=alternative,
        continuity=continuity,
    )


def from_ranks(
    pair: tuple[_Ranks, _Ranks],
    *,
    alternative: _validation.Alternative,
    continuity: bool,
) -> tuple[float, float]:
    """Calculate rho and its p-value from at least three aligned ranks.

    As in R's cor.test(), ties or more than 1,290 observations select
    the Student t approximation. Otherwise use the permutation distribution
    through nine observations and the AS 89 approximation above nine.

    Without ties, scale is twice the squared norm of either centered
    rank vector. Reversing one ranking negates the dot product, so both
    one-sided tests use the same lower tail of the squared distance.
    For the t approximation, R chooses the tail using rho, then tests
    (scale * rho + 1) / (scale + 1) if continuity is requested.
    """
    (left, tied_x), (right, tied_y) = pair
    if left is None or right is None:
        return math.nan, math.nan

    size = left.size
    tied = tied_x or tied_y
    product, norm = _moments.rank_products(left, right, tied)
    scale = size * (size**2 - 1) // 6
    tail = alternative
    if alternative == "two-sided":
        tail = "less" if product < 0 else "greater"

    if tied or size > 1290:
        rho = product / (norm if norm is not None else scale / 2)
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
            probability = _moments.spearman_as89(size, distance)

    if alternative == "two-sided":
        probability = min(1.0, 2 * probability)
    return rho, probability
