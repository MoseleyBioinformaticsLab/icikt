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
"""Calculate Spearman correlations and p-values for complete observations.

``cor_fast()`` passes a matrix to the function from ``prepare_batch()``, which
reuses rankings or sort orders across pairs. ``spearman()`` compares one pair by
itself. The ``_moments`` extension ranks the samples and tests the correlation.

Untied samples use exact permutation probabilities through nine observations and
the AS 89 approximation through 1,290. Other samples use Student's t
distribution. The exact distribution for each sample size is cached.
"""

from __future__ import annotations

import functools
import math

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _masking
from icikt import _moments
from icikt import _pearson
from icikt import _selection
from icikt import _validation

_exact_cdf = functools.cache(_moments.spearman_cdf)


def _rank_cache(
    columns: (
        _validation.RealArray
        | tuple[_validation.RealArray, _validation.RealArray]
    ),
    pairs: _selection.PairSelection,
    missing: NDArray[np.bool_] | None,
) -> _moments.SpearmanRanks | dict[int, _moments.SpearmanOrder]:
    """Reuse full rankings or sort orders for changing pairwise subsets.

    Preparing orders pays off when each selected column participates in
    multiple comparisons. For a few short pairs the setup dominates.
    Very sparse, tall inputs need less memory with compact pair sorts.
    A shared missing mask always permits reusing complete rankings.

    Args:
        columns: Matrix with one sample per row, or a tuple of two vectors.
        pairs: Selected pairs of samples.
        missing: Boolean mask of NaNs with one sample per row for pairwise
            deletion, or None if the samples are complete.

    Returns:
        A cache of complete rankings, or the sort order of each selected sample
        by index.
    """
    size = len(columns)
    uses = None
    if pairs.count < size * (size + 1) // 2:
        uses = pairs.uses()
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


def prepare_batch(
    columns: (
        _validation.RealArray
        | tuple[_validation.RealArray, _validation.RealArray]
    ),
    pairs: _selection.PairSelection,
    missing: NDArray[np.bool_] | None,
    alternative: _validation.Alternative,
    *,
    continuity: bool,
) -> functools.partial[None]:
    """Share the selected samples' rankings or orders across batches.

    Args:
        columns: Matrix with one sample per row, or a tuple of two vectors.
        pairs: Selected pairs of samples.
        missing: Boolean mask of NaNs with one sample per row for pairwise
            deletion, or None if the samples are complete.
        alternative: Alternative hypothesis.
        continuity: Whether to correct the t approximation for continuity.

    Returns:
        A function that stores the statistics of one batch of pairs.
    """
    return functools.partial(
        _moments.spearman_batch,
        columns,
        cache=_rank_cache(columns, pairs, missing),
        missing=missing,
        alternative=alternative,
        continuity=continuity,
        complete_pair=_masking.complete_pair,
        exact_cdf=_exact_cdf,
        density_at_zero=_pearson._density_at_zero,
    )


def spearman(
    x: _validation.RealArray,
    y: _validation.RealArray,
    *,
    alternative: _validation.Alternative,
    continuity: bool,
) -> tuple[float, float]:
    """Return Spearman's rho and its p-value for aligned, complete vectors.

    Args:
        x: Numeric values of the first sample.
        y: Values of the second sample in the same feature order.
        alternative: Alternative hypothesis.
        continuity: Whether to correct the t approximation for continuity.

    Returns:
        The correlation and its p-value. Both are NaN for fewer than three
        observations or a constant sample.

    Raises:
        ValueError: If the samples have different lengths.
    """
    if x.size < 3:
        return math.nan, math.nan
    return _moments.spearman_test(
        (_moments.midranks(x), _moments.midranks(y)),
        alternative,
        continuity,
        _exact_cdf,
        _pearson._density_at_zero,
    )
