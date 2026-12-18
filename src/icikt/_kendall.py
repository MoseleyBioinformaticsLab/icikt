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
# The variance of the score in tau_b() is adapted from
# scipy.stats.kendalltau(), which is distributed under this license:
#
# Copyright (c) 2001-2002 Enthought, Inc.  2003-2019, SciPy Developers.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# 1. Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above
#    copyright notice, this list of conditions and the following
#    disclaimer in the documentation and/or other materials provided
#    with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
"""Compute Kendall's tau-b, its p-value and upper bound, and completeness."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from icikt import _missing
from icikt import _results
from icikt import _validation

try:
    import icikt._discordance as _extension
except ImportError as exc:
    msg = (
        "Could not load the icikt._discordance extension. Reinstall icikt "
        "or rebuild it from the project root with 'python -m pip install -e .'."
    )
    raise ImportError(msg) from exc


def _exact_pvalue(
    size: int,
    total_pairs: int,
    discordant: int,
    alternative: _validation.Alternative,
) -> float:
    """Evaluate the permutation tail for a pair without ties."""
    if alternative == "greater":
        return _extension.discordant_cdf(size, discordant)
    if alternative == "less":
        return _extension.discordant_cdf(size, total_pairs - discordant)
    fewer = min(discordant, total_pairs - discordant)
    return min(1.0, 2 * _extension.discordant_cdf(size, fewer))


def _normal_pvalue(
    z_score: float, alternative: _validation.Alternative
) -> float:
    """Evaluate the normal tail of the standardized score."""
    if alternative == "less":
        return math.erfc(-z_score / math.sqrt(2)) / 2
    if alternative == "greater":
        return math.erfc(z_score / math.sqrt(2)) / 2
    return math.erfc(abs(z_score) / math.sqrt(2))


def tau_b(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    *,
    perspective: _validation.Perspective,
    method: _validation.Method,
    alternative: _validation.Alternative,
    continuity: bool,
    diagnostics: bool,
) -> tuple[tuple[float, float, float, float], _results.ICIKtDiagnostics | None]:
    """Compare two equally long samples in which NaN marks a missing value.

    NaNs share a rank below every observed value. Both input vectors are
    unchanged. Validate the inference options beforehand.
    Pair counts and their products are exact integers. The int64 counts
    of discordant pairs and tie groups limit samples to about three
    billion features.

    The exact test sums the null distribution of the discordant count up
    to the observed count or its mirror image, whichever is smaller. The
    ``"auto"`` method uses it for samples without ties when at most 33
    features remain or there is at most one concordant or at most one
    discordant pair. Otherwise it uses a normal approximation with a
    variance adjusted for ties.

    Args:
        x: One-dimensional float64 vector of the first sample's values.
        y: Vector of the same length in the same feature order.
        perspective: Drop jointly missing features only in local mode.
        method: ``"auto"``, ``"asymptotic"``, or ``"exact"``.
        alternative: ``"two-sided"``, ``"less"``, or ``"greater"``.
        continuity: Move the score one unit toward zero before the
            normal approximation.
        diagnostics: Return counts and test details alongside the statistics.

    Returns:
        A tuple of tau-b, p-value, maximum tau and completeness, followed
        by the diagnostics or None. All four statistics are NaN if either
        sample has no observed values or only one rank.

    Raises:
        ValueError: If the exact test is requested for samples with ties.
    """
    if perspective == "local":
        x, y = _missing.drop_jointly_missing(x, y)
    (
        discordant,
        x_ties,
        y_ties,
        joint_ties,
        x_tie_term,
        y_tie_term,
        x_tied_triples,
        y_tied_triples,
        complete,
    ) = _extension.pair_statistics(x, y)
    size = x.size
    total_pairs = size * (size - 1) // 2
    comparable_pairs = total_pairs - x_ties - y_ties + joint_ties
    score = comparable_pairs - 2 * discordant
    adjusted_score = score
    variance = z_score = math.nan
    selected: Literal["exact", "asymptotic"] | None = None

    if total_pairs in (x_ties, y_ties):
        statistics = (math.nan, math.nan, math.nan, math.nan)
    else:
        normalization = math.sqrt(
            (total_pairs - x_ties) * (total_pairs - y_ties)
        )
        tau = min(1.0, max(-1.0, score / normalization))
        tau_max = comparable_pairs / normalization
        untied = x_ties == 0 and y_ties == 0
        if method == "exact" and not untied:
            raise ValueError(
                "The exact test requires samples without ties. "
                "Use method 'auto' or 'asymptotic'."
            )
        exact = method == "exact" or (
            method == "auto"
            and untied
            and (size <= 33 or min(discordant, total_pairs - discordant) <= 1)
        )
        if not exact or diagnostics:
            m = size * (size - 1.0)
            variance = (m * (2 * size + 5) - x_tie_term - y_tie_term) / 18 + (
                2 * x_ties * y_ties
            ) / m
            if x_tied_triples and y_tied_triples:
                variance += (
                    x_tied_triples * y_tied_triples / (9 * m * (size - 2))
                )
            if not exact and continuity and score:
                adjusted_score += -1 if score > 0 else 1
            z_score = adjusted_score / math.sqrt(variance)
        if exact:
            selected = "exact"
            p_value = _exact_pvalue(size, total_pairs, discordant, alternative)
        else:
            selected = "asymptotic"
            p_value = _normal_pvalue(z_score, alternative)
        statistics = (tau, p_value, tau_max, complete / size)

    if not diagnostics:
        return statistics, None
    return statistics, _results.ICIKtDiagnostics(
        retained=size,
        complete=complete,
        total_pairs=total_pairs,
        concordant=comparable_pairs - discordant,
        discordant=discordant,
        x_ties=x_ties,
        y_ties=y_ties,
        joint_ties=joint_ties,
        score=score,
        adjusted_score=adjusted_score,
        variance=variance,
        z_score=z_score,
        method=selected,
    )
