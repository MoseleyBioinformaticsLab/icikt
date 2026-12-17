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
# _tie_counts() and the joint tie and variance terms of tau_b() are adapted
# from scipy.stats.kendalltau(), which is distributed under this license:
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
"""Compute Kendall's tau-b, its p-value, and its upper bound for two samples."""

from __future__ import annotations

import math
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from icikt import _validation

try:
    import icikt._discordance as _extension
except ImportError as exc:
    msg = (
        "Could not load the icikt._discordance extension. Reinstall icikt "
        "or rebuild it from the project root with 'python -m pip install -e .'."
    )
    raise ImportError(msg) from exc


_Real: TypeAlias = np.integer[Any] | np.floating[Any]


def _sorted_ranks(
    values: NDArray[_Real],
    missing_count: int | np.integer[Any],
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Return a stable sort order and one-based dense ranks in that order.

    NumPy sorts NaNs last. Move them together to the front and give them
    one rank, preserving the order within every tie group.
    """
    order = np.argsort(values, kind="stable")
    if missing_count:
        order = np.roll(order, missing_count)
    ordered = values[order]
    starts = np.r_[True, ordered[1:] != ordered[:-1]]
    starts[1:missing_count] = False
    return order, starts.cumsum(dtype=np.intp)


def _tie_counts(
    ranks: NDArray[np.intp],
) -> tuple[int, np.float64, np.float64]:
    """Return the tied pair count and two variance terms for dense ranks."""
    count = np.bincount(ranks).astype("int64", copy=False)
    count = count[count > 1]

    return (
        int((count * (count - 1) // 2).sum()),
        (count * (count - 1.0) * (count - 2)).sum(),
        (count * (count - 1.0) * (2 * count + 5)).sum(),
    )


def tau_b(
    x: NDArray[_Real],
    y: NDArray[_Real],
    *,
    method: _validation.Method,
    alternative: _validation.Alternative,
    continuity: bool,
) -> tuple[float, float, float]:
    """Compare two equally long samples in which NaN marks a missing value.

    NaNs share a rank below every observed value. Every feature takes part,
    so remove any that the perspective excludes beforehand. Both input
    vectors are unchanged. Validate the inference options beforehand.
    Pair counts and their products are exact integers. The int64 counts
    of discordant pairs and tie groups limit samples to about three
    billion features.

    The ``"auto"`` method uses the exact test for samples without ties
    when at most 33 features remain or there is at most one concordant
    or at most one discordant pair. Otherwise it uses a normal
    approximation with a variance adjusted for ties.

    Args:
        x: One-dimensional vector of feature values for the first sample.
        y: Vector of the same length in the same feature order.
        method: ``"auto"``, ``"asymptotic"``, or ``"exact"``.
        alternative: ``"two-sided"``, ``"less"``, or ``"greater"``.
        continuity: Move the score one unit toward zero before the
            normal approximation.

    Returns:
        Kendall's tau-b, its p-value, and the upper bound on tau-b given
        the ties. All three are NaN if either sample has no observed values
        or has only one rank.

    Raises:
        ValueError: If the exact test is requested for samples with ties.
    """
    size = x.size
    x_missing = np.count_nonzero(np.isnan(x))
    y_missing = np.count_nonzero(np.isnan(y))
    if size in (x_missing, y_missing):
        return np.nan, np.nan, np.nan

    order, y = _sorted_ranks(y, y_missing)
    order, x = _sorted_ranks(x[order], x_missing)
    y = y[order]

    discordant = _extension.count_discordant(x, y)

    group_boundaries = np.r_[True, (x[1:] != x[:-1]) | (y[1:] != y[:-1]), True]
    group_sizes = np.diff(np.nonzero(group_boundaries)[0]).astype(
        "int64", copy=False
    )

    joint_ties = int((group_sizes * (group_sizes - 1) // 2).sum())
    x_ties, x_tied_triples, x_tie_term = _tie_counts(x)
    y_ties, y_tied_triples, y_tie_term = _tie_counts(y)

    total_pairs = (size * (size - 1)) // 2

    if total_pairs in (x_ties, y_ties):
        return np.nan, np.nan, np.nan

    score = total_pairs - x_ties - y_ties + joint_ties - 2 * discordant
    normalization = math.sqrt((total_pairs - x_ties) * (total_pairs - y_ties))
    tau = score / normalization
    comparable_pairs = total_pairs - x_ties - y_ties + joint_ties
    tau_max = comparable_pairs / normalization

    tau = min(1.0, max(-1.0, tau))

    untied = x_ties == 0 and y_ties == 0
    if method == "exact" and not untied:
        raise ValueError(
            "The exact test requires samples without ties. "
            "Use method 'auto' or 'asymptotic'."
        )
    if method == "exact" or (
        method == "auto"
        and untied
        and (size <= 33 or min(discordant, total_pairs - discordant) <= 1)
    ):
        p_value = stats.kendalltau(
            x, y, method="exact", alternative=alternative
        ).pvalue
    else:
        m = size * (size - 1.0)
        variance = (m * (2 * size + 5) - x_tie_term - y_tie_term) / 18 + (
            2 * x_ties * y_ties
        ) / m
        if x_tied_triples and y_tied_triples:
            variance += x_tied_triples * y_tied_triples / (9 * m * (size - 2))
        if continuity:
            score = np.sign(score) * (np.abs(score) - 1)
        z_score = score / np.sqrt(variance)
        if alternative == "less":
            p_value = stats.norm.cdf(z_score)
        elif alternative == "greater":
            p_value = stats.norm.sf(z_score)
        else:
            p_value = 2 * stats.norm.sf(np.abs(z_score))

    return tau, p_value, tau_max
