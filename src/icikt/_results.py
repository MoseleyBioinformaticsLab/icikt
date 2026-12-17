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
"""Arrange pair statistics in the matrices returned for a sample matrix."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray


def pair_matrices(
    size: int,
    pairs: NDArray[np.integer[Any]],
    results: Iterable[tuple[float, float, float]],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Place each pair's statistics symmetrically in square matrices.

    Args:
        size: Number of samples.
        pairs: Two rows of sample indices with one comparison per column.
        results: Tau-b, p-value, and maximum tau for each comparison, in
            the same order.

    Returns:
        Matrices of raw tau-b, p-values, and maximum tau in sample order.
        Entries for pairs that were not compared are zero.
    """
    correlations, p_values, tau_maxima = (
        np.zeros((size, size)),
        np.zeros((size, size)),
        np.zeros((size, size)),
    )

    for (first, second), (tau, p_value, tau_max) in zip(
        pairs.T, results, strict=True
    ):
        correlations[first, second] = correlations[second, first] = tau
        p_values[first, second] = p_values[second, first] = p_value
        tau_maxima[first, second] = tau_maxima[second, first] = tau_max

    return correlations, p_values, tau_maxima


def output_correlations(
    correlations: NDArray[np.float64],
    tau_maxima: NDArray[np.float64],
    *,
    scale_max: bool,
    observed_counts: NDArray[np.integer[Any]] | None,
) -> NDArray[np.float64]:
    """Return the correlations to report after optional scaling.

    Args:
        correlations: Square matrix of raw tau-b values.
        tau_maxima: Maximum tau for the same pairs.
        scale_max: Divide by the largest non-NaN maximum tau.
        observed_counts: Number of observed features in each sample. Each
            count divided by the largest replaces the diagonal. Pass None
            to leave the diagonal unchanged.

    Returns:
        A new matrix if scaling is enabled. Otherwise ``correlations``
        itself, so that a relative diagonal also changes the raw values.
    """
    output = correlations / np.nanmax(tau_maxima) if scale_max else correlations
    if observed_counts is not None:
        np.fill_diagonal(output, observed_counts / max(observed_counts))
    return output
