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
"""Compute Kendall's tau-b, its p-value and upper bound, and completeness.

This module is the interface to the ``_discordance`` extension, which counts the
feature pairs. ``tau_b()`` compares two samples directly. For matrices,
``KendallRanks`` stores the ranking of one sample so that it can be reused, and
``ici_batch()`` and ``kendall_batch()`` compare many pairs of rankings in one
call. Rankings support at most ``MAX_RANK_SIZE`` features. Longer samples use
``tau_b()``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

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

KendallRanks = _extension.KendallRanks
kendall_batch = _extension.kendall_batch
ici_batch = _extension.ici_batch
MAX_RANK_SIZE = _extension.MAX_RANK_SIZE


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
    Pair counts use signed 64-bit integers. The product ``n * (n - 1)``
    must fit before division by two, limiting the retained feature count
    ``n`` to 3,037,000,500. Larger products of pair counts are computed
    with Python integers before conversion to double precision.

    The exact test uses the permutation distribution of the discordant
    count. For untied samples, ``"auto"`` selects it when at most 33
    features remain, at most one feature pair is concordant, or at most
    one is discordant. Otherwise it uses a normal approximation with a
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
        A pair containing ``(tau, pvalue, tau_max, completeness)`` and the
        diagnostics or None. All four statistics are NaN if either
        sample retains fewer than two distinct ranks.

    Raises:
        ValueError: If a defined coefficient has ties and the exact test
            is requested.
        OverflowError: If the retained sample exceeds the pair count limit.
    """
    return _extension.tau_b(
        x,
        y,
        method,
        alternative,
        continuity,
        diagnostics,
        perspective == "local",
    )
