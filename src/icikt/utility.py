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
"""Identify missing values in feature-by-sample matrices."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _validation


def missing_value_mask(
    data: NDArray[np.integer[Any] | np.floating[Any]],
    markers: _validation.Markers = _defaults.MISSING_MARKERS,
) -> NDArray[np.bool_]:
    """Mark entries that match any missing-value marker.

    Compare integer data in integer precision so a floating-point marker
    cannot round adjacent observations to the same value.

    Args:
        data: Matrix with features in rows and samples in columns.
        markers: Markers to match across all samples. NaN matches NaNs,
            either infinity matches both signs, and finite values match
            by equality.

    Returns:
        A boolean mask with the same shape as ``data``. True marks
        a missing value. The input matrix is unchanged.

    Raises:
        TypeError: If the markers are not an iterable of numeric scalars.
        ValueError: If a marker array is not one-dimensional.
    """
    validated = _validation.missing_markers(markers)
    missing_mask = np.zeros(data.shape, dtype=bool)
    for marker in validated:
        floating = isinstance(marker, (float, np.floating))
        if data.dtype.kind in "iu":
            if floating and not marker.is_integer():
                continue
            missing_mask |= data == int(marker)
        elif floating and np.isnan(marker):
            missing_mask |= np.isnan(data)
        elif floating and np.isinf(marker):
            missing_mask |= np.isinf(data)
        else:
            missing_mask |= data == marker

    return missing_mask
