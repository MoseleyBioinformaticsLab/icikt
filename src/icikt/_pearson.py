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
"""Calculate Pearson correlations and p-values from Student's t distribution.

``cor_fast()`` passes most matrices to the function from ``prepare_batch()``,
which compares many pairs in one call to the ``_moments`` extension.
``pearson()`` compares one pair at a time for vectors, very sparse matrices and
dtypes that need conversion.

For 64-bit integers and extended precision floats, shifting values before
conversion to double reduces the loss of precision when observations are close
together. The Spearman module also uses the t distribution and its cached
density at zero.
"""

from __future__ import annotations

import functools
import math

import numpy as np
from numpy.typing import NDArray

from icikt import _binomial
from icikt import _defaults
from icikt import _validation

try:
    import icikt._moments as _extension
except ImportError as exc:
    msg = (
        "Could not load the icikt._moments extension. Reinstall icikt "
        "or rebuild it from the project root with 'python -m pip install -e .'."
    )
    raise ImportError(msg) from exc


def _as_double(values: _validation.RealArray) -> NDArray[np.float64]:
    """Preserve small differences before converting wide values to double.

    For 64-bit integers, subtract the minimum in unsigned arithmetic so
    even the full signed range fits. Differences from the minimum up to
    2**53 are exactly representable as doubles. For extended precision
    floats, scale by a power of two before subtracting the first value
    to keep the differences in range.

    Args:
        values: Nonempty numeric vector. It is unchanged.

    Returns:
        A float64 vector. The shift and positive scale preserve Pearson's
        r up to rounding. Aligned native float64 inputs are returned as is.
    """
    if values.dtype == np.float64 and values.flags.aligned:
        return values
    if values.dtype.kind in "iu" and values.itemsize == 8:
        return np.subtract(
            values,
            values.min(),
            dtype=np.uint64,
            out=np.empty(values.size),
            casting="unsafe",
        )
    if values.itemsize > 8:
        with np.errstate(under="ignore", invalid="ignore"):
            exponent = int(np.frexp(np.max(np.abs(values)))[1])
            scaled = np.ldexp(values, -exponent)
            scaled -= scaled[0]
            return scaled.astype(np.float64)
    return values.astype(np.float64)


@functools.lru_cache(maxsize=128)
def _density_at_zero(df: int) -> float:
    """Return 1 / beta(1/2, df/2) using the half-integer gamma identity.

    Args:
        df: Positive degrees of freedom.

    Returns:
        The density of the correlation at zero under the null hypothesis.
    """
    half = df // 2
    mass = _binomial.probability(half, 2 * half)
    return half * mass if df % 2 == 0 else 1.0 / (math.pi * mass)


def pvalue(
    rho: float, size: int, alternative: _validation.Alternative
) -> float:
    """Test for zero correlation using Student's t distribution.

    Args:
        rho: Correlation between -1 and 1.
        size: Number of observations, at least three.
        alternative: Alternative hypothesis.

    Returns:
        The p-value for the chosen alternative with ``size - 2`` degrees
        of freedom.
    """
    r = abs(rho)
    if r == 1.0:
        two_sided = 0.0
    else:
        df = size - 2
        two_sided = _extension.student_t(r, df, _density_at_zero(df))
    if alternative == "two-sided":
        return two_sided
    if (rho > 0) == (alternative == "greater"):
        return two_sided / 2
    return 1.0 - two_sided / 2


def prepare_batch(
    columns: (
        _validation.RealArray
        | tuple[_validation.RealArray, _validation.RealArray]
    ),
    missing: NDArray[np.bool_] | None,
    alternative: _validation.Alternative,
) -> functools.partial[None] | None:
    """Reuse one workspace across batches of aligned floating-point samples.

    A pair cannot retain more features than the most complete sample. For tall
    matrices, bound the workspace by that count. When very few observations
    remain, filtering the masks first avoids reading both full samples for each
    pair. Other dtypes retain the scalar path for precision-aware conversion.

    Args:
        columns: Matrix with one sample per row, or a tuple of two vectors.
        missing: Boolean mask of NaNs with one sample per row for pairwise
            deletion, or None if the samples are complete.
        alternative: Alternative hypothesis.

    Returns:
        A function that stores the statistics of one batch of pairs, or None if
        each pair should use :func:`pearson`.
    """
    if (
        isinstance(columns, tuple)
        or columns.dtype not in (np.float64, np.float32)
        or not columns.flags.aligned
    ):
        return None

    workspace = None
    if missing is not None or columns.dtype == np.float32:
        capacity = columns.shape[1]
        if missing is not None and capacity >= _defaults.SPARSE_MIN_ROWS:
            observed = missing.size - np.count_nonzero(missing)
            if (
                observed
                < missing.size * _defaults.PEARSON_MIN_OBSERVED_FRACTION
            ):
                return None
            capacity -= min(map(np.count_nonzero, missing))
        workspace = np.empty((2, capacity))

    return functools.partial(
        _extension.pearson_batch,
        columns,
        workspace=workspace,
        pairwise=missing is not None,
        alternative=alternative,
        density_at_zero=_density_at_zero,
    )


def pearson(
    x: _validation.RealArray,
    y: _validation.RealArray,
    *,
    alternative: _validation.Alternative,
) -> tuple[float, float]:
    """Return Pearson's r and its p-value for aligned, complete vectors.

    Fewer than three observations, constant samples and nonfinite values
    leave both statistics undefined. Near perfect correlation, the squared
    distance between unit vectors preserves the small difference from one.

    Args:
        x: Numeric values of the first sample.
        y: Values of the second sample in the same feature order.
        alternative: Alternative hypothesis.

    Returns:
        The correlation and its p-value.

    Raises:
        ValueError: If the samples have different lengths.
    """
    if x.size < 3:
        return math.nan, math.nan
    rho = _extension.pearson(_as_double(x), _as_double(y))
    if math.isnan(rho):
        return math.nan, math.nan
    return rho, pvalue(rho, x.size, alternative)
