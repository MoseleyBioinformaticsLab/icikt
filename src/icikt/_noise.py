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
"""Generate replicate columns for simulations of left censoring.

``add_uniform_noise()`` adds normally distributed noise to a vector of values,
following the function of the same name in the R package ICIKendallTau. Users
can apply a detection limit to the replicates to simulate censored data. The
``_sampling`` extension draws the noise from a NumPy random generator.
"""

from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _validation

try:
    import icikt._sampling as _extension
except ImportError as exc:
    msg = (
        "Could not load the icikt._sampling extension. Reinstall icikt "
        "or rebuild it from the project root with 'python -m pip install -e .'."
    )
    raise ImportError(msg) from exc

_Integer: TypeAlias = int | np.integer[Any]
_Values: TypeAlias = (
    _Integer
    | float
    | np.floating[Any]
    | _validation.RealArray
    | _validation.LabeledVector
)


def _vector(value: _Values, name: str) -> NDArray[np.float64]:
    """Read numeric scalars and vectors in input order.

    Args:
        value: Numeric scalar, NumPy array or labeled vector.
        name: Name of the argument in error messages.

    Returns:
        A one-dimensional float64 array, which can share memory with the input.

    Raises:
        TypeError: If the value is not a numeric scalar or vector.
        ValueError: If the value has more than one dimension.
    """
    if isinstance(value, _validation.LabeledVector):
        value = value.to_numpy()
    if not isinstance(value, np.ndarray) and not np.isscalar(value):
        raise TypeError(f"{name} must be a numeric scalar or vector")
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must have an integer or floating-point dtype")
    if array.ndim > 1:
        raise ValueError(f"{name} must be scalar or one-dimensional")
    return array.reshape(-1).astype(np.float64, copy=False)


def _nonnegative(value: _Integer, name: str) -> int:
    """Validate a replicate count or random seed without rounding.

    Args:
        value: Count or seed to check.
        name: Name of the argument in error messages.

    Returns:
        The value as a Python integer.

    Raises:
        TypeError: If the value is not an integer.
        ValueError: If the value is negative.
    """
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(
        value, (int, np.integer)
    ):
        raise TypeError(f"{name} must be a nonnegative integer")
    if value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def add_uniform_noise(
    value: _Values,
    *,
    n_rep: _Integer = _defaults.N_REP,
    sd: _Values,
    use_zero: _validation.Boolean = _defaults.USE_ZERO,
    rng: np.random.Generator | _Integer | None = None,
) -> NDArray[np.float64]:
    """Generate replicates with independent, normally distributed noise.

    The name follows ICIKendallTau. Its R implementation calls ``rnorm()``,
    so the noise is Gaussian. Draws fill one replicate column at a time.
    Labeled vectors supply values in input order. Labels are ignored.

    Args:
        value: Numeric scalar, one-dimensional NumPy array or labeled
            vector. Each input value gives one output row.
        n_rep: Number of replicate columns, one by default. Zero gives
            an array with no columns.
        sd: A finite, nonnegative standard deviation or a nonempty
            vector of them. Cycle through the vector down each column,
            continuing across column boundaries. For example, with two
            rows and deviations 1, 2, 3, the first two columns use
            (1, 2) and (3, 1). Zero deviations consume no random draws.
        use_zero: If True, center every draw at zero, including rows
            where ``value`` is NaN. Otherwise add the noise to each
            input value, preserving NaNs in their rows.
        rng: Nonnegative integer seed, NumPy generator to advance, or
            None for a fresh generator. R and NumPy use different random
            streams, even with the same seed.

    Returns:
        A float64 array with one row per value and ``n_rep`` columns,
        including for a scalar or a single replicate.

    Raises:
        TypeError: If the inputs or options have unsupported types.
        ValueError: If an input has more than one dimension, ``sd`` is
            empty, negative or nonfinite, or a count or seed is negative.
    """
    values = _vector(value, "value")
    scales = _vector(sd, "sd")
    count = _nonnegative(n_rep, "n_rep")
    use_zero = _validation.boolean_option(use_zero, name="use_zero")
    if rng is not None and not isinstance(rng, np.random.Generator):
        rng = _nonnegative(rng, "rng")
    generator = np.random.default_rng(rng)
    draws = _extension.normal_draws(scales, (count, values.size), generator)
    if not use_zero:
        draws += values
    return draws.T
