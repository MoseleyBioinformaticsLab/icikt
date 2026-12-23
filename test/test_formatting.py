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
"""Check native number formatting against Python's own output."""

import math
import sys

import numpy as np
import pytest

from icikt import _formatting


def _format(values: np.ndarray) -> list[str]:
    """Format one column without labels."""
    labels = [""] * len(values)
    return _formatting.format_rows(labels, [values], 0, "\n").splitlines()


def _expected(values: np.ndarray) -> list[str]:
    return [f"{value:.18e}" for value in values.tolist()]


def test_special_values() -> None:
    """Preserve signed zeros, NaN, infinities, and both float64 limits."""
    limits = sys.float_info
    values = [0, math.inf, math.nan, limits.max, limits.min, 5e-324, 1, 0.1]
    values = np.array([*values, *(-value for value in values)])
    assert _format(values) == _expected(values)


def test_power_boundaries() -> None:
    """Choose the right exponent on both sides of each power of ten."""
    powers = np.array([float(f"1e{power}") for power in range(-12, 23)])
    values = [powers]
    for direction in (0, np.inf):
        nearby = powers
        for _ in range(20):
            nearby = np.nextafter(nearby, direction)
            values.append(nearby)
    values = np.concatenate(values)
    assert _format(values) == _expected(values)


def test_binary_boundaries() -> None:
    """Estimate the exponent from both ends of each binary interval."""
    powers = 2.0 ** np.arange(-45, 75)
    values = np.concatenate([powers, np.nextafter(powers, 0)])
    assert _format(values) == _expected(values)


def test_exact_ties() -> None:
    """Round a trailing five to even when no further digits remain."""
    values = np.array(
        [
            integer / 2**shift
            for shift in range(1, 12)
            for integer in range(2**53 - 401, 2**53, 2)
        ]
    )
    ties = 0
    for value in values.tolist():
        numerator, denominator = value.as_integer_ratio()
        digits = str(numerator * 10**12 // denominator).rstrip("0")
        ties += len(digits) == 20 and digits.endswith("5")
    assert ties > 100
    assert _format(values) == _expected(values)


def test_random_values() -> None:
    """Match Python for correlations, fractions, and arbitrary bits."""
    rng = np.random.default_rng(17)
    size = 5_000
    values = np.concatenate(
        [
            rng.uniform(-1, 1, size),
            10 ** rng.uniform(-12, 21, size),
            rng.integers(0, 900, size) / rng.integers(1, 900, size),
            np.frombuffer(rng.bytes(8 * size), dtype=np.float64),
        ]
    )
    assert _format(values) == _expected(values)


def test_mixed_columns() -> None:
    """Read strided and read-only columns from the requested first row."""
    limits = np.iinfo(np.intp)
    counts = np.array([7, limits.min, limits.max, 0, -10], dtype=np.intp)
    flags = np.array([[True, False], [False, True], [True, True]] * 2)[:, 1]
    values = np.arange(10, dtype=float)[::-2]
    values.flags.writeable = False
    text = _formatting.format_rows(
        ["α,", '"a,b",'], [counts, flags, values], 1, "\r\n"
    )
    assert text == (
        f"α,{limits.min},1,7.000000000000000000e+00\r\n"
        f'"a,b",{limits.max},1,5.000000000000000000e+00\r\n'
    )
    assert _formatting.format_rows([], [counts], 5, "\n") == ""


@pytest.mark.parametrize(
    "labels, columns, start, error",
    [
        ([""], [], 0, ValueError),
        ([""], [np.ones(1)], -1, ValueError),
        (["", ""], [np.ones(3), np.ones(1)], 0, ValueError),
        ([""], [np.ones((1, 1))], 0, ValueError),
        ([""], [None], 0, ValueError),
        ([None], [np.ones(1)], 0, TypeError),
        ([1], [np.ones(1)], 0, TypeError),
        ([""], [[1.0]], 0, TypeError),
        ([""], [np.ones(1, dtype=np.float32)], 0, TypeError),
        (
            [""],
            [np.ones(1).astype(np.dtype(float).newbyteorder())],
            0,
            TypeError,
        ),
    ],
)
def test_invalid_rows(labels, columns, start, error) -> None:
    """Reject inputs that do not match the native column layout."""
    with pytest.raises(error):
        _formatting.format_rows(labels, columns, start, "\n")


def test_memory_error() -> None:
    """Raise if the text exceeds the address space."""
    labels = ["a" * 2**27] * 2**21
    with pytest.raises(MemoryError):
        _formatting.format_rows(labels, [np.ones(1)], 0, "\n")
