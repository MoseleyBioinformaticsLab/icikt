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
import math

import numpy as np
import pytest

from icikt import _moments
from icikt import _pearson


def test_native_inputs() -> None:
    with pytest.raises(ValueError, match="same length"):
        _moments.pearson(np.zeros(3), np.ones(2))
    with pytest.raises(ValueError, match="dtype"):
        _moments.pearson(np.arange(4, dtype=np.float32), np.ones(4))
    assert math.isnan(_moments.pearson(np.arange(2.0), np.arange(2.0)))
    assert math.isnan(_moments.pearson(np.arange(4.0), np.ones(4)))
    assert math.isnan(
        _moments.pearson(np.arange(3.0), np.array([1, np.nan, 2]))
    )


@pytest.mark.parametrize(
    ("r", "df"), [(0.5, 0), (-0.5, 2), (1.0, 2), (math.nan, 2)]
)
def test_invalid_student_t_inputs(r: float, df: int) -> None:
    with pytest.raises(ValueError, match="positive df"):
        _moments.student_t(r, df, 0.5)


@pytest.mark.parametrize("size", [15, 16, 17, 32, 33, 100_003])
def test_native_accumulation(size: int) -> None:
    """Compare full and partial blocks with exact integer cross products."""
    x = np.arange(size) % 19
    y = (np.arange(size) * 7) % 101
    xx = size * int(x @ x) - int(x.sum()) ** 2
    yy = size * int(y @ y) - int(y.sum()) ** 2
    xy = size * int(x @ y) - int(x.sum()) * int(y.sum())
    expected = xy / math.sqrt(xx * yy)
    left = (2.0**52 + x)[::-1]
    right = np.ldexp(y.astype(float), -1074)[::-1]
    left.flags.writeable = right.flags.writeable = False
    with np.errstate(all="raise"):
        result = _moments.pearson(left, right)
    assert result == pytest.approx(expected, abs=5e-16)


def test_unaligned_and_swapped_storage() -> None:
    x = np.ndarray(4, dtype=np.float64, buffer=bytearray(33), offset=1)
    x[:] = [0, 1, 4, 7]
    y = np.arange(4, dtype=np.dtype(float).newbyteorder("S"))
    x.flags.writeable = y.flags.writeable = False
    result = _pearson.pearson(x, y, alternative="two-sided")
    rho = 12 / math.sqrt(150)
    assert result == pytest.approx((rho, 1 - rho), abs=1e-15)


@pytest.mark.parametrize(
    ("alternative", "expected"),
    [
        ("two-sided", 0.12951950245203894),
        ("less", 0.06475975122601947),
        ("greater", 0.9352402487739806),
    ],
)
def test_pearson(alternative, expected) -> None:
    """Match stats::cor.test(x, y, method = "pearson") for each alternative."""
    x = np.array([1, 4, 3, 5, 9, 8, 1])
    y = np.array([5, 11, 3, 7, 2, -3, 10], dtype=np.float32)
    rho, pvalue = _pearson.pearson(x, y, alternative=alternative)
    assert rho == pytest.approx(-0.6298609740949046, abs=1e-15)
    assert pvalue == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize(
    "values",
    [
        [],
        [0],
        [1, 2],
        [1, 1, 1],
        [1, 2, np.inf],
        [-np.inf, 2, 3],
        [1, np.nan, 3],
    ],
)
def test_undefined(values) -> None:
    x = np.array(values)
    y = np.arange(x.size)
    for pair in ((x, y), (y, x)):
        rho, pvalue = _pearson.pearson(*pair, alternative="two-sided")
        assert math.isnan(rho)
        assert math.isnan(pvalue)


@pytest.mark.parametrize(
    "dtype", [np.int64, np.uint64, np.float16, np.float64, np.longdouble]
)
def test_large_offset(dtype) -> None:
    """Preserve unequal spacings in read-only strided samples."""
    offsets = np.array([0, 1, 4, 7])
    if np.issubdtype(dtype, np.integer):
        values = np.iinfo(dtype).max - offsets.astype(dtype)
        expected = 12 / math.sqrt(150)
    else:
        values = dtype(1) + np.finfo(dtype).eps * offsets.astype(dtype)
        expected = -12 / math.sqrt(150)
    x = values[::-1]
    x.flags.writeable = False
    y = np.arange(4)
    result = _pearson.pearson(x, y, alternative="two-sided")
    assert result == pytest.approx((expected, 1 - abs(expected)), abs=1e-15)


@pytest.mark.parametrize(
    "x",
    [
        np.array([-(2**63), 0, 2**63 - 1], dtype=np.int64),
        np.array([-np.finfo(float).max, 0, np.finfo(float).max]),
        np.array([-math.ulp(0.0), 0, math.ulp(0.0)]),
    ],
)
def test_extreme_scales(x) -> None:
    with np.errstate(all="raise"):
        rho, pvalue = _pearson.pearson(
            x, np.array([0, 1, 0]), alternative="two-sided"
        )
    assert rho == pytest.approx(0, abs=1e-15)
    assert pvalue == pytest.approx(1, abs=1e-15)


def test_nearly_perfect_correlation() -> None:
    """Keep the last representable step below one for 1 / sqrt(1 + 2**-52)."""
    x = np.array([-1, 0, 1, 0])
    y = np.array([-1.0, 2**-26, 1.0, -(2**-26)])
    rho, pvalue = _pearson.pearson(x, y, alternative="two-sided")
    assert rho == math.nextafter(1.0, 0.0)
    assert pvalue == pytest.approx(2**-53, rel=1e-14, abs=0)
    assert _moments.pearson(x.astype(float), -y) == -rho


def test_perfect_correlation() -> None:
    x = np.array([2, 1, 8, -1, 2])
    y = 3.0 * x + 5.0
    assert _pearson.pearson(x, y, alternative="greater") == (1.0, 0.0)
    assert _pearson.pearson(x, y, alternative="less") == (1.0, 1.0)
    assert _pearson.pearson(x, -y, alternative="greater") == (-1.0, 1.0)
    assert _pearson.pearson(x, -y, alternative="less") == (-1.0, 0.0)


@pytest.mark.parametrize("r", [0.0, 0.3, 0.75, 0.95, math.nextafter(1.0, 0.0)])
def test_small_samples(r: float) -> None:
    """Check both signs against closed forms of the exact null distribution."""
    for size, expected in (
        (3, 2 * math.acos(r) / math.pi),
        (4, 1 - r),
        (6, (1 - r) ** 2 * (1 + r / 2)),
    ):
        for rho in (r, -r):
            actual = _pearson.pvalue(rho, size, "two-sided")
            assert actual == pytest.approx(expected, rel=1e-14, abs=0)


@pytest.mark.parametrize(
    ("size", "rho", "reference"),
    [
        (123, 0.99998, 6.081705058120491e-268),
        (1_000, 0.1, 0.0015441161074010931),
        (10**6, 0.0014142, 0.15730349932658982),
        (10**6, 0.0014143, 0.15727414825510916),
        (10**9, math.nextafter(math.sqrt(2e-9), 0), 0.1572992073616158),
        (10**9, math.sqrt(2e-9), 0.15729920736161573),
        (10**9, math.nextafter(math.sqrt(2e-9), 1), 0.15729920736161568),
        (10**9, 0.00015, 2.1014357406368747e-06),
        (10**9, 0.001, 1.795385680939037e-219),
    ],
)
def test_tail(size: int, rho: float, reference: float) -> None:
    """Match the regularized incomplete beta function at 60 digits in mpmath."""
    tolerance = 2e-15 * max(1.0, -math.log(reference))
    for r, alternative in ((rho, "greater"), (-rho, "less")):
        actual = _pearson.pvalue(r, size, alternative)
        assert actual == pytest.approx(reference / 2, rel=tolerance, abs=0)


def test_invalid_batch_inputs() -> None:
    columns = np.arange(8.0).reshape(2, 4)

    def run(i=0, j=1, *, size=1, workspace=None, alternative="two-sided"):
        _moments.pearson_batch(
            columns,
            np.array([i], dtype=np.intp),
            np.array([j], dtype=np.intp),
            np.empty(1),
            np.empty(size),
            np.empty(1, dtype=np.intp),
            workspace,
            True,
            alternative,
            _pearson._density_at_zero,
        )

    with pytest.raises(ValueError, match="alternative"):
        run(alternative="unknown")
    with pytest.raises(ValueError, match="one entry"):
        run(size=0)
    with pytest.raises(ValueError, match="two workspace rows"):
        run()
    with pytest.raises(ValueError, match="two workspace rows"):
        run(workspace=np.empty((1, 4)))
    with pytest.raises(ValueError, match="insufficient workspace"):
        run(workspace=np.empty((2, 3)))
    for i, j in [(-1, 0), (2, 0), (0, -1), (0, 2)]:
        with pytest.raises(IndexError, match="sample index"):
            run(i, j, workspace=np.empty((2, 4)))
