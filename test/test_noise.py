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
import numpy as np
import pandas as pd
import pytest

import icikt

pytestmark = pytest.mark.filterwarnings("error")


def test_seeded_replicates() -> None:
    """Draw one complete replicate at a time, preserving a read-only view."""
    values = np.array([1.5, np.nan, -2.0, 0])[::-1]
    values.flags.writeable = False
    before = values.copy()
    noise = icikt.add_uniform_noise(
        values, n_rep=np.int64(3), sd=0.5, use_zero=np.bool_(True), rng=51
    )
    expected = np.random.default_rng(51).normal(scale=0.5, size=12)
    np.testing.assert_array_equal(noise.ravel(order="F"), expected)
    centered = icikt.add_uniform_noise(
        values, n_rep=3, sd=0.5, rng=np.uint64(51)
    )
    np.testing.assert_array_equal(centered, noise + values[:, None])
    np.testing.assert_array_equal(values, before)


def test_generator_stream() -> None:
    """Successive calls continue the same stream, skipping zero deviations."""
    rng = np.random.default_rng(563)
    values = pd.Series([8, -2, 0], index=["z", "a", "b"])
    first = icikt.add_uniform_noise(values, sd=2, rng=rng)
    fixed = icikt.add_uniform_noise(values, n_rep=2, sd=0, rng=rng)
    rest = icikt.add_uniform_noise(values, n_rep=3, sd=2, rng=rng)
    whole = icikt.add_uniform_noise(values, n_rep=4, sd=2, rng=563)
    np.testing.assert_array_equal(first, whole[:, :1])
    np.testing.assert_array_equal(rest, whole[:, 1:])
    np.testing.assert_array_equal(fixed, [[8, 8], [-2, -2], [0, 0]])


def test_repeated_deviations() -> None:
    """R repeats a vector of deviations down columns, across boundaries."""
    rng = np.random.default_rng(810)
    result = icikt.add_uniform_noise(
        np.arange(3),
        n_rep=4,
        sd=np.array([2, 0, 1.5, 0]),
        use_zero=True,
        rng=rng,
    )
    reference = np.random.default_rng(810)
    expected = np.zeros(12)
    expected[::2] = reference.normal(scale=[2, 1.5] * 3)
    np.testing.assert_array_equal(result, expected.reshape(4, 3).T)
    assert rng.random() == reference.random()


@pytest.mark.parametrize(
    "deviations",
    [
        [2, 0, 3, 1],
        [0, 1, 0, 0, 0, 0, 2],
        [2, 1, 3],
        [0, 0],
        [0] * 15 + [1],
    ],
    ids=["partial", "sparse", "positive", "zero", "unused-positive"],
)
@pytest.mark.parametrize("use_zero", [False, True])
def test_scale_cycles(deviations: list[int], *, use_zero: bool) -> None:
    """Match the draws and stream position through a partial final cycle."""
    values = np.array([0.5, 2, -1, np.nan, 4])
    sd = np.array(deviations[::-1], dtype=float)[::-1]
    sd.flags.writeable = False
    rng = np.random.default_rng(842)
    result = icikt.add_uniform_noise(
        values, n_rep=3, sd=sd, use_zero=use_zero, rng=rng
    )

    reference = np.random.default_rng(842)
    expected = np.zeros(15)
    for i in range(expected.size):
        scale = deviations[i % len(deviations)]
        if scale:
            expected[i] = reference.normal(scale=scale)
    expected = expected.reshape(3, 5).T
    if not use_zero:
        expected += values[:, None]
    np.testing.assert_array_equal(result, expected, strict=True)
    np.testing.assert_array_equal(sd, deviations)
    assert rng.random() == reference.random()


def test_unaligned_deviations() -> None:
    """Read a nonaligned float64 vector without changing the caller's data."""
    sd = np.ndarray(3, dtype=np.float64, buffer=bytearray(25), offset=1)
    sd[:] = [0, 2, 3]
    sd.flags.writeable = False
    result = icikt.add_uniform_noise(0, sd=sd, n_rep=3, rng=34)
    draws = np.random.default_rng(34).normal(scale=[2, 3])
    np.testing.assert_array_equal(result, [[0, *draws]])


@pytest.mark.parametrize("use_zero", [False, True])
def test_moments(*, use_zero: bool) -> None:
    values = np.array([-2, 3, 7])
    result = icikt.add_uniform_noise(
        values, n_rep=50_000, sd=1.5, use_zero=use_zero, rng=4321
    )
    np.testing.assert_allclose(
        result.mean(axis=1), 0 if use_zero else values, atol=0.04
    )
    np.testing.assert_allclose(result.std(axis=1), 1.5, atol=0.03)


def test_single_value() -> None:
    result = icikt.add_uniform_noise(2, sd=0)
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, [[2]])
    scalar = icikt.add_uniform_noise(np.array(3), sd=1, n_rep=4, rng=71)
    assert scalar.shape == (1, 4)


@pytest.mark.parametrize(("size", "count"), [(0, 0), (0, 4), (3, 0)])
def test_empty_output(size: int, count: int) -> None:
    result = icikt.add_uniform_noise(np.arange(size), sd=1, n_rep=count)
    assert result.shape == (size, count)


def test_unused_deviations() -> None:
    """Check the whole vector before consuming any random draws."""
    rng = np.random.default_rng(23)
    sd = np.array([1, 2, -1])
    with pytest.raises(ValueError, match="sd"):
        icikt.add_uniform_noise(0, sd=sd, rng=rng)
    result = icikt.add_uniform_noise(0, sd=sd[:2], n_rep=0, rng=rng)
    assert result.shape == (1, 0)
    assert rng.random() == np.random.default_rng(23).random()


@pytest.mark.parametrize(
    ("options", "error", "name"),
    [
        ({"value": None}, TypeError, "value"),
        ({"value": np.array(["1", "2"])}, TypeError, "value"),
        ({"value": np.ones((2, 3))}, ValueError, "value"),
        ({"sd": True}, TypeError, "sd"),
        ({"sd": -1}, ValueError, "sd"),
        ({"sd": np.inf}, ValueError, "sd"),
        ({"sd": np.array([1, np.nan])}, ValueError, "sd"),
        ({"sd": np.array([])}, ValueError, "sd"),
        ({"n_rep": True}, TypeError, "n_rep"),
        ({"n_rep": 1.5}, TypeError, "n_rep"),
        ({"n_rep": -1}, ValueError, "n_rep"),
        ({"use_zero": 0}, TypeError, "use_zero"),
        ({"rng": -1}, ValueError, "rng"),
        ({"rng": "42"}, TypeError, "rng"),
    ],
)
def test_invalid_options(options, error, name) -> None:
    rng = np.random.default_rng(51)
    with pytest.raises(error, match=name):
        icikt.add_uniform_noise(**({"value": 2, "sd": 1, "rng": rng} | options))
    assert rng.random() == np.random.default_rng(51).random()
