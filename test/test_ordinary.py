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
"""Check ordinary Kendall correlations and missing-value policies."""

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

import icikt

pytestmark = pytest.mark.filterwarnings("error")


@pytest.mark.parametrize("use", ["everything", "all.obs", "all"])
def test_global_missing(use: str) -> None:
    """A single NaN suppresses even unrelated self-comparisons."""
    data = np.array([[0, 3, np.nan], [1, 2, 4], [2, 1, 5]])
    for output in (True, False):
        result = icikt.kt_fast(data, use=use, return_matrix=output)
        assert np.isnan(result.tau).all()
        assert np.isnan(result.pvalue).all()
        assert not result.n_values.any()
        assert result.run_time == 0.0


def test_two_vectors() -> None:
    """Infinities and zero are ordinary ranks. Test both diagonals."""
    x = np.array([-np.inf, 0, 1, np.inf])
    y = x[::-1]
    x.flags.writeable = False
    result = icikt.kt_fast(x, y)
    assert isinstance(result, icikt.KendallTauResult)
    assert result.samples == (0, 1)
    np.testing.assert_array_equal(result.tau, [[1, -1], [-1, 1]])
    np.testing.assert_allclose(result.pvalue, 0.04154006700988516)
    np.testing.assert_array_equal(result.n_values, np.full((2, 2), 4))
    assert result.n_values.dtype == np.intp
    assert result.tau.dtype == result.pvalue.dtype == np.float64
    assert 0 < result.run_time < math.inf
    assert not np.shares_memory(result.tau, result.pvalue)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.tau = result.pvalue


def test_mixed_precision() -> None:
    """Avoid rounding adjacent integers when the other sample is float64."""
    x = np.array([2**63, 2**63 + 1, 2**63 + 2], dtype=np.uint64)
    y = np.arange(3, dtype=float)
    result = icikt.kt_fast(x, y)
    np.testing.assert_array_equal(result.tau, 1)


def test_sparse_pairs() -> None:
    """Keep valid pairs even when no row is complete across all samples."""
    data = pd.DataFrame(
        {"b": [3, 2, 1, 0], "a": [0, 1, 2, np.nan], "c": [np.nan] * 3 + [2]}
    )
    before = data.copy()
    complete = icikt.kt_fast(data, use="complete")
    assert np.isnan(complete.tau).all()
    np.testing.assert_array_equal(complete.n_values, 0)
    assert complete.run_time == 0.0
    dense = icikt.kt_fast(data, use="pairwise.complete.obs")
    table = icikt.kt_fast(data, use="pairwise", return_matrix=np.bool_(False))
    assert isinstance(table, icikt.KendallTauTable)
    assert table.samples == dense.samples == ("b", "a", "c")
    assert table.s1 == ("b", "b", "a", "b", "a", "c")
    assert table.s2 == ("a", "c", "c", "b", "a", "c")
    np.testing.assert_array_equal(table.n_values, [3, 1, 0, 4, 3, 1])
    np.testing.assert_array_equal(table.tau, [-1, np.nan, np.nan, 1, 1, np.nan])
    assert table.run_time > 0
    first, second = np.array([[0, 0, 1, 0, 1, 2], [1, 2, 2, 0, 1, 2]])
    for field in ("tau", "pvalue", "n_values"):
        matrix = getattr(dense, field)
        np.testing.assert_array_equal(matrix, matrix.T)
        np.testing.assert_array_equal(
            matrix[first, second], getattr(table, field)
        )
    pd.testing.assert_frame_equal(data, before)
    matrix = icikt.long_to_cor_matrix(table)
    assert matrix.rows == matrix.columns == dense.samples
    np.testing.assert_array_equal(matrix.cor, dense.tau)
    full = icikt.cor_matrix_to_long(dense)
    assert full.rows == full.columns == dense.samples
    np.testing.assert_array_equal(full.cor, dense.tau.T.ravel())


def test_two_observations_and_constant() -> None:
    """Two untied observations have score variance one."""
    data = np.array([[1, 2, 4], [2, 1, 4]])
    result = icikt.kt_fast(data)
    assert result.tau[0, 1] == -1
    assert result.pvalue[0, 1] == pytest.approx(math.erfc(1 / math.sqrt(2)))
    assert np.isnan(result.tau[2]).all()
    assert np.isnan(result.pvalue[2]).all()
    np.testing.assert_array_equal(result.n_values, 2)


@pytest.mark.parametrize("shape", [(0, 0), (0, 2), (3, 0), (1, 1)])
def test_short_matrix(shape: tuple[int, int]) -> None:
    n, size = shape
    data = np.ones(shape)
    dense = icikt.kt_fast(data)
    table = icikt.kt_fast(data, return_matrix=False)
    assert dense.tau.shape == (size, size)
    assert table.tau.shape == (size * (size + 1) // 2,)
    for result in (dense, table):
        assert np.isnan(result.tau).all()
        assert np.isnan(result.pvalue).all()
        np.testing.assert_array_equal(result.n_values, n)


def test_vector_alignment() -> None:
    x = pd.Series([1, 2, 3], index=["a", "b", "c"])
    y = pd.Series([3, 2, 1], index=x.index)
    assert icikt.kt_fast(x, y).tau[0, 1] == -1
    with pytest.raises(ValueError, match="same features"):
        icikt.kt_fast(x, y[::-1])
    with pytest.raises(ValueError, match="same length"):
        icikt.kt_fast(x, np.arange(2))
    with pytest.raises(TypeError, match="two vectors"):
        icikt.kt_fast(x)
    with pytest.raises(TypeError, match="two vectors"):
        icikt.kt_fast([1, 2, 3], y)
    with pytest.raises(ValueError, match="one-dimensional"):
        icikt.kt_fast(np.ones((3, 2)), y)
    with pytest.raises(ValueError, match="two-dimensional"):
        icikt.kt_fast(np.arange(3))


@pytest.mark.parametrize("use", ["", "na.or.complete", "ALL", "missing", None])
def test_invalid_policy(use: object) -> None:
    with pytest.raises(ValueError, match="Invalid use"):
        icikt.kt_fast(np.ones((3, 2)), use=use)


def test_invalid_options() -> None:
    data = np.ones((3, 2))
    with pytest.raises(ValueError, match="alternative"):
        icikt.kt_fast(data, alternative="larger")
    with pytest.raises(TypeError, match="continuity"):
        icikt.kt_fast(data, continuity=1)
    with pytest.raises(TypeError, match="return_matrix"):
        icikt.kt_fast(data, return_matrix="False")
