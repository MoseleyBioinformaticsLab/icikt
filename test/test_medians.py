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
import pandas as pd
import pytest

import icikt
from icikt import _masking

pytestmark = pytest.mark.filterwarnings("error")


def test_default_columns() -> None:
    data = pd.DataFrame({"z": [1, 0, 0], "a": [1, 2, np.nan], "b": [1, 3, 5]})
    before = data.copy()
    result = icikt.calculate_matrix_medians(data)
    np.testing.assert_array_equal(result, [0, np.nan, 3])
    np.testing.assert_array_equal(
        icikt.calculate_matrix_medians(data, na_rm=np.bool_(True)), [0, 1.5, 3]
    )
    pd.testing.assert_frame_equal(data, before)


def test_read_only_rows() -> None:
    values = np.array([[4, 9, 2, 9], [3, 9, 0, 9], [8, 9, 5, 9]])
    data = values[::-1, ::2]
    before = data.copy()
    data.flags.writeable = False
    result = icikt.calculate_matrix_medians(data, use="row")
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, [6.5, 1.5, 3])
    np.testing.assert_array_equal(data, before)


@pytest.mark.parametrize("shape", [(0, 3), (4, 0), (0, 0), (3, 4)])
@pytest.mark.parametrize("na_rm", [False, True])
def test_missing_or_empty(shape, na_rm) -> None:
    data = np.full(shape, np.nan)
    for use, count in zip(("row", "col"), shape, strict=True):
        result = icikt.calculate_matrix_medians(data, use=use, na_rm=na_rm)
        np.testing.assert_array_equal(result, np.full(count, np.nan))


def test_infinities() -> None:
    data = np.array([[-np.inf, np.inf, 2], [np.inf, 0, -np.inf], [np.nan] * 3])
    result = icikt.calculate_matrix_medians(data, na_rm=True)
    np.testing.assert_array_equal(result, [np.nan, np.inf, -np.inf])


@pytest.mark.parametrize(
    "dtype", [np.float16, np.float32, np.float64, np.longdouble]
)
def test_extreme_midpoints(dtype) -> None:
    high = np.finfo(dtype).max
    data = np.array([[high, -high, -high], [high, -high, high]], dtype=dtype)
    result = icikt.calculate_matrix_medians(data)
    np.testing.assert_array_equal(result, [high, -high, 0])


def test_subnormal_midpoint() -> None:
    smallest = math.ulp(0.0)
    data = np.array([[smallest], [smallest]])
    assert icikt.calculate_matrix_medians(data)[0] == smallest


def test_integer_midpoints() -> None:
    limits = np.iinfo(np.int64)
    data = np.array([[limits.min, limits.max], [limits.max, limits.max]])
    result = icikt.calculate_matrix_medians(data)
    np.testing.assert_array_equal(result, [-0.5, float(limits.max)])


def test_unsigned_midpoint() -> None:
    """Keep low bits until after the sum, even when it exceeds uint64."""
    high = 2**63
    values = np.array([[high, high], [high + 2049, high + 2048]], dtype="u8")
    result = icikt.calculate_matrix_medians(values)
    np.testing.assert_array_equal(result, [float(high + 2048), float(high)])


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.longdouble])
@pytest.mark.parametrize("size", [47, 48, 49, 50, 513])
def test_observed_prefix(dtype, size: int) -> None:
    """Reuse the column buffer across different numbers of observations."""
    rng = np.random.default_rng(size)
    data = rng.normal(size=(size, 5)).astype(dtype)
    data[0, 1] = np.nan
    data[:, 2] = np.nan
    data[:-1, 3] = np.nan
    data[:, 4] = data[0, 4]
    data = data[::-1]
    data.flags.writeable = False
    before = data.copy()
    expected = []
    for column in data.T:
        observed = np.sort(column[~np.isnan(column)]).astype(
            np.result_type(dtype, np.float64)
        )
        n = observed.size
        expected.append(
            (observed[(n - 1) // 2] + observed[n // 2]) / 2 if n else np.nan
        )
    result = icikt.calculate_matrix_medians(data, na_rm=True)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(data, before)


def test_unaligned_swapped_rows() -> None:
    """Normalize only the selected row of an unaligned, nonnative array."""
    data = np.ndarray(
        (2, 3),
        dtype=np.dtype("f8").newbyteorder(),
        buffer=bytearray(49),
        offset=1,
    )
    data[:] = [[np.nan, 5, 7], [4, 6, 2]]
    data.flags.writeable = False
    result = icikt.calculate_matrix_medians(data, use="row", na_rm=True)
    np.testing.assert_array_equal(result, [6, 4])


def test_large_strided_columns() -> None:
    """Include the last partial block when omitting missing values."""
    data = np.arange(10_000 * 107, dtype=float).reshape(10_000, 107)
    data[0] = np.nan
    data.flags.writeable = False
    result = icikt.calculate_matrix_medians(data[::-1], na_rm=True)
    np.testing.assert_array_equal(result, data[5000])


def test_explicit_mask() -> None:
    """Propagate marked values or exclude them before selection."""
    data = np.array([[0, 1], [3, 4], [5, 2]], dtype=np.float32)
    mask = data == 0
    np.testing.assert_array_equal(
        _masking.column_medians(data, mask), [np.nan, 2]
    )
    np.testing.assert_array_equal(
        _masking.column_medians(data, mask, na_rm=True), [4, 2]
    )


def test_invalid_buffers() -> None:
    """Validate shapes and dtypes before reading raw column buffers."""
    data = np.ones((4, 2))
    with pytest.raises(ValueError, match="numeric matrix"):
        _masking.column_medians(data.astype(complex))
    with pytest.raises(ValueError, match="numeric matrix"):
        _masking.column_medians(data[0])
    for mask in (data, np.isnan(data[:-1]), np.isnan(data.T)):
        with pytest.raises(ValueError, match="matching boolean mask"):
            _masking.column_medians(data, mask)


def test_invalid_options() -> None:
    data = np.ones((2, 3))
    with pytest.raises(ValueError, match="use"):
        icikt.calculate_matrix_medians(data, use="rows")
    with pytest.raises(TypeError, match="na_rm"):
        icikt.calculate_matrix_medians(data, na_rm=1)
    with pytest.raises(ValueError, match="two-dimensional"):
        icikt.calculate_matrix_medians(data[0])
    with pytest.raises(TypeError, match="dtype"):
        icikt.calculate_matrix_medians(data.astype(str))
