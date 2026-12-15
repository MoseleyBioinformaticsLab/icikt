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
import importlib
import sys
from typing import Literal

import numpy as np
import pytest

import icikt

test_data = ["global", "local"]


def test_missing_extension(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unavailable extension should explain how to rebuild it."""
    monkeypatch.delitem(sys.modules, "icikt.methods")
    monkeypatch.setitem(sys.modules, "icikt.c_kendall_dis", None)

    with pytest.raises(ImportError, match="python -m pip install") as error:
        importlib.import_module("icikt.methods")

    assert isinstance(error.value.__cause__, ModuleNotFoundError)


@pytest.mark.parametrize("perspective", test_data)
def test_icikt(perspective: Literal["global", "local"]) -> None:
    # testing icikt submethod
    array = np.genfromtxt("./test/small_sample.csv", delimiter=",")

    x = array[:, 0]
    y = array[:, 1]

    # preserving the nan replacement done in iciktArray
    x[x == 0] = np.nan
    y[y == 0] = np.nan
    x_fill = np.nanmin(x) - 0.1
    y_fill = np.nanmin(y) - 0.1
    np.nan_to_num(x, copy=False, nan=x_fill)
    np.nan_to_num(y, copy=False, nan=y_fill)

    try:
        tau, p_value, tau_max = icikt.icikt(x, y, perspective=perspective)
    except Exception:
        pytest.fail("Error")


def test_icikt_exact_p_value() -> None:
    x = np.array([1, 2, 3, 4, 5], dtype=float)
    y = np.array([1, 3, 2, 5, 4], dtype=float)

    assert icikt.icikt(x, y) == pytest.approx((0.6, 7 / 30, 1.0))


def test_icikt_array() -> None:
    # testing icikt submethod
    array = np.genfromtxt("./test/small_sample.csv", delimiter=",")

    # testing iciktArray
    try:
        output, correlations, p_values, tau_maxima = icikt.iciktArray(
            dataArray=array, globalNA=[0]
        )
    except Exception:
        pytest.fail("Error")


@pytest.mark.parametrize("dtype, offset", [(float, 0), (np.int64, 2**60)])
def test_icikt_array_local_missing_markers(
    dtype: type[float] | type[np.int64], offset: int
) -> None:
    array = np.array(
        [[0, 0], [offset + 1, 2], [offset + 1, 1], [offset + 2, 3]], dtype=dtype
    )
    original = array.copy()

    _, correlations, _, _ = icikt.iciktArray(
        array, globalNA=[0.0], perspective="local", scaleMax=False
    )

    assert correlations[0, 1] == pytest.approx(np.sqrt(2 / 3))
    np.testing.assert_array_equal(array, original)


def test_icikt_array_local_all_rows_jointly_missing() -> None:
    array = np.array([[0, 0, 1], [0, 0, 2]], dtype=float)

    _, correlations, p_values, tau_maxima = icikt.iciktArray(
        array,
        globalNA=[0.0],
        perspective="local",
        scaleMax=False,
        includeOnly=([0], [1]),
    )

    assert np.isnan(
        [correlations[0, 1], p_values[0, 1], tau_maxima[0, 1]]
    ).all()


def test_error() -> None:
    array = np.genfromtxt("./test/small_sample.csv", delimiter=",")

    x = array[:-1, 0]
    y = array[:, 1]

    # preserving the nan replacement done in iciktArray
    x[x == 0] = np.nan
    y[y == 0] = np.nan
    x_fill = np.nanmin(x) - 0.1
    y_fill = np.nanmin(y) - 0.1
    np.nan_to_num(x, copy=False, nan=x_fill)
    np.nan_to_num(y, copy=False, nan=y_fill)

    try:
        tau, p_value, tau_max = icikt.icikt(x, y)
    except ValueError:
        pass
