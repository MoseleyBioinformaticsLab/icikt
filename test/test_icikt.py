import importlib
import pytest as pt
import os
import icikt
import numpy as np
import sys

test_data = [
    'global',
    'local'
]


def test_missing_extension(monkeypatch: pt.MonkeyPatch) -> None:
    """An unavailable extension should explain how to rebuild it."""
    monkeypatch.delitem(sys.modules, "icikt.methods")
    monkeypatch.setitem(sys.modules, "icikt.c_kendall_dis", None)

    with pt.raises(ImportError, match="python -m pip install") as error:
        importlib.import_module("icikt.methods")

    assert isinstance(error.value.__cause__, ModuleNotFoundError)


@pt.mark.parametrize('persp', test_data)
def test_icikt(persp):
    # testing icikt submethod
    array = np.genfromtxt('./test/small_sample.csv', delimiter=",")

    x = array[:, 0]
    y = array[:, 1]

    # preserving the nan replacement done in iciktArray
    x[x == 0] = np.nan
    y[y == 0] = np.nan
    naReplaceX = np.nanmin(x) - 0.1
    naReplaceY = np.nanmin(y) - 0.1
    np.nan_to_num(x, copy=False, nan=naReplaceX)
    np.nan_to_num(y, copy=False, nan=naReplaceY)

    try:
        corr, pVal, tMax = icikt.icikt(x, y, perspective=persp)
    except Exception:
        pt.fail("Error")


def test_icikt_exact_pvalue():
    x = np.array([1, 2, 3, 4, 5], dtype=float)
    y = np.array([1, 3, 2, 5, 4], dtype=float)

    assert icikt.icikt(x, y) == pt.approx((0.6, 7 / 30, 1.0))


def test_iciktArray():
    # testing icikt submethod
    array = np.genfromtxt('./test/small_sample.csv', delimiter=",")

    # testing iciktArray
    try:
        out, corr, pVal, tMax = icikt.iciktArray(dataArray=array, globalNA=[0])
    except Exception:
        pt.fail("Error")


@pt.mark.parametrize("dtype, offset", [(float, 0), (np.int64, 2 ** 60)])
def test_iciktArray_local_globalNA(dtype, offset):
    array = np.array([[0, 0], [offset + 1, 2], [offset + 1, 1], [offset + 2, 3]], dtype=dtype)
    original = array.copy()

    _, corr, _, _ = icikt.iciktArray(
        array, globalNA=[0.0], perspective="local", scaleMax=False
    )

    assert corr[0, 1] == pt.approx(np.sqrt(2 / 3))
    np.testing.assert_array_equal(array, original)


def test_iciktArray_local_all_rows_jointly_missing():
    array = np.array([[0, 0, 1], [0, 0, 2]], dtype=float)

    _, corr, pVal, tMax = icikt.iciktArray(
        array, globalNA=[0.0], perspective="local", scaleMax=False, includeOnly=([0], [1])
    )

    assert np.isnan([corr[0, 1], pVal[0, 1], tMax[0, 1]]).all()


def test_error():
    array = np.genfromtxt('./test/small_sample.csv', delimiter=",")

    x = array[:-1, 0]
    y = array[:, 1]

    # preserving the nan replacement done in iciktArray
    x[x == 0] = np.nan
    y[y == 0] = np.nan
    naReplaceX = np.nanmin(x) - 0.1
    naReplaceY = np.nanmin(y) - 0.1
    np.nan_to_num(x, copy=False, nan=naReplaceX)
    np.nan_to_num(y, copy=False, nan=naReplaceY)

    try:
        corr, pVal, tMax = icikt.icikt(x, y)
    except ValueError:
        pass
