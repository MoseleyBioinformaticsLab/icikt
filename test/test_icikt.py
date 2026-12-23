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
from collections.abc import Callable
from concurrent import futures
import dataclasses
from fractions import Fraction
import importlib
import inspect
import itertools
import math
import multiprocessing
from multiprocessing import shared_memory
import os
import pathlib
import subprocess
import sys
import time
from typing import Any, Literal
from unittest import mock

import numpy as np
from numpy.typing import NDArray
import pytest

import icikt
from icikt import _correlations
from icikt import _defaults
from icikt import _execution
from icikt import _kendall
from icikt import _masking
from icikt import _missing
from icikt import _pairs
from icikt import _results
from icikt import _selection
from icikt import _validation

_MATRIX_FUNCTIONS = (
    icikt.ici_kendalltau,
    icikt.pairwise_completeness,
    icikt.test_left_censorship,
)


def _statistics(result: icikt.ICIKtResult) -> tuple[float, float, float, float]:
    """Collect the four statistics shared by all pair results."""
    return result.tau, result.pvalue, result.tau_max, result.completeness


@pytest.mark.parametrize(
    "module, extension",
    [
        ("_censoring", "_binomial"),
        ("_kendall", "_discordance"),
        ("_missing", "_masking"),
        ("_noise", "_sampling"),
        ("_pearson", "_moments"),
        ("_selection", "_pairs"),
        ("cli", "_formatting"),
        ("cli", "_parsing"),
    ],
)
def test_missing_extension(
    monkeypatch: pytest.MonkeyPatch, module: str, extension: str
) -> None:
    """An unavailable extension should explain how to rebuild it."""
    monkeypatch.delitem(sys.modules, f"icikt.{module}")
    monkeypatch.setitem(sys.modules, f"icikt.{extension}", None)

    with pytest.raises(ImportError, match="python -m pip install") as error:
        importlib.import_module(f"icikt.{module}")

    assert extension in str(error.value)
    assert isinstance(error.value.__cause__, ModuleNotFoundError)


@pytest.mark.parametrize(
    "extension",
    [
        "_binomial",
        "_discordance",
        "_masking",
        "_moments",
        "_pairs",
        "_sampling",
    ],
)
def test_missing_extension_from_root(extension: str) -> None:
    """Importing the package must reach the module with the explanation."""
    script = (
        f"import sys; sys.modules['icikt.{extension}'] = None; import icikt"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert (
        f"ImportError: Could not load the icikt.{extension} extension"
        in result.stderr
    )


def test_default_missing_markers() -> None:
    """Default markers must be immutable across calls and analyses."""
    for function, parameter in (
        (icikt.ici_kendalltau, "global_na"),
        (icikt.pairwise_completeness, "global_na"),
        (icikt.test_left_censorship, "global_na"),
        (_missing.missing_value_mask, "markers"),
    ):
        markers = inspect.signature(function).parameters[parameter].default
        assert isinstance(markers, tuple)
        np.testing.assert_equal(markers, (np.nan, np.inf, 0))


@pytest.mark.parametrize(
    "dtype", [np.float16, np.float32, np.float64, np.longdouble]
)
def test_default_floating_mask(dtype) -> None:
    """Classify signed zeros and nonfinite values in the input precision."""
    limits = np.finfo(dtype)
    data = np.array(
        [
            [0, -0.0, np.nan, np.inf, -np.inf],
            [1, -1, limits.max, -limits.max, limits.smallest_subnormal],
        ],
        dtype=dtype,
    )
    unaligned = np.ndarray(
        data.shape, dtype=dtype, buffer=bytearray(data.nbytes + 1), offset=1
    )
    unaligned[:] = data
    for values in (
        data,
        data.T,
        data[::-1, ::-2],
        np.broadcast_to(data[0], (3, 5)),
        data.astype(data.dtype.newbyteorder()),
        unaligned,
        data[:0],
        data[:, :0],
    ):
        values.flags.writeable = False
        before = values.tobytes()
        expected = ~np.isfinite(values) | (values == 0)
        mask = _missing.missing_value_mask(values)
        np.testing.assert_array_equal(mask, expected, strict=True)
        np.testing.assert_array_equal(
            mask, _missing.missing_value_mask(values, [np.nan, -np.inf, 0])
        )
        assert values.tobytes() == before


def test_default_mask_matches_markers() -> None:
    """Hardcoded default markers must agree with the shared constant."""
    data = np.array(
        [[np.nan, np.inf, -np.inf, 0, 1, *_defaults.MISSING_MARKERS]]
    )
    np.testing.assert_array_equal(
        _masking.default_mask(data),
        _masking.custom_mask(data, _defaults.MISSING_MARKERS),
    )


def test_default_mask_all_float16_values() -> None:
    """Include every NaN payload, both signed zeros and all subnormals."""
    data = np.arange(2**16, dtype=np.uint16).view(np.float16).reshape(256, 256)
    expected = ~np.isfinite(data) | (data == 0)
    np.testing.assert_array_equal(_missing.missing_value_mask(data), expected)


@pytest.mark.parametrize("data", [np.ones(3), np.ones((2, 2), dtype=complex)])
def test_mask_requires_real_matrix(data: NDArray[np.number]) -> None:
    with pytest.raises(ValueError, match="numeric matrix"):
        _masking.default_mask(data)
    with pytest.raises(ValueError, match="numeric matrix"):
        _masking.custom_mask(data, (np.nan, -99))


@pytest.mark.parametrize(
    "markers, error",
    [
        (None, TypeError),
        (0, TypeError),
        ("", TypeError),
        (b"0", TypeError),
        (np.array(0), ValueError),
        (np.empty((0, 2)), ValueError),
    ],
)
def test_invalid_marker_collection(
    markers: object, error: type[Exception]
) -> None:
    for analyze in _MATRIX_FUNCTIONS:
        with pytest.raises(error, match="global_na"):
            analyze(np.ones((3, 2)), global_na=markers)


@pytest.mark.parametrize(
    "marker",
    [
        False,
        np.bool_(True),
        "0",
        1j,
        [0],
        np.array([0]),
        np.timedelta64(1, "D"),
        np.datetime64("NaT", "D"),
    ],
)
def test_invalid_marker_in_generator(marker: object) -> None:
    """Report the offending position before modifying data or starting work."""
    data = np.array([[0.0, 1], [2, 3], [4, 5]])
    original = data.copy()
    for analyze in _MATRIX_FUNCTIONS:
        with pytest.raises(TypeError, match=r"global_na\[1\]"):
            analyze(data, global_na=iter([0, marker]))
        np.testing.assert_array_equal(data, original)


def test_missing_marker_generator() -> None:
    data = np.array([[np.nan, np.inf, -np.inf, 0, -99, 1]])
    markers = iter([np.nan, np.float32(-np.inf), np.int64(-99)])
    mask = _missing.missing_value_mask(data, markers)
    np.testing.assert_array_equal(
        mask, [[True, True, True, False, True, False]]
    )
    assert not _missing.missing_value_mask(data, ()).any()


@pytest.mark.parametrize(
    "markers, include_nan, nan, inf",
    [
        ((-99, 1), False, False, False),
        ((-99, 1), True, True, False),
        ((np.float32(np.nan), -99, 1), False, True, False),
        ((-np.inf, -99, np.inf, 1), False, False, True),
        ((-99, np.inf, 1), True, True, True),
    ],
)
def test_custom_floating_mask(markers, include_nan, nan, inf) -> None:
    """Combine finite markers with independent NaN and infinity policies."""
    data = np.array([[np.nan, -np.inf, np.inf], [-99, 0, 1]])
    expected = np.array([[nan, inf, inf], [True, False, True]])
    for values, matches in (
        (data, expected),
        (data.T, expected.T),
        (data[::-1], expected[::-1]),
        (data.astype(data.dtype.newbyteorder()), expected),
        (data[:0], expected[:0]),
    ):
        values.flags.writeable = False
        mask = _missing.missing_value_mask(
            values, iter(markers), include_nan=include_nan
        )
        np.testing.assert_array_equal(mask, matches, strict=True)


def test_nonfinite_markers() -> None:
    """Mark either infinity and NaN while keeping signed zeros observed."""
    data = np.array([[np.nan, np.inf, -np.inf, 0.0, -0.0, 1.0]])
    markers = np.array([np.nan, np.inf, -np.inf], dtype=np.float32)
    np.testing.assert_array_equal(
        _missing.missing_value_mask(data, markers), ~np.isfinite(data)
    )


def test_floating_marker_precision() -> None:
    """Preserve NumPy scalar promotion when combining marker comparisons."""
    data = np.array([[0.1, np.nan]], dtype=np.float32)
    for marker in (0.1, np.float64(0.1)):
        np.testing.assert_array_equal(
            _missing.missing_value_mask(data, (np.nan, marker)),
            np.isnan(data) | (data == marker),
        )
    wider = np.nextafter(np.longdouble(1), np.longdouble(2))
    data = np.array([[1.0, np.inf, np.nan]])
    np.testing.assert_array_equal(
        _missing.missing_value_mask(data, (np.inf, wider)),
        np.isinf(data) | (data == wider),
    )


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_exact_integer_markers(dtype: type[np.int64] | type[np.uint64]) -> None:
    """A marker must not mask an adjacent integer beyond float precision."""
    data = np.array([[2**60, 2**60 + 1, 0, 1]], dtype=dtype)
    markers = [float(2**60), np.nan, np.inf, -np.inf, 0.5]
    np.testing.assert_array_equal(
        _missing.missing_value_mask(data, markers),
        [[True, False, False, False]],
    )
    np.testing.assert_array_equal(
        _missing.missing_value_mask(data, [np.nan, 2**60 + 1]),
        [[False, True, False, False]],
    )


@pytest.mark.parametrize(
    "data",
    [
        np.array([[0, 2**60 + 1], [2**60, 2**60 + 2], [2**60 + 1, 0]]),
        np.array([[0, 2**64 - 1], [2**64 - 2, 1], [2**63, 0]], dtype=np.uint64),
        np.array([[0, 1.5], [-np.inf, np.nextafter(1.5, 2)], [np.nan, 0]]),
    ],
    ids=["int64", "uint64", "float"],
)
def test_missing_as_nan_preserves_order(data: NDArray[np.number]) -> None:
    """Converting to NaN must not merge observations or modify the input."""
    original = data.copy()
    mask = data == 0
    converted = _missing.missing_as_nan(data, mask)

    assert not np.shares_memory(converted, data)
    np.testing.assert_array_equal(data, original)
    missing = mask | np.isnan(original)
    np.testing.assert_array_equal(np.isnan(converted), missing)
    before, after = original[~missing], converted[~missing]
    for compare in (np.less, np.equal):
        np.testing.assert_array_equal(
            compare.outer(after, after), compare.outer(before, before)
        )


def test_missing_as_nan_without_missing_values() -> None:
    """Skip the copy when float64 data has no entry to replace."""
    data = np.array([[0.5, 1], [2, np.nan]])
    assert _missing.missing_as_nan(data, np.zeros(data.shape, bool)) is data


@pytest.mark.parametrize(
    "values",
    [
        np.array([2**60 + 2, 2**60, 2**60 + 1, 0]),
        np.array([2**64 - 1, 2**64 - 2, 2**63, 1], dtype=np.uint64),
        np.array([-(2**53), 0, 7, 2**53]),
        np.array([1, np.nextafter(np.float32(1), 2), np.nan], np.float32),
        np.array([0.5, 1.5, np.nan, 0.5], dtype=np.float16),
        np.array([2, 1, np.nan, 3], dtype=">f8"),
        1 + np.arange(4, dtype=np.longdouble) * np.finfo(np.longdouble).eps,
        np.array([], dtype=np.int64),
    ],
    ids=[
        "int64",
        "uint64",
        "exact-int64",
        "float32",
        "float16",
        "big-endian",
        "longdouble",
        "empty",
    ],
)
def test_as_float64_preserves_order(values: NDArray[np.number]) -> None:
    """Convert to native float64 without merging or reordering values."""
    original = values.copy()
    converted = _missing.as_float64(values)

    assert converted.dtype == np.float64
    assert converted.dtype.isnative
    np.testing.assert_array_equal(values, original)
    missing = np.isnan(original)
    np.testing.assert_array_equal(np.isnan(converted), missing)
    before, after = original[~missing], converted[~missing]
    for compare in (np.less, np.equal):
        np.testing.assert_array_equal(
            compare.outer(after, after), compare.outer(before, before)
        )


def test_as_float64_returns_float64_input() -> None:
    values = np.array([0.5, np.nan])
    assert _missing.as_float64(values) is values


def test_integer_precision() -> None:
    """Integers beyond float64 precision keep their order in comparisons."""
    x = np.array([2**60 + 2, 2**60, 2**60 + 1, 0])
    y = np.array([3, 1, 2, 0])

    assert icikt.ici_kt(x, y) == icikt.ici_kt(y, y)
    np.testing.assert_array_equal(
        icikt.ici_kendalltau(np.c_[x, y], global_na=()).raw,
        icikt.ici_kendalltau(np.c_[y, y], global_na=()).raw,
    )


@pytest.mark.parametrize(
    "perspective, expected",
    [("global", (0, 1, 1, 3 / 4)), ("local", (-1, 1 / 3, 1, 1))],
    ids=["global", "local"],
)
def test_jointly_missing_feature(
    perspective: Literal["global", "local"],
    expected: tuple[float, float, float, float],
) -> None:
    """The jointly missing feature adds three concordant pairs globally."""
    x = np.array([np.nan, 1, 2, 3])
    y = np.array([np.nan, 3, 2, 1])

    assert _statistics(
        icikt.ici_kt(x, y, perspective=perspective)
    ) == pytest.approx(expected)


def test_default_perspectives() -> None:
    """Pairs default to local and matrices to global, as in R."""
    x = np.array([np.nan, 1, 2, 3])
    y = np.array([np.nan, 3, 2, 1])

    assert _statistics(icikt.ici_kt(x, y)) == pytest.approx((-1, 1 / 3, 1, 1))
    result = icikt.ici_kendalltau(np.c_[x, y], global_na=())
    assert result.keep.all()
    assert (
        result.raw[0, 1],
        result.pvalue[0, 1],
        result.tau_max[0, 1],
        result.completeness[0, 1],
    ) == pytest.approx((0, 1, 1, 3 / 4))


def test_pair_result() -> None:
    """Report builtin floats by name in a result that cannot be rebound."""
    x = np.array([1, 2, 3, 4, 5], dtype=float)
    result = icikt.ici_kt(x, np.array([1, 3, 2, 5, 4], dtype=float))

    assert [type(value) for value in _statistics(result)] == [float] * 4
    assert result.diagnostics is None
    assert repr(result) == (
        f"ICIKtResult(tau=0.6, pvalue={result.pvalue!r}, "
        "tau_max=1.0, completeness=1.0, diagnostics=None)"
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.tau = 0


def test_pair_diagnostics() -> None:
    """Diagnostics leave the exact test and its uncorrected score intact."""
    x = np.arange(1, 6)
    y = np.array([1, 3, 2, 5, 4])
    result = icikt.ici_kt(x, y, diagnostics=np.bool_(True), continuity=True)
    assert _statistics(result) == _statistics(icikt.ici_kt(x, y))
    details = result.diagnostics
    assert isinstance(details, icikt.ICIKtDiagnostics)
    assert details.method == "exact"
    assert details.score == details.adjusted_score == 6
    assert details.variance == pytest.approx(50 / 3)
    assert details.z_score == pytest.approx(6 / math.sqrt(50 / 3))
    with pytest.raises(dataclasses.FrozenInstanceError):
        details.score = 0


@pytest.mark.parametrize("value", [1, "True", None, np.array(True)])
def test_invalid_diagnostics(value: object) -> None:
    x = np.arange(3)
    with pytest.raises(TypeError, match="diagnostics must be a boolean"):
        icikt.ici_kt(x, x, diagnostics=value)


def test_matrix_result_storage() -> None:
    """Unscaled output must not share storage with any other matrix."""
    data = np.array([[1, 3, 0], [2, 2, 3], [3, 1, 2]], dtype=float)
    result = icikt.ici_kendalltau(data, scale_max=False)

    matrices = [
        getattr(result, field.name)
        for field in dataclasses.fields(result)
        if field.name not in ("samples", "run_time")
    ]
    for first, second in itertools.combinations(matrices, 2):
        assert not np.shares_memory(first, second)
    assert result.compared.dtype == bool
    assert result.keep.dtype == bool
    assert not np.shares_memory(result.keep, data)
    assert isinstance(result.run_time, float)
    assert 0 < result.run_time < math.inf
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.cor = result.raw


def test_keep_before_selection_and_filtering() -> None:
    """Keep the shared gap and the unselected sample in the full mask."""
    data = np.array([[0, 0, 1], [1, 2, 0], [2, 1, 3], [3, 3, np.inf]])
    result = icikt.ici_kendalltau(
        data, include_only=([0], [1]), perspective="local"
    )
    np.testing.assert_array_equal(
        result.keep, [[0, 1, 1, 1], [0, 1, 1, 1], [1, 0, 1, 0]]
    )
    np.testing.assert_array_equal(
        result.completeness.diagonal(), result.keep.mean(axis=1)
    )
    assert result.completeness[0, 1] == 1


def test_comparison_run_time() -> None:
    """Measure only the elapsed seconds spent running comparisons."""
    with (
        mock.patch.object(
            _correlations, "perf_counter", return_value=0.0
        ) as clock,
        mock.patch.object(_missing, "missing_as_nan") as prepare,
        mock.patch.object(_kendall, "ici_batch") as batch,
        mock.patch.object(_results.KendallAccumulator, "store") as store,
        mock.patch.object(_defaults, "PAIR_BATCH_SIZE", 2),
    ):

        def prepared(data, _mask):
            clock.return_value = 2.0
            return data

        def compared(pairs, **kwargs: object) -> None:
            clock.return_value += 0.125 * len(pairs)

        def stored(*args: object) -> None:
            clock.return_value += 1.0

        prepare.side_effect = prepared
        batch.side_effect = compared
        store.side_effect = stored
        result = icikt.ici_kendalltau(np.ones((3, 3)))

    assert result.run_time == 0.375


@pytest.mark.parametrize("perspective", ["global", "local"])
def test_reuse_selected_ranks(monkeypatch, perspective) -> None:
    """Rank only requested samples, once across batches and diagonals."""
    data = np.array(
        [
            [0, 0, 0, 6, 1],
            [0, 0, 1, 5, 2],
            [0, 2, 1, 4, 3],
            [1, 2, 0, 4, 4],
            [1, 1, 3, 2, 5],
            [2, 1, 0, 1, 6],
        ],
        dtype=float,
    )
    data.flags.writeable = False
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", 1)
    with mock.patch.object(
        _kendall, "KendallRanks", wraps=_kendall.KendallRanks
    ) as rank:
        table = icikt.ici_kendalltau(
            data,
            perspective=perspective,
            diag_good=False,
            include_only=([0, 0, 0, 1, 3], [1, 2, 3, 1, 3]),
            alternative="greater",
            continuity=True,
            return_matrix=False,
        )
    assert rank.call_count == 4
    columns = np.where(data == 0, np.nan, data).T
    for k, (i, j) in enumerate(zip(table.s1, table.s2, strict=True)):
        expected = icikt.ici_kt(
            columns[i],
            columns[j],
            perspective=perspective,
            alternative="greater",
            continuity=True,
        )
        np.testing.assert_equal(table.raw[k], expected.tau)
        np.testing.assert_equal(table.pvalue[k], expected.pvalue)
        np.testing.assert_equal(table.tau_max[k], expected.tau_max)
        np.testing.assert_equal(table.completeness[k], expected.completeness)


def test_disjoint_pairs_skip_rank_storage() -> None:
    """Independent comparisons do not need reusable rank vectors."""
    data = np.arange(1.0, 21.0).reshape(5, 4)
    with mock.patch.object(_kendall, "KendallRanks") as rank:
        table = icikt.ici_kendalltau(
            data, include_only=([0, 1], [2, 3]), return_matrix=False
        )
    rank.assert_not_called()
    np.testing.assert_array_equal(table.raw[:2], 1)


def test_local_rank_limit(monkeypatch) -> None:
    """The local pair count limit applies after jointly missing rows drop."""
    data = np.array([[0, 0, 0], [1, 2, 1], [2, 1, 3]])
    monkeypatch.setattr(_kendall, "MAX_RANK_SIZE", 2)
    with mock.patch.object(_kendall, "KendallRanks") as rank:
        result = icikt.ici_kendalltau(data, perspective="local")
    rank.assert_not_called()
    np.testing.assert_array_equal(result.raw[0], [1, -1, 1])


def test_keyword_only_options() -> None:
    """Options after the data must be named so they cannot be misordered."""
    data = np.array([[1.0, 3], [2, 2], [3, 1]])
    with pytest.raises(TypeError, match="positional"):
        icikt.ici_kt(data[:, 0], data[:, 1], "global")
    with pytest.raises(TypeError, match="positional"):
        icikt.ici_kendalltau(data, ())
    with pytest.raises(TypeError, match="positional"):
        icikt.test_left_censorship(data, ())


@pytest.mark.parametrize(
    "perspective",
    ["locla", "GLOBAL", "", None, np.array(["local"])],
    ids=["typo", "case", "empty", "none", "array"],
)
def test_invalid_perspective(perspective: object) -> None:
    """An invalid perspective must never silently select global analysis."""
    data = np.array([[np.nan, np.nan], [1, 3], [2, 2], [3, 1]])
    with pytest.raises(ValueError, match="perspective") as pair_error:
        icikt.ici_kt(*data.T, perspective=perspective)

    markers = iter([0.0])
    with pytest.raises(ValueError, match="perspective") as matrix_error:
        icikt.ici_kendalltau(data, global_na=markers, perspective=perspective)

    assert str(pair_error.value) == str(matrix_error.value)
    assert repr(perspective) in str(pair_error.value)
    assert list(markers) == [0.0]


@pytest.mark.parametrize("perspective", ["global", "local"])
def test_missing_rank_after_translation(
    perspective: Literal["global", "local"],
) -> None:
    """NaNs precede the minimum even when adjacent floats differ by one."""
    x = np.array([np.nan, 1, 2, 3]) + 2**52
    y = np.arange(1, 5, dtype=np.int64) + 2**60

    assert _statistics(
        icikt.ici_kt(x, y, perspective=perspective)
    ) == pytest.approx((1, 1 / 12, 1, 3 / 4))


@pytest.mark.parametrize("perspective", ["global", "local"])
def test_read_only_vectors(perspective: Literal["global", "local"]) -> None:
    """Rank NaNs below distinct adjacent observations on strided views."""
    data = np.array([[np.nan, 1], [1, 2], [np.nextafter(1.0, 2.0), 3]])
    data.flags.writeable = False
    x, y = data.T

    assert _statistics(
        icikt.ici_kt(x, y, perspective=perspective)
    ) == pytest.approx((1, 1 / 3, 1, 2 / 3))


def test_missing_rank_below_negative_infinity() -> None:
    """Repeated comparisons preserve NaNs, infinities, and finite extremes."""
    limit = np.finfo(float).max
    x = np.array([np.nan, -np.inf, -limit, limit, np.inf])
    original = x.copy()
    y = np.arange(x.size)

    for _ in range(2):
        assert _statistics(icikt.ici_kt(x, y)) == pytest.approx(
            (1, 1 / 60, 1, 4 / 5)
        )
        np.testing.assert_array_equal(x, original)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("method", ["auto", "asymptotic"])
@pytest.mark.parametrize("size", [65_537, 100_000])
def test_large_monotone_vectors(
    size: int, method: Literal["auto", "asymptotic"]
) -> None:
    """Products of pair totals beyond int64 keep tau and its bound exact."""
    x = np.arange(size, dtype=float)

    increasing = icikt.ici_kt(x, x, method=method)
    reversed_ = icikt.ici_kt(x, x[::-1], method=method)

    assert _statistics(increasing) == (1, 0, 1, 1)
    assert _statistics(reversed_) == (-1, 0, 1, 1)


@pytest.mark.filterwarnings("error")
def test_large_tie_groups() -> None:
    """Match exact arithmetic when tie-count products exceed int64.

    The two samples form a 2x2 table, so each has two tie groups of 50,000.
    """
    cells = [25_100, 24_900, 24_900, 25_100]
    x = np.repeat([0.0, 0, 1, 1], cells)
    y = np.repeat([0.0, 1, 0, 1], cells)
    size = x.size
    m = size * (size - 1)
    groups = [[50_000, 50_000]] * 2
    x_ties, y_ties = (sum(math.comb(t, 2) for t in g) for g in groups)
    x_terms, y_terms = (
        sum(Fraction(t * (t - 1) * (2 * t + 5), 18) for t in g) for g in groups
    )
    x_triples, y_triples = (
        sum(t * (t - 1) * (t - 2) for t in g) for g in groups
    )
    variance = (
        Fraction(m * (2 * size + 5), 18)
        - x_terms
        - y_terms
        + Fraction(2 * x_ties * y_ties, m)
        + Fraction(x_triples * y_triples, 9 * m * (size - 2))
    )
    score = cells[0] * cells[3] - cells[1] * cells[2]
    normalization = math.comb(size, 2) - x_ties
    assert 2 * x_ties * y_ties > np.iinfo(np.int64).max

    result = icikt.ici_kt(x, y, method="asymptotic")

    assert _statistics(result) == pytest.approx(
        (
            score / normalization,
            math.erfc(score / math.sqrt(2 * variance)),
            (cells[0] * cells[3] + cells[1] * cells[2]) / normalization,
            1,
        ),
        rel=1e-12,
    )


@pytest.mark.parametrize("perspective", ["global", "local"])
@pytest.mark.parametrize("x_size, y_size", [(1, 2), (3, 2)])
def test_unequal_vector_lengths(
    perspective: Literal["global", "local"], x_size: int, y_size: int
) -> None:
    """Reject mismatches before NumPy can broadcast the missing-value mask."""
    x = np.full(x_size, np.nan)
    y = np.full(y_size, np.nan)

    with pytest.raises(ValueError, match=f"same length.*{x_size} and {y_size}"):
        icikt.ici_kt(x, y, perspective=perspective)


@pytest.mark.parametrize("perspective", ["global", "local"])
@pytest.mark.parametrize(
    "x_shape, y_shape",
    [((), (1,)), ((3,), (3, 1)), ((3, 1), (3, 1))],
    ids=["scalar", "vector-and-column", "two-columns"],
)
def test_nonvector_inputs(
    perspective: Literal["global", "local"],
    x_shape: tuple[int, ...],
    y_shape: tuple[int, ...],
) -> None:
    """Reject scalars and matrices even when the element counts match."""
    with pytest.raises(ValueError, match="one-dimensional"):
        icikt.ici_kt(
            np.ones(x_shape), np.ones(y_shape), perspective=perspective
        )


@pytest.mark.parametrize("perspective", ["global", "local"])
def test_empty_vectors(perspective: Literal["global", "local"]) -> None:
    """Two empty vectors leave all four statistics undefined."""
    result = _statistics(
        icikt.ici_kt(np.array([]), np.array([]), perspective=perspective)
    )
    assert np.isnan(result).all()


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("perspective", ["global", "local"])
def test_entirely_missing_vector(
    perspective: Literal["global", "local"],
) -> None:
    """An entirely missing sample has no ranks to compare."""
    observed = np.arange(1, 5)
    missing = np.full(4, np.nan)

    for x, y in ((observed, missing), (missing, observed), (missing, missing)):
        result = _statistics(icikt.ici_kt(x, y, perspective=perspective))
        np.testing.assert_array_equal(result, [np.nan] * 4)


def test_constant_vector() -> None:
    """A single rank in either sample leaves all statistics undefined."""
    varying = np.arange(3)
    constant = np.ones(3)

    assert np.isnan(_statistics(icikt.ici_kt(constant, varying))).all()
    assert np.isnan(_statistics(icikt.ici_kt(varying, constant))).all()


@pytest.mark.parametrize("method", ["auto", "exact"])
def test_icikt_exact_p_value(method: Literal["auto", "exact"]) -> None:
    x = np.array([1, 2, 3, 4, 5], dtype=float)
    y = np.array([1, 3, 2, 5, 4], dtype=float)

    assert _statistics(icikt.ici_kt(x, y, method=method)) == pytest.approx(
        (0.6, 7 / 30, 1, 1)
    )


def test_icikt_asymptotic_p_value() -> None:
    """The score 6 has variance 50/3 without ties."""
    x = np.array([1, 2, 3, 4, 5], dtype=float)
    y = np.array([1, 3, 2, 5, 4], dtype=float)

    assert _statistics(
        icikt.ici_kt(x, y, method="asymptotic")
    ) == pytest.approx((0.6, math.erfc(0.6 * math.sqrt(3)), 1, 1))


@pytest.mark.parametrize(
    ("size", "method"), [(33, "exact"), (34, "asymptotic")]
)
def test_automatic_method_by_size(
    size: int, method: Literal["asymptotic", "exact"]
) -> None:
    """Without ties, the automatic choice is exact up to 33 features."""
    x = np.arange(size, dtype=float)
    y = np.random.default_rng(size).permutation(x)
    other = "asymptotic" if method == "exact" else "exact"

    automatic = icikt.ici_kt(x, y, diagnostics=True)
    assert automatic.diagnostics is not None
    assert automatic.diagnostics.method == method
    assert automatic == icikt.ici_kt(x, y, method=method, diagnostics=True)
    assert automatic.pvalue != icikt.ici_kt(x, y, method=other).pvalue
    assert automatic == icikt.ici_kt(
        np.insert(x, [0, size // 2], np.nan),
        np.insert(y, [0, size // 2], np.nan),
        perspective="local",
        diagnostics=True,
    )


@pytest.mark.parametrize("direction", [1, -1], ids=["increasing", "reversed"])
@pytest.mark.parametrize(
    ("swaps", "method"), [(0, "exact"), (1, "exact"), (2, "asymptotic")]
)
def test_automatic_method_for_nearly_perfect_order(
    direction: int, swaps: int, method: Literal["asymptotic", "exact"]
) -> None:
    """Each adjacent swap reverses the direction of exactly one pair."""
    x = np.arange(50, dtype=float)
    y = direction * x
    for start in range(0, 2 * swaps, 2):
        y[[start, start + 1]] = y[[start + 1, start]]
    other = "asymptotic" if method == "exact" else "exact"

    automatic = icikt.ici_kt(x, y, diagnostics=True)
    assert automatic.diagnostics is not None
    assert automatic.diagnostics.method == method
    assert automatic == icikt.ici_kt(x, y, method=method, diagnostics=True)
    assert automatic.pvalue != icikt.ici_kt(x, y, method=other).pvalue


@pytest.mark.parametrize(
    ("y", "method"),
    [
        ([1, 3, 3, 5, 4], "asymptotic"),
        ([math.nan, math.nan, 2, 5, 4], "asymptotic"),
        ([math.nan, 3, 2, 5, 4], "exact"),
    ],
    ids=["tie", "missing-tie", "one-missing"],
)
def test_automatic_method_with_ties(
    y: list[float], method: Literal["asymptotic", "exact"]
) -> None:
    """Missing values tie only with each other."""
    x = np.array([1, 2, 3, 4, 5], dtype=float)
    y_array = np.array(y)

    assert icikt.ici_kt(x, y_array) == icikt.ici_kt(x, y_array, method=method)


def test_exact_method_rejects_ties() -> None:
    data = np.array([[1, 1], [2, 3], [3, 3], [4, 5], [5, 4]], dtype=float)

    with pytest.raises(ValueError, match="without ties") as pair_error:
        icikt.ici_kt(*data.T, method="exact")
    with pytest.raises(ValueError, match="without ties") as matrix_error:
        icikt.ici_kendalltau(data, method="exact")
    assert str(pair_error.value) == str(matrix_error.value)


def test_continuity_correction() -> None:
    """The correction applies to nonzero asymptotic scores only."""
    x = np.array([1, 2, 3, 4, 5], dtype=float)
    y = np.array([1, 3, 2, 5, 4], dtype=float)
    assert icikt.ici_kt(x, y, continuity=True) == icikt.ici_kt(x, y)
    assert _statistics(
        icikt.ici_kt(x, y, method="asymptotic", continuity=True)
    ) == pytest.approx((0.6, math.erfc(0.5 * math.sqrt(3)), 1, 1))

    balanced = np.array([2, 4, 1, 3], dtype=float)
    assert _statistics(
        icikt.ici_kt(x[:4], balanced, method="asymptotic", continuity=True)
    ) == (0, 1, 1, 1)


def test_matrix_inference_options() -> None:
    data = np.array(
        [[1, 1, 5], [2, 3, 4], [3, 2, 3], [4, 5, 1], [5, 4, 2]], dtype=float
    )
    options: dict[str, Any] = {
        "method": "asymptotic",
        "alternative": "less",
        "continuity": True,
    }

    p_values = icikt.ici_kendalltau(data, global_na=(), **options).pvalue
    for i, j in itertools.combinations(range(3), 2):
        expected = icikt.ici_kt(
            data[:, i], data[:, j], perspective="global", **options
        )
        assert p_values[i, j] == p_values[j, i] == expected.pvalue
    assert p_values[0, 1] != icikt.ici_kt(*data[:, :2].T).pvalue


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"method": "Exact"}, ValueError, "method 'Exact'"),
        ({"method": None}, ValueError, "method None"),
        ({"alternative": "two.sided"}, ValueError, "alternative 'two.sided'"),
        ({"continuity": "True"}, TypeError, "continuity"),
        ({"continuity": 1}, TypeError, "continuity"),
        ({"method": "exact", "continuity": True}, ValueError, "asymptotic"),
    ],
    ids=[
        "method-case",
        "method-none",
        "r-spelling",
        "text",
        "integer",
        "exact",
    ],
)
def test_invalid_inference_options(
    options: dict[str, object], error: type[Exception], message: str
) -> None:
    """Reject invalid options before reading any observations."""
    data = np.array([[1, 3], [2, 2], [3, 1]], dtype=float)
    with pytest.raises(error, match=message) as pair_error:
        icikt.ici_kt(*data.T, **options)

    markers = iter([0.0])
    with pytest.raises(error, match=message) as matrix_error:
        icikt.ici_kendalltau(data, global_na=markers, **options)
    assert str(pair_error.value) == str(matrix_error.value)
    assert list(markers) == [0.0]


def test_global_matrix_with_missing_ties() -> None:
    """Two concordant pairs and one tie give score 2 and variance 8/3."""
    data = np.array([[np.nan, 1], [np.nan, 2], [-2, 3]])
    result = icikt.ici_kendalltau(data)

    off_diagonal = np.array([[0, 1], [1, 0]])
    relative = np.diag([1 / 3, 1])
    tau = np.sqrt(2 / 3)
    np.testing.assert_allclose(result.raw, off_diagonal * tau + relative)
    np.testing.assert_allclose(result.tau_max, off_diagonal * tau + np.eye(2))
    np.testing.assert_allclose(
        result.pvalue, off_diagonal * math.erfc(math.sqrt(3) / 2)
    )
    np.testing.assert_allclose(result.cor, off_diagonal + relative)
    np.testing.assert_array_equal(result.compared, off_diagonal)


def test_numpy_boolean_options() -> None:
    """Keep raw off-diagonal values and set relative counts in both copies."""
    data = np.array([[np.nan, 1], [np.nan, 2], [-2, 3]])
    result = icikt.ici_kendalltau(
        data, scale_max=np.bool_(False), diag_good=np.bool_(True)
    )
    tau = np.sqrt(2 / 3)
    np.testing.assert_allclose(result.cor, [[1 / 3, tau], [tau, 1]])
    np.testing.assert_array_equal(result.raw, result.cor)
    assert not np.shares_memory(result.raw, result.cor)


@pytest.mark.parametrize("option", ["scale_max", "diag_good"])
@pytest.mark.parametrize(
    "value",
    ["False", "True", 0, 1, None, np.array(False), np.array([True, False])],
    ids=[
        "false-text",
        "true-text",
        "zero",
        "one",
        "none",
        "scalar-array",
        "vector",
    ],
)
def test_invalid_boolean_option(option: str, value: object) -> None:
    """Reject nonbooleans before reading markers or dispatching comparisons."""
    markers = iter([0.0])
    with (
        mock.patch.object(_execution, "pair_mapper") as execute,
        pytest.raises(TypeError, match=rf"{option}.*boolean"),
    ):
        icikt.ici_kendalltau(
            np.ones((3, 2)), global_na=markers, **{option: value}
        )
    assert list(markers) == [0.0]
    execute.assert_not_called()


def test_entirely_missing_column() -> None:
    """Undefined pairs leave comparisons between observed samples intact."""
    data = np.array([[1, np.nan, 3], [2, np.nan, 2], [3, np.nan, 1]])
    result = icikt.ici_kendalltau(data)

    for matrix, diagonal in (
        (result.cor, 0),
        (result.raw, 0),
        (result.pvalue, 0),
        (result.tau_max, 1),
        (result.completeness, 0),
    ):
        np.testing.assert_array_equal(matrix[1], [np.nan, diagonal, np.nan])
        np.testing.assert_array_equal(matrix[:, 1], [np.nan, diagonal, np.nan])
    observed = (
        result.cor[0, 2],
        result.raw[0, 2],
        result.pvalue[0, 2],
        result.tau_max[0, 2],
    )
    assert observed == pytest.approx((-1, -1, 1 / 3, 1))
    np.testing.assert_array_equal(result.compared, 1 - np.eye(3))


@pytest.mark.parametrize("option", ["workers", "chunk_size"])
@pytest.mark.parametrize(
    "value, error",
    [
        (0, ValueError),
        (-1, ValueError),
        (np.int64(-2), ValueError),
        (True, TypeError),
        (np.bool_(False), TypeError),
        (1.5, TypeError),
        (None, TypeError),
    ],
)
def test_invalid_execution_count(
    option: str, value: object, error: type[Exception]
) -> None:
    """Reject invalid counts before filtering or starting any workers."""
    markers = iter([0.0])
    with (
        mock.patch.object(_execution, "pair_mapper") as execute,
        pytest.raises(error, match=rf"{option}.*positive integer"),
    ):
        icikt.ici_kendalltau(
            np.ones((3, 2)), global_na=markers, **{option: value}
        )
    assert list(markers) == [0.0]
    execute.assert_not_called()


@pytest.mark.parametrize(
    "option, keyword", [("workers", "all"), ("chunk_size", "auto")]
)
@pytest.mark.parametrize("value", ["0", "2", "invalid", "ALL", "AUTO"])
def test_invalid_count_string(option: str, keyword: str, value: str) -> None:
    """Accept only the option's keyword as a string, without fallback."""
    other = "auto" if keyword == "all" else "all"
    for text in (value, other):
        with (
            mock.patch.object(_execution, "pair_mapper") as execute,
            pytest.raises(
                ValueError, match=rf"{option}.*positive integer or '{keyword}'"
            ),
        ):
            icikt.ici_kendalltau(np.ones((3, 2)), **{option: text})
        execute.assert_not_called()


@pytest.mark.parametrize(
    "samples, cpus, options",
    [
        (4, 4, {}),
        (4, 4, {"workers": 1, "chunk_size": 1}),
        (4, 1, {"workers": "all"}),
        (4, None, {"workers": "all"}),
        (2, 4, {"workers": "all"}),
        (4, 4, {"workers": 2, "chunk_size": 6}),
    ],
    ids=[
        "default",
        "one-worker",
        "one-cpu",
        "unknown-cpus",
        "one-pair",
        "one-chunk",
    ],
)
def test_serial_comparisons(
    samples: int, cpus: int | None, options: dict[str, Any]
) -> None:
    """Run every selected comparison without a pool or shared memory."""
    data = np.arange(1, 5 * samples + 1).reshape(5, samples)
    with (
        mock.patch.object(os, "cpu_count", return_value=cpus),
        mock.patch.object(multiprocessing, "get_context") as context,
        mock.patch.object(shared_memory, "SharedMemory") as segment,
    ):
        result = icikt.ici_kendalltau(data, **options)

    context.assert_not_called()
    segment.assert_not_called()
    np.testing.assert_array_equal(result.compared, ~np.eye(samples, dtype=bool))
    np.testing.assert_array_equal(result.raw, np.ones((samples, samples)))


def _chunk_size(payload: bytes) -> int:
    return np.frombuffer(payload, dtype=np.intp).reshape(-1, 2).shape[0]


@pytest.mark.parametrize(
    "workers, cpus, expected",
    [("all", 4, 4), ("all", 12, 8), (2, 4, 2), (np.uint64(3), 4, 3)],
)
def test_pool_counts(
    workers: int | str, cpus: int | None, expected: int
) -> None:
    """Fifteen pairs in chunks of two can occupy at most eight workers."""
    with (
        mock.patch.object(os, "cpu_count", return_value=cpus),
        mock.patch.object(futures, "ProcessPoolExecutor") as executor,
    ):
        pool = executor.return_value
        pool.map.return_value = [[(1.0, 1.0, 1.0, 1.0)] * 15]
        icikt.ici_kendalltau(
            np.ones((3, 6)), workers=workers, chunk_size=np.int64(2)
        )

    executor.assert_called_once()
    assert executor.call_args.kwargs["max_workers"] == expected
    assert executor.call_args.kwargs["mp_context"].get_start_method() == "spawn"
    pool.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
    assert [_chunk_size(task) for task in pool.map.call_args.args[1]] == [
        2
    ] * 7 + [1]


def test_windows_pool_limit(monkeypatch) -> None:
    """Keep large CPU counts within the process executor's Windows limit."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "cpu_count", lambda: 128)
    with (
        mock.patch.object(futures, "ProcessPoolExecutor") as executor,
        _execution.pair_mapper(
            np.ones((3, 20)),
            190,
            compare=icikt.ici_kt,
            workers="all",
            chunk_size=1,
        ),
    ):
        assert executor.call_args.kwargs["max_workers"] == 61


@pytest.mark.parametrize(
    "samples, workers, expected",
    [(3, 4, 1), (30, 2, 4), (200, "all", 64)],
)
def test_automatic_chunk_size(
    samples: int, workers: int | str, expected: int
) -> None:
    """Size tasks for the largest batch and reuse one pool for the tail."""
    pairs = samples * (samples - 1) // 2
    with (
        mock.patch.object(os, "cpu_count", return_value=4),
        mock.patch.object(futures, "ProcessPoolExecutor") as executor,
    ):
        pool = executor.return_value
        pool.map.side_effect = lambda _, chunks: [
            [(1.0, 1.0, 1.0, 1.0)] * _chunk_size(chunk) for chunk in chunks
        ]
        icikt.ici_kendalltau(np.ones((3, samples)), workers=workers)

    executor.assert_called_once()
    limit = _defaults.PAIR_BATCH_SIZE
    calls = pool.map.call_args_list
    assert len(calls) == (pairs + limit - 1) // limit
    for call, start in zip(calls, range(0, pairs, limit), strict=True):
        size = min(limit, pairs - start)
        assert [_chunk_size(chunk) for chunk in call.args[1]] == [
            min(expected, size - offset) for offset in range(0, size, expected)
        ]


def test_worker_rank_reuse(monkeypatch) -> None:
    """Reuse recently ranked samples across tasks and evict older ones."""
    data = np.arange(24.0).reshape(6, 4)
    data[1, :2] = np.nan
    data[3, 2] = np.nan
    data.flags.writeable = False
    rank_bytes = 2 * len(data) * np.dtype(np.intp).itemsize
    monkeypatch.setattr(_defaults, "WORKER_RANK_BYTES", 2 * rank_bytes)
    worker = _execution._WorkerInput("test", data.shape, data.dtype)
    prepare = mock.Mock(
        side_effect=lambda values, budget: _correlations._ranked_comparison(
            values,
            budget,
            repeated=None,
            perspective="local",
            method="auto",
            alternative="two-sided",
            continuity=False,
        )
    )
    with (
        mock.patch.object(_execution, "_worker_input", return_value=worker),
        mock.patch.object(shared_memory, "SharedMemory") as segment,
        mock.patch.object(
            _kendall, "KendallRanks", wraps=_kendall.KendallRanks
        ) as rank,
    ):
        segment.return_value.buf = data.data
        _execution._configure_worker("test", data.shape, data.dtype, prepare)
        segment.assert_not_called()
        for i, j, sorts in [(0, 1, 2), (0, 2, 3), (0, 2, 3), (1, 2, 4)]:
            (actual,) = _execution._compare_chunk(
                np.array([[i, j]], dtype=np.intp).tobytes(),
                compare=mock.Mock(),
                name="test",
                shape=data.shape,
                dtype=data.dtype,
            )
            expected = icikt.ici_kt(data[:, i], data[:, j])
            assert actual == (
                expected.tau,
                expected.pvalue,
                expected.tau_max,
                expected.completeness,
            )
            assert rank.call_count == sorts
    segment.assert_called_once_with(name="test")
    prepare.assert_called_once()
    assert not prepare.call_args.args[0].flags.writeable


def test_worker_rank_budget_too_small() -> None:
    """Use the direct kernel if even one rank vector and order cannot fit."""
    compare = _correlations._ranked_comparison(
        np.arange(12.0).reshape(6, 2),
        1,
        repeated=None,
        perspective="global",
        method="auto",
        alternative="two-sided",
        continuity=False,
    )
    with mock.patch.object(_kendall, "KendallRanks") as rank:
        assert compare(np.array([[0, 1]], dtype=np.intp))[0][0] == 1.0
    rank.assert_not_called()


def test_concurrent_matrix_calls(monkeypatch) -> None:
    """Preserve pair order and isolate rank caches across concurrent pools."""
    data = np.arange(1.0, 49.0).reshape(8, 6)
    data[::2, 1::2] = np.nan
    data[:, 2] = data[::-1, 2]
    inputs = (data, data[:, ::-1])
    expected = [
        icikt.ici_kendalltau(values, return_matrix=False) for values in inputs
    ]
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", 7)
    with futures.ThreadPoolExecutor(max_workers=2) as executor:
        runs = [
            executor.submit(
                icikt.ici_kendalltau,
                values,
                workers=workers,
                chunk_size=chunk,
                return_matrix=False,
            )
            for values, workers, chunk in zip(
                inputs, (2, 3), (1, 3), strict=True
            )
        ]
        for run, serial in zip(runs, expected, strict=True):
            actual = run.result()
            for field in dataclasses.fields(serial):
                if field.name != "run_time":
                    np.testing.assert_array_equal(
                        getattr(actual, field.name), getattr(serial, field.name)
                    )


def _subtract_in_place(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Mutate both columns to expose accidental writes to shared memory."""
    x -= y
    y.fill(0)
    return float(x.sum())


@pytest.mark.parametrize("perspective", ["global", "local"])
def test_matrix_input_unchanged(
    perspective: Literal["global", "local"],
) -> None:
    """Compare columns of a strided read-only view in either order."""
    base = np.asfortranarray(
        [[0, 9, 1, 9, 2], [1, 9, 0, 9, 3], [2, 9, 3, 9, 0], [3, 9, 2, 9, 1]],
        dtype=float,
    )
    view = base[:, ::2]
    view.flags.writeable = False
    original = view.copy()
    selection = ([0, 1, 2, 1], [1, 0, 1, 2])

    results = [
        icikt.ici_kendalltau(
            view,
            perspective=perspective,
            include_only=selection,
            workers=workers,
        )
        for workers in (1, 2)
    ]
    np.testing.assert_array_equal(view, original)

    columns = np.where(view == 0, np.nan, view)
    for result in results:
        for i, j in zip(*selection, strict=True):
            expected = icikt.ici_kt(
                columns[:, i], columns[:, j], perspective=perspective
            )
            assert (result.raw[i, j], result.pvalue[i, j]) == (
                expected.tau,
                expected.pvalue,
            )
    serial, parallel = results
    for field in dataclasses.fields(serial):
        if field.name != "run_time":
            np.testing.assert_array_equal(
                getattr(parallel, field.name), getattr(serial, field.name)
            )


@pytest.mark.parametrize("workers", [1, 2])
def test_comparisons_preserve_input(workers: int) -> None:
    """Repeated and reversed pairs must see the original columns in order."""
    data = np.array([[1.0, 2.0, 3.0], [4.0, 6.0, 8.0]])
    original = data.copy()
    data.flags.writeable = False
    with _execution.pair_mapper(
        data, 4, compare=_subtract_in_place, workers=workers, chunk_size=1
    ) as compute:
        results = compute(np.array([[0, 1], [1, 0]]))
        results.extend(compute(np.array([[0, 2], [0, 1]])))
    assert results == [-3, 3, -6, -3]
    np.testing.assert_array_equal(data, original)


@pytest.mark.parametrize("shape", [(), (3,), (3, 2, 1)])
def test_invalid_matrix_shape(shape: tuple[int, ...]) -> None:
    """Reject missing or extra axes before consuming missing markers."""
    for analyze in _MATRIX_FUNCTIONS:
        markers = iter([0.0])
        with pytest.raises(ValueError, match="two-dimensional") as error:
            analyze(np.zeros(shape), global_na=markers)
        assert str(shape) in str(error.value)
        assert list(markers) == [0.0]


@pytest.mark.parametrize(
    "dtype",
    ["object", "bool", "complex128", "U3", "datetime64[D]", "timedelta64[D]"],
)
def test_unsupported_dtype(dtype: str) -> None:
    """Reject unsupported storage even when no markers need replacement."""
    data = np.zeros((3, 2), dtype=dtype)
    valid = np.arange(3)
    with pytest.raises(TypeError, match="x must have") as error:
        icikt.ici_kt(data[:, 0], valid)
    assert str(data.dtype) in str(error.value)
    with pytest.raises(TypeError, match="y must have"):
        icikt.ici_kt(valid, data[:, 1], perspective="local")
    for analyze in _MATRIX_FUNCTIONS:
        with pytest.raises(TypeError, match="data_matrix must have") as error:
            analyze(data, global_na=[])
        assert str(data.dtype) in str(error.value)


def test_nonarray_inputs() -> None:
    """Report the offending argument before reading NumPy attributes."""
    with pytest.raises(TypeError, match="x must be a NumPy array"):
        icikt.ici_kt([1, 2], np.arange(2))
    for analyze in _MATRIX_FUNCTIONS:
        with pytest.raises(
            TypeError, match="data_matrix must be a NumPy array"
        ):
            analyze([[1, 2], [2, 1]])


def test_pool_rejects_embedded_object_references() -> None:
    """A structured dtype can also contain process-local pointers."""
    data = np.empty((3, 2), dtype=[("value", float), ("label", object)])
    with (
        mock.patch.object(shared_memory, "SharedMemory") as segment,
        pytest.raises(TypeError, match="Python objects"),
        _execution.pair_mapper(
            data, 2, compare=icikt.ici_kt, workers=2, chunk_size=1
        ),
    ):
        pytest.fail("object arrays cannot enter the pool")
    segment.assert_not_called()


def test_shared_memory_cleanup_on_copy_failure() -> None:
    """Release the segment even if the input cannot be copied into it."""
    segment = mock.Mock()
    type(segment).buf = mock.PropertyMock(
        side_effect=BufferError("copy failed")
    )
    with (
        mock.patch.object(shared_memory, "SharedMemory", return_value=segment),
        pytest.raises(BufferError, match="copy failed"),
    ):
        icikt.ici_kendalltau(np.ones((3, 3)), workers=2)

    segment.close.assert_called_once_with()
    segment.unlink.assert_called_once_with()


@pytest.mark.parametrize("stdin", [True, False], ids=["stdin", "import-error"])
def test_unimportable_script(tmp_path: pathlib.Path, *, stdin: bool) -> None:
    """Bound the regression test even if failed workers start respawning."""
    script = """
if __name__ != "__main__":
    raise ImportError("cannot load the calling script")

import multiprocessing
import icikt
import numpy as np

data = np.ones((3, 3))
icikt.ici_kendalltau(data, workers=2, chunk_size=3)
try:
    icikt.ici_kendalltau(data, workers=2)
except RuntimeError as exc:
    print(exc)
assert not multiprocessing.active_children()
"""
    path = tmp_path / "caller.py"
    if not stdin:
        path.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-" if stdin else str(path)],
        input=script if stdin else None,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "workers=1" in result.stdout
    assert "leaked" not in result.stderr
    if stdin:
        assert "standard input" in result.stdout
        assert "Traceback" not in result.stderr
    else:
        assert "cannot load the calling script" in result.stderr


@pytest.mark.parametrize("interrupt", [True, False], ids=["interrupt", "error"])
def test_pool_cleanup(*, interrupt: bool) -> None:
    """Join workers and unlink the input after a failed parallel call."""
    data = np.array([[1, 1, 4], [1, 2, 3], [2, 3, 2], [3, 4, 1]])
    before = set(multiprocessing.active_children())
    segment = shared_memory.SharedMemory(create=True, size=data.nbytes)
    with mock.patch.object(shared_memory, "SharedMemory", return_value=segment):
        if interrupt:
            with (
                mock.patch.object(
                    _results.KendallAccumulator,
                    "store",
                    side_effect=KeyboardInterrupt,
                ),
                pytest.raises(KeyboardInterrupt),
            ):
                icikt.ici_kendalltau(data, workers=2)
        else:
            with pytest.raises(ValueError, match="without ties"):
                icikt.ici_kendalltau(data, workers=2, method="exact")

    assert set(multiprocessing.active_children()) <= before
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=segment.name)


@pytest.mark.parametrize("event", ["interrupt", "terminate"])
def test_stopped_script(tmp_path: pathlib.Path, event: str) -> None:
    """Stop the workers and free the shared input with the main process.

    On POSIX, Ctrl+C reaches the workers too, as in a terminal. The
    script restores the default handler, because a test runner started in
    the background ignores Ctrl+C. A terminated process cannot clean up,
    so its workers must notice. On POSIX the output pipes stay open until
    every worker has exited. On Windows the workers can outlive the pipes
    for a moment. The run is not measured, because a stopped process can
    leave incomplete coverage data.
    """
    script = """
import _thread
import os
import signal
import sys
import time
import threading
from multiprocessing import shared_memory

import numpy as np

import icikt

signal.signal(signal.SIGINT, signal.default_int_handler)
create = shared_memory.SharedMemory


def stop():
    if sys.argv[1] == "terminate":
        os.kill(os.getpid(), signal.SIGTERM)
    elif os.name == "nt":
        _thread.interrupt_main()
    else:
        os.killpg(0, signal.SIGINT)


def start(*args, **kwargs):
    segment = create(*args, **kwargs)
    print(segment.name, flush=True)
    threading.Timer(0.7, stop).start()
    return segment


if __name__ == "__main__":
    shared_memory.SharedMemory = start
    data = np.random.default_rng(1).random((2000, 1500))
    icikt.ici_kendalltau(data, workers=2, chunk_size=100)
    print("finished")
"""
    path = tmp_path / "caller.py"
    path.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(path), event],
        text=True,
        capture_output=True,
        timeout=60,
        start_new_session=True,
        check=False,
        env={
            name: value
            for name, value in os.environ.items()
            if not name.startswith("COVERAGE_")
        },
    )
    assert result.returncode != 0
    if event == "interrupt":
        assert "KeyboardInterrupt" in result.stderr
        assert "leaked" not in result.stderr
    (name,) = result.stdout.split()
    for _ in range(300 if os.name == "nt" else 1):
        try:
            shared_memory.SharedMemory(name=name).close()
        except FileNotFoundError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("The shared input is still allocated.")


def test_worker_exits_with_parent() -> None:
    """Wait for the parent process before leaving without cleanup."""
    calls = mock.Mock()
    with (
        mock.patch.object(
            multiprocessing, "parent_process", return_value=calls.parent
        ),
        mock.patch.object(os, "_exit", calls.exit),
    ):
        _execution._exit_with_parent()
    assert calls.mock_calls == [mock.call.parent.join(), mock.call.exit(1)]


def test_pool_shutdown_order() -> None:
    """Wait for running tasks before releasing the shared input."""
    data = np.ones((3, 3))
    resources = mock.Mock()
    resources.segment.buf = bytearray(data.nbytes)
    resources.pool.map.side_effect = KeyboardInterrupt
    with (
        mock.patch.object(
            shared_memory, "SharedMemory", return_value=resources.segment
        ),
        mock.patch.object(
            futures, "ProcessPoolExecutor", return_value=resources.pool
        ),
        pytest.raises(KeyboardInterrupt),
    ):
        icikt.ici_kendalltau(data, workers=2)
    resources.assert_has_calls(
        [
            mock.call.pool.shutdown(wait=True, cancel_futures=True),
            mock.call.segment.close(),
            mock.call.segment.unlink(),
        ]
    )


@pytest.mark.parametrize(
    "selection, expected",
    [
        (0, [[0, 0, 0], [1, 2, 3]]),
        (1.0, [[0, 1, 1], [1, 2, 3]]),
        (np.int64(-2), [[0, 1, 2], [2, 2, 3]]),
        (np.uint64(3), [[0, 1, 2], [3, 3, 3]]),
    ],
)
def test_selected_column_pairs(
    selection: float | np.int64 | np.uint64, expected: list[list[int]]
) -> None:
    """Preserve all-pairs order and append only the requested self-pair."""
    (pairs,) = _selection.select_pairs(
        4, selection, include_diagonal=False
    ).batches(8)
    np.testing.assert_array_equal(pairs, expected)
    (with_self,) = _selection.select_pairs(
        4, selection, include_diagonal=True
    ).batches(8)
    np.testing.assert_array_equal(with_self[:, :-1], expected)
    np.testing.assert_array_equal(with_self[:, -1], [int(selection) % 4] * 2)


@pytest.mark.parametrize("include_diagonal", [False, True])
def test_sample_subsets(*, include_diagonal: bool) -> None:
    """Each subset preserves all-pairs order and selects each pair once."""
    for size in range(7):
        columns = range(size)
        pairs = list(itertools.combinations(columns, 2))
        if include_diagonal:
            pairs.extend((i, i) for i in columns)
        for count in range(size + 1):
            for subset in itertools.combinations(columns, count):
                selection = [*reversed(subset), *subset]
                expected = [
                    (i, j) for i, j in pairs if i in subset or j in subset
                ]
                selected = _selection.select_pairs(
                    size, selection, include_diagonal=include_diagonal
                )
                assert selected.count == len(expected)
                np.testing.assert_array_equal(
                    selected.uses(),
                    [sum(i in pair for pair in expected) for i in columns],
                )
                for limit in (1, 3, 8, 32):
                    batches = list(selected.batches(limit))
                    for index, batch in enumerate(batches):
                        remaining = len(expected) - index * limit
                        assert batch.shape == (2, min(limit, remaining))
                        assert batch.dtype == np.intp
                    assert [
                        tuple(pair) for batch in batches for pair in batch.T
                    ] == expected


@pytest.mark.parametrize("size", [100_000, sys.maxsize])
def test_wide_sample_batches(size: int) -> None:
    """The first batch is independent of the total number of comparisons."""
    selected = _selection.select_pairs(size, None, include_diagonal=True)
    assert selected.count == size * (size + 1) // 2
    np.testing.assert_array_equal(
        next(selected.batches(3)), [[0, 0, 0], [1, 2, 3]]
    )


def test_independent_sample_batches() -> None:
    """Concurrent iterators keep their own row offsets and output buffers."""
    selected = _selection.select_pairs(7, [2, 4, 6], include_diagonal=True)
    expected = next(selected.batches(selected.count))
    with futures.ThreadPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(lambda n: list(selected.batches(n)), (1, 2, 4, 7)))
    for batches in runs:
        np.testing.assert_array_equal(np.concatenate(batches, axis=1), expected)
        batches[0].fill(-1)
    np.testing.assert_array_equal(
        next(selected.batches(selected.count)), expected
    )


def test_sample_batch_bounds() -> None:
    """Reject invalid native loop limits and inconsistent dimensions."""
    with pytest.raises(ValueError, match="positive batch limit"):
        next(_pairs.sample_batches(2, None, 1, 0))
    with pytest.raises(ValueError, match="too many pairs"):
        next(_pairs.sample_batches(2, None, 4, 4))
    for columns in ([-1], [2], [0, 0]):
        with pytest.raises(ValueError, match="invalid selected column"):
            list(
                _pairs.sample_batches(2, np.array(columns, dtype=np.intp), 3, 1)
            )


def test_sample_uses_without_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Counting selected partners takes one pass over the sample axis."""
    monkeypatch.setattr(
        _pairs, "sample_batches", mock.Mock(side_effect=AssertionError)
    )
    selected = _selection.select_pairs(100_000, None, include_diagonal=False)
    np.testing.assert_array_equal(selected.uses(), 99_999)
    partial = _selection.select_pairs(6, [2, -1, 2], include_diagonal=True)
    np.testing.assert_array_equal(partial.uses(), [2, 2, 6, 2, 2, 6])


def test_sample_array() -> None:
    """Negative and positive positions can name the same sample."""
    indices = np.array([-1, 1, 3], dtype=np.int64)
    indices.flags.writeable = False
    result = icikt.ici_kendalltau(
        np.arange(1, 13).reshape(3, 4), include_only=indices, diag_good=False
    )
    np.testing.assert_array_equal(
        result.compared,
        [[0, 1, 0, 1], [1, 1, 1, 1], [0, 1, 0, 1], [1, 1, 1, 1]],
    )


@pytest.mark.parametrize(
    "selection, error",
    [
        (True, TypeError),
        (np.bool_(False), TypeError),
        ("1", TypeError),
        ([1, True], TypeError),
        ([1.0], TypeError),
        (np.array([1.5]), TypeError),
        (np.array(1), ValueError),
        (np.array([[1, 2, 0]]), ValueError),
        (np.array([[1], [2]]), ValueError),
        (np.ones((2, 1, 2)), ValueError),
        (np.array([[0.0, 1.5]]), TypeError),
        (np.array([[1, 3]]), IndexError),
        (np.array([[1, 2**64 - 1]], dtype=np.uint64), IndexError),
        ([1, -4], IndexError),
        (np.array([2**64 - 1], dtype=np.uint64), IndexError),
        (1.5, ValueError),
        (np.nan, ValueError),
        (np.inf, ValueError),
        (-4, IndexError),
        (3, IndexError),
    ],
)
def test_invalid_column_selection(
    selection: object, error: type[Exception]
) -> None:
    """Invalid selections must never fall back to comparing every column."""
    markers = iter([0.0])
    with pytest.raises(error, match="include_only"):
        icikt.ici_kendalltau(
            np.ones((3, 3)), global_na=markers, include_only=selection
        )
    assert list(markers) == [0.0]


@pytest.mark.parametrize(
    "selection",
    [
        pytest.param(([0],), id="one-sequence"),
        pytest.param(([0], [1], [2]), id="three-sequences"),
        pytest.param(([0, 1], [2, 1, 0]), id="unequal-lengths"),
        pytest.param(([], [1]), id="empty-side"),
        pytest.param((0, 1), id="scalars"),
        pytest.param(([[0]], [[1]]), id="nested-sequences"),
    ],
)
def test_invalid_pair_shape(selection: tuple[object, ...]) -> None:
    """Malformed pair selections must raise a catchable validation error."""
    with pytest.raises(ValueError, match="include_only"):
        icikt.ici_kendalltau(np.ones((3, 3)), include_only=selection)


@pytest.mark.parametrize(
    "indices", [[1.5], [1, True], [np.timedelta64(1, "D")]]
)
def test_noninteger_pair_indices(indices: list[object]) -> None:
    with pytest.raises(TypeError, match="include_only"):
        icikt.ici_kendalltau(np.ones((3, 3)), include_only=([0], indices))


@pytest.mark.parametrize("index", [-4, 3])
def test_pair_index_out_of_bounds(index: int) -> None:
    with pytest.raises(IndexError, match=r"include_only.*3 columns"):
        icikt.ici_kendalltau(np.ones((3, 3)), include_only=([index], [1]))


@pytest.mark.parametrize(
    "selection",
    [([0, 1], [2, 1]), ([0, 1], [2, -2]), np.array([[2, 0], [-2, 1]])],
    ids=["index", "negative", "table"],
)
def test_self_pair_with_relative_diagonal(
    selection: tuple[list[int], list[int]] | np.ndarray,
) -> None:
    """Refuse to compute a self-comparison that the diagonal would replace."""
    data = np.array([[1, 3, 1], [2, 2, 3], [3, 1, 2]], dtype=float)
    markers = iter([0.0])
    with pytest.raises(ValueError, match=r"itself.*diag_good=False"):
        icikt.ici_kendalltau(data, global_na=markers, include_only=selection)
    assert list(markers) == [0.0]

    result = icikt.ici_kendalltau(data, include_only=selection, diag_good=False)
    np.testing.assert_array_equal(
        result.compared, [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
    )
    assert (result.raw[1, 1], result.pvalue[1, 1]) == pytest.approx((1, 1 / 3))


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (
            lambda: icikt.ici_kendalltau(
                np.ones((3, 3)), include_only=([0], [1], [2])
            ),
            ValueError,
        ),
        (lambda: icikt.ici_kendalltau(np.ones((3, 3)), workers=1.5), TypeError),
        (lambda: icikt.ici_kendalltau(np.ones((3, 3)), global_na=5), TypeError),
        (
            lambda: _selection.label_positions("c", ("a", "b")),
            KeyError,
        ),
        (
            lambda: _selection.label_positions((["a"], [["b"]]), ("a", "b")),
            TypeError,
        ),
        (
            lambda: _validation.column_index("1.5", 3, parse_text=True),
            ValueError,
        ),
        (
            lambda: _validation.count_or_keyword(
                "2.5", "all", name="w", parse_text=True
            ),
            ValueError,
        ),
        (
            lambda: _validation.missing_markers("0,x", parse_text=True),
            ValueError,
        ),
    ],
    ids=[
        "pair-count",
        "worker-type",
        "markers",
        "label",
        "unhashable-label",
        "cli-index",
        "cli-workers",
        "cli-markers",
    ],
)
def test_wrapped_errors_keep_cause(
    call: Callable[[], object], error: type[Exception]
) -> None:
    """Each clarified error chains the exception that triggered it."""
    with pytest.raises(error) as raised:
        call()
    assert raised.value.__cause__ is not None


def test_distinct_pairs_in_matrix_order() -> None:
    """Normalize positions before identifying repeated pairs in either order."""
    table = np.array([[2, 2], [3, 1], [-3, -1], [0, 3], [0, 0], [3, 0], [0, 1]])
    original = table.copy()
    table.flags.writeable = False
    for selection in (table, tuple(table.T)):
        (pairs,) = _selection.select_pairs(
            4, selection, include_diagonal=True
        ).batches(8)
        np.testing.assert_array_equal(pairs, [[0, 0, 1, 0, 2], [1, 3, 3, 0, 2]])
        assert pairs.dtype == np.intp
    np.testing.assert_array_equal(table, original)


@pytest.mark.parametrize("dtype", [np.int8, np.uint16, np.int64, np.uint64])
def test_strided_explicit_indices(dtype) -> None:
    """Resolve reversed pairs and repeated diagonals in unaligned storage."""
    table = np.ndarray(
        (7, 2),
        dtype=np.dtype(dtype).newbyteorder("S"),
        buffer=bytearray(113),
        offset=1,
    )
    table[:] = [[2, 2], [1, 3], [0, 2], [0, 0], [3, 1], [2, 2], [3, 0]]
    table.flags.writeable = False
    original = table.copy()
    selected = _selection.select_pairs(4, table[::-1], include_diagonal=True)
    np.testing.assert_array_equal(
        np.concatenate(list(selected.batches(2)), axis=1),
        [[0, 0, 1, 0, 2], [2, 3, 3, 0, 2]],
    )
    np.testing.assert_array_equal(selected.uses(), [3, 1, 2, 2])
    np.testing.assert_array_equal(table, original)


@pytest.mark.skipif(sys.maxsize < 2**32, reason="requires 64-bit indices")
@pytest.mark.parametrize("size", [2**32, 2**32 + 1, sys.maxsize])
def test_explicit_pair_key_limits(size: int) -> None:
    """The last column may be a partner as well as a diagonal."""
    last = size - 1
    columns = np.array([last, 0, last - 1, 1, last], dtype=np.uint64)
    for selection in ((columns, [-1]), ([-1], columns)):
        pairs = _selection.select_pairs(size, selection, include_diagonal=True)
        (batch,) = pairs.batches(5)
        np.testing.assert_array_equal(
            batch, [[0, 1, last - 1, last], [last] * 4]
        )
        assert batch.dtype == np.intp
        with pytest.raises(ValueError, match=r"itself.*diag_good=False"):
            _selection.select_pairs(size, selection, include_diagonal=False)
    single = _selection.select_pairs(
        size, ([-size], [-1]), include_diagonal=False
    )
    np.testing.assert_array_equal(next(single.batches(1)), [[0], [last]])


def test_explicit_pair_bounds_before_narrowing() -> None:
    """An oversized unsigned index must never turn into a negative alias."""
    for values in (
        [2**100],
        [-(2**100)],
        np.array([2**63, 2**64 - 1], dtype=np.uint64),
    ):
        with pytest.raises(IndexError, match="include_only"):
            _selection.select_pairs(4, (values, [0]), include_diagonal=True)


def test_explicit_usage_counts() -> None:
    """Validate both endpoints before indexing the output vector."""
    pairs = np.array([[2, 0, 1], [2, 1, 2]], dtype=np.intp)
    pairs.flags.writeable = False
    np.testing.assert_array_equal(
        _pairs.pair_uses(4, pairs[:, ::-1]), [1, 2, 2, 0]
    )
    with pytest.raises(ValueError, match="two rows"):
        _pairs.pair_uses(4, pairs[:1])
    for pair in ((-1, 0), (0, -1), (4, 0), (0, 4)):
        with pytest.raises(IndexError, match="out of bounds"):
            _pairs.pair_uses(4, np.array(pair, dtype=np.intp)[:, None])


@pytest.mark.parametrize(
    "selection",
    [
        ([1, 0], np.array([0, 2], dtype=np.uint64)),
        ([0], [2, 1]),
        ([1, 2], [0]),
        np.array([[2, 0], [0, 1], [1, 0]]),
    ],
    ids=["paired", "one-to-many", "many-to-one", "table"],
)
def test_explicit_sample_pairs(selection: object) -> None:
    """Match indices by position and leave unrequested pairs alone."""
    data = np.array([[1, 3, 1], [2, 2, 3], [3, 1, 2]])
    result = icikt.ici_kendalltau(
        data,
        include_only=selection,
        diag_good=False,
    )
    expected = np.array([[0, -1, 1 / 3], [-1, 0, 0], [1 / 3, 0, 0]])
    compared = [[0, 1, 1], [1, 0, 0], [1, 0, 0]]
    np.testing.assert_allclose(result.raw, expected)
    np.testing.assert_allclose(result.cor, expected)
    np.testing.assert_allclose(
        result.pvalue, [[0, 1 / 3, 1], [1 / 3, 0, 0], [1, 0, 0]]
    )
    np.testing.assert_array_equal(result.tau_max, compared)
    np.testing.assert_array_equal(result.completeness, compared)
    np.testing.assert_array_equal(result.compared, compared)


@pytest.mark.parametrize("dtype, offset", [(float, 0), (np.int64, 2**60)])
def test_icikt_array_local_missing_markers(
    dtype: type[float] | type[np.int64], offset: int
) -> None:
    array = np.array(
        [[0, 0], [offset + 1, 2], [offset + 1, 1], [offset + 2, 3]], dtype=dtype
    )
    original = array.copy()

    result = icikt.ici_kendalltau(
        array, global_na=[0.0], perspective="local", scale_max=False
    )

    assert result.raw[0, 1] == pytest.approx(np.sqrt(2 / 3))
    np.testing.assert_array_equal(result.completeness, [[3 / 4, 1], [1, 3 / 4]])
    np.testing.assert_array_equal(array, original)


@pytest.mark.parametrize("perspective", ["global", "local"])
@pytest.mark.parametrize(
    "value, global_na, tau, observed",
    [
        (0, (np.nan, np.inf, 0), 1, 3),
        (0, (), 2 / 3, 4),
        (np.inf, (-np.inf,), 1, 3),
        (np.inf, (0,), 0, 4),
        (np.nan, (), 1, 4),
        (99, (99,), 1, 3),
        (99, (np.nan, np.inf, 0), 0, 4),
    ],
    ids=[
        "zero",
        "observed-zero",
        "infinity",
        "observed-infinity",
        "unmarked-nan",
        "sentinel",
        "observed-sentinel",
    ],
)
def test_missing_markers_in_both_perspectives(
    perspective: Literal["global", "local"],
    value: float,
    global_na: tuple[float, ...],
    tau: float,
    observed: int,
) -> None:
    """A marked value ranks below the observations it would otherwise top.

    Without a NaN marker, comparisons still treat NaN as missing while the
    diagonal counts it as observed.
    """
    data = np.array([[value, 1], [-2, 2], [4, 3], [6, 4]])
    arrays = [data, data.astype(np.int64)] if np.isfinite(value) else [data]

    for array in arrays:
        result = icikt.ici_kendalltau(
            array, global_na=global_na, perspective=perspective
        )

        assert result.raw[0, 1] == pytest.approx(tau)
        np.testing.assert_array_equal(np.diag(result.cor), [observed / 4, 1])


def test_icikt_array_local_all_rows_jointly_missing() -> None:
    array = np.array([[0, 0, 1], [0, 0, 2]], dtype=float)

    result = icikt.ici_kendalltau(
        array,
        global_na=[0.0],
        perspective="local",
        scale_max=False,
        include_only=([0], [1]),
    )

    assert np.isnan(
        [result.raw[0, 1], result.pvalue[0, 1], result.tau_max[0, 1]]
    ).all()
    assert result.compared[0, 1]
