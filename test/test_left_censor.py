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
import pathlib
import subprocess
import sys

import numpy as np
from numpy.typing import NDArray
import pytest

import icikt
from icikt import _masking

pytestmark = pytest.mark.filterwarnings("error")


def test_integer_matrix() -> None:
    """Reject integer storage before attempting to insert NaNs."""
    markers = iter([0.0])
    with pytest.raises(TypeError, match="floating-point dtype"):
        icikt.test_left_censorship(
            np.array([[0, 1], [2, 3]]), global_na=markers
        )
    assert list(markers) == [0.0]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_input_unchanged(dtype: type[np.floating]) -> None:
    """Read strided, read-only views without writing NaNs into them."""
    base = np.array(
        [[1, 9, 0, 9, 8], [2, 9, 3, 9, 2], [3, 9, 4, 9, np.inf]], dtype=dtype
    )
    view = base[:, ::2]
    view.flags.writeable = False
    original = view.copy()
    classes = np.array(["a", "a", "b"])

    expected = icikt.test_left_censorship(
        np.ascontiguousarray(view), sample_classes=classes
    )
    for _ in range(2):
        result = icikt.test_left_censorship(view, sample_classes=classes)
        assert result == expected
        assert result.class_counts == {"a": (1, 1), "b": (0, 0)}
        np.testing.assert_array_equal(view, original)


def test_left_censor() -> None:
    """Check the pooled result against the exact upper binomial tail."""
    test_data = icikt.load_example("missing_dataset")
    result = icikt.test_left_censorship(test_data)

    assert result.class_counts == {"A": (1900, 1520)}
    assert (result.trials, result.successes) == (1900, 1520)
    tail = sum(math.comb(1900, k) for k in range(1520, 1901)) / 2**1900
    assert result.pvalue == pytest.approx(tail, rel=1e-12, abs=0)


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [2, 0, 3, 1]])
def test_left_censor_class_counts(order: list[int]) -> None:
    """A missing case value must never trigger a trial in the controls."""
    data = np.array([[1, 0, 8, 7], [2, 3, 2, 3], [3, 4, 3, 4]], dtype=float)
    classes = np.array(["case", "case", "control", "control"])
    result = icikt.test_left_censorship(
        data[:, order], sample_classes=classes[order]
    )

    expected = [("case", (1, 1)), ("control", (0, 0))]
    assert list(result.class_counts.items()) == (
        expected if order[0] == 0 else expected[::-1]
    )
    assert (result.trials, result.successes, result.pvalue) == (1, 1, 0.5)


@pytest.mark.parametrize(
    "data",
    [
        np.array([[1.0, 2], [3, 4]]),
        np.array([[np.nan, np.nan], [1, 2]]),
        np.empty((0, 3)),
        np.empty((3, 0)),
    ],
    ids=["complete", "absent-feature", "no-features", "no-samples"],
)
def test_no_trials(data: NDArray[np.float64]) -> None:
    """Leave the p-value undefined, without a warning, if nothing is testable.

    R returns NULL for complete data and fails in ``binom.test()`` for the
    wholly missing feature.
    """
    result = icikt.test_left_censorship(data)

    assert (result.trials, result.successes) == (0, 0)
    assert math.isnan(result.pvalue)
    assert result.class_counts == {"A": (0, 0)}


def test_one_trial() -> None:
    """One observed value beside a missing one is enough to run the test."""
    data = np.array([[np.nan, 3], [1, 2]])
    result = icikt.test_left_censorship(data)
    assert (result.trials, result.successes, result.pvalue) == (1, 0, 1.0)
    assert icikt.test_left_censorship(data, global_na=()) == result


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_adjacent_values(dtype) -> None:
    """Rounding the median down to the first value would lose a success."""
    higher = np.nextafter(dtype(1), dtype(2))
    data = np.array([[1, np.nan], [higher, 2]], dtype=dtype)
    result = icikt.test_left_censorship(data)
    assert (result.trials, result.successes) == (1, 1)


def test_long_double_median() -> None:
    """Retain a midpoint distinguishable only in the input precision."""
    higher = 1 + 2 * np.finfo(np.longdouble).eps
    data = np.array([[1, np.nan], [higher, 2]], dtype=np.longdouble)
    result = icikt.test_left_censorship(data)
    assert result.class_counts == {"A": (1, 1)}


@pytest.mark.parametrize(
    "dtype", [np.dtype("f8"), np.dtype("f4").newbyteorder()]
)
def test_sparse_trials(dtype: np.dtype) -> None:
    """Complete rows set the medians but contribute no trials."""
    data = np.full((65, 3), 2, dtype=dtype, order="F")
    data[0] = np.nan
    data[-1] = [1, 2, -99]
    data.flags.writeable = False
    result = icikt.test_left_censorship(data, global_na=(-99,))
    assert result.class_counts == {"A": (2, 1)}
    assert result.pvalue == 0.75


def test_invalid_censor_counts() -> None:
    """Reject incompatible buffers before scanning without bounds checks."""
    values = np.ones((4, 3), order="F")
    mask = np.isnan(values)
    rows = np.ones(4, dtype=bool)
    medians = np.ones(3)
    with pytest.raises(ValueError, match="incompatible"):
        _masking.censor_counts(values, mask, rows[:-1], medians)
    with pytest.raises(ValueError, match="incompatible"):
        _masking.censor_counts(values, mask, rows, medians[:-1])
    with pytest.raises(ValueError, match="incompatible"):
        _masking.censor_counts(values, mask.astype(int), rows, medians)
    with pytest.raises(ValueError, match="float32"):
        _masking.censor_counts(values.astype(int), mask, rows, medians)


def test_large_tied_values() -> None:
    """An overflowing median would count a tie as a success."""
    high = np.finfo(float).max
    data = np.array([[high, np.nan], [high, 2]])
    result = icikt.test_left_censorship(data)
    assert (result.trials, result.successes) == (1, 0)


def test_sample_without_observed_values() -> None:
    """Such a sample has no median and no trials, and emits no warning."""
    data = np.array([[1, np.nan], [2, np.nan], [np.nan, np.nan]])
    result = icikt.test_left_censorship(data)
    assert result.class_counts == {"A": (2, 1)}
    assert result.pvalue == 0.75


@pytest.mark.parametrize(
    "shape", [(), (0,), (2,), (5,), (1, 4), (4, 1), (2, 2)]
)
def test_invalid_class_shape(shape: tuple[int, ...]) -> None:
    """Check assignments before consuming markers or changing the matrix."""
    data = np.zeros((3, 4))
    markers = iter([0.0])
    with pytest.raises(
        ValueError, match=r"sample_classes.*one label per column"
    ) as error:
        icikt.test_left_censorship(
            data, global_na=markers, sample_classes=np.ones(shape)
        )
    assert str(shape) in str(error.value)
    assert list(markers) == [0.0]
    assert not data.any()


def test_class_list() -> None:
    """Reject class labels that are not stored in a NumPy array."""
    with pytest.raises(TypeError, match=r"sample_classes.*NumPy array"):
        icikt.test_left_censorship(np.ones((3, 2)), sample_classes=["a", "b"])


@pytest.mark.parametrize(
    "label", [None, np.nan, "", "  ", np.datetime64("NaT", "D")]
)
def test_missing_class_label(label: object) -> None:
    classes = np.array(["case", label], dtype=object)
    with pytest.raises(ValueError, match=r"sample_classes\[1\].*missing"):
        icikt.test_left_censorship(np.ones((3, 2)), sample_classes=classes)


def test_unhashable_class_label() -> None:
    classes = np.array(["case", ["control"]], dtype=object)
    with pytest.raises(
        TypeError, match=r"sample_classes\[1\].*hashable"
    ) as error:
        icikt.test_left_censorship(np.ones((3, 2)), sample_classes=classes)
    assert isinstance(error.value.__cause__, TypeError)


def test_not_collected_by_pytest(tmp_path: pathlib.Path) -> None:
    """Importing the analysis into a test module must not add a test."""
    module = tmp_path / "test_import.py"
    module.write_text(
        "from icikt import test_left_censorship\n", encoding="utf-8"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-p",
            "no:cacheprovider",
            str(module),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )
    assert (
        result.returncode == pytest.ExitCode.NO_TESTS_COLLECTED
    ), result.stdout
