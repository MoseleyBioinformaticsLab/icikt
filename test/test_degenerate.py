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
"""Specify results for empty, short, constant, and entirely missing inputs.

Undefined statistics are NaN, and none of these inputs emits a warning.
"""

import math
import multiprocessing
from typing import Literal

import numpy as np
import pytest

import icikt

pytestmark = pytest.mark.filterwarnings("error")

_UNDEFINED_PAIRS = {
    "empty": ([], []),
    "single": ([1], [2]),
    "constant": ([1, 1, 1], [1, 2, 3]),
    "both-constant": ([1, 1, 1], [2, 2, 2]),
    "missing": ([np.nan] * 3, [1, 2, 3]),
    "jointly-missing": ([np.nan] * 2, [np.nan] * 2),
}


@pytest.mark.parametrize("method", ["auto", "asymptotic", "exact"])
@pytest.mark.parametrize("perspective", ["global", "local"])
@pytest.mark.parametrize(
    "x, y", _UNDEFINED_PAIRS.values(), ids=_UNDEFINED_PAIRS.keys()
)
def test_undefined_pair(
    x: list[float],
    y: list[float],
    perspective: Literal["global", "local"],
    method: Literal["auto", "asymptotic", "exact"],
) -> None:
    """Fewer than two ranks in either sample leave every statistic NaN.

    The exact test does not reject a constant sample's ties because no
    p-value is computed.
    """
    result = icikt.ici_kt(
        np.array(x, dtype=float),
        np.array(y, dtype=float),
        perspective=perspective,
        method=method,
        diagnostics=True,
    )

    assert np.isnan(
        [result.tau, result.pvalue, result.tau_max, result.completeness]
    ).all()
    details = result.diagnostics
    assert details is not None
    assert details.method is None
    assert details.score == details.adjusted_score == 0
    assert math.isnan(details.variance)
    assert math.isnan(details.z_score)


@pytest.mark.parametrize(
    "x, y, perspective, completeness",
    [
        ([1, 2], [2, 1], "global", 1),
        ([1, 2], [2, 1], "local", 1),
        ([np.nan, 1, np.nan], [np.nan, np.nan, 1], "local", 0),
    ],
    ids=["global", "local", "after-filtering"],
)
def test_two_observations(
    x: list[float],
    y: list[float],
    perspective: Literal["global", "local"],
    completeness: float,
) -> None:
    """Two features give a score of minus one with unit variance."""
    x_values = np.array(x, dtype=float)
    y_values = np.array(y, dtype=float)
    lower = math.erfc(1 / math.sqrt(2)) / 2

    def pvalue(**options: object) -> float:
        return icikt.ici_kt(
            x_values, y_values, perspective=perspective, **options
        ).pvalue

    result = icikt.ici_kt(
        x_values, y_values, perspective=perspective, diagnostics=True
    )
    assert (result.tau, result.pvalue, result.tau_max, result.completeness) == (
        -1,
        1,
        1,
        completeness,
    )
    assert result.diagnostics is not None
    assert result.diagnostics.variance == 1
    assert result.diagnostics.z_score == -1
    for alternative, expected, corrected in [
        ("two-sided", 2 * lower, 1),
        ("less", lower, 0.5),
        ("greater", 1 - lower, 0.5),
    ]:
        options = {"method": "asymptotic", "alternative": alternative}
        assert pvalue(**options) == pytest.approx(expected, rel=1e-15)
        assert pvalue(**options, continuity=True) == corrected


@pytest.mark.parametrize("diagonal", ["relative", "computed"])
@pytest.mark.parametrize(
    "data, relative, completeness",
    [
        (np.empty((0, 3)), np.nan, np.nan),
        (np.full((3, 3), np.nan), np.nan, 0),
        (np.zeros((3, 3)), np.nan, 0),
        (np.ones((3, 3)), 1, 1),
    ],
    ids=["no-features", "missing", "marked", "constant"],
)
def test_undefined_matrix(
    data: np.ndarray, relative: float, completeness: float, diagonal: str
) -> None:
    """Undefined pairs are NaN, and so are relative counts of zero."""
    diag_good = diagonal == "relative"
    result = icikt.ici_kendalltau(data, diag_good=diag_good)

    computed = ~np.eye(3, dtype=bool) if diag_good else np.ones((3, 3), bool)
    for matrix in (
        result.cor,
        result.raw,
        result.pvalue,
        result.tau_max,
        result.completeness,
    ):
        assert np.isnan(matrix[computed]).all()
    np.testing.assert_array_equal(result.compared, computed)
    np.testing.assert_array_equal(
        result.keep, (np.isfinite(data) & (data != 0)).T
    )
    if diag_good:
        np.testing.assert_array_equal(np.diag(result.cor), [relative] * 3)
        np.testing.assert_array_equal(np.diag(result.pvalue), 0)
        np.testing.assert_array_equal(np.diag(result.tau_max), 1)
        np.testing.assert_array_equal(
            np.diag(result.completeness), [completeness] * 3
        )


def test_no_samples() -> None:
    """A matrix without columns gives empty matrices."""
    result = icikt.ici_kendalltau(np.empty((3, 0)), diag_good=False)

    assert result.samples == ()
    assert result.keep.shape == (0, 3)
    assert result.run_time == 0.0
    for matrix in (
        result.cor,
        result.raw,
        result.pvalue,
        result.tau_max,
        result.completeness,
        result.compared,
    ):
        assert matrix.shape == (0, 0)


@pytest.mark.parametrize(
    "data, include_only",
    [
        (np.array([[1.0], [2.0]]), None),
        (np.ones((2, 3)), ([], [])),
        (np.ones((2, 3)), np.empty((0, 2), dtype=int)),
        (np.ones((2, 3)), []),
    ],
    ids=["one-sample", "empty-pairs", "empty-table", "empty-samples"],
)
def test_no_pairs(
    monkeypatch: pytest.MonkeyPatch,
    data: np.ndarray,
    include_only: tuple[list[int], list[int]] | list[int] | np.ndarray | None,
) -> None:
    """Without pairs to compare, only the diagonal is filled."""

    def no_pool(*args: object) -> None:
        raise AssertionError("A pool started without pairs to compare")

    monkeypatch.setattr(multiprocessing, "get_context", no_pool)

    result = icikt.ici_kendalltau(data, include_only=include_only)

    size = data.shape[1]
    np.testing.assert_array_equal(result.cor, np.eye(size))
    np.testing.assert_array_equal(result.completeness, np.eye(size))
    np.testing.assert_array_equal(result.pvalue, 0)
    assert not result.compared.any()
    np.testing.assert_array_equal(result.keep, np.ones_like(data.T, dtype=bool))
    assert result.run_time == 0.0
