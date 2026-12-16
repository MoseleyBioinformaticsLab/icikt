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
"""Check cases adapted from ICIKendallTau's Kendall and censoring tests."""

import json
import pathlib
from typing import Any, Literal

import numpy as np
import pytest

import icikt
from icikt import utility


@pytest.fixture(scope="module")
def reference(data_dir: pathlib.Path) -> dict[str, Any]:
    path = data_dir / "fixtures" / "icikendalltau.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("perspective", ["global", "local"])
def test_vector(
    reference: dict[str, Any], perspective: Literal["global", "local"]
) -> None:
    """A tie keeps both implementations on the asymptotic test."""
    case = reference["vectors"]
    expected = case[perspective]
    x = np.array(case["x"], dtype=float)
    y = np.array(case["y"], dtype=float)

    result = icikt.icikt(x, y, perspective=perspective)

    np.testing.assert_allclose(
        result,
        [expected["tau"], expected["pvalue"], expected["tau_max"]],
        rtol=1e-12,
        atol=1e-15,
    )


@pytest.mark.parametrize("perspective", ["global", "local"])
def test_matrix(
    reference: dict[str, Any], perspective: Literal["global", "local"]
) -> None:
    """Compare actual self-pairs and preserve the entirely missing column."""
    case = reference["matrices"]
    expected = case[perspective]
    data = np.array(case["data"], dtype=float)
    keep = ~utility.missing_value_mask(data).T
    np.testing.assert_array_equal(keep, expected["keep"])

    matrices = icikt.iciktArray(data, perspective=perspective, diagGood=False)

    names = ("cor", "raw", "pvalue", "taumax")
    for name, actual in zip(names, matrices, strict=True):
        target = np.array(expected[name], dtype=float)
        np.testing.assert_array_equal(
            np.isnan(actual), np.isnan(target), err_msg=name
        )
        np.testing.assert_allclose(
            actual, target, rtol=1e-12, atol=1e-15, err_msg=name
        )


def test_left_censoring(reference: dict[str, Any]) -> None:
    """Both zero and NaN mark incomplete features in the same matrix."""
    case = reference["censoring"]
    result, counts = icikt.leftCensorTest(np.array(case["data"], dtype=float))

    expected = [
        (row["trials"], row["success"], row["class"]) for row in case["counts"]
    ]
    assert sorted(counts) == sorted(expected)
    assert result.n == sum(trials for trials, _, _ in expected)
    assert result.k == sum(successes for _, successes, _ in expected)
    assert result.pvalue == pytest.approx(case["pvalue"], rel=1e-12, abs=1e-15)
