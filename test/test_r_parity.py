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

import math
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest

import icikt


@pytest.mark.parametrize("use", ["row", "col"])
@pytest.mark.parametrize("na_rm", [False, True])
def test_matrix_medians(r_reference: dict[str, Any], use, na_rm) -> None:
    case = r_reference["matrices"]["medians"]
    data = np.array(case["data"], dtype=float)
    expected = case[use + "_rm" if na_rm else use]
    result = icikt.calculate_matrix_medians(data, use=use, na_rm=na_rm)
    np.testing.assert_array_equal(result, np.array(expected, dtype=float))


@pytest.mark.parametrize("use_zero", [False, True])
def test_noise_centers(r_reference: dict[str, Any], *, use_zero: bool) -> None:
    """Zero deviation isolates centering and shape from the RNG choice."""
    case = r_reference["matrices"]["noise"]
    value = np.array(case["value"], dtype=float)
    result = icikt.add_uniform_noise(value, n_rep=3, sd=0, use_zero=use_zero)
    expected = case["zero" if use_zero else "centered"]
    np.testing.assert_array_equal(result, np.array(expected, dtype=float))


def test_yeast_missing() -> None:
    yeast = icikt.load_example("yeast_missing")
    result = icikt.test_left_censorship(
        yeast, sample_classes=yeast.sample_classes
    )
    assert result.class_counts == {
        "snf2": (18336, 18336),
        "wt": (20424, 20424),
    }
    assert (result.trials, result.successes) == (38760, 38760)
    ranked = icikt.rank_order_data(yeast, sample_classes=yeast.sample_classes)
    assert ranked["snf2"].ordered.shape == (6880, 48)
    assert ranked["wt"].ordered.shape == (6881, 48)
    assert ranked["snf2"].samples == yeast.columns[:48]
    assert ranked["wt"].samples == yeast.columns[48:]
    assert ranked["wt"].features[0] == yeast.index[0]


def test_rank_order_data(r_reference: dict[str, Any]) -> None:
    case = r_reference["matrices"]["ranking"]
    data = pd.DataFrame(case["data"], columns=case["labels"], dtype=float)
    groups = icikt.rank_order_data(
        data, sample_classes=np.array(case["classes"])
    )
    assert list(groups) == ["B", "A"]
    for label, result in groups.items():
        expected = case["groups"][label]
        for name in ("original", "ordered", "n_na", "median_rank"):
            np.testing.assert_array_equal(
                getattr(result, name), np.array(expected[name], dtype=float)
            )


def test_reshape(r_reference: dict[str, Any]) -> None:
    """Check R's column order, asymmetric values, and triangle expansion."""
    case = r_reference["matrices"]["reshape"]
    labels = case["labels"]
    matrix = pd.DataFrame(
        case["data"], index=labels, columns=labels, dtype=float
    )
    expected = pd.DataFrame(case["long"])
    table = icikt.cor_matrix_to_long(matrix)
    assert table.s1 == tuple(expected.s1)
    assert table.s2 == tuple(expected.s2)
    np.testing.assert_array_equal(table.cor, expected.cor)
    np.testing.assert_array_equal(icikt.long_to_cor_matrix(table).cor, matrix)

    triangle = pd.DataFrame(case["triangle"])
    square = icikt.long_to_cor_matrix(triangle)
    assert square.rows == square.columns == tuple(labels)
    np.testing.assert_array_equal(square.cor, np.array(case["square"], float))
    independent = icikt.long_to_cor_matrix(triangle, is_square=False)
    assert independent.rows == tuple(labels[:-1])
    assert independent.columns == tuple(labels[1:])
    np.testing.assert_array_equal(
        independent.cor, np.array(case["independent"], float)
    )


@pytest.mark.parametrize("use", ["complete.obs", "pairwise.complete.obs"])
def test_ordinary_kendall(r_reference: dict[str, Any], use: str) -> None:
    """A gap in c affects a versus b only with complete-case deletion."""
    case = r_reference["matrices"]["ordinary"]
    data = pd.DataFrame(case["data"], columns=case["labels"], dtype=float)
    expected = case[use]
    result = icikt.kt_fast(data, use=use)
    assert result.samples == tuple(data.columns)
    np.testing.assert_allclose(result.tau, expected["tau"], rtol=1e-12)
    np.testing.assert_allclose(result.pvalue, expected["pvalue"], rtol=1e-12)
    np.testing.assert_array_equal(result.n_values, expected["n_values"])


@pytest.mark.parametrize("method", ["pearson", "spearman"])
@pytest.mark.parametrize("use", ["complete.obs", "pairwise.complete.obs"])
def test_cor_fast(r_reference: dict[str, Any], method, use) -> None:
    """Filtering b removes the only tie in a. Other pairs may retain it."""
    case = r_reference["matrices"]["correlations"]
    data = pd.DataFrame(case["data"], columns=case["labels"], dtype=float)
    expected = case[use][method]
    result = icikt.cor_fast(data, method=method, use=use, return_matrix=False)
    assert result.s1 == tuple(expected["s1"])
    assert result.s2 == tuple(expected["s2"])
    np.testing.assert_array_equal(result.n_values, expected["n_values"])
    np.testing.assert_allclose(result.rho, expected["rho"], rtol=1e-13)
    np.testing.assert_allclose(
        result.pvalue, expected["pvalue"], rtol=1e-13, atol=1e-22
    )


@pytest.mark.parametrize("case", ["untied", "tied"])
def test_ordinary_inference(r_reference: dict[str, Any], case: str) -> None:
    """Check all six alternative and correction settings against cor.test."""
    reference = r_reference["inference"][case]
    x, y = np.array(reference["x"]), np.array(reference["y"])
    for expected in reference["pvalues"]:
        result = icikt.kt_fast(
            x,
            y,
            alternative=expected["alternative"],
            continuity=expected["continuity"],
            return_matrix=False,
        )
        assert result.pvalue[0] == pytest.approx(expected["pvalue"], rel=1e-12)


@pytest.mark.parametrize("perspective", ["global", "local"])
def test_vector(
    r_reference: dict[str, Any], perspective: Literal["global", "local"]
) -> None:
    """A tie keeps both implementations on the asymptotic test."""
    case = r_reference["vectors"]
    expected = case[perspective]
    x = np.array(case["x"], dtype=float)
    y = np.array(case["y"], dtype=float)

    result = icikt.ici_kt(x, y, perspective=perspective)

    np.testing.assert_allclose(
        [result.tau, result.pvalue, result.tau_max, result.completeness],
        [
            expected["tau"],
            expected["pvalue"],
            expected["tau_max"],
            expected["completeness"],
        ],
        rtol=1e-12,
        atol=1e-15,
    )


@pytest.mark.parametrize("case", ["untied", "tied"])
def test_asymptotic_inference(r_reference: dict[str, Any], case: str) -> None:
    """Match ``ici_kt()`` without ties and ``cor.test()`` with them.

    R's ``ici_kt()`` understates the variance when both samples have a tie
    group of three or more, so base R provides the reference with ties.
    """
    reference = r_reference["inference"][case]
    x = np.array(reference["x"], dtype=float)
    y = np.array(reference["y"], dtype=float)

    for expected in reference["pvalues"]:
        result = icikt.ici_kt(
            x,
            y,
            method="asymptotic",
            alternative=expected["alternative"],
            continuity=expected["continuity"],
            diagnostics=True,
        )
        assert result.diagnostics is not None
        assert result.diagnostics.method == "asymptotic"
        assert result.diagnostics.z_score == pytest.approx(
            expected["z_score"], rel=1e-12
        ), expected
        assert result.pvalue == pytest.approx(
            expected["pvalue"], rel=1e-12
        ), expected


def _assert_matrices(
    result: icikt.ICIKendallTauResult, expected: dict[str, Any]
) -> None:
    """Compare each matrix with R's, including the position of every NaN."""
    fields = {
        "cor": "cor",
        "raw": "raw",
        "pvalue": "pvalue",
        "taumax": "tau_max",
        "completeness": "completeness",
    }
    for name, field in fields.items():
        actual = getattr(result, field)
        target = np.array(expected[name], dtype=float)
        np.testing.assert_array_equal(
            np.isnan(actual), np.isnan(target), err_msg=name
        )
        np.testing.assert_allclose(
            actual, target, rtol=1e-12, atol=1e-15, err_msg=name
        )


@pytest.mark.parametrize("perspective", ["global", "local"])
def test_matrix(
    r_reference: dict[str, Any], perspective: Literal["global", "local"]
) -> None:
    """Compare actual self-pairs and preserve the entirely missing column."""
    case = r_reference["matrices"]
    expected = case[perspective]
    data = np.array(case["data"], dtype=float)

    result = icikt.ici_kendalltau(
        data, perspective=perspective, diag_good=False
    )

    _assert_matrices(result, expected)
    np.testing.assert_array_equal(result.keep, expected["keep"])
    assert result.compared.all()


def test_pairwise_completeness(r_reference: dict[str, Any]) -> None:
    """Compare R's fractions and long-form counts, including the diagonal."""
    case = r_reference["matrices"]
    expected = case["standalone"]
    data = pd.DataFrame(case["data"], columns=expected["labels"], dtype=float)
    result = icikt.pairwise_completeness(data)
    assert result.samples == tuple(data.columns)
    assert result.compared.all()
    np.testing.assert_allclose(
        result.completeness, expected["completeness"], rtol=1e-12
    )
    for row in expected["counts"]:
        i = result.samples.index(row["s1"])
        j = result.samples.index(row["s2"])
        assert (
            result.missingness[i, j]
            == result.missingness[j, i]
            == row["missingness"]
        )


def test_completeness_table(r_reference: dict[str, Any]) -> None:
    case = r_reference["matrices"]
    standalone = case["standalone"]
    data = pd.DataFrame(case["data"], columns=standalone["labels"], dtype=float)
    expected = pd.DataFrame(standalone["counts"])
    table = icikt.pairwise_completeness(data, return_matrix=False)
    assert isinstance(table, icikt.PairwiseCompletenessTable)
    assert table.samples == tuple(data.columns)
    assert table.s1 == tuple(expected.s1)
    assert table.s2 == tuple(expected.s2)
    np.testing.assert_array_equal(table.missingness, expected.missingness)
    np.testing.assert_allclose(table.completeness, expected.completeness)
    np.testing.assert_array_equal(table.compared, np.ones(len(expected), bool))


def test_missing_markers(r_reference: dict[str, Any]) -> None:
    """Replace zero, infinities, and custom markers in both perspectives.

    R always uses the asymptotic test, including for untied self-pairs.
    """
    reference = r_reference["matrices"]["markers"]
    data = np.array(reference["data"], dtype=float)

    for expected in reference["cases"]:
        global_na = np.array(expected["global_na"], dtype=float)
        result = icikt.ici_kendalltau(
            data,
            global_na=global_na,
            perspective=expected["perspective"],
            diag_good=False,
            method="asymptotic",
        )

        _assert_matrices(result, expected)
        np.testing.assert_array_equal(result.keep, expected["keep"])


def test_sample_selection(r_reference: dict[str, Any]) -> None:
    """An unselected pair with a higher maximum must not influence scaling."""
    case = r_reference["matrices"]["selection"]
    data = pd.DataFrame(case["data"], columns=case["labels"])
    result = icikt.ici_kendalltau(data, include_only=case["include"])
    _assert_matrices(result, case["result"])
    np.testing.assert_array_equal(
        result.compared,
        [[0, 0, 1, 1], [0, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]],
    )


@pytest.mark.parametrize("form", ["table", "one-to-many"])
def test_explicit_pairs(r_reference: dict[str, Any], form: str) -> None:
    """R selects the same two comparisons from both requests."""
    case = r_reference["matrices"]["selection"]
    data = pd.DataFrame(case["data"], columns=case["labels"])
    selection = (
        pd.DataFrame(case["pairs"]) if form == "table" else (["d"], ["b", "c"])
    )
    result = icikt.ici_kendalltau(data, include_only=selection)
    _assert_matrices(result, case["explicit"])
    np.testing.assert_array_equal(
        result.compared,
        [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 1], [0, 1, 1, 0]],
    )


def test_kendall_table(r_reference: dict[str, Any]) -> None:
    """Scale only the selected pairs, then append every relative diagonal."""
    case = r_reference["matrices"]["selection"]
    data = pd.DataFrame(case["data"], columns=case["labels"])
    expected = pd.DataFrame(case["long"])
    table = icikt.ici_kendalltau(
        data, include_only=pd.DataFrame(case["pairs"]), return_matrix=False
    )
    assert isinstance(table, icikt.ICIKendallTauTable)
    assert table.samples == tuple(data.columns)
    assert table.s1 == tuple(expected.s1)
    assert table.s2 == tuple(expected.s2)
    np.testing.assert_array_equal(table.compared, expected.s1 != expected.s2)
    np.testing.assert_allclose(table.cor, expected.cor, rtol=1e-12)
    np.testing.assert_allclose(table.raw, expected.raw, rtol=1e-12)
    np.testing.assert_allclose(table.pvalue, expected.pvalue, rtol=1e-12)
    np.testing.assert_allclose(table.tau_max, expected.taumax, rtol=1e-12)
    np.testing.assert_allclose(table.completeness, expected.completeness)


def test_undefined_pairs(r_reference: dict[str, Any]) -> None:
    """Keep skipped pairs at zero when no compared pair sets the scale."""
    case = r_reference["matrices"]["undefined"]
    data = np.array(case["data"], dtype=float)

    selected = icikt.ici_kendalltau(
        data, include_only=([0], [1]), diag_good=False
    )
    missing = icikt.ici_kendalltau(np.full_like(data, np.nan))

    _assert_matrices(selected, case["selected"])
    _assert_matrices(missing, case["missing"])


@pytest.mark.parametrize("scaling", ["scaled", "unscaled"])
def test_relative_diagonal(r_reference: dict[str, Any], scaling: str) -> None:
    """Fill the diagonal from observed counts after scaling the pairs."""
    case = r_reference["matrices"]
    data = np.array(case["data"], dtype=float)

    result = icikt.ici_kendalltau(data, scale_max=scaling == "scaled")

    _assert_matrices(result, case["relative"][scaling])
    np.testing.assert_array_equal(result.compared, 1 - np.eye(3))


@pytest.mark.parametrize("name", ["mixed", "classes"])
def test_left_censoring(r_reference: dict[str, Any], name: str) -> None:
    """Match per-class trials, successes, and the pooled p-value.

    The classes case has a complete class, a sample without observed
    values, a wholly missing feature, and a singleton class without
    eligible trials.
    """
    case = r_reference["censoring"][name]
    classes = case.get("classes")
    result = icikt.test_left_censorship(
        np.array(case["data"], dtype=float),
        sample_classes=None if classes is None else np.array(classes),
    )

    expected = {
        row["class"]: (row["trials"], row["success"]) for row in case["counts"]
    }
    assert result.class_counts == expected
    assert result.trials == sum(trials for trials, _ in expected.values())
    assert result.successes == sum(count for _, count in expected.values())
    assert result.pvalue == pytest.approx(case["pvalue"], rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("name", ["complete", "zero_trials"])
def test_left_censoring_without_trials(
    r_reference: dict[str, Any], name: str
) -> None:
    """Return NaN where R returns NULL or fails in ``binom.test()``."""
    case = r_reference["censoring"][name]
    if name == "complete":
        assert case["null"]
    else:
        assert "positive integer" in case["error"]

    result = icikt.test_left_censorship(np.array(case["data"], dtype=float))

    assert (result.trials, result.successes) == (0, 0)
    assert math.isnan(result.pvalue)
