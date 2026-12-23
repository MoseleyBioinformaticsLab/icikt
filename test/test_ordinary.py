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
"""Check ordinary correlations and missing-value policies."""

import dataclasses
import math
from unittest import mock

import numpy as np
import pandas as pd
import pytest

import icikt
from icikt import _defaults
from icikt import _kendall
from icikt import _masking
from icikt import _moments
from icikt import _pairs
from icikt import _selection

pytestmark = pytest.mark.filterwarnings("error")


@pytest.mark.parametrize("use", ["everything", "all.obs", "all"])
@pytest.mark.parametrize(
    ("function", "field"), [(icikt.kt_fast, "tau"), (icikt.cor_fast, "rho")]
)
def test_global_missing(use: str, function, field) -> None:
    """A single NaN suppresses even unrelated self-comparisons."""
    data = np.array([[0, 3, np.nan], [1, 2, 4], [2, 1, 5]])
    for output in (True, False):
        result = function(data, use=use, return_matrix=output)
        assert np.isnan(getattr(result, field)).all()
        assert np.isnan(result.pvalue).all()
        assert not result.n_values.any()
        assert result.run_time == 0.0


@pytest.mark.parametrize("return_matrix", [False, True])
@pytest.mark.parametrize("use", ["everything", "pairwise"])
@pytest.mark.parametrize("method", ["pearson", "spearman", "kendall"])
def test_comparison_batches(monkeypatch, method, use, *, return_matrix) -> None:
    """Cross row and diagonal boundaries without changing any result field."""
    data = pd.DataFrame(
        [[2, 3, 4, 0], [5, 1, 2, 0], [7, 0, 5, 3], [1, np.nan, 4, 2]],
        columns=list("abcd"),
    )

    def compare():
        if method == "kendall":
            return icikt.kt_fast(data, use=use, return_matrix=return_matrix)
        selection = (
            (iter("dcaabb"), iter("cbaddb"))
            if method == "spearman"
            else ["b", "d"]
        )
        return icikt.cor_fast(
            data,
            method=method,
            use=use,
            include_only=selection,
            return_matrix=return_matrix,
        )

    expected = compare()
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", 3)
    actual = compare()
    for field in dataclasses.fields(expected):
        if field.name == "run_time":
            assert (actual.run_time > 0) == (expected.run_time > 0)
        else:
            np.testing.assert_array_equal(
                getattr(actual, field.name),
                getattr(expected, field.name),
                strict=True,
            )


@pytest.mark.parametrize(
    "function, dtype, options",
    [
        (icikt.kt_fast, float, {}),
        (icikt.cor_fast, int, {}),
        (icikt.cor_fast, float, {}),
        (icikt.cor_fast, float, {"method": "spearman"}),
    ],
)
def test_batch_index_lengths(monkeypatch, function, dtype, options) -> None:
    """Every comparison loop rejects a truncated second index vector."""
    first = np.arange(2, dtype=np.intp)
    monkeypatch.setattr(
        _selection.PairSelection,
        "batches",
        lambda *_: iter([(first, first[:1])]),
    )
    data = np.arange(12, dtype=dtype).reshape(4, 3)
    with pytest.raises(ValueError, match="one entry per comparison"):
        function(data, **options)


def test_correlation_destinations() -> None:
    """Validate every output before starting the unchecked writes."""
    outputs = [np.zeros((3, 3), dtype=t) for t in (float, float, np.intp, bool)]
    for index, array in enumerate(outputs):
        for shape in [(2, 3), (3, 2)]:
            buffers = outputs.copy()
            buffers[index] = np.empty(shape, dtype=array.dtype)
            with pytest.raises(ValueError, match="square sample matrices"):
                _pairs.CorrelationOutput(3, 1, *buffers)
    columns = [array[0, :1] for array in outputs[:3]]
    with pytest.raises(ValueError, match="one entry per comparison"):
        _pairs.CorrelationOutput(3, 1, *columns, outputs[3])
    with pytest.raises(ValueError, match="one entry per comparison"):
        _pairs.CorrelationOutput(3, 1, *columns[:2], columns[2][:0], None)
    for i, j in [(-1, 0), (0, -1), (0, 3), (3, 0)]:
        pairs = np.array([[i], [j]], dtype=np.intp)
        with pytest.raises(IndexError, match="sample index"):
            _pairs.scalar_batch(*pairs, *outputs[:3], 3, None, outputs[3])
    assert not any(array.any() for array in outputs)


@pytest.mark.parametrize("method", ["pearson", "spearman", "kendall", "scalar"])
def test_matrix_writes_match_table(monkeypatch, method) -> None:
    """Compare both triangles with table rows across a short last batch."""
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", 7)
    data = np.arange(35.0).reshape(7, 5)
    data[:, 2] = 1
    if method == "scalar":
        data = data.astype(np.int64)
    else:
        data[::2, 1] = np.nan
        data[:6, 3] = np.nan
    if method == "kendall":
        matrix = icikt.kt_fast(data, use="pairwise")
        table = icikt.kt_fast(data, use="pairwise", return_matrix=False)
        fields = ("tau", "pvalue", "n_values")
    else:
        options = {
            "method": "pearson" if method == "scalar" else method,
            "use": "pairwise",
            "include_only": [1, 2, 3],
        }
        matrix = icikt.cor_fast(data, **options)
        table = icikt.cor_fast(data, return_matrix=False, **options)
        fields = ("rho", "pvalue", "n_values", "compared")
        assert matrix.compared[1, 2]
        assert np.isnan(matrix.rho[1, 2])
        assert not matrix.compared[0, 4]
    for field in fields:
        values = getattr(matrix, field)
        np.testing.assert_array_equal(values, values.T)
        np.testing.assert_array_equal(
            values[table.s1, table.s2], getattr(table, field), strict=True
        )
        if method != "kendall":
            assert not values[~matrix.compared].any()


def test_complete_rows() -> None:
    """Keep complete features in order for either storage order and views."""
    missing = np.array(
        [
            [False, False, False],
            [True, False, False],
            [False, False, False],
            [False, False, True],
            [False, True, False],
        ]
    )
    for mask in (
        missing,
        np.asfortranarray(missing),
        missing[::-1, ::-1],
        np.broadcast_to(missing[:, :1], missing.shape),
        missing[:0],
        missing[:, :0],
    ):
        mask.flags.writeable = False
        np.testing.assert_array_equal(
            _masking.complete_rows(mask),
            np.flatnonzero(~mask.any(axis=1)),
            strict=True,
        )


@pytest.mark.parametrize("mask", [np.zeros(3, dtype=bool), np.zeros((2, 3))])
def test_complete_rows_requires_boolean_matrix(mask) -> None:
    with pytest.raises(ValueError, match="two-dimensional boolean mask"):
        _masking.complete_rows(mask)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_complete_pair(dtype) -> None:
    """Skip leading, interleaved and trailing NaNs without changing order."""
    x = np.array([np.nan, 0, 2, -np.inf, 4, 5, np.nan], dtype=dtype)
    y = np.array([1, np.inf, np.nan, 3, 2, np.nan, 0], dtype=dtype)
    for a, b in (
        (x, y),
        (x[::-1], y[::-1]),
        (x, np.broadcast_to(y[0], x.shape)),
        (x.astype(x.dtype.newbyteorder()), y),
    ):
        ma, mb = np.isnan(a), np.isnan(b)
        for values in (a, b, ma, mb):
            values.flags.writeable = False
        keep = ~(ma | mb)
        left, right = _masking.complete_pair(a, b, ma, mb)
        np.testing.assert_array_equal(left, a[keep], strict=True)
        np.testing.assert_array_equal(right, b[keep], strict=True)


def test_complete_pair_sparse_and_mixed_precision() -> None:
    """Preserve adjacent large integers even with few shared observations."""
    x = np.arange(32, dtype=np.uint64) + 2**63
    y = np.full(x.size, np.nan, dtype=np.float32)
    y[1:3] = [3, 1]
    left, right = _masking.complete_pair(x, y, np.isnan(x), np.isnan(y))
    np.testing.assert_array_equal(left, x[1:3], strict=True)
    np.testing.assert_array_equal(right, y[1:3], strict=True)


def test_complete_pair_requires_aligned_masks() -> None:
    data = np.arange(3.0)
    mask = np.isnan(data)
    for invalid in (mask[:2], mask[:, None], mask.astype(int)):
        with pytest.raises(ValueError, match="equal-length vectors"):
            _masking.complete_pair(data, data, mask, invalid)
    with pytest.raises(ValueError, match="equal-length vectors"):
        _masking.complete_pair(data, data[:2], mask, mask)


@pytest.mark.parametrize("order", ["C", "F"])
def test_listwise_deletion_before_selection(order) -> None:
    """NaNs in unselected columns exclude rows before ranks are assigned."""
    data = np.array(
        [[0, 3, 1], [1, 9, np.nan], [1, 2, 0], [np.inf, 1, -np.inf]],
        order=order,
    )
    data.flags.writeable = False
    result = icikt.cor_fast(
        data,
        method="spearman",
        use="complete.obs",
        include_only=([0], [1]),
        return_matrix=False,
    )
    np.testing.assert_array_equal(result.n_values, [3])
    np.testing.assert_array_equal(result.rho, [-1])
    np.testing.assert_allclose(result.pvalue, [1 / 3])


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


@pytest.mark.parametrize("use", ["complete", "pairwise"])
@pytest.mark.parametrize("alternative", ["less", "greater", "two-sided"])
def test_kendall_reuses_ranks_across_batches(
    monkeypatch, use, alternative
) -> None:
    """Shared rows give the same ties and inference as independent sorts."""
    data = np.array(
        [
            [1, 2, 0, 4],
            [1, 2, 0, 3],
            [2, 2, 0, 2],
            [3, 1, 0, 2],
            [3, 4, 0, 1],
            [np.nan] * 4,
        ]
    )
    if use == "complete":
        data[-1, 1:] = 1
    data.flags.writeable = False
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", 1)
    with mock.patch.object(
        _kendall, "KendallRanks", wraps=_kendall.KendallRanks
    ) as rank:
        result = icikt.kt_fast(
            data, use=use, alternative=alternative, continuity=True
        )
    assert rank.call_count == data.shape[1]
    np.testing.assert_array_equal(result.n_values, 5)
    for i, j in zip(*np.triu_indices(4), strict=True):
        expected = icikt.ici_kt(
            data[:-1, i],
            data[:-1, j],
            alternative=alternative,
            continuity=True,
            method="asymptotic",
        )
        np.testing.assert_equal(result.tau[i, j], expected.tau)
        np.testing.assert_equal(result.pvalue[i, j], expected.pvalue)


def test_kendall_distinct_pairwise_subsets() -> None:
    """Equal missing counts can leave different rows and break a tie."""
    data = np.array([[1, 1, np.nan], [1, np.nan, 1], [2, 2, 2], [np.nan, 3, 3]])
    result = icikt.kt_fast(data, use="pairwise", return_matrix=False)
    np.testing.assert_array_equal(result.n_values, [2, 2, 2, 3, 3, 3])
    np.testing.assert_array_equal(result.tau, [1, 1, 1, 1, 1, 1])


def test_kendall_pairwise_ties_across_batches(monkeypatch) -> None:
    """Deleting different rows changes both marginal and joint tie groups."""
    data = np.array(
        [
            [1, 1, 3, np.nan],
            [1, 1, np.nan, 4],
            [1, 2, 3, 4],
            [2, np.nan, 1, 4],
            [np.nan, 2, 3, 2],
            [3, 1, 0, 1],
            [4, 4, 2, 1],
        ]
    )[::-1]
    data.flags.writeable = False
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", 2)
    with mock.patch.object(
        _kendall, "KendallRanks", wraps=_kendall.KendallRanks
    ) as rank:
        result = icikt.kt_fast(
            data, use="pairwise", alternative="less", continuity=True
        )
    assert rank.call_count == data.shape[1]
    for i, j in zip(*np.triu_indices(4), strict=True):
        x, y = data[:, i], data[:, j]
        keep = ~(np.isnan(x) | np.isnan(y))
        expected = icikt.ici_kt(
            x[keep],
            y[keep],
            method="asymptotic",
            alternative="less",
            continuity=True,
        )
        assert result.n_values[i, j] == keep.sum()
        assert result.tau[i, j] == expected.tau
        assert result.pvalue[i, j] == expected.pvalue


def test_kendall_pairwise_rank_limit(monkeypatch) -> None:
    """Apply the pair count limit after filtering an oversized column."""
    monkeypatch.setattr(_kendall, "MAX_RANK_SIZE", 3)
    data = np.array([[np.nan, 2], [1, 1], [2, 0], [3, np.nan]])
    with mock.patch.object(_kendall, "tau_b", wraps=_kendall.tau_b) as direct:
        result = icikt.kt_fast(data, use="pairwise")
    assert direct.call_count == 1
    assert direct.call_args.args[0].size == 2
    assert result.n_values[0, 1] == 2
    assert result.tau[0, 1] == -1


def test_sparse_kendall_order_reuse(monkeypatch) -> None:
    """Use compact pairs below two observed samples per row on average."""
    data = np.array(
        [[1, 1, np.nan], [2, np.nan, 2], [np.nan, 2, 3], [3, 3, np.nan]]
    )
    monkeypatch.setattr(_defaults, "SPARSE_MIN_ROWS", 4)
    with mock.patch.object(_kendall, "tau_b", wraps=_kendall.tau_b) as direct:
        icikt.kt_fast(data, use="pairwise")
        direct.assert_not_called()
        data[1, 2] = np.nan
        compact = icikt.kt_fast(data, use="pairwise")
        assert direct.call_count == 3
    monkeypatch.setattr(_defaults, "SPARSE_MIN_ROWS", 5)
    cached = icikt.kt_fast(data, use="pairwise")
    for name in ("tau", "pvalue", "n_values"):
        np.testing.assert_array_equal(
            getattr(cached, name), getattr(compact, name)
        )


def test_all_missing_kendall_pairwise() -> None:
    """A shared empty subset needs no sorting, even for the diagonal."""
    with mock.patch.object(_kendall, "KendallRanks") as rank:
        result = icikt.kt_fast(np.full((4, 3), np.nan), use="pairwise")
    rank.assert_not_called()
    assert np.isnan(result.tau).all()
    assert np.isnan(result.pvalue).all()
    assert not result.n_values.any()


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


@pytest.mark.parametrize(
    ("function", "field"), [(icikt.kt_fast, "tau"), (icikt.cor_fast, "rho")]
)
def test_vector_alignment(function, field) -> None:
    x = pd.Series([1, 2, 3], index=["a", "b", "c"])
    y = pd.Series([3, 2, 1], index=x.index)
    assert getattr(function(x, y), field)[0, 1] == -1
    with pytest.raises(ValueError, match="same features"):
        function(x, y[::-1])
    with pytest.raises(ValueError, match="same length"):
        function(x, np.arange(2))
    with pytest.raises(TypeError, match="two vectors"):
        function(x)
    with pytest.raises(TypeError, match="two vectors"):
        function([1, 2, 3], y)
    with pytest.raises(ValueError, match="one-dimensional"):
        function(np.ones((3, 2)), y)
    with pytest.raises(ValueError, match="two-dimensional"):
        function(np.arange(3))


@pytest.mark.parametrize("use", ["", "na.or.complete", "ALL", "missing", None])
@pytest.mark.parametrize("function", [icikt.kt_fast, icikt.cor_fast])
def test_invalid_policy(use: object, function) -> None:
    with pytest.raises(ValueError, match="Invalid use"):
        function(np.ones((3, 2)), use=use)


@pytest.mark.parametrize("function", [icikt.kt_fast, icikt.cor_fast])
def test_invalid_options(function) -> None:
    data = np.ones((3, 2))
    with pytest.raises(ValueError, match="alternative"):
        function(data, alternative="larger")
    with pytest.raises(TypeError, match="continuity"):
        function(data, continuity=1)
    with pytest.raises(TypeError, match="return_matrix"):
        function(data, return_matrix="False")


def test_pearson_vectors() -> None:
    """Unequally spaced large integers must retain their original distances."""
    x = np.array([2**63 + i for i in (0, 1, 4, 7)], dtype=np.uint64)
    x.flags.writeable = False
    y = np.arange(4, dtype=np.float32)
    result = icikt.cor_fast(x, y)
    assert isinstance(result, icikt.CorrelationTestResult)
    assert result.samples == (0, 1)
    rho = 12 / math.sqrt(150)
    np.testing.assert_allclose(result.rho, [[1, rho], [rho, 1]])
    np.testing.assert_allclose(result.pvalue, [[0, 1 - rho], [1 - rho, 0]])
    np.testing.assert_array_equal(result.n_values, 4)
    assert result.compared.all()
    assert 0 < result.run_time < math.inf
    y[0] = np.nan
    complete = icikt.cor_fast(x, y, use="complete")
    np.testing.assert_array_equal(complete.rho, 1)
    np.testing.assert_array_equal(complete.n_values, 3)


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_selected_correlations(method) -> None:
    data = pd.DataFrame(
        {"b": [2, 1, 4, 6], "a": [3, 1, 0, 6], "c": [3, 2, 1, 1]}
    )
    before = data.copy()
    dense = icikt.cor_fast(data, method=method, include_only="a")
    assert dense.samples == ("b", "a", "c")
    np.testing.assert_array_equal(
        dense.compared,
        [[False, True, False], [True, True, True], [False, True, False]],
    )
    table = icikt.cor_fast(
        data,
        method=method,
        include_only=(["c", "b", "a", "a"], ["a", "a", "b", "a"]),
        return_matrix=np.bool_(False),
    )
    assert isinstance(table, icikt.CorrelationTestTable)
    assert table.samples == dense.samples
    assert table.s1 == ("b", "a", "a")
    assert table.s2 == ("a", "c", "a")
    assert table.compared.all()
    assert 0 < table.run_time < math.inf
    for field in ("rho", "pvalue", "n_values"):
        matrix = getattr(dense, field)
        np.testing.assert_array_equal(matrix, matrix.T)
        np.testing.assert_array_equal(matrix[~dense.compared], 0)
        np.testing.assert_array_equal(
            matrix[[0, 1, 1], [1, 2, 1]], getattr(table, field)
        )
    pd.testing.assert_frame_equal(data, before)
    restored = icikt.long_to_cor_matrix(table)
    assert restored.rows == restored.columns == table.samples
    np.testing.assert_array_equal(
        restored.cor, np.where(dense.compared, dense.rho, np.nan)
    )
    full = icikt.cor_matrix_to_long(dense)
    assert full.rows == full.columns == dense.samples
    np.testing.assert_array_equal(full.cor, dense.rho.T.ravel())


@pytest.mark.parametrize("use", ["complete", "pairwise"])
def test_spearman_reuses_ranks_across_batches(monkeypatch, use) -> None:
    """One ranking per selected sample also covers ties and constants."""
    data = np.array(
        [[1, 4, 3, 1], [2, 4, 3, 0], [3, 2, 3, 1], [4, 1, 3, 2], [np.nan] * 4]
    )
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", 1)
    with mock.patch.object(
        _moments, "midranks", wraps=_moments.midranks
    ) as rank:
        result = icikt.cor_fast(data, method="spearman", use=use)
    assert rank.call_count == 4
    np.testing.assert_array_equal(result.n_values, 4)
    assert np.isnan(result.rho[2]).all()
    assert result.rho[0, 1] < 0

    data[:, 0] = data[:, 1]
    updated = icikt.cor_fast(data, method="spearman", use=use)
    assert updated.rho[0, 1] == 1


@pytest.mark.parametrize("selection", [0, None])
def test_spearman_distinct_pairwise_subsets(selection) -> None:
    """Dropping different rows can remove a tie from just one comparison."""
    data = np.array(
        [
            [1, 1, np.nan, 1],
            [1, 2, 1, 2],
            [2, 3, 2, 3],
            [3, 4, 3, 4],
            [4, 5, 4, np.nan],
        ]
    )
    result = icikt.cor_fast(
        data, method="spearman", use="pairwise", include_only=selection
    )
    np.testing.assert_array_equal(result.n_values[0], [5, 5, 4, 4])
    assert result.rho[0, 2] == 1
    assert result.pvalue[0, 2] == pytest.approx(1 / 12)
    assert result.rho[0, 3] == pytest.approx(3 / math.sqrt(10))
    assert result.pvalue[0, 3] == pytest.approx(1 - 3 / math.sqrt(10))


def test_spearman_selected_orders(monkeypatch) -> None:
    """Reuse only selected orders across batches, including equal counts."""
    data = np.arange(60.0).reshape(10, 6)
    data[[0, 1, 2, 3], [0, 2, 3, 5]] = np.nan
    data[3:6, 0] = 2
    selected = np.array([0, 2, 3, 5])
    pairs = tuple(selected[i] for i in np.triu_indices(4))
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", 1)
    with mock.patch.object(
        _moments, "SpearmanOrder", wraps=_moments.SpearmanOrder
    ) as prepare:
        result = icikt.cor_fast(
            data, method="spearman", use="pairwise", include_only=pairs
        )
    assert prepare.call_count == 4
    monkeypatch.setattr(_defaults, "SPEARMAN_ORDER_MIN_PAIRS", 11)
    direct = icikt.cor_fast(
        data, method="spearman", use="pairwise", include_only=pairs
    )
    for name in ("rho", "pvalue", "n_values", "compared"):
        np.testing.assert_array_equal(
            getattr(result, name), getattr(direct, name)
        )


def test_spearman_order_fallbacks(monkeypatch) -> None:
    """Skip order preparation for sparse inputs and one-use columns."""
    monkeypatch.setattr(_defaults, "SPARSE_MIN_ROWS", 512)
    data = np.full((512, 4), np.nan)
    data[:12, :] = np.arange(48).reshape(12, 4)
    data[0, 1] = np.nan
    with mock.patch.object(_moments, "SpearmanOrder") as prepare:
        result = icikt.cor_fast(data, method="spearman", use="pairwise")
        assert result.n_values[0, 1] == 11
        data[12:, :] = 0
        icikt.cor_fast(data, method="spearman", use="pairwise", include_only=0)
        prepare.assert_not_called()


def test_spearman_pairwise_removes_last_tie() -> None:
    """Use exact inference only for the pairs that retain distinct values."""
    x = np.array([1, 1, 2, 3, 4])
    y = np.array([np.nan, 1, 2, 3, 4])
    result = icikt.cor_fast(x, y, method="spearman", use="pairwise")
    np.testing.assert_array_equal(result.n_values, [[5, 4], [4, 4]])
    np.testing.assert_array_equal(result.rho, 1)
    np.testing.assert_allclose(result.pvalue, [[0, 1 / 12], [1 / 12, 1 / 12]])


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_sparse_correlations(method) -> None:
    """A short pair cannot overwrite any other pair's observation count."""
    data = np.array([[3, 0, np.nan], [2, 1, np.nan], [1, 2, 3], [0, np.nan, 4]])
    table = icikt.cor_fast(
        data, method=method, use="pairwise", return_matrix=False
    )
    np.testing.assert_array_equal(table.n_values, [3, 2, 1, 4, 3, 2])
    np.testing.assert_array_equal(table.rho, [-1, np.nan, np.nan, 1, 1, np.nan])
    np.testing.assert_array_equal(np.isnan(table.pvalue), table.n_values < 3)
    for use, count in (
        ("everything", 0),
        ("all.obs", 0),
        ("complete", 1),
        ("pairwise", 3),
    ):
        selected = icikt.cor_fast(
            data,
            method=method,
            use=use,
            include_only=np.array([[1, 0]]),
            return_matrix=False,
        )
        assert selected.s1 == (0,)
        assert selected.s2 == (1,)
        assert selected.n_values[0] == count
        np.testing.assert_equal(selected.rho[0], -1 if count == 3 else np.nan)


@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (1, 1), (2, 2), (4, 2)])
def test_undefined_correlations(shape) -> None:
    rows, size = shape
    result = icikt.cor_fast(np.ones(shape))
    assert result.rho.shape == (size, size)
    assert result.compared.all()
    assert np.isnan(result.rho).all()
    assert np.isnan(result.pvalue).all()
    np.testing.assert_array_equal(result.n_values, rows)


def test_empty_correlation_selection() -> None:
    table = icikt.cor_fast(
        np.ones((5, 3)), include_only=[], return_matrix=False
    )
    assert table.run_time == 0
    assert table.rho.size == table.compared.size == 0
    assert table.samples == (0, 1, 2)
    np.testing.assert_array_equal(
        icikt.long_to_cor_matrix(table).cor, np.full((3, 3), np.nan)
    )


@pytest.mark.parametrize(
    ("alternative", "pearson", "spearman", "corrected"),
    [
        (
            "two-sided",
            0.8941634879502908,
            0.8617852751596029,
            0.9070271944955829,
        ),
        ("less", 0.4470817439751454, 0.43089263757980145, 0.45351359724779144),
        ("greater", 0.5529182560248547, 0.5691073624201986, 0.5464864027522085),
    ],
)
def test_cor_fast_inference(alternative, pearson, spearman, corrected) -> None:
    """Match stats::cor.test() with ties for both continuity settings."""
    x = np.array([5, 2, 8, 9, 2, 2])
    y = np.array([3, 1, 2, 4, 4, 5])
    for continuity in (False, True):
        for method, expected in (
            ("pearson", pearson),
            ("spearman", corrected if continuity else spearman),
        ):
            result = icikt.cor_fast(
                x,
                y,
                method=method,
                alternative=alternative,
                continuity=continuity,
            )
            assert result.pvalue[0, 1] == pytest.approx(expected, abs=2e-15)


def test_invalid_correlation_options() -> None:
    data = np.ones((3, 2))
    with pytest.raises(ValueError, match="method"):
        icikt.cor_fast(data, method="kendall")
    with pytest.raises(IndexError, match="include_only"):
        icikt.cor_fast(data, include_only=2)
    with pytest.raises(KeyError, match="include_only"):
        icikt.cor_fast(pd.DataFrame(data), include_only="missing")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
@pytest.mark.parametrize("use", ["pairwise", "complete"])
def test_pearson_batches(monkeypatch, dtype, alternative, use) -> None:
    """Match individual tests across changes in counts and batch boundaries."""
    data = np.array(
        [
            [1, 4, 3, 5, 9, 8, 1],
            [5, 11, 3, 7, 2, -3, 10],
            [1, 1, 1, 1, 1, 1, 1],
            [3, np.nan, 4, 1, 5, np.nan, 9],
            [2, np.inf, 3, 5, 1, 2, np.nan],
        ],
        dtype=dtype,
    ).T[::-1]
    data.flags.writeable = False
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", 4)
    with mock.patch.object(
        _moments, "pearson_batch", wraps=_moments.pearson_batch
    ) as batch:
        table = icikt.cor_fast(
            data, use=use, alternative=alternative, return_matrix=False
        )
    assert batch.call_count == 4
    workspace = batch.call_args.kwargs["workspace"]
    assert all(
        call.kwargs["workspace"] is workspace for call in batch.call_args_list
    )
    for k, (i, j) in enumerate(zip(table.s1, table.s2, strict=True)):
        values = data if use == "complete" else data[:, [i, j]]
        kept = data[~np.isnan(values).any(axis=1)]
        expected = icikt.cor_fast(
            kept[:, i], kept[:, j], alternative=alternative
        )
        assert table.n_values[k] == kept.shape[0]
        np.testing.assert_equal(table.rho[k], expected.rho[0, 1])
        np.testing.assert_equal(table.pvalue[k], expected.pvalue[0, 1])


@pytest.mark.parametrize("observed", [0, 5, _defaults.SPARSE_MIN_ROWS // 4])
def test_pearson_workspace(observed) -> None:
    data = np.full((_defaults.SPARSE_MIN_ROWS, 2), np.nan)
    data[:observed] = np.arange(observed)[:, None]
    with mock.patch.object(
        _moments, "pearson_batch", wraps=_moments.pearson_batch
    ) as batch:
        result = icikt.cor_fast(data, use="pairwise")
    if observed < data.shape[0] // 4:
        batch.assert_not_called()
    else:
        assert batch.call_args.kwargs["workspace"].shape == (2, observed)
    np.testing.assert_array_equal(result.n_values, observed)
    np.testing.assert_array_equal(result.rho, 1 if observed else np.nan)


def test_pearson_integer_matrix() -> None:
    data = np.array([[0, 0], [1, 1], [4, 2], [7, 3]], dtype=np.uint64)
    data += 2**63
    result = icikt.cor_fast(data)
    assert result.rho[0, 1] == pytest.approx(12 / math.sqrt(150))


@pytest.mark.parametrize("alternative", ["less", "greater", "two-sided"])
@pytest.mark.parametrize("continuity", [False, True])
def test_spearman_batches(monkeypatch, alternative, *, continuity) -> None:
    """Change inference methods and retained rows within the same batch."""
    data = np.array(
        [
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            [3, 6, 1, 4, 2, 9, 8, 7, 5, 10],
            [1, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            [np.nan, 9, 8, 7, 6, 5, 4, 3, 2, 1],
            [1, 2, *([np.nan] * 8)],
            [0] * 10,
        ]
    ).T[::-1]
    data.flags.writeable = False
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", 8)
    options = {
        "method": "spearman",
        "alternative": alternative,
        "continuity": continuity,
    }
    with mock.patch.object(
        _moments, "spearman_batch", wraps=_moments.spearman_batch
    ) as batch:
        table = icikt.cor_fast(
            data, use="pairwise", return_matrix=False, **options
        )
    assert [call.args[1].size for call in batch.call_args_list] == [8, 8, 5]
    for k, (i, j) in enumerate(zip(table.s1, table.s2, strict=True)):
        values = data[:, [i, j]]
        kept = values[~np.isnan(values).any(axis=1)]
        expected = icikt.cor_fast(kept, include_only=([0], [1]), **options)
        assert table.n_values[k] == kept.shape[0]
        np.testing.assert_equal(table.rho[k], expected.rho[0, 1])
        np.testing.assert_equal(table.pvalue[k], expected.pvalue[0, 1])
