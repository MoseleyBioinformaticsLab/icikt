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
"""Check missing counts and completeness independently of Kendall's tau."""

import dataclasses
from unittest import mock

import numpy as np
import pandas as pd
import pytest

import icikt
from icikt import _defaults
from icikt import _masking

pytestmark = pytest.mark.filterwarnings("error")


def test_completeness_denominator() -> None:
    """One shared gap and two separate gaps leave two complete features."""
    data = np.array([[0, 0], [1, 0], [0, 2], [3, 4], [5, 6]])
    result = icikt.pairwise_completeness(data)
    assert result.samples == (0, 1)
    assert result.missingness.dtype == np.intp
    assert result.completeness.dtype == np.float64
    assert result.compared.dtype == bool
    np.testing.assert_array_equal(result.missingness, [[2, 3], [3, 2]])
    np.testing.assert_array_equal(result.completeness, [[0.6, 0.4], [0.4, 0.6]])
    global_result = icikt.ici_kendalltau(data, diag_good=False)
    np.testing.assert_array_equal(
        result.completeness, global_result.completeness
    )
    local = icikt.ici_kendalltau(data, perspective="local", diag_good=False)
    np.testing.assert_array_equal(local.completeness, [[1, 0.5], [0.5, 1]])
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.missingness = result.completeness


@pytest.mark.parametrize("features", [1, 7, 8, 9, 65, 1025])
def test_counts_on_strided_input(features: int) -> None:
    """Check every cell against direct counts across byte boundaries."""
    rng = np.random.default_rng(features)
    data = rng.choice([0, 1, 2, np.nan, np.inf, -np.inf], size=(features, 14))
    values = data[::-1, ::2]
    values.flags.writeable = False
    original = values.copy()
    result = icikt.pairwise_completeness(values)
    missing = (values == 0) | ~np.isfinite(values)
    for i, x in enumerate(missing.T):
        for j, y in enumerate(missing.T):
            count = np.count_nonzero(x | y)
            assert result.missingness[i, j] == count
            assert result.completeness[i, j] == (features - count) / features
    np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize("features", [0, 1, 7, 8, 63, 64, 65, 127, 129])
@pytest.mark.parametrize("order", ["C", "F"])
def test_packed_counts(features: int, order: str) -> None:
    """Padding must contribute nothing, including after a full 64-bit word."""
    rng = np.random.default_rng(features)
    mask = np.array(rng.random((features, 10)) < 0.25, order=order)
    mask[:, 0] = True
    mask[:, 1] = False
    mask.flags.writeable = False
    first, second = np.triu_indices(mask.shape[1])
    expected = np.count_nonzero(mask[:, first] | mask[:, second], axis=0)
    counter = _masking.MissingCounter(mask, first.size)
    counts = np.empty(first.size, dtype=np.intp)
    fractions = np.empty(first.size)
    for rows in (slice(None, 13), slice(13, None)):
        counter.store(first[rows], second[rows], counts[rows], fractions[rows])
    np.testing.assert_array_equal(counts, expected, strict=True)
    if features:
        np.testing.assert_array_equal(
            fractions, (features - expected) / features
        )
    else:
        assert np.isnan(fractions).all()


@pytest.mark.parametrize("limit", [2, 3])
def test_sparse_counts(monkeypatch, limit) -> None:
    """A direct scan must respect strides and the requested pair order."""
    data = np.ones((130, 24))
    data[::2, 0] = 0
    data[::3, 4] = 0
    data[::5, 8] = 0
    values = data[::-1, ::2]
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", limit)
    pairs = ([4, 2, 4], [4, 0, 2])
    matrix = icikt.pairwise_completeness(values, include_only=pairs)
    table = icikt.pairwise_completeness(
        values, include_only=pairs, return_matrix=False
    )
    assert table.s1 == (0, 2, 4)
    assert table.s2 == (2, 4, 4)
    missing = values == 0
    expected = np.count_nonzero(
        missing[:, table.s1] | missing[:, table.s2], axis=0
    )
    np.testing.assert_array_equal(table.missingness, expected, strict=True)
    assert matrix.compared.sum() == 5
    for name in ("missingness", "completeness", "compared"):
        result = getattr(matrix, name)
        np.testing.assert_array_equal(result, result.T)
        np.testing.assert_array_equal(
            result[table.s1, table.s2], getattr(table, name), strict=True
        )


def test_missing_counts_validation() -> None:
    mask = np.zeros((3, 4), dtype=bool)
    index = np.array([0], dtype=np.intp)
    for invalid in (mask[:, 0], mask.astype(int)):
        with pytest.raises(ValueError, match="boolean mask"):
            _masking.MissingCounter(invalid, 1)
    with pytest.raises(ValueError, match="nonnegative"):
        _masking.MissingCounter(mask, -1)
    counter = _masking.MissingCounter(mask, 1)
    count = np.zeros(1, dtype=np.intp)
    fraction = np.zeros(1)
    with pytest.raises(ValueError, match="same length"):
        counter.store(index, index[:0], count, fraction)
    with pytest.raises(IndexError, match="out of bounds"):
        counter.store(index - 1, index, count, fraction)
    with pytest.raises(IndexError, match="out of bounds"):
        counter.store(index, index + 4, count, fraction)
    with pytest.raises(ValueError, match="one result row"):
        counter.store(index, index, count[:0], fraction)
    with pytest.raises(ValueError, match="one result row"):
        counter.store(index, index, count, fraction[:0])


def test_completeness_matrix_destinations() -> None:
    """Check both dimensions of each output before any unchecked writes."""
    counter = _masking.MissingCounter(np.ones((2, 4), dtype=bool), 2)
    index = np.array([3], dtype=np.intp)
    outputs = [np.zeros((4, 4), dtype=t) for t in (np.intp, float, bool)]
    for i, output in enumerate(outputs):
        for truncated in (output[:-1], output[:, :-1]):
            buffers = outputs.copy()
            buffers[i] = truncated
            with pytest.raises(ValueError, match="square sample matrices"):
                counter.store(index, index, *buffers)
    assert not any(output.any() for output in outputs)


@pytest.mark.parametrize("return_matrix", [True, False])
@pytest.mark.parametrize("features", [0, 65])
def test_completeness_batches(monkeypatch, features, *, return_matrix) -> None:
    """Reuse a single packed mask through a short final batch."""
    data = pd.DataFrame(
        np.arange(features * 6).reshape(features, 6) % 7,
        columns=list("abcdef"),
    )

    def compare():
        return icikt.pairwise_completeness(
            data,
            include_only=(iter("ffacbbd"), iter("aecbfbd")),
            global_na=iter([1, 3]),
            return_matrix=return_matrix,
        )

    expected = compare()
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", 3)
    with mock.patch.object(np, "packbits", wraps=np.packbits) as pack:
        actual = compare()
    pack.assert_called_once()
    for field in dataclasses.fields(expected):
        np.testing.assert_array_equal(
            getattr(actual, field.name),
            getattr(expected, field.name),
            strict=True,
        )


def test_long_table_across_byte_boundary() -> None:
    """A shared gap in the second byte counts once for a contiguous input."""
    data = np.ones((9, 3))
    data[[0, 8], 0] = 0
    data[8, 1] = 0
    data[6, 2] = 0
    table = icikt.pairwise_completeness(data, return_matrix=False)
    np.testing.assert_array_equal(table.missingness, [2, 3, 2, 2, 1, 1])
    np.testing.assert_array_equal(
        table.completeness, np.array([7, 6, 7, 7, 8, 8]) / 9
    )


def test_selected_pairs() -> None:
    """Skipped entries can share a zero with a fully missing pair."""
    data = pd.DataFrame({"a": [1, 1], "b": [2, 0], "c": [0, 0]})
    result = icikt.pairwise_completeness(
        data, include_only=(["a", "c", "a"], ["a", "b", "b"])
    )
    assert result.samples == ("a", "b", "c")
    np.testing.assert_array_equal(
        result.compared, [[1, 1, 0], [1, 0, 1], [0, 1, 0]]
    )
    np.testing.assert_array_equal(
        result.missingness, [[0, 1, 0], [1, 0, 2], [0, 2, 0]]
    )
    np.testing.assert_array_equal(
        result.completeness, [[1, 0.5, 0], [0.5, 0, 0], [0, 0, 0]]
    )


def test_custom_markers() -> None:
    """Only entries matching the requested markers count as missing."""
    data = np.array([[np.nan, 0], [-99, -99], [np.inf, -np.inf], [3, 4]])
    result = icikt.pairwise_completeness(data, global_na=iter([-99, np.inf]))
    np.testing.assert_array_equal(result.missingness, 2)
    np.testing.assert_array_equal(result.completeness, 0.5)
    unmarked = icikt.pairwise_completeness(data, global_na=())
    np.testing.assert_array_equal(unmarked.missingness, 0)
    np.testing.assert_array_equal(unmarked.completeness, 1)


def test_no_features() -> None:
    data = np.empty((0, 2))
    result = icikt.pairwise_completeness(data, include_only=[1])
    np.testing.assert_array_equal(result.compared, [[0, 1], [1, 1]])
    np.testing.assert_array_equal(result.missingness, 0)
    np.testing.assert_array_equal(
        result.completeness, [[0, np.nan], [np.nan, np.nan]]
    )


@pytest.mark.parametrize("size", [0, 1, 3])
def test_empty_selection(size: int) -> None:
    result = icikt.pairwise_completeness(np.ones((3, size)), include_only=[])
    for matrix in (result.compared, result.missingness, result.completeness):
        assert matrix.shape == (size, size)
        assert not matrix.any()


def test_one_sample() -> None:
    result = icikt.pairwise_completeness(np.array([[1], [0], [3]]))
    np.testing.assert_array_equal(result.missingness, [[1]])
    np.testing.assert_array_equal(result.completeness, [[2 / 3]])
