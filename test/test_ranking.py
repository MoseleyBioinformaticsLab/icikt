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
"""Check feature and sample ordering within each class."""

import numpy as np
import pandas as pd
import pytest

import icikt
from icikt import _moments


def test_class_labels_and_positions() -> None:
    data = pd.DataFrame(
        [[1, 0, 9], [4, 7, 0], [3, 0, 0], [0, 5, 0]],
        index=["w", "x", "y", "z"],
        columns=["one", "two", "three"],
    )
    before = data.copy()
    groups = icikt.rank_order_data(data, sample_classes=np.array([3, 2, 3]))
    assert list(groups) == [3, 2]
    group = groups[3]
    assert isinstance(group, icikt.RankOrderResult)
    assert group.features == ("w", "x", "y")
    assert group.samples == ("one", "three")
    np.testing.assert_array_equal(group.n_na, [0, 1, 1])
    np.testing.assert_array_equal(group.median_rank, [2, 2, 2])
    np.testing.assert_array_equal(group.row_order, [0, 1, 2])
    np.testing.assert_array_equal(group.column_order, [1, 0])
    np.testing.assert_array_equal(
        group.ordered, [[9, 1], [np.nan, 4], [np.nan, 3]]
    )
    single = groups[2]
    assert single.features == ("x", "z")
    assert single.samples == ("two",)
    np.testing.assert_array_equal(single.original, [[7], [5]])
    np.testing.assert_array_equal(single.ordered, [[7], [5]])
    pd.testing.assert_frame_equal(data, before)


def test_ties_and_missing_values() -> None:
    data = np.array([[4, 0], [4, np.nan], [2, 1], [1, 2]])
    data.flags.writeable = False
    result = icikt.rank_order_data(data)["A"]
    np.testing.assert_array_equal(result.median_rank, [2.25, 2.75, 2.5, 2.5])
    np.testing.assert_array_equal(result.row_order, [1, 2, 3, 0])
    np.testing.assert_array_equal(
        result.ordered,
        result.original[np.ix_(result.row_order, result.column_order)],
    )
    assert data[0, 1] == 0
    assert not np.shares_memory(data, result.original)


def test_custom_markers_and_strides() -> None:
    data = np.array([[0, np.inf, -np.inf], [np.nan, -9, -9], [-9, 4, 5]])[
        :, ::-1
    ]
    result = icikt.rank_order_data(data, global_na=iter([-9]))["A"]
    assert result.features == (0, 2)
    assert result.samples == (0, 1, 2)
    np.testing.assert_array_equal(
        result.original, [[-np.inf, np.inf, 0], [5, 4, np.nan]]
    )
    np.testing.assert_array_equal(result.median_rank, [2, 1])
    np.testing.assert_array_equal(result.column_order, [2, 0, 1])


def test_integer_ranking_precedes_nan_conversion() -> None:
    data = np.array([[2**63, 0], [2**63 + 1, 1]], dtype=np.uint64)
    result = icikt.rank_order_data(data)["A"]
    np.testing.assert_array_equal(result.median_rank, [1, 2])
    np.testing.assert_array_equal(result.row_order, [1, 0])
    complete = icikt.rank_order_data(data, global_na=())["A"]
    np.testing.assert_array_equal(complete.ordered, data[::-1], strict=True)


@pytest.mark.parametrize(
    "dtype",
    [
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.longlong,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.ulonglong,
        np.float16,
        np.float32,
        np.float64,
        np.longdouble,
    ],
)
def test_adjacent_observations(dtype) -> None:
    """Keep adjacent values distinct and preserve input order within ties."""
    offsets = np.array([2, 0, 3, 0, 2, 1], dtype=dtype)
    if np.issubdtype(dtype, np.integer):
        values = offsets + dtype(np.iinfo(dtype).max - 3)
    else:
        values = dtype(1) + offsets * np.finfo(dtype).eps
    result = icikt.rank_order_data(values[:, None])["A"]
    np.testing.assert_array_equal(
        result.median_rank, np.array([4.5, 1.5, 6, 1.5, 4.5, 3]), strict=True
    )
    np.testing.assert_array_equal(result.row_order, [2, 0, 4, 5, 1, 3])


def test_swapped_columns() -> None:
    """Rank a byte-swapped matrix with a completely missing sample."""
    data = np.array(
        [[3, 0, 2], [3, 0, 1], [1, 0, 3]],
        dtype=np.dtype("f8").newbyteorder(),
    )
    data.flags.writeable = False
    result = icikt.rank_order_data(data)["A"]
    np.testing.assert_array_equal(result.median_rank, [2, 2, 3])
    np.testing.assert_array_equal(result.column_order, [1, 0, 2])


def test_column_ranks() -> None:
    """Assign consecutive missing ranks before each sample's tied ranks."""
    data = np.array([[0, 5], [2, 0], [0, 5], [2, 1]])
    ranks, counts = _moments.column_ranks(data, data == 0)
    np.testing.assert_array_equal(
        ranks, [[1, 3.5], [3.5, 1], [2, 3.5], [3.5, 2]]
    )
    np.testing.assert_array_equal(counts, [2, 1])
    with pytest.raises(ValueError, match="matching"):
        _moments.column_ranks(data, data.T == 0)


def test_single_row_and_empty_class() -> None:
    data = np.array([[0, 0, 0], [7, 0, 0]])
    classes = np.array(["a", "b", "a"])
    groups = icikt.rank_order_data(data, sample_classes=classes)
    assert groups["a"].features == (1,)
    assert groups["a"].samples == (0, 2)
    np.testing.assert_array_equal(groups["a"].ordered, [[np.nan, 7]])
    np.testing.assert_array_equal(groups["a"].median_rank, [1])
    assert groups["b"].samples == (1,)
    assert groups["b"].features == ()
    assert groups["b"].ordered.shape == (0, 1)


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (3, 0), (3, 2)])
def test_no_observations(shape) -> None:
    result = icikt.rank_order_data(np.zeros(shape))["A"]
    assert result.original.shape == result.ordered.shape == (0, shape[1])
    assert result.n_na.shape == result.median_rank.shape == (0,)
    np.testing.assert_array_equal(result.column_order, np.arange(shape[1]))


def test_validate_classes_before_ranking() -> None:
    data = np.ones((3, 2))
    with pytest.raises(ValueError, match="one label per column"):
        icikt.rank_order_data(data, sample_classes=np.array(["a"]))
    with pytest.raises(ValueError, match="missing"):
        icikt.rank_order_data(data, sample_classes=np.array([0, np.nan]))
