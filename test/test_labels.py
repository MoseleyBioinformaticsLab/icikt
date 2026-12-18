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
"""Check labeled tables and vectors against the same NumPy values."""

import dataclasses
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
import pandas as pd
import pytest

import icikt

_VALUES = np.array(
    [[1, 0, 3, 2], [2, 4, np.nan, 1], [3, 1, 2, 0], [4, 2, 1, 3], [0, 3, 4, 5]],
    dtype=float,
)
_LABELS = ["s1", "s2", "s3", "s4"]


class _Table:
    """Minimal table with labeled columns, as in libraries besides pandas."""

    def __init__(self, values: NDArray[Any], columns: list[object]) -> None:
        self.values = values
        self.columns = columns

    def to_numpy(self) -> NDArray[Any]:
        return self.values


def _matrices(result: icikt.ICIKendallTauResult) -> list[NDArray[Any]]:
    return [
        getattr(result, field.name)
        for field in dataclasses.fields(result)
        if field.name not in ("samples", "run_time")
    ]


@pytest.mark.parametrize("perspective", ["global", "local"])
def test_table_matches_array(perspective: Literal["global", "local"]) -> None:
    """Label the results of a table and number those of an array."""
    frame = pd.DataFrame(_VALUES, columns=_LABELS, index=list("abcde"))
    original = frame.copy()

    labeled = icikt.ici_kendalltau(frame, perspective=perspective)
    unlabeled = icikt.ici_kendalltau(_VALUES, perspective=perspective)

    assert labeled.samples == tuple(_LABELS)
    assert unlabeled.samples == (0, 1, 2, 3)
    for actual, expected in zip(
        _matrices(labeled), _matrices(unlabeled), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize(
    "frame, samples",
    [
        (pd.DataFrame(columns=["a", "b"], dtype=float), ("a", "b")),
        (pd.DataFrame(index=range(3), dtype=float), ()),
    ],
    ids=["no-features", "no-samples"],
)
def test_empty_table(frame: pd.DataFrame, samples: tuple[str, ...]) -> None:
    """Keep the labels of an empty table and the results of its array."""
    labeled = icikt.ici_kendalltau(frame)
    unlabeled = icikt.ici_kendalltau(frame.to_numpy())

    assert labeled.samples == samples
    for actual, expected in zip(
        _matrices(labeled), _matrices(unlabeled), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)


def test_selection_by_label() -> None:
    """Select a table's samples by label, even when labels are integers."""
    frame = pd.DataFrame(_VALUES, columns=[30, 20, 10, 0])
    by_label = icikt.ici_kendalltau(
        frame, include_only=([30, 0], [10, 20]), diag_good=False
    )
    by_position = icikt.ici_kendalltau(
        _VALUES, include_only=([0, 3], [2, 1]), diag_good=False
    )
    for actual, expected in zip(
        _matrices(by_label), _matrices(by_position), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)

    one_sample = icikt.ici_kendalltau(frame, include_only=0)
    np.testing.assert_array_equal(
        one_sample.compared,
        icikt.ici_kendalltau(_VALUES, include_only=3).compared,
    )


def test_sample_labels() -> None:
    """Treat an array of integer labels as sample names in a labeled table."""
    frame = pd.DataFrame(_VALUES, columns=[30, 20, 10, 0])
    result = icikt.ici_kendalltau(frame, include_only=np.array([0, 20, 0]))
    np.testing.assert_array_equal(
        result.compared,
        [[0, 1, 0, 1], [1, 0, 1, 1], [0, 1, 0, 1], [1, 1, 1, 0]],
    )


def test_pair_table_with_indices() -> None:
    """A table of pairs uses positions for an unlabeled data matrix."""
    selection = pd.DataFrame({"from": [0, -1, 1], "to": [3, 0, 0]})
    original = selection.copy()
    result = icikt.ici_kendalltau(_VALUES, include_only=selection)
    np.testing.assert_array_equal(
        result.compared,
        [[0, 1, 0, 1], [1, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]],
    )
    pd.testing.assert_frame_equal(selection, original)


def test_pair_labels_with_hyphens() -> None:
    """The pairs ('a-b', 'c') and ('a', 'b-c') must remain distinct."""
    data = _Table(_VALUES, columns=["a-b", "c", "a", "b-c"])
    selection = _Table(np.array([["c", "a-b"]]), columns=["first", "second"])
    result = icikt.ici_kendalltau(data, include_only=selection)
    assert result.compared[0, 1]
    assert not result.compared[2, 3]


def test_empty_pair_table() -> None:
    frame = pd.DataFrame(_VALUES, columns=_LABELS)
    selection = pd.DataFrame(columns=["first", "second"])
    result = icikt.ici_kendalltau(
        frame, include_only=selection, diag_good=False
    )
    assert not result.compared.any()
    np.testing.assert_array_equal(result.cor, 0)


def test_tuple_label_in_list() -> None:
    table = _Table(_VALUES, columns=[("x", 1), ("x", 2), ("y", 1), ("y", 2)])
    result = icikt.ici_kendalltau(table, include_only=[("x", 2)])
    np.testing.assert_array_equal(
        result.compared, icikt.ici_kendalltau(_VALUES, include_only=1).compared
    )


@pytest.mark.parametrize(
    ("selection", "error", "message"),
    [
        ("s9", KeyError, "'s9' is not a sample label"),
        (["s1", "s9"], KeyError, "'s9' is not a sample label"),
        (0, KeyError, "0 is not a sample label"),
        ((["s1"], ["s9"]), KeyError, "'s9'"),
        (("s1", "s2"), ValueError, "two sequences"),
        ((["s1"], ["s2"], ["s3"]), ValueError, "two sequences"),
        ((["s1"], [["s2"]]), TypeError, "not hashable"),
        ((["s1", "s2"], ["s3", "s4", "s1"]), ValueError, "equal length"),
        (pd.DataFrame([["s1", "s9"]]), KeyError, "s9"),
        (pd.DataFrame([["s1"]]), ValueError, "two columns"),
        (pd.DataFrame([["s1", "s1"]]), ValueError, "diag_good=False"),
    ],
    ids=[
        "unknown",
        "unknown-in-list",
        "position",
        "unknown-pair",
        "two-labels",
        "three-groups",
        "unhashable",
        "unequal",
        "unknown-table-label",
        "single-column",
        "self-comparison",
    ],
)
def test_invalid_label_selection(
    selection: object, error: type[Exception], message: str
) -> None:
    """Report selection errors before reading markers or starting workers."""
    markers = iter([0.0])
    with pytest.raises(error, match=message):
        icikt.ici_kendalltau(
            pd.DataFrame(_VALUES, columns=_LABELS),
            global_na=markers,
            include_only=selection,
        )
    assert list(markers) == [0.0]


@pytest.mark.parametrize(
    "analyze",
    [
        icikt.ici_kendalltau,
        icikt.pairwise_completeness,
        icikt.test_left_censorship,
    ],
)
def test_repeated_labels(analyze: Any) -> None:
    """Refuse to guess which of two equally labeled samples is meant."""
    markers = iter([0.0])
    frame = pd.DataFrame(_VALUES, columns=["a", "b", "a", "b"])
    with pytest.raises(ValueError, match=r"repeats .*\['a', 'b'\]"):
        analyze(frame, global_na=markers)
    assert list(markers) == [0.0]


def test_table_protocol() -> None:
    """Accept any table with labeled columns and a NumPy conversion."""
    table = _Table(_VALUES, columns=["w", "x", "y", "z"])
    result = icikt.ici_kendalltau(table, include_only="x")
    assert result.samples == ("w", "x", "y", "z")
    np.testing.assert_array_equal(
        result.raw, icikt.ici_kendalltau(_VALUES, include_only=1).raw
    )


def test_nonnumeric_table() -> None:
    frame = pd.DataFrame({"a": ["1", "2"], "b": [1.0, 2.0]})
    with pytest.raises(TypeError, match="data_matrix must have"):
        icikt.ici_kendalltau(frame)


def test_nonarray_matrix() -> None:
    with pytest.raises(TypeError, match="NumPy array or a labeled table"):
        icikt.ici_kendalltau(_VALUES.tolist())


@pytest.mark.parametrize("perspective", ["global", "local"])
def test_series_pair(perspective: Literal["global", "local"]) -> None:
    """Compare two columns of a table as labeled vectors."""
    frame = pd.DataFrame(_VALUES, columns=_LABELS, index=list("abcde"))
    expected = icikt.ici_kt(
        _VALUES[:, 1], _VALUES[:, 2], perspective=perspective
    )

    assert (
        icikt.ici_kt(frame["s2"], frame["s3"], perspective=perspective)
        == icikt.ici_kt(frame["s2"], _VALUES[:, 2], perspective=perspective)
        == expected
    )


def test_series_with_different_features() -> None:
    """Reject vectors that would compare different features by position."""
    x = pd.Series([1.0, 2, 3], index=["a", "b", "c"])
    y = pd.Series([3.0, 1, 2], index=["c", "a", "b"])
    with pytest.raises(ValueError, match=r"x\.align\(y\)"):
        icikt.ici_kt(x, y)

    aligned = icikt.ici_kt(*x.align(y))
    assert aligned == icikt.ici_kt(np.array([1.0, 2, 3]), np.array([1.0, 2, 3]))


def test_nonarray_vector() -> None:
    with pytest.raises(TypeError, match="NumPy array or a labeled vector"):
        icikt.ici_kt([1.0, 2.0], np.array([1.0, 2.0]))


def test_censoring_table() -> None:
    """Test a table in place of its values without changing it."""
    frame = pd.DataFrame(_VALUES, columns=_LABELS)
    original = frame.copy()
    classes = np.array(["a", "a", "b", "b"])

    result = icikt.test_left_censorship(frame, sample_classes=classes)

    assert result == icikt.test_left_censorship(_VALUES, sample_classes=classes)
    pd.testing.assert_frame_equal(frame, original)


def test_censoring_integer_table() -> None:
    with pytest.raises(TypeError, match="floating-point dtype"):
        icikt.test_left_censorship(pd.DataFrame({"a": [1, 2], "b": [3, 4]}))
