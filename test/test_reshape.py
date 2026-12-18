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
"""Check conversion of dense, triangular, and incomplete correlation tables."""

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
import pytest

import icikt

pytestmark = pytest.mark.filterwarnings("error")


def test_full_labeled_matrix() -> None:
    """Keep every label, including row, and preserve both directions."""
    labels = ["row", ("a", 1), 2, "2"]
    data = np.arange(16, dtype=float).reshape(4, 4) / 16
    frame = pd.DataFrame(data, index=labels, columns=labels)
    table = icikt.cor_matrix_to_long(frame)
    assert table.rows == table.columns == tuple(labels)
    assert table.s1 == tuple(labels) * 4
    assert table.s2 == tuple(label for label in labels for _ in labels)
    assert table.cor.dtype == np.float64
    assert not np.shares_memory(table.cor, frame.to_numpy())
    result = icikt.long_to_cor_matrix(table)
    assert result.rows == result.columns == tuple(labels)
    np.testing.assert_array_equal(result.cor, data)
    assert not np.shares_memory(result.cor, table.cor)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.rows = ()
    with pytest.raises(dataclasses.FrozenInstanceError):
        table.s1 = ()


@pytest.mark.parametrize("shape", [(0, 3), (2, 0), (0, 0), (1, 1), (3, 5)])
def test_rectangular_round_trip(shape: tuple[int, int]) -> None:
    data = np.arange(np.prod(shape)).reshape(shape)[::-1]
    data.flags.writeable = False
    table = icikt.cor_matrix_to_long(data)
    assert table.rows == tuple(range(shape[0]))
    assert table.columns == tuple(range(shape[1]))
    np.testing.assert_array_equal(table.cor, data.T.ravel())
    result = icikt.long_to_cor_matrix(table, is_square=np.bool_(False))
    assert result.rows == table.rows
    assert result.columns == table.columns
    np.testing.assert_array_equal(result.cor, data)
    rebuilt = icikt.cor_matrix_to_long(result)
    assert rebuilt.s1 == table.s1
    assert rebuilt.s2 == table.s2
    np.testing.assert_array_equal(rebuilt.cor, table.cor)


def test_sparse_directions() -> None:
    """Mirror only absent cells. A supplied NaN is an explicit value."""
    table = {
        "s1": ["z", "b", "z", "a", "b"],
        "s2": ["b", "z", "a", "z", "a"],
        "cor": [0.2, 0.3, np.nan, -0.6, 0],
        "raw": [1] * 5,
    }
    result = icikt.long_to_cor_matrix(table)
    assert result.rows == result.columns == ("z", "b", "a")
    np.testing.assert_array_equal(
        result.cor,
        [[np.nan, 0.2, np.nan], [0.3, np.nan, 0], [-0.6, 0, np.nan]],
    )
    direct = icikt.long_to_cor_matrix(table, is_square=False)
    assert direct.rows == ("z", "b", "a")
    assert direct.columns == ("b", "z", "a")
    np.testing.assert_array_equal(
        direct.cor,
        [[0.2, np.nan, np.nan], [np.nan, 0.3, 0], [np.nan, -0.6, np.nan]],
    )


def test_independent_labels() -> None:
    table = pd.DataFrame(
        {"s1": [9, 9, 2], "s2": ["c", "a", "b"], "cor": [1, 0, -1]}
    )
    result = icikt.long_to_cor_matrix(table, is_square=False)
    assert result.rows == (9, 2)
    assert result.columns == ("c", "a", "b")
    np.testing.assert_array_equal(
        result.cor, [[1, 0, np.nan], [np.nan, np.nan, -1]]
    )
    square = icikt.long_to_cor_matrix(table)
    assert square.rows == square.columns == (9, 2, "c", "a", "b")
    np.testing.assert_array_equal(square.cor[2:, :2], result.cor.T)


def test_kendall_results() -> None:
    """The matrix includes skipped zeros, the long table omits those pairs."""
    data = pd.DataFrame({"z": [1, 2, 3], "a": [3, 2, 1], "b": [1, 2, 3]})
    selection = (["b"], ["a"])
    dense = icikt.ici_kendalltau(data, include_only=selection)
    full = icikt.cor_matrix_to_long(dense)
    assert full.rows == full.columns == dense.samples
    assert len(full.cor) == 9
    np.testing.assert_array_equal(icikt.long_to_cor_matrix(full).cor, dense.cor)
    selected = icikt.ici_kendalltau(
        data, include_only=selection, diag_good=False, return_matrix=False
    )
    square = icikt.long_to_cor_matrix(selected)
    assert square.rows == square.columns == dense.samples
    np.testing.assert_array_equal(
        square.cor,
        [[np.nan] * 3, [np.nan, np.nan, -1], [np.nan, -1, np.nan]],
    )
    direct = icikt.long_to_cor_matrix(selected, is_square=False)
    assert direct.rows == ("a",)
    assert direct.columns == ("b",)
    np.testing.assert_array_equal(direct.cor, [[-1]])


@pytest.mark.parametrize(
    "table, error, message",
    [
        ({"s1": [], "s2": [], "raw": []}, ValueError, "cor"),
        (pd.DataFrame(columns=["s1", "s2", "cor", "cor"]), ValueError, "cor"),
        ({"s1": "a", "s2": ["b"], "cor": [1]}, TypeError, "columns"),
        ({"s1": ["a"], "s2": [], "cor": [1]}, ValueError, "equal length"),
        ({"s1": [1], "s2": [2], "cor": [[1]]}, ValueError, "equal length"),
        ({"s1": [1], "s2": [2], "cor": ["1"]}, TypeError, "dtype"),
        ({"s1": [1], "s2": [None], "cor": [1]}, ValueError, "missing"),
        ({"s1": [np.nan], "s2": [1], "cor": [1]}, ValueError, "missing"),
        ({"s1": [pd.NA], "s2": [1], "cor": [1]}, ValueError, "equality"),
        ({"s1": [[1]], "s2": [2], "cor": [1]}, TypeError, "unhashable"),
    ],
)
def test_invalid_columns(
    table: Any, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        icikt.long_to_cor_matrix(table)


@pytest.mark.parametrize("second", [0.5, -0.5, np.nan])
def test_duplicate_direction(second: float) -> None:
    table = {"s1": [1, 1], "s2": [2, 2], "cor": [0.5, second]}
    for square in (True, False):
        with pytest.raises(ValueError, match="Repeated ordered pair"):
            icikt.long_to_cor_matrix(table, is_square=square)


def test_invalid_matrix() -> None:
    with pytest.raises(ValueError, match="two-dimensional"):
        icikt.cor_matrix_to_long(np.ones(2))
    with pytest.raises(TypeError, match="dtype"):
        icikt.cor_matrix_to_long(np.ones((2, 2), dtype=bool))
    with pytest.raises(ValueError, match="unique"):
        icikt.cor_matrix_to_long(pd.DataFrame([[1], [2]], index=["a", "a"]))
    with pytest.raises(ValueError, match="shape"):
        icikt.cor_matrix_to_long(
            icikt.CorrelationMatrix(rows=(), columns=(1,), cor=np.ones((2, 1)))
        )
    with pytest.raises(TypeError, match="is_square"):
        icikt.long_to_cor_matrix({}, is_square=1)
