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
"""Check long-form pair selection, sample identifiers, and statistics."""

import dataclasses
import functools
import itertools
import sys
import tracemalloc
from typing import Literal
import weakref

import numpy as np
import pandas as pd
import pytest

import icikt
from icikt import _defaults
from icikt import _pairs
from icikt import _selection

pytestmark = pytest.mark.filterwarnings("error")


@pytest.mark.parametrize("limit", [1, 3, 16])
def test_pair_labels(monkeypatch, limit: int) -> None:
    """Both columns preserve identity across gaps and relative diagonals."""
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", limit)
    samples = (object(), ("sample", 1), 2, "2", object())
    pairs = _selection.select_pairs(5, [1, 4], include_diagonal=False)
    first, second = pairs.labels(samples, relative_diagonal=True)
    expected = [
        (i, j)
        for i, j in itertools.combinations(range(5), 2)
        if i in (1, 4) or j in (1, 4)
    ]
    expected.extend((i, i) for i in range(5))
    for a, b, (i, j) in zip(first, second, expected, strict=True):
        assert a is samples[i]
        assert b is samples[j]


def test_pair_label_lifetime() -> None:
    """Each output owns its labels and releases them with the tuple."""

    class Label:
        pass

    samples = (Label(), Label())
    ref = weakref.ref(samples[0])
    first, second = _pairs.pair_labels(samples, 3, 2)
    del samples
    assert first[0] is first[1] is second[1] is ref()
    del first
    assert second[1] is ref()
    del second
    assert ref() is None


def test_pair_label_bounds() -> None:
    """Reject malformed selections, including errors after a valid pair."""
    samples = (object(), object())
    for count, limit in [(-1, 1), (1, 0)]:
        with pytest.raises(ValueError, match="positive batch limit"):
            _pairs.pair_labels(samples, count, limit)
    with pytest.raises(OverflowError, match="too many sample labels"):
        _pairs.pair_labels(samples, sys.maxsize, 1, relative_diagonal=True)
    for shape in [(1, 2), (2, 1)]:
        with pytest.raises(ValueError, match="one pair per comparison"):
            _pairs.pair_labels(
                samples, 2, 1, explicit=np.zeros(shape, dtype=np.intp)
            )
    for pair in [(-1, 1), (0, -1), (2, 0), (0, 2)]:
        indices = np.array([(0, 1), pair], dtype=np.intp).T
        with pytest.raises(IndexError, match="out of bounds"):
            _pairs.pair_labels(samples, 2, 1, explicit=indices)
    with pytest.raises(ValueError, match="too many pairs"):
        _pairs.pair_labels(samples, 4, 2)


def test_ici_batch_destinations() -> None:
    """Reject mismatched batches and writes outside the result arrays."""
    statistics = [(0.5, 0.2, 0.8, 1.0)]
    matrices = np.zeros((4, 2, 2))
    mask = np.zeros((2, 2), dtype=bool)
    for shape in [(1, 1), (2, 2)]:
        pairs = np.zeros(shape, dtype=np.intp)
        with pytest.raises(ValueError, match="one pair per comparison"):
            _pairs.store_ici(pairs, statistics, *matrices, mask, np.nan, 0)
    for i, j in [(-1, 0), (0, -1), (2, 0), (0, 2)]:
        pairs = np.array([[i], [j]], dtype=np.intp)
        with pytest.raises(IndexError):
            _pairs.store_ici(pairs, statistics, *matrices, mask, np.nan, 0)
    pairs = np.array([[0], [1]], dtype=np.intp)
    for offset in (-1, 2):
        with pytest.raises(ValueError, match="does not fit"):
            _pairs.store_ici(
                pairs, statistics, *matrices[:, 0], mask[0], np.nan, offset
            )
    assert not matrices.any()
    assert not mask.any()


@pytest.mark.parametrize("perspective", ["global", "local"])
@pytest.mark.parametrize("relative", [False, True])
def test_kendall_table_matches_matrices(
    monkeypatch, perspective: Literal["global", "local"], *, relative: bool
) -> None:
    """An unselected pair has no row, even when another pair is undefined."""
    data = np.array([[0, 0, 1, 0], [1, 3, 1, 2], [2, 2, 1, 2], [3, 1, 1, 3]])
    dense = icikt.ici_kendalltau(
        data, include_only=[0], perspective=perspective, diag_good=relative
    )
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", 2)
    table = icikt.ici_kendalltau(
        data,
        include_only=[0],
        perspective=perspective,
        diag_good=relative,
        return_matrix=np.bool_(False),
        workers=2,
        chunk_size=1,
    )
    assert isinstance(table, icikt.ICIKendallTauTable)
    assert table.samples == dense.samples == (0, 1, 2, 3)
    diagonal = table.samples if relative else (0,)
    assert table.s1 == (0, 0, 0, *diagonal)
    assert table.s2 == (1, 2, 3, *diagonal)
    assert table.run_time > 0
    np.testing.assert_array_equal(table.keep, dense.keep)
    assert np.isnan(table.cor[1])
    assert table.compared[1]
    if perspective == "global":
        assert table.cor[0] == 0
        assert table.compared[0]
    fields = ("cor", "raw", "tau_max", "pvalue", "completeness", "compared")
    for name in fields:
        np.testing.assert_array_equal(
            getattr(table, name), getattr(dense, name)[table.s1, table.s2]
        )
    for first, second in itertools.combinations(fields, 2):
        assert not np.shares_memory(
            getattr(table, first), getattr(table, second)
        )
    with pytest.raises(dataclasses.FrozenInstanceError):
        table.raw = table.cor


@pytest.mark.parametrize("return_matrix", [True, False])
@pytest.mark.parametrize("relative", [True, False])
@pytest.mark.parametrize("scale", [True, False])
def test_kendall_batches(
    monkeypatch, *, return_matrix, relative, scale
) -> None:
    """Apply the global scale across undefined, tied and untied batches."""
    data = pd.DataFrame(
        {
            "a": [1, 1, 1, 1],
            "b": [1, 1, 1, 2],
            "c": [1, 2, 3, 4],
            "d": [1, 1, 2, 3],
            "e": [0, 0, 0, 0],
        }
    )

    def compare():
        return icikt.ici_kendalltau(
            data,
            include_only=["a", "c", "e"],
            diag_good=relative,
            scale_max=scale,
            return_matrix=return_matrix,
        )

    expected = compare()
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", 2)
    actual = compare()
    if relative and scale:
        assert np.nanmax(actual.tau_max[actual.compared]) < 1
        assert np.nanmax(actual.cor[actual.compared]) == 1
    for field in dataclasses.fields(expected):
        if field.name != "run_time":
            np.testing.assert_array_equal(
                getattr(actual, field.name),
                getattr(expected, field.name),
                strict=True,
            )


def test_long_tables_preserve_labels() -> None:
    """Keep tuple labels intact and distinguish numeric and text labels."""
    labels = [("a", 1), 2, "2"]
    data = pd.DataFrame([[0, 3, 1], [2, 2, 0], [3, 1, 3]], columns=labels)
    pairs = (["2", 2, ("a", 1)], [2, "2", 2])
    kendall = icikt.ici_kendalltau(
        data,
        include_only=pairs,
        diag_good=False,
        scale_max=False,
        return_matrix=False,
    )
    completeness = icikt.pairwise_completeness(
        data, include_only=pairs, return_matrix=np.bool_(False)
    )
    for table in (kendall, completeness):
        assert table.samples == tuple(labels)
        assert table.s1 == (("a", 1), 2)
        assert table.s2 == (2, "2")
        np.testing.assert_array_equal(table.compared, [True, True])
        np.testing.assert_array_equal(table.completeness, [2 / 3, 2 / 3])
    np.testing.assert_array_equal(kendall.cor, kendall.raw)
    np.testing.assert_array_equal(completeness.missingness, [1, 1])


@pytest.mark.parametrize("size", [0, 1, 4])
def test_empty_selection(size: int) -> None:
    data = np.zeros((3, size))
    kendall = icikt.ici_kendalltau(
        data, include_only=[], return_matrix=False, diag_good=False
    )
    completeness = icikt.pairwise_completeness(
        data, include_only=[], return_matrix=False
    )
    for table in (kendall, completeness):
        assert table.samples == tuple(range(size))
        assert table.s1 == table.s2 == ()
        assert table.compared.shape == table.completeness.shape == (0,)
    assert kendall.cor.shape == completeness.missingness.shape == (0,)
    assert kendall.keep.shape == (size, 3)
    assert kendall.run_time == 0.0

    relative = icikt.ici_kendalltau(data, include_only=[], return_matrix=False)
    assert relative.s1 == relative.s2 == relative.samples
    assert not relative.compared.any()
    assert np.isnan(relative.cor).all()
    np.testing.assert_array_equal(relative.completeness, 0)


def test_no_features() -> None:
    data = np.empty((0, 2))
    kendall = icikt.ici_kendalltau(data, return_matrix=False)
    completeness = icikt.pairwise_completeness(data, return_matrix=False)
    for table in (kendall, completeness):
        assert table.s1 == (0, 0, 1)
        assert table.s2 == (1, 0, 1)
        assert np.isnan(table.completeness).all()
    np.testing.assert_array_equal(kendall.compared, [True, False, False])
    np.testing.assert_array_equal(completeness.missingness, 0)


@pytest.mark.parametrize("value", [0, "False", None, np.array(False)])
def test_invalid_return_matrix(value: object) -> None:
    for analyze in (icikt.ici_kendalltau, icikt.pairwise_completeness):
        markers = iter([0])
        with pytest.raises(TypeError, match="return_matrix must be a boolean"):
            analyze(np.ones((3, 2)), global_na=markers, return_matrix=value)
        assert list(markers) == [0]


@pytest.mark.parametrize(
    "analyze",
    [
        icikt.ici_kendalltau,
        icikt.pairwise_completeness,
        functools.partial(icikt.cor_fast, method="pearson"),
        functools.partial(icikt.cor_fast, method="spearman"),
    ],
    ids=["ici", "completeness", "pearson", "spearman"],
)
def test_selected_pair_memory(analyze) -> None:
    """Select a few pairs without allocating space for every pair."""
    columns = 4_000
    data = np.random.default_rng(20261223).normal(size=(10, columns))
    pairs = ([0, 1, 2], [columns - 3, columns - 2, columns - 1])
    tracemalloc.start()
    try:
        analyze(data, include_only=pairs, return_matrix=False)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < columns**2 / 8
