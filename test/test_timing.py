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
"""Check ICI Kendall timing samples and projections without clock thresholds."""

import itertools
from unittest import mock

import numpy as np
import pandas as pd
import pytest

import icikt
from icikt import _correlations
from icikt import _defaults
from icikt import _execution
from icikt import _kendall
from icikt import _missing
from icikt import _results
from icikt import _selection


@pytest.mark.parametrize("diagonal", [False, True])
def test_sample_offsets(*, diagonal: bool) -> None:
    """Every draw position identifies a different eligible pair."""
    size = 6
    for columns in (None, [1], [0, 3, 5], list(range(size))):
        selection = _selection.select_pairs(
            size, columns, include_diagonal=diagonal
        )
        expected = set(itertools.combinations(range(size), 2))
        if diagonal:
            expected.update((i, i) for i in range(size))
        if columns is not None:
            expected = {pair for pair in expected if set(pair) & set(columns)}
        with mock.patch.object(np.random, "default_rng") as generator:
            draw = generator.return_value.choice
            draw.side_effect = [np.array([i]) for i in range(selection.count)]
            actual = [tuple(selection.sample(1)[:, 0]) for _ in expected]
        assert len(actual) == selection.count
        assert set(actual) == expected


def test_large_timing_sample() -> None:
    """A sample can span billions of possible pairs without generating them."""
    data = np.ones((1, 100_000))
    with (
        mock.patch.object(_selection.PairSelection, "batches") as batches,
        mock.patch.object(_results, "KendallAccumulator") as output,
        mock.patch.object(_execution, "pair_mapper") as mapper,
        mock.patch.object(
            _missing, "missing_value_mask", wraps=_missing.missing_value_mask
        ) as mask,
        mock.patch.object(
            _kendall, "KendallRanks", wraps=_kendall.KendallRanks
        ) as rank,
    ):
        timing = icikt.ici_kendalltau(data, check_timing=True, workers="all")
    assert timing.sampled_pairs == 5
    assert timing.total_pairs == 4_999_950_000
    assert 1 <= rank.call_count <= 10
    assert mask.call_args.args[0].shape == (1, rank.call_count)
    batches.assert_not_called()
    output.assert_not_called()
    mapper.assert_not_called()


@pytest.mark.parametrize("count", range(7))
def test_timing_small_selections(count: int) -> None:
    """Sample each available comparison at most once, including no pairs."""
    data = np.arange(28.0).reshape(4, 7)
    partners = list(range(1, count + 1))
    result = icikt.ici_kendalltau(
        data,
        include_only=([0] * count, partners),
        check_timing=np.bool_(True),
        workers=8,
        chunk_size=2,
        return_matrix=False,
    )
    assert isinstance(result, icikt.ICIKendallTauTiming)
    assert result.sampled_pairs == min(5, count)
    assert result.total_pairs == count
    assert result.workers == (count + 1) // 2
    if count <= 5:
        assert result.serial_seconds == result.sample_seconds
    if count:
        assert result.seconds_per_pair == result.sample_seconds / min(5, count)
        assert result.parallel_seconds == pytest.approx(
            result.serial_seconds * min(2, count) / count
        )
    else:
        assert result.sample_seconds == result.seconds_per_pair == 0.0
        assert result.parallel_seconds == 0.0


def test_timing_estimate(monkeypatch) -> None:
    """Separate ranking cost from pair work and account for partial batches."""
    data = np.ones((100, 40))
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", 256)
    with (
        mock.patch.object(
            _kendall, "KendallRanks", wraps=_kendall.KendallRanks
        ) as rank,
        mock.patch.object(
            _correlations, "perf_counter", side_effect=[10.0, 11.0, 16.0]
        ),
    ):
        result = icikt.ici_kendalltau(
            data, workers=3, chunk_size=50, check_timing=True
        )
    assert result.total_pairs == 780
    assert result.sampled_pairs == 5
    assert result.workers == 3
    assert result.sample_seconds == 6
    assert result.serial_seconds == 40 / rank.call_count + 780
    assert result.parallel_seconds == pytest.approx(
        result.serial_seconds * (3 * 100 + 12) / 780
    )
    assert result.parallel_minutes == result.parallel_seconds / 60
    assert result.parallel_hours == result.parallel_minutes / 60
    assert result.parallel_days == result.parallel_hours / 24


def test_timing_selection_and_options() -> None:
    """Validate labels, normalize pairs and time the requested inference."""
    data = pd.DataFrame(
        [[1, 3, 4], [2, -1, 2], [4, -1, 3]], columns=["a", "b", "c"]
    )
    original = data.copy()
    with mock.patch.object(
        _kendall, "ici_batch", wraps=_kendall.ici_batch
    ) as batch:
        result = icikt.ici_kendalltau(
            data,
            global_na=[-1],
            include_only=(["b", "c", "a"], ["a", "c", "b"]),
            perspective="local",
            diag_good=False,
            method="asymptotic",
            alternative="greater",
            continuity=True,
            check_timing=True,
        )
    assert result.sampled_pairs == result.total_pairs == 2
    assert result.parallel_seconds == result.serial_seconds
    np.testing.assert_array_equal(batch.call_args.args[0], [[0, 1], [2, 2]])
    options = batch.call_args.kwargs
    assert options["local"]
    assert options["continuity"]
    assert options["method"] == "asymptotic"
    assert options["alternative"] == "greater"
    pd.testing.assert_frame_equal(data, original)
    with pytest.raises(ValueError, match="without ties"):
        icikt.ici_kendalltau(
            data,
            include_only=(["a"], ["b"]),
            global_na=[-1],
            method="exact",
            check_timing=True,
        )
    with pytest.raises(TypeError, match="check_timing"):
        icikt.ici_kendalltau(data, check_timing=1)


def test_sampled_comparisons_match_full_run() -> None:
    """Remap the sampled columns without changing the selected statistics."""
    data = np.random.default_rng(37).integers(-2, 6, size=(90, 37))
    data[0] = np.arange(37) + 10
    data.flags.writeable = False
    selection = [3, 11, 29]
    options = {
        "include_only": selection,
        "global_na": [-1],
        "perspective": "local",
    }
    full = icikt.ici_kendalltau(data, **options)
    selected = _selection.select_pairs(37, selection, include_diagonal=False)
    sample = selected.sample(5)
    np.testing.assert_array_equal(sample, selected.sample(5))
    assert len(set(zip(*sample, strict=True))) == 5
    assert full.compared[tuple(sample)].all()
    expected = np.column_stack(
        [
            field[tuple(sample)]
            for field in (
                full.raw,
                full.pvalue,
                full.tau_max,
                full.completeness,
            )
        ]
    )
    batch = _kendall.ici_batch

    def compare(pairs, **kwargs: object):
        actual = batch(pairs, **kwargs)
        np.testing.assert_array_equal(actual, expected)
        return actual

    with mock.patch.object(_kendall, "ici_batch", side_effect=compare) as run:
        timing = icikt.ici_kendalltau(data, check_timing=True, **options)
    run.assert_called_once()
    assert timing.total_pairs == selected.count
