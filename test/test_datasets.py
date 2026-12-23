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
"""Check the installed example matrices and their labels."""

import numpy as np
import pytest

import icikt


def test_missing_dataset() -> None:
    example = icikt.load_example("missing_dataset")
    assert example.data.shape == (1000, 20)
    assert np.count_nonzero(np.isnan(example.data)) == 100
    assert example.index == tuple(range(1000))
    assert example.columns == tuple(f"V{i}" for i in range(1, 21))
    np.testing.assert_array_equal(example.sample_classes, ["A"] * 20)


def test_yeast_labels() -> None:
    yeast = icikt.load_example("yeast_missing")
    assert yeast.data.shape == (6887, 96)
    assert np.count_nonzero(yeast.data == 0) == 27864
    assert len(set(yeast.index)) == 6887
    assert yeast.index[0] == "15S_rRNA"
    assert yeast.index[-1] == "tY(GUA)O"
    assert yeast.columns == tuple(
        f"{label}.{i:02d}" for label in ("Snf2", "WT") for i in range(1, 49)
    )
    np.testing.assert_array_equal(
        yeast.sample_classes, np.repeat(["snf2", "wt"], 48)
    )


@pytest.mark.parametrize("name", ["missing_dataset", "yeast_missing"])
def test_independent_examples(name, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    first = icikt.load_example(name)
    assert isinstance(first, icikt.ExampleDataset)
    assert first.to_numpy() is first.data
    first.data[0, 0] = -1
    first.sample_classes[0] = "X"
    second = icikt.load_example(name)
    assert second.data[0, 0] > 0
    assert second.sample_classes[0] != "X"


def test_unknown_example() -> None:
    with pytest.raises(ValueError, match=r"missing_dataset.*yeast_missing"):
        icikt.load_example("unknown")
