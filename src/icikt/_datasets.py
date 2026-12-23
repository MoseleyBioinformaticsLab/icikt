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
"""Load the example matrices distributed with icikt.

``load_example()`` reads the ``missing_dataset`` and ``yeast_missing`` data of
the R package ICIKendallTau from files installed with icikt, without a download.
It returns an :class:`~icikt.ExampleDataset`, which labels the features, samples
and sample classes. The analysis functions accept it like a data frame, so the
examples do not require pandas.
"""

from __future__ import annotations

import csv
import dataclasses
import importlib.resources
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from icikt import _validation

_Example: TypeAlias = Literal["missing_dataset", "yeast_missing"]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ExampleDataset:
    """Labeled table returned by :func:`load_example`.

    Pass the table directly to functions that accept a data matrix.
    Class labels are used only when you pass them explicitly. For
    example, ``rank_order_data(example, sample_classes=example.sample_classes)``
    orders each class separately. With the same arguments,
    :func:`test_left_censorship` counts trials within each class and
    reports one pooled p-value.

    Attributes:
        data: Floating-point observations with features in rows and
            samples in columns.
        index: Feature identifiers in row order.
        columns: Sample labels in column order.
        sample_classes (numpy.ndarray): One string class label per column.
    """

    data: NDArray[np.float64]
    index: tuple[int | str, ...]
    columns: tuple[str, ...]
    sample_classes: NDArray[np.str_]

    def to_numpy(self) -> NDArray[np.float64]:
        """Return the underlying matrix without copying it.

        Returns:
            The ``data`` array, with features in rows and samples in columns.
        """
        return self.data


def load_example(name: _Example) -> ExampleDataset:
    """Load a fresh copy of an ICIKendallTau example without a download.

    Args:
        name: ``"missing_dataset"`` for 1,000 features and 20 samples in
            class ``"A"``, with NaN for missing entries. Row numbers start
            at zero. Use ``"yeast_missing"`` for 6,887 genes and 96 samples,
            with zeros marking missing entries. The first 48 samples are
            ``"snf2"`` and the last 48 are ``"wt"``. The zeros remain in the
            matrix. Functions that recognize only NaN as missing treat
            them as observations.

    Returns:
        A labeled matrix with the sample classes used in the examples.

    Raises:
        ValueError: If the example name is unknown.
    """
    _validation.validate_choice(name, _Example, name="name")
    directory = importlib.resources.files("icikt").joinpath("data")
    if name == "missing_dataset":
        with directory.joinpath("missing_dataset.csv").open(
            "r", encoding="utf-8"
        ) as stream:
            columns = tuple(next(csv.reader(stream)))
            data = np.genfromtxt(stream, delimiter=",")
        return ExampleDataset(
            data=data,
            index=tuple(range(data.shape[0])),
            columns=columns,
            sample_classes=np.full(len(columns), "A"),
        )

    with (
        directory.joinpath("yeast_missing.npz").open("rb") as stream,
        np.load(stream, allow_pickle=False) as yeast,
    ):
        return ExampleDataset(
            data=yeast["data"],
            index=tuple(yeast["index"].tolist()),
            columns=tuple(yeast["columns"].tolist()),
            sample_classes=yeast["sample_classes"],
        )
