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
"""Test for evidence of left censoring in incomplete features."""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any, Literal, Protocol, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from icikt import _defaults
from icikt import _validation
from icikt import utility


class _BinomialResult(Protocol):
    """Public attributes of SciPy's binomial test result."""

    k: int
    n: int
    alternative: str
    statistic: float
    pvalue: float

    def proportion_ci(
        self, confidence_level: float = 0.95, method: str = "exact"
    ) -> tuple[float, float]:
        """Return the confidence bounds for the proportion of successes."""
        ...


_Count: TypeAlias = int | np.intp
_ClassCounts: TypeAlias = tuple[_Count, _Count, Hashable]


def leftCensorTest(  # noqa: N802
    dataArray: NDArray[np.floating[Any]],  # noqa: N803
    globalNA: _validation.Markers = _defaults.MISSING_MARKERS,  # noqa: N803
    sampleClasses: NDArray[np.generic] | None = None,  # noqa: N803
) -> tuple[_BinomialResult, list[_ClassCounts]]:
    """Test whether incomplete features tend to have low observed values.

    Within each class, select features with at least one missing value.
    Each observed value in those features counts as a trial. A success is
    a value strictly below its sample's median across all observed features.
    The one-sided binomial test pools trials across classes and tests
    whether the probability of success exceeds 0.5.

    Args:
        dataArray: Floating-point matrix with features in rows and samples
            in columns. The function replaces missing markers with NaN
            in place. Pass a copy to preserve the original values.
        globalNA: Iterable of integer or floating-point markers. Defaults
            to NaN, both signs of infinity, and zero. An empty iterable
            disables replacement. Existing NaNs are always missing.
        sampleClasses: One class label per sample. By default all samples
            belong to class ``"A"``.

    Returns:
        The SciPy binomial test result and a list of
        ``(trials, successes, class_label)`` tuples in unspecified order.

    Raises:
        TypeError: If the input is not a floating-point NumPy array or
            ``globalNA`` is not an iterable of numeric scalars.
        ValueError: If the input is not two-dimensional or a marker array
            is not one-dimensional.

    Warning:
        When labels are supplied, the first label applies to the last
        column and each subsequent label applies to the preceding column.
        This shift can affect the counts and the pooled p-value.
    """
    _validation.validate_matrix(dataArray, floating_only=True)
    classes = sampleClasses
    if classes is None:
        classes = np.full(shape=dataArray.shape[1], fill_value="A")

    class_indices = {
        cls: np.where(classes == cls)[0] for cls in set(classes.flat)
    }

    missing_mask = utility.missing_value_mask(dataArray, globalNA)
    data = dataArray
    data[missing_mask] = float("nan")

    class_counts: list[_ClassCounts] = []
    for class_label, sample_indices in class_indices.items():
        class_data = data[:, sample_indices - 1]
        missing_counts = np.sum(np.isnan(class_data), axis=1)

        if np.sum(missing_counts) == 0:
            class_counts.append((0, 0, class_label))
            continue

        incomplete_rows = class_data[missing_counts > 0, :]

        sample_medians = calculate_matrix_medians(class_data)

        median_matrix = np.tile(sample_medians, (incomplete_rows.shape[0], 1))
        below_median = incomplete_rows < median_matrix

        trials = np.prod(np.shape(below_median)) - np.sum(
            np.isnan(incomplete_rows)
        )
        successes = np.nansum(below_median)
        class_counts.append((trials, successes, class_label))

    total_trials = int(sum(count[0] for count in class_counts))
    total_successes = int(sum(count[1] for count in class_counts))
    binomial_result = stats.binomtest(
        total_successes, total_trials, p=0.5, alternative="greater"
    )

    return binomial_result, class_counts


def calculate_matrix_medians(
    data: NDArray[np.integer[Any] | np.floating[Any]],
    use: Literal["row", "col"] = "col",
) -> NDArray[np.floating[Any]]:
    """Calculate sample or feature medians, ignoring NaNs.

    Args:
        data: Matrix with features in rows and samples in columns.
        use: Select ``"col"`` for sample medians or ``"row"`` for feature
            medians.

    Returns:
        A vector with one median per selected column or row. An all-NaN
        column or row has a NaN median.
    """
    matrix = data.T if use == "row" else data
    return np.nanmedian(matrix, axis=0)
