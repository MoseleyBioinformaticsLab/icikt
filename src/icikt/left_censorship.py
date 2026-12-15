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
from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import Any, Literal, Protocol, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy import stats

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


def leftCensorTest(
    dataArray: NDArray[np.floating[Any]],
    globalNA: Iterable[float] = [float("nan"), float("inf"), 0],
    sampleClasses: NDArray[np.generic] | None = None,
) -> tuple[_BinomialResult, list[_ClassCounts]]:
    """Does a binomial test to check if the most likely cause of missing values is due to values being below the limit
     of detection, or coming from a  left-censored distribution.

    :param dataArray: Numeric data to perform test on.
    :param globalNA: Optional list of values to be considered "missing". Default is NaN, Inf, and 0.
    :param sampleClasses: Which samples are in which class.
    :return: Binomial result and a list of (trials, successes, class) tuples.
    """
    classes = sampleClasses
    if classes is None:
        classes = np.full(shape=dataArray.shape[1], fill_value="A")

    class_indices = {
        cls: np.where(classes == cls)[0] for cls in set(classes.flat)
    }

    missing_mask = utility.setupMissingMatrix(dataArray, globalNA)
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

        sample_medians = calcMatrixMedians(class_data)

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


def calcMatrixMedians(
    inMatrix: NDArray[np.integer[Any] | np.floating[Any]],
    use: Literal["row", "col"] = "col",
) -> NDArray[np.floating[Any]]:
    """Calculate the median value of each row/col in inMatrix

    :param inMatrix: Input array of values.
    :param use: 'row' or 'col'. Default is 'col'.
    :return: Array of median values.
    """
    matrix = inMatrix.T if use == "row" else inMatrix
    return np.nanmedian(matrix, axis=0)


# def addUniformNoise(val, nRep, sd, useZero=False):
#     nVal = len(val)
#     outSD = np.random.normal(0, sd, size=(nRep, nVal))
#     if not useZero:
#         tempVal = np.tile(val, (nRep, 1)).T
#         outVal = tempVal + outSD
#     else:
#         outVal = outSD
#
#     return outVal
