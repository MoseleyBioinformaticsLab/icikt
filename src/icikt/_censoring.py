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
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from icikt import _defaults
from icikt import _missing
from icikt import _results
from icikt import _validation


def test_left_censorship(
    data_matrix: NDArray[np.floating[Any]] | _validation.LabeledMatrix,
    *,
    global_na: _validation.Markers = _defaults.MISSING_MARKERS,  # noqa: PT028
    sample_classes: NDArray[np.generic] | None = None,  # noqa: PT028
) -> _results.LeftCensorshipResult:
    """Test whether incomplete features tend to have low observed values.

    Within each class, select features with at least one missing value.
    Each observed value in those features counts as a trial. A success is
    a value strictly below its sample's median across all observed values
    of the sample. A sample without observed values has no median and no
    trials. The one-sided binomial test pools trials across classes and
    tests whether the probability of success exceeds 0.5. Without trials
    the p-value is NaN. In that case R returns NULL if nothing is missing
    and fails otherwise.

    Despite its name, pytest does not collect this function as a test when
    it is imported into a test module.

    Args:
        data_matrix: Floating-point values with one feature per row and
            one sample per column, as a NumPy array or a table with
            ``columns`` and ``to_numpy()`` such as a pandas DataFrame. A
            table's column labels must be unique. The input is unchanged.
        global_na: Iterable of integer or floating-point markers. Defaults
            to NaN, both signs of infinity, and zero. An empty iterable
            disables replacement. Existing NaNs are always missing.
        sample_classes: One-dimensional NumPy array of nonmissing,
            hashable class labels in column order. By default all
            samples belong to class ``"A"``.

    Returns:
        The pooled counts and p-value with the counts of each class.

    Raises:
        TypeError: If the input does not hold floating-point values,
            ``global_na`` is not an iterable of numeric scalars, or
            ``sample_classes`` is not a NumPy array of hashable labels.
        ValueError: If the input is not two-dimensional, a table repeats
            a sample label, a marker array is not one-dimensional, or
            ``sample_classes`` does not
            provide one nonmissing label per column.
    """
    values, _ = _validation.sample_matrix(data_matrix, floating_only=True)
    class_indices = _validation.sample_groups(sample_classes, values.shape[1])
    missing = _missing.missing_value_mask(values, global_na) | np.isnan(values)

    class_counts: dict[Hashable, tuple[int, int]] = {}
    for class_label, sample_indices in class_indices.items():
        class_values = values[:, sample_indices]
        class_missing = missing[:, sample_indices]
        incomplete = class_missing.any(axis=1)
        observed = ~class_missing[incomplete]
        below = class_values[incomplete] < _sample_medians(
            class_values, class_missing
        )
        class_counts[class_label] = (
            int(np.count_nonzero(observed)),
            int(np.count_nonzero(observed & below)),
        )

    trials = sum(count for count, _ in class_counts.values())
    successes = sum(count for _, count in class_counts.values())
    return _results.LeftCensorshipResult(
        trials=trials,
        successes=successes,
        pvalue=(
            float(stats.binom.sf(successes - 1, trials, 0.5))
            if trials
            else math.nan
        ),
        class_counts=class_counts,
    )


test_left_censorship.__test__ = False


def _sample_medians(
    values: NDArray[np.floating[Any]], missing: NDArray[np.bool_]
) -> NDArray[np.floating[Any]]:
    """Return each sample's median of observed values, or NaN if it has none.

    Samples without observed values are skipped to avoid NumPy's all-NaN
    warning.
    """
    medians = np.full(values.shape[1], np.nan)
    observed = ~missing.all(axis=0)
    if observed.any():
        medians[observed] = np.nanmedian(
            np.where(missing[:, observed], np.nan, values[:, observed]), axis=0
        )
    return medians
