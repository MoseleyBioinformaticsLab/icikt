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
"""Calculate matrix medians and test for evidence of left censoring.

If values are missing because they fall below a detection limit, features with
missing values should also have low observed values. ``test_left_censorship()``
checks this with a one-sided binomial test, pooled over sample classes.
``calculate_matrix_medians()`` gives the medians of columns or rows by
themselves.

The Cython modules ``_masking`` and ``_binomial`` compute the medians, counts
and p-value. The functions here validate the input, split it into classes and
build the :class:`~icikt.LeftCensorshipResult`.
"""

from __future__ import annotations

import math
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _missing
from icikt import _results
from icikt import _validation
import icikt._masking

try:
    import icikt._binomial as _extension
except ImportError as exc:
    msg = (
        "Could not load the icikt._binomial extension. Reinstall icikt "
        "or rebuild it from the project root with 'python -m pip install -e .'."
    )
    raise ImportError(msg) from exc

_MedianUse: TypeAlias = Literal["col", "row"]


def calculate_matrix_medians(
    data_matrix: _validation.RealArray | _validation.LabeledMatrix,
    *,
    use: _MedianUse = _defaults.MEDIAN_USE,
    na_rm: _validation.Boolean = _defaults.NA_RM,
) -> NDArray[np.floating[Any]]:
    """Calculate the median of each column or row in input order.

    Only NaN counts as missing. Zeros and infinities are observations.
    The input is unchanged.

    Args:
        data_matrix: Two-dimensional integer or floating-point NumPy array
            or a numeric table with unique column labels.
        use: ``"col"`` for one median per column or ``"row"`` for one per row.
        na_rm: If True, omit NaNs before taking each median. By default,
            any NaN makes the median of its column or row NaN.

    Returns:
        One value per sample (``"col"``) or feature (``"row"``) in a
        one-dimensional array of at least float64 precision. For an even
        count, the median is the mean of the two middle values. A median
        is NaN when no values remain or those values are opposite
        infinities.

    Raises:
        TypeError: If the data are nonnumeric or ``na_rm`` is not a boolean.
        ValueError: If ``use`` is invalid, the input is not two-dimensional,
            or the table repeats a column label.
    """
    _validation.validate_choice(use, _MedianUse, name="use")
    na_rm = _validation.boolean_option(na_rm, name="na_rm")
    values, _ = _validation.sample_matrix(data_matrix)
    if use == "row":
        values = values.T
    return icikt._masking.column_medians(values, na_rm=na_rm)


def _class_counts(
    values: NDArray[np.floating[Any]],
    missing: NDArray[np.bool_],
    indices: list[int],
) -> tuple[int, int]:
    """Count trials and successes for one class in column order.

    Only rows with both missing and observed values can contribute.
    Compute each sample's median from all its observed values, including
    complete rows. Reuse contiguous columns when the class is a slice.

    Args:
        values: Matrix with features in rows and all samples in columns.
        missing: Boolean mask of the same shape. True marks a missing value,
            including every NaN.
        indices: Column positions of the samples in this class, in increasing
            order.

    Returns:
        The number of trials and the number of successes. Both are zero for a
        class with fewer than two samples or without a partly observed feature.
    """
    if len(indices) < 2:
        return 0, 0
    columns: slice | list[int] = indices
    if indices[-1] - indices[0] + 1 == len(indices):
        columns = slice(indices[0], indices[-1] + 1)
    mask = np.asfortranarray(missing[:, columns])
    eligible = mask.any(axis=1) & ~mask.all(axis=1)
    if not eligible.any():
        return 0, 0

    samples = np.require(
        values[:, columns],
        dtype=np.result_type(values.dtype, np.float32),
        requirements=["F", "A"],
    )
    medians = icikt._masking.column_medians(samples, mask, na_rm=True)
    return icikt._masking.censor_counts(samples, mask, eligible, medians)


def test_left_censorship(
    data_matrix: NDArray[np.floating[Any]] | _validation.LabeledMatrix,
    *,
    global_na: _validation.Markers = _defaults.MISSING_MARKERS,  # noqa: PT028
    sample_classes: NDArray[np.generic] | None = None,  # noqa: PT028
) -> _results.LeftCensorshipResult:
    """Test whether incomplete features tend to have low observed values.

    Within each class, a feature contributes trials only if some samples
    have an observed value and others have a missing value for that feature.
    Each observed value in such a row is one trial. A success is a value
    strictly below its sample's median. Compute that median using all
    observed values in the column, including those from complete rows.
    A class with only one sample contributes no trials.

    Pool the counts across classes for one exact binomial test of whether
    the success probability exceeds 0.5. Without trials the p-value is NaN.
    In that case R returns NULL if nothing is missing and fails otherwise.

    Despite its name, pytest does not collect this function as a test when it is
    imported into a test module.

    Args:
        data_matrix: Floating-point values with one feature per row and one
            sample per column, as a NumPy array or a table with ``columns`` and
            ``to_numpy()`` such as a pandas DataFrame. A table's column labels
            must be unique. The input is unchanged.
        global_na: Iterable of integer or floating-point markers. Defaults to
            NaN, both signs of infinity, and zero. Either infinity marks
            both signs. An empty iterable leaves only NaNs missing.
        sample_classes: One-dimensional NumPy array of nonmissing, hashable
            class labels in column order. By default all samples belong to class
            ``"A"``.

    Returns:
        A :class:`LeftCensorshipResult` with the pooled counts and p-value
        and the counts for each class.

    Raises:
        TypeError: If the input does not hold floating-point values,
            ``global_na`` is not an iterable of numeric scalars, or
            ``sample_classes`` is not a NumPy array of hashable labels.
        ValueError: If the input is not two-dimensional, a table repeats a
            sample label, a marker array is not one-dimensional, or
            ``sample_classes`` does not provide one nonmissing label per column.
    """
    values, _ = _validation.sample_matrix(data_matrix, floating_only=True)
    class_indices = _validation.sample_groups(sample_classes, values.shape[1])
    missing = _missing.missing_value_mask(values, global_na, include_nan=True)

    class_counts = {
        label: _class_counts(values, missing, indices)
        for label, indices in class_indices.items()
    }

    trials = sum(count for count, _ in class_counts.values())
    successes = sum(count for _, count in class_counts.values())
    return _results.LeftCensorshipResult(
        trials=trials,
        successes=successes,
        pvalue=_extension.upper_tail(successes, trials) if trials else math.nan,
        class_counts=class_counts,
    )


test_left_censorship.__test__ = False
