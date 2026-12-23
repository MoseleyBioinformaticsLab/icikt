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
"""Rank features within samples and order each sample class.

``rank_order_data()`` sorts features by their median rank and samples by their
fraction of missing values. Plotting the result can show whether missing values
concentrate among low-ranked features, as left censoring predicts. The
``_moments`` extension ranks each sample and ``_masking`` takes the medians.
"""

from __future__ import annotations

from collections.abc import Hashable

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _masking
from icikt import _missing
from icikt import _moments
from icikt import _results
from icikt import _validation


def _rank_features(
    values: _validation.RealArray, missing: NDArray[np.bool_]
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """Return median ranks per feature and missing counts per sample.

    Args:
        values: Matrix of one class with features in rows and samples in
            columns.
        missing: Boolean mask of the same shape, including every NaN.

    Returns:
        The median rank of each feature and the number of missing values in each
        sample.
    """
    if not values.size:
        return np.empty(0), np.zeros(values.shape[1], dtype=np.intp)
    if values.dtype.type is np.float16:
        values = values.astype(np.float32)
    elif not values.dtype.isnative or not values.flags.aligned:
        values = values.astype(values.dtype.newbyteorder("="))
    ranks, counts = _moments.column_ranks(values, missing)
    return _masking.column_medians(ranks.T), counts


def rank_order_data(
    data_matrix: _validation.RealArray | _validation.LabeledMatrix,
    *,
    global_na: _validation.Markers = _defaults.MISSING_MARKERS,
    sample_classes: NDArray[np.generic] | None = None,
) -> dict[Hashable, _results.RankOrderResult]:
    """Order features by median rank and samples by missing fraction.

    Within each class, drop features missing from every sample. In each
    sample, assign missing entries consecutive ranks starting at one in
    input row order. Then rank observed values in ascending order,
    assigning tied observations their average rank.

    Sort rows by decreasing median rank across all samples in the class,
    including ranks assigned to missing entries. Sort columns by decreasing
    fraction of retained features missing in each sample. Both sorts
    preserve input order for ties.

    Args:
        data_matrix: Two-dimensional integer or floating-point NumPy array
            or table with unique column labels. Rows are features and
            columns are samples. The input is unchanged.
        global_na: Missing markers, by default NaN, both signs of infinity,
            and zero. Either infinity marks both signs. NaNs are always
            missing, even with an empty iterable.
        sample_classes: One-dimensional NumPy array of nonmissing,
            hashable labels in column order. By default all samples
            belong to class ``"A"``.

    Returns:
        A dictionary of :class:`RankOrderResult` objects keyed by class
        in order of first appearance. A class with no observed values
        retains its columns and has zero rows.

    Raises:
        TypeError: If data, markers or sample classes have unsupported types.
        ValueError: If shapes are invalid, column labels repeat or a sample
            class is missing.
    """
    values, labels = _validation.sample_matrix(data_matrix)
    groups = _validation.sample_groups(sample_classes, values.shape[1])
    missing = _missing.missing_value_mask(values, global_na, include_nan=True)
    features = (
        tuple(data_matrix.index)
        if isinstance(data_matrix, _validation.LabeledVector)
        else range(values.shape[0])
    )
    samples = labels if labels is not None else range(values.shape[1])

    results = {}
    for label, columns in groups.items():
        mask = missing[:, columns]
        rows = np.flatnonzero(~mask.all(axis=1))
        mask = mask[rows]
        original = values[np.ix_(rows, columns)]
        median_rank, counts = _rank_features(original, mask)
        row_order = np.argsort(-median_rank, kind="stable")
        column_order = np.argsort(-counts, kind="stable")
        if counts.any():
            if original.dtype.kind in "iu":
                original = original.astype(np.float64)
            original[mask] = np.nan
        results[label] = _results.RankOrderResult(
            features=tuple(features[i] for i in rows),
            samples=tuple(samples[i] for i in columns),
            original=original,
            ordered=original[np.ix_(row_order, column_order)],
            n_na=mask.sum(axis=1),
            median_rank=median_rank,
            row_order=row_order,
            column_order=column_order,
        )
    return results
