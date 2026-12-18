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
"""Ordinary correlations with complete-case or pairwise deletion."""

from __future__ import annotations

from time import perf_counter
from typing import Any, Literal, overload, TypeAlias, TypeVar

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _kendall
from icikt import _missing
from icikt import _results
from icikt import _selection
from icikt import _validation

_Array: TypeAlias = NDArray[np.integer[Any] | np.floating[Any]]
_Vector: TypeAlias = _Array | _validation.LabeledVector
_Boolean: TypeAlias = bool | np.bool_
_DType = TypeVar("_DType", bound=np.generic)


def _missing_policy(use: str) -> str:
    """Resolve a full policy name or an unambiguous prefix as in R."""
    policies = (
        "everything",
        "all.obs",
        "complete.obs",
        "pairwise.complete.obs",
    )
    if isinstance(use, str):
        matches = [name for name in policies if name.startswith(use)]
        if len(matches) == 1:
            return matches[0]
    raise ValueError(f"Invalid use {use!r}. Choose from {', '.join(policies)}.")


@overload
def kt_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = ...,
    *,
    use: str = ...,
    alternative: _validation.Alternative = ...,
    continuity: _Boolean = ...,
    return_matrix: Literal[True] = ...,
) -> _results.KendallTauResult: ...


@overload
def kt_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = ...,
    *,
    use: str = ...,
    alternative: _validation.Alternative = ...,
    continuity: _Boolean = ...,
    return_matrix: Literal[False],
) -> _results.KendallTauTable: ...


@overload
def kt_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = ...,
    *,
    use: str = ...,
    alternative: _validation.Alternative = ...,
    continuity: _Boolean = ...,
    return_matrix: _Boolean,
) -> _results.KendallTauResult | _results.KendallTauTable: ...


def kt_fast(
    x: _Vector | _validation.LabeledMatrix,
    y: _Vector | None = None,
    *,
    use: str = _defaults.USE,
    alternative: _validation.Alternative = _defaults.ALTERNATIVE,
    continuity: _Boolean = _defaults.CONTINUITY,
    return_matrix: _Boolean = _defaults.RETURN_MATRIX,
) -> _results.KendallTauResult | _results.KendallTauTable:
    """Calculate ordinary Kendall's tau-b for two vectors or a sample matrix.

    Only NaN counts as missing. Zero and both infinities retain their
    ranks. The p-value uses a normal approximation with a tie correction.
    All comparisons run in the calling process.

    Args:
        x: Numeric NumPy array or labeled table with features in rows and
            samples in columns. With ``y``, pass a one-dimensional array
            or labeled vector instead.
        y: Second vector of the same length. When both vectors are labeled,
            their feature labels must match in order. Two vectors give
            samples 0 and 1, including both self-comparisons.
        use: Missing-value policy. As in R's ``kt_fast()``, ``"everything"``
            and ``"all.obs"`` give NaN for all statistics if any input is
            missing. ``"complete.obs"`` drops rows missing in any sample.
            ``"pairwise.complete.obs"`` drops rows separately for each
            pair, using only its two samples. Unique prefixes also work.
        alternative: ``"two-sided"``, ``"less"`` for negative correlation,
            or ``"greater"`` for positive correlation.
        continuity: Move the score one unit toward zero for the p-value.
        return_matrix: Return square matrices by default. Pass False for
            one row per unordered pair, with self-comparisons last.

    Returns:
        A :class:`KendallTauResult` or :class:`KendallTauTable` with tau,
        p-values, observation counts, sample identifiers and elapsed time.

    Raises:
        TypeError: If data are nonnumeric or unsupported, or a boolean
            option is not a boolean.
        ValueError: If a policy or alternative is invalid, input dimensions
            or vector labels disagree, or a table repeats a sample label.
    """
    policy = _missing_policy(use)
    continuity = _validation.inference_options(
        "asymptotic", alternative, continuity
    )
    return_matrix = _validation.boolean_option(
        return_matrix, name="return_matrix"
    )
    if y is None:
        if not isinstance(x, (np.ndarray, _validation.LabeledMatrix)):
            raise TypeError("Provide a sample matrix or two vectors")
        data, labels = _validation.sample_matrix(x)
        values = _missing.as_float64(data)
        samples = (
            labels if labels is not None else tuple(range(values.shape[1]))
        )
    else:
        if not isinstance(x, (np.ndarray, _validation.LabeledVector)):
            raise TypeError("Provide two vectors when y is given")
        left, right = _validation.sample_vectors(x, y)
        values = np.column_stack(
            (_missing.as_float64(left), _missing.as_float64(right))
        )
        samples = (0, 1)

    missing = np.isnan(values)
    has_missing = missing.any()
    pairwise = policy == "pairwise.complete.obs" and has_missing
    if has_missing and not pairwise:
        values = (
            values[~missing.any(axis=1)]
            if policy == "complete.obs"
            else values[:0]
        )

    size = len(samples)
    first, second = _selection.column_pairs(size, None, include_diagonal=True)
    tau = np.full(first.size, np.nan)
    pvalue = np.full(first.size, np.nan)
    counts = np.zeros(first.size, dtype=np.intp)
    run_time = 0.0
    if values.size:
        start = perf_counter()
        for index, (i, j) in enumerate(zip(first, second, strict=True)):
            a, b = values[:, i], values[:, j]
            if pairwise:
                keep = ~(missing[:, i] | missing[:, j])
                a, b = a[keep], b[keep]
            counts[index] = a.size
            (tau[index], pvalue[index], _, _), _ = _kendall.tau_b(
                a,
                b,
                perspective="global",
                method="asymptotic",
                alternative=alternative,
                continuity=continuity,
                diagnostics=False,
            )
        run_time = perf_counter() - start

    if not return_matrix:
        return _results.KendallTauTable(
            samples=samples,
            s1=tuple(samples[i] for i in first),
            s2=tuple(samples[i] for i in second),
            tau=tau,
            pvalue=pvalue,
            n_values=counts,
            run_time=run_time,
        )

    def symmetric(column: NDArray[_DType]) -> NDArray[_DType]:
        matrix = np.empty((size, size), dtype=column.dtype)
        matrix[first, second] = matrix[second, first] = column
        return matrix

    return _results.KendallTauResult(
        samples=samples,
        tau=symmetric(tau),
        pvalue=symmetric(pvalue),
        n_values=symmetric(counts),
        run_time=run_time,
    )
