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
"""Select the pairs of sample columns to compare."""

from __future__ import annotations

from collections.abc import Sequence
import itertools
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from icikt import _validation

Indices: TypeAlias = Sequence[int] | NDArray[np.integer[Any]]
ColumnSelection: TypeAlias = (
    int | float | np.integer[Any] | np.floating[Any] | tuple[Indices, Indices]
)


def column_pairs(
    size: int, selection: ColumnSelection | None, *, include_diagonal: bool
) -> NDArray[np.integer[Any]]:
    """Return two rows of sample indices with one comparison per column."""
    if isinstance(selection, tuple):
        message = (
            "include_only must contain two one-dimensional index sequences "
            "of equal length"
        )
        try:
            first, second = map(np.asarray, selection)
        except ValueError as exc:
            raise ValueError(message) from exc
        if first.ndim != 1 or first.shape != second.shape:
            raise ValueError(message)
        for indices in (first, second):
            if indices.size and not np.issubdtype(indices.dtype, np.integer):
                raise TypeError("include_only requires integer column indices")
            if np.any(indices >= size) or np.any(indices < -size):
                raise IndexError(
                    f"include_only index out of bounds for {size} columns"
                )
        return np.array((first, second), dtype=np.intp)

    if selection is not None:
        column = _validation.column_index(selection, size)
        pairs = np.full(
            (2, size if include_diagonal else size - 1), column, dtype=np.intp
        )
        pairs[0, :column] = np.arange(column)
        pairs[1, column : size - 1] = np.arange(column + 1, size)
        return pairs

    pairs = np.empty((2, size * (size - 1) // 2), dtype=np.intp)
    for index, pair in enumerate(itertools.combinations(range(size), 2)):
        pairs[:, index] = pair

    if include_diagonal:
        diagonal = np.tile(np.arange(size), (2, 1))
        pairs = np.concatenate((pairs, diagonal), axis=1)

    return pairs
