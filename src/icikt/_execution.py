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
"""Run ordered column comparisons locally or in a shared-memory pool."""

from __future__ import annotations

from collections.abc import Callable
import contextlib
import functools
import multiprocessing
from multiprocessing import shared_memory
import os
from typing import Any, Literal, TypeAlias, TypeVar

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults

_Real: TypeAlias = np.integer[Any] | np.floating[Any]
_Result = TypeVar("_Result")
_Comparison: TypeAlias = Callable[[NDArray[_Real], NDArray[_Real]], _Result]


@functools.lru_cache(maxsize=1)
def _worker_segment(name: str) -> shared_memory.SharedMemory:
    """Keep one attachment open for the lifetime of a spawned pool worker."""
    return shared_memory.SharedMemory(name=name)


def _compare_pair(
    indices: NDArray[np.integer[Any]],
    *,
    compare: _Comparison[_Result],
    name: str,
    shape: tuple[int, ...],
    dtype: np.dtype[_Real],
) -> _Result:
    """Run the comparison on private copies of the selected columns."""
    segment = _worker_segment(name)
    data = np.ndarray(shape, dtype=dtype, buffer=segment.buf)
    x, y = data[:, indices].T
    return compare(x, y)


def map_pairs(
    data: NDArray[_Real],
    pairs: NDArray[np.integer[Any]],
    *,
    compare: _Comparison[_Result],
    workers: int | Literal["all"],
    chunk_size: int | Literal["auto"],
) -> list[_Result]:
    """Return one result per row of column indices, in the supplied order.

    Each comparison gets private copies of the two columns. Run locally
    when one worker or one chunk suffices. Otherwise the comparison must
    be picklable by spawned workers. The parent owns the shared copy of
    the matrix until all workers exit or the pool terminates on failure.
    Sending a task costs about 0.2 ms, so ``"auto"`` splits the pairs
    into about 64 tasks per worker. Each task then amortizes the transfer,
    while the last tasks still finish close together.
    """
    if data.dtype.hasobject:
        raise TypeError("Cannot share a matrix containing Python objects")
    if not len(pairs):
        return []

    processes = (os.cpu_count() or 1) if workers == "all" else workers
    if chunk_size == "auto":
        tasks = _defaults.TASKS_PER_WORKER * processes
        chunk_size = 1 + (len(pairs) - 1) // tasks
    processes = min(processes, 1 + (len(pairs) - 1) // chunk_size)
    if processes == 1:
        values = np.asarray(data)
        return [compare(*values[:, indices].T) for indices in pairs]

    with contextlib.ExitStack() as resources:
        segment = shared_memory.SharedMemory(
            create=True, size=max(data.nbytes, 1)
        )
        resources.callback(segment.unlink)
        resources.callback(segment.close)
        np.copyto(
            np.ndarray(data.shape, dtype=data.dtype, buffer=segment.buf), data
        )

        compute_pair = functools.partial(
            _compare_pair,
            compare=compare,
            name=segment.name,
            shape=data.shape,
            dtype=data.dtype,
        )

        with multiprocessing.get_context("spawn").Pool(processes) as pool:
            results = pool.map(compute_pair, pairs, chunksize=chunk_size)
            pool.close()
            pool.join()
            return results
