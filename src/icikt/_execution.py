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

from collections.abc import Callable, Iterator
import contextlib
import dataclasses
import functools
import multiprocessing
from multiprocessing import shared_memory
import os
from typing import Any, Generic, Literal, TypeAlias, TypeVar

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults

_Real: TypeAlias = np.integer[Any] | np.floating[Any]
_Result = TypeVar("_Result")
_Comparison: TypeAlias = Callable[[NDArray[_Real], NDArray[_Real]], _Result]
_Batch: TypeAlias = Callable[[NDArray[np.intp]], list[_Result]]
_Indexed: TypeAlias = Callable[[int, int], _Result]
_Prepare: TypeAlias = Callable[[NDArray[_Real], int | None], _Indexed[_Result]]


@dataclasses.dataclass
class _WorkerInput(Generic[_Result]):
    """One pool worker's configuration and lazily attached input."""

    name: str
    shape: tuple[int, ...]
    dtype: np.dtype[_Real]
    prepare: _Prepare[_Result] | None = None

    @functools.cached_property
    def segment(self) -> shared_memory.SharedMemory:
        """Keep the attachment alive for the lifetime of the column views."""
        return shared_memory.SharedMemory(name=self.name)

    @functools.cached_property
    def data(self) -> NDArray[_Real]:
        """Attach on the first task so errors reach the calling process."""
        values = np.ndarray(
            self.shape, dtype=self.dtype, buffer=self.segment.buf
        )
        values.flags.writeable = False
        return values

    @functools.cached_property
    def indexed(self) -> _Indexed[_Result] | None:
        """Reuse the comparison function across tasks and batches."""
        if self.prepare is None:
            return None
        return self.prepare(self.data, _defaults.WORKER_RANK_BYTES)


_worker_input = functools.lru_cache(maxsize=1)(_WorkerInput)


def _configure_worker(
    name: str,
    shape: tuple[int, ...],
    dtype: np.dtype[_Real],
    prepare: _Prepare[_Result] | None,
) -> None:
    """Transfer selection metadata once per worker, before the first task."""
    _worker_input(name, shape, dtype).prepare = prepare


def _compare_pair(
    indices: NDArray[np.integer[Any]],
    *,
    compare: _Comparison[_Result],
    name: str,
    shape: tuple[int, ...],
    dtype: np.dtype[_Real],
) -> _Result:
    """Compare by index when possible, otherwise supply private copies."""
    worker = _worker_input(name, shape, dtype)
    if worker.indexed is None:
        return compare(*worker.data[:, indices].T)
    return worker.indexed(*indices)


@contextlib.contextmanager
def pair_mapper(
    data: NDArray[_Real],
    count: int,
    *,
    compare: _Comparison[_Result],
    workers: int | Literal["all"],
    chunk_size: int | Literal["auto"],
    prepare: _Prepare[_Result] | None = None,
) -> Iterator[_Batch[_Result]]:
    """Map successive batches in order using one pool or the calling process.

    Size the pool and its chunks for the largest batch. Each row of a
    batch holds one pair of column indices. A single chunk runs locally.
    An optional factory prepares an indexed comparison once per process.
    It receives the input and a cache budget in bytes for each worker,
    or None for serial execution. Without a factory each comparison
    receives private copies of both columns.

    The parent owns the shared copy until all workers exit. An exception
    during comparison or result assembly terminates the pool before the
    segment is released.
    """
    if data.dtype.hasobject:
        raise TypeError("Cannot share a matrix containing Python objects")
    size = min(count, _defaults.PAIR_BATCH_SIZE)
    processes = (os.cpu_count() or 1) if workers == "all" else workers
    if chunk_size == "auto":
        tasks = _defaults.TASKS_PER_WORKER * processes
        chunk_size = max(1, 1 + (size - 1) // tasks)
    processes = min(processes, 1 + (size - 1) // chunk_size)
    if processes <= 1:
        values = np.asarray(data)
        indexed = prepare(values, None) if prepare is not None else None

        def local(pairs: NDArray[np.intp]) -> list[_Result]:
            if indexed is not None:
                return [indexed(i, j) for i, j in pairs]
            return [compare(*values[:, indices].T) for indices in pairs]

        yield local
        return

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

        with multiprocessing.get_context("spawn").Pool(
            processes,
            initializer=_configure_worker,
            initargs=(segment.name, data.shape, data.dtype, prepare),
        ) as pool:
            yield functools.partial(
                pool.map, compute_pair, chunksize=chunk_size
            )
            pool.close()
            pool.join()
