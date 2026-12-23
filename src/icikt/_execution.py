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
from concurrent import futures
from concurrent.futures.process import BrokenProcessPool
import contextlib
import dataclasses
import functools
import multiprocessing
from multiprocessing import shared_memory
import os
import sys
import threading
from typing import Any, Generic, Literal, TypeAlias, TypeVar

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults

_Real: TypeAlias = np.integer[Any] | np.floating[Any]
_Result = TypeVar("_Result")
_Comparison: TypeAlias = Callable[[NDArray[_Real], NDArray[_Real]], _Result]
_Batch: TypeAlias = Callable[[NDArray[np.intp]], list[_Result]]
_Prepare: TypeAlias = Callable[[NDArray[_Real], int | None], _Batch[_Result]]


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
    def batch(self) -> _Batch[_Result] | None:
        """Reuse the batch function and its rank cache across tasks."""
        if self.prepare is None:
            return None
        return self.prepare(self.data, _defaults.WORKER_RANK_BYTES)


_worker_input = functools.lru_cache(maxsize=1)(_WorkerInput)


def _exit_with_parent() -> None:
    """Exit once the process that owns the pool has ended.

    Idle workers would otherwise wait forever for tasks from a killed
    parent and keep the shared input allocated.
    """
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)


def _configure_worker(
    name: str,
    shape: tuple[int, ...],
    dtype: np.dtype[_Real],
    prepare: _Prepare[_Result] | None,
) -> None:
    """Prepare a new worker before its first task.

    Watch the parent process and transfer the selection metadata once.
    """
    threading.Thread(target=_exit_with_parent, daemon=True).start()
    _worker_input(name, shape, dtype).prepare = prepare


def _compare_chunk(
    payload: bytes,
    *,
    compare: _Comparison[_Result],
    name: str,
    shape: tuple[int, ...],
    dtype: np.dtype[_Real],
) -> list[_Result]:
    """Process a whole task using the worker's read-only attachment."""
    pairs = np.frombuffer(payload, dtype=np.intp).reshape(-1, 2)
    worker = _worker_input(name, shape, dtype)
    if worker.batch is not None:
        return worker.batch(pairs)
    return [compare(*worker.data[:, indices].T) for indices in pairs]


def pool_size(
    count: int,
    workers: int | Literal["all"],
    chunk_size: int | Literal["auto"],
) -> tuple[int, int]:
    """Resolve the worker and chunk limits for the largest selected batch."""
    size = min(count, _defaults.PAIR_BATCH_SIZE)
    processes = (os.cpu_count() or 1) if workers == "all" else workers
    if sys.platform == "win32":
        processes = min(processes, _defaults.WINDOWS_MAX_WORKERS)
    if chunk_size == "auto":
        tasks = _defaults.TASKS_PER_WORKER * processes
        chunk_size = max(1, 1 + (size - 1) // tasks)
    processes = min(processes, 1 + (size - 1) // chunk_size)
    return processes, chunk_size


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
    Each worker task carries the native index pairs as a single byte
    string to avoid pickling NumPy arrays for small chunks.
    An optional factory prepares a batch function once per process.
    It receives the input and a cache budget in bytes for each worker,
    or None for serial execution. Without a factory each comparison
    receives private copies of both columns.

    The parent cancels pending tasks and waits for running workers to
    exit before releasing the shared copy, including on interruption.
    """
    if data.dtype.hasobject:
        raise TypeError("Cannot share a matrix containing Python objects")
    processes, chunk_size = pool_size(count, workers, chunk_size)
    if processes <= 1:
        values = np.asarray(data)

        def local(pairs: NDArray[np.intp]) -> list[_Result]:
            return [compare(*values[:, indices].T) for indices in pairs]

        yield prepare(values, None) if prepare is not None else local
        return

    if getattr(sys.modules["__main__"], "__file__", None) == "<stdin>":
        raise RuntimeError(
            "Workers cannot import a script from standard input. "
            "Run it from a file or use workers=1."
        )

    with contextlib.ExitStack() as resources:
        segment = shared_memory.SharedMemory(
            create=True, size=max(data.nbytes, 1)
        )
        resources.callback(segment.unlink)
        resources.callback(segment.close)
        np.copyto(
            np.ndarray(data.shape, dtype=data.dtype, buffer=segment.buf), data
        )

        compute_chunk = functools.partial(
            _compare_chunk,
            compare=compare,
            name=segment.name,
            shape=data.shape,
            dtype=data.dtype,
        )

        pool = futures.ProcessPoolExecutor(
            max_workers=processes,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_configure_worker,
            initargs=(segment.name, data.shape, data.dtype, prepare),
        )
        resources.callback(pool.shutdown, wait=True, cancel_futures=True)

        def parallel(pairs: NDArray[np.intp]) -> list[_Result]:
            chunks = [
                pairs[start : start + chunk_size].tobytes()
                for start in range(0, len(pairs), chunk_size)
            ]
            try:
                results = pool.map(compute_chunk, chunks)
                return [item for chunk in results for item in chunk]
            except BrokenProcessPool as exc:
                raise RuntimeError(
                    "A worker exited unexpectedly. Ensure workers can "
                    "import the calling script or use workers=1."
                ) from exc

        yield parallel
