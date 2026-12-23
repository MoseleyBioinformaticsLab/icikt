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
"""Run ordered column comparisons locally or in a shared-memory pool.

``pair_mapper()`` gives ``ici_kendalltau()`` a function that maps batches of
column pairs to their statistics in order. If the largest batch needs only
one worker or fits in one chunk, all batches run in the calling process.
Otherwise spawned workers read one shared copy of the matrix. Each task
identifies columns by index. ``pool_size()`` resolves the worker and chunk
limits for both comparisons and timing estimates.

Workers keep their view of the matrix and their cached rankings between tasks.
They exit with the calling process, even if it is killed. The shared copy is
released after errors and interruption.
"""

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
from typing import Generic, Literal, TypeAlias, TypeVar

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _validation

_Result = TypeVar("_Result")
_Comparison: TypeAlias = Callable[
    [_validation.RealArray, _validation.RealArray], _Result
]
_Batch: TypeAlias = Callable[[NDArray[np.intp]], list[_Result]]
_Prepare: TypeAlias = Callable[
    [_validation.RealArray, int | None], _Batch[_Result]
]


@dataclasses.dataclass
class _WorkerInput(Generic[_Result]):
    """One pool worker's configuration and lazily attached input.

    Attributes:
        name: Name of the shared-memory segment that holds the matrix.
        shape: Shape of the matrix.
        dtype: Data type of the matrix.
        prepare: Optional factory for a batch function. It receives the matrix
            and a cache budget in bytes.
    """

    name: str
    shape: tuple[int, ...]
    dtype: np.dtype[_validation.Real]
    prepare: _Prepare[_Result] | None = None

    @functools.cached_property
    def segment(self) -> shared_memory.SharedMemory:
        """Attach to the shared memory and keep it open for the column views.

        Returns:
            The attached segment, which stays open as long as this object.

        Raises:
            FileNotFoundError: If the calling process has already released the
                segment.
        """
        return shared_memory.SharedMemory(name=self.name)

    @functools.cached_property
    def data(self) -> _validation.RealArray:
        """Attach on the first task so errors reach the calling process.

        Returns:
            A read-only view of the shared matrix.

        Raises:
            FileNotFoundError: If the calling process has already released the
                segment.
        """
        values = np.ndarray(
            self.shape, dtype=self.dtype, buffer=self.segment.buf
        )
        values.flags.writeable = False
        return values

    @functools.cached_property
    def batch(self) -> _Batch[_Result] | None:
        """Reuse the batch function and its rank cache across tasks.

        Returns:
            The function built by ``prepare``, or None if there is no factory.

        Raises:
            FileNotFoundError: If the calling process has already released the
                segment.
        """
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
    dtype: np.dtype[_validation.Real],
    prepare: _Prepare[_Result] | None,
) -> None:
    """Prepare a new worker before its first task.

    Watch the parent process and transfer the selection metadata once.

    Args:
        name: Name of the shared-memory segment that holds the matrix.
        shape: Shape of the matrix.
        dtype: Data type of the matrix.
        prepare: Factory for a batch function, or None to compare pairs one at a
            time.
    """
    threading.Thread(target=_exit_with_parent, daemon=True).start()
    _worker_input(name, shape, dtype).prepare = prepare


def _compare_chunk(
    payload: bytes,
    *,
    compare: _Comparison[_Result],
    name: str,
    shape: tuple[int, ...],
    dtype: np.dtype[_validation.Real],
) -> list[_Result]:
    """Process a whole task using the worker's read-only attachment.

    Args:
        payload: Native ``intp`` column indices as bytes, two for each pair.
        compare: Function that compares two columns, used without a batch
            function.
        name: Name of the shared-memory segment that holds the matrix.
        shape: Shape of the matrix.
        dtype: Data type of the matrix.

    Returns:
        One result for each pair in the payload, in the same order.

    Raises:
        FileNotFoundError: If the calling process has already released the
            segment.
    """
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
    """Resolve the worker and chunk limits for the largest selected batch.

    Args:
        count: Total number of selected pairs.
        workers: Maximum number of processes, or ``"all"`` to use
            ``os.cpu_count()`` as the limit.
        chunk_size: Maximum number of pairs per task, or ``"auto"``.

    Returns:
        The number of workers that can receive at least one chunk, at most 61 on
        Windows, and the chunk size. Without pairs there are no workers.
    """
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
    data: _validation.RealArray,
    count: int,
    *,
    compare: _Comparison[_Result],
    workers: int | Literal["all"],
    chunk_size: int | Literal["auto"],
    prepare: _Prepare[_Result] | None = None,
) -> Iterator[_Batch[_Result]]:
    """Map successive batches in order using one pool or the calling process.

    Size the pool and its chunks for the largest batch. Once created, the
    pool processes every batch, even a final batch with only one chunk.
    Each task carries index pairs in a single byte string to avoid
    pickling NumPy arrays for small chunks.

    The parent cancels pending tasks and waits for running workers to exit
    before releasing the shared copy, including on interruption.

    Args:
        data: Numeric matrix with one sample per column.
        count: Total number of selected pairs.
        compare: Function that compares two columns. It receives private copies
            of both and must be picklable to run in workers.
        workers: Maximum number of processes, or ``"all"`` to use
            ``os.cpu_count()`` as the limit.
        chunk_size: Maximum number of pairs per task, or ``"auto"``.
        prepare: Optional factory that builds a batch function once per process
            and replaces ``compare``. It receives the matrix and a cache budget
            in bytes for each worker, or None for serial execution.

    Yields:
        A function that takes a batch with one pair of column indices per row
        and returns one result for each pair in order. In a pool it raises
        RuntimeError if a worker exits unexpectedly.

    Raises:
        TypeError: If the matrix contains Python objects.
        RuntimeError: If workers are needed while the calling script is read
            from standard input.
    """
    if data.dtype.hasobject:
        raise TypeError("Cannot share a matrix containing Python objects")
    processes, chunk_size = pool_size(count, workers, chunk_size)
    if processes <= 1:
        values = np.asarray(data)

        def local(pairs: NDArray[np.intp]) -> list[_Result]:
            """Compare the pairs of one batch in the calling process.

            Args:
                pairs: One pair of column indices per row.

            Returns:
                One result for each pair in order.
            """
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
            """Compare the pairs of one batch in the pool.

            Args:
                pairs: One pair of column indices per row.

            Returns:
                One result for each pair in order.

            Raises:
                RuntimeError: If a worker exits unexpectedly.
            """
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
