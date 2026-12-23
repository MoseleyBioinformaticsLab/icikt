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
"""Report analysis progress from the calling process.

``enable_logging()`` writes messages to a file and ``show_progress()`` prints
them to standard error. Both destinations are off by default.
``log_message()`` sends custom messages to all enabled destinations. Memory
reports require ``enable_logging(memory=True)``.

The analysis functions report their progress through ``log_message()`` and
``comparison_batches()``. Workers do not log. The messages go to a private
logger that does not pass them on to the application's logging handlers.
"""

from __future__ import annotations

from collections.abc import Iterator
import functools
import logging
import os
import pathlib
import threading
import time
from typing import Final

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _selection
from icikt import _validation

_MEMINFO: Final = pathlib.Path("/proc/meminfo")
_COUNTERS: Final = (
    "MemTotal",
    "MemAvailable",
    "Active",
    "SwapTotal",
    "SwapFree",
)
_ACTIVE_MEMORY_WARNING_FRACTION: Final = 0.95
_SWAP_USED_WARNING_FRACTION: Final = 0.70


class _RunLog:
    """Keep file and progress handlers separate from application logging.

    Attributes:
        lock: Lock held while the destinations change or receive a message.
        path: Most recent log file, reused when logging is enabled again.
        file: Handler of the open log file, or None.
        memory: Whether to record memory after each batch.
        console: Handler for progress on standard error, or None.
    """

    def __init__(self) -> None:
        """Start without a log file, memory checks or console output."""
        self.lock = threading.RLock()
        self.path: pathlib.Path | None = None
        self.file: logging.FileHandler | None = None
        self.memory = False
        self.console: logging.StreamHandler | None = None

    @functools.cached_property
    def logger(self) -> logging.Logger:
        """Configure the private logger only when output is requested.

        Returns:
            A logger at level INFO that does not propagate its messages.
        """
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        return logger

    @property
    def enabled(self) -> bool:
        """Check whether messages have a destination.

        Returns:
            True if the log file or console output is active.
        """
        return self.file is not None or self.console is not None

    def close_file(self) -> None:
        """Release the file while retaining its name for the next run."""
        if self.file is not None:
            self.logger.removeHandler(self.file)
            self.file.close()
            self.file = None
            self.memory = False


_run = _RunLog()


def enable_logging(
    log_file: str | os.PathLike[str] | None = None,
    *,
    memory: _validation.Boolean = _defaults.LOG_MEMORY,
) -> pathlib.Path:
    """Append analysis progress and custom messages to a UTF-8 file.

    The file and memory settings apply to all analyses in this process.
    Opening a new file closes the previous one. Console progress is
    controlled separately by :func:`show_progress`.

    Args:
        log_file: Destination path. Omit it to reuse the previous path.
            On the first call the default is a timestamped file in the
            current directory, such as ``2026.12.21.09.30.00_icikt_run.log``.
        memory: Call :func:`log_memory` after each completed batch of
            correlations or completeness comparisons. Each call to
            ``enable_logging()`` resets this option to False unless supplied.

    Returns:
        The absolute path of the active log file.

    Raises:
        TypeError: If ``memory`` is not a boolean.
        OSError: If the new file cannot be opened. Any previous log
            remains active.
    """
    memory = _validation.boolean_option(memory, name="memory")
    with _run.lock:
        if log_file is None:
            log_file = _run.path or time.strftime(_defaults.LOG_FILE_PATTERN)
        path = pathlib.Path(log_file).absolute()
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        )
        _run.close_file()
        _run.path = path
        _run.file = handler
        _run.memory = memory
        _run.logger.addHandler(handler)
        return path


def disable_logging() -> None:
    """Close the log and stop memory checks without changing console output."""
    with _run.lock:
        _run.close_file()


def show_progress(*, progress: _validation.Boolean = True) -> None:
    """Control messages on standard error independently of the log file.

    When enabled, the console also receives custom messages and any
    memory reports enabled through :func:`enable_logging`.

    Args:
        progress: Enable console messages with True or silence them with
            False. Console output is off until explicitly enabled.

    Raises:
        TypeError: If ``progress`` is not a boolean.
    """
    enabled = _validation.boolean_option(progress, name="progress")
    with _run.lock:
        if enabled and _run.console is None:
            _run.console = logging.StreamHandler()
            _run.logger.addHandler(_run.console)
        elif not enabled and _run.console is not None:
            _run.logger.removeHandler(_run.console)
            _run.console.close()
            _run.console = None


def log_message(message_string: str) -> None:
    """Write a message to each enabled destination, both off by default.

    Args:
        message_string: Text to include in the file or console output.

    Raises:
        TypeError: If ``message_string`` is not a string.
    """
    if not isinstance(message_string, str):
        raise TypeError("message_string must be a string")
    if _run.enabled:
        with _run.lock:
            _run.logger.info("%s", message_string)


def _memory_counters() -> dict[str, int]:
    """Read Linux memory counters in KiB, ignoring unrelated fields.

    Returns:
        The available counters by name. Missing or malformed ones are omitted.

    Raises:
        OSError: If the counters cannot be read, as on macOS and Windows.
        ValueError: If the file contains non-ASCII text.
    """
    counters = {}
    for line in _MEMINFO.read_text(encoding="ascii").splitlines():
        name, _, fields = line.partition(":")
        if name in _COUNTERS:
            match fields.split():
                case [value, "kB"] if value.isdecimal():
                    counters[name] = int(value)
    return counters


def log_memory() -> None:
    """Report system memory to the enabled logging destinations.

    Call ``enable_logging(memory=True)`` first. Otherwise this function
    does nothing. Values come from Linux ``/proc/meminfo`` and describe
    the whole system in KiB. The logger emits a warning if active RAM
    reaches 95% of total RAM or used swap reaches 70% of total swap.
    The swap check is skipped when total swap is zero.

    If neither measurement is available, a single warning replaces
    further checks until memory logging is enabled again.
    """
    with _run.lock:
        if not _run.memory:
            return
        try:
            counters = _memory_counters()
        except (OSError, ValueError):
            counters = {}

        total = counters.get("MemTotal", 0)
        active = counters.get("Active", -1)
        swap = counters.get("SwapTotal", 0)
        free = counters.get("SwapFree", -1)
        has_ram = total > 0 and 0 <= active <= total
        has_swap = swap > 0 and 0 <= free <= swap
        if not (has_ram or has_swap):
            _run.memory = False
            _run.logger.warning(
                "Memory counters unavailable in %s. Memory logging disabled.",
                _MEMINFO,
            )
            return

        high = (
            has_ram and active / total >= _ACTIVE_MEMORY_WARNING_FRACTION
        ) or (has_swap and (swap - free) / swap >= _SWAP_USED_WARNING_FRACTION)
        details = " ".join(
            f"{name}={counters.get(name, 'unavailable')}" for name in _COUNTERS
        )
        if high:
            _run.logger.warning("High memory usage (KiB) %s", details)
        else:
            _run.logger.info("Memory (KiB) %s", details)


def comparison_batches(
    pairs: _selection.PairSelection, analysis: str
) -> Iterator[NDArray[np.intp]]:
    """Report pairs only after the caller has processed their batch.

    Args:
        pairs: Selected pairs of samples.
        analysis: Name of the analysis in the first message.

    Yields:
        Two-row arrays of sample indices with one pair per column.
    """
    batches = pairs.batches(_defaults.PAIR_BATCH_SIZE)
    if not _run.enabled:
        yield from batches
        return

    unit = "pair" if pairs.count == 1 else "pairs"
    log_message(f"Computing {analysis} for {pairs.count} {unit}")
    completed = 0
    for batch in batches:
        yield batch
        completed += batch.shape[1]
        log_message(f"Completed {completed} of {pairs.count} {unit}")
        log_memory()
