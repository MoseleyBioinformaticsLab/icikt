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
"""Report analysis progress from the calling process."""

from __future__ import annotations

from collections.abc import Iterator
import functools
import logging
import os
import pathlib
import threading
import time

import numpy as np
from numpy.typing import NDArray

from icikt import _defaults
from icikt import _selection
from icikt import _validation


class _RunLog:
    """Keep file and progress handlers separate from application logging."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.path: pathlib.Path | None = None
        self.file: logging.FileHandler | None = None
        self.console: logging.StreamHandler | None = None

    @functools.cached_property
    def logger(self) -> logging.Logger:
        """Configure the private logger only when output is requested."""
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        return logger

    @property
    def enabled(self) -> bool:
        """Whether either destination is active."""
        return self.file is not None or self.console is not None

    def close_file(self) -> None:
        """Release the file while retaining its name for the next run."""
        if self.file is not None:
            self.logger.removeHandler(self.file)
            self.file.close()
            self.file = None


_run = _RunLog()


def enable_logging(
    log_file: str | os.PathLike[str] | None = None,
) -> pathlib.Path:
    """Append analysis progress and custom messages to a UTF-8 file.

    Args:
        log_file: Destination path. Omit it to reuse the previous path.
            On the first call the default is a timestamped file in the
            current directory, such as ``2026.12.21.09.30.00_icikt_run.log``.

    Returns:
        The absolute path of the active log file.

    Raises:
        OSError: If the new file cannot be opened. Any previous log
            remains active.
    """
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
        _run.logger.addHandler(handler)
        return path


def disable_logging() -> None:
    """Close the current log file, leaving console progress unchanged."""
    with _run.lock:
        _run.close_file()


def show_progress(*, progress: bool | np.bool_ = True) -> None:
    """Control progress messages on standard error independently of the file.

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


def comparison_batches(
    pairs: _selection.PairSelection, analysis: str
) -> Iterator[NDArray[np.intp]]:
    """Report pairs only after the caller has processed their batch."""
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
