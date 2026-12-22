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
"""Check file logging and progress in the process that runs the analysis."""

import logging
import pathlib
from unittest import mock

import numpy as np
import pytest

import icikt
from icikt import _correlations
from icikt import _defaults
from icikt import _logging


@pytest.fixture(autouse=True)
def _isolated_log(monkeypatch):
    """Close both destinations and restore the previous path after each test."""
    monkeypatch.setattr(_logging, "_run", _logging._RunLog())
    yield
    icikt.disable_logging()
    icikt.show_progress(progress=False)


def test_quiet_by_default(tmp_path, monkeypatch, capsys, caplog) -> None:
    """Application logging alone must not turn on package output."""
    monkeypatch.chdir(tmp_path)
    with caplog.at_level(logging.INFO):
        icikt.log_message("silent marker")
        icikt.ici_kendalltau(np.ones((3, 3)))
    assert capsys.readouterr() == ("", "")
    assert not caplog.records
    assert not list(tmp_path.iterdir())


def test_default_path(tmp_path: pathlib.Path, monkeypatch) -> None:
    """Keep appending to the same file after changing directories."""
    monkeypatch.chdir(tmp_path)
    path = icikt.enable_logging()
    assert path.parent == tmp_path
    assert path.match("????.??.??.??.??.??_icikt_run.log")
    icikt.log_message("first")
    icikt.disable_logging()
    monkeypatch.chdir(tmp_path.parent)
    assert icikt.enable_logging() == path
    icikt.log_message("second")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [line.split(" INFO ")[1] for line in lines] == ["first", "second"]


def test_replace_file(tmp_path: pathlib.Path, capsys) -> None:
    """Changing the file must leave only one handler and preserve prior data."""
    first = tmp_path / "before.log"
    second = tmp_path / "after.log"
    first.write_text("earlier run\n", encoding="utf-8")
    assert icikt.enable_logging(str(first)) == first
    icikt.enable_logging(first)
    icikt.log_message("100% complete τ")
    with pytest.raises(FileNotFoundError):
        icikt.enable_logging(tmp_path / "absent" / "failed.log")
    icikt.log_message("still active")
    icikt.enable_logging(second)
    icikt.log_message("new file")
    icikt.disable_logging()
    icikt.disable_logging()
    icikt.log_message("disabled")
    before = first.read_text(encoding="utf-8").splitlines()
    after = second.read_text(encoding="utf-8").splitlines()
    assert len(before) == 3
    assert before[0] == "earlier run"
    assert before[1].endswith("100% complete τ")
    assert before[2].endswith("still active")
    assert len(after) == 1
    assert after[0].endswith("new file")
    assert capsys.readouterr() == ("", "")


def test_independent_destinations(tmp_path, capsys, caplog) -> None:
    """Neither destination should change the application's own log records."""
    root = logging.getLogger()
    handlers = root.handlers.copy()
    level = root.level
    with caplog.at_level(logging.INFO):
        icikt.show_progress()
        icikt.show_progress(progress=np.bool_(True))
        icikt.log_message("console")
        path = icikt.enable_logging(tmp_path / "run.log")
        icikt.log_message("both")
        icikt.show_progress(progress=False)
        icikt.log_message("file")
        icikt.show_progress()
        icikt.disable_logging()
        icikt.log_message("console again")
        logging.getLogger(__name__).info("application")
    assert capsys.readouterr() == ("", "console\nboth\nconsole again\n")
    assert caplog.messages == ["application"]
    assert root.handlers == handlers
    assert root.level == level
    assert [
        line.split(" INFO ")[1] for line in path.read_text().splitlines()
    ] == ["both", "file"]


def test_invalid_options() -> None:
    with pytest.raises(TypeError, match="progress"):
        icikt.show_progress(progress=1)
    with pytest.raises(TypeError, match="message_string"):
        icikt.log_message(None)


def test_parallel_progress(tmp_path, monkeypatch, capsys) -> None:
    """The parent reports each completed batch once across pool workers."""
    data = np.arange(20.0).reshape(5, 4)
    expected = icikt.ici_kendalltau(data)
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", 4)
    path = icikt.enable_logging(tmp_path / "parallel.log")
    icikt.show_progress()
    actual = icikt.ici_kendalltau(data, workers=2, chunk_size=1)
    np.testing.assert_array_equal(actual.raw, expected.raw)
    messages = [
        "Processing missing values for ICI Kendall correlations",
        "Computing ICI Kendall correlations for 6 pairs",
        "Completed 4 of 6 pairs",
        "Completed 6 of 6 pairs",
        "Assembling ICI Kendall results",
    ]
    captured = capsys.readouterr()
    assert not captured.out
    assert captured.err.splitlines() == messages
    assert [
        line.split(" INFO ")[1] for line in path.read_text().splitlines()
    ] == messages


def test_failed_batch(capsys) -> None:
    """A failed comparison must not advance the completed pair count."""
    icikt.show_progress()
    data = np.array([[1, 2], [1, 3], [2, 1]])
    with pytest.raises(ValueError, match="without ties"):
        icikt.ici_kendalltau(data, method="exact")
    messages = capsys.readouterr().err
    assert "for 1 pair\n" in messages
    assert "Completed" not in messages


def test_other_analyses(capsys) -> None:
    icikt.show_progress()
    data = np.arange(20.0).reshape(5, 4)
    icikt.ici_kendalltau(data, check_timing=True)
    assert (
        capsys.readouterr().err == "Timing ICI Kendall correlations (5 of 6)\n"
    )
    icikt.cor_fast(data, include_only=[0], return_matrix=False)
    icikt.cor_fast(data, method="spearman")
    icikt.kt_fast(data)
    icikt.pairwise_completeness(data, include_only=[])
    messages = capsys.readouterr().err
    assert "Computing Pearson correlations for 4 pairs" in messages
    assert "Computing Spearman correlations for 10 pairs" in messages
    assert "Computing Kendall correlations for 10 pairs" in messages
    assert "Computing pairwise completeness for 0 pairs" in messages


def test_progress_time_excluded() -> None:
    """Time spent writing messages is outside the comparison clock."""
    icikt.show_progress()
    with mock.patch.object(
        _correlations, "perf_counter", return_value=0.0
    ) as clock:

        def emit(*args: object) -> None:
            clock.return_value += 1.0

        with mock.patch.object(_logging._run.logger, "info", side_effect=emit):
            result = icikt.ici_kendalltau(np.ones((5, 4)))
    assert clock.return_value == 4.0
    assert result.run_time == 0.0


@pytest.mark.parametrize(
    "active, swap_total, swap_free, level",
    [
        (949, 1000, 301, "INFO"),
        (950, 1000, 301, "WARNING"),
        (949, 1000, 300, "WARNING"),
        (1000, 1000, 0, "WARNING"),
        (100, 0, 0, "INFO"),
        (950, 0, 0, "WARNING"),
    ],
)
def test_memory_thresholds(
    tmp_path, monkeypatch, capsys, active, swap_total, swap_free, level
) -> None:
    """Match exact field names and include both pressure thresholds."""
    source = tmp_path / "meminfo"
    source.write_text(
        f"SwapFree: {swap_free} kB\n"
        f"Active:    {active} kB\n"
        "Active(anon): 5 kB\nActive(file): 2 kB\n"
        "MemTotal: 1000 kB\nMemAvailable: 25 kB\n"
        f"SwapTotal: {swap_total} kB\n",
        encoding="ascii",
    )
    monkeypatch.setattr(_logging, "_MEMINFO", source)
    path = icikt.enable_logging(tmp_path / "memory.log", memory=np.bool_(True))
    icikt.log_memory()
    (line,) = path.read_text(encoding="utf-8").splitlines()
    assert f" {level} " in line
    assert ("High memory usage" in line) == (level == "WARNING")
    assert line.endswith(
        f"(KiB) MemTotal=1000 MemAvailable=25 Active={active} "
        f"SwapTotal={swap_total} SwapFree={swap_free}"
    )
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "contents",
    [
        "MemTotal: 100 kB\nActive: 98 kB\nSwapFree: bad kB",
        "MemTotal: 0 kB\nSwapTotal: 100 kB\nSwapFree: 2 kB",
    ],
)
def test_partial_memory_counters(tmp_path, monkeypatch, contents) -> None:
    """An unavailable counter must not hide pressure on the other resource."""
    source = tmp_path / "meminfo"
    source.write_text(contents, encoding="ascii")
    monkeypatch.setattr(_logging, "_MEMINFO", source)
    path = icikt.enable_logging(tmp_path / "memory.log", memory=True)
    icikt.log_memory()
    record = path.read_text(encoding="utf-8")
    assert "WARNING High memory usage" in record
    assert "MemAvailable=unavailable" in record


@pytest.mark.parametrize(
    "contents", [None, b"", b"\xff", b"Active: unknown kB\nMemTotal: 100 kB"]
)
def test_unavailable_memory(tmp_path, monkeypatch, contents) -> None:
    """Report missing or invalid counters once, then continue the analysis."""
    source = tmp_path / "meminfo"
    if contents is not None:
        source.write_bytes(contents)
    monkeypatch.setattr(_logging, "_MEMINFO", source)
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", 2)
    path = icikt.enable_logging(tmp_path / "run.log", memory=True)
    data = np.arange(1, 21).reshape(5, 4)
    with mock.patch.object(
        _logging, "_memory_counters", wraps=_logging._memory_counters
    ) as read:
        result = icikt.ici_kendalltau(data)
    read.assert_called_once()
    np.testing.assert_array_equal(result.raw, np.ones((4, 4)))
    log = path.read_text(encoding="utf-8")
    assert log.count("WARNING Memory counters unavailable") == 1
    assert "Completed 6 of 6 pairs" in log
    source.write_text("MemTotal: 100 kB\nActive: 20 kB", encoding="ascii")
    icikt.enable_logging(memory=True)
    icikt.log_memory()
    assert "INFO Memory (KiB)" in path.read_text(encoding="utf-8")


def test_memory_opt_in(tmp_path, capsys) -> None:
    """Changing the log must not carry over a previous memory opt-in."""
    counters = {"MemTotal": 100, "Active": 5}
    with mock.patch.object(
        _logging, "_memory_counters", return_value=counters
    ) as read:
        icikt.log_memory()
        icikt.show_progress()
        path = icikt.enable_logging(tmp_path / "memory.log", memory=True)
        with pytest.raises(TypeError, match="memory"):
            icikt.enable_logging(memory=1)
        with pytest.raises(FileNotFoundError):
            icikt.enable_logging(tmp_path / "absent" / "failed.log")
        icikt.log_memory()
        read.assert_called_once()
        read.reset_mock()
        icikt.enable_logging()
        icikt.log_memory()
        icikt.enable_logging(memory=True)
        icikt.disable_logging()
        icikt.log_memory()
        icikt.enable_logging(memory=False)
        icikt.pairwise_completeness(np.ones((4, 3)))
        read.assert_not_called()
    assert path.read_text(encoding="utf-8").count("Memory (KiB)") == 1
    assert capsys.readouterr().err.count("Memory (KiB)") == 1


def test_memory_per_batch(tmp_path, monkeypatch) -> None:
    """Sample in the parent after each batch, outside the comparison clock."""
    monkeypatch.setattr(_defaults, "PAIR_BATCH_SIZE", 4)
    path = icikt.enable_logging(tmp_path / "memory.log", memory=True)
    with mock.patch.object(
        _correlations, "perf_counter", return_value=0.0
    ) as clock:

        def read():
            clock.return_value += 1.0
            return {"MemTotal": 100, "Active": 20}

        with mock.patch.object(_logging, "_memory_counters", side_effect=read):
            result = icikt.ici_kendalltau(
                np.ones((5, 4)), workers=2, chunk_size=1
            )
    assert clock.return_value == 2.0
    assert result.run_time == 0.0
    log = path.read_text(encoding="utf-8")
    assert log.count("Memory (KiB)") == 2
    assert log.index("Completed 4 of 6") < log.index("Memory (KiB)")
    assert log.index("Completed 6 of 6") < log.rindex("Memory (KiB)")
