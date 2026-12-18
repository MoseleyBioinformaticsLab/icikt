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
import inspect
import pathlib
import shutil
import subprocess
import sys
from unittest import mock

import numpy as np
from numpy.typing import NDArray
import pytest

import icikt
from icikt import __main__ as cli


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    """Capture the exit status and both streams from the installed command."""
    executable = shutil.which("icikt")
    assert executable is not None
    return subprocess.run(
        [executable, *args], capture_output=True, text=True, check=False
    )


def _cli_error(*args: str) -> str:
    """Run the installed command and return its error message."""
    result = _run_cli(*args)
    assert result.returncode == 1
    assert result.stdout == ""
    assert "Traceback" not in result.stderr
    return result.stderr


def _identity_result(size: int) -> icikt.ICIKendallTauResult:
    """Stand in for a matrix analysis without starting worker processes."""
    identity = np.eye(size)
    return icikt.ICIKendallTauResult(
        samples=tuple(range(size)),
        cor=identity,
        raw=identity,
        pvalue=identity,
        tau_max=identity,
        completeness=identity,
        compared=identity.astype(bool),
        keep=identity.astype(bool),
        run_time=0.0,
    )


def test_cli_version() -> None:
    """The installed command prints only the package version."""
    result = _run_cli("--version")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{icikt.__version__}\n"
    assert result.stderr == ""


@pytest.mark.parametrize(
    "contents, expected",
    [("1,2,3\n", [[1, 2, 3]]), ("1\n2\n3\n", [[1], [2], [3]])],
    ids=["one-feature", "one-sample"],
)
def test_matrix_axes(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    contents: str,
    expected: list[list[int]],
) -> None:
    """Preserve the orientation of a single row or column when reading CSV."""
    path = tmp_path / "data.csv"
    path.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["icikt", "iciktArray", str(path)])
    with mock.patch.object(
        icikt, "ici_kendalltau", return_value=_identity_result(1)
    ) as run:
        cli.main()
    np.testing.assert_array_equal(run.call_args.args[0], expected)


def test_matrix_defaults(
    sample_csv: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Omitting CLI options must select the same analysis as a Python call."""
    parameters = inspect.signature(icikt.ici_kendalltau).parameters
    monkeypatch.setattr(sys, "argv", ["icikt", "iciktArray", str(sample_csv)])
    with mock.patch.object(
        icikt, "ici_kendalltau", return_value=_identity_result(2)
    ) as run:
        cli.main()

    options = run.call_args.kwargs
    np.testing.assert_equal(
        options["global_na"], parameters["global_na"].default
    )
    for name in (
        "perspective",
        "scale_max",
        "diag_good",
        "include_only",
        "workers",
        "chunk_size",
    ):
        assert options[name] == parameters[name].default


@pytest.mark.parametrize(
    "options, expected",
    [
        pytest.param(
            ("--data-format=csv",),
            (np.eye(2), np.eye(2), 1 - np.eye(2), np.ones((2, 2))),
            id="global",
        ),
        pytest.param(
            (
                "--replace=-99",
                "--mode=local",
                "--scale=False",
                "--diag=False",
                "--chunk=5",
            ),
            (
                np.array([[1, -1], [-1, 1]], dtype=float),
                np.array([[1, -1], [-1, 1]], dtype=float),
                np.full((2, 2), 1 / 3),
                np.ones((2, 2)),
            ),
            id="local-unscaled",
        ),
    ],
)
def test_matrix_stdout(
    tmp_path: pathlib.Path,
    options: tuple[str, ...],
    expected: tuple[NDArray[np.float64], ...],
) -> None:
    """Dropping the shared marker leaves two perfectly reversed samples."""
    data = tmp_path / "samples.csv"
    data.write_text("-99,-99\n1,3\n2,2\n3,1\n", encoding="utf-8")
    result = _run_cli("iciktArray", str(data), *options)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout == "\n\n".join(map(str, expected)) + "\n"


@pytest.mark.parametrize(
    "options", [(), ("--include=1",)], ids=["all", "one-column"]
)
def test_tsv_output(tmp_path: pathlib.Path, options: tuple[str, ...]) -> None:
    """Read three samples from TSV and verify all four exported matrices."""
    data = tmp_path / "samples.tsv"
    data.write_text("0\t3\t1\n1\t2\t3\n2\t1\t2\n", encoding="utf-8")
    prefix = tmp_path / "run-"
    result = _run_cli(
        "iciktArray",
        str(data),
        "--data-format=tsv",
        "--replace=",
        f"--output={prefix}",
        *options,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""

    raw = np.array([[0, -1, 1 / 3], [-1, 0, -1 / 3], [1 / 3, -1 / 3, 0]])
    expected = {
        "outArray.csv": raw + np.eye(3),
        "corrArray.csv": raw + np.eye(3),
        "pValArray.csv": np.array([[0, 1 / 3, 1], [1 / 3, 0, 1], [1, 1, 0]]),
        "tMaxArray.csv": np.ones((3, 3)),
    }
    for suffix, matrix in expected.items():
        if options:
            matrix[0, 2] = matrix[2, 0] = 0
        actual = np.loadtxt(f"{prefix}{suffix}", delimiter=",")
        np.testing.assert_allclose(actual, matrix, err_msg=suffix)


@pytest.mark.parametrize(
    "options, successes, trials, p_value",
    [
        pytest.param((), 2, 2, 0.25, id="default-markers"),
        pytest.param(("--replace=-99",), 1, 2, 0.75, id="custom-marker"),
        pytest.param(("--replace=None",), 1, 1, 0.5, id="markers-disabled"),
    ],
)
def test_left_censor_stdout(
    tmp_path: pathlib.Path,
    options: tuple[str, ...],
    successes: int,
    trials: int,
    p_value: float,
) -> None:
    """NaN always contributes a trial. The value paired with -99 is the median."""
    data = tmp_path / "data.csv"
    data.write_text("nan,1\n0,2\n-99,3\n2,4\n3,5\n", encoding="utf-8")
    result = _run_cli("leftCensor", str(data), *options)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert f"trials={trials}," in result.stdout
    assert f"successes={successes}," in result.stdout
    assert f"pvalue={p_value}," in result.stdout


@pytest.mark.parametrize(
    "command, option, value",
    [
        ("iciktArray", "data-format", "bad-value"),
        ("iciktArray", "replace", "0,bad-value"),
        ("iciktArray", "mode", "bad-value"),
        ("iciktArray", "scale", "false"),
        ("iciktArray", "diag", "0"),
        ("iciktArray", "chunk", "bad-value"),
        ("iciktArray", "include", "1.5"),
        ("iciktArray", "include", "999"),
        ("leftCensor", "data-format", "bad-value"),
        ("leftCensor", "replace", "nan,,0"),
    ],
)
def test_invalid_option(
    sample_csv: pathlib.Path, command: str, option: str, value: str
) -> None:
    """Identify the option and the value that failed validation."""
    stderr = _cli_error(command, str(sample_csv), f"--{option}={value}")
    assert f"--{option}" in stderr
    assert value in stderr


def test_missing_sample_file(
    sample_csv: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Report the requested class file even when its path contains spaces."""
    samples = tmp_path / "missing classes.csv"
    stderr = _cli_error("leftCensor", str(sample_csv), f"--samples={samples}")
    assert "--samples" in stderr
    assert str(samples) in stderr


@pytest.mark.parametrize(
    "labels", ["1,1,2,2\n", "1\n1\n2\n2\n"], ids=["row", "column"]
)
def test_sample_class_order(tmp_path: pathlib.Path, labels: str) -> None:
    """Read one class per sample in the same order as the data columns."""
    data = tmp_path / "data.csv"
    data.write_text("1,0,8,7\n2,3,2,3\n3,4,3,4\n", encoding="utf-8")
    samples = tmp_path / "classes.csv"
    samples.write_text(labels, encoding="utf-8")
    result = _run_cli("leftCensor", str(data), f"--samples={samples}")
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert "trials=1, successes=1, pvalue=0.5," in result.stdout


@pytest.mark.parametrize(
    "labels",
    ["1,2\n", "1,1,2,nan\n", "1,2\n2\n"],
    ids=["short", "missing", "ragged"],
)
def test_invalid_sample_file(
    tmp_path: pathlib.Path,
    labels: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = tmp_path / "data.csv"
    data.write_text("1,0,8,7\n2,3,2,3\n3,4,3,4\n", encoding="utf-8")
    samples = tmp_path / "classes.csv"
    samples.write_text(labels, encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["icikt", "leftCensor", str(data), f"--samples={samples}"]
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 1
    assert capsys.readouterr().out == ""
    assert "--samples" in caplog.text
    assert str(samples) in caplog.text


@pytest.mark.parametrize(
    "option, value",
    [
        ("--nprocess", "0"),
        ("--nprocess", "invalid"),
        ("--nprocess", "2.5"),
        ("--chunk", "-1"),
        ("--chunk", "all"),
    ],
)
def test_invalid_count(
    sample_csv: pathlib.Path, option: str, value: str
) -> None:
    """Reject the count before starting workers instead of falling back."""
    stderr = _cli_error("iciktArray", str(sample_csv), f"{option}={value}")
    assert option in stderr
    assert value in stderr
    assert "positive integer" in stderr


@pytest.mark.parametrize("command", ["iciktArray", "leftCensor"])
def test_missing_data_file(command: str, tmp_path: pathlib.Path) -> None:
    """Report the missing input matrix for either command."""
    data = tmp_path / "missing data.csv"
    stderr = _cli_error(command, str(data))
    assert str(data) in stderr


@pytest.mark.parametrize(
    "command, function",
    [("iciktArray", "ici_kendalltau"), ("leftCensor", "test_left_censorship")],
)
def test_analysis_failure(
    sample_csv: pathlib.Path,
    command: str,
    function: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A failed analysis must not look like a successful result."""
    monkeypatch.setattr(sys, "argv", ["icikt", command, str(sample_csv)])
    with mock.patch.object(
        icikt, function, side_effect=RuntimeError("failed task")
    ):
        with pytest.raises(SystemExit) as error:
            cli.main()

    assert error.value.code == 1
    assert capsys.readouterr().out == ""
    assert command in caplog.text
    assert "failed task" in caplog.text


def test_output_failure(tmp_path: pathlib.Path) -> None:
    """Report the failed write when the output directory is missing."""
    data = tmp_path / "data.csv"
    data.write_text("1,2\n2,1\n3,3\n", encoding="utf-8")
    prefix = tmp_path / "missing" / "run-"
    stderr = _cli_error("iciktArray", str(data), f"--output={prefix}")
    assert "run-outArray.csv" in stderr
