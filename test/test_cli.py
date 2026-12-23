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
import array
import bz2
from concurrent import futures
from concurrent.futures.process import BrokenProcessPool
import csv
import functools
import gzip
import inspect
import io
import json
import lzma
import pathlib
import shutil
import subprocess
import sys
from unittest import mock

import numpy as np
from numpy.typing import NDArray
import pytest

import icikt
from icikt import _parsing
from icikt import cli


@pytest.fixture(params=["script", "module"])
def entry(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """Exercise both ways to start the installed package."""
    if request.param == "module":
        return sys.executable, "-m", "icikt"
    executable = shutil.which("icikt")
    assert executable is not None
    return (executable,)


def _run_cli(
    entry: tuple[str, ...], *args: str, encoding: str | None = None
) -> subprocess.CompletedProcess[str]:
    """Capture the exit status and both output streams."""
    return subprocess.run(
        [*entry, *args],
        capture_output=True,
        text=True,
        encoding=encoding,
        check=False,
    )


def _cli_error(entry: tuple[str, ...], *args: str) -> str:
    """Require one failed command with no partial results or traceback."""
    result = _run_cli(entry, *args)
    assert result.returncode == 1
    assert result.stdout == ""
    assert "Traceback" not in result.stderr
    return result.stderr


def _main_error(capsys: pytest.CaptureFixture[str], *args: str) -> str:
    """Check failures in the shared entry point without a subprocess."""
    with pytest.raises(SystemExit) as error:
        cli.main(list(args))
    assert error.value.code == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert "Traceback" not in output.err
    return output.err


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


def test_import_cli() -> None:
    """Importing either entry point must not parse arguments or produce output."""
    result = _run_cli(
        (sys.executable, "-c", "import icikt.cli, icikt.__main__"), "--version"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == result.stderr == ""


@pytest.mark.parametrize(
    "command, expected, excluded",
    [
        ((), "ici-kendalltau", "--samples"),
        (("ici-kendalltau",), "--nprocess", "--samples"),
        (("correlate",), "--use", "--nprocess"),
        (("pairwise-completeness",), "--include", "--method"),
        (("rank-order",), "--samples", "--include"),
        (("left-censor",), "--samples", "--nprocess"),
    ],
)
def test_help(entry, command, expected, excluded) -> None:
    """Give each command its own help and document the exit codes."""
    result = _run_cli(entry, *command, "--help")
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert "usage: icikt" in result.stdout
    assert "Exit status" in result.stdout
    assert expected in result.stdout
    assert excluded not in result.stdout


def test_required_command(entry) -> None:
    stderr = _cli_error(entry)
    assert "usage: icikt" in stderr
    assert "<command>" in stderr


@pytest.mark.parametrize(
    "args",
    [
        ("iciktArray", "input.csv"),
        ("leftCensor", "input.csv"),
        ("--ver",),
        ("ici-kendalltau",),
        ("ici-kendalltau", "input.csv", "--sam", "classes.csv"),
        ("ici-kendalltau", "input.csv", "--samples", "classes.csv"),
        ("ici-kendalltau", "input.csv", "--check-timing", "--output=run-"),
        ("correlate", "input.csv", "--mode=local"),
        ("pairwise-completeness", "input.csv", "--use=pairwise"),
        ("rank-order", "input.csv", "--include=0"),
        ("rank-order", "input.csv", "--sample-type=text"),
        ("left-censor", "input.csv", "--mode", "local"),
        ("left-censor", "input.csv", "--sam", "classes.csv"),
    ],
)
def test_usage_error(args, capsys) -> None:
    """Reject aliases, abbreviated options, and options from another command."""
    assert "usage: icikt" in _main_error(capsys, *args)


def test_cli_version(entry) -> None:
    """Report the program name and installed version through both launchers."""
    result = _run_cli(entry, "--version")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"icikt {icikt.__version__}\n"
    assert result.stderr == ""


@pytest.mark.parametrize(
    "contents, expected",
    [("1,2,3\n", [[1, 2, 3]]), ("1\n2\n3\n", [[1], [2], [3]])],
    ids=["one-feature", "one-sample"],
)
def test_matrix_axes(
    tmp_path: pathlib.Path,
    contents: str,
    expected: list[list[int]],
) -> None:
    """Preserve the orientation of a single row or column when reading CSV."""
    path = tmp_path / "data.csv"
    path.write_text(contents, encoding="utf-8")
    with mock.patch.object(
        icikt, "ici_kendalltau", return_value=_identity_result(1)
    ) as run:
        cli.main(["ici-kendalltau", str(path)])
    np.testing.assert_array_equal(run.call_args.args[0], expected)


@pytest.mark.parametrize(
    "command",
    [
        "ici-kendalltau",
        "correlate",
        "pairwise-completeness",
        "rank-order",
        "left-censor",
    ],
)
def test_matrix_na_values(command, tmp_path, capsys) -> None:
    """Decode text markers before applying each command's numeric policy."""
    path = tmp_path / "observations.csv"
    path.write_text(
        '"1",2, NA \n3,"n,d",4\n,5,-99\n6,7, ? \n8,9,10\n',
        encoding="utf-8-sig",
    )
    numeric = tmp_path / "numeric.tsv"
    numeric.write_text(
        "1\t2\tnan\n3\tnan\t4\nnan\t5\t-99\n6\t7\tnan\n8\t9\t10\n",
        encoding="utf-8",
    )
    cli.main([command, str(numeric), "--data-format=tsv", "--replace=nan,-99"])
    expected = capsys.readouterr()
    assert expected.out
    assert expected.err == ""
    cli.main(
        [
            command,
            str(path),
            "--na-value=n,d",
            "--na-value",
            "?",
            "--replace=nan,-99",
        ]
    )
    assert capsys.readouterr() == expected


def test_quoted_matrix(entry, tmp_path) -> None:
    """Parse quoted tabs and preserve a trailing missing sample in TSV."""
    path = tmp_path / "matrix.tsv"
    path.write_text('1\t"not\tseen"\n"2"\t\nNA\t3\n4\t5\n', encoding="utf-8")
    result = _run_cli(
        entry,
        "pairwise-completeness",
        str(path),
        "--data-format=tsv",
        "--na-value=not\tseen",
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    data = np.array([[1, np.nan], [2, np.nan], [np.nan, 3], [4, 5]])
    expected = icikt.pairwise_completeness(data)
    matrices = expected.missingness, expected.completeness, expected.compared
    assert result.stdout == "\n\n".join(map(str, matrices)) + "\n"


@pytest.mark.parametrize(
    "suffix, compress",
    [(".gz", gzip.compress), (".bz2", bz2.compress), (".xz", lzma.compress)],
)
def test_compressed_matrix(tmp_path, suffix, compress) -> None:
    """Retain float64 precision, signed infinities, and signed zero."""
    path = tmp_path / f"matrix.csv{suffix}"
    path.write_bytes(
        compress(b'1.0000000000000002,-0,+inf\n-Infinity,"",5e-324')
    )
    matrix = cli._read_matrix(str(path), "csv", [])
    np.testing.assert_array_equal(
        matrix,
        [[np.nextafter(1.0, 2.0), -0.0, np.inf], [-np.inf, np.nan, 5e-324]],
    )
    assert np.signbit(matrix[0, 1])


def test_number_formats(tmp_path) -> None:
    """Read the same numbers as float() after removing Unicode whitespace."""
    numbers = ["1_0", "\u0661\u0662", ".5", "5.", "+1E-400", "-nan", "2" * 40]
    fields = [
        *numbers,
        *(f"\u2003\x1f{number}\xa0" for number in numbers),
        "\t+INF ",
        " -Infinity",
        "\xa0",
        "\u2003?\xa0",
        "é",
    ]
    path = tmp_path / "data.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerow(fields)
    matrix = cli._read_matrix(str(path), "csv", ["?", "é"])
    expected = [*map(float, numbers * 2), np.inf, -np.inf, *[np.nan] * 3]
    np.testing.assert_array_equal(matrix, [expected])


@pytest.mark.parametrize("token", ["1e999", "-1_0e999", "\xa09e400 "])
def test_padded_overflow(tmp_path, token) -> None:
    """Quote the original field when a finite number exceeds float64."""
    path = tmp_path / "data.csv"
    path.write_text(f"1,{token}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Overflow at row 1") as error:
        cli._read_matrix(str(path), "csv", [])
    assert repr(token) in str(error.value)


def test_native_field_types() -> None:
    """Reject buffers and fields that would corrupt the native parser."""
    with pytest.raises(TypeError, match="doubles"):
        _parsing.append_fields(["1"], set(), array.array("f"), 1, 1)
    for field in (None, 1.5, b"1"):
        with pytest.raises(TypeError):
            _parsing.append_fields([field], set(), array.array("d"), 1, 1)


@pytest.mark.parametrize(
    "contents, expected",
    [
        ("", "at least one matrix row"),
        ("1,2\n\n3,4", "Empty matrix row 2"),
        ("1,2\n3", "2 columns in row 2, got 1"),
        ("1,2\n3,4,", "2 columns in row 2, got 3"),
        ("1,2\n3,typo", "row 2, column 2, got 'typo'"),
        ("1,2\n3,4#5", "row 2, column 2, got '4#5'"),
        ("1,2\nna,4", "row 2, column 1, got 'na'"),
        ("1,2\n-1e999,4", "Overflow at row 2, column 1"),
        ('1,2\n3,"4', "Invalid CSV at line 2"),
    ],
)
def test_matrix_error_location(tmp_path, capsys, contents, expected) -> None:
    """Reject malformed measurements before analysis or file creation."""
    path = tmp_path / "bad data.csv"
    path.write_text(contents, encoding="utf-8")
    stderr = _main_error(
        capsys, "ici-kendalltau", str(path), "--output", str(tmp_path / "run-")
    )
    assert str(path) in stderr
    assert expected in stderr
    assert not list(tmp_path.glob("run-*"))


@pytest.mark.parametrize(
    "command, options",
    [
        ("ici-kendalltau", []),
        ("correlate", ["--use=pairwise"]),
        ("pairwise-completeness", []),
    ],
)
def test_named_selection(command, options, tmp_path, capsys) -> None:
    """Select the last sample by name or position without counting features."""
    path = tmp_path / "data.csv"
    rows = ["1,2,4", "2,3,-9", "3,1,2", "4,4,1"]
    args = [command, str(path), "--replace=-9", *options]
    path.write_text("\n".join(rows), encoding="utf-8")
    cli.main([*args, "--include=2"])
    expected = capsys.readouterr()
    assert expected.out
    assert expected.err == ""

    features = "".join(f"gene{i},{row}\n" for i, row in enumerate(rows))
    path.write_text(features, encoding="utf-8")
    cli.main([*args, "--feature-names", "--include=-1"])
    assert capsys.readouterr() == expected

    path.write_text(",1,NA,01\n" + features, encoding="utf-8-sig")
    cli.main([*args, "--feature-names", "--header", "--include=01"])
    assert capsys.readouterr() == expected


def test_rank_labels(entry, tmp_path) -> None:
    """Keep quoted names aligned through filtering and both rank sorts."""
    path = tmp_path / "data.tsv"
    path.write_text(
        'gene\t"α\t1"\tNA\n'
        "01\t4\t0\n"
        '"a, ""b"""\t4\tnan\n'
        "skipped\tNA\tNA\n"
        " #2 \t2\t1\n"
        "NA\t1\t2\n",
        encoding="utf-8",
    )
    result = _run_cli(
        entry,
        "rank-order",
        str(path),
        "--data-format=tsv",
        "--header",
        "--feature-names",
        "--output",
        str(tmp_path / "run-"),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == result.stderr == ""
    with (tmp_path / "run-ordered-1.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        header, *rows = csv.reader(stream)
    assert header == ["feature", "n_na", "median_rank", "NA", "α\t1"]
    assert [row[0] for row in rows] == ['a, "b"', " #2 ", "NA", "01"]
    assert rows[1][3:] == ["1.0", "2.0"]


@pytest.mark.parametrize(
    "option, contents, sample, feature",
    [
        ("--header", "sample\n42\n", "sample", "0"),
        ("--feature-names", "gene,42\n", "0", "gene"),
    ],
)
def test_one_labeled_axis(
    tmp_path, capsys, option, contents, sample, feature
) -> None:
    """Use original positions for the unnamed axis of a one-cell matrix."""
    path = tmp_path / "data.csv"
    path.write_text(contents, encoding="utf-8")
    cli.main(["rank-order", str(path), option])
    _, header, row = csv.reader(capsys.readouterr().out.splitlines())
    assert header[3:] == [sample]
    assert row[0] == feature
    assert row[3:] == ["42.0"]


def test_named_samples_with_classes(tmp_path, capsys) -> None:
    """Match class assignments to input columns even with a feature column."""
    path = tmp_path / "data.csv"
    path.write_text(
        ",d,c,b,a\nx,1,0,8,7\nx,2,3,2,3\ny,3,4,3,4\n", encoding="utf-8"
    )
    classes = tmp_path / "classes.csv"
    classes.write_text("wt,snf2,wt,snf2\n", encoding="utf-8")
    cli.main(
        [
            "left-censor",
            str(path),
            "--header",
            "--feature-names",
            "--samples",
            str(classes),
        ]
    )
    data = np.array([[1, 0, 8, 7], [2, 3, 2, 3], [3, 4, 3, 4]], dtype=float)
    expected = icikt.test_left_censorship(
        data, sample_classes=np.array(["wt", "snf2"] * 2)
    )
    assert capsys.readouterr() == (f"{expected}\n", "")


@pytest.mark.parametrize(
    "contents, expected",
    [
        ("feature\nx", "sample column in row 1"),
        (",a,b\n", "at least one matrix row"),
        (",a, \nx,1,2", "Empty sample name at row 1, column 3"),
        (",a,b,a\nx,1,2,3", "row 1, column 4. First seen in column 2"),
        (",a,b\n ,1,2", "Empty feature name at row 2, column 1"),
        (",a,b\nx,1", "3 columns in row 2, got 2"),
        (",a,b\nx,1,2\ny,2,bad", "row 3, column 3, got 'bad'"),
        (",a,b\nx,1,2", "Unknown --include sample '0' in row 1"),
    ],
)
def test_matrix_label_errors(tmp_path, capsys, contents, expected) -> None:
    """Report file coordinates including the header and feature column."""
    path = tmp_path / "labels.csv"
    path.write_text(contents, encoding="utf-8")
    stderr = _main_error(
        capsys,
        "pairwise-completeness",
        str(path),
        "--header",
        "--feature-names",
        "--include=0",
        "--output",
        str(tmp_path / "run-"),
    )
    assert str(path) in stderr
    assert expected in stderr
    assert not list(tmp_path.glob("run-*"))


def test_matrix_defaults(sample_csv: pathlib.Path) -> None:
    """Omitting CLI options must select the same analysis as a Python call."""
    parameters = inspect.signature(icikt.ici_kendalltau).parameters
    with mock.patch.object(
        icikt, "ici_kendalltau", return_value=_identity_result(2)
    ) as run:
        cli.main(["ici-kendalltau", str(sample_csv)])

    options = run.call_args.kwargs
    np.testing.assert_equal(
        options["global_na"], parameters["global_na"].default
    )
    for name in (
        "perspective",
        "scale_max",
        "diag_good",
        "include_only",
        "method",
        "alternative",
        "continuity",
        "workers",
        "chunk_size",
        "return_matrix",
        "check_timing",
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
    entry,
    tmp_path: pathlib.Path,
    options: tuple[str, ...],
    expected: tuple[NDArray[np.float64], ...],
) -> None:
    """Dropping the shared marker leaves two perfectly reversed samples."""
    data = tmp_path / "samples.csv"
    data.write_text("-99,-99\n1,3\n2,2\n3,1\n", encoding="utf-8")
    result = _run_cli(entry, "ici-kendalltau", str(data), *options)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout == "\n\n".join(map(str, expected)) + "\n"


@pytest.mark.parametrize(
    "method, alternative, continuity",
    [("exact", "less", False), ("asymptotic", "greater", True)],
)
def test_matrix_inference(tmp_path, method, alternative, continuity) -> None:
    """Compare exported p-values at full precision with the Python API."""
    data = np.array([[1, 3, 4], [2, 4, 3], [3, 1, 1], [4, 2, 2]])
    path = tmp_path / "data.csv"
    np.savetxt(path, data, delimiter=",")
    args = [
        "ici-kendalltau",
        str(path),
        "--method",
        method,
        "--alternative",
        alternative,
        "--output",
        str(tmp_path / "run-"),
    ]
    if continuity:
        args.append("--continuity")
    cli.main(args)
    expected = icikt.ici_kendalltau(
        data, method=method, alternative=alternative, continuity=continuity
    )
    actual = np.loadtxt(tmp_path / "run-pValArray.csv", delimiter=",")
    np.testing.assert_array_equal(actual, expected.pvalue)


@pytest.mark.parametrize("method", ["pearson", "spearman", "kendall"])
def test_correlate_stdout(entry, tmp_path, method) -> None:
    """Keep zeros and use the API defaults, including Pearson by default."""
    data = np.array([[0, 2], [1, 1], [3, 4], [4, 3]], dtype=float)
    path = tmp_path / "data.csv"
    np.savetxt(path, data, delimiter=",")
    options = [] if method == "pearson" else ["--method", method]
    result = _run_cli(entry, "correlate", str(path), *options)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    if method == "kendall":
        kendall = icikt.kt_fast(data)
        expected = (kendall.tau, kendall.pvalue, kendall.n_values)
    else:
        cor = icikt.cor_fast(data, method=method)
        expected = (cor.rho, cor.pvalue, cor.n_values, cor.compared)
    assert result.stdout == "\n\n".join(map(str, expected)) + "\n"


@pytest.mark.parametrize("method", ["pearson", "spearman", "kendall"])
@pytest.mark.parametrize(
    "use", ["everything", "all.obs", "complete", "pairwise"]
)
def test_correlate_csv(tmp_path, capsys, method, use) -> None:
    """Export each statistic with the API's missingness and selection rules."""
    data = np.array(
        [
            [0, 3, 1],
            [2, 2, 4],
            [5, 1, 2],
            [3, 4, 2],
            [-99, 2, 3],
            [1, np.nan, 5],
            [4, 6, np.inf],
        ]
    )
    path = tmp_path / "data.tsv"
    np.savetxt(path, data, delimiter="\t")
    args = [
        "correlate",
        str(path),
        "--data-format=tsv",
        "--replace=-99,inf",
        f"--method={method}",
        f"--use={use}",
        "--alternative=less",
        "--continuity",
        f"--output={tmp_path / 'run-'}",
    ]
    if method != "kendall":
        args.append("--include=-1")
    cli.main(args)
    assert capsys.readouterr() == ("", "")

    data[(data == -99) | np.isinf(data)] = np.nan
    if method == "kendall":
        expected = icikt.kt_fast(
            data, use=use, alternative="less", continuity=True
        )
        fields = ("tau", "pvalue", "n_values")
    else:
        expected = icikt.cor_fast(
            data,
            method=method,
            use=use,
            alternative="less",
            continuity=True,
            include_only=-1,
        )
        fields = ("rho", "pvalue", "n_values", "compared")
    assert {p.name for p in tmp_path.glob("run-*")} == {
        f"run-{field}.csv" for field in fields
    }
    for field in fields:
        dtype = int if field in ("n_values", "compared") else float
        actual = np.loadtxt(
            tmp_path / f"run-{field}.csv", delimiter=",", dtype=dtype
        )
        np.testing.assert_array_equal(actual, getattr(expected, field))


def test_kendall_selection(tmp_path, capsys) -> None:
    """Reject a selection that kt_fast cannot honor before reading input."""
    stderr = _main_error(
        capsys,
        "correlate",
        str(tmp_path / "absent.csv"),
        "--method=kendall",
        "--include=0",
    )
    assert "--include" in stderr
    assert "kendall" in stderr


def test_pairwise_completeness_stdout(entry, tmp_path) -> None:
    """Count a jointly missing feature once and retain the full denominator."""
    data = np.array([[0, np.nan], [1, np.inf], [-np.inf, 2], [3, 4]])
    path = tmp_path / "samples.csv"
    np.savetxt(path, data, delimiter=",")
    result = _run_cli(entry, "pairwise-completeness", str(path))
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    expected = icikt.pairwise_completeness(data)
    assert expected.missingness[0, 1] == 3
    assert expected.completeness[0, 1] == 0.25
    matrices = expected.missingness, expected.completeness, expected.compared
    assert result.stdout == "\n\n".join(map(str, matrices)) + "\n"


@pytest.mark.parametrize(
    "replace, markers",
    [("-99", (-99,)), ("nan,-99", (np.nan, -99)), ("", ())],
)
def test_pairwise_completeness_csv(tmp_path, capsys, replace, markers) -> None:
    """Apply only the requested markers and preserve skipped cells on disk."""
    data = np.array([[-99, 0, 1], [-99, np.nan, 2], [-99, 3, 4]])
    path = tmp_path / "samples.tsv"
    np.savetxt(path, data, delimiter="\t")
    cli.main(
        [
            "pairwise-completeness",
            str(path),
            "--data-format=tsv",
            f"--replace={replace}",
            "--include=-1",
            f"--output={tmp_path / 'run-'}",
        ]
    )
    assert capsys.readouterr() == ("", "")
    expected = icikt.pairwise_completeness(
        data, global_na=markers, include_only=-1
    )
    for field in ("missingness", "completeness", "compared"):
        actual = np.loadtxt(
            tmp_path / f"run-{field}.csv",
            delimiter=",",
            dtype=float if field == "completeness" else int,
        )
        np.testing.assert_array_equal(actual, getattr(expected, field))


def test_check_timing(entry, tmp_path) -> None:
    """Both launchers report sampled comparisons and effective parallelism."""
    path = tmp_path / "data.csv"
    np.savetxt(path, np.arange(1, 29).reshape(4, 7), delimiter=",")
    result = _run_cli(
        entry,
        "ici-kendalltau",
        str(path),
        "--check-timing",
        "--include=-1",
        "--diag=False",
        "--nprocess=4",
        "--chunk=3",
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    timing = json.loads(result.stdout)
    assert timing["sampled_pairs"] == 5
    assert timing["total_pairs"] == 7
    assert timing["workers"] == 3
    assert timing["serial_seconds"] >= timing["sample_seconds"] >= 0
    assert timing["parallel_seconds"] == pytest.approx(
        timing["serial_seconds"] * 3 / 7
    )


@pytest.mark.parametrize("options", [(), ("--check-timing",)])
def test_incompatible_inference(tmp_path, capsys, options) -> None:
    """Reject incompatible options before trying to open the input file."""
    stderr = _main_error(
        capsys,
        "ici-kendalltau",
        str(tmp_path / "missing.csv"),
        "--method=exact",
        "--continuity",
        *options,
    )
    assert "exact" in stderr
    assert "continuity" in stderr


def test_exact_ties(entry, tmp_path) -> None:
    """Report ties from a worker without writing partial matrices."""
    path = tmp_path / "ties.csv"
    path.write_text("1,1,1\n2,2,1\n3,3,2\n", encoding="utf-8")
    stderr = _cli_error(
        entry,
        "ici-kendalltau",
        str(path),
        "--method=exact",
        "--nprocess=2",
        "--chunk=1",
        f"--output={tmp_path / 'run-'}",
    )
    assert "without ties" in stderr
    assert not list(tmp_path.glob("run-*"))


@pytest.mark.parametrize(
    "options", [(), ("--include=1",)], ids=["all", "one-column"]
)
def test_tsv_output(
    entry, tmp_path: pathlib.Path, options: tuple[str, ...]
) -> None:
    """Read three samples from TSV and verify all four exported matrices."""
    data = tmp_path / "samples.tsv"
    data.write_text("0\t3\t1\n1\t2\t3\n2\t1\t2\n", encoding="utf-8")
    prefix = tmp_path / "run-"
    result = _run_cli(
        entry,
        "ici-kendalltau",
        "--nprocess",
        "2",
        "--chunk=1",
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


def test_rank_order_stdout(entry, tmp_path) -> None:
    """Keep row statistics and column positions aligned after both sorts."""
    path = tmp_path / "data.csv"
    path.write_text("4,0\n4,nan\n2,1\n1,2\n", encoding="utf-8")
    result = _run_cli(entry, "rank-order", str(path))
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout == (
        "class,A\n"
        "feature,n_na,median_rank,1,0\n"
        "1,1,2.75,nan,4.0\n"
        "2,0,2.5,1.0,2.0\n"
        "3,0,2.5,2.0,1.0\n"
        "0,1,2.25,nan,4.0\n"
    )


def test_rank_order_csv(entry, tmp_path) -> None:
    """Preserve interleaved classes, filtered features and empty tables."""
    data = np.array(
        [[1, -9, 9, -9], [4, 7, -9, np.nan], [3, -9, 0, -9], [-9, 5, -9, -9]]
    )
    labels = np.array([8, 3, 8, 5])
    path = tmp_path / "data.tsv"
    samples = tmp_path / "class labels.csv"
    np.savetxt(path, data, delimiter="\t")
    np.savetxt(samples, labels, fmt="%d")
    result = _run_cli(
        entry,
        "rank-order",
        str(path),
        "--data-format=tsv",
        "--replace=-9",
        "--samples",
        str(samples),
        "--output",
        str(tmp_path / "run,"),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == result.stderr == ""
    groups = icikt.rank_order_data(data, global_na=(-9,), sample_classes=labels)
    with (tmp_path / "run,classes.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        index = list(csv.DictReader(stream))
    assert [float(row["class"]) for row in index] == list(groups)
    for number, row in enumerate(index, start=1):
        assert row["file"] == f"run,ordered-{number}.csv"
        group = groups[float(row["class"])]
        with (tmp_path / row["file"]).open(
            encoding="utf-8", newline=""
        ) as stream:
            header, *rows = csv.reader(stream)
        assert header[:3] == ["feature", "n_na", "median_rank"]
        assert list(map(int, header[3:])) == [
            group.samples[i] for i in group.column_order
        ]
        for values, i, ordered in zip(
            rows, group.row_order, group.ordered, strict=True
        ):
            assert int(values[0]) == group.features[i]
            assert int(values[1]) == group.n_na[i]
            assert float(values[2]) == group.median_rank[i]
            np.testing.assert_array_equal(
                np.array(values[3:], dtype=float), ordered
            )


@pytest.mark.parametrize("existing", ["classes.csv", "ordered-2.csv"])
def test_rank_order_collision(tmp_path, capsys, existing) -> None:
    """A failed export must preserve existing files and remove partial ones."""
    data = tmp_path / "data.csv"
    data.write_text("1,2\n3,4\n", encoding="utf-8")
    samples = tmp_path / f"run-{existing}"
    samples.write_text("2,1\n", encoding="utf-8")
    stderr = _main_error(
        capsys,
        "rank-order",
        str(data),
        "--samples",
        str(samples),
        "--output",
        str(tmp_path / "run-"),
    )
    assert str(samples) in stderr
    assert list(tmp_path.glob("run-*")) == [samples]
    assert samples.read_text(encoding="utf-8") == "2,1\n"


@pytest.mark.parametrize(
    "options, kwargs, successes, trials, p_value",
    [
        pytest.param((), {}, 2, 2, 0.25, id="default-markers"),
        pytest.param(
            ("--replace=-99",),
            {"global_na": (-99,)},
            1,
            2,
            0.75,
            id="custom-marker",
        ),
        pytest.param(
            ("--replace=None",),
            {"global_na": ()},
            1,
            1,
            0.5,
            id="markers-disabled",
        ),
    ],
)
def test_left_censor_stdout(
    entry,
    tmp_path: pathlib.Path,
    options: tuple[str, ...],
    kwargs: dict[str, tuple[int, ...]],
    successes: int,
    trials: int,
    p_value: float,
) -> None:
    """NaN always contributes a trial. The value paired with -99 is the median."""
    data = tmp_path / "data.csv"
    data.write_text("nan,1\n0,2\n-99,3\n2,4\n3,5\n", encoding="utf-8")
    result = _run_cli(entry, "left-censor", str(data), *options)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert f"trials={trials}," in result.stdout
    assert f"successes={successes}," in result.stdout
    assert f"pvalue={p_value}," in result.stdout
    expected = icikt.test_left_censorship(
        np.loadtxt(data, delimiter=","), **kwargs
    )
    assert result.stdout == f"{expected}\n"


@pytest.mark.parametrize(
    "command, option, value",
    [
        ("ici-kendalltau", "data-format", "bad-value"),
        ("ici-kendalltau", "replace", "0,bad-value"),
        ("ici-kendalltau", "mode", "bad-value"),
        ("ici-kendalltau", "method", "bad-value"),
        ("ici-kendalltau", "alternative", "bad-value"),
        ("ici-kendalltau", "scale", "false"),
        ("ici-kendalltau", "diag", "0"),
        ("ici-kendalltau", "chunk", "bad-value"),
        ("ici-kendalltau", "include", "1.5"),
        ("ici-kendalltau", "include", "999"),
        ("correlate", "use", "bad-value"),
        ("correlate", "method", "exact"),
        ("correlate", "include", "999"),
        ("pairwise-completeness", "include", "999"),
        ("pairwise-completeness", "replace", "nan,invalid"),
        ("rank-order", "replace", "nan,invalid"),
        ("left-censor", "data-format", "bad-value"),
        ("left-censor", "replace", "nan,,0"),
    ],
)
def test_invalid_option(
    capsys, sample_csv: pathlib.Path, command: str, option: str, value: str
) -> None:
    """Identify the option and the value that failed validation."""
    stderr = _main_error(
        capsys, command, str(sample_csv), f"--{option}={value}"
    )
    assert f"--{option}" in stderr
    assert value in stderr


def test_missing_sample_file(
    entry, sample_csv: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Report the requested class file even when its path contains spaces."""
    samples = tmp_path / "missing classes.csv"
    stderr = _cli_error(
        entry, "left-censor", str(sample_csv), f"--samples={samples}"
    )
    assert "--samples" in stderr
    assert str(samples) in stderr


@pytest.mark.parametrize(
    "labels", ["1,1,2,2\n", "1\n1\n2\n2\n"], ids=["row", "column"]
)
def test_sample_class_order(entry, tmp_path: pathlib.Path, labels: str) -> None:
    """Read one class per sample in the same order as the data columns."""
    data = tmp_path / "data.csv"
    data.write_text("1,0,8,7\n2,3,2,3\n3,4,3,4\n", encoding="utf-8")
    samples = tmp_path / "classes.csv"
    samples.write_text(labels, encoding="utf-8")
    result = _run_cli(entry, "left-censor", str(data), f"--samples={samples}")
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert "trials=1, successes=1, pvalue=0.5," in result.stdout
    expected = icikt.test_left_censorship(
        np.loadtxt(data, delimiter=","),
        sample_classes=np.array([1.0, 1.0, 2.0, 2.0]),
    )
    assert result.stdout == f"{expected}\n"


def test_text_sample_classes(entry, tmp_path, monkeypatch) -> None:
    """Preserve CSV quoting, Unicode, and interleaved labels in both commands."""
    data = np.array([[1, 0, 8, 7], [2, 3, 2, 3], [3, 4, 3, 4]], dtype=float)
    path = tmp_path / "data.tsv"
    np.savetxt(path, data, delimiter="\t")
    labels = np.array(['strain "α", #1', "wild\rtype"] * 2)
    samples = tmp_path / "classes.csv"
    with samples.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream).writerow(labels)
    options = (str(path), "--data-format=tsv", "--samples", str(samples))
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    result = _run_cli(entry, "left-censor", *options, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    expected = icikt.test_left_censorship(data, sample_classes=labels)
    assert result.stdout == f"{expected}\n"

    result = _run_cli(entry, "rank-order", *options, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    rows = csv.reader(result.stdout.splitlines(keepends=True))
    assert [row[1] for row in rows if row[0] == "class"] == [
        labels[0],
        "wild\ntype",
    ]

    result = _run_cli(
        entry, "rank-order", *options, "--output", str(tmp_path / "run-")
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == result.stderr == ""
    with (tmp_path / "run-classes.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        index = list(csv.DictReader(stream))
    assert [row["class"] for row in index] == list(expected.class_counts)


@pytest.mark.parametrize(
    "mode, labels, expected",
    [
        ("auto", ["01", "1", "A", " A "], ["01", "1", "A", " A "]),
        ("auto", ["01", "1", "1e0", "2"], [1.0, 1.0, 1.0, 2.0]),
        ("numeric", ["01", "1", "1e0", "2"], [1.0, 1.0, 1.0, 2.0]),
        ("text", ["01", "1", "1e0", "2"], ["01", "1", "1e0", "2"]),
        ("text", ["NaN", "nan", "NA", "1"], ["NaN", "nan", "NA", "1"]),
    ],
)
def test_sample_type(tmp_path, capsys, mode, labels, expected) -> None:
    """Infer labels for the entire column or respect an explicit type."""
    data = np.array([[1, 0, 8, 7], [2, 3, 2, 3], [3, 4, 3, 4]], dtype=float)
    path = tmp_path / "data.csv"
    np.savetxt(path, data, delimiter=",")
    samples = tmp_path / "classes.csv"
    samples.write_text("\n".join(labels), encoding="utf-8")
    cli.main(
        [
            "left-censor",
            str(path),
            "--samples",
            str(samples),
            "--sample-type",
            mode,
        ]
    )
    result = icikt.test_left_censorship(data, sample_classes=np.array(expected))
    assert capsys.readouterr() == (f"{result}\n", "")


@pytest.mark.parametrize(
    "suffix, compress", [(".gz", gzip.compress), (".bz2", bz2.compress)]
)
def test_compressed_classes(tmp_path, suffix, compress) -> None:
    """Keep compressed numeric class files readable."""
    samples = tmp_path / f"classes.csv{suffix}"
    samples.write_bytes(compress(b"1,1,2,2\n"))
    np.testing.assert_array_equal(
        cli._sample_classes(str(samples), 4, "auto"), [1, 1, 2, 2]
    )


@pytest.mark.parametrize(
    "contents, expected",
    [
        ("", "sample column 1"),
        ("a,b,c", "sample column 4"),
        ("a,b,c,d,e", "row 1, column 5"),
        ("a,b\nc,d", "row 2"),
        ("a\nb,c", "column 2 in row 2"),
        ("a\nb\n\nd", "row 3, column 1"),
        ('a," ",c,d', "row 1, column 2"),
        ("a,b,NaN,d", "row 1, column 3"),
        ('a,b,c,"unterminated', "line 1"),
    ],
)
def test_class_file_locations(tmp_path, capsys, contents, expected) -> None:
    """Locate the bad class before creating any output files."""
    data = tmp_path / "data.csv"
    data.write_text("1,2,3,4\n", encoding="utf-8")
    samples = tmp_path / "classes.csv"
    samples.write_text(contents, encoding="utf-8")
    stderr = _main_error(
        capsys,
        "rank-order",
        str(data),
        "--samples",
        str(samples),
        "--output",
        str(tmp_path / "run-"),
    )
    assert str(samples) in stderr
    assert expected in stderr
    assert not list(tmp_path.glob("run-*"))


def test_nonnumeric_class(tmp_path, capsys) -> None:
    """Explicit numeric parsing must report a typo instead of changing types."""
    data = tmp_path / "data.csv"
    data.write_text("1,2,3,4\n", encoding="utf-8")
    samples = tmp_path / "classes.csv"
    samples.write_text("1,1,2,two\n", encoding="utf-8")
    stderr = _main_error(
        capsys,
        "left-censor",
        str(data),
        "--samples",
        str(samples),
        "--sample-type=numeric",
    )
    assert "row 1, column 4" in stderr
    assert "two" in stderr


@pytest.mark.parametrize(
    "labels",
    ["1,2\n", "1,1,2,nan\n", "1,2\n2\n"],
    ids=["short", "missing", "ragged"],
)
def test_invalid_sample_file(
    tmp_path: pathlib.Path,
    labels: str,
    entry,
) -> None:
    data = tmp_path / "data.csv"
    data.write_text("1,0,8,7\n2,3,2,3\n3,4,3,4\n", encoding="utf-8")
    samples = tmp_path / "classes.csv"
    samples.write_text(labels, encoding="utf-8")
    stderr = _cli_error(
        entry, "left-censor", str(data), "--samples", str(samples)
    )
    assert "--samples" in stderr
    assert str(samples) in stderr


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
    capsys, sample_csv: pathlib.Path, option: str, value: str
) -> None:
    """Reject the count before starting workers instead of falling back."""
    stderr = _main_error(
        capsys, "ici-kendalltau", str(sample_csv), f"{option}={value}"
    )
    assert option in stderr
    assert value in stderr
    assert "positive integer" in stderr


@pytest.mark.parametrize("command", ["ici-kendalltau", "left-censor"])
def test_missing_data_file(entry, command: str, tmp_path: pathlib.Path) -> None:
    """Report the missing input matrix for either command."""
    data = tmp_path / "missing data.csv"
    stderr = _cli_error(entry, command, str(data))
    assert str(data) in stderr


@pytest.mark.parametrize(
    "command, function",
    [
        ("ici-kendalltau", "ici_kendalltau"),
        ("left-censor", "test_left_censorship"),
    ],
)
def test_analysis_failure(
    sample_csv: pathlib.Path,
    command: str,
    function: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A failed analysis must not look like a successful result."""
    with mock.patch.object(
        icikt, function, side_effect=RuntimeError("failed task")
    ):
        stderr = _main_error(capsys, command, str(sample_csv))
    assert command in stderr
    assert "failed task" in stderr


def test_worker_failure(tmp_path, capsys) -> None:
    """A failed worker must not produce output or a successful exit."""
    data = tmp_path / "samples.csv"
    data.write_text("1,2,3\n2,3,1\n3,1,2\n", encoding="utf-8")
    with mock.patch.object(
        futures.ProcessPoolExecutor, "map", side_effect=BrokenProcessPool
    ):
        stderr = _main_error(
            capsys, "ici-kendalltau", str(data), "--nprocess=2", "--chunk=1"
        )
    assert "worker exited unexpectedly" in stderr
    assert str(data) in stderr


@pytest.mark.parametrize(
    "command, options, filename",
    [
        ("ici-kendalltau", [], "outArray.csv"),
        ("ici-kendalltau", [], "tMaxArray.csv"),
        ("correlate", [], "pvalue.csv"),
        ("correlate", ["--method=kendall"], "n_values.csv"),
        ("pairwise-completeness", [], "compared.csv"),
        ("pairwise-completeness", ["--header"], "compared.csv"),
        ("pairwise-completeness", ["--long"], "pairs.csv"),
    ],
)
def test_matrix_output_collision(
    tmp_path, capsys, command, options, filename
) -> None:
    """Preserve input files even when their names match later outputs."""
    data = tmp_path / f"run-{filename}"
    original = b"1,3\n2,2\n3,1\n"
    data.write_bytes(original)
    stderr = _main_error(
        capsys, command, str(data), *options, "--output", str(tmp_path / "run-")
    )
    assert filename in stderr
    assert data.read_bytes() == original
    assert list(tmp_path.iterdir()) == [data]


@pytest.mark.parametrize(
    "command, options",
    [
        ("ici-kendalltau", ["--include=2"]),
        ("correlate", ["--include=2"]),
        ("correlate", ["--method=kendall"]),
        ("pairwise-completeness", ["--include=2"]),
    ],
    ids=["ici", "pearson", "kendall", "completeness"],
)
def test_labeled_matrices(tmp_path, command, options) -> None:
    """Name both axes without changing the values of headerless exports."""
    names = ["01", 'α, "β"', "2", "NA", "line\r\nbreak"]
    rows = [[1, 4, 2, "", 7], [2, 3, 5, 1, 1], [3, 1, 4, 2, 5], [4, 2, 1, 3, 2]]
    data = tmp_path / "data.csv"
    exports = {}
    for prefix, header, flags in (
        ("plain-", [], []),
        ("features-", [], ["--feature-names"]),
        ("named-", [names], ["--header"]),
        ("both-", [["", *names]], ["--header", "--feature-names"]),
    ):
        table = rows
        if "--feature-names" in flags:
            table = [[f"gene{i}", *row] for i, row in enumerate(rows)]
        with data.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows([*header, *table])
        output = str(tmp_path / prefix)
        cli.main([command, str(data), *flags, *options, "--output", output])
        exports[prefix] = {
            path.name.removeprefix(prefix): path.read_bytes()
            for path in tmp_path.glob(f"{prefix}*")
        }

    assert exports["features-"] == exports["plain-"]
    assert exports["both-"] == exports["named-"]
    assert exports["named-"].keys() == exports["plain-"].keys()
    for name, plain in exports["plain-"].items():
        with (tmp_path / f"named-{name}").open(
            encoding="utf-8", newline=""
        ) as stream:
            header, *labeled = csv.reader(stream)
        assert header == ["", *names]
        assert [row[0] for row in labeled] == names
        values = [line.split(",") for line in plain.decode().splitlines()]
        assert [row[1:] for row in labeled] == values


@pytest.mark.parametrize("option", [None, "--header"])
@pytest.mark.parametrize(
    "command, options, analyze, columns",
    [
        (
            "ici-kendalltau",
            [],
            icikt.ici_kendalltau,
            "cor raw pvalue tau_max completeness compared",
        ),
        (
            "ici-kendalltau",
            ["--diag=False", "--include"],
            functools.partial(icikt.ici_kendalltau, diag_good=False),
            "cor raw pvalue tau_max completeness compared",
        ),
        (
            "correlate",
            ["--use=pairwise", "--include"],
            functools.partial(icikt.cor_fast, use="pairwise"),
            "rho pvalue n_values compared",
        ),
        (
            "correlate",
            ["--method=kendall"],
            icikt.kt_fast,
            "tau pvalue n_values",
        ),
        (
            "pairwise-completeness",
            ["--include"],
            icikt.pairwise_completeness,
            "missingness completeness compared",
        ),
    ],
    ids=["ici", "ici-selected", "pearson", "kendall", "completeness"],
)
def test_long_output(
    tmp_path, capsys, command, options, analyze, columns, option
) -> None:
    """Print and save the rows and exact values of the Python table."""
    names = ["01", 'α, "β"', "NA", "line\r\nbreak"]
    rows = [[1, 4, 7, 0], [2, 3, 7, 1], [3, 1, 7, ""], [4, 2, 7, 2]]
    path = tmp_path / "data.csv"
    header = [names] if option else []
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows([*header, *rows])
    data = np.array([[x if x != "" else np.nan for x in row] for row in rows])
    keywords = {}
    if "--include" in options:
        options = [*options[:-1], f"--include={names[3] if option else 3}"]
        keywords["include_only"] = 3
    expected = analyze(data, return_matrix=False, **keywords)

    args = [command, str(path), "--long", *options, *([option] * bool(option))]
    cli.main(args)
    printed = capsys.readouterr()
    assert printed.err == ""
    cli.main([*args, "--output", str(tmp_path / "run-")])
    assert capsys.readouterr() == ("", "")
    assert [p.name for p in tmp_path.glob("run-*")] == ["run-pairs.csv"]
    saved = (tmp_path / "run-pairs.csv").read_bytes()
    assert saved.decode() == printed.out

    fields, *records = csv.reader(io.StringIO(printed.out, newline=""))
    assert fields == ["s1", "s2", *columns.split()]
    labels = names if option else ["0", "1", "2", "3"]
    first, second, *values = zip(*records, strict=True)
    assert first == tuple(labels[i] for i in expected.s1)
    assert second == tuple(labels[i] for i in expected.s2)
    for name, column in zip(columns.split(), values, strict=True):
        statistic = getattr(expected, name)
        np.testing.assert_array_equal(np.array(column, float), statistic)
        if statistic.dtype.kind != "f":
            assert all(value.isdigit() for value in column)


def test_long_output_progress(tmp_path, capsys) -> None:
    """Keep progress messages out of the printed table."""
    path = tmp_path / "data.csv"
    path.write_text("1,3\n2,2\n3,1\n", encoding="utf-8")
    args = ["correlate", str(path), "--long"]
    cli.main(args)
    expected = capsys.readouterr().out
    icikt.show_progress()
    try:
        cli.main(args)
    finally:
        icikt.show_progress(progress=False)
    output = capsys.readouterr()
    assert output.out == expected
    assert "Completed 3 of 3 pairs" in output.err


def test_long_output_encoding(entry, tmp_path, monkeypatch) -> None:
    """Redirect names as UTF-8 even when the default encoding lacks them."""
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    path = tmp_path / "data.csv"
    path.write_text("α,b\n1,3\n2,2\n3,1\n", encoding="utf-8")
    result = _run_cli(
        entry,
        "pairwise-completeness",
        str(path),
        "--header",
        "--long",
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    _, *rows = csv.reader(result.stdout.splitlines())
    assert [row[:2] for row in rows] == [["α", "b"], ["α", "α"], ["b", "b"]]


def test_labeled_matrix_input(entry, tmp_path) -> None:
    """Read an exported matrix back with the same names on both axes."""
    data = tmp_path / "data.csv"
    data.write_text("b,01\n3,1\n1,2\n2,2\n", encoding="utf-8")
    result = _run_cli(
        entry, "correlate", str(data), "--header", "--output", f"{tmp_path}/"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == result.stderr == ""
    matrix = cli._read_matrix(
        str(tmp_path / "rho.csv"), "csv", [], header=True, feature_names=True
    )
    assert matrix.sample_names == ("b", "01")
    assert matrix.index == ["b", "01"]
    expected = icikt.cor_fast(np.array([[3.0, 1], [1, 2], [2, 2]])).rho
    np.testing.assert_array_equal(matrix.values, expected)


def test_repeated_output(entry, tmp_path) -> None:
    """A shared suffix must not replace a previous analysis's results."""
    data = tmp_path / "data.csv"
    data.write_text("1,3\n2,2\n3,1\n", encoding="utf-8")
    args = (str(data), "--output", str(tmp_path / "run-"))
    result = _run_cli(entry, "correlate", *args)
    assert result.returncode == 0, result.stderr
    saved = {path: path.read_bytes() for path in tmp_path.glob("run-*")}
    stderr = _cli_error(entry, "pairwise-completeness", *args)
    assert "run-compared.csv" in stderr
    assert {p: p.read_bytes() for p in tmp_path.glob("run-*")} == saved


def test_partial_matrix_write(tmp_path, capsys) -> None:
    """Remove both the completed and partially written matrices."""
    data = tmp_path / "data.csv"
    data.write_text("1,3\n2,2\n3,1\n", encoding="utf-8")
    prefix = tmp_path / "run-"
    save = cli._write_rows

    def write(stream, *args: object) -> None:
        if stream.name.endswith("pvalue.csv"):
            stream.write("partial")
            raise OSError("disk full")
        save(stream, *args)

    with mock.patch.object(cli, "_write_rows", side_effect=write):
        stderr = _main_error(
            capsys, "correlate", str(data), "--output", str(prefix)
        )
    assert "run-pvalue.csv" in stderr
    assert "disk full" in stderr
    assert list(tmp_path.iterdir()) == [data]


def test_interrupted_export(tmp_path) -> None:
    """Clean up on interruption and let the caller handle the signal."""
    data = tmp_path / "data.csv"
    data.write_text("1,3\n2,2\n3,1\n", encoding="utf-8")
    with (
        mock.patch.object(cli, "_write_rows", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        cli.main(
            ["ici-kendalltau", str(data), "--output", str(tmp_path / "run-")]
        )
    assert list(tmp_path.iterdir()) == [data]


def test_output_failure(entry, tmp_path: pathlib.Path) -> None:
    """Report the failed write when the output directory is missing."""
    data = tmp_path / "data.csv"
    data.write_text("1,2\n2,1\n3,3\n", encoding="utf-8")
    prefix = tmp_path / "missing" / "run-"
    stderr = _cli_error(
        entry, "ici-kendalltau", str(data), f"--output={prefix}"
    )
    assert "run-outArray.csv" in stderr
