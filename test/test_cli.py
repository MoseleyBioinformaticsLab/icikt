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
import os
import pathlib
import shutil
import subprocess

import pytest

test_data = [
    "iciktArray ./test/small_sample.csv --data-format=csv",
    "iciktArray ./test/small_sample.tsv --data-format=tsv --replace= --output=test",
    "iciktArray ./test/small_sample.csv --replace=0 --mode=local --scale=False --diag=False --chunk=5",
    "leftCensor ./test/small_sample.csv --data-format=csv",
    "leftCensor ./test/small_sample.csv --data-format=csv --replace=0,inf",
    "leftCensor ./test/small_sample.csv --data-format=csv --replace=None",
]


@pytest.mark.parametrize("argv", test_data)
def test_cli(argv: str) -> None:
    argv = "icikt " + argv
    assert os.system(argv) == 0


def _input_error(*args: str) -> str:
    """Run the installed command and return a clean input diagnostic."""
    executable = shutil.which("icikt")
    assert executable is not None
    result = subprocess.run(
        [executable, *args], capture_output=True, text=True, check=False
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert "Traceback" not in result.stderr
    return result.stderr


@pytest.mark.parametrize(
    "command, option",
    [
        ("iciktArray", "data-format"),
        ("iciktArray", "replace"),
        ("iciktArray", "mode"),
        ("iciktArray", "scale"),
        ("iciktArray", "diag"),
        ("iciktArray", "chunk"),
        ("leftCensor", "data-format"),
        ("leftCensor", "replace"),
    ],
)
def test_invalid_option(command: str, option: str) -> None:
    """Identify the option and the value that failed validation."""
    data = pathlib.Path(__file__).with_name("small_sample.csv")
    stderr = _input_error(command, str(data), f"--{option}=bad-value")
    assert f"--{option}" in stderr
    assert "bad-value" in stderr


def test_missing_sample_file(tmp_path: pathlib.Path) -> None:
    """Report the requested class file even when its path contains spaces."""
    data = pathlib.Path(__file__).with_name("small_sample.csv")
    samples = tmp_path / "missing classes.csv"
    stderr = _input_error("leftCensor", str(data), f"--samples={samples}")
    assert "--samples" in stderr
    assert str(samples) in stderr


@pytest.mark.parametrize("command", ["iciktArray", "leftCensor"])
def test_missing_data_file(command: str, tmp_path: pathlib.Path) -> None:
    """Report the missing input matrix for either command."""
    data = tmp_path / "missing data.csv"
    stderr = _input_error(command, str(data))
    assert str(data) in stderr
