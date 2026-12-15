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


error_data = [
    "iciktArray ./test/small_sample.csv --data-format=error",
    "iciktArray ./test/small_sample.csv --replace=error",
    "iciktArray ./test/small_sample.csv --mode=error",
    "iciktArray ./test/small_sample.csv --scale=error",
    "iciktArray ./test/small_sample.csv --diag=error",
    "iciktArray ./test/small_sample.csv --chunk=error",
    "leftCensor ./test/small_sample.csv --data-format=error",
    "leftCensor ./test/small_sample.csv --replace=error",
    "leftCensor ./test/small_sample.csv --sample=error",
]


@pytest.mark.parametrize("argv", error_data)
def test_cli_error(argv: str) -> None:
    argv = "icikt " + argv
    assert os.system(argv) != 0
