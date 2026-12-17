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
"""Run the icikt command-line interface."""

import logging
import sys

import docopt
import numpy as np

import icikt
from icikt import _defaults
from icikt import _validation

_DEFAULT_REPLACE = ",".join(map(str, _defaults.MISSING_MARKERS))
_USAGE = f"""Compute sample correlations or test for left censoring with icikt.

Usage:
    icikt iciktArray <dataFilePath> [--data-format=<format>]
          [--replace=<globalNA>] [--mode=<perspective>] [--scale=<scaleMax>]
          [--diag=<diagGood>] [--chunk=<chunkSize>] [--output=<outname>]
          [--include=<index>] [--nprocess=<nProcess>]
    icikt leftCensor <dataFilePath> [--data-format=<format>]
          [--replace=<globalNA>] [--samples=<sampleClasses>]
    icikt -h | --help
    icikt --version

Options:
    -h, --help                 Show this help message.
    --version                  Print the installed version.
    --data-format=<format>     Headerless csv or tsv input [default: csv].
    --replace=<globalNA>       Comma-separated missing-value markers
                               (None or an empty value disables replacement)
                               [default: {_DEFAULT_REPLACE}].
    --mode=<perspective>       Keep jointly missing features (global)
                               or drop them (local)
                               [default: {_defaults.MATRIX_PERSPECTIVE}].
    --scale=<scaleMax>         Scale by the largest maximum tau
                               [default: {_defaults.SCALE_MAX}].
    --diag=<diagGood>          Show relative sample completeness
                               on the diagonal
                               [default: {_defaults.RELATIVE_DIAGONAL}].
    --chunk=<chunkSize>        Positive number of pairs per worker task
                               [default: {_defaults.CHUNK_SIZE}].
    --output=<outname>         Path prefix for the four output CSV files.
    --include=<index>          Compare only pairs involving this zero-based
                               column index. Negative indices count from
                               the end. Omit to compare all sample pairs.
    --nprocess=<nProcess>      Positive worker count or all for every CPU
                               [default: {_defaults.WORKERS}].
    --samples=<sampleClasses>  One CSV row or column of numeric class labels
                               in input column order, without a header.

Exit status:
    0 on success, 1 for usage, input, analysis, or output errors.
"""


def main() -> None:
    """Read the input matrix and run the requested analysis."""
    args = docopt.docopt(_USAGE)

    if args["--version"]:
        sys.stdout.write(f"{icikt.__version__}\n")
        return

    data_format = args["--data-format"]
    if data_format not in ("csv", "tsv"):
        logging.error("Invalid --data-format %r. Use csv or tsv.", data_format)
        sys.exit(1)

    data_path = args["<dataFilePath>"]
    try:
        data = np.genfromtxt(
            data_path, delimiter="\t" if data_format == "tsv" else ",", ndmin=2
        )
    except FileNotFoundError:
        logging.error("Could not find input file %s.", data_path)
        sys.exit(1)

    try:
        markers = _validation.missing_markers(
            args["--replace"], parse_text=True
        )
    except ValueError as exc:
        logging.error("%s", exc)
        sys.exit(1)

    if args["leftCensor"]:
        sample_path = args["--samples"]
        samples = None
        if sample_path is not None:
            try:
                samples = np.loadtxt(sample_path, delimiter=",", ndmin=1)
            except (OSError, ValueError) as exc:
                logging.error(
                    "Cannot read --samples file %s. %s", sample_path, exc
                )
                sys.exit(1)

        try:
            results = icikt.test_left_censorship(
                data,
                global_na=markers,
                sample_classes=samples,
            )
            sys.stdout.write(f"{results}\n")
        except Exception as exc:
            if sample_path is None:
                logging.error("leftCensor failed for %s. %s", data_path, exc)
            else:
                logging.error(
                    "leftCensor failed for %s with --samples %s. %s",
                    data_path,
                    sample_path,
                    exc,
                )
            sys.exit(1)

    if args["iciktArray"]:
        try:
            chunk_size = int(args["--chunk"])
        except ValueError:
            logging.error(
                "Invalid --chunk %r. Use a positive integer.", args["--chunk"]
            )
            sys.exit(1)

        try:
            _validation.validate_choice(
                args["--mode"], _validation.Perspective, name="--mode"
            )
            scale_max = _validation.boolean_option(
                args["--scale"], name="--scale", parse_text=True
            )
            relative_diagonal = _validation.boolean_option(
                args["--diag"], name="--diag", parse_text=True
            )
            chunk_size = _validation.positive_count(chunk_size, name="--chunk")
            workers = _validation.worker_count(
                args["--nprocess"], name="--nprocess", parse_text=True
            )
            selection = args["--include"]
            if selection is not None:
                selection = _validation.column_index(
                    selection, data.shape[1], name="--include", parse_text=True
                )
        except (ValueError, IndexError) as exc:
            logging.error("%s", exc)
            sys.exit(1)

        try:
            output, correlations, p_values, tau_maxima = icikt.ici_kendalltau(
                data,
                global_na=markers,
                perspective=args["--mode"],
                scale_max=scale_max,
                diag_good=relative_diagonal,
                include_only=selection,
                workers=workers,
                chunk_size=chunk_size,
            )

            if args["--output"] is not None:
                np.savetxt(
                    args["--output"] + "outArray.csv", output, delimiter=","
                )
                np.savetxt(
                    args["--output"] + "corrArray.csv",
                    correlations,
                    delimiter=",",
                )
                np.savetxt(
                    args["--output"] + "pValArray.csv", p_values, delimiter=","
                )
                np.savetxt(
                    args["--output"] + "tMaxArray.csv",
                    tau_maxima,
                    delimiter=",",
                )
            else:
                sys.stdout.write(
                    f"{output}\n\n{correlations}\n\n{p_values}\n\n{tau_maxima}\n"
                )
        except Exception as exc:
            logging.error("iciktArray failed for %s. %s", data_path, exc)
            sys.exit(1)
