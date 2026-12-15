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
"""
Python Information-Content-Informed Kendall Tau Correlation (ICIKT)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


Usage:
    icikt.py iciktArray <dataFilePath> [--data-format=<format>] [--replace=<globalNA>] [--mode=<perspective>] [--scale=<scaleMax>] [--diag=<diagGood>] [--chunk=<chunkSize>] [--output=<outname>] [--include=<includeOnly>] [--nprocess=<nProcess>]
    icikt.py leftCensor <dataFilePath> [--data-format=<format>] [--replace=<globalNA>] [--samples=<sampleClasses>]
    icikt.py -h | --help
    icikt.py --version

Options:
    -h, --help                  Shows this screen.
    --version                   Display current version of icikt
    --data-format=<format>      Input file format, available formats: csv, tsv [default: csv].
    --replace=<globalNA>        Values to be replaced with nan, give as a comma separated string [default: nan,inf,0].
    --mode=<perspective>        Options are global or local [default: global].
    --scale=<scaleMax>          Should everything be scaled compared to the maximum correlation [default: True]?
    --diag=<diagGood>           Should the diagonal entries reflect how many entries in the sample were "good" [default: True]?
    --chunk=<chunkSize>         What should the size of the chunks be for multiprocessing [default: 1]?
    --output=<outname>          If you want to save results as a csv, specify the path/to/save/fileID
    --include=<includeOnly>     Only run correlations of specified columns/combinations
    --nprocess=<nProcess>       How many multithreaded process to use. May speed up calculations. 'all' may be passed to use all available cores. [default: 1]
    --samples=<sampleClasses>   Which samples are in which classes? Specify a path to a csv.

"""

import logging
import sys

import docopt
import numpy as np

import icikt


def main() -> None:
    args = docopt.docopt(__doc__)

    if args["--version"]:
        print(icikt.__version__)

    if args["leftCensor"]:

        if args["--data-format"] == "tsv":
            args["<dataFilePath>"] = np.genfromtxt(
                args["<dataFilePath>"], delimiter="\t"
            )
        elif args["--data-format"] == "csv":
            args["<dataFilePath>"] = np.genfromtxt(
                args["<dataFilePath>"], delimiter=","
            )
        else:
            logging.error(
                f'"{args["--data-format"]}" is not a valid format. Valid values are "csv" or "tsv".'
            )
            sys.exit(1)

        if args["--replace"] in ("None", ""):
            args["--replace"] = []
        else:
            try:
                args["--replace"] = args["--replace"].split(",")
                args["--replace"] = [float(r) for r in args["--replace"]]
            except ValueError:
                logging.error(
                    f"Error. {args['--replace']} is not a valid input. Please give comma separated values that "
                    f"can be cast as float."
                )
                sys.exit(1)

        if args["--samples"] is not None:
            try:
                args["--samples"] = np.genfromtxt(
                    args["--samples"], delimiter=","
                )
            except FileNotFoundError:
                logging.error(f'"{args["--sample"]}" is not a valid file path.')
                sys.exit(1)

        try:
            results = icikt.leftCensorTest(
                args["<dataFilePath>"],
                globalNA=args["--replace"],
                sampleClasses=args["--samples"],
            )
            print(results)
        except Exception as e:
            print(e)

    if args["iciktArray"]:

        if args["--data-format"] == "tsv":
            args["<dataFilePath>"] = np.genfromtxt(
                args["<dataFilePath>"], delimiter="\t"
            )
        elif args["--data-format"] == "csv":
            args["<dataFilePath>"] = np.genfromtxt(
                args["<dataFilePath>"], delimiter=","
            )
        else:
            logging.error(
                f'"{args["--data-format"]}" is not a valid format. Valid values are "csv" or "tsv".'
            )
            sys.exit(1)

        if args["--replace"] in ("None", ""):
            args["--replace"] = []
        else:
            try:
                args["--replace"] = args["--replace"].split(",")
                args["--replace"] = [float(r) for r in args["--replace"]]
            except ValueError:
                logging.error(
                    f"Error. {args['--replace']} is not a valid input. Please give comma separated values that "
                    f"can be cast as float."
                )
                sys.exit(1)

        if args["--scale"] == "False":
            args["--scale"] = False
        elif args["--scale"] == "True":
            args["--scale"] = True
        else:
            logging.error(
                f'"{args["--scale"] = }" is not a valid boolean. Valid values are "True" or "False".'
            )
            sys.exit(1)

        if args["--diag"] == "False":
            args["--diag"] = False
        elif args["--diag"] == "True":
            args["--diag"] = True
        else:
            logging.error(
                f'"{args["--scale"] = }" is not a valid boolean. Valid values are "True" or "False".'
            )
            sys.exit(1)

        if args["--mode"] not in ("local", "global"):
            logging.error(
                f'"{args["--mode"] = }" is not a valid perspective. Valid values are "local" or "global".'
            )
            sys.exit(1)

        try:
            int(args["--chunk"])
        except ValueError:
            logging.error(
                f"Error: '{args['--chunk'] = }' is not a valid integer."
            )
            sys.exit(1)

        try:
            output, correlations, p_values, tau_maxima = icikt.iciktArray(
                dataArray=args["<dataFilePath>"],
                globalNA=args["--replace"],
                perspective=args["--mode"],
                scaleMax=args["--scale"],
                diagGood=args["--diag"],
                chunkSize=int(args["--chunk"]),
                includeOnly=args["--include"],
                nProcess=args["--nprocess"],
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
                print(output, correlations, p_values, tau_maxima, sep="\n\n")
        except Exception as e:
            print(e)
