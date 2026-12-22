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
"""Parse command-line arguments and run icikt analyses."""

import argparse
from collections.abc import Mapping
import contextlib
import csv
import dataclasses
import json
import pathlib
import sys
from typing import get_args, NoReturn, TextIO

import numpy as np
from numpy.typing import NDArray

import icikt
from icikt import _defaults
from icikt import _missing
from icikt import _validation

_EXIT_STATUS = (
    "Exit status is 0 on success and 1 for usage, input, analysis, "
    "or output errors."
)


class _Parser(argparse.ArgumentParser):
    """Preserve icikt's exit status for invalid command lines."""

    def error(self, message: str) -> NoReturn:
        """Print usage and the reason for rejecting the arguments."""
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def _add_input_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared matrix and missing-value options."""
    parser.add_argument(
        "data",
        metavar="FILE",
        help="Headerless matrix with features in rows and samples in columns.",
    )
    parser.add_argument(
        "--data-format",
        choices=("csv", "tsv"),
        default=_defaults.DATA_FORMAT,
        help="Input file format.",
    )
    parser.add_argument(
        "--replace",
        default=",".join(map(str, _defaults.MISSING_MARKERS)),
        metavar="MARKERS",
        help=(
            "Comma-separated missing markers. Use None or --replace= "
            "to disable replacement."
        ),
    )


def _add_sample_classes(parser: argparse.ArgumentParser) -> None:
    """Group sample columns by a shared class label."""
    parser.add_argument(
        "--samples",
        metavar="FILE",
        help=(
            "One headerless CSV row or column of numeric class labels "
            "in sample order. Omit to group all samples together."
        ),
    )


def _add_test_arguments(
    parser: argparse.ArgumentParser, continuity_help: str
) -> None:
    """Add the alternative hypothesis and method-specific correction."""
    parser.add_argument(
        "--alternative",
        choices=get_args(_validation.Alternative),
        default=_defaults.ALTERNATIVE,
        help="Test for negative (less), positive (greater), or either sign.",
    )
    parser.add_argument(
        "--continuity",
        action="store_true",
        default=_defaults.CONTINUITY,
        help=continuity_help,
    )


def _add_selection_argument(parser: argparse.ArgumentParser) -> None:
    """Allow comparisons involving a single sample column."""
    parser.add_argument(
        "--include",
        metavar="INDEX",
        help=(
            "Compare only pairs involving this zero-based column. "
            "Negative indices count from the end."
        ),
    )


def _build_parser() -> argparse.ArgumentParser:
    """Build the command hierarchy without reading the process arguments."""
    parser = _Parser(
        prog="icikt",
        allow_abbrev=False,
        description=(
            "Compute correlations and completeness, order features and "
            "samples, or test for left censoring."
        ),
        epilog=_EXIT_STATUS,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {icikt.__version__}"
    )
    commands = parser.add_subparsers(
        dest="command", metavar="<command>", required=True
    )
    matrix = commands.add_parser(
        "ici-kendalltau",
        allow_abbrev=False,
        help="Compute ICI Kendall correlations.",
        description="Compute ICI Kendall correlations between sample columns.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=_EXIT_STATUS,
    )
    _add_input_arguments(matrix)
    matrix.add_argument(
        "--mode",
        choices=get_args(_validation.Perspective),
        default=_defaults.MATRIX_PERSPECTIVE,
        help="Keep jointly missing features (global) or drop them (local).",
    )
    matrix.add_argument(
        "--method",
        choices=get_args(_validation.Method),
        default=_defaults.METHOD,
        help="P-value calculation. The exact test requires untied samples.",
    )
    _add_test_arguments(
        matrix, "Apply a continuity correction to asymptotic p-values."
    )
    matrix.add_argument(
        "--scale",
        metavar="{True,False}",
        default=_defaults.SCALE_MAX,
        help="Scale by the largest maximum tau.",
    )
    matrix.add_argument(
        "--diag",
        metavar="{True,False}",
        default=_defaults.RELATIVE_DIAGONAL,
        help="Show relative sample completeness on the diagonal.",
    )
    _add_selection_argument(matrix)
    matrix.add_argument(
        "--nprocess",
        metavar="N",
        default=_defaults.WORKERS,
        help=(
            "Maximum workers or all for every CPU. "
            f"Up to {_defaults.WINDOWS_MAX_WORKERS} on Windows. "
            "One worker or one chunk runs in the calling process."
        ),
    )
    matrix.add_argument(
        "--chunk",
        metavar="SIZE",
        default=_defaults.CHUNK_SIZE,
        help=(
            "Maximum pairs per task or auto for about "
            f"{_defaults.TASKS_PER_WORKER} tasks per worker per batch."
        ),
    )
    output = matrix.add_mutually_exclusive_group()
    output.add_argument(
        "--output",
        metavar="PREFIX",
        help="Write four CSV matrices with this prefix. Omit to print them.",
    )
    output.add_argument(
        "--check-timing",
        action="store_true",
        default=_defaults.CHECK_TIMING,
        help=(
            f"Time up to {_defaults.TIMING_PAIRS} selected pairs and print "
            "comparison time estimates in JSON. Skip matrix computation."
        ),
    )
    matrix.set_defaults(run=_cmd_ici_kendalltau)

    ordinary = commands.add_parser(
        "correlate",
        allow_abbrev=False,
        help="Compute Pearson, Spearman, or ordinary Kendall correlations.",
        description=(
            "Compare sample columns. Only NaN is missing unless you "
            "specify additional markers with --replace. Kendall compares "
            "every pair. Only Pearson and Spearman accept --include."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=_EXIT_STATUS,
    )
    _add_input_arguments(ordinary)
    ordinary.add_argument(
        "--method",
        choices=(*get_args(_validation.CorrelationMethod), "kendall"),
        default=_defaults.CORRELATION_METHOD,
        help="Correlation coefficient to compute. Kendall uses tau-b.",
    )
    ordinary.add_argument(
        "--use",
        default=_defaults.USE,
        metavar="POLICY",
        help=(
            "Missing-value policy. Use everything or all.obs to propagate "
            "missingness, complete.obs to drop incomplete rows, or "
            "pairwise.complete.obs to drop them separately for each pair. "
            "Unique prefixes are accepted."
        ),
    )
    _add_test_arguments(
        ordinary,
        "Correct Kendall p-values and the Spearman t approximation. "
        "Has no effect on Pearson.",
    )
    _add_selection_argument(ordinary)
    ordinary.add_argument(
        "--output",
        metavar="PREFIX",
        help="Write CSV matrices with this prefix. Omit to print them.",
    )
    ordinary.set_defaults(run=_cmd_correlate, replace="None")

    completeness = commands.add_parser(
        "pairwise-completeness",
        allow_abbrev=False,
        help="Measure the fraction of features observed in both samples.",
        description=(
            "Count features missing in either sample and measure the "
            "fraction observed in both. Only values listed in --replace "
            "count as missing."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=_EXIT_STATUS,
    )
    _add_input_arguments(completeness)
    _add_selection_argument(completeness)
    completeness.add_argument(
        "--output",
        metavar="PREFIX",
        help=(
            "Write missingness.csv, completeness.csv, and compared.csv "
            "with this prefix. Omit to print the matrices in that order."
        ),
    )
    completeness.set_defaults(run=_cmd_pairwise_completeness)

    rank = commands.add_parser(
        "rank-order",
        allow_abbrev=False,
        help="Order features and samples within each class.",
        description=(
            "Order features by decreasing median rank and samples by "
            "decreasing missing fraction. Drop features missing throughout "
            "a class. NaN is always missing."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=_EXIT_STATUS,
    )
    _add_input_arguments(rank)
    _add_sample_classes(rank)
    rank.add_argument(
        "--output",
        metavar="PREFIX",
        help=(
            "Write classes.csv and one numbered ordered matrix per class "
            "with this prefix. Existing files cause an error. Omit to "
            "print the tables in class order."
        ),
    )
    rank.set_defaults(run=_cmd_rank_order)

    censor = commands.add_parser(
        "left-censor",
        allow_abbrev=False,
        help="Test for left censoring.",
        description="Test for left censoring across samples or within classes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=_EXIT_STATUS,
    )
    _add_input_arguments(censor)
    _add_sample_classes(censor)
    censor.set_defaults(run=_cmd_left_censor)
    return parser


def _cmd_ici_kendalltau(
    args: argparse.Namespace, data: NDArray[np.float64]
) -> None:
    """Print a timing estimate or write the four correlation matrices."""
    result = icikt.ici_kendalltau(
        data,
        global_na=args.replace,
        perspective=args.mode,
        scale_max=args.scale,
        diag_good=args.diag,
        include_only=args.include,
        method=args.method,
        alternative=args.alternative,
        continuity=args.continuity,
        workers=args.nprocess,
        chunk_size=args.chunk,
        check_timing=args.check_timing,
    )
    if isinstance(result, icikt.ICIKendallTauTiming):
        sys.stdout.write(json.dumps(dataclasses.asdict(result)) + "\n")
        return

    matrices = {
        "outArray.csv": result.cor,
        "corrArray.csv": result.raw,
        "pValArray.csv": result.pvalue,
        "tMaxArray.csv": result.tau_max,
    }
    _write_matrices(args.output, matrices)


def _cmd_correlate(args: argparse.Namespace, data: NDArray[np.float64]) -> None:
    """Apply optional markers before the ordinary correlation test."""
    if args.replace:
        data[_missing.missing_value_mask(data, args.replace)] = np.nan

    if args.method == "kendall":
        kendall = icikt.kt_fast(
            data,
            use=args.use,
            alternative=args.alternative,
            continuity=args.continuity,
        )
        matrices = {
            "tau.csv": kendall.tau,
            "pvalue.csv": kendall.pvalue,
            "n_values.csv": kendall.n_values,
        }
    else:
        result = icikt.cor_fast(
            data,
            method=args.method,
            use=args.use,
            alternative=args.alternative,
            continuity=args.continuity,
            include_only=args.include,
        )
        matrices = {
            "rho.csv": result.rho,
            "pvalue.csv": result.pvalue,
            "n_values.csv": result.n_values,
            "compared.csv": result.compared,
        }
    _write_matrices(args.output, matrices)


def _cmd_pairwise_completeness(
    args: argparse.Namespace, data: NDArray[np.float64]
) -> None:
    """Report missing counts, completeness fractions, and selected pairs."""
    result = icikt.pairwise_completeness(
        data, global_na=args.replace, include_only=args.include
    )
    _write_matrices(
        args.output,
        {
            "missingness.csv": result.missingness,
            "completeness.csv": result.completeness,
            "compared.csv": result.compared,
        },
    )


def _write_matrices(
    prefix: str | None, matrices: Mapping[str, NDArray[np.generic]]
) -> None:
    """Print matrices in order or save each statistic to its own CSV file."""
    if prefix is None:
        sys.stdout.write("\n\n".join(map(str, matrices.values())) + "\n")
    else:
        for suffix, matrix in matrices.items():
            fmt = "%.18e" if matrix.dtype.kind == "f" else "%d"
            np.savetxt(prefix + suffix, matrix, delimiter=",", fmt=fmt)


def _sample_classes(path: str | None) -> NDArray[np.float64] | None:
    """Read one numeric label per sample, preserving column order."""
    if path is None:
        return None
    return np.loadtxt(path, delimiter=",", ndmin=1)


def _write_rank_table(stream: TextIO, group: icikt.RankOrderResult) -> None:
    """Align input labels and feature statistics with the ordered values."""
    writer = csv.writer(stream, lineterminator="\n")
    samples = (group.samples[i] for i in group.column_order)
    writer.writerow(("feature", "n_na", "median_rank", *samples))
    for i, row in zip(group.row_order, group.ordered, strict=True):
        writer.writerow(
            (group.features[i], group.n_na[i], group.median_rank[i], *row)
        )


def _cmd_rank_order(
    args: argparse.Namespace, data: NDArray[np.float64]
) -> None:
    """Write a labeled table for each class in first-appearance order."""
    groups = icikt.rank_order_data(
        data,
        global_na=args.replace,
        sample_classes=_sample_classes(args.samples),
    )
    if args.output is None:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        for label, group in groups.items():
            writer.writerow(("class", label))
            _write_rank_table(sys.stdout, group)
        return

    index = pathlib.Path(f"{args.output}classes.csv")
    with contextlib.ExitStack() as cleanup:
        with index.open("x", encoding="utf-8", newline="") as stream:
            cleanup.callback(index.unlink, missing_ok=True)
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("class", "file"))
            for number, (label, group) in enumerate(groups.items(), start=1):
                path = pathlib.Path(f"{args.output}ordered-{number}.csv")
                with path.open("x", encoding="utf-8", newline="") as table:
                    cleanup.callback(path.unlink, missing_ok=True)
                    _write_rank_table(table, group)
                writer.writerow((label, path.name))
        cleanup.pop_all()


def _cmd_left_censor(
    args: argparse.Namespace, data: NDArray[np.float64]
) -> None:
    """Read optional sample classes and print the censoring test result."""
    result = icikt.test_left_censorship(
        data,
        global_na=args.replace,
        sample_classes=_sample_classes(args.samples),
    )
    sys.stdout.write(f"{result}\n")


def main(argv: list[str] | None = None) -> None:
    """Run a single analysis from either command-line entry point.

    Args:
        argv: Arguments after the program name. Omit to use sys.argv[1:].

    Raises:
        SystemExit: With status 0 for help or version and 1 on failure.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        args.replace = _validation.missing_markers(
            args.replace, parse_text=True
        )
        if args.command == "ici-kendalltau":
            _validation.inference_options(
                args.method, args.alternative, args.continuity
            )
            args.scale = _validation.boolean_option(
                args.scale, name="--scale", parse_text=True
            )
            args.diag = _validation.boolean_option(
                args.diag, name="--diag", parse_text=True
            )
            args.chunk = _validation.count_or_keyword(
                args.chunk, "auto", name="--chunk", parse_text=True
            )
            args.nprocess = _validation.count_or_keyword(
                args.nprocess, "all", name="--nprocess", parse_text=True
            )
        elif args.command == "correlate":
            args.use = _validation.missing_policy(args.use, name="--use")
            if args.method == "kendall" and args.include is not None:
                parser.error(
                    "--method=kendall compares all pairs. Omit --include."
                )
    except ValueError as exc:
        parser.error(str(exc))

    try:
        data = np.genfromtxt(
            args.data,
            delimiter="\t" if args.data_format == "tsv" else ",",
            ndmin=2,
        )
        if getattr(args, "include", None) is not None:
            args.include = _validation.column_index(
                args.include, data.shape[1], name="--include", parse_text=True
            )
        args.run(args, data)
    except Exception as exc:
        source = args.data
        if getattr(args, "samples", None) is not None:
            source += f" with --samples {args.samples}"
        parser.exit(1, f"icikt {args.command} failed for {source}. {exc}\n")
