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
"""Run icikt analyses on delimited text files from the command line.

This module connects the command line to the Python API. It defines the
``icikt`` commands, reads matrices and sample classes, calls the public
functions, and prints the results or writes them to CSV files. It does not
compute any statistics itself.

The installed ``icikt`` command and ``python -m icikt`` both call :func:`main`.
Each command has a ``_cmd_`` function that reports its results. Output files are
never overwritten, and a failed export removes the files that it created.
Invalid arguments and failed analyses print a message and exit with status 1.
Importing this module does not parse arguments or read files.
"""

import argparse
import array
import bz2
import codecs
from collections.abc import Hashable, Iterable, Iterator, Mapping
import contextlib
import csv
import dataclasses
import gzip
import itertools
import json
import lzma
import math
import pathlib
import sys
import types
from typing import Final, get_args, NoReturn, TextIO, TypeAlias

import numpy as np
from numpy.typing import NDArray

import icikt
from icikt import _defaults
from icikt import _missing
from icikt import _validation

try:
    import icikt._formatting as _formatter
    import icikt._parsing as _parser
except ImportError as exc:
    msg = (
        f"Could not load the {exc.name} extension. Reinstall icikt "
        "or rebuild it from the project root with 'python -m pip install -e .'."
    )
    raise ImportError(msg) from exc

_EXIT_STATUS: Final = (
    "Exit status is 0 on success and 1 for usage, input, analysis, "
    "or output errors."
)


@dataclasses.dataclass(slots=True, eq=False)
class _LabeledMatrix:
    """Present the input buffer and both axes to the labeled table API.

    Attributes:
        values: Observations with features in rows and samples in columns.
        sample_names: Sample names from the header, or an empty tuple without
            one.
        index: Feature names, or zero-based row numbers.
    """

    values: NDArray[np.float64]
    sample_names: tuple[str, ...]
    index: list[str] | range

    @property
    def columns(self) -> tuple[str, ...] | range:
        """Fall back to zero-based sample positions without a header.

        Returns:
            One name or position per sample.
        """
        return self.sample_names or range(self.shape[1])

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the dimensions of the numeric observations.

        Returns:
            The number of features and the number of samples.
        """
        return self.values.shape

    def to_numpy(self) -> NDArray[np.float64]:
        """Return the input buffer without copying the observations.

        Returns:
            The ``values`` array.
        """
        return self.values


_Matrix: TypeAlias = NDArray[np.float64] | _LabeledMatrix


def _delimited_rows(path: str, data_format: str) -> Iterator[list[str]]:
    """Read quoted UTF-8 records from a plain or compressed file.

    Args:
        path: Input file. The suffixes ``.gz``, ``.bz2``, ``.xz`` and ``.lzma``
            select decompression.
        data_format: ``"csv"`` or ``"tsv"``.

    Yields:
        The fields of each record.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If a record is malformed or the text is not UTF-8.
    """
    opener = {
        ".gz": gzip.open,
        ".bz2": bz2.open,
        ".xz": lzma.open,
        ".lzma": lzma.open,
    }.get(pathlib.Path(path).suffix, open)
    delimiter = "\t" if data_format == "tsv" else ","
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiter, strict=True)
        try:
            yield from reader
        except csv.Error as exc:
            raise ValueError(
                f"Invalid {data_format.upper()} at line {reader.line_num}. "
                f"{exc}"
            ) from exc


def _sample_names(row: list[str], offset: int) -> tuple[str, ...]:
    """Reject blank or duplicate names and report one-based file columns.

    Args:
        row: Fields of the header row.
        offset: Number of fields before the first sample.

    Returns:
        The sample names in column order.

    Raises:
        ValueError: If a name is empty or repeated.
    """
    positions = {}
    for j, name in enumerate(row[offset:], start=offset + 1):
        if not name.strip():
            raise ValueError(f"Empty sample name at row 1, column {j}.")
        if name in positions:
            raise ValueError(
                f"Duplicate sample name {name!r} at row 1, column {j}. "
                f"First seen in column {positions[name]}."
            )
        positions[name] = j
    return tuple(positions)


def _read_matrix(
    path: str,
    data_format: str,
    na_values: list[str],
    *,
    header: bool = False,
    feature_names: bool = False,
) -> _Matrix:
    """Read optional axis labels separately from the numeric buffer.

    Args:
        path: Input file, optionally compressed.
        data_format: ``"csv"`` or ``"tsv"``.
        na_values: Case-sensitive tokens to read as NaN after trimming
            whitespace. Blank fields always become NaN.
        header: Whether the first row holds sample names.
        feature_names: Whether the first column holds feature names.

    Returns:
        A float64 array with features in rows, wrapped with its labels if the
        file contains any.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If the file is malformed or has no observations, rows differ
            in length, a name is empty, a sample name is repeated, or a field is
            not a number.
    """
    missing = {"", *na_values}
    values = array.array("d")
    samples: tuple[str, ...] = ()
    features: list[str] = []
    offset = int(feature_names)
    width = 0
    for i, row in enumerate(_delimited_rows(path, data_format), start=1):
        if not row:
            raise ValueError(f"Empty matrix row {i}.")
        if i == 1:
            width = len(row)
            if width <= offset:
                raise ValueError("Expected a sample column in row 1.")
            if header:
                samples = _sample_names(row, offset)
                continue
        elif len(row) != width:
            raise ValueError(
                f"Expected {width} columns in row {i}, got {len(row)}."
            )
        if feature_names:
            name = row.pop(0)
            if not name.strip():
                raise ValueError(f"Empty feature name at row {i}, column 1.")
            features.append(name)
        _parser.append_fields(row, missing, values, i, offset + 1)
    if not values:
        raise ValueError("Expected at least one matrix row of observations.")
    data = np.frombuffer(values, dtype=np.float64).reshape(-1, width - offset)
    if header or feature_names:
        return _LabeledMatrix(
            data, samples, features if feature_names else range(data.shape[0])
        )
    return data


def _included_sample(data: _Matrix, value: str) -> str | int:
    """Use literal header names or resolve a positional sample index.

    Args:
        data: Input matrix, labeled if the file names its samples or features.
        value: Text given to ``--include``.

    Returns:
        The sample name for input with a header, otherwise the column position.

    Raises:
        ValueError: If the name is unknown or the index is not an integer.
        IndexError: If the index is out of bounds.
    """
    if isinstance(data, _LabeledMatrix) and data.sample_names:
        if value not in data.sample_names:
            raise ValueError(f"Unknown --include sample {value!r} in row 1.")
        return value
    return _validation.column_index(
        value, data.shape[1], name="--include", parse_text=True
    )


def _sample_classes(
    path: str | None, size: int, sample_type: str
) -> NDArray[np.float64] | NDArray[np.str_] | None:
    """Read a single class vector, inferring one type for the whole file.

    Args:
        path: CSV file with one row or one column of labels, or None.
        size: Number of samples.
        sample_type: ``"auto"``, ``"text"`` or ``"numeric"``.

    Returns:
        One label per sample, or None without a file.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If the file does not hold exactly one valid label per
            sample.
    """
    if path is None:
        return None
    labels = []
    numbers = []
    for i, row in enumerate(_delimited_rows(path, "csv"), start=1):
        if i == 2 and len(labels) > 1:
            raise ValueError("Unexpected row 2 after a row of class labels.")
        if i > 1 and len(row) > 1:
            raise ValueError(
                f"Unexpected column 2 in row {i}. Use one row or one column."
            )
        for j, label in enumerate(row or [""], start=1):
            if len(labels) == size:
                raise ValueError(
                    f"Extra label at row {i}, column {j}. Expected {size}."
                )
            if not label.strip():
                raise ValueError(f"Empty class label at row {i}, column {j}.")
            labels.append(label)
            if sample_type == "text":
                continue
            try:
                number = float(label)
            except ValueError as exc:
                if sample_type == "numeric":
                    raise ValueError(
                        f"Expected a numeric class at row {i}, column {j}, "
                        f"got {label!r}."
                    ) from exc
                continue
            if math.isnan(number):
                raise ValueError(f"Missing class label at row {i}, column {j}.")
            numbers.append(number)

    if len(labels) < size:
        raise ValueError(
            f"Expected {size} class labels, got {len(labels)}. "
            f"Missing label for sample column {len(labels) + 1}."
        )
    if len(numbers) == len(labels):
        return np.asarray(numbers, dtype=np.float64)
    return np.asarray(labels, dtype=np.str_)


def _utf8_stdout() -> TextIO | codecs.StreamWriter:
    """Encode redirected results as UTF-8 without changing sys.stdout.

    Returns:
        A UTF-8 writer for redirected output, or ``sys.stdout`` itself for a
        terminal or a replaced stream.
    """
    if sys.stdout is sys.__stdout__ and not sys.stdout.isatty():
        return codecs.getwriter("utf-8")(sys.stdout.buffer)
    return sys.stdout


@contextlib.contextmanager
def _new_csv(
    path: pathlib.Path, cleanup: contextlib.ExitStack
) -> Iterator[TextIO]:
    """Reserve a new output and remove it if any part of the export fails.

    Args:
        path: File to create.
        cleanup: Stack that removes the file unless the caller discards it.

    Yields:
        A UTF-8 text stream that keeps line endings unchanged.

    Raises:
        OSError: If the file exists or cannot be created.
        RuntimeError: If writing to the file fails.
    """
    try:
        with path.open("x", encoding="utf-8", newline="") as stream:
            cleanup.callback(path.unlink, missing_ok=True)
            yield stream
    except OSError as exc:
        if exc.filename is not None:
            raise
        raise RuntimeError(f"Could not write {path}. {exc}") from exc


def _csv_labels(labels: Iterable[Hashable]) -> list[str]:
    """Escape labels for use at the start of CSV rows.

    Args:
        labels: Sample labels.

    Returns:
        One field per label, quoted as needed and followed by a comma.
    """
    rows: list[str] = []
    writer = csv.writer(types.SimpleNamespace(write=rows.append))
    writer.writerows((label, "") for label in labels)
    return [row.removesuffix("\r\n") for row in rows]


def _write_rows(
    stream: TextIO | codecs.StreamWriter,
    labels: Iterable[str],
    columns: list[NDArray[np.generic]],
    end: str,
) -> None:
    """Format rows in batches using 19 significant digits for finite floats.

    Args:
        stream: Destination for the text.
        labels: Text at the start of each row, including its delimiter.
        columns: One-dimensional arrays of equal length, one per output column.
        end: Line ending.
    """
    labels = iter(labels)
    step = max(1, _defaults.OUTPUT_BATCH_FIELDS // len(columns))
    for start in range(0, len(columns[0]), step):
        batch = list(itertools.islice(labels, step))
        stream.write(_formatter.format_rows(batch, columns, start, end))


def _write_matrices(
    prefix: str | None,
    matrices: Mapping[str, NDArray[np.generic]],
    samples: tuple[Hashable, ...] | None,
) -> None:
    """Print NumPy arrays or save one optionally labeled CSV per statistic.

    Args:
        prefix: Start of each output path, or None to print the matrices.
        matrices: Matrices keyed by the suffix to append to ``prefix``.
        samples: Sample names for both axes, or None to write only the values.

    Raises:
        OSError: If a file exists or cannot be created.
        RuntimeError: If writing a file fails.
    """
    if prefix is None:
        sys.stdout.write("\n\n".join(map(str, matrices.values())) + "\n")
        return

    with contextlib.ExitStack() as cleanup:
        for suffix, matrix in matrices.items():
            columns = list(matrix.T)
            with _new_csv(pathlib.Path(prefix + suffix), cleanup) as stream:
                if samples is None:
                    _write_rows(stream, [""] * len(matrix), columns, "\n")
                    continue
                csv.writer(stream).writerow(("", *samples))
                _write_rows(stream, _csv_labels(samples), columns, "\r\n")
        cleanup.pop_all()


def _write_pairs(
    prefix: str | None,
    table: (
        icikt.ICIKendallTauTable
        | icikt.KendallTauTable
        | icikt.CorrelationTestTable
        | icikt.PairwiseCompletenessTable
    ),
) -> None:
    """Stream sample labels and per-pair statistics to one CSV table.

    Args:
        prefix: Start of the output path, or None to print the table.
        table: Result with one row per pair.

    Raises:
        OSError: If the file exists or cannot be created.
        RuntimeError: If writing the file fails.
    """
    columns = {
        field.name: getattr(table, field.name)
        for field in dataclasses.fields(table)
        if field.name not in ("samples", "s1", "s2", "keep", "run_time")
    }
    with contextlib.ExitStack() as cleanup:
        output = (
            contextlib.nullcontext(_utf8_stdout())
            if prefix is None
            else _new_csv(pathlib.Path(f"{prefix}pairs.csv"), cleanup)
        )
        with output as stream:
            csv.writer(stream).writerow(("s1", "s2", *columns))
            names = dict(
                zip(table.samples, _csv_labels(table.samples), strict=True)
            )
            labels = (
                names[first] + names[second]
                for first, second in zip(table.s1, table.s2, strict=True)
            )
            _write_rows(stream, labels, list(columns.values()), "\r\n")
        cleanup.pop_all()


def _write_rank_table(
    stream: TextIO | codecs.StreamWriter, group: icikt.RankOrderResult
) -> None:
    """Align input labels and feature statistics with the ordered values.

    Args:
        stream: Destination for the CSV text.
        group: Ordered matrix of one class.
    """
    writer = csv.writer(stream)
    samples = (group.samples[i] for i in group.column_order)
    writer.writerow(("feature", "n_na", "median_rank", *samples))
    for i, row in zip(group.row_order, group.ordered, strict=True):
        writer.writerow(
            (group.features[i], group.n_na[i], group.median_rank[i], *row)
        )


def _cmd_ici_kendalltau(args: argparse.Namespace, data: _Matrix) -> None:
    """Report a timing estimate, a long table, or four matrices.

    Args:
        args: Validated arguments of the ``ici-kendalltau`` command.
        data: Input matrix, labeled if the file names its samples or features.

    Raises:
        ValueError: If an exact test encounters ties in a pair with defined
            tau-b.
        OSError: If an output file exists or cannot be created.
        RuntimeError: If a worker exits unexpectedly or writing a file fails.
    """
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
        return_matrix=not args.long,
        check_timing=args.check_timing,
    )
    if isinstance(result, icikt.ICIKendallTauTiming):
        sys.stdout.write(json.dumps(dataclasses.asdict(result)) + "\n")
        return
    if isinstance(result, icikt.ICIKendallTauTable):
        _write_pairs(args.output, result)
        return

    matrices = {
        "outArray.csv": result.cor,
        "corrArray.csv": result.raw,
        "pValArray.csv": result.pvalue,
        "tMaxArray.csv": result.tau_max,
    }
    _write_matrices(
        args.output, matrices, result.samples if args.header else None
    )


def _cmd_correlate(args: argparse.Namespace, data: _Matrix) -> None:
    """Apply optional markers before the ordinary correlation test.

    Args:
        args: Validated arguments of the ``correlate`` command.
        data: Input matrix, labeled if the file names its samples or features.
            Entries that match a marker are replaced with NaN in place.

    Raises:
        OSError: If an output file exists or cannot be created.
        RuntimeError: If writing a file fails.
    """
    if args.replace:
        values = data.values if isinstance(data, _LabeledMatrix) else data
        values[_missing.missing_value_mask(values, args.replace)] = np.nan

    if args.method == "kendall":
        kendall = icikt.kt_fast(
            data,
            use=args.use,
            alternative=args.alternative,
            continuity=args.continuity,
            return_matrix=not args.long,
        )
        if isinstance(kendall, icikt.KendallTauTable):
            _write_pairs(args.output, kendall)
            return
        samples = kendall.samples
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
            return_matrix=not args.long,
        )
        if isinstance(result, icikt.CorrelationTestTable):
            _write_pairs(args.output, result)
            return
        samples = result.samples
        matrices = {
            "rho.csv": result.rho,
            "pvalue.csv": result.pvalue,
            "n_values.csv": result.n_values,
            "compared.csv": result.compared,
        }
    _write_matrices(args.output, matrices, samples if args.header else None)


def _cmd_pairwise_completeness(args: argparse.Namespace, data: _Matrix) -> None:
    """Report missing counts, completeness fractions, and selected pairs.

    Args:
        args: Validated arguments of the ``pairwise-completeness`` command.
        data: Input matrix, labeled if the file names its samples or features.

    Raises:
        OSError: If an output file exists or cannot be created.
        RuntimeError: If writing a file fails.
    """
    result = icikt.pairwise_completeness(
        data,
        global_na=args.replace,
        include_only=args.include,
        return_matrix=not args.long,
    )
    if isinstance(result, icikt.PairwiseCompletenessTable):
        _write_pairs(args.output, result)
        return
    _write_matrices(
        args.output,
        {
            "missingness.csv": result.missingness,
            "completeness.csv": result.completeness,
            "compared.csv": result.compared,
        },
        result.samples if args.header else None,
    )


def _cmd_rank_order(args: argparse.Namespace, data: _Matrix) -> None:
    """Write a labeled table for each class in first-appearance order.

    Args:
        args: Validated arguments of the ``rank-order`` command.
        data: Input matrix, labeled if the file names its samples or features.

    Raises:
        ValueError: If the sample classes are invalid.
        OSError: If the class file cannot be read, or an output file exists or
            cannot be created.
        RuntimeError: If writing a file fails.
    """
    groups = icikt.rank_order_data(
        data,
        global_na=args.replace,
        sample_classes=_sample_classes(
            args.samples, data.shape[1], args.sample_type
        ),
    )
    if args.output is None:
        output = _utf8_stdout()
        writer = csv.writer(output)
        for label, group in groups.items():
            writer.writerow(("class", label))
            _write_rank_table(output, group)
        return

    index = pathlib.Path(f"{args.output}classes.csv")
    with contextlib.ExitStack() as cleanup:
        with _new_csv(index, cleanup) as stream:
            writer = csv.writer(stream)
            writer.writerow(("class", "file"))
            for number, (label, group) in enumerate(groups.items(), start=1):
                path = pathlib.Path(f"{args.output}ordered-{number}.csv")
                with _new_csv(path, cleanup) as table:
                    _write_rank_table(table, group)
                writer.writerow((label, path.name))
        cleanup.pop_all()


def _cmd_left_censor(args: argparse.Namespace, data: _Matrix) -> None:
    """Read optional sample classes and print the censoring test result.

    Args:
        args: Validated arguments of the ``left-censor`` command.
        data: Input matrix, labeled if the file names its samples or features.

    Raises:
        ValueError: If the sample classes are invalid.
        OSError: If the class file cannot be read.
    """
    result = icikt.test_left_censorship(
        data,
        global_na=args.replace,
        sample_classes=_sample_classes(
            args.samples, data.shape[1], args.sample_type
        ),
    )
    _utf8_stdout().write(f"{result}\n")


class _Parser(argparse.ArgumentParser):
    """Preserve icikt's exit status for invalid command lines."""

    def error(self, message: str) -> NoReturn:
        """Print usage and the reason for rejecting the arguments.

        Args:
            message: Reason to print after the program name.

        Raises:
            SystemExit: Always, with status 1.
        """
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def _add_input_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared matrix and missing-value options.

    Args:
        parser: Parser of the command that reads a matrix.
    """
    parser.add_argument(
        "data",
        metavar="FILE",
        help="UTF-8 matrix of feature rows and sample columns.",
    )
    parser.add_argument(
        "--data-format",
        choices=("csv", "tsv"),
        default=_defaults.DATA_FORMAT,
        help="Delimiter for the data matrix.",
    )
    parser.add_argument(
        "--header",
        action="store_true",
        help=(
            "Read unique, nonblank sample names from the first row. "
            "Square CSV matrices use these names on both axes."
        ),
    )
    parser.add_argument(
        "--feature-names",
        action="store_true",
        help=(
            "Read nonblank feature names from the first column. With "
            "--header, ignore the top-left field."
        ),
    )
    parser.add_argument(
        "--na-value",
        action="append",
        default=list(_defaults.NA_VALUES),
        type=str.strip,
        metavar="TOKEN",
        help=(
            "Read an additional token as NaN. Matching is case-sensitive "
            "and ignores surrounding whitespace. Repeat for more tokens. "
            "Blank fields and NA always read as NaN."
        ),
    )
    parser.add_argument(
        "--replace",
        default=",".join(map(str, _defaults.MISSING_MARKERS)),
        metavar="MARKERS",
        help=(
            "Set the full list of numeric missing markers, separated by "
            "commas. Either infinity matches both signs. Use None or "
            "--replace= for no markers. This leaves --na-value in effect."
        ),
    )


def _add_sample_classes(parser: argparse.ArgumentParser) -> None:
    """Group sample columns by a shared class label.

    Args:
        parser: Parser of the command that accepts sample classes.
    """
    parser.add_argument(
        "--samples",
        metavar="FILE",
        help=(
            "One headerless UTF-8 CSV row or column of class labels "
            "in sample order. Omit to group all samples together."
        ),
    )
    parser.add_argument(
        "--sample-type",
        choices=("auto", "text", "numeric"),
        default=_defaults.SAMPLE_TYPE,
        help=(
            "In auto mode, read labels as numbers if all are numeric, "
            "otherwise as text. Choose numeric to reject nonnumeric "
            "labels. Only text mode accepts NaN as a label and ensures "
            "leading zeros are preserved."
        ),
    )


def _add_test_arguments(
    parser: argparse.ArgumentParser, continuity_help: str
) -> None:
    """Add the alternative hypothesis and method-specific correction.

    Args:
        parser: Parser of the command that reports p-values.
        continuity_help: Help text that explains which p-values are corrected.
    """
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
    """Allow comparisons involving a single sample column.

    Args:
        parser: Parser of the command that compares pairs of samples.
    """
    parser.add_argument(
        "--include",
        metavar="SAMPLE",
        help=(
            "Compare only pairs involving this sample. With --header, "
            "use an exact sample name. Otherwise use a zero-based sample "
            "index, excluding the feature column. Negative indices count "
            "from the end."
        ),
    )


def _add_long_argument(parser: argparse.ArgumentParser) -> None:
    """Offer one row per pair in place of square matrices.

    Args:
        parser: Parser of the command that compares pairs of samples.
    """
    parser.add_argument(
        "--long",
        action="store_true",
        default=not _defaults.RETURN_MATRIX,
        help=(
            "Report each selected pair once, with diagonal rows last. "
            "Print the CSV table or use --output to write pairs.csv with "
            "the given prefix in place of the matrix files."
        ),
    )


def _build_parser() -> argparse.ArgumentParser:
    """Build the command hierarchy without reading the process arguments.

    Returns:
        A parser that stores the function for the chosen command in ``run``.
    """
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
        description=(
            "Compute ICI Kendall correlations between sample columns. "
            "NaNs and marked values share the lowest rank in each sample."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=_EXIT_STATUS,
    )
    _add_input_arguments(matrix)
    matrix.add_argument(
        "--mode",
        choices=get_args(_validation.Perspective),
        default=_defaults.MATRIX_PERSPECTIVE,
        help=(
            "For each pair, keep features missing in both samples "
            "(global) or drop them (local)."
        ),
    )
    matrix.add_argument(
        "--method",
        choices=get_args(_validation.Method),
        default=_defaults.METHOD,
        help=(
            "Compute p-values by permutation (exact) or normal approximation "
            "(asymptotic). Auto uses the exact test for untied samples with "
            "at most 33 retained features, at most one concordant feature "
            "pair, or at most one discordant feature pair. Exact tests "
            "require untied samples."
        ),
    )
    _add_test_arguments(
        matrix,
        "Move a nonzero Kendall score one unit toward zero for asymptotic "
        "p-values. Incompatible with an explicit choice of the exact test.",
    )
    matrix.add_argument(
        "--scale",
        metavar="{True,False}",
        default=_defaults.SCALE_MAX,
        help=(
            "Divide each tau-b by the largest defined tau bound across "
            "selected pairs. False reports unscaled tau-b."
        ),
    )
    matrix.add_argument(
        "--diag",
        metavar="{True,False}",
        default=_defaults.RELATIVE_DIAGONAL,
        help=(
            "Set each diagonal correlation to the sample's count of "
            "unmarked values divided by the largest count across all "
            "samples. False computes selected self-comparisons instead."
        ),
    )
    _add_selection_argument(matrix)
    matrix.add_argument(
        "--nprocess",
        metavar="N",
        default=_defaults.WORKERS,
        help=(
            "Maximum workers. Use all for the logical CPU count. "
            f"Windows limits the pool to {_defaults.WINDOWS_MAX_WORKERS} "
            "workers. With one worker or a single chunk in the largest "
            "batch, comparisons run in the calling process."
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
    _add_long_argument(matrix)
    output = matrix.add_mutually_exclusive_group()
    output.add_argument(
        "--output",
        metavar="PREFIX",
        help=(
            "Write four CSV matrices or one --long table with this prefix. "
            "Existing files cause an error. Omit to print results."
        ),
    )
    output.add_argument(
        "--check-timing",
        action="store_true",
        default=_defaults.CHECK_TIMING,
        help=(
            f"Time up to {_defaults.TIMING_PAIRS} selected pairs and print "
            "JSON estimates in seconds, excluding worker startup and data "
            "transfer. Skip the full analysis."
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
            "With everything or all.obs, any NaN anywhere gives NaN "
            "coefficients and p-values and zero counts for all selected "
            "pairs. Use complete.obs to drop rows with any NaN or "
            "pairwise.complete.obs to drop rows with NaN in either sample "
            "of each pair. Unique prefixes are accepted."
        ),
    )
    _add_test_arguments(
        ordinary,
        "Correct Kendall p-values and the Spearman t approximation. "
        "Has no effect on Pearson.",
    )
    _add_selection_argument(ordinary)
    _add_long_argument(ordinary)
    ordinary.add_argument(
        "--output",
        metavar="PREFIX",
        help=(
            "Write CSV matrices or one --long table with this prefix. "
            "Existing files cause an error. Omit to print results."
        ),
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
    _add_long_argument(completeness)
    completeness.add_argument(
        "--output",
        metavar="PREFIX",
        help=(
            "Write missingness.csv, completeness.csv, and compared.csv "
            "in matrix mode or pairs.csv with --long. Prefix each file "
            "name with this value. Existing files cause an error. Omit "
            "to print results in the same order."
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
        description=(
            "Within each class, select features with at least one missing "
            "value. Test whether more than half their observed values "
            "fall below their respective sample medians. Pool counts "
            "across classes for one binomial test. NaN is always missing."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=_EXIT_STATUS,
    )
    _add_input_arguments(censor)
    _add_sample_classes(censor)
    censor.set_defaults(run=_cmd_left_censor)
    return parser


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
        elif (
            getattr(args, "sample_type", _defaults.SAMPLE_TYPE)
            != _defaults.SAMPLE_TYPE
            and args.samples is None
        ):
            parser.error("--sample-type requires --samples.")
    except ValueError as exc:
        parser.error(str(exc))

    try:
        data = _read_matrix(
            args.data,
            args.data_format,
            args.na_value,
            header=args.header,
            feature_names=args.feature_names,
        )
        if getattr(args, "include", None) is not None:
            args.include = _included_sample(data, args.include)
        args.run(args, data)
    except Exception as exc:  # noqa: BLE001
        source = args.data
        if getattr(args, "samples", None) is not None:
            source += f" with --samples {args.samples}"
        parser.exit(1, f"icikt {args.command} failed for {source}. {exc}\n")
