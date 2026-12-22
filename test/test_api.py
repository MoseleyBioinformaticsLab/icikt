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
"""Check the published names and their runtime annotations."""

from collections.abc import Hashable
import dataclasses
import inspect
import pathlib
import types
import typing

import numpy as np
from numpy.typing import NDArray
import pytest

import icikt


def _is_array(hint: object) -> bool:
    """Accept ``NDArray`` as a type alias or as a parameterized ndarray."""
    return typing.get_origin(hint) in (NDArray, np.ndarray)


_FUNCTIONS = (
    icikt.add_uniform_noise,
    icikt.calculate_matrix_medians,
    icikt.cor_fast,
    icikt.cor_matrix_to_long,
    icikt.disable_logging,
    icikt.enable_logging,
    icikt.ici_kt,
    icikt.ici_kendalltau,
    icikt.kt_fast,
    icikt.load_example,
    icikt.log_memory,
    icikt.log_message,
    icikt.long_to_cor_matrix,
    icikt.pairwise_completeness,
    icikt.rank_order_data,
    icikt.show_progress,
    icikt.test_left_censorship,
)
_RESULTS = (
    icikt.CorrelationMatrix,
    icikt.CorrelationTable,
    icikt.CorrelationTestResult,
    icikt.CorrelationTestTable,
    icikt.ExampleDataset,
    icikt.ICIKtResult,
    icikt.ICIKendallTauResult,
    icikt.ICIKendallTauTable,
    icikt.ICIKendallTauTiming,
    icikt.KendallTauResult,
    icikt.KendallTauTable,
    icikt.PairwiseCompletenessResult,
    icikt.PairwiseCompletenessTable,
    icikt.RankOrderResult,
    icikt.LeftCensorshipResult,
)


def test_published_names() -> None:
    """Export every public package attribute once, and nothing else."""
    public = {
        name
        for name, value in vars(icikt).items()
        if not name.startswith("_") and not isinstance(value, types.ModuleType)
    }
    assert len(icikt.__all__) == len(set(icikt.__all__))
    assert set(icikt.__all__) == public | {"__version__"}


def test_star_import() -> None:
    namespace: dict[str, object] = {}
    exec("from icikt import *", namespace)  # noqa: S102
    del namespace["__builtins__"]
    assert namespace == {name: getattr(icikt, name) for name in icikt.__all__}


@pytest.mark.parametrize("function", _FUNCTIONS, ids=lambda f: f.__name__)
def test_function_annotations(function: typing.Callable[..., object]) -> None:
    """Resolve every annotation and keep defaults within annotated choices."""
    hints = typing.get_type_hints(function)
    parameters = inspect.signature(function).parameters
    assert set(hints) == {*parameters, "return"}

    for name, parameter in parameters.items():
        if (
            parameter.default is not inspect.Parameter.empty
            and typing.get_origin(hints[name]) is typing.Literal
        ):
            assert parameter.default in typing.get_args(hints[name]), name
        if function in (icikt.kt_fast, icikt.cor_fast) and name in ("x", "y"):
            array, vector, other = typing.get_args(hints[name])
            assert _is_array(array)
            assert vector.__name__ == "LabeledVector"
            if name == "x":
                assert other.__name__ == "LabeledMatrix"
            else:
                assert other is type(None)
                assert parameter.default is None
            assert parameter.kind is parameter.POSITIONAL_OR_KEYWORD
        elif name in ("x", "y", "data_matrix"):
            array, labeled = typing.get_args(hints[name])
            assert _is_array(array), name
            assert labeled.__name__.startswith("Labeled"), name
            assert parameter.kind is parameter.POSITIONAL_OR_KEYWORD, name
        elif name in (
            "matrix",
            "table",
            "value",
            "name",
            "log_file",
            "message_string",
        ):
            assert parameter.kind is parameter.POSITIONAL_OR_KEYWORD, name
        else:
            assert parameter.kind is parameter.KEYWORD_ONLY, name


def test_option_choices() -> None:
    examples = typing.get_type_hints(icikt.load_example)["name"]
    assert typing.get_args(examples) == ("missing_dataset", "yeast_missing")
    axes = typing.get_type_hints(icikt.calculate_matrix_medians)["use"]
    assert typing.get_args(axes) == ("col", "row")
    methods = typing.get_type_hints(icikt.cor_fast)["method"]
    assert typing.get_args(methods) == ("pearson", "spearman")
    hints = typing.get_type_hints(icikt.ici_kendalltau)
    assert typing.get_args(hints["perspective"]) == ("global", "local")
    assert typing.get_args(hints["method"]) == ("auto", "asymptotic", "exact")
    assert typing.get_args(hints["alternative"]) == (
        "two-sided",
        "less",
        "greater",
    )
    assert typing.get_type_hints(icikt.ici_kt)["method"] == hints["method"]


@pytest.mark.parametrize(
    "function", [icikt.calculate_matrix_medians, icikt.add_uniform_noise]
)
def test_array_return_annotation(function) -> None:
    hints = typing.get_type_hints(function)
    assert _is_array(hints["return"])


@pytest.mark.parametrize(
    ("function", "result"),
    [
        (icikt.cor_matrix_to_long, icikt.CorrelationTable),
        (icikt.long_to_cor_matrix, icikt.CorrelationMatrix),
        (icikt.load_example, icikt.ExampleDataset),
        (icikt.ici_kt, icikt.ICIKtResult),
        (icikt.kt_fast, icikt.KendallTauResult | icikt.KendallTauTable),
        (
            icikt.cor_fast,
            icikt.CorrelationTestResult | icikt.CorrelationTestTable,
        ),
        (
            icikt.ici_kendalltau,
            icikt.ICIKendallTauResult
            | icikt.ICIKendallTauTable
            | icikt.ICIKendallTauTiming,
        ),
        (
            icikt.pairwise_completeness,
            icikt.PairwiseCompletenessResult | icikt.PairwiseCompletenessTable,
        ),
        (icikt.rank_order_data, dict[Hashable, icikt.RankOrderResult]),
        (icikt.test_left_censorship, icikt.LeftCensorshipResult),
    ],
    ids=[
        "to-long",
        "to-matrix",
        "example",
        "pair",
        "kendall",
        "pearson-spearman",
        "matrix",
        "completeness",
        "ranking",
        "censoring",
    ],
)
def test_return_annotations(
    function: typing.Callable[..., object],
    result: type | types.UnionType | types.GenericAlias,
) -> None:
    assert typing.get_type_hints(function)["return"] == result


@pytest.mark.parametrize("result", _RESULTS, ids=lambda r: r.__name__)
def test_result_annotations(result: type) -> None:
    """Annotate statistics as floats or arrays and counts as integers."""
    hints = typing.get_type_hints(result)
    fields = [field.name for field in dataclasses.fields(result)]
    assert list(hints) == fields
    for name in fields:
        if name in (
            "features",
            "samples",
            "s1",
            "s2",
            "rows",
            "columns",
            "index",
        ):
            assert typing.get_origin(hints[name]) is tuple
        elif name == "diagnostics":
            assert hints[name] == icikt.ICIKtDiagnostics | None
        elif name == "class_counts":
            assert typing.get_origin(hints[name]) is dict
        elif name in (
            "trials",
            "successes",
            "sampled_pairs",
            "total_pairs",
            "workers",
        ):
            assert hints[name] is int
        else:
            assert hints[name] is float or _is_array(hints[name]), name


def test_typed_marker() -> None:
    """Ship the PEP 561 marker next to the package."""
    assert pathlib.Path(icikt.__file__).with_name("py.typed").is_file()
