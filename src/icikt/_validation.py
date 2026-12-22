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
"""Validate inputs and analysis options shared by the API and CLI."""

import collections
from collections.abc import Hashable, Iterable
import operator
from typing import (
    Any,
    get_args,
    Literal,
    Protocol,
    runtime_checkable,
    SupportsIndex,
    TypeAlias,
    TypeGuard,
    TypeVar,
)

import numpy as np
from numpy.typing import NDArray

Perspective: TypeAlias = Literal["global", "local"]
Method: TypeAlias = Literal["auto", "asymptotic", "exact"]
CorrelationMethod: TypeAlias = Literal["pearson", "spearman"]
Alternative: TypeAlias = Literal["two-sided", "less", "greater"]
Marker: TypeAlias = int | float | np.integer[Any] | np.floating[Any]
Markers: TypeAlias = Iterable[Marker]

_Keyword = TypeVar("_Keyword", bound=str)


@runtime_checkable
class LabeledMatrix(Protocol):
    """Table with one labeled column per sample, such as a DataFrame."""

    @property
    def columns(self) -> Iterable[Hashable]:
        """Sample labels in column order."""
        ...

    def to_numpy(self) -> NDArray[Any]:
        """Return the values with features in rows."""
        ...


@runtime_checkable
class LabeledVector(Protocol):
    """Values with one label per feature, such as a pandas Series."""

    @property
    def index(self) -> Iterable[Hashable]:
        """Feature labels in order."""
        ...

    def to_numpy(self) -> NDArray[Any]:
        """Return the values in feature order."""
        ...


def _validate_numeric_array(
    data: NDArray[Any], name: str, *, labeled: str, floating_only: bool = False
) -> None:
    """Check the storage type without coercing or copying observations."""
    if not isinstance(data, np.ndarray):
        raise TypeError(
            f"{name} must be a NumPy array or a labeled {labeled}, "
            f"got {type(data).__name__}"
        )
    if data.dtype.kind not in ("f" if floating_only else "iuf"):
        expected = (
            "a floating-point"
            if floating_only
            else "an integer or floating-point"
        )
        raise TypeError(f"{name} must have {expected} dtype, got {data.dtype}")


def _is_labeled_vector(value: object) -> TypeGuard[LabeledVector]:
    """Check arrays first because protocol checks are comparatively slow."""
    return not isinstance(value, np.ndarray) and isinstance(
        value, LabeledVector
    )


def sample_vectors(
    x: NDArray[Any] | LabeledVector, y: NDArray[Any] | LabeledVector
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Return the values of two samples whose labeled features must match."""
    x_values = x.to_numpy() if _is_labeled_vector(x) else x
    y_values = y.to_numpy() if _is_labeled_vector(y) else y
    validate_vectors(x_values, y_values)
    if (
        _is_labeled_vector(x)
        and _is_labeled_vector(y)
        and list(x.index) != list(y.index)
    ):
        raise ValueError(
            "x and y must label the same features in the same order. Align "
            "them first, for example with x, y = x.align(y)."
        )
    return x_values, y_values


def sample_matrix(
    data: NDArray[Any] | LabeledMatrix, *, floating_only: bool = False
) -> tuple[NDArray[Any], tuple[Hashable, ...] | None]:
    """Return the values of a matrix and the labels of a table's samples."""
    if not isinstance(data, LabeledMatrix):
        validate_matrix(data, floating_only=floating_only)
        return data, None

    labels = tuple(data.columns)
    values = data.to_numpy()
    validate_matrix(values, floating_only=floating_only)
    repeated = [
        label
        for label, count in collections.Counter(labels).items()
        if count > 1
    ]
    if repeated:
        raise ValueError(
            f"data_matrix repeats the sample labels {repeated!r}. "
            "Give each sample a unique label."
        )
    return values, labels


def validate_vectors(x: NDArray[Any], y: NDArray[Any]) -> None:
    """Require one real value per feature in each aligned sample."""
    _validate_numeric_array(x, "x", labeled="vector")
    _validate_numeric_array(y, "y", labeled="vector")
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError(
            "x and y must be one-dimensional arrays, "
            f"got shapes {x.shape} and {y.shape}"
        )
    if x.size != y.size:
        raise ValueError(
            f"x and y must have the same length, got {x.size} and {y.size}"
        )


def validate_matrix(data: NDArray[Any], *, floating_only: bool = False) -> None:
    """Require a numeric matrix with features in rows and samples in columns."""
    _validate_numeric_array(
        data, "data_matrix", labeled="table", floating_only=floating_only
    )
    if data.ndim != 2:
        raise ValueError(
            "data_matrix must be a two-dimensional array with features in rows "
            f"and samples in columns, got shape {data.shape}"
        )


def sample_groups(
    labels: NDArray[np.generic] | None, size: int
) -> dict[Hashable, list[int]]:
    """Group zero-based column positions by class in first-appearance order."""
    if labels is None:
        return {"A": list(range(size))}
    if not isinstance(labels, np.ndarray):
        raise TypeError("sample_classes must be a one-dimensional NumPy array")
    if labels.shape != (size,):
        raise ValueError(
            "sample_classes must contain one label per column, "
            f"expected shape ({size},), got {labels.shape}"
        )

    groups: dict[Hashable, list[int]] = {}
    for index, label in enumerate(labels):
        if (
            label is None
            or np.ma.is_masked(label)
            or (isinstance(label, (str, bytes)) and not label.strip())
            or (
                isinstance(label, (float, complex, np.inexact))
                and np.isnan(label)
            )
            or (
                isinstance(label, (np.datetime64, np.timedelta64))
                and np.isnat(label)
            )
        ):
            raise ValueError(f"sample_classes[{index}] is missing")
        try:
            groups.setdefault(label, []).append(index)
        except TypeError as exc:
            raise TypeError(
                f"sample_classes[{index}] must be hashable"
            ) from exc
    return groups


def validate_choice(value: object, choices: object, *, name: str) -> None:
    """Reject strings outside a ``Literal`` alias before any computation."""
    options = get_args(choices)
    if not isinstance(value, str) or value not in options:
        listed = ", ".join(map(repr, options))
        raise ValueError(f"Invalid {name} {value!r}. Use one of {listed}.")


def missing_policy(use: str, *, name: str = "use") -> str:
    """Resolve a full policy name or an unambiguous prefix as in R."""
    policies = (
        "everything",
        "all.obs",
        "complete.obs",
        "pairwise.complete.obs",
    )
    if isinstance(use, str):
        matches = [policy for policy in policies if policy.startswith(use)]
        if len(matches) == 1:
            return matches[0]
    raise ValueError(
        f"Invalid {name} {use!r}. Choose from {', '.join(policies)}."
    )


def inference_options(
    method: object, alternative: object, continuity: object
) -> bool:
    """Check the p-value options together and return the continuity flag."""
    validate_choice(method, Method, name="method")
    validate_choice(alternative, Alternative, name="alternative")
    corrected = boolean_option(continuity, name="continuity")
    if corrected and method == "exact":
        raise ValueError(
            "The exact test does not support continuity correction. "
            "Use method 'auto' or 'asymptotic', or disable continuity."
        )
    return corrected


def column_index(
    value: object,
    size: int,
    *,
    name: str = "include_only",
    parse_text: bool = False,
    allow_float: bool = True,
) -> int:
    """Resolve one sample position using NumPy's negative indexing rules."""
    message = f"Invalid {name} {value!r}. Use an integer column index."
    if parse_text and isinstance(value, str):
        try:
            index = int(value)
        except ValueError as exc:
            raise ValueError(message) from exc
    elif allow_float and isinstance(value, (float, np.floating)):
        if not value.is_integer():
            raise ValueError(message)
        index = int(value)
    elif isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.timedelta64)
    ):
        index = int(value)
    else:
        raise TypeError(message)

    if not -size <= index < size:
        raise IndexError(
            f"{name} index {index} out of bounds for {size} columns"
        )
    return index + size if index < 0 else index


def missing_markers(
    values: Markers | str, *, parse_text: bool = False
) -> tuple[Marker, ...]:
    """Validate all markers before masking, preserving integer precision."""
    if parse_text and isinstance(values, str):
        if values in ("None", ""):
            return ()
        try:
            return tuple(float(token) for token in values.split(","))
        except ValueError as exc:
            raise ValueError(
                f"Invalid --replace {values!r}. Use comma-separated numbers."
            ) from exc

    message = "global_na must be an iterable of numeric markers"
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(message)
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ValueError(
            f"global_na must be one-dimensional, got shape {values.shape}"
        )
    try:
        iterator = iter(values)
    except TypeError as exc:
        raise TypeError(message) from exc

    markers = []
    for index, marker in enumerate(iterator):
        if isinstance(marker, (bool, np.timedelta64)) or not isinstance(
            marker, (int, float, np.integer, np.floating)
        ):
            raise TypeError(
                f"global_na[{index}] must be an integer or floating-point "
                f"scalar, got {type(marker).__name__}"
            )
        markers.append(marker)
    return tuple(markers)


def boolean_option(
    value: object, *, name: str, parse_text: bool = False
) -> bool:
    """Accept boolean scalars and optionally parse their CLI spellings."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if parse_text and isinstance(value, str):
        if value in ("True", "False"):
            return value == "True"
        raise ValueError(f"Invalid {name} {value!r}. Use True or False.")
    raise TypeError(f"{name} must be a boolean, got {type(value).__name__}")


def positive_count(value: SupportsIndex, *, name: str) -> int:
    """Accept integer counts without rounding or treating booleans as counts."""
    message = f"Invalid {name} {value!r}. Use a positive integer."
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(message)
    try:
        count = operator.index(value)
    except TypeError as exc:
        raise TypeError(message) from exc
    if count < 1:
        raise ValueError(message)
    return count


def count_or_keyword(
    value: SupportsIndex | str,
    keyword: _Keyword,
    *,
    name: str,
    parse_text: bool = False,
) -> int | _Keyword:
    """Accept a positive count or ``keyword``, optionally parsing CLI text."""
    if not isinstance(value, str):
        return positive_count(value, name=name)
    if value == keyword:
        return keyword
    message = (
        f"Invalid {name} {value!r}. Use a positive integer or {keyword!r}."
    )
    if not parse_text:
        raise ValueError(message)
    try:
        count = int(value)
    except ValueError as exc:
        raise ValueError(message) from exc
    return positive_count(count, name=name)
