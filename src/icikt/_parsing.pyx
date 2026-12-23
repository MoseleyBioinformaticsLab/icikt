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
"""Convert delimited text fields to floating-point observations.

The command line splits each row of the input file into fields and passes
them to ``append_fields()``, which appends the numbers to one growing buffer.
Its errors name the row and column of the invalid field.
"""

cimport cython
from cpython cimport array
from libc.math cimport isinf, NAN


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline bint _is_padded(str field) noexcept:
    """Check whether removing surrounding whitespace could change a field.

    Args:
        field: Text read from a single cell.

    Returns:
        False if the field is empty or both ends are ASCII characters
        from "!" through "~". True if either end is a space, a control
        character or a non-ASCII character.
    """
    cdef Py_ssize_t size = len(field)

    if not size:
        return False
    return not ("!" <= field[0] <= "~" and "!" <= field[size - 1] <= "~")


@cython.boundscheck(False)
@cython.wraparound(False)
def append_fields(
    list fields not None,
    set missing not None,
    array.array values not None,
    Py_ssize_t row,
    Py_ssize_t column,
):
    """Append one row of numbers and missing entries to a float64 buffer.

    Args:
        fields: Text fields in column order.
        missing: Exact tokens to store as NaN after stripping whitespace.
        values: Array with type code "d" and no exported buffers. Resized
            in place with amortized growth.
        row: File row to report in errors.
        column: File column of the first field.

    Raises:
        TypeError: If the array does not hold doubles or a field is not text.
        ValueError: If a field is not a number or a finite number overflows.
            The contents of values are then unspecified.
        MemoryError: If the array cannot grow.

    Notes:
        Numbers follow float(), including Unicode digits and underscores.
        Only "inf" and "infinity" (case-insensitive, with optional sign)
        may produce infinity. Skip str.strip() when both ends are
        printable, non-space ASCII characters. Conversion requires the GIL.

    Examples:
        >>> import array
        >>> from icikt import _parsing
        >>> values = array.array("d")
        >>> _parsing.append_fields(["1.5", " NA "], {"NA"}, values, 1, 1)
        >>> values
        array('d', [1.5, nan])
    """
    cdef:
        Py_ssize_t j, count = len(fields), offset = len(values)
        double number
        str field, token

    if values.typecode != "d":
        raise TypeError("expected an array of doubles")
    array.resize_smart(values, offset + count)
    for j in range(count):
        field = fields[j]
        if field is None:
            raise TypeError("expected text fields")
        token = field.strip() if _is_padded(field) else field
        if token in missing:
            number = NAN
        else:
            try:
                number = float(token)
            except ValueError as exc:
                raise ValueError(
                    f"Expected a number at row {row}, column {column + j}, "
                    f"got {field!r}."
                ) from exc
            if isinf(number) and token.lower().lstrip("+-") not in (
                "inf",
                "infinity",
            ):
                raise ValueError(
                    f"Overflow at row {row}, column {column + j}. "
                    f"Got {field!r}."
                )
        values.data.as_doubles[offset + j] = number
