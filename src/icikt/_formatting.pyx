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
"""Format numeric result columns for CSV output.

The command line uses ``format_rows()`` for correlation and completeness
matrices and long tables. Finite floats use Python's ``"%.18e"`` format
with 19 significant digits, enough to round-trip float64 values. Integer
counts use decimal notation and boolean flags use 0 or 1.
"""

cimport numpy as cnp
from cpython.mem cimport PyMem_Free, PyMem_Malloc
from cpython.unicode cimport PyUnicode_AsUTF8AndSize, PyUnicode_DecodeUTF8
from libc.math cimport fabs, frexp, isfinite, ldexp, signbit
from libc.stdint cimport int64_t, uint32_t, uint64_t
from libc.string cimport memcpy, strlen

cdef extern from "Python.h":
    char* PyOS_double_to_string(
        double value, char code, int precision, int flags, int* kind
    ) except NULL

cdef enum:
    _FIELD_BYTES = 28
    _MAX_POWER = 27

cdef uint64_t _LOW = 1000000000000000000ULL
cdef uint64_t _HIGH = 10000000000000000000ULL
cdef uint64_t[_MAX_POWER + 1] _FIVES

cdef struct _Column:
    const char* data
    Py_ssize_t stride
    int kind


cdef int _fill_powers() except -1:
    """Precompute the powers of five that fit in an unsigned 64-bit integer.

    Returns:
        Zero after filling the module's table.
    """
    cdef int k

    _FIVES[0] = 1
    for k in range(1, _MAX_POWER + 1):
        _FIVES[k] = 5 * _FIVES[k - 1]
    return 0


_fill_powers()


cdef inline uint64_t _multiply(
    uint64_t first, uint64_t second, uint64_t* high
) noexcept nogil:
    """Multiply two 64-bit integers without a 128-bit compiler type.

    Args:
        first: Left factor.
        second: Right factor.
        high: Destination for the upper 64 bits of the product.

    Returns:
        The lower 64 bits of the product.
    """
    cdef:
        uint64_t mask = 0xFFFFFFFF
        uint64_t a = first >> 32, b = first & mask
        uint64_t c = second >> 32, d = second & mask
        uint64_t low = b * d
        uint64_t left = a * d + (low >> 32)
        uint64_t right = b * c + (left & mask)

    high[0] = a * c + (left >> 32) + (right >> 32)
    return (right << 32) | (low & mask)


cdef inline uint64_t _round_digits(double value, int* exponent) noexcept nogil:
    """Round a positive double to 19 significant decimal digits.

    Args:
        value: Positive finite number.
        exponent: Destination for the decimal exponent of the first digit.

    Returns:
        A 19-digit integer, or zero to request Python's formatter if
        the estimated or corrected decimal exponent is outside -9 to 18.

    Notes:
        Write the value as m * 2**e with an integer m below 2**53. For
        decimal exponent d and k = 18 - d, the digits are the rounded
        value of m * 5**k * 2**(e + k). The product is exact because
        5**27 fits in 64 bits. The digits lie between 2**59 and 2**64
        and the product is below 2**116, so the final right shift is
        less than 64 bits. Ties round to even, as in Python.
        The binary exponent gives d or d - 1 for every double in range,
        so digits of 10**19 or more select the next exponent. Rounding up
        never reaches 10**19, because no double in range lies close
        enough below a power of ten.
    """
    cdef:
        int binary, power, shift, decimal
        uint64_t mantissa, high = 0, low, digits, rest, half

    mantissa = <uint64_t>ldexp(frexp(value, &binary), 53)
    decimal = ((binary + 4095) * 1233 >> 12) - 1233
    while True:
        power = 18 - decimal
        if power < 0 or power > _MAX_POWER:
            return 0
        low = _multiply(mantissa, _FIVES[power], &high)
        shift = 53 - binary - power
        rest = half = 0
        if shift <= 0:
            digits = low << -shift
        elif high >> shift:
            decimal += 1
            continue
        else:
            digits = (high << (64 - shift)) | (low >> shift)
            half = 1ULL << (shift - 1)
            rest = low & ((half << 1) - 1)
        if digits < _HIGH:
            break
        decimal += 1
    if half and (rest > half or (rest == half and digits & 1)):
        digits += 1
    exponent[0] = decimal
    return digits


cdef inline char* _write_digits(
    char* output, uint32_t value, int count
) noexcept nogil:
    """Write an integer with leading zeros.

    Args:
        output: Buffer with room for count bytes.
        value: Integer with at most count decimal digits.
        count: Exact number of digits to write.

    Returns:
        The address after the last digit.
    """
    cdef int i

    for i in range(count - 1, -1, -1):
        output[i] = 48 + value % 10
        value //= 10
    return output + count


cdef inline char* _write_integer(char* output, int64_t value) noexcept nogil:
    """Write a signed integer without padding.

    Args:
        output: Buffer with room for 20 bytes.
        value: Integer to write.

    Returns:
        The address after the last digit.
    """
    cdef:
        char[20] digits
        uint64_t rest = <uint64_t>value
        int count = 0

    if value < 0:
        output[0] = b"-"
        output += 1
        rest = 0 - rest
    while True:
        digits[count] = 48 + rest % 10
        count += 1
        rest //= 10
        if not rest:
            break
    while count:
        count -= 1
        output[0] = digits[count]
        output += 1
    return output


cdef inline char* _write_double(char* output, double value) except NULL:
    """Write the same bytes as Python's "%.18e" format.

    Args:
        output: Buffer with room for 26 bytes.
        value: Any double, including NaN, infinities and signed zero.

    Returns:
        The address after the last byte.

    Raises:
        MemoryError: If Python's formatter cannot allocate its result.
    """
    cdef:
        int exponent = 0
        uint64_t digits = 0
        char* text
        size_t size

    if value != 0 and isfinite(value):
        digits = _round_digits(fabs(value), &exponent)
    if value != 0 and not digits:
        text = PyOS_double_to_string(value, b"e", 18, 0, NULL)
        size = strlen(text)
        memcpy(output, text, size)
        PyMem_Free(text)
        return output + size
    if signbit(value):
        output[0] = b"-"
        output += 1
    output[0] = 48 + <int>(digits // _LOW)
    output[1] = b"."
    digits %= _LOW
    _write_digits(output + 2, digits // 1000000000, 9)
    _write_digits(output + 11, digits % 1000000000, 9)
    output[20] = b"e"
    output[21] = b"-" if exponent < 0 else b"+"
    return _write_digits(output + 22, abs(exponent), 2)


def format_rows(
    list labels not None,
    list columns not None,
    Py_ssize_t start,
    str end not None,
):
    """Join labels and numeric columns into comma-separated rows.

    Args:
        labels: Text written verbatim before the first number of each row,
            including its delimiter if nonempty.
        columns: One-dimensional, aligned, native float64, intp or boolean
            arrays in output order. Strided and read-only arrays are valid.
        start: Position of the first row in every column.
        end: Line terminator.

    Returns:
        One row per label. Floating-point numbers match Python's "%.18e"
        format. Integers are decimal and booleans are 0 or 1.

    Raises:
        TypeError: If a label is not text or a column is unaligned,
            nonnative or has an unsupported dtype.
        ValueError: If there are no columns, start is negative, or a
            column has the wrong dimension or too few values.
        MemoryError: If the text buffer cannot be allocated.

    Notes:
        The integer conversion handles decimal exponents from -9 to 18
        when the initial estimate also falls in that range. Other finite
        nonzero values use Python's formatter. Buffer space grows with
        the number of fields and the encoded text length.

    Examples:
        >>> from icikt import _formatting
        >>> import numpy as np
        >>> columns = [np.array([0.5, np.nan]), np.array([True, False])]
        >>> _formatting.format_rows(["a,", "b,"], columns, 0, "\\n")
        'a,5.000000000000000000e-01,1\\nb,nan,0\\n'
    """
    cdef:
        Py_ssize_t height = len(labels), width = len(columns)
        Py_ssize_t i, j, size, tail_size, capacity = 0
        int kind
        cnp.ndarray values
        _Column* fields = NULL
        char* buffer = NULL
        char* output
        const char* text
        const char* source
        const char* tail
        str label, rows

    if not width or start < 0:
        raise ValueError("expected numeric columns and a nonnegative row")
    tail = PyUnicode_AsUTF8AndSize(end, &tail_size)
    for label in labels:
        if label is None:
            raise TypeError("expected text labels")
        PyUnicode_AsUTF8AndSize(label, &size)
        capacity += size + tail_size
    capacity += height * width * _FIELD_BYTES + 1
    try:
        fields = <_Column*>PyMem_Malloc(width * sizeof(_Column))
        buffer = <char*>PyMem_Malloc(capacity)
        if fields == NULL or buffer == NULL:
            raise MemoryError
        for j in range(width):
            values = columns[j]
            if (
                values is None
                or values.ndim != 1
                or values.shape[0] - start < height
            ):
                raise ValueError("expected one value per row in each column")
            kind = cnp.PyArray_TYPE(values)
            if not cnp.PyArray_ISBEHAVED_RO(values) or kind not in (
                cnp.NPY_DOUBLE, cnp.NPY_INTP, cnp.NPY_BOOL
            ):
                raise TypeError("expected native float64, intp or bool columns")
            fields[j].stride = cnp.PyArray_STRIDE(values, 0)
            fields[j].data = (
                <const char*>cnp.PyArray_DATA(values) + start * fields[j].stride
            )
            fields[j].kind = kind
        output = buffer
        for i in range(height):
            text = PyUnicode_AsUTF8AndSize(labels[i], &size)
            memcpy(output, text, size)
            output += size
            for j in range(width):
                if j:
                    output[0] = b","
                    output += 1
                source = fields[j].data + i * fields[j].stride
                if fields[j].kind == cnp.NPY_DOUBLE:
                    output = _write_double(output, (<const double*>source)[0])
                elif fields[j].kind == cnp.NPY_BOOL:
                    output[0] = b"1" if source[0] else b"0"
                    output += 1
                else:
                    output = _write_integer(
                        output, (<const cnp.intp_t*>source)[0]
                    )
            memcpy(output, tail, tail_size)
            output += tail_size
        rows = PyUnicode_DecodeUTF8(buffer, output - buffer, NULL)
    finally:
        PyMem_Free(fields)
        PyMem_Free(buffer)
    return rows
