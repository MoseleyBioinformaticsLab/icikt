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
"""Normalize explicit comparisons and generate sample pairs in matrix order."""

cimport cython
cimport numpy as cnp
from libc.stdint cimport UINT32_MAX, uint64_t

import numpy as np

from icikt import _validation


cdef struct _Cursor:
    Py_ssize_t row
    Py_ssize_t index
    Py_ssize_t offset
    Py_ssize_t diagonal
    Py_ssize_t column


@cython.boundscheck(False)
@cython.wraparound(False)
cdef int _fill(
    cnp.intp_t[:, ::1] output,
    Py_ssize_t size,
    const cnp.intp_t[::1] columns,
    _Cursor* cursor,
) except -1 nogil:
    """Fill one batch and save the position of the next pair.

    Args:
        output: Fresh two-row array with one column per requested pair.
        size: Number of samples.
        columns: Sorted selection or None for all samples.
        cursor: Private position of this iterator in the upper triangle
            and the trailing diagonal, initially all zeros.

    Returns:
        Zero on success.

    Raises:
        ValueError: If a selected row is invalid or the batch requests
            more pairs than remain.
    """
    cdef:
        Py_ssize_t count = size if columns is None else columns.shape[0]
        Py_ssize_t row = cursor.row, index = cursor.index
        Py_ssize_t offset = cursor.offset, diagonal = cursor.diagonal
        Py_ssize_t length = output.shape[1], used = 0
        Py_ssize_t column = cursor.column, width, take, k

    while used < length and index < count:
        if offset == 0:
            column = index if columns is None else columns[index]
        if column < row or column >= size:
            raise ValueError("invalid selected column order")
        if row < column:
            width = count - index
            while row < column and used < length:
                output[0, used] = row
                output[1, used] = columns[index + offset]
                used += 1
                offset += 1
                if offset == width:
                    row += 1
                    offset = 0
        else:
            width = size - row - 1
            take = min(length - used, width - offset)
            for k in range(take):
                output[0, used + k] = row
                output[1, used + k] = row + 1 + offset + k
            used += take
            offset += take
            if offset == width:
                index += 1
                row += 1
                offset = 0
    if length - used > count - diagonal:
        raise ValueError("too many pairs requested")
    for k in range(used, length):
        column = diagonal if columns is None else columns[diagonal]
        output[0, k] = column
        output[1, k] = column
        diagonal += 1
    cursor[0] = _Cursor(row, index, offset, diagonal, column)
    return 0


def sample_batches(
    Py_ssize_t size,
    const cnp.intp_t[::1] columns,
    total,
    Py_ssize_t limit,
):
    """Enumerate pairs touching at least one selected sample.

    Args:
        size: Number of samples in the matrix.
        columns: Sorted, distinct selected indices, or None for every
            sample. The caller keeps this vector unchanged during iteration.
        total: Number of pairs to emit, including any selected diagonal.
            This Python integer can exceed the platform index range.
        limit: Maximum number of pairs per batch.

    Yields:
        Independent two-row intp arrays of left and right sample indices.
        Off-diagonal pairs follow upper triangle order, then self-pairs
        follow sample order.

    Raises:
        ValueError: If the batch limit is nonpositive or the requested
            count exceeds the available pairs, or a selected column
            is encountered out of order or outside the matrix.
        MemoryError: If a batch cannot be allocated.

    Notes:
        A selected row visits every later sample. An unselected row
        visits only the remaining selected samples. The row and offset
        resume at batch boundaries, so traversal takes O(total) time
        and O(limit) working space without a full triangle or mask.

    Examples:
        >>> from icikt import _pairs
        >>> [b.tolist() for b in _pairs.sample_batches(3, None, 3, 2)]
        [[[0, 0], [1, 2]], [[1], [2]]]
    """
    cdef:
        _Cursor cursor = _Cursor(0, 0, 0, 0, 0)
        Py_ssize_t length
        cnp.intp_t[:, ::1] output

    if limit <= 0:
        raise ValueError("expected a positive batch limit")
    while total > 0:
        length = min(limit, total)
        batch = np.empty((2, length), dtype=np.intp)
        output = batch
        with nogil:
            _fill(output, size, columns, &cursor)
        output = None
        total -= length
        yield batch


@cython.boundscheck(False)
@cython.wraparound(False)
cdef cnp.ndarray _positions(cnp.ndarray values, Py_ssize_t size):
    """Validate one side of a selection before broadcasting.

    Args:
        values: One-dimensional array of sample indices.
        size: Number of samples.

    Returns:
        A new intp vector of nonnegative sample indices.

    Raises:
        TypeError: If a position is not an integer.
        IndexError: If an index falls outside the sample axis.
        MemoryError: If the index vectors cannot be allocated.

    Notes:
        Compare against the bounds before narrowing to intp. Unsigned
        values that become negative on conversion to int64 exceed the
        largest possible sample index and cannot denote relative indices.
    """
    cdef:
        Py_ssize_t i, count = values.shape[0]
        cnp.int64_t index
        const cnp.int64_t[:] source
        cnp.intp_t[::1] output
        bint unsigned = cnp.PyArray_ISUNSIGNED(values)

    result = np.empty(count, dtype=np.intp)
    output = result
    if cnp.PyArray_ISINTEGER(values):
        if (
            cnp.PyArray_TYPE(values) != cnp.NPY_INT64
            or not cnp.PyArray_ISBEHAVED_RO(values)
        ):
            values = np.array(values, dtype=np.int64, copy=True)
        source = values
        with nogil:
            for i in range(count):
                index = source[i]
                if index >= size or index < -size or (unsigned and index < 0):
                    raise IndexError(
                        f"include_only index out of bounds for {size} columns"
                    )
                output[i] = index + size if index < 0 else index
    else:
        for i in range(count):
            value = values[i]
            if type(value) is int and -size <= value < size:
                output[i] = value + size if value < 0 else value
            else:
                output[i] = _validation.column_index(
                    value, size, allow_float=False
                )
    return result


cdef object _wide_pairs(left, right, bint include_diagonal):
    """Order pairs when sample positions need more than 32 bits.

    Args:
        left: Validated first indices.
        right: Validated second indices, broadcastable with left.
        include_diagonal: Whether self-comparisons are allowed.

    Returns:
        Two rows of distinct indices in comparison order, or None
        for a disallowed self-comparison.

    Raises:
        MemoryError: If sorting or gathering pairs exhausts memory.
    """
    first = np.minimum(left, right)
    second = np.maximum(left, right)
    diagonal = first == second
    if not include_diagonal and diagonal.any():
        return None
    order = np.lexsort((second, first, diagonal))
    pairs = np.stack((first[order], second[order]))
    if order.size < 2:
        return pairs
    distinct = np.any(pairs[:, 1:] != pairs[:, :-1], axis=0)
    return pairs[:, np.r_[True, distinct]]


@cython.boundscheck(False)
@cython.wraparound(False)
def explicit_pairs(
    Py_ssize_t size,
    cnp.ndarray first not None,
    cnp.ndarray second not None,
    bint include_diagonal,
):
    """Normalize explicit pairs, sort them and remove duplicates.

    Args:
        size: Number of samples.
        first: One-dimensional first indices, possibly negative.
        second: Corresponding second indices. Either side can contain
            one element to pair with every element on the other side.
        include_diagonal: Whether self-comparisons are allowed.

    Returns:
        A two-row intp array with each requested unordered pair once,
        or None if a self-comparison is disallowed.

    Raises:
        ValueError: If the sample count or input shapes are invalid.
        TypeError: If an index is not an integer.
        IndexError: If an index is outside the sample axis.
        MemoryError: If normalization or sorting exhausts memory.

    Notes:
        For up to 2**32 samples the smaller index fits in the upper
        32 bits of a key. The largest possible index cannot be the
        smaller member of a distinct pair, so it marks self-pairs.
        The lower bits hold the larger index or the diagonal position.
        Already ordered keys take linear time. Sorting arbitrary keys
        takes O(n log n) time and the working space is O(n).

    Examples:
        >>> import numpy as np
        >>> from icikt import _pairs
        >>> a, b = np.array([-1, 1, 0]), np.array([2, 0, 1])
        >>> _pairs.explicit_pairs(3, a, b, True).tolist()
        [[0, 2], [1, 2]]
    """
    cdef:
        Py_ssize_t n, m, count, i, distinct = 0
        const cnp.intp_t[::1] left, right
        cnp.intp_t[:, ::1] pairs
        uint64_t[::1] keys
        uint64_t a, b, key, previous = 0
        bint ordered = True

    if size < 0 or first.ndim != 1 or second.ndim != 1:
        raise ValueError("expected a sample count and two index vectors")
    n, m = first.shape[0], second.shape[0]
    if n != m and min(n, m) != 1:
        raise ValueError("expected matching indices or a single partner")
    if n == 0:
        return np.empty((2, 0), dtype=np.intp)
    x = _positions(first, size)
    y = _positions(second, size)
    if <uint64_t>size > <uint64_t>UINT32_MAX + 1:
        return _wide_pairs(x, y, include_diagonal)
    left, right = x, y
    count = max(n, m)
    packed = np.empty(count, dtype=np.uint64)
    keys = packed
    with nogil:
        for i in range(count):
            a = left[0 if n == 1 else i]
            b = right[0 if m == 1 else i]
            if a == b:
                if not include_diagonal:
                    with gil:
                        return None
                a = UINT32_MAX
            elif a > b:
                a, b = b, a
            key = (a << 32) | b
            ordered &= key >= previous
            keys[i] = key
            previous = key
    left = right = None
    del x, y
    if not ordered:
        packed.sort()
    with nogil:
        for i in range(count):
            key = keys[i]
            if distinct == 0 or key != keys[distinct - 1]:
                keys[distinct] = key
                distinct += 1
    result = np.empty((2, distinct), dtype=np.intp)
    pairs = result
    with nogil:
        for i in range(distinct):
            a = keys[i] >> 32
            b = keys[i] & UINT32_MAX
            pairs[0, i] = b if a == UINT32_MAX else a
            pairs[1, i] = b
    return result


@cython.boundscheck(False)
@cython.wraparound(False)
def pair_uses(Py_ssize_t size, const cnp.intp_t[:, :] pairs not None):
    """Count selected partners in one pass over explicit pairs.

    Args:
        size: Number of samples.
        pairs: Two rows of normalized sample indices, one pair per column.

    Returns:
        One intp count per sample, counting each diagonal only once.

    Raises:
        ValueError: If the sample count or pair shape is invalid.
        IndexError: If a sample position is out of bounds.
        MemoryError: If the counts cannot be allocated.

    Examples:
        >>> import numpy as np
        >>> from icikt import _pairs
        >>> pairs = np.array([[0, 1], [1, 1]], dtype=np.intp)
        >>> _pairs.pair_uses(3, pairs).tolist()
        [1, 2, 0]
    """
    cdef:
        Py_ssize_t i, a, b
        cnp.intp_t[::1] counts

    if size < 0 or pairs.shape[0] != 2:
        raise ValueError("expected a sample count and two rows of indices")
    result = np.zeros(size, dtype=np.intp)
    counts = result
    with nogil:
        for i in range(pairs.shape[1]):
            a = pairs[0, i]
            b = pairs[1, i]
            if a < 0 or a >= size or b < 0 or b >= size:
                raise IndexError("sample index out of bounds")
            counts[a] += 1
            if a != b:
                counts[b] += 1
    return result
