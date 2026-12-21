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
"""Generate bounded batches of sample pairs in matrix order."""

cimport cython
cimport numpy as cnp

import numpy as np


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
