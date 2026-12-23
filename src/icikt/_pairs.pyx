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
"""Select sample pairs and assemble results in matrix or table order.

``sample_batches()``, ``explicit_pairs()``, ``pair_uses()`` and
``pair_labels()`` implement the pair selection in ``_selection``.
``store_ici()``, ``scalar_batch()`` and the ``CorrelationOutput`` class, which
other extensions import, write statistics to square matrices or table columns.
``repeat_labels()`` and ``labeled_matrix()`` convert between the two layouts
for ``_reshape``.
"""

cimport cython
cimport numpy as cnp
from cpython.pyport cimport PY_SSIZE_T_MAX
from cpython.ref cimport Py_INCREF
from cpython.tuple cimport PyTuple_New, PyTuple_SET_ITEM
from libc.math cimport fmax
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
    Py_ssize_t length,
    Py_ssize_t size,
    const cnp.intp_t[::1] columns,
    _Cursor* cursor,
) except -1 nogil:
    """Fill one batch and save the position of the next pair.

    Args:
        output: Two-row buffer with room for the requested pairs.
        length: Number of columns to fill, at most the buffer width.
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
        Py_ssize_t used = 0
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
        Off-diagonal pairs traverse the upper triangle row by row.
        Self-comparisons follow in sample order.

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
            _fill(output, length, size, columns, &cursor)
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
        A two-row array with one distinct unordered pair per column,
        or None for a disallowed self-comparison.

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


cdef inline void _set_label(
    tuple output, Py_ssize_t index, object label
) noexcept:
    """Give a new tuple its own reference to an existing sample label.

    Args:
        output: Unpublished tuple allocated by PyTuple_New.
        index: In-bounds slot that has never been filled.
        label: Sample identifier borrowed from the input tuple.

    Returns:
        No value. PyTuple_SET_ITEM takes ownership of the new reference.
    """
    Py_INCREF(label)
    PyTuple_SET_ITEM(output, index, label)


@cython.boundscheck(False)
@cython.wraparound(False)
def pair_labels(
    tuple samples not None,
    Py_ssize_t count,
    Py_ssize_t limit,
    const cnp.intp_t[::1] columns=None,
    const cnp.intp_t[:, :] explicit=None,
    bint relative_diagonal=False,
):
    """Build both label columns of a long table in comparison order.

    Args:
        samples: Original sample identifiers in matrix order.
        count: Number of selected comparisons before relative counts.
        limit: Maximum number of pairs in the temporary index buffer.
        columns: Sorted selection or None for all samples.
        explicit: Optional two-row array containing all selected pairs.
            When supplied, read its indices directly instead of generating
            pairs from columns.
        relative_diagonal: Append every sample to both tuples for the
            relative counts in an ICI Kendall table.

    Returns:
        Two equally sized tuples referring to the original sample labels.

    Raises:
        ValueError: If the requested count, selection or limit is invalid.
        IndexError: If a pair refers to an unknown sample.
        OverflowError: If the final length exceeds the platform index range.
        MemoryError: If allocation of the tuples or index buffer fails.

    Notes:
        Fill both tuples in one pass. Generating implicit pairs uses
        O(min(count, limit)) temporary space. Explicit pairs need no
        additional index storage. Label references require the GIL.

    Examples:
        >>> from icikt import _pairs
        >>> _pairs.pair_labels(("a", "b", "c"), 3, 2)
        (('a', 'a', 'b'), ('b', 'c', 'c'))
    """
    cdef:
        Py_ssize_t size = len(samples), offset = 0
        Py_ssize_t extra = size if relative_diagonal else 0
        Py_ssize_t length, i, j, k
        _Cursor cursor = _Cursor(0, 0, 0, 0, 0)
        cnp.intp_t[:, ::1] buffer
        const cnp.intp_t[:, :] indices
        tuple first, second

    if count < 0 or limit <= 0:
        raise ValueError("expected nonnegative count and positive batch limit")
    if count > PY_SSIZE_T_MAX - extra:
        raise OverflowError("too many sample labels")
    if explicit is not None and (
        explicit.shape[0] != 2 or explicit.shape[1] != count
    ):
        raise ValueError("expected one pair per comparison")
    if not count:
        return (samples, samples) if relative_diagonal else ((), ())
    if explicit is None:
        buffer = np.empty((2, min(count, limit)), dtype=np.intp)
        indices = buffer
    else:
        indices = explicit

    first = PyTuple_New(count + extra)
    second = PyTuple_New(count + extra)
    while offset < count:
        if explicit is None:
            length = min(limit, count - offset)
            with nogil:
                _fill(buffer, length, size, columns, &cursor)
        else:
            length = count
        for k in range(length):
            i = indices[0, k]
            j = indices[1, k]
            if i < 0 or i >= size or j < 0 or j >= size:
                raise IndexError("sample index out of bounds")
            _set_label(first, offset + k, samples[i])
            _set_label(second, offset + k, samples[j])
        offset += length
    for i in range(extra):
        _set_label(first, count + i, samples[i])
        _set_label(second, count + i, samples[i])
    return first, second


def repeat_labels(tuple labels not None, Py_ssize_t count):
    """Repeat each label for all cells in one matrix column.

    Args:
        labels: Column identifiers in matrix order.
        count: Number of rows in the matrix.

    Returns:
        A tuple holding count consecutive references to each label.

    Raises:
        ValueError: If count is negative.
        OverflowError: If the final length exceeds the platform index range.
        MemoryError: If allocation of the tuple fails.

    Examples:
        >>> from icikt import _pairs
        >>> _pairs.repeat_labels(("a", "b"), 2)
        ('a', 'a', 'b', 'b')
    """
    cdef:
        Py_ssize_t i, k, offset = 0, size = len(labels)
        tuple output
        object label

    if count < 0:
        raise ValueError("expected a nonnegative row count")
    if size and count > PY_SSIZE_T_MAX // size:
        raise OverflowError("too many sample labels")
    if not size or not count:
        return ()
    output = PyTuple_New(size * count)
    for i in range(size):
        label = labels[i]
        for k in range(count):
            _set_label(output, offset + k, label)
        offset += count
    return output


@cython.boundscheck(False)
@cython.wraparound(False)
def labeled_matrix(
    tuple first not None,
    tuple second not None,
    const double[:] values not None,
    dict rows not None,
    dict columns not None,
    bint mirror,
):
    """Place labeled values into a new matrix and check for repeated cells.

    Args:
        first: Row label of each value.
        second: Column label of each value.
        values: One value per pair of labels.
        rows: Unique row labels mapped to consecutive positions from zero.
        columns: Unique column labels mapped in the same way.
        mirror: Copy each value to its reverse cell unless the input
            supplies that cell. Requires the same labels on both axes.

    Returns:
        A float64 matrix with NaN in every cell left unfilled.

    Raises:
        ValueError: If the inputs differ in length, a mirrored matrix is
            not square, or an ordered pair of labels is repeated.
        KeyError: If a label is missing from its axis.
        IndexError: If a mapped position lies outside the matrix.

    Notes:
        Takes expected O(n + r*c) time for n values, r rows and c columns.
        One byte per cell marks supplied values. An explicit value replaces
        an earlier mirrored copy, so the result does not depend on input
        order. Runs of the same label object need a single dictionary
        lookup. Label comparisons require the GIL.

    Examples:
        >>> from icikt import _pairs
        >>> import numpy as np
        >>> index = {"a": 0, "b": 1}
        >>> _pairs.labeled_matrix(
        ...     ("a",), ("b",), np.array([0.5]), index, index, True
        ... ).tolist()
        [[nan, 0.5], [0.5, nan]]
    """
    cdef:
        Py_ssize_t height = len(rows), width = len(columns)
        Py_ssize_t count = len(first), i = 0, j = 0, k
        double[:, ::1] output
        unsigned char[:, ::1] supplied
        object row, column, last_row = None, last_column = None

    if len(second) != count or values.shape[0] != count:
        raise ValueError("expected two labels per value")
    if mirror and height != width:
        raise ValueError("expected the same labels on both axes")
    result = np.full((height, width), np.nan)
    output = result
    supplied = np.zeros((height, width), dtype=np.uint8)
    for k in range(count):
        row = first[k]
        column = second[k]
        if not k or row is not last_row:
            i = rows[row]
            last_row = row
        if not k or column is not last_column:
            j = columns[column]
            last_column = column
        if i < 0 or i >= height or j < 0 or j >= width:
            raise IndexError("label position out of bounds")
        if supplied[i, j]:
            raise ValueError("Repeated ordered pair in s1 and s2")
        supplied[i, j] = True
        output[i, j] = values[k]
        if mirror and not supplied[j, i]:
            output[j, i] = values[k]
    return result


@cython.wraparound(False)
def store_ici(
    const cnp.intp_t[:, :] pairs not None,
    list statistics not None,
    raw,
    pvalue,
    tau_max,
    completeness,
    compared,
    double maximum,
    Py_ssize_t offset,
):
    """Write one batch of ICI Kendall statistics into the result arrays.

    Args:
        pairs: Two rows of sample indices in comparison order.
        statistics: One tuple of tau-b, p-value, upper bound on tau-b
            and completeness per column of pairs.
        raw: Writable square matrix or long column for unscaled tau.
        pvalue: Matching output for the p-value of each comparison.
        tau_max: Matching output for the upper bound on tau.
        completeness: Fraction of retained features observed in both
            samples, in the same layout.
        compared: Matching boolean output marking all computed pairs.
        maximum: Largest defined bound in earlier batches, initially NaN.
        offset: First destination row for a table. Ignored for matrices.

    Returns:
        The largest defined bound across all batches so far, or NaN if
        every bound was undefined.

    Raises:
        ValueError: If the batch and statistics differ in length, the
            index array lacks two rows or the table has too few rows.
        IndexError: If a sample index lies outside a destination matrix.

    Notes:
        Matrix writes include both triangles. Table writes follow the
        input order. Skipped cells and relative diagonals are untouched.
        Unpacking the Python tuples requires the GIL. Each batch takes
        linear time and constant extra space.

    Examples:
        >>> from icikt import _pairs
        >>> import numpy as np
        >>> indices = np.array([[0], [1]], dtype=np.intp)
        >>> outputs = np.zeros((4, 2, 2))
        >>> mask = np.zeros((2, 2), dtype=bool)
        >>> _pairs.store_ici(indices, [(0.5, 0.2, 0.8, 1.0)],
        ...                  *outputs, mask, np.nan, 0)
        0.8
        >>> mask.tolist()
        [[False, True], [True, False]]
    """
    cdef:
        Py_ssize_t k, i, j, count = len(statistics)
        bint matrix = raw.ndim == 2
        double tau, probability, bound, fraction
        double[:, :] raw_mat, p_mat, max_mat, complete_mat
        cnp.npy_bool[:, :] mask
        double[:] raw_col, p_col, max_col, complete_col
        cnp.npy_bool[:] compared_col

    if pairs.shape[0] != 2 or pairs.shape[1] != count:
        raise ValueError("expected one pair per comparison")
    if matrix:
        raw_mat, p_mat, max_mat = raw, pvalue, tau_max
        complete_mat, mask = completeness, compared
    else:
        raw_col, p_col, max_col = raw, pvalue, tau_max
        complete_col, compared_col = completeness, compared
        if offset < 0 or offset > raw_col.shape[0] - count:
            raise ValueError("batch does not fit in the result table")

    for k in range(count):
        tau, probability, bound, fraction = statistics[k]
        maximum = fmax(maximum, bound)
        if matrix:
            i, j = pairs[0, k], pairs[1, k]
            raw_mat[i, j] = raw_mat[j, i] = tau
            p_mat[i, j] = p_mat[j, i] = probability
            max_mat[i, j] = max_mat[j, i] = bound
            complete_mat[i, j] = complete_mat[j, i] = fraction
            mask[i, j] = mask[j, i] = True
        else:
            i = offset + k
            raw_col[i] = tau
            p_col[i] = probability
            max_col[i] = bound
            complete_col[i] = fraction
            compared_col[i] = True
    return maximum


@cython.final
cdef class CorrelationOutput:
    """Write ordinary tests into disjoint matrix or table buffers.

    Args:
        size: Number of input samples.
        length: Number of pairs in this batch.
        coefficients: Square float64 matrix of sample correlations or
            a contiguous slice of the coefficient column.
        pvalues: Matching float64 output for probabilities.
        counts: Matching native integer output for observation counts.
        compared: Optional boolean matrix marking selected pairs.

    Raises:
        ValueError: If the outputs do not match the layout or dimensions.
    """

    def __cinit__(
        self, Py_ssize_t size, Py_ssize_t length,
        cnp.ndarray coefficients not None, cnp.ndarray pvalues not None,
        cnp.ndarray counts not None, cnp.npy_bool[:, ::1] compared,
    ):
        """Validate output shapes before entering the comparison loop.

        Args:
            size: Number of rows and columns in each result matrix.
            length: Number of entries in each table slice.
            coefficients: Destination for coefficients.
            pvalues: Destination for probabilities.
            counts: Destination for retained feature counts per sample pair.
            compared: Selection mask for a partial matrix, else None.

        Raises:
            ValueError: If a buffer cannot hold the requested results.
        """
        self.matrix = coefficients.ndim == 2
        if self.matrix:
            self.coefficient_matrix = coefficients
            self.pvalue_matrix = pvalues
            self.count_matrix = counts
            self.compared = compared
            if (
                coefficients.shape[0] != size or coefficients.shape[1] != size
                or pvalues.shape[0] != size or pvalues.shape[1] != size
                or counts.shape[0] != size or counts.shape[1] != size
                or (compared is not None and (
                    compared.shape[0] != size or compared.shape[1] != size
                ))
            ):
                raise ValueError("expected square sample matrices")
        else:
            self.coefficients = coefficients
            self.pvalues = pvalues
            self.counts = counts
            if (
                coefficients.shape[0] != length or pvalues.shape[0] != length
                or counts.shape[0] != length or compared is not None
            ):
                raise ValueError("expected one entry per comparison")

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    cdef void store(
        self, Py_ssize_t k, Py_ssize_t i, Py_ssize_t j,
        double coefficient, double pvalue, Py_ssize_t count,
    ) noexcept nogil:
        """Record one comparison, including undefined test statistics.

        Args:
            k: Valid position in the current batch.
            i: Valid first sample index.
            j: Valid second sample index.
            coefficient: Correlation or NaN.
            pvalue: Probability or NaN.
            count: Observations retained for this pair.

        Returns:
            No value. Updates one table row or both symmetric cells.
        """
        if self.matrix:
            self.coefficient_matrix[i, j] = self.coefficient_matrix[j, i] = (
                coefficient
            )
            self.pvalue_matrix[i, j] = self.pvalue_matrix[j, i] = pvalue
            self.count_matrix[i, j] = self.count_matrix[j, i] = count
            if self.compared is not None:
                self.compared[i, j] = self.compared[j, i] = True
        else:
            self.coefficients[k] = coefficient
            self.pvalues[k] = pvalue
            self.counts[k] = count


def scalar_batch(
    const cnp.intp_t[:] first not None,
    const cnp.intp_t[:] second not None,
    coefficients,
    pvalues,
    counts,
    Py_ssize_t size,
    compare,
    compared=None,
):
    """Store ordinary comparisons that require individual Python calls.

    Args:
        first: First sample index of each comparison.
        second: Corresponding second sample indices.
        coefficients: Square float64 matrix of sample correlations or
            a contiguous slice of the coefficient column.
        pvalues: Matching float64 output for probabilities.
        counts: Matching native integer output for observation counts.
        size: Number of input samples.
        compare: Callable returning coefficient, p-value and count for
            two sample indices.
        compared: Optional boolean selection mask for matrix outputs.

    Returns:
        No value. Writes table rows or both triangles of the matrices.

    Raises:
        ValueError: If the index lengths or output shapes disagree.
        IndexError: If a sample index is outside the input.

    Notes:
        The callback retains the precision and filtering rules of the
        individual tests. Storage takes constant extra space.
    """
    cdef:
        Py_ssize_t k, i, j, count, length = first.shape[0]
        double coefficient, pvalue
        CorrelationOutput output

    if second.shape[0] != length:
        raise ValueError("expected one entry per comparison")
    output = CorrelationOutput(
        size, length, coefficients, pvalues, counts, compared
    )
    for k in range(length):
        i, j = first[k], second[k]
        if i < 0 or i >= size or j < 0 or j >= size:
            raise IndexError("sample index out of bounds")
        coefficient, pvalue, count = compare(i, j)
        output.store(k, i, j, coefficient, pvalue, count)
