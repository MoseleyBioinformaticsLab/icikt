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
"""Handle missing values, medians and censoring in sample matrices.

``default_mask()`` and ``custom_mask()`` identify entries matching numeric
markers. ``MissingCounter`` counts features marked in either sample of a pair.
Ordinary correlations use NaN masks with ``complete_rows()`` for listwise
deletion and ``complete_pair()`` for pairwise deletion. ``column_medians()``
and ``censor_counts()`` serve the left-censoring test. Rank ordering also
uses ``column_medians()`` to summarize feature ranks.
"""

cimport cython
cimport numpy as cnp
from libc.math cimport isfinite, isinf, isnan, NAN
from libc.stdint cimport uint64_t
from libc.string cimport memcmp, memcpy

import numpy as np


cdef extern from "numpy/arrayobject.h":
    ctypedef enum NPY_SELECTKIND:
        NPY_INTROSELECT

    int PyArray_Partition(
        cnp.ndarray data, cnp.ndarray kth, int axis, NPY_SELECTKIND kind
    ) except -1
    cnp.npy_intp PyArray_CountNonzero(cnp.ndarray array) except -1


ctypedef fused _Float:
    cnp.uint16_t
    float
    double
    cnp.longdouble_t


cdef inline bint _marked(_Float value) noexcept nogil:
    """Check one floating-point value against the default markers.

    Args:
        value: A native float or the unsigned bits of a float16 value.

    Returns:
        True for either signed zero, a NaN or either infinity.

    Notes:
        In binary16, clearing the sign bit leaves zero for both zeros
        and a magnitude of at least 0x7c00 for infinities and NaNs.
        Reading the bits avoids widening a half-precision matrix.
    """
    if _Float is cnp.uint16_t:
        value &= 0x7fff
        return (value == 0) | (value >= 0x7c00)
    else:
        return (value == 0) | (not isfinite(value))


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _fill(
    const _Float[:, :] values, cnp.npy_bool[:, :] mask, bint contiguous
):
    """Mark zeros and nonfinite values in a single pass.

    Args:
        values: Aligned native floating-point matrix, viewed as unsigned
            16-bit words for float16. May be read-only.
        mask: Writable boolean matrix of the same shape as ``values``.
        contiguous: Both matrices occupy one contiguous segment each
            and have the same storage order.

    Returns:
        No value. Sets every element of ``mask`` in place.

    Notes:
        Scan contiguous matrices in physical order, including when the
        columns are contiguous. Otherwise follow the input strides to
        handle slices, reversed axes and broadcast views without copies.
    """
    cdef:
        Py_ssize_t i, j, size = values.shape[0] * values.shape[1]
        const _Float *source
        cnp.npy_bool *target

    if not size:
        return
    with nogil:
        if contiguous:
            source = &values[0, 0]
            target = &mask[0, 0]
            for i in range(size):
                target[i] = _marked(source[i])
        else:
            for i in range(values.shape[0]):
                for j in range(values.shape[1]):
                    mask[i, j] = _marked(values[i, j])


def default_mask(cnp.ndarray data not None):
    """Identify zeros, NaNs and infinities under the default marker policy.

    Args:
        data: Two-dimensional NumPy integer or floating-point array with
            features in rows and samples in columns. May be read-only.

    Returns:
        A new boolean array of the same shape. Both signs of zero and
        infinity are missing. All finite nonzero values are observed.

    Raises:
        TypeError: If ``data`` is not a NumPy array.
        ValueError: If ``data`` is not a real numeric matrix.
        MemoryError: If the mask cannot be allocated.

    Notes:
        Integers require only a comparison with zero. NumPy handles
        unaligned and nonnative arrays without changing the precision
        of their values. Aligned native floating-point matrices need
        one linear scan and constant extra space beyond the mask.

    Examples:
        >>> import numpy as np
        >>> from icikt import _masking
        >>> x = np.array([[0.0, -1.0], [np.nan, -np.inf]])
        >>> _masking.default_mask(x).tolist()
        [[True, False], [True, True]]
    """
    cdef:
        int dtype = cnp.PyArray_TYPE(data)
        bint contiguous = cnp.PyArray_ISONESEGMENT(data)
        cnp.ndarray mask

    if data.ndim != 2 or not (
        cnp.PyArray_ISFLOAT(data) or cnp.PyArray_ISINTEGER(data)
    ):
        raise ValueError("expected a numeric matrix")
    if cnp.PyArray_ISINTEGER(data):
        return np.asarray(data) == 0
    if not cnp.PyArray_ISBEHAVED_RO(data):
        values = np.asarray(data)
        mask = np.isfinite(values)
        np.logical_not(mask, out=mask)
        mask |= values == 0
        return mask

    mask = cnp.PyArray_EMPTY(
        2, cnp.PyArray_DIMS(data), cnp.NPY_BOOL, cnp.PyArray_ISFORTRAN(data)
    )
    if dtype == cnp.NPY_DOUBLE:
        _fill[double](data, mask, contiguous)
    elif dtype == cnp.NPY_FLOAT:
        _fill[float](data, mask, contiguous)
    elif dtype == cnp.NPY_FLOAT16:
        _fill[cnp.uint16_t](np.asarray(data).view(np.uint16), mask, contiguous)
    else:
        _fill[cnp.longdouble_t](data, mask, contiguous)
    return mask


cdef cnp.ndarray _combined_mask(
    cnp.ndarray data, double marker, bint include_nan, bint include_inf
):
    """Match a finite marker and nonfinite values in one linear scan.

    Args:
        data: Contiguous, aligned native float64 matrix.
        marker: Finite value to compare in double precision.
        include_nan: Mark NaNs.
        include_inf: Mark infinities of either sign.

    Returns:
        A new boolean mask in the same storage order as ``data``.

    Raises:
        MemoryError: If the mask cannot be allocated.

    Notes:
        At least one nonfinite category must be requested. Selecting the
        loop before the scan keeps that decision out of each comparison.
    """
    cdef:
        cnp.ndarray mask = cnp.PyArray_EMPTY(
            2, cnp.PyArray_DIMS(data), cnp.NPY_BOOL, cnp.PyArray_ISFORTRAN(data)
        )
        const double *values = <const double *>cnp.PyArray_DATA(data)
        cnp.npy_bool *out = <cnp.npy_bool *>cnp.PyArray_DATA(mask)
        Py_ssize_t i, size = cnp.PyArray_SIZE(data)

    with nogil:
        if include_nan and include_inf:
            for i in range(size):
                out[i] = (values[i] == marker) | (not isfinite(values[i]))
        elif include_nan:
            for i in range(size):
                out[i] = (values[i] == marker) | (isnan(values[i]) != 0)
        else:
            for i in range(size):
                out[i] = (values[i] == marker) | (isinf(values[i]) != 0)
    return mask


def custom_mask(
    cnp.ndarray data not None, tuple markers not None, bint include_nan=False
):
    """Build a mask from validated numeric markers.

    Args:
        data: Two-dimensional integer or floating-point array.
        markers: Validated scalar markers. Either infinity matches both
            signs. Finite values match by equality.
        include_nan: Mark NaNs even when omitted from ``markers``.

    Returns:
        A new boolean array of the same shape as ``data``. An empty
        marker tuple selects only NaNs if requested, otherwise nothing.

    Raises:
        TypeError: If ``data`` is not an array or ``markers`` is not a tuple.
        ValueError: If ``data`` is not a real numeric matrix.
        OverflowError: If an integer marker cannot be converted for a
            floating-point comparison.
        MemoryError: If the mask cannot be allocated.

    Notes:
        Compare integer data to integers to preserve adjacent large values.
        Reuse the first comparison as the output and combine nonfinite
        tests with a finite comparison when possible. NumPy handles mixed
        precision, including markers wider than the input dtype.

    Examples:
        >>> import numpy as np
        >>> from icikt import _masking
        >>> x = np.array([[np.nan, -np.inf, 0.0, -99.0]])
        >>> _masking.custom_mask(x, (np.inf, -99)).tolist()
        [[False, True, False, True]]
    """
    cdef:
        bint integer = cnp.PyArray_ISINTEGER(data)
        bint include_inf = False
        list finite = []
        Py_ssize_t i, start = 0

    if data.ndim != 2 or not (integer or cnp.PyArray_ISFLOAT(data)):
        raise ValueError("expected a numeric matrix")

    if integer:
        include_nan = False
        for marker in markers:
            if (
                isinstance(marker, (float, np.floating))
                and not marker.is_integer()
            ):
                continue
            finite.append(int(marker))
    else:
        for marker in markers:
            if isinstance(marker, float):
                if isnan(marker):
                    include_nan = True
                    continue
                if isinf(marker):
                    include_inf = True
                    continue
            elif isinstance(marker, np.floating):
                if np.isnan(marker):
                    include_nan = True
                    continue
                if np.isinf(marker):
                    include_inf = True
                    continue
            finite.append(marker)

    if not finite and not (include_nan or include_inf):
        return cnp.PyArray_ZEROS(2, cnp.PyArray_DIMS(data), cnp.NPY_BOOL, 0)

    values = np.asarray(data)
    if include_nan or include_inf:
        if finite and include_nan and include_inf and finite[0] == 0:
            mask = default_mask(data)
            start = 1
        elif (
            finite
            and cnp.PyArray_TYPE(data) == cnp.NPY_DOUBLE
            and cnp.PyArray_ISONESEGMENT(data)
            and cnp.PyArray_ISBEHAVED_RO(data)
            and not isinstance(finite[0], np.longdouble)
        ):
            mask = _combined_mask(data, finite[0], include_nan, include_inf)
            start = 1
        elif include_nan and include_inf:
            mask = np.isfinite(values)
            np.logical_not(mask, out=mask)
        elif include_nan:
            mask = np.isnan(values)
        else:
            mask = np.isinf(values)
    else:
        mask = values == finite[0]
        start = 1

    for i in range(start, len(finite)):
        mask |= values == finite[i]
    return mask


@cython.boundscheck(False)
@cython.wraparound(False)
def complete_rows(cnp.ndarray missing not None):
    """Find features observed in every sample for listwise deletion.

    Args:
        missing: Boolean matrix with features in rows and samples in
            columns. True marks a NaN, including in unselected samples.

    Returns:
        A one-dimensional array of complete row indices in input order.
        With no sample columns, every row is complete.

    Raises:
        TypeError: If ``missing`` is not a NumPy array.
        ValueError: If ``missing`` is not a two-dimensional boolean mask.
        MemoryError: If the row mask or indices cannot be allocated.

    Notes:
        Compare each contiguous row with one all-false row. NumPy
        reduces column-major or strided masks along the sample axis.
        Temporary storage is linear in the number of features plus
        the number of samples.

    Examples:
        >>> import numpy as np
        >>> from icikt import _masking
        >>> x = np.array([[0, 1], [2, np.nan], [np.inf, 3]])
        >>> _masking.complete_rows(np.isnan(x)).tolist()
        [0, 2]
    """
    cdef:
        const cnp.npy_bool[:, ::1] flags
        cnp.npy_bool[:] keep
        Py_ssize_t i, width
        bytes zeros
        const char *reference

    if missing.ndim != 2 or cnp.PyArray_TYPE(missing) != cnp.NPY_BOOL:
        raise ValueError("expected a two-dimensional boolean mask")

    if not cnp.PyArray_SIZE(missing) or not cnp.PyArray_ISCONTIGUOUS(missing):
        complete = np.asarray(missing).any(axis=1)
        np.logical_not(complete, out=complete)
    else:
        flags = missing
        width = flags.shape[1]
        zeros = bytes(width)
        reference = zeros
        complete = np.empty(flags.shape[0], dtype=bool)
        keep = complete
        with nogil:
            for i in range(flags.shape[0]):
                keep[i] = memcmp(&flags[i, 0], reference, width) == 0
    return complete.nonzero()[0]


cdef void _compact_pair(
    cnp.ndarray x,
    cnp.ndarray y,
    const cnp.npy_bool *missing,
    cython.floating *left,
    cython.floating *right,
    cnp.npy_intp count,
) noexcept nogil:
    """Copy jointly observed values into two equally sized outputs.

    Args:
        x: First aligned native floating-point sample.
        y: Second sample of the same length and dtype.
        missing: Contiguous flags, true if either value is NaN.
        left: Contiguous output for the retained values of ``x``.
        right: Contiguous output for the retained values of ``y``.
        count: Number of false flags and length of each output.

    Returns:
        No value. Fills both outputs in feature order.

    Notes:
        Write both values at the current position and advance only on a
        complete observation. The next write replaces any rejected pair.
        Stop as soon as the outputs are full, even with trailing NaNs.
    """
    cdef cnp.npy_intp i, j = 0

    for i in range(x.shape[0]):
        if j == count:
            break
        left[j] = (<const cython.floating *>cnp.PyArray_GETPTR1(x, i))[0]
        right[j] = (<const cython.floating *>cnp.PyArray_GETPTR1(y, i))[0]
        j += not missing[i]


def complete_pair(
    cnp.ndarray x not None,
    cnp.ndarray y not None,
    cnp.ndarray missing_x not None,
    cnp.ndarray missing_y not None,
):
    """Filter two samples using one shared missing-value mask.

    Args:
        x: One-dimensional numeric sample in feature order.
        y: Second sample of the same length, possibly of a different dtype.
        missing_x: Boolean vector marking NaNs in ``x``.
        missing_y: Boolean vector marking NaNs in ``y``.

    Returns:
        Two vectors of jointly observed values in their original order
        and precision. If every feature is observed, returns the inputs.

    Raises:
        TypeError: If an argument is not a NumPy array.
        ValueError: If the inputs are not vectors of equal length or
            either mask is not boolean.
        MemoryError: If the filtered vectors cannot be allocated.

    Notes:
        Compact aligned float32 or float64 pairs together in linear time.
        Gather by index for other layouts and dtypes or when the index
        array fits in the space of a boolean mask. This avoids reading
        both samples in full when very few observations survive.

    Examples:
        >>> import numpy as np
        >>> from icikt import _masking
        >>> a = np.array([0., 2., np.nan, 1.])
        >>> b = np.array([1., np.nan, 3., 0.])
        >>> _masking.complete_pair(a, b, np.isnan(a), np.isnan(b))
        (array([0., 1.]), array([1., 0.]))
    """
    cdef:
        cnp.npy_intp n, count
        int dtype = cnp.PyArray_TYPE(x)
        cnp.ndarray left, right, missing
        const cnp.npy_bool *flags

    if (
        x.ndim != 1 or y.ndim != 1
        or missing_x.ndim != 1 or missing_y.ndim != 1
        or x.shape[0] != y.shape[0]
        or x.shape[0] != missing_x.shape[0]
        or x.shape[0] != missing_y.shape[0]
        or cnp.PyArray_TYPE(missing_x) != cnp.NPY_BOOL
        or cnp.PyArray_TYPE(missing_y) != cnp.NPY_BOOL
    ):
        raise ValueError("expected equal-length vectors and boolean masks")

    n = x.shape[0]
    missing = np.asarray(missing_x) | np.asarray(missing_y)
    count = n - PyArray_CountNonzero(missing)
    if count == n:
        return x, y
    if count == 0:
        return x[:0], y[:0]
    if (
        count <= n // <cnp.npy_intp>sizeof(cnp.npy_intp)
        or dtype not in (cnp.NPY_FLOAT, cnp.NPY_DOUBLE)
        or dtype != cnp.PyArray_TYPE(y)
        or not cnp.PyArray_ISBEHAVED_RO(x)
        or not cnp.PyArray_ISBEHAVED_RO(y)
    ):
        np.logical_not(missing, out=missing)
        rows = cnp.PyArray_Nonzero(missing)[0]
        del missing
        return x[rows], y[rows]

    left = cnp.PyArray_SimpleNew(1, &count, dtype)
    right = cnp.PyArray_SimpleNew(1, &count, dtype)
    flags = <const cnp.npy_bool *>cnp.PyArray_DATA(missing)
    with nogil:
        if dtype == cnp.NPY_DOUBLE:
            _compact_pair(
                x, y, flags, <double *>left.data, <double *>right.data, count
            )
        else:
            _compact_pair(
                x, y, flags, <float *>left.data, <float *>right.data, count
            )
    return left, right


cdef inline int _popcount(uint64_t word) noexcept nogil:
    """Count set bits in a 64-bit word.

    Args:
        word: Union of two samples' missing flags for up to 64 features.

    Returns:
        Number of missing features, from zero through 64.

    Notes:
        Sum adjacent bits in groups of two, four and eight. Multiplying
        by a word of repeated ones adds the eight byte counts into the
        high byte without requiring a processor-specific instruction.
    """
    word -= (word >> 1) & <uint64_t>0x5555555555555555
    word = (
        (word & <uint64_t>0x3333333333333333)
        + ((word >> 2) & <uint64_t>0x3333333333333333)
    )
    word = (word + (word >> 4)) & <uint64_t>0x0f0f0f0f0f0f0f0f
    return (word * <uint64_t>0x0101010101010101) >> 56


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef cnp.ndarray _pack_rows(const cnp.npy_bool[:, ::1] mask):
    """Pack eight feature rows at a time without transposing the mask.

    Args:
        mask: Row-major missing flags with one column per sample.

    Returns:
        One contiguous row of bytes per sample, padded with zero bits
        to a multiple of 64 features.

    Raises:
        MemoryError: If the packed mask cannot be allocated.
    """
    cdef:
        Py_ssize_t n = mask.shape[0], samples = mask.shape[1]
        Py_ssize_t i, j, k, limit = n - n % 8
        Py_ssize_t words = n // 64 + (n % 64 != 0)
        cnp.uint8_t byte
        cnp.ndarray packed = np.zeros((samples, words * 8), dtype=np.uint8)
        cnp.uint8_t[:, ::1] out = packed

    with nogil:
        for i in range(0, limit, 8):
            for j in range(samples):
                byte = 0
                for k in range(8):
                    byte |= (mask[i + k, j] != 0) << k
                out[j, i // 8] = byte
        if limit < n:
            for j in range(samples):
                byte = 0
                for k in range(n - limit):
                    byte |= (mask[limit + k, j] != 0) << k
                out[j, limit // 8] = byte
    return packed


@cython.final
cdef class MissingCounter:
    """Prepare a missing-value mask once for successive batches of pairs.

    Args:
        mask: Boolean feature-by-sample matrix. True indicates missing.
        pairs: Total number of comparisons across all batches.

    Raises:
        TypeError: If the mask is not a NumPy array.
        ValueError: If the mask is not a boolean matrix or the pair
            count is negative.
        MemoryError: If the packed mask cannot be allocated.

    Attributes:
        direct: Whether the scan retains the full boolean mask.

    Notes:
        Scan selected columns directly for small selections, limiting
        repeated strided scans on wide matrices. Otherwise retain only
        the packed mask. Keep the original mask unchanged while a direct
        scan may still use it.

    Examples:
        >>> import numpy as np
        >>> from icikt import _masking
        >>> mask = np.array([[True, True], [False, True], [False, False]])
        >>> counter = _masking.MissingCounter(mask, 2)
        >>> pairs = np.array([[0, 0], [1, 0]], dtype=np.intp)
        >>> counts, fractions = np.empty(2, dtype=np.intp), np.empty(2)
        >>> counter.store(*pairs, counts, fractions)
        >>> counts.tolist()
        [2, 1]
    """
    cdef:
        Py_ssize_t features, samples
        readonly bint direct
        const cnp.npy_bool[:, :] flags
        const cnp.uint8_t[:, ::1] packed

    def __cinit__(self, cnp.ndarray mask not None, Py_ssize_t pairs):
        """Choose the scan from the full selection before the first batch.

        Args:
            mask: Missing flags with one column per sample.
            pairs: Total number of requested pairs.

        Raises:
            ValueError: If the mask or pair count is invalid.
            MemoryError: If packing runs out of memory.
        """
        if mask.ndim != 2 or cnp.PyArray_TYPE(mask) != cnp.NPY_BOOL:
            raise ValueError("expected a two-dimensional boolean mask")
        if pairs < 0:
            raise ValueError("pair count must be nonnegative")
        self.features = mask.shape[0]
        self.samples = mask.shape[1]
        self.direct = pairs <= self.samples // 4 and (
            pairs <= 4 or cnp.PyArray_ISFORTRAN(mask)
        )
        if self.direct:
            self.flags = mask
        elif cnp.PyArray_ISCONTIGUOUS(mask) and self.samples >= 8:
            self.packed = _pack_rows(mask)
        else:
            columns = np.ascontiguousarray(np.asarray(mask).T)
            self.packed = np.packbits(columns, axis=1)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    @cython.cdivision(True)
    def store(
        self,
        const cnp.intp_t[:] first not None,
        const cnp.intp_t[:] second not None,
        cnp.ndarray missingness not None,
        cnp.ndarray completeness not None,
        cnp.npy_bool[:, :] compared=None,
    ):
        """Count missing features and write completeness for a batch.

        Args:
            first: Zero-based indices of the first samples.
            second: Corresponding indices of the second samples.
            missingness: Writable native integer counts, one per pair
                or a square matrix with one row per sample.
            completeness: Matching float64 output for the fraction of
                features observed in both samples.
            compared: Boolean matrix marking selected pairs, or None
                for table columns in pair order.

        Returns:
            No value. Writes both triangles for matrix results. Skipped
            cells retain their original values.

        Raises:
            TypeError: If the inputs are not compatible buffers.
            ValueError: If buffer types or shapes are incompatible.
            IndexError: If a sample position is outside the mask.

        Notes:
            Count a feature marked in both samples only once, including
            on the diagonal.
            With no features the count is zero and the fraction is NaN.
            The scan releases the GIL. Copying packed words into local
            variables supports unaligned rows and a final partial word.
        """
        cdef:
            Py_ssize_t i, j, a, b, total, width = 0, limit = 0
            Py_ssize_t pairs = first.shape[0], size = self.samples
            Py_ssize_t features = self.features
            cnp.intp_t[:] counts
            double[:] fractions
            cnp.intp_t[:, :] count_matrix
            double[:, :] fraction_matrix
            double fraction
            uint64_t x, y

        if pairs != second.shape[0]:
            raise ValueError("sample index vectors must have the same length")
        if compared is None:
            counts, fractions = missingness, completeness
            if counts.shape[0] != pairs or fractions.shape[0] != pairs:
                raise ValueError("expected one result row per pair")
        else:
            count_matrix, fraction_matrix = missingness, completeness
            if (
                count_matrix.shape[0] != size or count_matrix.shape[1] != size
                or fraction_matrix.shape[0] != size
                or fraction_matrix.shape[1] != size
                or compared.shape[0] != size or compared.shape[1] != size
            ):
                raise ValueError("expected square sample matrices")
        if not self.direct:
            width = self.packed.shape[1]
            limit = width - width % 8

        with nogil:
            for i in range(pairs):
                a, b = first[i], second[i]
                if a < 0 or a >= size or b < 0 or b >= size:
                    raise IndexError("sample index out of bounds")
                total = 0
                if self.direct:
                    for j in range(features):
                        total += (self.flags[j, a] | self.flags[j, b]) != 0
                else:
                    for j in range(0, limit, 8):
                        memcpy(&x, &self.packed[a, j], 8)
                        memcpy(&y, &self.packed[b, j], 8)
                        total += _popcount(x | y)
                    if limit < width:
                        x = y = 0
                        memcpy(&x, &self.packed[a, limit], width - limit)
                        memcpy(&y, &self.packed[b, limit], width - limit)
                        total += _popcount(x | y)
                fraction = (
                    <double>(features - total) / features if features else NAN
                )
                if compared is None:
                    counts[i] = total
                    fractions[i] = fraction
                else:
                    count_matrix[a, b] = count_matrix[b, a] = total
                    fraction_matrix[a, b] = fraction_matrix[b, a] = fraction
                    compared[a, b] = compared[b, a] = True


ctypedef fused _Median:
    double
    cnp.longdouble_t


@cython.boundscheck(False)
@cython.wraparound(False)
cdef tuple _censor_counts(
    const _Float[::1, :] values,
    const cnp.npy_bool[::1, :] missing,
    const cnp.npy_bool[::1] eligible,
    const _Median[::1] medians,
    const cnp.intp_t[::1] rows,
):
    """Accumulate counts down the columns of one sample class.

    Args:
        values: Aligned, column-major observations.
        missing: Missing-value mask matching the observations.
        eligible: Flags for features with both missing and observed values.
        medians: One median per column, in at least double precision.
        rows: Indices of the eligible features or None for a full scan.

    Returns:
        The numbers of observed and strictly below-median values among
        eligible features, in that order.

    Notes:
        A full scan reads the flags sequentially. With explicit indices
        only the selected rows are visited. Both loops use constant
        additional space and release the GIL.
    """
    cdef:
        Py_ssize_t i, j, k, trials = 0, successes = 0
        bint observed
        _Median median

    with nogil:
        for j in range(values.shape[1]):
            median = medians[j]
            if rows is None:
                for i in range(values.shape[0]):
                    observed = (eligible[i] != 0) & (not missing[i, j])
                    trials += observed
                    successes += observed & (values[i, j] < median)
            else:
                for k in range(rows.shape[0]):
                    i = rows[k]
                    observed = not missing[i, j]
                    trials += observed
                    successes += observed & (values[i, j] < median)
    return trials, successes


def censor_counts(
    cnp.ndarray values not None,
    cnp.ndarray missing not None,
    cnp.ndarray eligible not None,
    cnp.ndarray medians not None,
):
    """Count left-censoring trials and successes in one sample class.

    Args:
        values: Aligned, native, column-major float32, float64 or
            long double feature-by-sample matrix.
        missing: Column-major boolean mask of missing values.
        eligible: Contiguous boolean vector selecting features with both
            missing and observed values in this class.
        medians: Contiguous, aligned, native vector of sample medians
            across all observed features. Use float64 for float32 and
            float64 observations, and long double for long double.

    Returns:
        A pair of integers giving the number of trials and successes.
        Each observed value in a selected row is a trial. Only values
        strictly below the corresponding sample median are successes.

    Raises:
        TypeError: If an argument is not a NumPy array.
        ValueError: If shapes, dtypes or memory layouts are incompatible.
        MemoryError: If the selected row indices cannot be allocated.

    Notes:
        Use indices when they take no more space than the eligibility
        vector. Otherwise scan each column once. Worst-case time is linear
        in the matrix size and extra space is at most linear in its height.

    Examples:
        >>> import numpy as np
        >>> from icikt import _masking
        >>> x = np.asfortranarray([[1., np.nan], [3., 2.]])
        >>> rows = np.array([True, False])
        >>> _masking.censor_counts(x, np.isnan(x), rows, np.array([2., 2.]))
        (1, 1)
    """
    cdef:
        int dtype = cnp.PyArray_TYPE(values)
        Py_ssize_t limit
        const cnp.intp_t[::1] rows = None

    if (
        values.ndim != 2 or missing.ndim != 2
        or eligible.ndim != 1 or medians.ndim != 1
        or missing.shape[0] != values.shape[0]
        or missing.shape[1] != values.shape[1]
        or eligible.shape[0] != values.shape[0]
        or medians.shape[0] != values.shape[1]
        or cnp.PyArray_TYPE(missing) != cnp.NPY_BOOL
        or cnp.PyArray_TYPE(eligible) != cnp.NPY_BOOL
        or not cnp.PyArray_ISBEHAVED_RO(values)
        or not cnp.PyArray_ISBEHAVED_RO(medians)
    ):
        raise ValueError("incompatible censoring inputs")

    limit = values.shape[0] // <Py_ssize_t>sizeof(cnp.intp_t)
    if PyArray_CountNonzero(eligible) <= limit:
        rows = cnp.PyArray_Nonzero(eligible)[0]
    if dtype == cnp.NPY_FLOAT:
        return _censor_counts[float, double](
            values, missing, eligible, medians, rows
        )
    if dtype == cnp.NPY_DOUBLE:
        return _censor_counts[double, double](
            values, missing, eligible, medians, rows
        )
    if dtype == cnp.NPY_LONGDOUBLE:
        return _censor_counts[cnp.longdouble_t, cnp.longdouble_t](
            values, missing, eligible, medians, rows
        )
    raise ValueError("expected float32, float64 or long double observations")


ctypedef fused _Observation:
    float
    double
    cnp.longdouble_t
    cnp.int64_t
    cnp.uint64_t


cdef enum:
    INSERTION_LIMIT = 48
    BLOCK_BYTES = 8 * 1024 * 1024


@cython.boundscheck(False)
@cython.wraparound(False)
cdef Py_ssize_t _collect(
    const _Observation[:] column,
    const cnp.npy_bool[:] mask,
    bint na_rm,
    _Observation[::1] work,
) noexcept nogil:
    """Compact one column into the front of a reusable buffer.

    Args:
        column: Sample values, possibly already stored in the buffer.
        mask: Missing-value flags including NaNs, or None to check NaNs.
        na_rm: Whether to omit missing values.
        work: Writable space for at least the full column.

    Returns:
        Number of observed values, or zero if a missing value must
        propagate to the result.

    Notes:
        The write position never exceeds the read position. A missing
        value can be overwritten by the next observation.
    """
    cdef:
        Py_ssize_t i, start = 0, count = 0
        _Observation value

    if mask is not None:
        for i in range(column.shape[0]):
            if not na_rm and mask[i]:
                return 0
            work[count] = column[i]
            count += not mask[i]
    elif _Observation is cnp.int64_t or _Observation is cnp.uint64_t:
        for i in range(column.shape[0]):
            work[i] = column[i]
        count = column.shape[0]
    elif na_rm:
        while start < column.shape[0] and isnan(column[start]):
            start += 1
        for i in range(start, column.shape[0]):
            value = column[i]
            work[count] = value
            count += not isnan(value)
    else:
        for i in range(column.shape[0]):
            value = column[i]
            if isnan(value):
                return 0
            work[i] = value
        count = column.shape[0]
    return count


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _sort_small(_Observation[::1] work, Py_ssize_t count) noexcept nogil:
    """Sort a short prefix by insertion without calling NumPy.

    Args:
        work: Contiguous buffer of collected observations.
        count: Number of observations in the prefix.

    Returns:
        No value. Reorders the prefix in place.

    Notes:
        The quadratic loop is restricted to at most 48 observations.
    """
    cdef:
        Py_ssize_t i, j
        _Observation value

    for i in range(1, count):
        value = work[i]
        j = i
        while j > 0 and work[j - 1] > value:
            work[j] = work[j - 1]
            j -= 1
        work[j] = value


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _medians(
    cnp.ndarray data,
    const cnp.npy_bool[:, :] missing,
    bint na_rm,
    _Observation[::1] work,
    _Median[::1] result,
):
    """Select each sample's middle value or pair of middle values.

    Args:
        data: Numeric matrix with features in rows.
        missing: Optional boolean mask matching the matrix.
        na_rm: Whether to omit missing values.
        work: Native, aligned NumPy buffer for one full column.
        result: Output vector with one entry per column.

    Returns:
        No value. Fills the result vector in column order.

    Raises:
        MemoryError: If the partition index, column block or temporary
            views cannot be allocated.

    Notes:
        A single partition puts the upper middle value in place. For
        even counts the maximum of the lower half is its neighbor.
        Add integers as Python integers before division. For floating
        inputs halve first only on overflow to retain subnormal sums.

        On large, widely strided scans, copy adjacent columns together
        to reuse each cache line. Limit the block to eight columns and
        at most one byte per input cell. Skip this copy when the first
        NaN can end a column scan early.
    """
    cdef:
        Py_ssize_t i, j, count, middle, width = 0, offset, size
        cnp.ndarray block
        cnp.ndarray buffer = work.base
        cnp.ndarray index = np.empty(1, dtype=np.intp)
        cnp.intp_t[::1] kth = index
        const _Observation[:, :] values = None
        const cnp.npy_bool[:] mask = None
        _Observation lower, upper
        _Median total

    if (
        na_rm and data.nbytes >= BLOCK_BYTES
        and abs(data.strides[0]) >= 128 and data.shape[1] >= 2 * buffer.itemsize
    ):
        width = min(8, data.shape[1] // buffer.itemsize)
        block = np.empty((data.shape[0], width), dtype=buffer.dtype)
        values = block
    elif (
        cnp.PyArray_ISBEHAVED_RO(data)
        and cnp.PyArray_TYPE(data) == cnp.PyArray_TYPE(buffer)
    ):
        values = data

    with nogil:
        for j in range(data.shape[1]):
            if missing is not None:
                mask = missing[:, j]
            if width:
                offset = j % width
                if offset == 0:
                    size = min(width, data.shape[1] - j)
                    with gil:
                        cnp.PyArray_CopyInto(
                            block[:, :size], data[:, j:j + size]
                        )
                count = _collect(values[:, offset], mask, na_rm, work)
            elif values is None:
                with gil:
                    cnp.PyArray_CopyInto(buffer, data[:, j])
                count = _collect[_Observation](work, mask, na_rm, work)
            else:
                count = _collect(values[:, j], mask, na_rm, work)
            if not count:
                result[j] = NAN
                continue
            middle = count // 2
            if count <= INSERTION_LIMIT:
                _sort_small(work, count)
            else:
                kth[0] = middle
                with gil:
                    PyArray_Partition(buffer[:count], index, 0, NPY_INTROSELECT)
            upper = work[middle]
            if count % 2:
                result[j] = upper
                continue
            if count <= INSERTION_LIMIT:
                lower = work[middle - 1]
            else:
                lower = work[0]
                for i in range(1, middle):
                    if work[i] > lower:
                        lower = work[i]
            if _Observation is cnp.int64_t or _Observation is cnp.uint64_t:
                with gil:
                    result[j] = (<object>lower + <object>upper) / 2
            else:
                total = <_Median>lower + <_Median>upper
                if isinf(total):
                    total = <_Median>lower / 2 + <_Median>upper / 2
                    result[j] = total
                else:
                    result[j] = total / 2


def column_medians(
    cnp.ndarray data not None, cnp.ndarray missing=None, *, bint na_rm=False
):
    """Compute column medians without modifying the input.

    Args:
        data: Two-dimensional integer or floating-point array.
        missing: Boolean mask of missing entries, including any NaNs.
            If omitted, only NaNs are missing.
        na_rm: Omit missing entries when True. Otherwise any missing
            entry makes its column median NaN.

    Returns:
        A vector of float64 or wider medians. Empty columns and
        midpoints of opposite infinities give NaN.

    Raises:
        TypeError: If the inputs are not NumPy arrays.
        ValueError: If the data are not a real numeric matrix or the
            mask is not a boolean matrix with matching dimensions.
        MemoryError: If the buffer or output cannot be allocated.

    Notes:
        Reuse a column buffer for compaction and selection. Large
        strided inputs may use up to eight extra columns of scratch
        space. Widen float16 to float32 and integers to 64 bits. NumPy
        introselect keeps the work linear in the number of cells.

    Examples:
        >>> import numpy as np
        >>> from icikt import _masking
        >>> data = np.array([[1.0, np.nan], [2.0, 4.0]])
        >>> _masking.column_medians(data, na_rm=True).tolist()
        [1.5, 4.0]
    """
    cdef:
        int dtype = cnp.PyArray_TYPE(data)
        cnp.ndarray result, buffer

    if data.ndim != 2 or not (
        cnp.PyArray_ISFLOAT(data) or cnp.PyArray_ISINTEGER(data)
    ):
        raise ValueError("expected a numeric matrix")
    if missing is not None and (
        missing.ndim != 2 or cnp.PyArray_TYPE(missing) != cnp.NPY_BOOL
        or missing.shape[0] != data.shape[0]
        or missing.shape[1] != data.shape[1]
    ):
        raise ValueError("expected a matching boolean mask")

    data = np.asarray(data)
    result = np.empty(
        data.shape[1], dtype=np.result_type(data.dtype, np.float64)
    )
    if not data.shape[1]:
        return result
    if dtype == cnp.NPY_DOUBLE:
        buffer = np.empty(data.shape[0], dtype=np.float64)
        _medians[double, double](data, missing, na_rm, buffer, result)
    elif dtype == cnp.NPY_FLOAT or dtype == cnp.NPY_FLOAT16:
        buffer = np.empty(data.shape[0], dtype=np.float32)
        _medians[float, double](data, missing, na_rm, buffer, result)
    elif dtype == cnp.NPY_LONGDOUBLE:
        buffer = np.empty(data.shape[0], dtype=np.longdouble)
        _medians[cnp.longdouble_t, cnp.longdouble_t](
            data, missing, na_rm, buffer, result
        )
    elif cnp.PyArray_ISUNSIGNED(data):
        buffer = np.empty(data.shape[0], dtype=np.uint64)
        _medians[cnp.uint64_t, double](
            data, missing, na_rm, buffer, result
        )
    else:
        buffer = np.empty(data.shape[0], dtype=np.int64)
        _medians[cnp.int64_t, double](
            data, missing, na_rm, buffer, result
        )
    return result
