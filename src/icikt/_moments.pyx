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
"""Compute Pearson and Spearman coefficients and p-values.

``_pearson`` and ``_spearman`` call the functions for single pairs and for
batches. ``SpearmanRanks`` and ``SpearmanOrder`` keep the rankings and sort
orders that a batch reuses. The p-values come from Student's t distribution,
or for untied Spearman samples from exact permutation counts and the AS 89
approximation. ``column_ranks()`` also ranks the features for
``rank_order_data()``.
"""

cimport cython
cimport numpy as cnp
from libc.math cimport (
    copysign, erfc, exp, fabs, frexp, isfinite, ldexp, log, log1p, NAN, sqrt
)

from icikt._pairs cimport CorrelationOutput

import numpy as np


cdef enum:
    BLOCK = 16
    RANK_BLOCK = 512
    EXACT_LIMIT = 9
    AS89_LIMIT = 1290


cdef const double NEGLIGIBLE = 2.0 ** -56


cdef struct _Sum:
    double value
    double error


cdef inline void _add(_Sum *total, double term) noexcept nogil:
    """Add one term to a running sum with Kahan compensation.

    Args:
        total: Pointer to the accumulator. Initialize both fields to
            zero before the first addition.
        term: Next value or block subtotal to add.

    Returns:
        No value. Updates ``total.value`` and ``total.error`` in place.

    Notes:
        The next addition subtracts the rounding error saved by this
        one. Read ``total.value`` directly after the final addition.
    """
    cdef double adjusted = term - total.error
    cdef double updated = total.value + adjusted
    total.error = (updated - total.value) - adjusted
    total.value = updated


cdef struct _Center:
    double scale
    double origin
    double mean


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef _Center _center(const double[:] values) noexcept nogil:
    """Compute a scaled mean relative to the first observation.

    Args:
        values: Nonempty, one-dimensional float64 sample. The caller
            must check the length before the unchecked first access.

    Returns:
        A ``_Center`` whose ``origin`` is the scaled first observation
        and whose ``mean`` is the mean offset from that origin. A zero
        ``scale`` signals that the sample contains a NaN or infinity.

    Notes:
        Center each observation ``v`` as ``(v * scale - origin) - mean``.
        Subtracting the origin first preserves small differences between
        large values. Sum the offsets in blocks with Kahan compensation
        between blocks.

        Clamp the power-of-two scale to the range of normal doubles.
        The largest absolute scaled value then stays below four, and
        even the smallest subnormal reaches ``2**-51`` when it is the
        largest magnitude in the sample.
    """
    cdef:
        Py_ssize_t i, start, size = values.shape[0]
        double largest = 0.0, scale, origin, subtotal
        int exponent
        _Sum total = _Sum(0, 0)

    for i in range(size):
        if not isfinite(values[i]):
            return _Center(0, 0, 0)
        largest = max(largest, fabs(values[i]))
    frexp(largest, &exponent)
    scale = ldexp(1.0, max(-1022, min(1023, -exponent)))
    origin = values[0] * scale
    for start from 0 <= start < size by BLOCK:
        subtotal = 0.0
        for i in range(start, min(start + BLOCK, size)):
            subtotal += values[i] * scale - origin
        _add(&total, subtotal)
    return _Center(scale, origin, total.value / size)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef double _coefficient(const double[:] x, const double[:] y) noexcept nogil:
    """Compute Pearson's correlation for a pair of validated buffers.

    Args:
        x: One-dimensional float64 sample with at least three values.
        y: Float64 sample paired elementwise with ``x``. The caller must
            ensure equal lengths because the loop omits bounds checks.

    Returns:
        The signed correlation coefficient, or NaN if either sample is
        constant or contains a NaN or infinity.

    Notes:
        After centering, accumulate both sums of squares and the cross
        product in one pass with compensation between blocks. When
        ``abs(r) > 0.75``, normalize the two vectors and reverse the sign
        of the second for negative correlations. Half their squared
        distance gives ``1 - abs(r)`` without subtracting large sums.
    """
    cdef:
        Py_ssize_t i, start, size = x.shape[0]
        double sum_xx, sum_yy, sum_xy, subtotal
        _Center left = _center(x)
        _Center right = _center(y)
        _Sum xx = _Sum(0, 0), yy = _Sum(0, 0), xy = _Sum(0, 0)
        _Sum distance = _Sum(0, 0)
        double a, b, rho, sx, sy, difference

    if not left.scale or not right.scale:
        return NAN
    for start from 0 <= start < size by BLOCK:
        sum_xx = sum_yy = sum_xy = 0.0
        for i in range(start, min(start + BLOCK, size)):
            a = (x[i] * left.scale - left.origin) - left.mean
            b = (y[i] * right.scale - right.origin) - right.mean
            sum_xx += a * a
            sum_yy += b * b
            sum_xy += a * b
        _add(&xx, sum_xx)
        _add(&yy, sum_yy)
        _add(&xy, sum_xy)
    if not xx.value or not yy.value:
        return NAN
    rho = xy.value / sqrt(xx.value * yy.value)
    if fabs(rho) <= 0.75:
        return rho
    sx = 1.0 / sqrt(xx.value)
    sy = copysign(1.0 / sqrt(yy.value), rho)
    for start from 0 <= start < size by BLOCK:
        subtotal = 0.0
        for i in range(start, min(start + BLOCK, size)):
            a = (x[i] * left.scale - left.origin) - left.mean
            b = (y[i] * right.scale - right.origin) - right.mean
            difference = a * sx - b * sy
            subtotal += difference * difference
        _add(&distance, subtotal)
    return copysign(1.0 - 0.5 * distance.value, rho)


def pearson(const double[:] x, const double[:] y):
    """Compute Pearson's correlation without modifying either sample.

    Args:
        x: One-dimensional native float64 buffer with one value per
            observation. May be strided or read-only.
        y: Buffer with the same format, length and observation order as
            ``x``.

    Returns:
        The Pearson coefficient as a float. Returns NaN for fewer than
        three pairs, a constant sample or any NaN or infinity. No
        observations are dropped.

    Raises:
        TypeError: If a sample does not support the buffer protocol.
        ValueError: If the lengths differ or a buffer has the wrong
            dimension, dtype or byte order.

    Notes:
        The calculation releases the GIL and takes linear time and
        constant extra space, including for strided inputs.

    Examples:
        >>> import numpy as np
        >>> from icikt import _moments
        >>> x = np.array([1.0, 2.0, 3.0])
        >>> _moments.pearson(x, x[::-1])
        -1.0
    """
    cdef double rho
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same length")
    if x.shape[0] < 3:
        return NAN
    with nogil:
        rho = _coefficient(x, y)
    return rho


ctypedef fused _Number:
    float
    double
    cnp.longdouble_t
    cnp.int8_t
    cnp.uint8_t
    cnp.int16_t
    cnp.uint16_t
    cnp.int32_t
    cnp.uint32_t
    cnp.int64_t
    cnp.uint64_t


@cython.boundscheck(False)
@cython.wraparound(False)
cdef tuple _midranks(const _Number[:] values, const cnp.intp_t[::1] order):
    """Assign centered average ranks to observations in their original order.

    Args:
        values: One-dimensional native numeric sample with at least
            two observations.
        order: Contiguous ``intp`` permutation of the sample indices in
            ascending value order, with NaNs last. The caller must supply
            a full permutation because index accesses are unchecked.

    Returns:
        A pair ``(ranks, tied)`` containing a new contiguous float64
        vector and a flag indicating any repeated value. A constant
        sample or any NaN gives ``(None, True)``.

    Raises:
        MemoryError: If the rank vector cannot be allocated.

    Notes:
        A run occupying sorted positions ``[start, stop)`` receives
        ``(start + stop - size) / 2``. This subtracts the sample's mean
        rank directly, without a second pass over the output.
    """
    cdef:
        Py_ssize_t size = values.shape[0], start = 0, stop, i
        _Number value, last = values[order[size - 1]]
        double[::1] ranks
        double rank
        bint tied = False

    if values[order[0]] == last:
        return None, True
    if _Number is float or _Number is double or _Number is cnp.longdouble_t:
        if last != last:
            return None, True

    result = np.empty(size)
    ranks = result
    with nogil:
        while start < size:
            value = values[order[start]]
            stop = start + 1
            while stop < size and values[order[stop]] == value:
                stop += 1
            tied |= stop - start > 1
            rank = (start - size + stop) * 0.5
            for i in range(start, stop):
                ranks[order[i]] = rank
            start = stop
    return result, tied


def midranks(sample):
    """Rank one sample using centered average ranks for ties.

    Args:
        sample: One-dimensional array-like of integers or floats.
            Infinities sort normally and signed zeros tie.

    Returns:
        A pair ``(ranks, tied)``. The contiguous float64 vector holds
        each observation's average rank minus ``(n + 1) / 2``, using
        one-based ranks in input order. The flag is true if any values
        tie. The result is ``(None, True)`` if the sample has fewer
        than two values, is constant or contains any NaN.

    Raises:
        ValueError: If the sample is not one-dimensional or its NumPy
            dtype is neither integer nor floating point.
        MemoryError: If the sort or the rank vector exhausts memory.

    Notes:
        Compare values in their original precision to preserve distinct
        large integers and extended-precision floats. Only float16 needs
        widening to float32. Use NumPy's faster stable sort for one- and
        two-byte integers. Ranking ``n`` observations takes ``O(n log n)``
        time and ``O(n)`` extra space.

    Examples:
        >>> from icikt import _moments
        >>> ranks, tied = _moments.midranks([3, 1, 1, 5])
        >>> ranks.tolist(), tied
        ([0.5, -1.0, -1.0, 1.5], True)
    """
    cdef:
        cnp.ndarray values = np.asarray(sample)
        int dtype
        Py_ssize_t width
        cnp.NPY_SORTKIND kind = cnp.NPY_QUICKSORT
        const cnp.intp_t[::1] order

    if values.ndim != 1 or not (
        cnp.PyArray_ISFLOAT(values) or cnp.PyArray_ISINTEGER(values)
    ):
        raise ValueError("expected a numeric vector")
    if values.shape[0] < 2:
        return None, True

    if cnp.PyArray_TYPE(values) == cnp.NPY_FLOAT16:
        values = values.astype(np.float32)
    elif not cnp.PyArray_ISBEHAVED_RO(values):
        values = values.astype(values.dtype.newbyteorder("="))
    width = cnp.PyArray_ITEMSIZE(values)
    if width <= 2:
        kind = cnp.NPY_MERGESORT
    order = cnp.PyArray_ArgSort(values, 0, kind)

    dtype = cnp.PyArray_TYPE(values)
    if dtype == cnp.NPY_DOUBLE:
        return _midranks[double](values, order)
    if dtype == cnp.NPY_FLOAT:
        return _midranks[float](values, order)
    if dtype == cnp.NPY_LONGDOUBLE:
        return _midranks[cnp.longdouble_t](values, order)
    if cnp.PyArray_ISUNSIGNED(values):
        if width == 1:
            return _midranks[cnp.uint8_t](values, order)
        if width == 2:
            return _midranks[cnp.uint16_t](values, order)
        if width == 4:
            return _midranks[cnp.uint32_t](values, order)
        return _midranks[cnp.uint64_t](values, order)
    if width == 1:
        return _midranks[cnp.int8_t](values, order)
    if width == 2:
        return _midranks[cnp.int16_t](values, order)
    if width == 4:
        return _midranks[cnp.int32_t](values, order)
    return _midranks[cnp.int64_t](values, order)


@cython.final
cdef class SpearmanOrder:
    """Store observed row indices in value order with tie boundaries.

    Args:
        sample: Numeric vector in feature order. Only NaNs are missing.

    Raises:
        ValueError: If the input is not a numeric vector.
        MemoryError: If preparation exhausts memory.

    Notes:
        Sorting once costs O(n log n) time and O(n) space. Each pair
        takes O(n) time and temporary space, including the map from
        original rows to positions in the two aligned rank vectors.
    """
    cdef:
        const cnp.npy_bool[::1] missing, equal
        const cnp.intp_t[::1] order
        tuple full

    def __cinit__(self, sample):
        """Record adjacent equalities in the original numeric precision.

        Args:
            sample: One-dimensional array of integers or floats.

        Raises:
            ValueError: If the sample has an unsupported shape or dtype.
            MemoryError: If sorting or allocating the snapshot fails.
        """
        cdef cnp.ndarray values = np.asarray(sample)
        if values.ndim != 1 or not (
            cnp.PyArray_ISFLOAT(values) or cnp.PyArray_ISINTEGER(values)
        ):
            raise ValueError("expected a numeric vector")
        missing = np.isnan(values)
        rows = np.flatnonzero(~missing)
        observed = values[rows]
        if cnp.PyArray_TYPE(values) == cnp.NPY_FLOAT16:
            observed = observed.astype(np.float32)
        permutation = observed.argsort()
        ordered = observed[permutation]
        self.order = rows[permutation]
        self.missing = missing
        self.equal = ordered[1:] == ordered[:-1]

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cdef tuple _subset(
        self, const cnp.intp_t[::1] positions, Py_ssize_t size
    ):
        """Assign centered ranks to the retained members of each run.

        Args:
            positions: Compact row indices in feature order, or -1 for
                excluded rows. Only the pair method supplies this map.
            size: Number of retained rows, at least three.

        Returns:
            Centered midranks and a flag for ties among the retained
            observations. A constant subset gives (None, True).

        Raises:
            MemoryError: If the output vector cannot be allocated.
        """
        cdef:
            Py_ssize_t i = 0, j, k, start, stop = 0, pos
            Py_ssize_t count = self.order.shape[0]
            bint tied = False
            double rank, center = (size - 1) * 0.5
            double[::1] ranks

        if size == count and self.full is not None:
            return self.full
        result = np.empty(size)
        ranks = result
        with nogil:
            while i < count:
                j = i + 1
                if j == count or not self.equal[i]:
                    pos = positions[self.order[i]]
                    if pos >= 0:
                        ranks[pos] = stop - center
                        stop += 1
                else:
                    start = stop
                    stop += positions[self.order[i]] >= 0
                    while j < count and self.equal[j - 1]:
                        stop += positions[self.order[j]] >= 0
                        j += 1
                    if stop - start == size:
                        with gil:
                            return None, True
                    tied |= stop - start > 1
                    rank = (start - size + stop) * 0.5
                    for k in range(i, j):
                        pos = positions[self.order[k]]
                        if pos >= 0:
                            ranks[pos] = rank
                i = j
        return result, tied

    def pair(self, SpearmanOrder other not None):
        """Rank two samples on their shared observations.

        Args:
            other: Sample with the same features in the same order.

        Returns:
            The retained count and two (ranks, tied) pairs in feature
            order. Fewer than three rows give (None, True) on both
            sides. Leave the returned ranks unchanged for later calls.

        Raises:
            ValueError: If the original sample lengths differ.
            MemoryError: If the row map or rank vectors cannot be allocated.
        """
        return self._pair(other, None)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cdef tuple _pair(self, SpearmanOrder other, cnp.intp_t[::1] positions):
        """Rank one pair using a reusable row map.

        Args:
            other: Order for the second sample.
            positions: Writable scratch vector with one slot per feature,
                or None to allocate one when needed.

        Returns:
            The common observation count and both centered rank results.
            Neither result retains the row map.

        Raises:
            ValueError: If either sample or the map has a different length.
            MemoryError: If allocating the ranks fails.
        """
        cdef:
            Py_ssize_t n = self.missing.shape[0], i, size = 0
            bint keep

        if n != other.missing.shape[0]:
            raise ValueError("expected aligned sample vectors")
        if self is other and self.full is not None:
            return self.order.shape[0], (self.full, self.full)
        if positions is None:
            positions = np.empty(n, dtype=np.intp)
        elif n != positions.shape[0]:
            raise ValueError("expected one position per feature")
        with nogil:
            for i in range(n):
                keep = not (self.missing[i] | other.missing[i])
                positions[i] = size if keep else -1
                size += keep
        if size < 3:
            return size, ((None, True), (None, True))
        left = self._subset(positions, size)
        if self is other:
            return size, (left, left)
        right = other._subset(positions, size)
        if size == self.order.shape[0]:
            self.full = left
        if size == other.order.shape[0]:
            other.full = right
        return size, (left, right)


@cython.final
cdef class SpearmanRanks:
    """Reuse centered midranks and tie flags within one correlation call.

    Args:
        size: Number of sample columns.
        observed: Counts of nonmissing values per column, or None when
            every comparison uses the same rows.
        repeated: Flags for columns used more than once, or None when
            all columns can be reused.

    Raises:
        ValueError: If the size or metadata lengths are inconsistent.
        MemoryError: If storage for the column references cannot be
            allocated.

    Notes:
        Pairwise deletion takes an ordered subset of the observations
        of each column. A pair retaining the full observed count of a
        column therefore preserves its ranks. Shorter subsets of equal
        size can contain different rows and must be ranked afresh.
    """
    cdef:
        list ranks
        const cnp.intp_t[::1] observed
        const cnp.npy_bool[::1] repeated

    def __cinit__(
        self,
        Py_ssize_t size,
        const cnp.intp_t[::1] observed,
        const cnp.npy_bool[::1] repeated,
    ):
        """Reserve one initially empty rank slot per sample.

        Args:
            size: Number of columns.
            observed: Optional vector of available observation counts.
            repeated: Optional mask of columns to retain.

        Raises:
            ValueError: If size is negative or a vector has the wrong
                length.
            MemoryError: If the slots cannot be allocated.
        """
        if (
            size < 0
            or (observed is not None and observed.shape[0] != size)
            or (repeated is not None and repeated.shape[0] != size)
        ):
            raise ValueError("expected one rank slot per sample")
        self.ranks = [None] * size
        self.observed = observed
        self.repeated = repeated

    cdef tuple _get(self, Py_ssize_t index, cnp.ndarray values):
        """Rank one filtered column, retaining only reusable results.

        Args:
            index: Sample position in the original matrix.
            values: Complete observations retained for this comparison.

        Returns:
            The centered ranks and tie flag from midranks.

        Raises:
            MemoryError: If sorting or allocating ranks fails.
        """
        if (
            self.observed is not None
            and values.shape[0] != self.observed[index]
        ):
            return midranks(values)
        ranks = self.ranks[index]
        if ranks is None:
            ranks = midranks(values)
            if self.repeated is None or self.repeated[index]:
                self.ranks[index] = ranks
        return ranks

    def pair(
        self,
        Py_ssize_t i,
        Py_ssize_t j,
        cnp.ndarray x not None,
        cnp.ndarray y not None,
    ):
        """Look up ranks for a complete pair in feature order.

        Args:
            i: Zero-based sample index for x.
            j: Zero-based sample index for y.
            x: First column after filtering the pair.
            y: Second column after filtering the same rows.

        Returns:
            Two pairs of centered ranks and tie flags. Self-comparisons
            share one ranking. The caller must leave returned ranks
            unchanged for later comparisons.

        Raises:
            IndexError: If a sample index is outside the matrix.
            ValueError: If the inputs are not aligned vectors.
            MemoryError: If ranking exhausts memory.
        """
        if i < 0 or i >= len(self.ranks) or j < 0 or j >= len(self.ranks):
            raise IndexError("sample index out of bounds")
        if x.ndim != 1 or y.ndim != 1 or x.shape[0] != y.shape[0]:
            raise ValueError("expected aligned sample vectors")
        if i == j:
            ranks = self.ranks[i]
            if ranks is None:
                ranks = midranks(x)
            return ranks, ranks
        return self._get(i, x), self._get(j, y)


@cython.boundscheck(False)
@cython.wraparound(False)
def column_ranks(
    const _Number[:, :] values not None,
    const cnp.npy_bool[:, :] missing not None,
):
    """Rank each sample independently, putting missing features first.

    Args:
        values: Aligned native numeric matrix with one feature per row.
            Widen float16 to float32 before calling.
        missing: Boolean mask of the same shape, including all NaNs.

    Returns:
        A column-major matrix of one-based ranks and a vector of missing
        counts per sample. Missing entries receive consecutive ranks in
        input order. Observed ties share a midrank.

    Raises:
        TypeError: If the buffers have unsupported types.
        ValueError: If the matrix and mask shapes differ.
        MemoryError: If the ranks or sorting buffers cannot be allocated.

    Notes:
        Reuse a column buffer and row indices to sort only observations.
        Each run in sorted positions ``[start, stop)`` gets the number of
        missing features plus ``(start + stop + 1) / 2``. Float32 holds
        every half-integer through 2**23 exactly. Use float64 beyond that.
        A column of n features with k observations takes O(n + k log k)
        time and O(n) workspace beyond the rank matrix.

    Examples:
        >>> import numpy as np
        >>> from icikt import _moments
        >>> x = np.array([[2., 0.], [2., 0.], [1., 3.]])
        >>> ranks, counts = _moments.column_ranks(x, x == 0)
        >>> ranks.tolist()
        [[2.5, 1.0], [2.5, 2.0], [1.0, 3.0]]
        >>> counts.tolist()
        [0, 2]
    """
    cdef:
        Py_ssize_t n = values.shape[0], p = values.shape[1]
        Py_ssize_t i, j, k, count, start, stop
        cnp.ndarray buffer, result
        _Number[::1] observed
        _Number value
        cnp.intp_t[::1] rows, counts
        const cnp.intp_t[::1] order
        cnp.NPY_SORTKIND kind = cnp.NPY_QUICKSORT
        double[::1] ranks
        double rank

    if missing.shape[0] != n or missing.shape[1] != p:
        raise ValueError("expected a matching missing-value mask")

    result = np.empty(
        (n, p), dtype=np.float32 if n <= 2**23 else np.float64, order="F"
    )
    buffer = np.empty(n, dtype=np.asarray(values).dtype)
    observed = buffer
    rows = np.empty(n, dtype=np.intp)
    counts = np.empty(p, dtype=np.intp)
    ranks = np.empty(n)
    if sizeof(_Number) <= 2:
        kind = cnp.NPY_MERGESORT

    for j in range(p):
        count = k = 0
        with nogil:
            for i in range(n):
                if missing[i, j]:
                    count += 1
                    ranks[i] = count
                else:
                    observed[k] = values[i, j]
                    rows[k] = i
                    k += 1
            counts[j] = count
        if k:
            order = cnp.PyArray_ArgSort(buffer[:k], 0, kind)
            with nogil:
                start = 0
                while start < k:
                    value = observed[order[start]]
                    stop = start + 1
                    while stop < k and observed[order[stop]] == value:
                        stop += 1
                    rank = count + (start + stop + 1) * 0.5
                    for i in range(start, stop):
                        ranks[rows[order[i]]] = rank
                    start = stop
        result[:, j] = ranks.base
    return result, counts.base


@cython.boundscheck(False)
@cython.wraparound(False)
cpdef tuple rank_products(const double[::1] x, const double[::1] y, bint tied):
    """Compute the numerator and optional denominator of Spearman's rho.

    Args:
        x: Contiguous one-dimensional native float64 buffer of centered
            midranks in observation order.
        y: Centered midranks for the same observations in the same
            format and order as ``x``.
        tied: Whether either sample has ties. The caller supplies this
            flag because the loop does not check for repeated ranks.

    Returns:
        A pair ``(product, norm)``. The first value is the dot product
        of the rank vectors. The second is the product of their Euclidean
        norms, or ``None`` when the caller can use the untied formula
        ``n * (n**2 - 1) / 12`` for ``n`` observations.

    Raises:
        TypeError: If a sample does not support the buffer protocol.
        ValueError: If the lengths differ or a buffer is noncontiguous
            or has the wrong dimension, dtype or byte order.

    Notes:
        Centered rank products are multiples of one quarter bounded in
        magnitude by ``n**2 / 4``. A block sums exactly when its length
        times ``n**2`` is at most ``2**53``. Use four independent sums
        per block and compensate for rounding between blocks.

        Skip the norms only for untied samples that satisfy this bound.
        Otherwise, sum the squares in the same order as the cross product
        to preserve perfect correlations.

    Examples:
        >>> import numpy as np
        >>> from icikt import _moments
        >>> ranks = np.array([-1.0, 0.0, 1.0])
        >>> _moments.rank_products(ranks, -ranks, False)
        (-2.0, None)
    """
    cdef:
        Py_ssize_t size = x.shape[0], end = size - size % 4
        Py_ssize_t start, stop, i, j
        double a, b
        bint norms = tied or RANK_BLOCK * <double>size * size > 2.0 ** 53
        double[4] cross, left, right
        _Sum xy = _Sum(0, 0), xx = _Sum(0, 0), yy = _Sum(0, 0)

    if y.shape[0] != size:
        raise ValueError("x and y must have the same length")
    with nogil:
        for start from 0 <= start < end by RANK_BLOCK:
            stop = min(start + RANK_BLOCK, end)
            for j in range(4):
                cross[j] = left[j] = right[j] = 0.0
            for i in range(start, stop, 4):
                for j in range(4):
                    a = x[i + j]
                    b = y[i + j]
                    cross[j] += a * b
                    if norms:
                        left[j] += a * a
                        right[j] += b * b
            _add(&xy, (cross[0] + cross[1]) + (cross[2] + cross[3]))
            if norms:
                _add(&xx, (left[0] + left[1]) + (left[2] + left[3]))
                _add(&yy, (right[0] + right[1]) + (right[2] + right[3]))
        for i in range(end, size):
            _add(&xy, x[i] * y[i])
            if norms:
                _add(&xx, x[i] * x[i])
                _add(&yy, y[i] * y[i])

    return xy.value, sqrt(xx.value * yy.value) if norms else None


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def spearman_cdf(int size):
    """Tabulate the exact lower tail of Spearman's squared rank distance.

    Args:
        size: Number of paired observations without ties, from 3 to 9
            inclusive.

    Returns:
        A tuple of probabilities indexed by integer distance ``d`` from
        zero through ``size * (size**2 - 1) / 3``. Entry ``d`` is the
        probability that the sum of squared rank differences is at most
        ``d`` under a uniform random permutation. Only even distances
        occur, so each odd index repeats the preceding probability.

    Raises:
        TypeError: If ``size`` cannot be converted to an integer.
        ValueError: If ``size`` is outside the supported range.
        OverflowError: If ``size`` does not fit in a C ``int``.
        MemoryError: If the permutation counts cannot be allocated.

    Notes:
        Half the distance is the sum of the rank gaps over inversions.
        Swapping an adjacent inverted pair removes its gap from that sum
        and twice its gap from the squared distance.

        Count permutations of each subset by half-distance. Appending
        a rank adds the sum of its gaps to the larger ranks in the subset.
        Scanning ranks downwards increases this shift by one per larger
        rank at each step. Track the largest reachable half-distance to
        skip empty bins. All counts are bounded by ``9!``.

    Examples:
        >>> from icikt import _moments
        >>> _moments.spearman_cdf(3)[2:4]
        (0.5, 0.5)
    """
    cdef:
        int width, subset, previous, rank, bit, shift, larger, k
        int total = 1, cumulative = 0
        int[1 << EXACT_LIMIT] reach
        cnp.uint32_t[:, ::1] counts
        object probability

    if not 3 <= size <= EXACT_LIMIT:
        raise ValueError("exact Spearman probabilities require 3 to 9 ranks")
    width = size * (size * size - 1) // 6 + 1
    counts = np.zeros((1 << size, width), dtype=np.uint32)
    counts[0, 0] = 1
    reach[0] = 0
    with nogil:
        for subset in range(1, 1 << size):
            larger = shift = 0
            reach[subset] = 0
            for rank in range(size - 1, -1, -1):
                bit = 1 << rank
                if subset & bit:
                    previous = subset ^ bit
                    for k in range(reach[previous] + 1):
                        counts[subset, k + shift] += counts[previous, k]
                    reach[subset] = max(reach[subset], reach[previous] + shift)
                    larger += 1
                shift += larger
        for k in range(2, size + 1):
            total *= k

    probabilities = []
    for k in range(width):
        cumulative += counts[(1 << size) - 1, k]
        probability = cumulative / <double>total
        probabilities.append(probability)
        if k + 1 < width:
            probabilities.append(probability)
    return tuple(probabilities)


@cython.cdivision(True)
cpdef double spearman_as89(int size, int distance) except -1:
    """Approximate the lower tail of Spearman's squared rank distance.

    Args:
        size: Number of paired observations without ties, from 10 to
            1290 inclusive.
        distance: Sum of squared differences between paired ranks. Must
            be even and between zero and ``size * (size**2 - 1) / 3``
            inclusive.

    Returns:
        The approximate probability of a distance at most ``distance``
        under a uniform random permutation, clipped to ``[0, 1]``. The
        maximum distance gives exactly one.

    Raises:
        TypeError: If an argument cannot be converted to an integer.
        ValueError: If ``size`` is outside the supported range or
            ``distance`` is odd or outside the range for that sample size.
        OverflowError: If an argument does not fit in a C ``int``.

    Notes:
        Algorithm AS 89 uses an Edgeworth expansion about the normal
        distribution. Evaluate the polynomials in Horner form. Since
        distances are even, the continuity correction for the inclusive
        tail places the boundary at ``distance + 1``.

    References:
        Best and Roberts (1975), Algorithm AS 89, doi:10.2307/2347111.

    Examples:
        >>> from icikt import _moments
        >>> _moments.spearman_as89(10, 164)
        0.5
    """
    cdef:
        double scale, z, q, first, second, third
        double correction, normal, probability

    if not EXACT_LIMIT < size <= AS89_LIMIT:
        raise ValueError("AS 89 requires 10 to 1290 ranks")
    scale = size * (<double>size * size - 1) / 6
    if not 0 <= distance <= 2 * scale or distance % 2:
        raise ValueError("invalid squared rank distance")
    if distance == 2 * scale:
        return 1.0
    with nogil:
        z = (distance + 1.0 - scale) * sqrt(size - 1) / scale
        q = z * z
        first = 0.2274 - 0.0758 * q
        second = 0.2531 + q * (0.1033 + q * (-0.0879 + q * 0.0072))
        third = -0.0831 + q * (0.0131 - q * 0.00046)
        third = 0.1745 + q * (0.3932 + q * (-0.0151 + q * third))
        correction = (first + (second + third / size) / size) / size
        normal = erfc(-z / sqrt(2.0)) / 2
        probability = normal - z * exp(-q / 2) * correction
    return min(1.0, max(0.0, probability))


@cython.cdivision(True)
cdef double _central(double square, double df) noexcept nogil:
    """Sum the power series for the central correlation probability.

    Args:
        square: Squared absolute correlation ``r**2`` in the interval
            from zero through ``2 / (df + 2)``.
        df: Positive degrees of freedom for the Student t test.

    Returns:
        The series multiplier. Multiply it by ``r * (1 - r**2)**(df / 2)``
        and twice the null density at zero to obtain the probability
        between ``-r`` and ``r``.

    Notes:
        The caller limits the argument to the central region so the
        positive terms decrease rapidly. The sum starts at one and
        includes the first term no larger than ``2**-56``.
    """
    cdef:
        double term = 1.0, order = 1.0
        _Sum total = _Sum(1, 0)

    while term > NEGLIGIBLE:
        term *= square * (df + 2 * order - 1) / (2 * order + 1)
        _add(&total, term)
        order += 1
    return total.value


@cython.cdivision(True)
cdef double _tail(double odds, double df) noexcept nogil:
    """Evaluate the continued fraction for the correlation tails.

    Args:
        odds: Ratio ``(1 - r**2) / r**2`` for an absolute correlation
            satisfying ``2 / (df + 2) < r**2 < 1``.
        df: Positive degrees of freedom for the Student t test.

    Returns:
        The continued fraction multiplier. Multiply it by
        ``(1 - r**2)**(df / 2) / (df * r)`` and twice the null density
        at zero to obtain the two-sided probability.

    Notes:
        Let ``J(k)`` integrate ``(u - r)**k`` against the unnormalized
        density from ``r`` to one. Integration by parts gives
        ``k (1 - r²) J(k - 1) = (df + 2k) r J(k) + (df + k) J(k + 1)``.
        Substituting successive ratios into
        ``r J(0) + J(1) = (1 - r²)**(df / 2) / df`` gives a continued
        fraction with positive numerators. Its convergents alternate
        about the limit, so the last step bounds the truncation error.
        Sum the steps until their magnitude falls to ``2**-56`` or less.
    """
    cdef:
        double step = 1.0, ratio = 1.0, order = 1.0
        double width, numerator, product
        _Sum total = _Sum(1, 0)

    while fabs(step) > NEGLIGIBLE:
        width = df + 2 * order
        numerator = order * (df + order - 1) * odds / ((width - 2) * width)
        product = numerator * ratio
        ratio = 1.0 / (1.0 + product)
        step *= -product * ratio
        _add(&total, step)
        order += 1
    return total.value


@cython.cdivision(True)
cdef double _student_t(
    double r, Py_ssize_t df, double density_at_zero
) noexcept nogil:
    """Evaluate the two-sided probability for a validated correlation.

    Args:
        r: Absolute correlation strictly below one.
        df: Positive degrees of freedom.
        density_at_zero: Null density of the signed correlation at zero.

    Returns:
        The central series complement or the directly integrated tail,
        whichever avoids cancellation.
    """
    cdef:
        double square = r * r
        double complement = (1 - r) * (1 + r)
        double log_base = log1p(-square) if square <= 0.5 else log(complement)
        double factor = 2 * density_at_zero * exp(df / 2.0 * log_base)

    if square <= 2.0 / (df + 2.0):
        return 1.0 - factor * r * _central(square, df)
    return factor / (df * r) * _tail(complement / square, df)


def student_t(double r, Py_ssize_t df, double density_at_zero):
    """Compute the two-sided Student t p-value for a correlation.

    Args:
        r: Absolute correlation in ``[0, 1)``. The caller handles perfect
            correlations separately.
        df: Positive integer degrees of freedom, usually the number of
            paired observations minus two.
        density_at_zero: Null density of the signed correlation at zero,
            ``1 / beta(1/2, df/2)``. The caller supplies this value for
            the given ``df``. It is not checked here.

    Returns:
        The null probability of an absolute correlation at least ``r``.
        Very small probabilities can underflow to zero in double precision.

    Raises:
        TypeError: If an argument cannot be converted to the required
            numeric type.
        ValueError: If ``df`` is less than one or ``r`` is NaN or outside
            ``[0, 1)``.
        OverflowError: If ``df`` does not fit in a ``Py_ssize_t`` or a
            numeric conversion overflows.

    Notes:
        The null density at correlation ``u`` is proportional to
        ``(1 - u**2)**(df / 2 - 1)``. For ``r**2 <= 2 / (df + 2)``,
        subtract the central probability from one. Beyond this point,
        integrate the tails directly to avoid cancellation.

    Examples:
        >>> from icikt import _moments
        >>> round(_moments.student_t(0.5, 2, 0.5), 12)
        0.5
    """
    cdef double probability
    if df < 1 or not 0 <= r < 1:
        raise ValueError("expected positive df and r in [0, 1)")
    with nogil:
        probability = _student_t(r, df, density_at_zero)
    return probability


@cython.boundscheck(False)
@cython.wraparound(False)
def pearson_batch(
    const cython.floating[:, :] columns not None,
    const cnp.intp_t[:] first not None,
    const cnp.intp_t[:] second not None,
    coefficients,
    pvalues,
    counts,
    double[:, ::1] workspace,
    bint pairwise,
    alternative,
    density_at_zero,
    compared=None,
):
    """Compute a batch of Pearson tests in selection order.

    Args:
        columns: Aligned native float32 or float64 matrix with one
            sample per row and one feature per column.
        first: First sample index of each comparison.
        second: Corresponding second sample indices.
        coefficients: Contiguous float64 output for the correlations.
        pvalues: Contiguous float64 output for the probabilities.
        counts: Contiguous intp output for retained observation counts.
        workspace: Two contiguous float64 rows long enough to hold
            any retained pair. May be None for complete float64 data.
        pairwise: Drop NaNs independently for each pair. Otherwise
            columns must already contain the common observations.
        alternative: One of "two-sided", "greater" and "less".
        density_at_zero: Callable returning the null correlation density
            at zero given positive degrees of freedom.
        compared: Optional boolean selection mask for matrix outputs.

    Returns:
        No value. Writes table rows or both triangles of the matrices.
        Pairs with fewer than three retained rows, a constant sample or
        a retained infinity keep their counts and receive NaN for both
        statistics.

    Raises:
        TypeError: If the input buffers have unsupported types.
        ValueError: If buffer shapes disagree, the alternative is
            invalid or the workspace is too small.
        IndexError: If a sample index is outside the matrix.

    Notes:
        The caller provides disjoint buffers for all writes. Complete doubles
        need no copies. Other pairs share two double buffers for aligned
        observations in feature order. The numeric loop releases the GIL
        except when looking up a density for a new observation count.
        A batch of p pairs and n features takes O(p * n) time and at
        most O(n) additional space.

    Examples:
        >>> from icikt import _moments, _pearson
        >>> import numpy as np
        >>> data = np.array([[1., 2., 3.], [3., 2., 1.]])
        >>> i = np.array([0], dtype=np.intp)
        >>> rho, p, n = np.empty(1), np.empty(1), np.empty_like(i)
        >>> _moments.pearson_batch(data, i, i + 1, rho, p, n, None,
        ...                        False, "less", _pearson._density_at_zero)
        >>> rho.tolist(), p.tolist(), n.tolist()
        ([-1.0], [0.0], [3])
    """
    cdef:
        CorrelationOutput output
        Py_ssize_t n = columns.shape[1], size = columns.shape[0]
        Py_ssize_t length = first.shape[0], i, j, k, row, count, previous = 0
        Py_ssize_t capacity = 0
        double[::1] left, right
        double x, y, rho, r, probability, density = 0
        bint two_sided = alternative == "two-sided"
        bint greater = alternative == "greater"

    if not two_sided and not greater and alternative != "less":
        raise ValueError("invalid alternative")
    if second.shape[0] != length:
        raise ValueError("expected one entry per comparison")
    output = CorrelationOutput(
        size, length, coefficients, pvalues, counts, compared
    )
    if pairwise or cython.floating is float:
        if workspace is None or workspace.shape[0] != 2:
            raise ValueError("expected two workspace rows")
        capacity = workspace.shape[1]
        left, right = workspace[0], workspace[1]
    with nogil:
        for k in range(length):
            i, j = first[k], second[k]
            if i < 0 or i >= size or j < 0 or j >= size:
                raise IndexError("sample index out of bounds")
            count = n
            rho = NAN
            if pairwise or cython.floating is float:
                count = 0
                for row in range(n):
                    x = columns[i, row]
                    y = columns[j, row]
                    if count < capacity:
                        left[count] = x
                        right[count] = y
                    count += (not pairwise) | ((x == x) & (y == y))
                if count > capacity:
                    raise ValueError("insufficient workspace")
                if count >= 3:
                    rho = _coefficient(left[:count], right[:count])
            elif cython.floating is double:
                if count >= 3:
                    rho = _coefficient(columns[i], columns[j])
            if rho != rho:
                probability = NAN
            else:
                r = fabs(rho)
                if r == 1.0:
                    probability = 0.0
                else:
                    if count != previous:
                        with gil:
                            density = density_at_zero(count - 2)
                        previous = count
                    probability = _student_t(r, count - 2, density)
                if not two_sided:
                    probability *= 0.5
                    if (rho > 0) != greater:
                        probability = 1.0 - probability
            if output.matrix:
                output.store(k, i, j, rho, probability, count)
            else:
                output.coefficients[k] = rho
                output.pvalues[k] = probability
                output.counts[k] = count


@cython.cdivision(True)
cpdef tuple spearman_test(
    tuple pair, alternative, bint continuity, exact_cdf, density_at_zero
):
    """Calculate Spearman's rho and its p-value from two rankings.

    Args:
        pair: Two (centered midranks, tied) pairs in observation order.
            A missing rank vector marks an undefined ranking.
        alternative: One of "two-sided", "less" and "greater".
        continuity: Apply R's correction to the Student t approximation.
        exact_cdf: Callable returning exact lower tails by sample size.
        density_at_zero: Callable returning the null correlation density
            at zero given positive degrees of freedom.

    Returns:
        The coefficient and p-value. Both are NaN for a missing rank
        vector or fewer than three paired ranks.

    Raises:
        ValueError: If rank lengths differ or the alternative is invalid.
        MemoryError: If allocating an exact distribution fails.

    Notes:
        Untied ranks use the exact permutation distribution through nine
        observations and AS 89 through 1,290. Reversing one ranking
        negates the dot product, so both tails use the same lower tail
        of squared distance. For ties or longer vectors, choose the tail
        before applying the continuity correction to the correlation.
        Twice the squared norm of untied ranks is n * (n² - 1) / 6.
        For long samples compute this scale and its increment as Python
        integers before conversion to avoid overflow and double rounding.

    Examples:
        >>> from icikt import _moments, _pearson, _spearman
        >>> ranks = _moments.midranks([1, 2, 3, 4])
        >>> _moments.spearman_test((ranks, ranks), "greater", False,
        ...                        _spearman._exact_cdf,
        ...                        _pearson._density_at_zero)
        (1.0, 0.041666666666666664)
    """
    cdef:
        bint two_sided = alternative == "two-sided"
        bint less = alternative == "less"
        bint tied
        Py_ssize_t size
        double product, scale, rho, tested, probability, density
        int distance

    if not two_sided and not less and alternative != "greater":
        raise ValueError("invalid alternative")
    (left, tied_x), (right, tied_y) = pair
    if left is None or right is None or left.size < 3:
        return NAN, NAN

    size = left.size
    tied = tied_x or tied_y
    product, norm = rank_products(left, right, tied)
    if two_sided:
        less = product < 0
    if size <= AS89_LIMIT:
        scale = size * (<double>size * size - 1) / 6
    else:
        exact_scale = left.size * (left.size ** 2 - 1) // 6
        scale = exact_scale
    if tied or size > AS89_LIMIT:
        rho = product / (scale / 2 if norm is None else <double>norm)
        rho = min(1.0, max(-1.0, rho))
        tested = rho
        if continuity:
            if size <= AS89_LIMIT:
                scale += 1
            else:
                scale = exact_scale + 1
            tested += (1 - rho) / scale
        if fabs(tested) == 1.0:
            probability = 0.0
        else:
            density = density_at_zero(size - 2)
            with nogil:
                probability = _student_t(fabs(tested), size - 2, density) / 2
        if (tested > 0) == less:
            probability = 1.0 - probability
    else:
        rho = (2 * product) / scale
        distance = <int>(scale + 2 * product if less else scale - 2 * product)
        if size <= EXACT_LIMIT:
            probability = exact_cdf(size)[distance]
        else:
            probability = spearman_as89(size, distance)
    if two_sided:
        probability = min(1.0, 2 * probability)
    return rho, probability


def spearman_batch(
    columns,
    const cnp.intp_t[:] first not None,
    const cnp.intp_t[:] second not None,
    coefficients,
    pvalues,
    counts,
    cache,
    missing,
    alternative,
    bint continuity,
    complete_pair,
    exact_cdf,
    density_at_zero,
    compared=None,
):
    """Rank and test a bounded selection of Spearman comparisons.

    Args:
        columns: Numeric samples in feature order, one per row.
        first: First sample index of each comparison.
        second: Corresponding second sample indices.
        coefficients: Contiguous float64 output for correlations.
        pvalues: Contiguous float64 output for probabilities.
        counts: Contiguous intp output for observation counts.
        cache: SpearmanRanks or a dictionary of indices to SpearmanOrder
            snapshots for this selection.
        missing: Per-sample NaN masks for pairwise deletion, else None.
        alternative: One of "two-sided", "less" and "greater".
        continuity: Whether to correct the Student t approximation.
        complete_pair: Callable filtering two samples by their masks.
        exact_cdf: Callable returning exact lower tails by sample size.
        density_at_zero: Callable returning the null correlation density
            at zero given positive degrees of freedom.
        compared: Optional boolean selection mask for matrix outputs.

    Returns:
        No value. Writes table rows or both triangles of the matrices.

    Raises:
        ValueError: If shapes disagree or the alternative is invalid.
        IndexError: If a sample index is outside the matrix.
        KeyError: If a selected sample lacks a prepared order.
        TypeError: If the cache contains an invalid order.
        MemoryError: If allocating rank vectors or the row map fails.

    Notes:
        Complete rankings skip column access on cache hits. Prepared
        orders share one row map across all pairs in this batch. The
        numeric scans release the GIL. Each pair takes linear time
        after sorting, except when a subset needs a fresh sort.

    Examples:
        >>> import numpy as np
        >>> from icikt import _masking, _moments, _pearson, _spearman
        >>> data = np.array([[1, 2, 3], [3, 2, 1]])
        >>> cache = _moments.SpearmanRanks(2, None, None)
        >>> i = np.array([0], dtype=np.intp)
        >>> rho, p, n = np.empty(1), np.empty(1), np.empty_like(i)
        >>> _moments.spearman_batch(
        ...     data, i, i + 1, rho, p, n, cache, None, "two-sided", False,
        ...     _masking.complete_pair, _spearman._exact_cdf,
        ...     _pearson._density_at_zero,
        ... )
        >>> rho.tolist(), p.tolist(), n.tolist()
        ([-1.0], [0.3333333333333333], [3])
    """
    cdef:
        CorrelationOutput output
        Py_ssize_t k, i, j, n, size = len(columns), length = first.shape[0]
        SpearmanRanks ranks
        SpearmanOrder left, right
        cnp.intp_t[::1] positions

    if second.shape[0] != length:
        raise ValueError("expected one entry per comparison")
    output = CorrelationOutput(
        size, length, coefficients, pvalues, counts, compared
    )
    if length == 0:
        return
    n = len(columns[0])
    if isinstance(cache, dict):
        ranks = None
        positions = np.empty(n, dtype=np.intp)
    else:
        ranks = cache
        if ranks is None or len(ranks.ranks) != size:
            raise ValueError("expected one rank slot per sample")
    for k in range(length):
        i, j = first[k], second[k]
        if i < 0 or i >= size or j < 0 or j >= size:
            raise IndexError("sample index out of bounds")
        if ranks is None:
            left, right = cache[i], cache[j]
            if left is None or right is None:
                raise TypeError("expected prepared sample orders")
            n, pair = left._pair(right, positions)
        elif missing is None:
            a, b = ranks.ranks[i], ranks.ranks[j]
            if a is None:
                a = ranks._get(i, columns[i])
            if b is None:
                b = a if i == j else ranks._get(j, columns[j])
            pair = a, b
            del a, b
        else:
            a, b = complete_pair(columns[i], columns[j], missing[i], missing[j])
            n = len(a)
            if n < 3:
                pair = (None, True), (None, True)
            else:
                pair = ranks.pair(i, j, a, b)
            del a, b
        result = spearman_test(
            pair, alternative, continuity, exact_cdf, density_at_zero
        )
        output.store(k, i, j, result[0], result[1], n)
        del pair
