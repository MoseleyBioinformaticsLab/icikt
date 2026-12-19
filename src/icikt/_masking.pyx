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
"""Build missing-value masks for feature-by-sample matrices."""

cimport cython
cimport numpy as cnp
from libc.math cimport isfinite

import numpy as np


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
