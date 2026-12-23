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
"""Generate Gaussian noise with repeating standard deviations.

``add_uniform_noise()`` calls ``normal_draws()`` to fill its replicates from a
NumPy random generator. Standard deviations of zero consume no draws.
"""

cimport cython
cimport numpy as cnp
from libc.math cimport isfinite

import numpy as np


@cython.boundscheck(False)
@cython.wraparound(False)
cdef Py_ssize_t _positive_count(const double[:] scales) except -1 nogil:
    """Validate a full deviation cycle and count its positive entries.

    Args:
        scales: Aligned vector of standard deviations in draw order.

    Returns:
        The number of random draws needed for a complete cycle.

    Raises:
        ValueError: If the vector is empty or any entry is negative
            or nonfinite, even if the output would omit that entry.
    """
    cdef Py_ssize_t i, count = 0
    if not scales.shape[0]:
        raise ValueError("sd must contain finite, nonnegative deviations")
    for i in range(scales.shape[0]):
        if not isfinite(scales[i]) or scales[i] < 0:
            raise ValueError("sd must contain finite, nonnegative deviations")
        count += scales[i] > 0
    return count


@cython.wraparound(False)
def normal_draws(cnp.ndarray scales not None, tuple shape, generator):
    """Draw scaled Gaussian noise in replicate order.

    Args:
        scales: One-dimensional float64 array of nonnegative standard
            deviations. Repeat the vector across replicate boundaries.
        shape: Output shape with replicates first and input values last.
        generator: NumPy generator providing one standard normal variate
            per positive deviation.

    Returns:
        A float64 array of centered noise in C order. Entries with zero
        deviation are zero and consume no draws.

    Raises:
        TypeError: If the inputs have incompatible types.
        ValueError: If the shape or deviation vector is invalid.
        MemoryError: If the output or an aligned copy cannot be allocated.

    Notes:
        Scale a single deviation in a forward pass. For a vector, draw
        standard normals into a prefix of the result and walk backward
        to scale and scatter them in place. Each draw belongs at or after
        its original position, so no unread draw gets overwritten. Adding
        a zero mean preserves NumPy's sign for draws that round to zero.
        Work is linear in the vector and output sizes. Aligned input needs
        constant extra space beyond the output.

    Examples:
        >>> import numpy as np
        >>> from icikt import _sampling
        >>> rng = np.random.default_rng(42)
        >>> sd = np.array([1., 0., 2.])
        >>> x = _sampling.normal_draws(sd, (2, 2), rng)
        >>> (x == 0).tolist()
        [[False, True], [False, False]]
    """
    cdef:
        const double[:] sd
        double[::1] dest
        Py_ssize_t positive, active, remainder, i, j
        double scale

    if not cnp.PyArray_ISALIGNED(scales):
        scales = scales.copy()
    sd = scales
    with nogil:
        positive = _positive_count(sd)
    if not positive:
        return np.zeros(shape)
    if sd.shape[0] == 1:
        scale = sd[0]
        result = generator.standard_normal(size=shape)
        dest = result.reshape(-1)
        with nogil, cython.boundscheck(False):
            for i in range(dest.shape[0]):
                dest[i] = 0.0 + scale * dest[i]
        return result

    result = np.empty(shape)
    flat = result.reshape(-1)
    dest = flat
    active = (dest.shape[0] // sd.shape[0]) * positive
    remainder = dest.shape[0] % sd.shape[0]
    with nogil:
        for i in range(remainder):
            active += sd[i] > 0
    if active:
        generator.standard_normal(out=flat[:active])

    with nogil:
        j = remainder
        for i in range(dest.shape[0] - 1, -1, -1):
            if j == 0:
                j = sd.shape[0]
            j -= 1
            scale = sd[j]
            if scale > 0:
                active -= 1
                dest[i] = 0.0 + scale * dest[active]
            else:
                dest[i] = 0.0
    return result
