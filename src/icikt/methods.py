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
"""
Python Information-Content-Informed Kendall Tau Correlation (ICIKT)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The icikt package provides a Python tool to calculate an
information-content-informed Kendall Tau correlation coefficient between
arrays, while also handling missing values or values which need to be removed.
"""

import functools
import itertools
import logging
import multiprocessing
from multiprocessing import shared_memory
import os
import sys

import numpy as np
from scipy import stats

from icikt import utility

try:
    import icikt.c_kendall_dis as _kendall
except ImportError as exc:
    msg = (
        "Could not load the icikt.c_kendall_dis extension. Reinstall icikt "
        "or rebuild it from the project root with 'python -m pip install -e .'."
    )
    raise ImportError(msg) from exc


def initialize_global_data(data):
    """Initialize the global data array using shared memory

    :param data: data input
    :return: global variable data
    """
    global globalShm
    globalShm = shared_memory.SharedMemory(create=True, size=data.nbytes)
    globalArray = np.ndarray(data.shape, dtype=data.dtype, buffer=globalShm.buf)
    globalArray[:] = data[:]
    return globalShm


def get_global_data(shmName, shape, dtype):
    """Retrieve global data from shared memory.

    :param shmName: Name of global data
    :param shape: Shape of global data
    :param dtype: dtype of global data
    :return: data ndarray
    """
    global globalShm
    if globalShm is None:
        globalShm = shared_memory.SharedMemory(name=shmName)
    return np.ndarray(shape, dtype=dtype, buffer=globalShm.buf)


def icikt_mp_wrapper(
    pairwiseIndices: np.ndarray,
    perspective: str,
    shm: shared_memory.SharedMemory,
    shape: tuple,
    dtype: np.dtype,
) -> tuple:
    """Wrapper function which is given to multiprocessing. This then calls the icikt method using the indices of pairwise combinations and the perspective.

    :param pairwiseIndices: Indices of pairwise combination
    :param perspective: perspective can be 'local' or 'global'. Default is 'global'.  Global includes (NA,NA) pairs in the calculation, while local does not.
    :param dtype: dtype in globalShm array
    :param shape: shape of global array
    :param shm: shared memory of global data
    :return: tuple result of the icikt method
    """

    globalDataArray = get_global_data(shm.name, shape, dtype)
    return icikt(
        globalDataArray[:, pairwiseIndices[0]],
        globalDataArray[:, pairwiseIndices[1]],
        perspective,
    )


def icikt(x: np.ndarray, y: np.ndarray, perspective: str = "global") -> tuple:
    """Finds missing values, and replaces them with a value slightly smaller than the minimum between both arrays.

    :param x: First array of data
    :param y: Second array of data
    :param perspective: perspective can be 'local' or 'global'. Default is 'global'.  Global includes (NA,NA) pairs in the calculation, while local does not.
    :return: tuple with correlation, pvalue, and tauMax values
    """

    def countRankTie(ranks: np.ndarray) -> tuple:
        """Counts rank ties.

        :param ranks: input array
        :return: tuple of int sums
        """
        count = np.bincount(ranks).astype("int64", copy=False)
        count = count[count > 1]

        return (
            (count * (count - 1) // 2).sum(),
            (count * (count - 1.0) * (count - 2)).sum(),
            (count * (count - 1.0) * (2 * count + 5)).sum(),
        )

    def normtestFinish(z: float) -> tuple:
        """Common code between all the normality-test functions.

        :param z: z value
        :return: tuple of z(float) and prob(int or float or None)
        """
        prob = 2 * stats.norm.sf(np.abs(z))

        if z.ndim == 0:
            z = z[()]

        return z, prob

    if perspective == "local":
        matchNA = np.logical_and(np.isnan(x), np.isnan(y))
        x = x[np.logical_not(matchNA)]
        y = y[np.logical_not(matchNA)]

    if x.size != y.size:
        raise ValueError(
            "All inputs to `kendalltau` must be of the same "
            f"size, found x-size {x.size} and y-size {y.size}"
        )
    elif not x.size or not y.size:
        # Return NaN if arrays are empty
        return np.nan, np.nan, np.nan

    naReplaceX = np.nanmin(x) - 0.1
    naReplaceY = np.nanmin(y) - 0.1
    np.nan_to_num(x, copy=False, nan=naReplaceX)
    np.nan_to_num(y, copy=False, nan=naReplaceY)

    size = x.size
    perm = np.argsort(y)  # sort on y and convert y to dense ranks
    x, y = x[perm], y[perm]
    y = np.r_[True, y[1:] != y[:-1]].cumsum(dtype=np.intp)

    # stable sort on x and convert x to dense ranks
    perm = np.argsort(x, kind="mergesort")
    x, y = x[perm], y[perm]
    x = np.r_[True, x[1:] != x[:-1]].cumsum(dtype=np.intp)

    dis = _kendall.kendall_dis(x, y)  # discordant pairs

    obs = np.r_[True, (x[1:] != x[:-1]) | (y[1:] != y[:-1]), True]
    cnt = np.diff(np.nonzero(obs)[0]).astype("int64", copy=False)

    ntie = (cnt * (cnt - 1) // 2).sum()  # joint ties
    xtie, x0, x1 = countRankTie(x)  # ties in x, stats
    ytie, y0, y1 = countRankTie(y)  # ties in y, stats

    tot = (size * (size - 1)) // 2

    if xtie == tot or ytie == tot:
        return np.nan, np.nan, np.nan
    # Note that tot = con + dis + (xtie - ntie) + (ytie - ntie) + ntie
    #               = con + dis + xtie + ytie - ntie
    conMinusDis = tot - xtie - ytie + ntie - 2 * dis
    tau = conMinusDis / np.sqrt((tot - xtie) * (tot - ytie))
    conPlusDis = tot - xtie - ytie + ntie
    tauMax = conPlusDis / np.sqrt((tot - xtie) * (tot - ytie))

    # Limit range to fix computational errors
    tau = min(1.0, max(-1.0, tau))

    # The p-value calculation is the same for all variants since the p-value
    # depends only on conMinusDis.
    if (xtie == 0 and ytie == 0) and (size <= 33 or min(dis, tot - dis) <= 1):
        # method = 'exact'
        pvalue = stats.kendalltau(x, y, method="exact").pvalue
    else:
        # method = 'asymptotic'
        # conMinusDis is approx normally distributed with this variance [3]_
        m = size * (size - 1.0)
        var = (
            (m * (2 * size + 5) - x1 - y1) / 18
            + (2 * xtie * ytie) / m
            + x0 * y0 / (9 * m * (size - 2))
        )
        zVal = conMinusDis / np.sqrt(var)
        _, pvalue = normtestFinish(zVal)

    return tau, pvalue, tauMax


# Initialize global data variable
globalShm = None


def iciktArray(
    dataArray: np.ndarray,
    globalNA: list[float] = [float("nan"), float("inf"), 0.0],
    perspective: str = "global",
    scaleMax: bool = True,
    diagGood: bool = True,
    chunkSize: int = 1,
    includeOnly: tuple or int or float or None = None,
    nProcess: int | str = 1,
) -> tuple:
    """Calls iciKT to calculate ICI-Kendall-Tau between every combination of
    columns in the input 2d array, dataArray. Also replaces any instance of the globalNA in the array with np.nan.

    :param dataArray: 2d array with columns of data to analyze
    :param globalNA: Optional list of values to be considered "missing". Default is NaN, Inf, and 0.
    :param perspective: perspective can be 'local' or 'global'. Default is 'global'.  Global includes (NA,NA) pairs in the calculation, while local does not.
    :param scaleMax: should everything be scaled compared to the maximum correlation?
    :param diagGood: should the diagonal entries reflect how many entries in the sample were "good"?
    :param chunkSize: What should the size of the chunks be for multiprocessing? Default is 1.
    :param includeOnly: only run correlations of specified columns/combinations
    :param nProcess: how many multithreaded processes to use. May speed up calculations. Default is 1. 'all' may be passed to use all available cores.
    :return: tuple of the output correlations, raw correlations, pvalues, and max tau 2d arrays

    Future Parameters:
    featureNA
    sampleNA

    """

    # check if we have an integer or string nProcess, and set the right number of things
    if isinstance(nProcess, str):
        if nProcess == "all":
            nProcess = os.cpu_count()
        else:
            try:
                nProcess = int(nProcess)
            except ValueError:
                logging.warning(
                    "nProcess should have been an integer, or the string 'all', setting to 1 process."
                )
                nProcess = 1

    excludeLoc = utility.setupMissingMatrix(dataArray, globalNA)
    if perspective == "local" and excludeLoc.any():
        if np.issubdtype(dataArray.dtype, np.inexact):
            dataArray = dataArray.copy()
        else:
            observed = ~excludeLoc
            _, ranks = np.unique(dataArray[observed], return_inverse=True)
            dataArray = np.empty(dataArray.shape, dtype=float)
            dataArray[observed] = ranks
        dataArray[excludeLoc] = np.nan

    # creating empty output arrays of correct size
    size = dataArray.shape[1]
    corrArray, pvalArray, tauMaxArray = (
        np.zeros([size, size]),
        np.zeros([size, size]),
        np.zeros([size, size]),
    )

    # generating all pairwise comparison combinations
    iPC = itertools.combinations(range(size), 2)
    pairwiseComparisons = np.ndarray(shape=(2, (size * (size - 1)) // 2))
    count = 0
    for i in iPC:
        pairwiseComparisons[0, count] = i[0]
        pairwiseComparisons[1, count] = i[1]
        count = count + 1

    if not diagGood:
        extraComparisons = np.tile(np.arange(size), 2).reshape(2, -1)
        pairwiseComparisons = np.concatenate(
            (pairwiseComparisons, extraComparisons), axis=1
        )

    pairwiseComparisons = pairwiseComparisons.astype(int)

    # if includeOnly is used and only specific comparisons are wanted, subset pairwiseComparisons
    if includeOnly is not None:
        # if one int/float is given, subset to all comparisons including this number
        if type(includeOnly) in (int, float):
            include = [i == includeOnly for i in pairwiseComparisons]
            include = np.logical_or(include[0], include[1])
            pairwiseComparisons = pairwiseComparisons[:, include]
        elif type(includeOnly) == tuple:
            # if two lists of equal length are given in a tuple, convert to ndarray and set this as the pairwiseComparisons
            if len(includeOnly) == 2:
                if len(includeOnly[0]) == len(includeOnly[1]):
                    pairwiseComparisons = np.asarray(includeOnly)
                else:
                    logging.error("Comparison lists need to be the same size")
                    sys.exit(1)
            else:
                logging.error("Only two lists should be given")
                sys.exit(1)

    shm = initialize_global_data(dataArray)
    try:
        wrapperWithSharedMemory = functools.partial(
            icikt_mp_wrapper,
            perspective=perspective,
            shm=shm,
            shape=dataArray.shape,
            dtype=dataArray.dtype,
        )

        # calls iciKT to calculate ICIKendallTau for every combination in product and stores in a list]
        with multiprocessing.get_context("spawn").Pool(nProcess) as pool:
            tempList = pool.map(
                wrapperWithSharedMemory,
                pairwiseComparisons.T,
                chunksize=chunkSize,
            )
    finally:
        shm.close()
        shm.unlink()

    # separates+stores the correlation, pvalue, and tauMax data from every combination at the correct
    # location in the output arrays
    for i, (corr, pval, taumax) in zip(pairwiseComparisons.T, tempList):
        corrArray[i[0], i[1]] = corrArray[i[1], i[0]] = corr
        pvalArray[i[0], i[1]] = pvalArray[i[1], i[0]] = pval
        tauMaxArray[i[0], i[1]] = tauMaxArray[i[1], i[0]] = taumax

    if scaleMax:
        maxCor = np.nanmax(tauMaxArray)
        outArray = corrArray / maxCor
    else:
        outArray = corrArray

    if diagGood:
        nGood = np.sum(~excludeLoc, axis=0)
        np.fill_diagonal(outArray, nGood / max(nGood))

    return outArray, corrArray, pvalArray, tauMaxArray
