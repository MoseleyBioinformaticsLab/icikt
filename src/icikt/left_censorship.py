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
import numpy as np
from scipy import stats

from icikt import utility


def leftCensorTest(
    dataArray: np.ndarray,
    globalNA: list[float] = [float("nan"), float("inf"), 0],
    sampleClasses: np.ndarray = None,
) -> dict:
    """Does a binomial test to check if the most likely cause of missing values is due to values being below the limit
     of detection, or coming from a  left-censored distribution.

    :param dataArray: Numeric data to perform test on.
    :param globalNA: Optional list of values to be considered "missing". Default is NaN, Inf, and 0.
    :param sampleClasses: Which samples are in which class.
    :return: dict with values and binomtest results
    """
    # If sampleClasses not given, set everything to the same class 'A'
    if sampleClasses is None:
        sampleClasses = np.full(shape=dataArray.shape[1], fill_value="A")

    # Split based on sampleClasses
    splitIndices = {
        cls: np.where(sampleClasses == cls)[0]
        for cls in set(sampleClasses.flat)
    }

    # Set up missingData matrix
    missingLoc = utility.setupMissingMatrix(dataArray, globalNA)
    missingData = dataArray
    missingData[missingLoc] = float("nan")

    splitCounts = []
    for splitID, inSplit in splitIndices.items():
        splitMissing = missingData[:, inSplit - 1]
        nMiss = np.sum(np.isnan(splitMissing), axis=1)

        if np.sum(nMiss) == 0:
            splitCounts.append((0, 0, splitID))
            continue

        keepMiss = splitMissing[nMiss > 0, :]

        sampleMedians = calcMatrixMedians(splitMissing)

        medianMatrix = np.tile(sampleMedians, (keepMiss.shape[0], 1))
        keepMissUpDown = keepMiss < medianMatrix

        allTrials = np.prod(np.shape(keepMissUpDown)) - np.sum(
            np.isnan(keepMiss)
        )
        allSuccess = np.nansum(keepMissUpDown)
        splitCounts.append((allTrials, allSuccess, splitID))

    totalTrials = int(sum(count[0] for count in splitCounts))
    totalSuccess = int(sum(count[1] for count in splitCounts))
    binomRes = stats.binomtest(
        totalSuccess, totalTrials, p=0.5, alternative="greater"
    )

    if sampleClasses is None:
        splitCounts = [(trials, success) for trials, success, _ in splitCounts]

    return binomRes, splitCounts


def calcMatrixMedians(
    inMatrix: np.ndarray,
    use: str = "col",
) -> np.ndarray:
    """Calculate the median value of each row/col in inMatrix

    :param inMatrix: Input array of values.
    :param use: 'row' or 'col'. Default is 'col'.
    :return: Array of median values.
    """
    if use == "row":
        inMatrix = inMatrix.T
    return np.nanmedian(inMatrix, axis=0)


# def addUniformNoise(val, nRep, sd, useZero=False):
#     nVal = len(val)
#     outSD = np.random.normal(0, sd, size=(nRep, nVal))
#     if not useZero:
#         tempVal = np.tile(val, (nRep, 1)).T
#         outVal = tempVal + outSD
#     else:
#         outVal = outSD
#
#     return outVal
