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
"""Define the settings shared by the Python and command-line interfaces.

Function signatures and command-line options read their defaults from here so
that both interfaces run the same analysis. The remaining constants limit batch
sizes, worker counts and cached rankings, or choose the faster of two algorithms
that give the same results. This module contains no functions and imports
nothing from the package.
"""

import math
from typing import Final

LOG_FILE_PATTERN: Final = "%Y.%m.%d.%H.%M.%S_icikt_run.log"
LOG_MEMORY: Final = False
ACTIVE_MEMORY_WARNING_FRACTION: Final = 0.95
SWAP_USED_WARNING_FRACTION: Final = 0.70
DATA_FORMAT: Final = "csv"
NA_VALUES: Final = ("NA",)
SAMPLE_TYPE: Final = "auto"
MISSING_MARKERS: Final = (math.nan, math.inf, 0)
USE: Final = "everything"
MEDIAN_USE: Final = "col"
NA_RM: Final = False
N_REP: Final = 1
USE_ZERO: Final = False
PAIR_PERSPECTIVE: Final = "local"
MATRIX_PERSPECTIVE: Final = "global"
SCALE_MAX: Final = True
RELATIVE_DIAGONAL: Final = True
RETURN_MATRIX: Final = True
IS_SQUARE: Final = True
PAIR_BATCH_SIZE: Final = 16_384
OUTPUT_BATCH_FIELDS: Final = 16_384
SPARSE_MIN_ROWS: Final = 16_384
KENDALL_MIN_MEAN_OBSERVATIONS: Final = 2
PEARSON_MIN_OBSERVED_FRACTION: Final = 0.25
SPEARMAN_ORDER_MIN_ROWS: Final = 512
SPEARMAN_ORDER_MIN_PAIRS: Final = 10
SPEARMAN_MIN_OBSERVED_FRACTION: Final = 0.1
CHUNK_SIZE: Final = "auto"
TASKS_PER_WORKER: Final = 64
WORKERS: Final = 1
WINDOWS_MAX_WORKERS: Final = 61
WORKER_RANK_BYTES: Final = 16 * 1024 * 1024
METHOD: Final = "auto"
CORRELATION_METHOD: Final = "pearson"
ALTERNATIVE: Final = "two-sided"
CONTINUITY: Final = False
DIAGNOSTICS: Final = False
CHECK_TIMING: Final = False
TIMING_PAIRS: Final = 5
