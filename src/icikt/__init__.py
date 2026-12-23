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
"""Compute information-content-informed Kendall correlations between samples.

A value below a detection limit carries information about its rank. For
each pair of samples, the ICI Kendall functions assign retained missing
values a shared rank below all observed values. The local perspective
drops features missing in both samples. The global perspective keeps them.

``ici_kt()`` compares two vectors and treats only NaN as missing. By default,
``ici_kendalltau()`` compares matrix columns and treats NaN, both infinities
and zero as missing. The package also tests for left censoring, measures
pairwise completeness, orders features and samples, and calculates ordinary
Kendall, Pearson and Spearman correlations.

Import supported functions and result types from ``icikt``. Private modules
can change without notice. The ``icikt`` command reads delimited text files
for matrix correlations, completeness, rank ordering and left-censoring tests.
"""

from icikt._censoring import calculate_matrix_medians
from icikt._censoring import test_left_censorship
from icikt._correlations import ici_kendalltau
from icikt._correlations import ici_kt
from icikt._datasets import ExampleDataset
from icikt._datasets import load_example
from icikt._logging import disable_logging
from icikt._logging import enable_logging
from icikt._logging import log_memory
from icikt._logging import log_message
from icikt._logging import show_progress
from icikt._missing import pairwise_completeness
from icikt._noise import add_uniform_noise
from icikt._ordinary import cor_fast
from icikt._ordinary import kt_fast
from icikt._ranking import rank_order_data
from icikt._reshape import cor_matrix_to_long
from icikt._reshape import long_to_cor_matrix
from icikt._results import CorrelationMatrix
from icikt._results import CorrelationTable
from icikt._results import CorrelationTestResult
from icikt._results import CorrelationTestTable
from icikt._results import ICIKendallTauResult
from icikt._results import ICIKendallTauTable
from icikt._results import ICIKendallTauTiming
from icikt._results import ICIKtDiagnostics
from icikt._results import ICIKtResult
from icikt._results import KendallTauResult
from icikt._results import KendallTauTable
from icikt._results import LeftCensorshipResult
from icikt._results import PairwiseCompletenessResult
from icikt._results import PairwiseCompletenessTable
from icikt._results import RankOrderResult
from icikt.version import __version__

__all__ = [
    "CorrelationMatrix",
    "CorrelationTable",
    "CorrelationTestResult",
    "CorrelationTestTable",
    "ExampleDataset",
    "ICIKendallTauResult",
    "ICIKendallTauTable",
    "ICIKendallTauTiming",
    "ICIKtDiagnostics",
    "ICIKtResult",
    "KendallTauResult",
    "KendallTauTable",
    "LeftCensorshipResult",
    "PairwiseCompletenessResult",
    "PairwiseCompletenessTable",
    "RankOrderResult",
    "__version__",
    "add_uniform_noise",
    "calculate_matrix_medians",
    "cor_fast",
    "cor_matrix_to_long",
    "disable_logging",
    "enable_logging",
    "ici_kendalltau",
    "ici_kt",
    "kt_fast",
    "load_example",
    "log_memory",
    "log_message",
    "long_to_cor_matrix",
    "pairwise_completeness",
    "rank_order_data",
    "show_progress",
    "test_left_censorship",
]
