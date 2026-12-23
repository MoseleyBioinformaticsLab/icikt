The icikt API Reference
=======================

.. currentmodule:: icikt

.. contents:: Contents
   :local:
   :backlinks: none

Example datasets
----------------

.. autofunction:: load_example

.. autoclass:: ExampleDataset
   :members: to_numpy

Correlations
------------

.. autofunction:: ici_kt

.. autofunction:: ici_kendalltau

Results
-------

.. autoclass:: ICIKtResult

.. autoclass:: ICIKtDiagnostics

.. autoclass:: ICIKendallTauResult

.. autoclass:: ICIKendallTauTable

.. autoclass:: ICIKendallTauTiming
   :members: seconds_per_pair, parallel_minutes, parallel_hours, parallel_days

Logging and progress
--------------------

.. autofunction:: enable_logging

.. autofunction:: disable_logging

.. autofunction:: log_message

.. autofunction:: log_memory

.. autofunction:: show_progress

Ordinary Kendall correlations
-----------------------------

.. autofunction:: kt_fast

.. autoclass:: KendallTauResult

.. autoclass:: KendallTauTable

Pearson and Spearman correlations
---------------------------------

.. autofunction:: cor_fast

.. autoclass:: CorrelationTestResult

.. autoclass:: CorrelationTestTable

Reshaping correlations
----------------------

.. autofunction:: cor_matrix_to_long

.. autofunction:: long_to_cor_matrix

.. autoclass:: CorrelationTable

.. autoclass:: CorrelationMatrix

Pairwise completeness
---------------------

.. autofunction:: pairwise_completeness

.. autoclass:: PairwiseCompletenessResult

.. autoclass:: PairwiseCompletenessTable

Rank ordering
-------------

.. autofunction:: rank_order_data

.. autoclass:: RankOrderResult

Simulations, medians and left censoring
---------------------------------------

.. autofunction:: add_uniform_noise

.. autofunction:: calculate_matrix_medians

.. autofunction:: test_left_censorship

.. autoclass:: LeftCensorshipResult
