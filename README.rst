icikt
=====

.. image:: https://img.shields.io/pypi/v/icikt.svg
   :target: https://pypi.org/project/icikt
   :alt: Current library version

.. image:: https://img.shields.io/pypi/pyversions/icikt.svg
   :target: https://pypi.org/project/icikt
   :alt: Supported Python versions

.. image:: https://codecov.io/gh/MoseleyBioinformaticsLab/icikt/branch/main/graph/badge.svg
   :target: https://codecov.io/gh/MoseleyBioinformaticsLab/icikt
   :alt: CodeCov

.. image:: https://img.shields.io/badge/DOI-10.3390%2Fmetabo16040245-blue.svg
   :target: https://doi.org/10.3390/metabo16040245
   :alt: Metabolites publication

|

``icikt`` calculates correlations between samples with missing values. In
many experiments, a value is missing because it was too low to detect.
Information-content-informed (ICI) Kendall tau uses this information. It
ranks missing values below all observed values instead of dropping or
imputing them.

The package provides two interfaces:

* A Python library for NumPy arrays and labeled tables such as pandas
  DataFrames.
* A command-line tool (``icikt``) for CSV and TSV files.

Both also calculate ordinary Kendall, Pearson and Spearman correlations
and help you check why values are missing.

.. contents:: Contents
   :local:
   :backlinks: none


Links
-----

* icikt @ GitHub_
* icikt @ PyPI_
* Documentation @ Pages_
* Questions & bug reports @ Issues_
* `Migrating from 1.x to 2.0`_


When to use it
--------------

ICI Kendall tau suits data such as metabolomics or transcriptomics
measurements with a lower detection limit. Before using it, check that
your data meet these assumptions:

* **Values are missing mainly because they were low.** If values are
  missing at random, ranking them lowest distorts the correlations.
  ``test_left_censorship()`` looks for evidence that missing values come
  from low features. The Tutorial_ explains how to interpret it.
* **Rows are features and columns are samples.** Each sample needs the same
  features in the same order.
* **Missing values are marked.** By default, zero, NaN and infinities count
  as missing in a matrix. If zero is a real measurement, pass
  ``global_na=[np.nan]``.

Only the order of the values within each sample matters. Normalizing or
log-transforming a sample does not change its correlations if the missing
values stay marked.


Installation
------------

``icikt`` supports Python 3.10 through 3.15.

.. code:: bash

   python3 -m pip install icikt

On Windows, substitute ``py -3 -m pip install icikt``. Add ``--upgrade`` to
update an existing installation.

To install the development version from source, run

.. code:: bash

   git clone https://github.com/MoseleyBioinformaticsLab/icikt.git
   cd icikt
   python3 -m pip install .


Dependencies
~~~~~~~~~~~~

A ✓ marks a tested platform. CI covers Python 3.10 through 3.15 on Linux,
3.10 and 3.15 on macOS and Windows x86-64, and 3.11 and 3.15 on Windows
ARM64. On Linux, Python 3.10 also runs with the minimum supported version
of NumPy.

.. list-table::
   :header-rows: 1

   * - Install target and feature
     - Linux
     - macOS
     - Windows
     - Direct dependencies
   * - | ``icikt``
       | Kendall tau correlations,
       | left-censoring tests, and CLI
     - ✓
     - ✓
     - ✓
     - ``numpy>=2.0,<3.0``
   * - | Source build
       | Compiled extensions
     - ✓
     - ✓
     - ✓
     - | ``setuptools>=77.0.3``
       | ``Cython>=3.0.10,<4``
       | ``numpy>=2.0,<3.0``

Wheels include the compiled extensions. They are available for Python 3.10
through 3.15 on Linux (x86-64 and ARM64, except Alpine and other musl
systems), macOS (Intel and Apple silicon) and Windows (x86-64 and ARM64).
NumPy has no wheels for Python 3.10 on Windows ARM64, so use Python 3.11 or
later there. Elsewhere pip builds icikt from source and installs the build
dependencies in an isolated environment. You then need a C compiler and the
development headers for your Python version.

The `contributing guide`_ covers the ``dev`` and ``docs`` extras.


Quickstart
----------

Two samples
~~~~~~~~~~~

Compare two samples with ``ici_kt()``. These share a missing value in the
last feature, and the second sample lacks one more.

>>> import numpy as np
>>> import icikt
>>> x = np.array([9.1, 7.4, 5.2, 3.8, 2.5, np.nan])
>>> y = np.array([8.7, 7.9, 6.0, 3.1, np.nan, np.nan])
>>> pair = icikt.ici_kt(x, y)
>>> print(f"{pair.tau:.3f} {pair.pvalue:.3f} {pair.completeness:.3f}")
1.000 0.017 0.800

By default, features missing from both samples are dropped. Pass
``perspective="global"`` to keep them.

Sample matrices
~~~~~~~~~~~~~~~

Compare all pairs of samples with ``ici_kendalltau()``. This example
dataset has 1,000 features and 20 samples.

>>> data = icikt.load_example("missing_dataset")
>>> result = icikt.ici_kendalltau(data)
>>> result.samples[:3]
('V1', 'V2', 'V3')
>>> result.cor[:3, :3].round(3)
array([[0.996, 0.888, 0.9  ],
       [0.888, 0.993, 0.895],
       [0.9  , 0.895, 0.999]])

The diagonal gives the relative number of observed values in each sample.
Matrices keep features missing from both samples by default. Pass
``perspective="local"`` to drop them.

These fields hold one value for each pair of samples:

.. list-table::
   :header-rows: 1

   * - Field
     - Contents
   * - ``cor``
     - Correlations, divided by the largest maximum tau of all pairs
   * - ``raw``
     - Kendall's tau-b before scaling
   * - ``pvalue``
     - P-values, not adjusted for the number of pairs
   * - ``tau_max``
     - Largest tau-b possible given the ties
   * - ``completeness``
     - Fraction of features observed in both samples
   * - ``compared``
     - Whether the pair was compared

``samples`` holds the sample names, ``keep`` marks the observed values of
each sample and ``run_time`` gives the comparison time in seconds. For one
row per pair instead of matrices, pass ``return_matrix=False``.

For large datasets, add ``workers=4`` to use four processes. In a script,
put the call under ``if __name__ == "__main__":``.

Command line
~~~~~~~~~~~~

Suppose ``genes.csv`` contains

.. code:: text

   gene,s1,s2,s3
   g1,9.1,8.7,2.0
   g2,7.4,7.9,3.1
   g3,5.2,6.0,NA
   g4,3.8,3.1,6.6
   g5,2.5,NA,7.9
   g6,NA,NA,9.3

Compare all samples and save the results.

.. code:: bash

   icikt ici-kendalltau genes.csv --header --feature-names --output=run-

This writes the correlations to ``run-outArray.csv``, the unscaled values to
``run-corrArray.csv``, the p-values to ``run-pValArray.csv`` and the maximum
tau values to ``run-tMaxArray.csv``. Add ``--long`` for a single table with
one row per pair.

Leave out ``--header`` and ``--feature-names`` if the file contains only
numbers. The `command-line reference`_ describes all commands and options.


Other analyses
--------------

.. list-table::
   :header-rows: 1

   * - Task
     - Python
     - Command
   * - Test for left censoring
     - ``test_left_censorship()``
     - ``left-censor``
   * - Order features and samples to inspect missing values
     - ``rank_order_data()``
     - ``rank-order``
   * - Measure how many features each pair of samples shares
     - ``pairwise_completeness()``
     - ``pairwise-completeness``
   * - Calculate Pearson or Spearman correlations
     - ``cor_fast()``
     - ``correlate``
   * - Calculate ordinary Kendall correlations
     - ``kt_fast()``
     - ``correlate --method=kendall``
   * - Convert between correlation matrices and long tables
     - ``cor_matrix_to_long()``, ``long_to_cor_matrix()``
     - ``--long``
   * - Simulate noisy replicates
     - ``add_uniform_noise()``
     -
   * - Calculate medians
     - ``calculate_matrix_medians()``
     -

See the Tutorial_ for complete examples and the documentation on Pages_
for the API reference.


Citation
--------

If you use the ``icikt`` package in your work, please cite the related
publication:

* R.M. Flight, P.S. Bhatt, H.N.B. Moseley. "Information-Content-Informed Kendall-Tau Correlation Methodology: Interpreting Missing Values in Metabolomics as Potentially Useful Information." *Metabolites* (2026) 16(4):245, doi: `10.3390/metabo16040245`_


License
-------

Copyright (c) 2021, Praneeth S. Bhatt, Robert M. Flight, Hunter N.B. Moseley.

This package is distributed under `a modified Clear BSD License
<https://github.com/MoseleyBioinformaticsLab/icikt/blob/main/LICENSE>`_. The
example datasets have `their own sources and terms
<https://github.com/MoseleyBioinformaticsLab/icikt/blob/main/LICENSE-data>`_.


.. _GitHub: https://github.com/MoseleyBioinformaticsLab/icikt
.. _PyPI: https://pypi.org/project/icikt
.. _Pages: https://moseleybioinformaticslab.github.io/icikt/
.. _Tutorial: https://moseleybioinformaticslab.github.io/icikt/tutorial.html
.. _command-line reference: https://moseleybioinformaticslab.github.io/icikt/cli.html
.. _Migrating from 1.x to 2.0: https://moseleybioinformaticslab.github.io/icikt/migration.html
.. _Issues: https://github.com/MoseleyBioinformaticsLab/icikt/issues
.. _contributing guide: https://github.com/MoseleyBioinformaticsLab/icikt/blob/main/CONTRIBUTING.rst
.. _10.3390/metabo16040245: https://doi.org/10.3390/metabo16040245
