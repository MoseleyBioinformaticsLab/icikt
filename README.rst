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
   :alt: Test coverage

.. image:: https://img.shields.io/badge/DOI-10.3390%2Fmetabo16040245-blue.svg
   :target: https://doi.org/10.3390/metabo16040245
   :alt: Metabolites publication

|

``icikt`` measures how similarly two samples rank the same features,
such as genes or metabolites, even when some values are too low to
detect. It uses `information-content-informed (ICI) Kendall tau`_.
Within each sample, missing values tie below all observed values.
This lets a feature measured in only one sample contribute to the
correlation without estimating the missing value.

Use the Python library with NumPy arrays or labeled tables such as pandas
DataFrames, or run ``icikt`` on CSV and TSV files. Both interfaces also
support ordinary Kendall, Pearson and Spearman correlations.

GitHub_ · PyPI_ · `Documentation home`_ · Tutorial_ · `API reference`_ ·
`Command-line reference`_ · `Report an issue`_

.. contents:: Contents
   :local:
   :backlinks: none


When to use it
--------------

Use ICI Kendall tau when low abundance is the main reason measurements
are missing (left censoring), as in some metabolomics and transcriptomics
experiments. If instrument failures also remove high values, ranking
those values lowest can distort the correlation.

For features missing in some samples, ``test_left_censorship()`` checks
whether their observed values tend to fall below each sample's median.
The Tutorial_ shows how to interpret the result.

Transforming a sample leaves ICI Kendall tau unchanged if the ranks,
ties and set of missing values stay the same. Watch for zeros after a
log transformation. The log of 1 is 0, which the matrix function treats
as missing by default.


Installation
------------

Use Python 3.10 through 3.15 (3.11 through 3.15 on Windows ARM64).
The following command installs both the Python library and the
command-line tool, along with NumPy.

.. code:: bash

   python3 -m pip install icikt

On Windows, use ``py -3`` in place of ``python3``. To check the
installation, run ``icikt --version``. See `Platforms and dependencies`_
for instructions on building from source.

If you're upgrading from 1.7.1, see the `migration guide`_.


Quickstart
----------

Two samples
~~~~~~~~~~~

Give ``ici_kt()`` two samples with the same features in the same order.
Only NaN counts as missing here.

>>> import numpy as np
>>> import icikt
>>> x = np.array([9.1, 7.4, 5.2, 3.8, 2.5, np.nan])
>>> y = np.array([8.7, 7.9, 6.0, 3.1, np.nan, np.nan])
>>> pair = icikt.ici_kt(x, y)
>>> print(f"tau = {pair.tau:.3f}, p = {pair.pvalue:.3f}")
tau = 1.000, p = 0.017
>>> print(f"completeness = {pair.completeness:.0%}")
completeness = 80%

By default, ``ici_kt()`` uses the local perspective. It drops the sixth
feature because both samples lack it. Four of the five remaining
features are observed in both samples, giving 80% completeness.
The fifth ranks last in both, even though only ``x`` has a measurement.
The ranks agree perfectly.

The global perspective keeps all six features. The last two now tie
in ``y`` but have different ranks in ``x``.

>>> pair = icikt.ici_kt(x, y, perspective="global")
>>> print(f"tau = {pair.tau:.3f}, completeness = {pair.completeness:.0%}")
tau = 0.966, completeness = 67%

Sample matrices
~~~~~~~~~~~~~~~

Add a third sample and put each sample in a column, with one feature
per row. ``ici_kendalltau()`` compares every pair of distinct columns
using the global perspective by default.

>>> z = np.array([2.0, 3.1, np.nan, 6.6, 7.9, 9.3])
>>> data = np.column_stack((x, y, z))
>>> result = icikt.ici_kendalltau(data)
>>> result.cor.round(3)
array([[ 1.   ,  0.966, -0.733],
       [ 0.966,  0.8  , -0.69 ],
       [-0.733, -0.69 ,  1.   ]])

In the first row, ``x`` correlates positively with ``y`` and negatively
with ``z``. The default diagonal shows each sample's observed count
divided by the largest count. For ``y``, that is 4/5 = 0.8. Use
``result.compared`` to exclude the diagonal and any skipped pairs.

By default, ``ici_kendalltau()`` treats zero, NaN and both infinities as
missing. To keep genuine zeros while still marking infinities, pass
``global_na=[np.nan, np.inf]``. Pass ``perspective="local"`` to drop
jointly missing features for each pair.

The rows and columns of each result matrix follow ``result.samples``.

.. list-table::
   :header-rows: 1

   * - Field
     - Contents
   * - ``raw``
     - Kendall's tau-b, as returned by ``ici_kt()`` with the same
       missing values and perspective
   * - ``tau_max``
     - Upper bound on the absolute value of tau-b given the ties
   * - ``cor``
     - ``raw`` divided by the largest defined ``tau_max`` across all
       compared pairs
   * - ``pvalue``
     - P-value for the null hypothesis of no association, unadjusted
       for multiple comparisons
   * - ``completeness``
     - Fraction of retained features observed in both samples
   * - ``compared``
     - True if the pair was computed, even if its correlation is undefined

Here the largest ``tau_max`` is 1, so ``cor`` and ``raw`` agree. Changing
which pairs you compare can change the divisor. Use ``raw`` to compare
results across runs with the same perspective and missing-value rules.

For large matrices, try ``workers=4`` to use up to four processes. In a
script, put the call under ``if __name__ == "__main__":``.

Command line
~~~~~~~~~~~~

Save the same samples as ``genes.csv``, with ``NA`` for missing values.

.. code:: text

   gene,s1,s2,s3
   g1,9.1,8.7,2.0
   g2,7.4,7.9,3.1
   g3,5.2,6.0,NA
   g4,3.8,3.1,6.6
   g5,2.5,NA,7.9
   g6,NA,NA,9.3

Use ``--header`` for the row of sample names and ``--feature-names`` for
the column of gene names. Omit either option if those names are absent.

.. code:: bash

   icikt ici-kendalltau genes.csv --header --feature-names --output=run-

The file ``run-outArray.csv`` contains the same ``cor`` matrix as above,
shown here rounded to three decimal places.

.. code:: text

   ,s1,s2,s3
   s1,1.000,0.966,-0.733
   s2,0.966,0.800,-0.690
   s3,-0.733,-0.690,1.000

The other files are ``run-corrArray.csv`` (``raw``), ``run-pValArray.csv``
(``pvalue``) and ``run-tMaxArray.csv`` (``tau_max``). Choose a fresh output
prefix for each run. To keep zeros, use ``--replace=nan,inf``.

For a single table, add ``--long`` or pass ``return_matrix=False`` in
Python. By default, the table lists each pair once, followed by one
diagonal row per sample with ``compared`` set to false.


Other analyses
--------------

Try the left-censoring test on a simulated dataset included with
``icikt`` (1,000 features and 20 samples).

>>> example = icikt.load_example("missing_dataset")
>>> test = icikt.test_left_censorship(example)
>>> test.successes, test.trials
(1520, 1900)

Among features missing in at least one sample, 1,520 of 1,900 observed
values (80%) fall below their sample's median. This pattern supports
left censoring but cannot establish why any one value is missing.

.. list-table::
   :header-rows: 1

   * - Task
     - Python
     - Command after ``icikt``
   * - Test for left censoring
     - ``test_left_censorship()``
     - ``left-censor``
   * - Order features and samples to inspect missing values
     - ``rank_order_data()``
     - ``rank-order``
   * - Measure the fraction of features observed in both samples
     - ``pairwise_completeness()``
     - ``pairwise-completeness``
   * - Calculate Pearson correlations
     - ``cor_fast()``
     - ``correlate``
   * - Calculate Spearman correlations
     - ``cor_fast(data, method="spearman")``
     - ``correlate --method=spearman``
   * - Calculate ordinary Kendall correlations
     - ``kt_fast()``
     - ``correlate --method=kendall``
   * - Convert between correlation matrices and long tables
     - ``cor_matrix_to_long()``, ``long_to_cor_matrix()``
     - ``--long`` for output only
   * - Simulate noisy replicates
     - ``add_uniform_noise()``
     -
   * - Calculate medians
     - ``calculate_matrix_medians()``
     -

For ordinary Kendall, Pearson and Spearman correlations, a single NaN
makes every coefficient NaN by default. To use only the features
observed in both samples of each pair, pass
``use="pairwise.complete.obs"`` in Python or ``--use=pairwise.complete.obs``
on the command line. See the Tutorial_ for more examples.


Platforms and dependencies
--------------------------

NumPy (``numpy>=2.0,<3.0``) is the only runtime dependency. Prebuilt
wheels include the compiled extensions for the following platforms.

* Linux on x86-64 and ARM64, excluding musl systems such as Alpine
* macOS on Intel and Apple silicon
* Windows on x86-64 and ARM64 (Python 3.11 or later on ARM64)

If no wheel matches your system, pip builds from source. You need a C
compiler and the development headers for your Python version. Pip installs
``setuptools>=77.0.3``, ``Cython>=3.0.10,<4`` and ``numpy>=2.0,<3.0`` in
an isolated build environment.

To install directly from the GitHub repository, run

.. code:: bash

   git clone https://github.com/MoseleyBioinformaticsLab/icikt.git
   cd icikt
   python3 -m pip install .

The `contributing guide`_ covers the ``dev`` and ``docs`` extras.


Citation
--------

If you use ``icikt`` in your work, please cite the paper describing the
method.

R.M. Flight, P.S. Bhatt, H.N.B. Moseley. "Information-Content-Informed
Kendall-Tau Correlation Methodology: Interpreting Missing Values in
Metabolomics as Potentially Useful Information." *Metabolites* (2026)
16(4):245. DOI `10.3390/metabo16040245`_


License
-------

Copyright (c) 2021, Praneeth S. Bhatt, Robert M. Flight, Hunter N.B. Moseley.

This package is distributed under `a modified Clear BSD License
<https://github.com/MoseleyBioinformaticsLab/icikt/blob/main/LICENSE>`_. The
example datasets have `their own sources and terms
<https://github.com/MoseleyBioinformaticsLab/icikt/blob/main/LICENSE-data>`_.


.. _GitHub: https://github.com/MoseleyBioinformaticsLab/icikt
.. _PyPI: https://pypi.org/project/icikt
.. _Documentation home: https://moseleybioinformaticslab.github.io/icikt/
.. _API reference: https://moseleybioinformaticslab.github.io/icikt/api.html
.. _Tutorial: https://moseleybioinformaticslab.github.io/icikt/tutorial.html
.. _command-line reference: https://moseleybioinformaticslab.github.io/icikt/cli.html
.. _migration guide: https://moseleybioinformaticslab.github.io/icikt/migration.html
.. _Report an issue: https://github.com/MoseleyBioinformaticsLab/icikt/issues
.. _contributing guide: https://github.com/MoseleyBioinformaticsLab/icikt/blob/main/CONTRIBUTING.rst
.. _information-content-informed (ICI) Kendall tau: `10.3390/metabo16040245`_
.. _10.3390/metabo16040245: https://doi.org/10.3390/metabo16040245
