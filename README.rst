icikt
=====

.. contents:: Contents
   :local:
   :backlinks: none

Description
--------------
The ``icikt`` package handles missing data before calculating a correlation
between datasets for variables. The missing values are treated as information from a 
left-centered distribution perspective and are included in the calculation of concordant
and discordant pairs used in calculating the correlation value.

Full API documentation, user guide, and tutorial can be found on Github_Pages_

Installation
--------------
The ``icikt`` package runs under Python 3.10+. Use pip_ to install.
Starting with Python 3.4, pip_ is included by default.


Install on Linux, Mac OS X
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   python3 -m pip install icikt


Install on Windows
~~~~~~~~~~~~~~~~~~

.. code:: bash

   py -3 -m pip install icikt


Upgrade on Linux, Mac OS X
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   python3 -m pip install icikt --upgrade


Upgrade on Windows
~~~~~~~~~~~~~~~~~~

.. code:: bash

   py -3 -m pip install icikt --upgrade



Get the source code
~~~~~~~~~~~~~~~~~~~
Code is available on GitHub: https://github.com/MoseleyBioinformaticsLab/icikt

To clone the repo, first make sure you have git_ installed:

.. code:: bash

   git clone https://github.com/MoseleyBioinformaticsLab/icikt.git


Dependencies
~~~~~~~~~~~~

A ✓ marks a tested platform. CI covers Python 3.10 through 3.15 on Linux
and Python 3.10 and 3.15 on macOS and Windows. On Linux, Python 3.10
also runs with the minimum supported version of NumPy.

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

Wheels include the compiled extensions. When building from source, pip_
installs the build dependencies in an isolated environment. You also need
a C compiler and the development headers for your Python version.

The `contributing guide`_ covers the ``dev`` and ``docs`` extras.


Basic usage
-----------

To try the examples offline, use ``data = icikt.load_example("missing_dataset")``
or ``data = icikt.load_example("yeast_missing")``. Both tables work directly
with the matrix functions. Use ``data.to_numpy()`` for the underlying array.

To use the ``icikt`` package, input a 2d array with n columns each representing
an array of data for a variable. ``ici_kendalltau`` returns n x n arrays of
output correlations (``cor``), raw tau-b values (``raw``), p-values
(``pvalue``), maximum tau values (``tau_max``), completeness
(``completeness``), and the compared pairs (``compared``). Completeness
is the fraction of retained features observed in both samples.
Each row of ``keep`` shows which features in one sample matched none of
the missing markers. ``run_time`` gives the comparison time in seconds.
A table such as a pandas DataFrame also works. Its column labels
then appear in ``samples`` and select samples in ``include_only``. The same
analysis can be run from the command-line interface given the file path for
the data along with several optional parameters (more in docs/tutorial).

Use ``icikt.pairwise_completeness(data)`` to get missing counts and
completeness without computing correlations. It uses all features as
the denominator, even when both samples lack the same feature.

Pass ``return_matrix=False`` to either function for a long table.
For example, ``table.s1[i]``, ``table.s2[i]``, and ``table.completeness[i]``
give the two sample identifiers and their completeness in row ``i``.
Skipped pairs have no row. With ``ici_kendalltau()``, the default
relative diagonal adds a row for each sample with ``compared=False``.
Use ``diag_good=False`` to return only the requested comparisons.

To order features by decreasing median rank and samples by decreasing
missing fraction, use ``group = icikt.rank_order_data(data)["A"]``.
Pass ``sample_classes`` as a NumPy array to get a result for each class.
Each ``group.original`` omits features missing throughout that class.
Its rows align with ``group.n_na`` and ``group.median_rank``. For the
feature labels in ``group.ordered``, use
``[group.features[i] for i in group.row_order]``.

To simulate three replicates of a vector of feature values, use
``icikt.add_uniform_noise(values, n_rep=3, sd=0.1, rng=42)``. Each
column is one replicate. Despite the name, this draws **normal noise**
as in R's ICIKendallTau. Pass ``use_zero=True`` for the noise alone.
Reuse the same integer seed to repeat the simulation or pass a NumPy
generator to continue its stream.

``icikt.calculate_matrix_medians(data)`` returns one median per column.
Pass ``use="row"`` for feature medians and ``na_rm=True`` to omit NaNs.
By default, a NaN makes the median of its column or row NaN.
Zeros and infinities count as observations.

For ordinary Kendall tau-b, ``icikt.kt_fast(data, use="pairwise.complete.obs")``
uses the rows observed in both samples of each pair. Only NaN counts as
missing. The result includes ``tau``, ``pvalue``, and ``n_values``.
With two vectors, ``icikt.kt_fast(x, y).tau[0, 1]`` gives their correlation.

Use ``icikt.cor_fast(x, y).rho[0, 1]`` for Pearson correlation or pass
``method="spearman"`` for rank correlation. For example, to compare one
sample with every column of a labeled table using the observations
available for each pair, including the sample itself, run

.. code:: python

    table = icikt.cor_fast(
        data, method="spearman", use="pairwise.complete.obs",
        include_only="sample_A", return_matrix=False,
    )

Each row gives ``s1``, ``s2``, ``rho``, ``pvalue``, and ``n_values``.
Spearman ranks are calculated after dropping missing observations.
By default, both ``cor_fast()`` and ``kt_fast()`` return NaN for all
selected statistics if any input is NaN.

Use ``icikt.cor_matrix_to_long(result)`` to list every cell of a
correlation matrix, including both directions of each pair.
``icikt.long_to_cor_matrix(table)`` accepts either long format and
returns ``rows``, ``columns``, and ``cor``. It mirrors one-sided pairs
by default. Pass ``is_square=False`` to keep the two axes independent.

Run these analyses with ``icikt`` or ``python -m icikt``. The examples
use a headerless TSV file. Add ``--header`` for sample names in the
first row and ``--feature-names`` for feature names in the first column.

.. code:: bash

        icikt ici-kendalltau data.tsv --data-format=tsv --replace=None
        icikt correlate data.tsv --data-format=tsv --method=spearman --use=pairwise
        icikt pairwise-completeness data.tsv --data-format=tsv
        icikt rank-order data.tsv --data-format=tsv --output=rank-
        icikt left-censor data.tsv --data-format=tsv

Add ``--long`` to any of the first three commands for a CSV table with
one row per pair.

Running through python script :

.. code:: python

        import icikt

        data = icikt.load_example("missing_dataset").to_numpy()

        # comparing two samples
        pair = icikt.ici_kt(data[:, 0], data[:, 1])
        print(pair.tau, pair.pvalue, pair.tau_max, pair.completeness)

        # comparing all pairs of samples
        result = icikt.ici_kendalltau(data)
        print(result.cor)

By default, ``ici_kendalltau()`` runs in the calling process. To use
multiple workers in a script, place the call under
``if __name__ == "__main__":`` and pass, for example, ``workers=4``.

Citation
--------

If you use the ``icikt`` package in your work, please cite the related publication:

* R.M. Flight, P.S. Bhatt, H.N.B. Moseley. "Information-Content-Informed Kendall-Tau Correlation Methodology: Interpreting Missing Values in Metabolomics as Potentially Useful Information." *Metabolites* (2026) 16:4, doi: `10.3390/metabo16040245`_

License
-------

A modified Clear BSD License


Copyright (c) 2021, Praneeth S. Bhatt, Robert M. Flight, Hunter N.B. Moseley
All rights reserved.


Redistribution and use in source and binary forms, with or without
modification, are permitted (subject to the limitations in the disclaimer
below) provided that the following conditions are met:


* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.
  
* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.
  
* Neither the name of the copyright holder nor the names of its contributors may be used
  to endorse or promote products derived from this software without specific
  prior written permission.
  
* If the source code is used in a published work, then proper citation of the source
  code must be included with the published work.
  
  
NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY THIS
LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
DAMAGE.


.. _Github_Pages: https://moseleybioinformaticslab.github.io/icikt/
.. _contributing guide: https://github.com/MoseleyBioinformaticsLab/icikt/blob/main/CONTRIBUTING.rst
.. _pip: https://pip.pypa.io/
.. _git: https://git-scm.com/book/en/v2/Getting-Started-Installing-Git/
.. _10.3390/metabo16040245: https://doi.org/10.3390/metabo16040245
