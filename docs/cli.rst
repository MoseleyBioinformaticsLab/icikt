Command-line reference
======================

The ``icikt`` command analyzes CSV and TSV files without any Python code.
``python -m icikt`` does the same.

.. contents:: Contents
   :local:
   :backlinks: none

Overview
--------

.. list-table::
   :header-rows: 1

   * - Command
     - Purpose
   * - `ici-kendalltau`_
     - Compare samples with ICI Kendall tau
   * - `correlate`_
     - Compare samples with Pearson, Spearman or ordinary Kendall
       correlations
   * - `pairwise-completeness`_
     - Measure how many features each pair of samples shares
   * - `rank-order`_
     - Order features and samples to inspect missing values
   * - `left-censor`_
     - Test for left censoring

Run ``icikt --help`` to list the commands, ``icikt COMMAND --help`` for the
options of one command and ``icikt --version`` for the version. Write option
names in full.

Commands exit with status 0 on success. Usage, input, analysis and output
errors go to standard error and return status 1.

Input files
-----------

Use a UTF-8 file with one feature per row and one sample per column. Pass
``--data-format=tsv`` for a TSV file.

Names
~~~~~

By default every field is a measurement. Add ``--header`` if the first
row contains sample names and ``--feature-names`` if the first column
contains feature names. Use either option alone or both together.
With both, the top-left field is ignored and may be empty.

.. code:: text

    gene,01,1,control
    geneA,4,3,NA
    geneB,2,5,8
    geneC,7,1,6

For this file, compare sample ``01`` with each sample, including itself.

.. code:: bash

    icikt pairwise-completeness genes.csv --header --feature-names --include=01

With ``--header``, ``--include`` matches an exact sample name. Without a
header it takes a zero-based sample position, excluding the feature
column. Negative positions count from the end.

Names must be nonblank and sample names must be unique. Leading zeros,
case and spaces are significant. Missing markers apply only to
measurements, so ``NA`` can be a name.

.. _cli-missing:

Missing values
~~~~~~~~~~~~~~

Empty fields and ``NA`` read as NaN. Use ``--na-value`` once per additional
token. Matching ignores surrounding whitespace and respects case.

``--replace`` lists the numbers that count as missing. By default, these
are zero, NaN and both infinities, except for ``correlate``, where only NaN
is missing. For example, this command reads ``ND`` and ``?`` as NaN and
counts NaN and -99 as missing. Zero remains an observation.

.. code:: bash

    icikt pairwise-completeness data.csv --na-value=ND --na-value='?' \
        --replace=nan,-99

Use ``--replace=None`` or an empty ``--replace=`` to disable numeric
replacement. Empty fields and text markers still become NaN.

Format errors
~~~~~~~~~~~~~

Every row must have the same number of fields. Use double quotes around
fields containing a delimiter. Omit comments and blank lines. An invalid
number or inconsistent row length stops the command. Row and column
numbers in error messages start at one.

.. _cli-classes:

Sample classes
~~~~~~~~~~~~~~

For ``rank-order`` and ``left-censor``, use ``--samples`` to supply one
class label per sample in input column order. Use a single row or
column in a headerless UTF-8 CSV file, even for a TSV data matrix.
Omit ``--samples`` to treat all samples as one class.

For example, a file for four samples from two strains could contain

.. code:: text

    snf2,wt,snf2,wt

By default, the commands read the labels as numbers if every label
is numeric. Otherwise they preserve all labels as text, including
spaces and case. Quote labels containing commas. Use
``--sample-type=text`` to keep codes such as ``01`` and ``1`` distinct,
or ``--sample-type=numeric`` to reject nonnumeric labels. Blank labels
are invalid. Only explicit text mode accepts ``NaN`` as a class name.

Output files
------------

Commands print their results unless you pass ``--output``. Its value is
added to the start of each file name, so ``--output=run-`` creates files
such as ``run-outArray.csv``.

Choose a fresh prefix for each analysis. Commands can share file names such
as ``compared.csv``. If any destination exists, the command stops and
leaves that file untouched. If the export fails, the command removes the
files it created during that run.

Matrices
~~~~~~~~

With ``--header``, correlation and completeness matrices have sample names
in the first row and first column, in input order. The top-left field is
empty. Without a header, the files contain only numbers. When loading a
named matrix with pandas, copy the column names to the rows to preserve
names such as ``01`` and ``NA``.

.. code:: python

    import pandas as pd

    rho = pd.read_csv("run-rho.csv", index_col=0)
    rho.index = rho.columns

.. _cli-long:

Long tables
~~~~~~~~~~~

Add ``--long`` to ``ici-kendalltau``, ``correlate`` or
``pairwise-completeness`` for one CSV table with a row per selected pair.
This example saves ``run-pairs.csv``. Omit ``--output`` to print the
table, for example to pipe it to another program.

.. code:: bash

    icikt ici-kendalltau data.csv --header --long --output=run-

The columns ``s1`` and ``s2`` identify the samples by name, or by
zero-based position without ``--header``. The remaining columns depend
on the command.

.. list-table::
   :header-rows: 1

   * - Command
     - Statistics
   * - ``ici-kendalltau``
     - ``cor``, ``raw``, ``pvalue``, ``tau_max``, ``completeness``,
       ``compared``
   * - ``correlate``
     - ``rho``, ``pvalue``, ``n_values``, ``compared``
   * - ``correlate --method=kendall``
     - ``tau``, ``pvalue``, ``n_values``
   * - ``pairwise-completeness``
     - ``missingness``, ``completeness``, ``compared``

Each pair appears once with the earlier sample first. Rows pairing a
sample with itself come last, and skipped pairs have no row. Undefined
statistics are ``nan``. With the default ``--diag=True``,
``ici-kendalltau`` adds a row for each sample's relative completeness,
marked by a zero in ``compared``.

ici-kendalltau
--------------

Calculate ICI Kendall tau for pairs of samples, as in
:func:`~icikt.ici_kendalltau`. The tutorial explains how to
:ref:`choose a perspective and interpret the results <tutorial-missing>`.

.. code:: bash

    icikt ici-kendalltau data.tsv --data-format=tsv --output=ici-

The files contain these matrices:

.. list-table::
   :header-rows: 1

   * - File
     - Contents
   * - ``outArray.csv``
     - Correlations after scaling
   * - ``corrArray.csv``
     - Kendall's tau-b before scaling
   * - ``pValArray.csv``
     - P-values
   * - ``tMaxArray.csv``
     - Upper bounds on tau-b given the ties

This local comparison treats zero as missing, skips scaling, and
computes self-comparisons. It uses up to two workers and assigns
five pairs per task.

.. code:: bash

    icikt ici-kendalltau data.csv --replace=0 --mode=local --scale=False \
        --diag=False --nprocess=2 --chunk=5

By default, the command chooses the p-value method for each pair
and tests for correlation in either direction. This example tests for
positive correlation with a continuity-corrected normal approximation.

.. code:: bash

    icikt ici-kendalltau data.csv --method=asymptotic \
        --alternative=greater --continuity

Use ``--alternative=less`` for negative correlation. The exact test
(``--method=exact``) requires untied samples and rejects ``--continuity``.

To estimate comparison time, use the options planned for the full run
and replace ``--output`` with ``--check-timing``.

.. code:: bash

    icikt ici-kendalltau data.csv --nprocess=4 --check-timing

The command prints one JSON object with the fields of
:class:`icikt.ICIKendallTauTiming`. It times up to five selected pairs
without starting a worker pool or writing matrices. Only sampled pairs
are checked for ties when using the exact test.

.. rubric:: Options

.. command-options:: ici-kendalltau

correlate
---------

Calculate Pearson, Spearman or ordinary Kendall correlations, as in
:func:`~icikt.cor_fast` and :func:`~icikt.kt_fast`. The default is Pearson.

Only NaN counts as missing and zero remains an observation. Use
``--replace=-99`` if your file also uses -99 for missing values.
With the default ``--use=everything`` or with ``--use=all.obs``, a single
missing value makes every selected coefficient and p-value NaN.

Use ``--use=complete.obs`` to drop rows missing in any column. To keep
all rows observed in both samples of each pair, use
``--use=pairwise.complete.obs``. This example compares the first sample
with every sample, including itself, and ranks each pair after filtering.

.. code:: bash

    icikt correlate data.csv --method=spearman --use=pairwise.complete.obs \
        --include=0 --output=run-

The files ``run-rho.csv``, ``run-pvalue.csv``, and ``run-n_values.csv``
hold coefficients, p-values, and observation counts. In
``run-compared.csv``, a one marks a selected pair and a zero marks a
skipped pair. Without ``--output``, the matrices print in this order.

Ordinary Kendall's tau-b compares all pairs, including each sample
with itself. It writes ``tau.csv``, ``pvalue.csv``, and ``n_values.csv``
with the requested prefix and does not accept ``--include``.

.. code:: bash

    icikt correlate data.csv --method=kendall --use=complete.obs \
        --alternative=greater --continuity --output=kendall-

.. rubric:: Options

.. command-options:: correlate

pairwise-completeness
---------------------

Measure the fraction of all features observed in both samples, as in
:func:`~icikt.pairwise_completeness`. This example counts only NaN and -99
as missing and compares the first column with every sample, including
itself.

.. code:: bash

    icikt pairwise-completeness data.csv --replace=nan,-99 \
        --include=0 --output=check-

``check-missingness.csv`` counts each feature missing in either sample
once, even if both lack it. ``check-completeness.csv`` gives the observed
fractions. A zero in ``check-compared.csv`` marks a skipped pair, whose
other entries are also zero. Without ``--output``, the three matrices
print in this order.

.. rubric:: Options

.. command-options:: pairwise-completeness

rank-order
----------

Order the features by decreasing median rank and the samples by decreasing
missing fraction within each class, as in :func:`~icikt.rank_order_data`.
Features missing throughout a class drop out of its table.

.. code:: bash

    icikt rank-order data.csv --samples classes.csv --output=rank-

``rank-classes.csv`` maps each class to its table, starting with
``rank-ordered-1.csv`` for the first class in the input. The first three
columns identify the feature and give its missing count (``n_na``)
and median rank. The remaining columns contain the observed values
or ``nan``. Feature identifiers and sample headers use the supplied
names or the original zero-based positions for each unnamed axis.
A class with no observed values retains its header.

Without ``--output``, the command prints each class label followed by its
table. See :ref:`cli-classes` for the format of the class file.

.. rubric:: Options

.. command-options:: rank-order

left-censor
-----------

Test whether features with missing values tend to be low, as in
:func:`~icikt.test_left_censorship`. The command prints the result and
writes no files. See :ref:`cli-classes` for the format of the class file.

.. code:: bash

    icikt left-censor data.csv --samples classes.csv

.. rubric:: Options

.. command-options:: left-censor
