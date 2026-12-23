The icikt Tutorial
====================



Importing icikt package
~~~~~~~~~~~~~~~~~~~~~~~~~

If the ``icikt`` package is installed, it can be imported::

    import icikt




Using the command line
----------------------

Use ``icikt`` or ``python -m icikt`` with a UTF-8 CSV or TSV file.
Each row represents a feature and each column a sample. Run
``icikt --help`` to list commands or ``icikt ici-kendalltau --help``
to see the options and defaults for a command.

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

With ``--header``, correlation and completeness matrices saved with
``--output`` have sample names in the first row and first column, in
input order. The top-left field is empty. Without a header, the files
contain only numbers. When loading a named matrix with pandas, copy
the column names to the rows to preserve names such as ``01`` and ``NA``.

.. code:: python

    import pandas as pd

    rho = pd.read_csv("run-rho.csv", index_col=0)
    rho.index = rho.columns

Names must be nonblank and sample names must be unique. Leading zeros,
case and spaces are significant. Missing markers apply only to
measurements, so ``NA`` can be a name.

Every row must have the same number of fields. Empty fields and
``NA`` read as NaN. Use ``--na-value`` once per additional token.
Matching ignores surrounding whitespace and respects case. For
example, this command reads ``ND`` and ``?`` as NaN and counts NaN
and the numeric value -99 as missing. Zero remains an observation.

.. code:: bash

    icikt pairwise-completeness data.csv --na-value=ND --na-value='?' \
        --replace=nan,-99

Use double quotes around fields containing a delimiter. Omit comments
and blank lines. An invalid number or inconsistent row length stops
the command. Row and column numbers in input errors start at one.

Use ``--replace=None`` to disable numeric replacement. The reader
still converts empty fields and text markers to NaN.

.. code:: bash

    icikt ici-kendalltau data.csv --replace=None

For TSV input, specify ``--data-format=tsv``. The empty ``--replace=``
also disables replacement. The output prefix ``ici-`` applies to all
four CSV matrices.

.. code:: bash

    icikt ici-kendalltau data.tsv --data-format=tsv --replace= --output=ici-

This writes the output correlations to ``ici-outArray.csv``, unscaled
tau-b to ``ici-corrArray.csv``, p-values to ``ici-pValArray.csv`` and
the upper bounds on tau-b given the ties to ``ici-tMaxArray.csv``.

Choose a fresh ``--output`` prefix for each analysis. Commands can
share filenames such as ``compared.csv``. If any destination exists,
the command stops and leaves that file untouched. If the export
fails, the command removes the files it created during that run.

This local comparison treats zero as missing, skips scaling, and
computes self-comparisons. It uses up to two workers and assigns
five pairs per task.

.. code:: bash

    icikt ici-kendalltau data.csv --replace=0 --mode=local --scale=False \
        --diag=False --nprocess=2 --chunk=5

By default, ``ici-kendalltau`` chooses the p-value method for each pair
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

For ordinary correlations, ``icikt correlate`` defaults to Pearson and
treats only NaN as missing. Zero remains an observation. Use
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
skipped pair. Omit ``--output`` to print the matrices in this order.

Ordinary Kendall's tau-b compares all pairs, including each sample
with itself. It writes ``tau.csv``, ``pvalue.csv``, and ``n_values.csv``
with the requested prefix. For ``correlate``, only Pearson and Spearman
accept ``--include``.

.. code:: bash

    icikt correlate data.csv --method=kendall --use=complete.obs \
        --alternative=greater --continuity --output=kendall-

Use ``pairwise-completeness`` to measure the fraction of all features
observed in both samples. By default, zero, NaN, and either infinity
count as missing. Use ``--replace`` to specify the entire list of missing
markers. This example counts only NaN and -99 as missing and compares
the first column with every sample, including itself.

.. code:: bash

    icikt pairwise-completeness data.csv --replace=nan,-99 \
        --include=0 --output=check-

``check-missingness.csv`` counts each feature missing in either sample
once, even if both lack it. ``check-completeness.csv`` gives the observed
fractions. A zero in ``check-compared.csv`` marks a skipped pair, whose
other entries are also zero. Omit ``--output`` to print the three
matrices in this order.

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
Both commands use UTF-8 when you redirect their output to a file or pipe.

To inspect missingness patterns, order the features by decreasing
median rank and the samples by decreasing missing fraction within
each class. Features missing throughout a class drop out of its table.

.. code:: bash

    icikt rank-order data.csv --samples classes.csv --output=rank-

``rank-classes.csv`` maps each class to its table, starting with
``rank-ordered-1.csv`` for the first class in the input. The first three
columns identify the feature and give its missing count (``n_na``)
and median rank. The remaining columns contain the observed values
or ``nan``. Feature identifiers and sample headers use the supplied
names or the original zero-based positions for each unnamed axis.
A class with no observed values retains its header.

Omit ``--output`` to print each class label followed by its table.

To test for left censoring with the same classes, run

.. code:: bash

    python -m icikt left-censor data.csv --samples classes.csv

Both entry points exit with status 0 on success. Usage, input, analysis,
and output errors go to standard error and return status 1.


Using icikt in a Python script
--------------------------------
Import numpy and icikt:

.. code:: python

        import numpy as np
        import icikt

Generate a numpy array from your data file:

.. code:: python

        data = np.genfromtxt('path/to/file.tsv', delimiter='\t')

Call ``ici_kendalltau()`` on your data. The default runs in the calling
process, including in notebooks. The result holds one matrix per statistic.

.. code:: python

        result = icikt.ici_kendalltau(data)
        print(result.cor, result.raw, result.pvalue, result.tau_max,
              result.completeness, sep='\n\n')

        # saving outputs to files
        np.savetxt('outArray.csv', result.cor, delimiter=',')
        np.savetxt('corrArray.csv', result.raw, delimiter=',')
        np.savetxt('pValArray.csv', result.pvalue, delimiter=',')
        np.savetxt('tMaxArray.csv', result.tau_max, delimiter=',')
        np.savetxt('completeness.csv', result.completeness, delimiter=',')

To estimate comparison time before a large run, pass ``check_timing=True``
with the same selection and inference options you plan to use.

.. code:: python

        timing = icikt.ici_kendalltau(data, workers=4, check_timing=True)
        print(timing.sampled_pairs, timing.total_pairs, timing.sample_seconds)
        print(timing.serial_seconds, timing.parallel_seconds)

The check times up to five selected pairs on one worker. It skips input
preparation and output assembly in the estimates. The parallel estimate
assumes evenly paced comparisons and omits process startup and data
transfer. Short samples, uneven missingness and exact tests can make
the estimates less reliable.

Start with the default ``workers=1``. For short samples or a small
selection of pairs, starting worker processes can take longer than the
comparisons. For many pairs of long samples, try timing the same call
with several workers. In a script, load the data and start the workers
inside the main guard so each worker skips the file read.

.. code:: python

        if __name__ == "__main__":
            data = np.genfromtxt('path/to/file.tsv', delimiter='\t')
            result = icikt.ici_kendalltau(data, workers=4)

Pass ``workers="all"`` to use up to the available CPU count, with a limit
of 61 workers on Windows. Each process needs memory for its own
rankings and working arrays. Leave
``chunk_size="auto"`` to distribute pairs across workers, or set a
positive integer to limit the pairs per task. If all pairs fit in one
chunk, the call runs locally.

Logging and progress
--------------------

Correlation and pairwise completeness runs are quiet by default.
Use ``show_progress()`` to see stages and completed pair counts on
standard error. Use ``enable_logging()`` to save the same messages to
a file. You can turn on either destination or both.

.. code:: python

        log_path = icikt.enable_logging("analysis.log")
        icikt.show_progress()
        try:
            icikt.log_message("Comparing samples with the local perspective")
            result = icikt.ici_kendalltau(data, perspective="local")
        finally:
            icikt.show_progress(progress=False)
            icikt.disable_logging()

These settings apply to subsequent calls in the same process. With
multiple workers, keep the logging setup inside the main guard so
only the calling process opens the file.

On Linux, pass ``memory=True`` to ``icikt.enable_logging()`` to record
system-wide RAM and swap usage after each batch of comparisons. Call
``icikt.log_memory()`` for an extra reading, for example before loading
a large dataset.

Testing for left censoring with the example datasets
----------------------------------------------------

Both examples are included with icikt. Robert M. Flight's
``missing_dataset`` has 1,000 features and 20 samples. For each feature
with missing values, the test counts its observed values as trials.
A trial is a success when the value is below its sample's median.

.. doctest::

   >>> import icikt
   >>> data = icikt.load_example("missing_dataset")
   >>> result = icikt.test_left_censorship(data)
   >>> result.successes, result.trials
   (1520, 1900)

In ``yeast_missing``, each row represents a gene. The first 48 samples
come from the SNF2 deletion strain and the next 48 from wild-type yeast.
The default missing markers include zero. Pass the class labels to
identify incomplete genes separately in each strain.

.. doctest::

   >>> yeast = icikt.load_example("yeast_missing")
   >>> classes = yeast.sample_classes
   >>> result = icikt.test_left_censorship(yeast, sample_classes=classes)
   >>> result.class_counts["snf2"]
   (18336, 18336)
   >>> result.class_counts["wt"]
   (20424, 20424)
   >>> groups = icikt.rank_order_data(yeast, sample_classes=classes)
   >>> groups["snf2"].ordered.shape
   (6880, 48)
   >>> groups["wt"].ordered.shape
   (6881, 48)

Each pair in ``class_counts`` gives trials followed by successes. The
ordered matrices have different row counts because each class excludes
genes missing from all its samples.

Both examples follow `ICIKendallTau 1.2.21
<https://github.com/MoseleyBioinformaticsLab/ICIKendallTau/tree/366796a7a0b8bb04d7e26bea68c2a5b1432e8253/data>`_.
Its yeast matrix summarizes the `Gierliński et al. experiment
<https://doi.org/10.1093/bioinformatics/btv425>`_ using the
`SNF2 deletion <https://doi.org/10.6084/m9.figshare.1425502.v1>`_ and
`wild-type <https://doi.org/10.6084/m9.figshare.1425503.v1>`_ read counts
published by Barton et al. under `CC BY 4.0
<https://creativecommons.org/licenses/by/4.0/>`_.
