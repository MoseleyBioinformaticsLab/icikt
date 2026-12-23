The icikt Tutorial
====================

.. contents:: Contents
   :local:
   :backlinks: none

Importing icikt package
-----------------------

If the ``icikt`` package is installed, it can be imported::

    import icikt

Using the command line
----------------------

Each command reads a CSV or TSV file with one feature per row and one
sample per column. This one compares all samples and saves four matrices.

.. code:: bash

    icikt ici-kendalltau data.csv --header --feature-names --output=run-

Leave out ``--header`` if the first row holds measurements and
``--feature-names`` if the first column does. The :doc:`cli` describes the
file formats, all commands and their options.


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

Other analyses in Python
------------------------

These examples use one of the datasets included with icikt. Each function
accepts a NumPy array or a table with sample names.

.. doctest::

   >>> import numpy as np
   >>> import icikt
   >>> data = icikt.load_example("missing_dataset")

One row per pair
^^^^^^^^^^^^^^^^

Pass ``return_matrix=False`` for a long table in place of matrices. It has
one row for each requested pair.

.. doctest::

   >>> table = icikt.ici_kendalltau(
   ...     data, include_only="V1", diag_good=False, return_matrix=False
   ... )
   >>> len(table.cor)
   20
   >>> print(table.s1[0], table.s2[0], f"{table.raw[0]:.3f}")
   V1 V2 0.888

With the default ``diag_good=True``, the table ends with one row for the
relative completeness of each sample, marked by a false ``compared``.

Ordinary correlations
^^^^^^^^^^^^^^^^^^^^^

Use ``cor_fast()`` for Pearson or Spearman correlations and ``kt_fast()``
for ordinary Kendall tau-b. Only NaN counts as missing, and by default any
NaN in the input makes every result NaN. To use the features observed in
both samples of each pair, pass ``use="pairwise.complete.obs"``.

.. doctest::

   >>> spearman = icikt.cor_fast(
   ...     data, method="spearman", use="pairwise.complete.obs"
   ... )
   >>> print(f"{spearman.rho[0, 1]:.3f} {spearman.n_values[0, 1]}")
   0.988 987
   >>> kendall = icikt.kt_fast(data, use="pairwise.complete.obs")
   >>> print(f"{kendall.tau[0, 1]:.3f}")
   0.906

Both functions also take two vectors, as in ``icikt.cor_fast(x, y)``.
Their correlation is then in ``rho[0, 1]`` or ``tau[0, 1]``.

``cor_matrix_to_long()`` lists every cell of a correlation matrix, with
both directions of each pair. ``long_to_cor_matrix()`` converts either long
format back.

.. doctest::

   >>> cells = icikt.cor_matrix_to_long(spearman)
   >>> len(cells.cor)
   400
   >>> icikt.long_to_cor_matrix(cells).cor.shape
   (20, 20)

Pairwise completeness
^^^^^^^^^^^^^^^^^^^^^

``pairwise_completeness()`` counts missing features without calculating
correlations. It always uses all features as the total, even those missing
from both samples.

.. doctest::

   >>> shared = icikt.pairwise_completeness(data)
   >>> print(shared.missingness[0, 1], shared.completeness[0, 1])
   13 0.987

Simulated replicates and medians
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``add_uniform_noise()`` simulates replicates of one vector of values.
Despite its name, which comes from R, the noise is normally distributed.
Pass a seed to repeat a simulation and ``use_zero=True`` for the noise
alone.

.. doctest::

   >>> values = np.linspace(5, 15, 1000)
   >>> replicates = icikt.add_uniform_noise(values, n_rep=3, sd=0.1, rng=42)
   >>> replicates.shape
   (1000, 3)

``calculate_matrix_medians()`` returns one median per sample, or one per
feature with ``use="row"``. Zeros and infinities count as observed. Pass
``na_rm=True`` to ignore NaNs. Otherwise they make the median NaN.

.. doctest::

   >>> icikt.calculate_matrix_medians(replicates).round(1)
   array([10., 10., 10.])

.. _tutorial-missing:

Analyzing data with missing values
----------------------------------

ICI Kendall tau assumes that values are missing mainly because they fell
below a detection limit. It ranks them below every observed value in the
same sample. This walkthrough checks that assumption before comparing
samples. It uses two datasets included with icikt.

``missing_dataset`` is simulated, with 1,000 features and 20 samples. In
``yeast_missing``, each of the 6,887 rows is a gene. The first 48 samples
come from the SNF2 deletion strain and the next 48 from wild-type yeast.
Its zeros mark missing values.

.. doctest::

   >>> import numpy as np
   >>> import icikt
   >>> simulated = icikt.load_example("missing_dataset")
   >>> yeast = icikt.load_example("yeast_missing")
   >>> classes = yeast.sample_classes

Mark missing values
^^^^^^^^^^^^^^^^^^^

By default, zero, NaN and both infinities count as missing. If zero is a
real measurement, for example after a log transformation, pass
``global_na=[np.nan, np.inf]`` to each function. This still covers
negative infinity, the logarithm of zero.

If you know the detection limits, replace the values below them with NaN
first. A limit for each sample applies to a column. A limit for each
feature applies to a row.

.. doctest::

   >>> data = np.array([[5.0, 9.0], [2.0, 4.0], [7.0, 1.0]])
   >>> sample_limits = np.array([3.0, 2.0])
   >>> np.where(data < sample_limits, np.nan, data)
   array([[ 5.,  9.],
          [nan,  4.],
          [ 7., nan]])
   >>> feature_limits = np.array([6.0, 1.0, 1.0])
   >>> np.where(data < feature_limits[:, np.newaxis], np.nan, data)
   array([[nan,  9.],
          [ 2.,  4.],
          [ 7.,  1.]])

Limits that differ between features fit the method less well. In the
second result, the missing value could be anything up to 6, yet it ranks
below the observed 2 in the same sample.

Look for left censoring
^^^^^^^^^^^^^^^^^^^^^^^

If low values go missing, features with missing values should also be low
where they are observed. ``test_left_censorship()`` takes every observed
value of these features as a trial. A trial is a success if the value is
below the median of its sample.

.. doctest::

   >>> result = icikt.test_left_censorship(simulated)
   >>> result.successes, result.trials
   (1520, 1900)
   >>> result.pvalue < 0.001
   True

About half of the trials would succeed if missingness were unrelated to
abundance. Here 80% do, so most of the affected features are low.

Pass the class labels if the samples come from different conditions. A
feature then counts only in the classes where it has missing values.

.. doctest::

   >>> result = icikt.test_left_censorship(yeast, sample_classes=classes)
   >>> result.class_counts["snf2"]
   (18336, 18336)
   >>> result.class_counts["wt"]
   (20424, 20424)

Each pair gives trials followed by successes. In both strains, every
observed count of an incomplete gene is below its sample's median.

Look at the fraction of successes as well as the p-value. Values of one
feature in similar samples are not independent, so the p-value can be far
too small. A small p-value also does not show that every missing value
is censored. The simulated data include highly abundant features with
values removed at random.

Inspect rank patterns
^^^^^^^^^^^^^^^^^^^^^

``rank_order_data()`` shows where the missing values are. Within each
class it sorts features from high to low median rank and samples from
most to least missing. Count the missing values in each quarter of the
features, starting with the most abundant.

.. doctest::

   >>> def missing_by_quarter(group):
   ...     quarters = np.array_split(np.isnan(group.ordered), 4)
   ...     return [int(quarter.sum()) for quarter in quarters]
   >>> groups = icikt.rank_order_data(yeast, sample_classes=classes)
   >>> missing_by_quarter(groups["snf2"])
   [0, 0, 0, 12720]
   >>> missing_by_quarter(groups["wt"])
   [0, 0, 0, 14520]
   >>> missing_by_quarter(icikt.rank_order_data(simulated)["A"])
   [20, 0, 16, 64]

All missing counts in the yeast tables are in the least abundant
quarter, as expected for left censoring. In the simulated data most are,
but 20 of 100 are in the top quarter. ICI Kendall tau would rank those
values lowest even though they were probably high. If many missing
values look like this, find out why before using the method.

The ordered matrices are also suitable for a heatmap. Features missing
from every sample of a class are left out, so the number of rows can
differ between classes.

.. doctest::

   >>> groups["snf2"].ordered.shape
   (6880, 48)
   >>> groups["wt"].ordered.shape
   (6881, 48)

Choose a perspective
^^^^^^^^^^^^^^^^^^^^

The perspective determines what happens to features missing from both
samples of a pair. The global perspective keeps them. They tie with each
other and count as agreement with the features observed in both samples.
The local perspective drops them.

.. doctest::

   >>> x = np.array([5, 4, 3, 2, 1, np.nan, np.nan, np.nan])
   >>> y = np.array([4, 5, 3, 1, 2, np.nan, np.nan, np.nan])
   >>> for perspective in ("global", "local"):
   ...     pair = icikt.ici_kt(x, y, perspective=perspective)
   ...     print(f"{perspective}: {pair.tau:.2f} {pair.completeness:.3f}")
   global: 0.84 0.625
   local: 0.60 1.000

Use the global perspective to compare all samples of a dataset, because
every pair is then judged on the same features. It is the default of
``ici_kendalltau()``. Use the local perspective if a feature missing from
both samples says nothing about their similarity, such as a gene that
neither tissue expresses. It is the default of ``ici_kt()``. Do not
compare correlations between perspectives.

Interpret the results
^^^^^^^^^^^^^^^^^^^^^

Compare all yeast samples and look at the first two.

.. doctest::

   >>> result = icikt.ici_kendalltau(yeast)
   >>> print(f"{result.raw[0, 1]:.4f} {result.tau_max[0, 1]:.4f}")
   0.9431 0.9980
   >>> print(f"{result.cor[0, 1]:.4f} {result.completeness[0, 1]:.4f}")
   0.9444 0.9463

``raw``
   Kendall's tau-b for the pair.

``tau_max``
   The largest tau-b that the pair could reach given its tied and missing
   values.

``cor``
   ``raw`` divided by the largest ``tau_max`` of all compared pairs. The
   divisor is the same for every pair, so scaling does not change their
   order. It depends on which pairs you compare. Use ``raw`` or
   ``scale_max=False`` for values that must be comparable between runs.

``completeness``
   The fraction of features observed in both samples. With the local
   perspective, features missing from both are left out of the total.
   Treat a correlation with low completeness with care, because it
   mostly reflects which values are missing.

``pvalue``
   The p-value for the hypothesis of no association between the two
   samples. Scaling does not affect it. With thousands of features even
   weak correlations have tiny p-values, so judge similarity by the
   correlation. The p-values are not adjusted for the number of pairs.

The diagonal does not hold correlations by default. In ``cor`` and
``raw`` it gives the number of observed values in each sample relative to
the most complete sample. In ``completeness`` it gives the fraction of
all features observed in the sample.

.. doctest::

   >>> print(f"{result.cor[0, 0]:.4f} {result.completeness[0, 0]:.4f}")
   0.9964 0.9686

Exclude the diagonal when summarizing correlations. ``compared`` marks
the pairs that were computed and is false on the default diagonal. This
matters for selections too, because skipped pairs are zero.

.. doctest::

   >>> same = classes[:, np.newaxis] == classes
   >>> within = result.cor[same & result.compared]
   >>> between = result.cor[~same & result.compared]
   >>> print(f"{np.median(within):.3f} {np.median(between):.3f}")
   0.920 0.841

Samples of the same strain are more alike than samples of different
strains. Pass ``diag_good=False`` to compare each sample with itself
instead. The largest ``tau_max`` can then come from a self-comparison,
which changes the scaled values.

Sources
^^^^^^^

Both examples follow `ICIKendallTau 1.2.21
<https://github.com/MoseleyBioinformaticsLab/ICIKendallTau/tree/366796a7a0b8bb04d7e26bea68c2a5b1432e8253/data>`_.
Its yeast matrix summarizes the `Gierliński et al. experiment
<https://doi.org/10.1093/bioinformatics/btv425>`_ using the
`SNF2 deletion <https://doi.org/10.6084/m9.figshare.1425502.v1>`_ and
`wild-type <https://doi.org/10.6084/m9.figshare.1425503.v1>`_ read counts
published by Barton et al. under `CC BY 4.0
<https://creativecommons.org/licenses/by/4.0/>`_.
