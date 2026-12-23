Changelog
=========

Unreleased
----------

Breaking changes
~~~~~~~~~~~~~~~~

The `migration guide <https://moseleybioinformaticslab.github.io/icikt/migration.html>`__ covers these changes by task:

- `Will my results change?
  <https://moseleybioinformaticslab.github.io/icikt/migration.html#will-my-results-change>`__
- `Update Python code
  <https://moseleybioinformaticslab.github.io/icikt/migration.html#update-python-code>`__
- `Check missing values
  <https://moseleybioinformaticslab.github.io/icikt/migration.html#check-missing-values>`__
- `Update commands
  <https://moseleybioinformaticslab.github.io/icikt/migration.html#update-commands>`__
- `Fix rejected input
  <https://moseleybioinformaticslab.github.io/icikt/migration.html#fix-rejected-input>`__

In detail:

- Renamed the ``iciktArray`` and ``leftCensor`` commands to
  ``ici-kendalltau`` and ``left-censor``. The old names are no longer accepted.
  Keep the existing options and use their full names. Scripts that
  parse ``icikt --version`` should read the version after the program
  name, as in ``icikt 2.0.0``.

  .. code:: bash

     # 1.x
     icikt iciktArray data.csv --mode=local
     icikt leftCensor data.csv --samples=classes.csv

     # 2.0
     icikt ici-kendalltau data.csv --mode=local
     icikt left-censor data.csv --samples=classes.csv

- Renamed ``icikt()``, ``iciktArray()``, and ``leftCensorTest()`` to
  ``ici_kt()``, ``ici_kendalltau()``, and ``test_left_censorship()``, the
  names used in R's ``ICIKendallTau``. Pass options by name and rename the
  keywords: ``globalNA`` to ``global_na``, ``scaleMax`` to ``scale_max``,
  ``diagGood`` to ``diag_good``, ``chunkSize`` to ``chunk_size``,
  ``includeOnly`` to ``include_only``, ``nProcess`` to ``workers``, and
  ``sampleClasses`` to ``sample_classes``. ``workers`` accepts a positive
  integer or ``"all"`` but not integer strings.

  .. code:: python

     # 1.x
     tau, p_value, tau_max = icikt.icikt(x, y)
     out, raw, p_values, maxima = icikt.iciktArray(
         data, [0], scaleMax=False, nProcess="2"
     )
     test, counts = icikt.leftCensorTest(data, sampleClasses=classes)

     # 2.0
     pair = icikt.ici_kt(x, y, perspective="global")
     matrices = icikt.ici_kendalltau(
         data, global_na=[0], scale_max=False, workers=2
     )
     censoring = icikt.test_left_censorship(data, sample_classes=classes)

- ``ici_kt()`` defaults to the local perspective, as in R, and drops
  features missing from both samples. ``icikt()`` defaulted to the global
  perspective. Pass ``perspective="global"`` to reproduce its results.
  The default for matrices is still global.
- ``ici_kt()`` returns an ``ICIKtResult`` and ``ici_kendalltau()`` returns
  an ``ICIKendallTauResult`` instead of a tuple. Read ``tau``, ``pvalue``,
  and ``tau_max`` for a pair, and ``cor``, ``raw``, ``pvalue``, and
  ``tau_max`` for a matrix. The matrices no longer share storage, so with
  ``scale_max=False``, changes to ``cor`` leave ``raw`` intact.

  .. code:: python

     # 1.x
     tau, p_value, tau_max = icikt.icikt(x, y)
     out, raw, p_values, maxima = icikt.iciktArray(data)

     # 2.0
     pair = icikt.ici_kt(x, y, perspective="global")
     tau, p_value, tau_max = pair.tau, pair.pvalue, pair.tau_max
     matrices = icikt.ici_kendalltau(data)
     out, raw = matrices.cor, matrices.raw
     p_values, maxima = matrices.pvalue, matrices.tau_max

- ``test_left_censorship()`` returns a ``LeftCensorshipResult`` instead of
  SciPy's binomial test result and a list of
  ``(trials, successes, class_label)`` tuples. Read the pooled
  ``trials``, ``successes``, and ``pvalue`` by name. ``class_counts``
  maps each class label to its trials and successes, in order of first
  appearance. Without trials, as for data without missing values, the
  p-value is NaN. For the proportion and its confidence interval, install
  SciPy and pass it the counts. ``icikt left-censor`` prints the new result.

  .. code:: python

     # 1.x
     test, counts = icikt.leftCensorTest(data, sampleClasses=classes)
     trials, successes, p_value = test.n, test.k, test.pvalue

     # 2.0
     result = icikt.test_left_censorship(data, sample_classes=classes)
     trials, successes = result.trials, result.successes
     p_value = result.pvalue
     interval = scipy.stats.binomtest(
         successes, trials, alternative="greater"
     ).proportion_ci()

- Made all modules private. Import the functions and result types from
  ``icikt`` instead of ``icikt.methods``, ``icikt.left_censorship``, or
  ``icikt.utility``. Replace ``calcMatrixMedians(data)`` with
  ``icikt.calculate_matrix_medians(data, na_rm=True)``. To build the mask of
  ``setupMissingMatrix()``, combine ``numpy.isnan(data)`` for NaN,
  ``numpy.isinf(data)`` for either infinity, and ``data == marker`` for
  each finite marker. For the pair counts of ``c_kendall_dis``, use
  ``ici_kt(x, y, diagnostics=True)``.

  .. code:: python

     # 1.x
     from icikt.methods import icikt as pair_correlation

     # 2.0
     from icikt import ici_kt as pair_correlation

- NumPy 2.0 or later is now the only runtime dependency. Installing icikt
  no longer installs SciPy, docopt, Cython, or the Sphinx theme. If your
  own code uses one of them, require it directly.
- icikt no longer tries to compile its extensions on import. If one cannot
  load, it raises an ``ImportError`` with rebuild instructions instead of
  logging an error and failing later. To install from a source checkout,
  run ``python -m pip install .`` in place of
  ``pip install -r requirements.txt``.
- In the global perspective, the default for ``ici_kendalltau()`` and
  ``icikt ici-kendalltau``, values matching ``global_na`` are now missing in
  each comparison, as in R and the local perspective. Previously they
  were excluded only from the diagonal counts and compared as ordinary
  values. With the default markers, ``[0, -2, 4, 6]`` against
  ``[1, 2, 3, 4]`` now gives raw tau 1 instead of 2/3. To compare zeros,
  infinities, or other markers as observations, leave them out of
  ``global_na``. NaN-only markers reproduce the previous off-diagonal
  results, and diagonal counts then include the other values.

  .. code:: python

     result = icikt.ici_kendalltau(data, global_na=[numpy.nan])

  On the command line, pass ``--replace=nan``.

- Fixed the left-censoring test applying each class label to the preceding
  column and wrapping the first label to the last column. Rerun grouped
  analyses with labels in column order. Remove any manual shift used to
  compensate for this bug. The default single-class analysis is unchanged.
- Fixed wrong statistics for samples with more than 77,936 features, where
  pair totals overflowed 64-bit integers. At 100,000 features, the maximum
  tau of two identical samples was 1.95, which also changed scaled
  correlations. P-values of long samples with many ties could shift
  slightly. Rerun such analyses. Results for shorter samples are unchanged.
- Fixed spurious correlations when a sample consists entirely of NaNs.
  Both perspectives now return NaN for tau-b, its p-value, and maximum tau.
- Fixed false ties between missing values and large observations.
  Missing values now always rank below every observation. ``icikt()``
  replaced them with the minimum minus 0.1, which rounds back to the
  minimum above about 2 million for ``float32`` and 2e15 for ``float64``.
  The input vectors are no longer modified.
- Fixed ``--include``, NumPy integers, lists, arrays, and tables being
  ignored, so that every pair was compared. ``--include=1`` or
  ``include_only=1`` now compares the second sample with the others, and
  ``include_only=[1, 3]`` selects the pairs involving the second or fourth
  sample. Scaled correlations can change with the selection. Omit the
  option to compare all samples.
- Fixed median rounding and overflow that could change the counts and
  p-value of the left-censoring test. For example, the midpoint of
  adjacent ``float32`` values could round down to the smaller value and
  lose a success.
- With ``diag_good=True``, the default, the diagonals now match R. The
  ``raw`` diagonal holds the same relative observed counts as the output
  diagonal, even when scaling is enabled, and the ``tau_max`` diagonal is
  one. Both used to be zero, except that the raw diagonal held the
  relative counts when scaling was disabled. ``icikt ici-kendalltau`` writes
  the new diagonals to ``corrArray.csv`` and ``tMaxArray.csv``. To compute
  actual self-comparisons, pass ``diag_good=False``, or ``--diag=False``
  on the command line. To use only computed values, select entries where
  ``compared`` is true, for example ``matrices.raw[matrices.compared]``.
- ``test_left_censorship()`` no longer replaces missing markers with NaN
  in the caller's matrix, and it now accepts read-only arrays. Code that
  relied on the replacement can build the same matrix explicitly.

  .. code:: python

     # With the default markers: NaN, both infinities, and zero
     result = icikt.test_left_censorship(data)
     data = numpy.where(numpy.isinf(data) | (data == 0), numpy.nan, data)

- ``ici_kendalltau()`` raises ``ValueError`` when explicit ``include_only``
  pairs compare a sample with itself while ``diag_good=True``. The relative
  diagonal used to replace the computed value silently. To compute
  self-comparisons, pass ``diag_good=False``. Otherwise remove them from
  the selection.

  .. code:: python

     # Self-comparison of sample 1 together with the pair (0, 2)
     result = icikt.ici_kendalltau(
         data, include_only=([0, 1], [2, 1]), diag_good=False
     )

- Misspelled perspectives raise ``ValueError`` instead of counting as
  global. Use ``"global"`` or ``"local"``.
- ``scale_max`` and ``diag_good`` must be Python or NumPy booleans. The
  string ``"False"`` used to count as true. The ``--scale`` and ``--diag``
  options still take ``True`` or ``False``.
- ``global_na`` rejects booleans, nested lists, and other entries that are
  not numbers. Use ``global_na=[0]`` to mark zero or ``global_na=()`` to
  disable replacement.
- Inputs must be integer or floating-point NumPy arrays or labeled tables.
  Others raise ``TypeError``. For binary data, use ``values.astype(int)``
  and pass ``global_na=()`` to ``ici_kendalltau()`` if zero is an
  observation. ``test_left_censorship()`` requires floating-point values.
  Pass ``data.astype(float)`` for integer data.
- Class labels must be a one-dimensional NumPy array, or one headerless
  CSV row or column for ``--samples``, with one nonmissing label per
  sample. The CLI now treats ``#`` as part of a label and rejects blank
  records. Remove comments and blank lines from existing class files. For
  example, change ``1,1,2,2 # groups`` to ``1,1,2,2``.
- The CLI now rejects unknown matrix entries that previously became
  NaN silently. Empty fields and ``NA`` still read as NaN.
  Declare other missing tokens with ``--na-value``. Use local UTF-8 files
  and remove blank lines and ``#`` comments. Quoted numbers now keep
  their values, and numbers too large for a double raise an error.
- ``icikt ici-kendalltau --nprocess`` rejects values other than positive
  integers and ``all``. It previously warned and used one worker.
- ``icikt ici-kendalltau`` refuses to overwrite existing CSV files. Choose
  a fresh ``--output`` prefix for each analysis.

Added
~~~~~

- Added wheels for Python 3.10 through 3.15 on Linux (x86-64 and ARM64),
  macOS (Intel and Apple silicon) and Windows (x86-64 and ARM64), so
  installing icikt there no longer needs a C compiler. Windows ARM64 wheels
  start at Python 3.11, since NumPy has none for 3.10. Alpine and other
  musl systems still build from source.
- Added support for labeled tables with one sample per column, such as
  pandas and polars DataFrames, in all matrix functions. Any object with
  ``columns`` and ``to_numpy()`` works without adding a dependency. Results
  keep the column labels in ``samples``, and ``include_only`` selects samples
  by label. A repeated sample label raises ``ValueError``. ``ici_kt()``
  accepts labeled vectors such as pandas Series and rejects two vectors
  whose feature labels differ.
- Added ``kt_fast()`` for ordinary Kendall tau-b and ``cor_fast()`` for
  Pearson and Spearman correlations between two vectors or all pairs of
  sample columns. Results include p-values and observation counts. Four
  policies for missing values follow R's ``cor()``.
- Added ``pairwise_completeness()`` to count missing features and report
  the fraction of all features observed in both samples of each pair.
- Added ``rank_order_data()`` to order features by median rank and samples
  by missing fraction within each class, which shows whether missing
  values concentrate at low ranks.
- Added ``cor_matrix_to_long()`` and ``long_to_cor_matrix()`` to convert
  between correlation matrices and tables with one row per pair.
- Added ``calculate_matrix_medians()`` for row or column medians. NaNs
  propagate, as in R, unless ``na_rm=True``.
- Added ``add_uniform_noise()`` for reproducible simulations with a seed
  or a NumPy generator. As in R's ``ICIKendallTau``, the noise is normal
  despite the name.
- Added ``load_example()`` for offline access to the ``missing_dataset`` and
  ``yeast_missing`` examples from ``ICIKendallTau``, with labels, sample
  classes, and license notices.
- Added ``method``, ``alternative``, and ``continuity`` to ``ici_kt()``
  and ``ici_kendalltau()``. ``method`` selects the exact or asymptotic
  p-value. The default ``"auto"`` keeps the choice made by 1.x, and
  ``"asymptotic"`` reproduces R. ``alternative`` takes ``"two-sided"``,
  ``"less"``, or ``"greater"``. ``continuity=True`` corrects the asymptotic
  test for continuity.
- Added ``completeness`` to the results of ``ici_kt()`` and
  ``ici_kendalltau()``, the fraction of retained features observed in both
  samples. Matrix results also gain ``compared``, which distinguishes
  skipped pairs from correlations of zero, ``keep``, which marks the
  observed values of each sample, and the comparison time in ``run_time``.
- Added ``diagnostics=True`` to ``ici_kt()`` for the concordant,
  discordant, and tied pair counts, the variance and z-score, and the
  method used for the p-value.
- ``include_only`` accepts lists and arrays of samples, pairs in a
  two-column array or table, and one sample paired with several partners,
  as in ``([0], [1, 2])``. Negative indices count from the end, and
  repeated pairs are compared once.
- Added ``return_matrix=False`` to the pairwise functions. It returns a
  table with one row per pair and avoids allocating square matrices, which
  saves memory when only a few pairs of many samples are selected.
- Added ``ici_kendalltau(check_timing=True)`` and
  ``icikt ici-kendalltau --check-timing`` to estimate the time of a large
  analysis from a few sampled pairs.
- Added ``enable_logging()``, ``disable_logging()``, ``log_message()``,
  ``log_memory()``, and ``show_progress()``. File logging and progress on
  standard error are independent and off by default. On Linux,
  ``enable_logging(memory=True)`` also records system memory and warns
  when it runs low.
- Added the ``icikt correlate``, ``icikt pairwise-completeness``, and
  ``icikt rank-order`` commands for the corresponding functions.
- Added ``--method``, ``--alternative``, and ``--continuity`` to
  ``icikt ici-kendalltau``.
- Added ``--header`` for sample names and ``--feature-names`` for feature
  names to all commands. Exported matrices then carry the sample names,
  and ``--include`` selects a sample by name.
- Added ``--na-value`` to all commands to declare missing tokens such as
  ``ND``. Repeat it for several tokens.
- Added ``--long`` to ``ici-kendalltau``, ``correlate`` and
  ``pairwise-completeness`` to write one CSV row per pair.
- ``left-censor`` and ``rank-order`` accept text class labels.
  ``--sample-type=text`` keeps numeric codes such as ``01`` as text.
- Added type annotations for all public functions and results, and the
  ``py.typed`` marker so that type checkers use them.
- Added a migration guide, a tutorial on analyzing data with missing
  values, and a command-line reference to the documentation. Rewrote the
  README around the assumptions of the method and short examples.

Changed
~~~~~~~

- ICI Kendall and left-censoring analyses run faster than in 1.7.1. The
  table shows median times on Linux with 12 logical CPUs, Python 3.15 and
  NumPy 2.5.5. The correlations, p-values and maximum tau values of both
  versions agree to within 1e-10.

  .. list-table::
     :header-rows: 1

     * - Analysis
       - 1.7.1
       - 2.0
       - Speedup
     * - One pair, 1,000 features
       - 0.47 ms
       - 0.10 ms
       - 4.7 times
     * - One pair, 10,000 features
       - 1.9 ms
       - 1.0 ms
       - 1.9 times
     * - Matrix, 1,000 features and 20 samples
       - 833 ms
       - 5.2 ms
       - 160 times
     * - Matrix, 6,887 features and 96 samples
       - 9.7 s
       - 0.98 s
       - 10 times
     * - The same matrix with four workers
       - 3.0 s
       - 0.50 s
       - 6 times
     * - Matrix command, 100 features and 150 samples
       - 8.3 s
       - 0.23 s
       - 36 times
     * - Matrix command, 6,887 features and 96 samples
       - 10.8 s
       - 1.3 s
       - 8 times
     * - Left-censoring test, 6,887 features and 96 samples
       - 16.7 ms
       - 3.0 ms
       - 5.6 times
     * - ``import icikt``
       - 0.81 s
       - 0.16 s
       - 5 times

- Commands use less memory. For 6,887 features and 96 samples, peak memory
  including the workers fell from 203 to 52 MiB for the matrix command with
  one worker, from 398 to 181 MiB with four, and from 158 to 37 MiB for
  the left-censoring command. A single pair needs slightly more, 3.2 MB
  instead of 2.5 MB of traced allocations for 50,000 features.
- With one worker, the default, ``ici_kendalltau()`` runs in the calling
  process instead of starting a pool. Scripts then no longer need an
  ``if __name__ == "__main__":`` guard. Parallel calls also start no more
  workers than there are chunks.
- ``chunk_size`` and ``--chunk`` default to ``"auto"``, about 64 tasks per
  worker, instead of one pair per task. Results are unchanged.
- P-values no longer come from SciPy and can differ in the last digits.
  Very small p-values of the left-censoring test keep their value where
  1.7.1 returned zero, for example 2.8e-310 for 1,175 successes in
  1,200 trials.
- Each command has its own ``--help`` with its defaults and exit status.
  Options that belong to another command are rejected.
- Errors in matrix and class files name the file and the row, column or
  line.
- Building from source no longer needs Git metadata, so downloaded source
  archives can be installed.
- The package metadata now lists authors, project links, supported Python
  versions, and the modified Clear BSD license with its citation clause.

Fixed
~~~~~

- Fixed ``python -m icikt`` exiting without running the requested command.
- Fixed analysis and output errors in the commands that were printed on
  stdout with exit status 0. They now go to stderr with exit status 1.
- Fixed a ``KeyError`` when the ``--samples`` file was missing, and the
  error for an invalid ``--diag``, which reported the value of ``--scale``.
- Fixed failed exports leaving some of the output files behind.
- Fixed ``ici_kendalltau()`` terminating the calling process for malformed
  ``include_only`` tuples. It now raises ``ValueError``, ``TypeError`` or
  ``IndexError`` before the comparisons start.
- Fixed ``ici_kendalltau()`` waiting indefinitely when its workers could not
  import the calling script, for example one read from standard input. It
  now raises an error. Such scripts can still run with one worker.
- Fixed a race in which ``ici_kendalltau()`` calls in several threads could
  use each other's data.
- Fixed ``workers="all"`` on Windows machines with more than 61 CPUs, which
  exceeded the limit of a process pool.
- Fixed ``ici_kendalltau()`` failing for matrices without features or
  samples. Without features, every pair is NaN.
- Fixed zeros of skipped pairs becoming NaN when no compared pair was
  defined and ``scale_max=True``.
- Fixed unclear errors for nonpositive chunk sizes and for inputs with the
  wrong number of dimensions, which the local perspective could flatten
  into vectors. Both now raise ``ValueError`` before the analysis starts.
- Fixed commands failing for files with a single row or column.
- Fixed floating-point markers in ``global_na`` matching several adjacent
  large integers.
- Fixed a NumPy warning from the left-censoring test for samples without
  observed values.
- Corrected the paper's volume and issue, which were swapped in
  ``CITATION.cff``, and added the article number there and in the README.

Security
~~~~~~~~

- Fixed the discordance counter in ``icikt.c_kendall_dis`` looping
  indefinitely on a zero rank and reading past the end of ``y`` when it was
  shorter than ``x``. The package always passed valid ranks, but the
  extension could be called directly. Its private replacement computes the
  ranks itself and checks the lengths.

Internal
~~~~~~~~

- Rewrote the numerical code, pair generation, result assembly, CSV parsing
  and number formatting in Cython. The extensions release the GIL in their
  main loops.
- Split ``icikt.methods`` into private modules for validation, missing
  values, pair selection, statistics, worker processes and results. The
  Python and command-line interfaces share their defaults and validation.
- Added tests against saved results of R's ``ICIKendallTau`` 1.3.1, which
  run without R. Differences, such as R's variance for samples
  that both have large tie groups, are checked against direct calculations.
- Added tests that compare tau-b, maximum tau and completeness with an
  independent pair counter on every pair of short vectors, and exact
  p-values with full enumeration.
- CI tests Python 3.10 through 3.15 on Linux, macOS and Windows, including a
  run with the minimum NumPy version. It requires full line and branch
  coverage of the Python code.
- Releases build the package once, test the wheels and source distribution,
  and publish the tested files to TestPyPI and PyPI with trusted publishing.
  They stop if the tag, package version, citation and changelog disagree.
- Publishing the documentation replaces the previous pages, so removed
  pages no longer stay online. The documentation examples run in CI.
- Added ``CONTRIBUTING.rst``, this changelog, and the ``dev`` and ``docs``
  extras. Ruff, Black and ``cython-lint`` check the code.

1.7.1 (2026-12-09)
------------------

No changes to package behavior since 1.7.0.

1.7.0 (2026-12-09)
------------------

Fixed
~~~~~

- **Results may change.** With ``perspective="local"``, ``iciktArray()`` now
  honors ``globalNA`` when comparing each pair of columns. It skips rows
  where both values are missing. Zeros count as missing by default,
  which can change correlations and p-values. If zeros are valid
  observations, rerun the analysis with ``globalNA=[np.nan, np.inf]``
  to keep them while still treating NaNs and infinities as missing.
- When every row is missing in both columns, local comparisons now return
  ``NaN`` for the correlation, p-value, and maximum tau instead of raising
  an error.
- ``icikt()`` now computes exact p-values on SciPy versions that lack the
  private function used in earlier releases.

1.6.2 (2026-06-24)
------------------

No changes to package behavior since 1.6.1.

Changed
~~~~~~~

- The README now states that icikt requires Python 3.10 or later, the
  minimum set in 1.6.0.

Internal
~~~~~~~~

- Updated the documentation workflow from ``actions/upload-artifact@v1``
  to ``actions/upload-artifact@v7``.

1.6.1 (2026-06-24)
------------------

No changes to package behavior since 1.6.0.

Fixed
~~~~~

- Lengthened the underline of the README's new Citation heading to the
  length of its title, as reStructuredText requires.

1.6.0 (2026-06-24)
------------------

Added
~~~~~

- Added the ``nProcess`` argument to ``iciktArray()`` and the
  ``--nprocess`` option to ``icikt iciktArray`` to set the number of
  worker processes. Both accept an integer or ``"all"``, which uses every
  CPU reported by ``os.cpu_count()``. Any other string logs a warning and
  uses one process.
- Added ``CITATION.cff`` and a README section asking users to cite R.M.
  Flight, P.S. Bhatt, and H.N.B. Moseley, "Information-Content-Informed
  Kendall-Tau Correlation Methodology: Interpreting Missing Values in
  Metabolomics as Potentially Useful Information," *Metabolites* (2026),
  doi:10.3390/metabo16040245.

Changed
~~~~~~~

- ``iciktArray()`` now starts one worker process by default. Earlier
  releases started one per CPU. Pass ``nProcess="all"`` or
  ``--nprocess=all`` to restore the previous behavior.
- ``leftCensorTest()`` now returns a tuple of the binomial test result
  and the per-class counts. Earlier releases returned a dictionary with
  the counts under ``"values"`` and the test result under
  ``"binomialTest"``.
- Raised the minimum Python version from 3.8 to 3.10, which the
  ``int | str`` annotation on ``nProcess`` requires.

Fixed
~~~~~

- Fixed ``leftCensorTest()`` creating one default sample class per row
  instead of one per column when ``sampleClasses`` was omitted. Depending
  on the shape of the data, it raised ``IndexError`` or tested the wrong
  set of samples.

Internal
~~~~~~~~

- Added a 1,000-feature, 20-sample example with known missingness and a
  test that checks the binomial statistic returned by
  ``leftCensorTest()``.
- CI now tests Python 3.10, 3.12, and 3.14 on Linux, macOS, and Windows,
  and no longer opens a remote debugging session when a job fails.

1.5.3 (2024-08-30)
------------------

First tagged release. The repository has no tags or version commits for
1.3.0 through 1.5.2, so this entry covers all changes since 1.2.0.
Releases before 1.5.3 are dated by the commits that set their version
numbers.

Added
~~~~~

- Added ``leftCensorTest()`` and the ``icikt leftCensor`` command to test
  whether missing values are likely to be left-censored, that is, below
  the limit of detection. For each feature with at least one missing
  value, the test counts how many of the observed values fall below their
  sample's median and applies a one-sided binomial test with p = 0.5.
  ``sampleClasses`` (``--samples``, a CSV file) assigns samples to
  classes, so that medians and counts are computed within each class and
  then summed. Missing markers default to NaN, infinity, and zero and are
  replaced with NaN in the input array. The function returns a dictionary
  with the per-class counts under ``"values"`` and SciPy's binomial test
  result under ``"binomialTest"``. The command prints that dictionary.
- Added ``chunkSize`` to ``iciktArray()`` and ``--chunk`` to
  ``icikt iciktArray`` to set how many column pairs are sent to a worker
  at a time. The default is 1.
- Added the ``--include`` option to ``icikt iciktArray``. It passes its
  value to ``includeOnly`` as a string, which ``iciktArray()`` ignores, so
  the option has no effect.
- Both commands now validate their options. An unknown
  ``--data-format``, a ``--replace`` value that cannot be read as
  numbers, or an invalid ``--scale``, ``--diag``, ``--mode``, or
  ``--chunk`` value logs an error and exits with status 1.
- Added ``icikt.utility.setupMissingMatrix()``, which marks the entries
  of a matrix that match any of the given missing markers.
- Added instructions for getting the source code and for installing
  each dependency to the README, with a note that NumPy and Cython must
  be installed first and a fix for the ``Python.h: No such file or
  directory`` build error. Updated the tutorial's command examples for
  the ``icikt`` command, ``--output``, ``--scale``, ``--diag``, and
  ``--chunk``.

Changed
~~~~~~~

- ``globalNA`` now takes a list of values to treat as missing, and its
  default changed from ``0`` to NaN, infinity, and zero. ``--replace``
  takes a comma-separated list and defaults to ``nan,inf,0``;
  ``--replace=None`` or an empty value turns it off. ``iciktArray()``
  uses the list only to count the observed values on the diagonal. The
  correlations still receive the input values unchanged.
- ``iciktArray()`` now copies its input into shared memory and starts
  workers with the ``spawn`` method on every platform. Workers read each
  pair of columns from shared memory instead of receiving a copy.
- Invalid ``includeOnly`` tuples now log an error and exit with status 1
  instead of printing a message and exiting with status 0. Both end the
  calling process.
- Moved the implementation from ``icikt.icikt`` to ``icikt.methods``. The
  package exports ``icikt()``, ``iciktArray()``, and ``leftCensorTest()``.
- Renamed the compiled extension from ``icikt._kendall_dis`` to
  ``icikt.c_kendall_dis``. If it is missing, ``pyximport`` tries to
  compile it on import. If that fails, icikt logs ``Cython package is not
  properly installed`` and substitutes a placeholder ``kendall_dis()``
  that returns ``None``. Renamed the placeholder module from
  ``kendall_dis_doc`` to ``kendall_dis``.
- Moved the package metadata from ``setup.py`` to ``pyproject.toml``.
  Versions now come from Git tags through setuptools-scm, and
  dependencies are read from ``requirements.txt``. ``setup.py`` only
  builds the extension.
- Declared Python 3.8 or later as a requirement. Raised the minimum
  NumPy version from 1.18.2 to 1.24.1 and the minimum Cython version
  from 0.29.24 to 3.0.0. Added ``sphinx_rtd_theme`` 1.0.0 or later as a
  runtime dependency.
- Moved the documentation from Read the Docs to GitHub Pages and
  rewrote the package description. The API reference now documents
  ``icikt.methods`` and the placeholder ``kendall_dis()``.

Removed
~~~~~~~

- Removed the ``python setup.py publish`` shortcut and the hard-coded
  ``__version__``.

Fixed
~~~~~

- ``icikt iciktArray`` now fills the diagonal by default. Since 1.1.0, a
  malformed default in the help text had left ``--diag`` unset, which
  turned off ``diagGood`` unless the option was given.
- ``--scale=False`` and ``--diag=False`` now turn those options off.
  Previously the command passed the text through unchanged, so any value
  turned them on.

Internal
~~~~~~~~

- Added a pytest suite that runs ``icikt()`` in both perspectives and
  with unequal lengths, ``iciktArray()``, ``leftCensorTest()``, and
  successful and failing commands. Added small CSV and TSV samples for
  the tests.
- Added GitHub Actions workflows. Pushes and pull requests to ``main``
  and manual runs install the package and run the tests with branch
  coverage on Python 3.8, 3.9, and 3.10 on Linux, macOS, and Windows.
  Publishing a GitHub release uploads a source distribution to TestPyPI,
  tests the uploaded version, repeats both steps on PyPI, and then builds
  the documentation and publishes it to GitHub Pages.
- Replaced the ``test/test.py`` script and the 55,128-line
  ``test/bigTest.csv`` with the pytest suite and smaller samples.
- Replaced the original CI workflow with the workflows above.

1.2.0 (2022-12-19)
------------------

Added
~~~~~

- Added ``includeOnly`` to ``iciktArray()`` to compute only some pairs of
  columns. A number selects every pair that includes that column. A tuple
  of two equal-length sequences lists the pairs explicitly, taking one
  column index from each sequence. Any other tuple prints a message and
  ends the calling process.
- Added ``--output=<prefix>`` to ``icikt iciktArray``. It writes the four
  result matrices to ``<prefix>outArray.csv``, ``<prefix>corrArray.csv``,
  ``<prefix>pValArray.csv``, and ``<prefix>tMaxArray.csv``. Without it,
  the command now prints the four matrices. Since 1.1.0, it had produced
  no output.
- Added type annotations to ``icikt()`` and ``iciktArray()``.
- Added command-line and Python examples to the README and tutorial,
  including how to save the results to CSV files. Listed Cython among the
  dependencies.

Changed
~~~~~~~

- Moved the package into a ``src`` layout and changed the project URL
  from GitLab (``gitlab.cesb.uky.edu``) to
  ``https://github.com/MoseleyBioinformaticsLab/icikt``.
- ``iciktArray()`` no longer converts ``globalNA`` values to NaN, because
  the conversion is applied to a temporary copy of the input. Those values
  enter the correlations as observations, and only NaNs count as missing
  on the diagonal.
- The documentation now takes its version number from the package.

1.1.3 (2021-12-17)
------------------

Added
~~~~~

- Added ``icikt --version``.

Internal
~~~~~~~~

- CI now times ``icikt()`` against ``scipy.stats.kendalltau`` on 50,000
  random pairs, averaged over 500 runs.
- Git now ignores build output: ``build/``, generated C files, compiled
  extensions, and ``icikt.egg-info/``.

1.1.2 (2021-11-29)
------------------

Added
~~~~~

- ``icikt()`` and ``iciktArray()`` can now be called directly from the
  package as ``icikt.icikt()`` and ``icikt.iciktArray()``.
- Added a link to the documentation on Read the Docs to the README.

Changed
~~~~~~~

- Renamed ``iciKT()`` to ``icikt()``.
- Installation now compiles the discordant-pair counter as the
  ``icikt._kendall_dis`` extension. Cython and NumPy must be installed
  before building from source.
- Replaced the name pythonICIKendallTau with icikt throughout the README
  and documentation.

Fixed
~~~~~

- Fixed importing icikt from an installed package. 1.1.0 compiled the
  counter on import with ``pyximport``, using an import that worked only
  from inside the source directory, and 1.1.1 imported a module that no
  longer existed.

Internal
~~~~~~~~

- Added a GitHub Actions workflow for pushes and pull requests to
  ``main``. It checks for syntax errors and undefined names with flake8,
  installs the package, and runs both functions on the test data with
  Python 3.8, 3.9, and 3.10 on Linux.

1.1.1 (2021-11-07)
------------------

Changed
~~~~~~~

- **Results may change.** ``iciKT()`` no longer treats zeros as missing.
  ``iciktArray()`` still converts zeros to NaN through its default
  ``globalNA=0``, but calls with another ``globalNA`` value and direct
  calls to ``iciKT()`` now keep zeros as observations.
- Added Cython 0.29.24 or later as a dependency.
- Renamed the Cython source from ``kendall_dis.pyx`` to
  ``_kendall_dis.pyx``.
- The ``iciktArray()`` docstring now describes all four returned
  matrices.

1.1.0 (2021-10-26)
------------------

Added
~~~~~

- ``iciKT()`` now computes Kendall's tau-b itself, adapted from
  ``scipy.stats.kendalltau``, and counts discordant pairs with a Cython
  function adapted from SciPy. It also computes the largest tau the pair
  could reach given its ties, and returns ``(tau, pvalue, tauMax)``.
  P-values are exact when neither vector has ties and there are at most
  33 observations or at most one discordant or concordant pair. Otherwise
  they use the normal approximation. Empty or constant vectors return
  NaN, and vectors of different lengths raise ``ValueError``.
- ``iciktArray()`` now returns four matrices: the output correlations,
  the raw correlations, the p-values, and the maximum tau values.
- Added ``scaleMax`` (default ``True``) to divide the output correlations
  by the largest maximum tau across all pairs.
- Added ``diagGood`` (default ``True``) to set each diagonal entry of the
  output to the column's number of non-missing values divided by the
  largest such count. With ``diagGood=False``, each column is also
  correlated with itself.
- Added the ``icikt`` command and ``python -m icikt``, with ``--scale``
  and ``--diag`` options.

Changed
~~~~~~~

- Renamed the ``type`` argument of both functions to ``perspective``.
  The command-line option is still ``--mode``.
- ``globalNA`` now defaults to ``0``, so zeros count as missing unless
  another value or ``None`` is given. ``--replace`` also defaults to 0.
- ``iciKT()`` also treats zeros as missing.
- ``iciKT()`` now replaces each vector's missing values with 0.1 less
  than that vector's smallest observed value. 1.0.0 used Python's
  ``min()`` over both vectors, which returns NaN when the first row is
  missing in both.
- ``iciktArray()`` computes each pair of columns once and mirrors the
  result, instead of computing every ordered pair and each column with
  itself.
- ``iciktArray()`` no longer prints its results.
- Moved the module into an ``icikt`` package, with the command line in
  ``icikt/__main__.py``. Shortened the package description.

Fixed
~~~~~

- Built distributions now include the code. In 1.0.0, ``setup.py``
  searched for packages, but the code was a single top-level module.

1.0.0 (2021-08-02)
------------------

First numbered version.

Added
~~~~~

- Added ``iciKT(x, y, type="global")``, which replaces missing values in
  both vectors with 0.1 less than their smallest value and returns
  ``[tau, pvalue]`` from ``scipy.stats.kendalltau``. With
  ``type="local"``, it first drops rows that are missing in both vectors.
- Added ``iciktArray(dataArray, globalNA=None, type="global")``. It
  replaces ``globalNA`` values with NaN in the caller's array, runs
  ``iciKT()`` in a multiprocessing pool on every ordered pair of columns,
  including each column with itself, prints the results, and returns the
  correlation and p-value matrices.
- Added a docopt command line, run as ``python icikt.py iciktArray
  <dataFilePath>``, with ``--mode``, ``--data-format`` (``csv`` or
  ``tsv``), and ``--replace``.
- Added the README, Sphinx documentation with a user guide, API
  reference, and tutorial, a test script with sample data, and the
  Modified Clear BSD license. Requires NumPy 1.18.2, SciPy 1.4.1, and
  docopt 0.6.2 or later.
