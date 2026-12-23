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

- Removed ``icikt()``, ``iciktArray()``, and ``leftCensorTest()`` in
  favor of ``ici_kt()``, ``ici_kendalltau()``, and ``test_left_censorship()``.
  Pass options by name and rename the keywords: ``globalNA`` to ``global_na``,
  ``scaleMax`` to ``scale_max``, ``diagGood`` to ``diag_good``,
  ``chunkSize`` to ``chunk_size``, ``includeOnly`` to ``include_only``,
  ``nProcess`` to ``workers``, and ``sampleClasses`` to ``sample_classes``.
  ``workers`` accepts a positive integer or ``"all"`` but not integer
  strings. ``ici_kt(x, y)`` drops jointly missing features, so pass
  ``perspective="global"`` to reproduce ``icikt(x, y)``.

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

- ``ici_kt()`` returns an ``ICIKtResult`` and ``ici_kendalltau()`` returns
  an ``ICIKendallTauResult`` instead of a tuple. Both results expose
  ``pvalue``, ``tau_max`` (R's ``taumax`` for matrices), and ``completeness``.
  Read ``tau`` for a pair and ``cor`` and ``raw`` for a matrix.
  The new boolean ``compared`` matrix is true for each compared
  pair. It distinguishes the zeros left for skipped pairs, as in R, from
  measured zeros. Pair statistics are Python floats. The matrices no longer
  share storage, so with ``scale_max=False``, changes to ``cor`` leave
  ``raw`` intact.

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

- With ``diag_good=True``, the default, the diagonals now match R. The
  ``raw`` diagonal holds the same relative observed counts as the output
  diagonal, even when scaling is enabled, and the ``tau_max`` diagonal is
  one. Both used to be zero, except that the raw diagonal held the
  relative counts when scaling was disabled. ``icikt ici-kendalltau`` writes
  the new diagonals to ``corrArray.csv`` and ``tMaxArray.csv``. To compute
  actual self-comparisons, pass ``diag_good=False``, or ``--diag=False``
  on the command line. To use only computed values, select entries where
  ``compared`` is true, for example ``matrices.raw[matrices.compared]``.

- Moved dependency declarations from ``requirements.txt`` to ``pyproject.toml``.
  Raised the minimum versions of NumPy to 2.0 and Cython to 3.0.10. To
  install from a checkout, run ``python -m pip install .``
  in place of ``pip install -r requirements.txt``.
- Removed import-time compilation and the empty ``icikt.kendall_dis``
  fallback. If the compiled extension cannot load, icikt now raises an
  ``ImportError`` with rebuild instructions. From a source checkout, run
  ``python -m pip install -e .`` before importing icikt.
- Fixed the left-censoring test applying each class label to the preceding
  column and wrapping the first label to the last column. Rerun grouped
  analyses with labels in column order. Remove any manual shift used to
  compensate for this bug. Per-class counts now follow the order in which
  classes first appear. The default single-class analysis is unchanged.
- Fixed spurious correlations when either sample consists entirely of
  NaNs. Both perspectives now return NaN for tau-b, its p-value, and
  maximum tau without warning. Checked both argument orders against
  ``ICIKendallTau`` 1.2.21 and added regression tests for vectors and
  matrix columns.
- Fixed ``--include`` and NumPy scalar indices silently selecting every
  pair. Use ``--include=1`` or ``include_only=1`` to compare the second
  sample with the others. Negative indices count from the end. Python
  1.x also ignored lists, arrays, and tables. In 2.0,
  ``include_only=[1, 3]`` restricts comparisons to pairs involving the
  second or fourth sample. Omit the option to compare all samples.
  Invalid indices now fail before filtering or starting workers.
- Fixed false ties between missing values and large observations in
  ``ici_kt()``. NaNs now share a rank below every observation, even when
  subtracting 0.1 from the minimum would round back to the minimum.
  Ranking preserves distinct large integers, adjacent floats, and
  infinities. It leaves input vectors unchanged and accepts read-only
  and strided views.
- Fixed floating-point markers matching multiple adjacent large integers.
  Markers are now compared with signed and unsigned integer matrices
  without converting observations to floating point.
- Fixed ``ici_kt()`` and ``ici_kendalltau()`` silently treating misspelled
  perspectives as global. Both functions now use the same validation
  as the CLI's ``--mode`` option and raise ``ValueError`` before filtering
  or starting workers. Pass ``perspective="global"`` to keep jointly
  missing features or ``perspective="local"`` to drop them. Matrix calls
  validate the perspective once for all selected pairs.
- Moved array checks out of the pair calculation. ``ici_kt()`` and
  ``ici_kendalltau()`` now raise ``TypeError`` for inputs other than
  integer or floating-point NumPy arrays or labeled tables. For binary
  data, use ``values.astype(int)`` and pass ``global_na=()`` to
  ``ici_kendalltau()`` if zero is an observation.
  ``test_left_censorship()`` requires floating-point values. Pass
  ``data.astype(float)`` for integer data.
- Fixed ``ici_kendalltau()`` silently enabling scaling or relative diagonals
  when passed the string ``"False"``. Both options now require Python or
  NumPy boolean scalars. Other types raise ``TypeError`` before filtering
  or starting workers. Use ``scale_max=False`` and ``diag_good=False`` in
  Python. The shared validator still accepts the case-sensitive strings
  ``True`` and ``False`` for the CLI's ``--scale`` and ``--diag`` options.
  The API reference distinguishes ``bool`` from ``numpy.bool_`` in both
  parameter annotations.
- Fixed ``ici_kendalltau()`` and ``test_left_censorship()`` accepting
  booleans, nested lists, and other invalid missing markers. Both validate
  the entire ``global_na`` iterable before masking and identify invalid
  entries by position. Use ``global_na=[0]`` to mark zero or
  ``global_na=()`` to disable replacement. The shared validator also
  parses ``--replace`` for both CLI commands, preserving
  ``--replace=None`` and ``--replace=``.
- Validated one nonmissing class label per sample before replacing
  missing values. Pass a one-dimensional NumPy array to ``sample_classes``
  or one headerless CSV row or column of labels to ``--samples``.
  The CLI now treats ``#`` as part of a label and rejects blank records.
  Remove comments and blank lines from existing class files. For
  example, change ``1,1,2,2 # groups`` to ``1,1,2,2``.
- The CLI now rejects unknown matrix entries that previously became
  NaN silently. Empty fields and ``NA`` still read as NaN.
  Declare other missing tokens with ``--na-value``. Use local UTF-8 files
  and remove blank lines and ``#`` comments. Quoted numbers now retain
  their values. Numeric overflow raises an error. Explicit positive
  and negative infinities remain valid.
- ``ici-kendalltau``, ``correlate`` and ``pairwise-completeness`` now
  refuse to overwrite existing CSV files, matching ``rank-order``.
  Choose a fresh ``--output`` prefix for each analysis. Different
  commands can share output names such as ``compared.csv``.
- ``icikt ici-kendalltau --nprocess`` now rejects values other than positive
  integers and ``all`` and exits with status 1. It previously warned and
  used one worker.
- Removed ``icikt.utility.setupMissingMatrix()`` and
  ``icikt.left_censorship.calcMatrixMedians()``. The package namespace
  exported neither helper. Analyses still read markers from ``global_na``.
  To build the same mask directly, combine ``numpy.isnan(data)`` for NaN,
  ``numpy.isinf(data)`` for either infinity, and ``data == marker`` for
  each finite marker. To keep ignoring NaNs as ``calcMatrixMedians()``
  did, use ``icikt.calculate_matrix_medians(data, na_rm=True)``.
- ``test_left_censorship()`` no longer replaces missing markers with NaN
  in the caller's matrix, and it now accepts read-only arrays. Code that
  relied on the replacement can build the same matrix explicitly.

  .. code:: python

     # With the default markers: NaN, both infinities, and zero
     result = icikt.test_left_censorship(data)
     data = numpy.where(numpy.isinf(data) | (data == 0), numpy.nan, data)

- ``ici_kendalltau()`` raises ``ValueError`` when explicit ``include_only``
  pairs compare a sample with itself while ``diag_good=True``, counting
  negative indices from the end. The relative diagonal used to replace
  the computed value silently. To compute self-comparisons, pass
  ``diag_good=False``. Otherwise remove them from the selection.

  .. code:: python

     # Self-comparison of sample 1 together with the pair (0, 2)
     result = icikt.ici_kendalltau(
         data, include_only=([0, 1], [2, 1]), diag_good=False
     )

- Renamed the ``icikt.methods`` and ``icikt.left_censorship`` modules to
  private modules. Import the supported functions and result types from
  ``icikt``, which lists them in ``__all__``. The command-line entry point
  is unchanged.

  .. code:: python

     # 1.x
     from icikt.methods import icikt as pair_correlation

     # 2.0
     from icikt import ici_kt as pair_correlation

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

- Replaced the ``icikt.c_kendall_dis`` extension and its
  ``kendall_dis()`` function with the private ``icikt._discordance``
  module. Use ``icikt.ici_kt()`` for pair statistics.

- ``test_left_censorship()`` returns a ``LeftCensorshipResult`` instead of
  SciPy's binomial test result and a list of
  ``(trials, successes, class_label)`` tuples. Read the pooled
  ``trials``, ``successes``, and ``pvalue`` by name. ``class_counts``
  maps each class label to its trials and successes, in order of first
  appearance. Without trials, including data without missing values, the
  p-value is NaN. Version 1.x raised ``ValueError`` with SciPy 1.13 and
  returned NaN with later versions. R returns NULL for complete data and
  fails in ``binom.test()`` otherwise. For the proportion and its
  confidence interval, install SciPy and pass it the counts.
  ``icikt left-censor`` prints the new result.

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

Added
~~~~~

- Added the 2.0.0 roadmap to ``TODO.rst`` in development order.
- Mapped all 16 exports and both example datasets in R's
  ``ICIKendallTau`` 1.2.21 to Python use cases and acceptance checks.
  Reproduced discrepancies in the R package and drafted issue reports.
- Recorded how the 1.7.1 Python API and CLI handle inputs and report
  results. Measured time and memory use from import through file output,
  including ranking, pair counting, inference, and worker startup.
  Identified incorrect results in global missing-value handling and
  normalization for large inputs.
- Added ``CONTRIBUTING.rst`` with instructions for editable installs,
  extension rebuilds, coding and testing, issue reports, Conventional
  Commits, pull requests, and releases.
- Started ``CHANGELOG.rst`` with the 1.7.x release history and an
  ``Unreleased`` section for all completed work, including internal changes.
- Added a regression test for the rebuild instructions shown when the
  compiled extension is missing.
- Added a README table showing platform coverage and the dependencies
  for installation and source builds.
- Added the ``dev`` extra for testing, linting, and packaging and the
  ``docs`` extra for building the documentation.
- Configured Ruff to check all stable rules for Python 3.10, sort
  imports, and enforce module aliases. Pinned the supported Ruff series
  and documented exceptions for package code, tests, and Sphinx.
- Added ``cython-lint`` to the ``dev`` extra and configured it to check
  Cython sources for absolute imports and an 80-column line limit.
  Fixed spacing and wrapped a comment in the discordance counter.
- Added the missing modified Clear BSD license headers to the Python
  package, tests, and build script, including icikt's citation clause.
- Added a CI job that runs Ruff and ``cython-lint`` alongside the test
  matrix on pull requests targeting ``main``, pushes to ``main``, and
  manual runs.
- Added opt-in Cython line tracing, including code that runs without the
  GIL. Declared coverage.py and Cython as direct dependencies of the
  ``dev`` extra, documented how to rebuild for coverage, and excluded
  local coverage data and XML reports from Git.
- Added offline comparisons with ``ICIKendallTau`` 1.3.1 for global and
  local correlations on vectors and matrices, and for left censoring.
  The tests check counts, observation masks, and NaN positions exactly
  and use explicit tolerances for floating-point results. Included the
  fixtures and their standalone R generator in the source distribution.
- Added an independent pair counter to the test suite. Checked concordant
  and discordant pairs, marginal and joint ties, tau-b, maximum tau, and
  completeness against hand-worked examples. Compared both coefficients
  with ``ici_kt()`` on 820 exhaustive and 128 seeded random cases per
  perspective. Extended the shared R fixture to check completeness.
- Checked symmetry, joint row permutations, and strictly increasing
  transformations of observed values in both perspectives. Verified
  ``abs(tau) <= tau_max <= 1`` for defined coefficients in the exhaustive
  and randomized comparisons.
- Prototyped direct pair and matrix calls, immutable options, named
  results, and reusable sample ranks for 2.0. Measured copying and
  preparation costs for full and selected comparisons. Checked how input
  edits affect cached data and verified that results remain usable after
  cache release and worker shutdown. The public API is unchanged.
- Added ``ici_kt()``, ``ici_kendalltau()``, and ``test_left_censorship()``
  with the names and keywords of the corresponding functions in R's
  ``ICIKendallTau``. Options after the data are keyword-only. As in R,
  ``ici_kt()`` defaults to the local perspective and ``ici_kendalltau()``
  to the global perspective. ``ici_kendalltau()`` sets the worker count
  with ``workers`` and raises ``ValueError`` for any worker string other
  than ``"all"``. Pytest does not collect ``test_left_censorship()``
  when it is imported into a test module. The CLI runs these functions
  with unchanged defaults.
- Added ``method``, ``alternative``, and ``continuity`` to ``ici_kt()``
  and ``ici_kendalltau()``. ``method="asymptotic"`` always uses the normal
  approximation, as R does. ``method="exact"`` always uses the permutation
  distribution of the score and raises ``ValueError`` for samples with
  ties. The default ``"auto"`` keeps the 1.x choice of the exact test for
  samples without ties of up to 33 features or with at most one concordant
  or discordant pair. ``alternative`` takes ``"two-sided"`` (R's
  ``"two.sided"``), ``"less"``, or ``"greater"``. ``continuity=True`` moves
  the score one unit toward zero before the asymptotic test, as in R. It
  is rejected with ``method="exact"`` and ignored when ``"auto"`` selects
  the exact test. The defaults leave results unchanged. Pass
  ``method="asymptotic"`` to reproduce R's p-values. Error messages for
  invalid choices now list the accepted values.
- Added support for labeled tables with one sample per column, such as
  pandas and polars DataFrames, in ``ici_kendalltau()`` and
  ``test_left_censorship()``. Any object with ``columns`` and ``to_numpy()``
  works without adding a dependency. ``ici_kt()`` accepts labeled vectors
  such as pandas Series and rejects two vectors whose feature labels
  differ, for example after reordering. ``ici_kendalltau()`` results gain
  ``samples``, which holds the column labels of a table or the column
  positions of an array. For a table, ``include_only`` selects samples
  by label even when the labels are integers. A missing label raises
  ``KeyError``, and a table that repeats a sample label raises
  ``ValueError``. Added pandas to the ``dev`` extra for these tests.
- Tested that each error raised to clarify another keeps the original
  exception as its cause, including label lookups, worker counts, markers,
  and the command-line parsers.
- Evaluated feature- and sample-specific detection limits on R's
  ``yeast_missing`` and ``missing_dataset``. Per-sample limits already
  agree with ICI, which ranks every missing value below the observed values
  in its sample. Treating each gene's smallest observed count as its
  limit changed yeast correlations by at most 0.0012. Neither dataset
  records actual limits, so 2.0 adds no limit options. Mark values below
  known limits as NaN before the analysis. NaN is always missing, so this
  needs no precedence rules with ``global_na``.
- Checked exact p-values against every ordering of six ranks, and the
  five-observation example against both 7/30 and the asymptotic value
  of about 0.141645. Checked automatic selection at 33 and 34 features
  and for orderings with at most one discordant or concordant pair.
  Extended the R fixture to compare each alternative with and without
  continuity correction. For tie groups of three or more in both samples,
  R's ``ici_kt()`` understates the variance, so these cases use base R's
  ``cor.test()`` as the reference.
- Shipped the ``py.typed`` marker so that type checkers use the package's
  annotations, and added the ``Typing :: Typed`` classifier. Tests resolve
  the annotations of every public function and result at runtime. They
  also check that defaults fall within the annotated choices, that options
  are keyword-only, and that ``__all__`` matches the public names. mypy
  2.5 accepts typical calls and rejects misspelled options and fields.
- Checked that both matrix analyses leave strided, read-only, and
  Fortran-ordered inputs unchanged over repeated calls, and that
  comparisons reusing a column in either order match ``ici_kt()``.
- Added comparisons with R's relative diagonals, with and without scaling,
  to the offline ``ICIKendallTau`` fixture.
- Measured the cost of SciPy's public ``kendalltau()`` for exact p-values.
  Its validation and re-ranking add about 0.4 ms per pair, while the exact
  calculation takes 0.02 to 0.2 ms for 5 to 33 features. Exact pairs
  therefore take two to three times as long as asymptotic pairs.
- Extended the R fixture with a matrix containing zero, both infinities,
  and a custom marker. Tests compare it with R under the default, custom,
  and disabled markers in both perspectives, and check each marker type
  on integer and floating-point inputs.
- Specified the results for empty, single-feature, constant, and entirely
  missing samples. The tests also cover pairs emptied by local filtering,
  empty tables, and matrices without features, samples, or observed
  values. Undefined statistics are NaN, and these tests fail on any
  warning. The R fixture now includes an undefined selected pair and a
  matrix without observed values. The exhaustive pair checks require
  every defined pair to have a positive maximum tau, so scaling cannot
  divide by zero.
- Checked increasing and reversed samples of 65,537 and 100,000 features,
  which must give tau and maximum tau of exactly ±1 and one, and compared
  tie groups whose count product exceeds int64 with exact arithmetic.
- Established the complexity of the tau-b calculation. For arbitrary
  real inputs, n log n is a lower bound because the tie counts decide
  whether all values are distinct. The current pipeline meets it with
  O(n log n) time and O(n) space. Compared the Fenwick tree with
  merge-based inversion counting using independently written prototypes,
  checked against brute force on 72,904 cases. The Fenwick tree was
  fastest or within 10% up to one million untied features and 4 to 7
  times faster with ties, so the Cython rewrite will keep it. Counting
  takes about 14% of an ``ici_kt()`` call at 100,000 features and
  ranking about 70%.
- Tested the native discordance counter against the independent pair
  counter on every aligned pair of vectors of up to four features over
  NaN, 0, and 1, and on seeded samples of up to 400 features with and
  without ties. Tests also cover unequal lengths and buffers, and the
  Cython coverage build reaches every line of the counter.
- Extended the R fixture with censoring cases for several classes: a
  complete class, a sample without observed values, a wholly missing
  feature, and a singleton class without eligible trials. Tests compare
  the counts of each class and the pooled p-value with R. They also
  check that complete data and data without eligible trials give a NaN
  p-value where R returns NULL or fails. The censoring tests now fail on
  any warning.
- Added ``completeness`` to ``ici_kt()`` and ``ici_kendalltau()``. It is the
  fraction of retained features observed in both samples, or NaN for an
  undefined comparison. The local perspective excludes jointly missing
  features from the denominator. With ``diag_good=True``, each diagonal
  entry is the sample's unmarked count divided by the total number of
  features. The native counter reuses the sort orders to count complete
  features without another mask. Extended the independent pair checks
  and R fixtures to cover completeness in both perspectives and both
  diagonal modes.
- Added ``diagnostics=True`` to ``ici_kt()``. Read ``result.diagnostics`` for
  the retained and complete feature counts, concordant and discordant
  pair counts, marginal and joint ties, raw and adjusted scores, variance,
  z-score, and the method used for the p-value. Counts remain available
  when tau is undefined. Exact tests report the uncorrected score and
  use the permutation distribution for the p-value. The diagnostics
  reuse the native counts without a second comparison. Checked the counts
  by direct enumeration, the variance against all permutations of small
  tied samples, and the z-scores against R's ``cor.test()``.
- Extended ``ici_kendalltau(include_only=...)`` to lists and one-dimensional
  arrays of sample indices or labels. For example, ``[0, 2]`` selects every
  pair involving column 0 or 2, including their mutual comparison just
  once. Use ``([0], [2])`` for that pair alone. Repeated samples have no
  effect. An empty list starts no workers. The pair generator builds only
  the requested comparisons in full matrix order, appending the selected
  self-comparisons when ``diag_good=False``. Checked every subset of up to
  six columns in both diagonal modes and verified scaling against R.
- Added two-column NumPy arrays and tables to ``include_only`` for explicit
  pairs, one per row. A tuple of sequences now also accepts a single
  sample on either side paired with several partners. For example,
  ``([0], [1, 2])`` selects the same pairs as ``([0, 0], [1, 2])``.
  Verified both forms against R and tested empty selections and labels
  containing hyphens.
- Added ``pairwise_completeness()`` to count missing features and report
  the fraction of all features observed in both samples. The result
  includes sample labels, selected diagonals, and a ``compared`` mask.
  Only markers in ``global_na`` count as missing. Packed each sample's
  mask into bits to count shared gaps once without computing correlations
  or starting workers. Verified counts and fractions against R and
  tested how local filtering changes the denominator in ``ici_kendalltau()``.
- Added ``keep`` and ``run_time`` to ``ici_kendalltau()`` results.
  ``keep`` marks unmasked features in each sample before pair selection
  and local filtering. Reused the missing-value mask for this output
  and the relative diagonal. Checked it against R in both perspectives
  with default and custom markers. ``run_time`` measures comparison time
  in seconds, including worker startup and shutdown, and is zero for
  an empty selection.
- Added ``return_matrix=False`` to ``ici_kendalltau()`` and
  ``pairwise_completeness()``. The typed long tables identify each pair
  by ``s1`` and ``s2`` in input column order. They omit skipped pairs,
  preserve undefined values as NaN, and put diagonal rows last.
  ``compared`` distinguishes actual self-comparisons from relative
  diagonals. Built both tables without square result matrices and
  checked row order and statistics against R and the matrix results.
  Added type overloads for the two output formats and simplified
  the API reference to show one signature per function.
- Added ``cor_matrix_to_long()`` and ``long_to_cor_matrix()`` for
  labeled correlations. Full tables include every cell in column order.
  Square reconstruction mirrors only absent reverse pairs, preserving
  asymmetric values and explicit NaNs. Pass ``is_square=False`` for
  independent row and column labels. External tables use first-seen
  label order. Repeated ordered pairs raise ``ValueError``. Checked
  column order and triangular inputs against R and tested round trips
  with mixed labels, empty axes, and selected Kendall comparisons.
- Added ``kt_fast()`` for ordinary Kendall tau-b between two vectors or
  all pairs of sample columns. Matrix and long results include asymptotic
  p-values, observation counts, and elapsed comparison time. Both work
  with the reshaping functions. Reused the native pair counter in the
  calling process and computed the NaN mask once. Matched all four
  missing-value policies in R, including the effect of a missing value in
  an unrelated column. Honored ``alternative`` and ``continuity``, which
  R's ``kt_fast()`` ignored before 1.3.0. Verified all six combinations
  against ``stats::cor.test(exact = FALSE)`` with and without ties. For two
  untied observations, used the score variance of one as in ``ici_kt()``.
  ``kt_fast()`` in ICIKendallTau 1.2.21 returns NaN for this p-value.
- Added the internal Pearson coefficient and p-value calculation for
  ``cor_fast()``. Preserved differences between large integers and scaled
  floating-point samples before centering. Reused the fair-coin binomial
  probability to normalize the null density without SciPy. Checked all
  three alternatives against ``stats::cor.test()`` and extreme tails
  against high-precision references.
- Added the internal Spearman calculation for ``cor_fast()``. Averaged
  tied ranks and matched ``stats::cor.test()`` for all three alternatives
  with and without continuity correction. For untied samples, cached
  exact permutation probabilities through nine observations and used
  the AS 89 approximation from 10 through 1,290. Reused the Student t
  calculation for larger samples and for ties. Only that calculation
  uses the optional continuity correction.
- Added ``cor_fast()`` for Pearson and Spearman correlations between two
  vectors or selected pairs of sample columns. Both matrix and long
  results include coefficients, p-values, observation counts, selected
  pairs, and elapsed comparison time. Both work with the reshaping
  functions. Shared the four missing-value policies with ``kt_fast()``
  and verified that Spearman ranks and ties reflect the rows retained
  for each pair. Pairs with fewer than three observations keep their
  own counts and return NaN for both statistics. In ICIKendallTau 1.2.21
  such pairs can overwrite other pairs' counts or stop the calculation.
- Added ``calculate_matrix_medians()`` for numeric arrays and labeled
  tables. It returns column medians by default or row medians with
  ``use="row"``. As in R, NaNs propagate unless ``na_rm=True``. Empty
  rows and columns and those with no observed values give NaN without
  a warning. The censoring test shares the median calculation and
  continues to omit its configured missing markers and NaNs.
- Added ``add_uniform_noise()`` for reproducible simulations with an
  integer seed or a NumPy generator. As in ICIKendallTau, the noise
  is normal despite the name. Each column is a replicate centered on
  the input values or, with ``use_zero=True``, on zero. Standard deviations
  repeat in column order and zero deviations consume no random draws.
  The default of one replicate follows R's help. ICIKendallTau 1.2.21
  requires an explicit ``n_rep``.
- Added ``rank_order_data()`` and ``RankOrderResult`` to order features by
  decreasing median rank and samples by decreasing missing fraction
  within each class. Features missing throughout a class are excluded.
  Missing entries receive consecutive ranks before observed values,
  and tied observations share their average rank. Each class retains
  both matrices, labels, axis permutations, missing counts and median
  ranks, even with a single sample or no retained features. Added an
  R reference case for interleaved classes and ties.
- Added ``load_example()`` and ``ExampleDataset`` for offline access to
  both ICIKendallTau examples, with labels, sample classes, source credits
  and license notices. Reused the existing CSV for ``missing_dataset``
  and verified 1,520 successes in 1,900 trials. Preserved all values and
  labels from ``yeast_missing`` in a compressed NumPy archive. Added
  regression tests for the censoring counts and retained gene counts
  in both yeast classes.
- Recorded a serial performance baseline for 54 analysis calls and
  116 individual operations before further Cython optimization. Measured
  call overhead, copying, sorting, numerical work and result assembly
  separately on short and long vectors and three matrices. Checked the
  results against SciPy, R and direct calculations. Saved the reference
  outputs, repeated timings and peak traced allocations for comparison.
- Added ``ici_kendalltau(check_timing=True)`` and ``ICIKendallTauTiming``.
  Timed up to five distinct pairs from the full selection on one worker
  using the requested missing markers, perspective and inference options.
  Reported the sampled and total counts, elapsed seconds and estimates
  for serial and parallel comparisons. Empty selections give zero times.
  The check prepares only sampled columns and skips pool creation and
  result assembly. Estimates account for rank reuse, chunk sizes and
  worker limits. Days use 24 hours.
  With 6,887 features and 48 samples, the median serial estimate over
  five runs was 206 ms and the completed comparisons took 207 ms.
  With eight features and 200 samples, the estimate was 81 ms and the
  comparisons took 16 ms. Parallel estimates exclude pool startup and
  transfer costs. For 20,000 features and 60 samples, the four-worker
  estimate was 254 ms and the completed run took 676 ms.
- Added ``enable_logging()``, ``disable_logging()``, ``log_message()`` and
  ``show_progress()``. File logging and progress on standard error are
  independent and off by default. Re-enabling logging without a path
  appends to the previous UTF-8 log. Changing files closes the old
  handler only after the new file opens successfully.
  Correlation and completeness analyses report completed pairs after
  each batch in the calling process. Timing checks report the number of
  sampled pairs. The comparison timers exclude logging, and the package
  leaves the application's root logger unchanged. Verified that all
  2,000 messages from eight threads appeared exactly once across four
  log files while switching destinations.
- Added ``log_memory()`` and opt-in system memory reporting with
  ``enable_logging(memory=True)``. The calling process reads Linux
  ``/proc/meminfo`` after each comparison batch, outside the comparison
  timer. Active RAM at or above 95% or swap usage at or above 70%
  triggers a warning. Systems without swap still report RAM usage.
  If neither measurement is available, logging warns once and skips
  further checks until memory reporting is enabled again. Disabling
  logging or reopening the log without ``memory=True`` stops the checks.
- Added ``--method``, ``--alternative``, and ``--continuity`` to
  ``icikt ici-kendalltau``. The command uses the same p-value defaults
  and validation as ``ici_kendalltau()``. The shared error message now
  names both the exact test and continuity correction when they
  conflict. The CLI checks this before reading the input. All 60
  matrices exported for a four-sample dataset across the 15 valid
  combinations of these options matched the Python results exactly.
  Ties in an exact test stopped a parallel run before it wrote any
  matrices.
- Added ``icikt ici-kendalltau --check-timing``. Both CLI entry points
  print the six fields of ``ICIKendallTauTiming`` as one JSON object on
  standard output. The estimate uses the selected pairs, inference
  settings, worker limit, and chunk size. The command rejects
  ``--output`` during a timing check. Verified that a single column
  gives zero comparisons and 100,000 columns sample five of
  4,999,950,000 pairs.
- Added ``icikt correlate`` for Pearson (the default), Spearman, and
  ordinary Kendall correlations. Both CLI entry points call
  ``cor_fast()`` or ``kt_fast()`` with the Python inference defaults.
  Only NaN counts as missing by default. ``--replace`` marks additional
  values before applying ``--use``. Pearson and Spearman accept a
  zero-based column index with ``--include``. Kendall compares all pairs.
  Shared the method and missing-value policy validation with Python,
  including support for unique policy prefixes.
- Shared matrix output between ``correlate`` and ``ici-kendalltau``.
  ``correlate`` prints coefficients, p-values and observation counts,
  followed by the selection mask for Pearson and Spearman. With
  ``--output``, it writes one CSV per statistic, preserving floating-point
  precision and writing counts and selection flags as integers. Compared
  120 combinations of method, missing-value policy, alternative,
  continuity correction and column selection on a seven-sample dataset.
  All 456 exported matrices matched the Python results exactly.
- Added ``icikt pairwise-completeness`` to run ``pairwise_completeness()``.
  Both CLI entry points print missing counts, completeness fractions,
  and the selection mask, or save them as separate CSV matrices with
  ``--output``. The command shares the Python defaults, counts jointly
  missing features once, and accepts custom or empty marker lists with
  ``--replace``. Use ``--include`` to select pairs involving one column.
  Verified both launchers against the Python API on ``missing_dataset``
  and checked counts and fractions for 18,528 pairs across two batches
  against an independent NumPy calculation.
- Added ``icikt rank-order`` to run ``rank_order_data()`` within each
  sample class. Tables retain the original feature and sample positions,
  missing counts and median ranks in display order. Empty classes keep
  their sample headers. ``--output`` writes a class index and numbered
  CSV files in order of first appearance. Rank exports preserve existing
  files and remove newly created files if a write fails.
- Shared ``--samples`` parsing between ``rank-order`` and ``left-censor``.
  Checked both CLI entry points against the Python API with default and
  custom markers, interleaved classes, ties and all-missing features.
- Added text class labels to ``rank-order`` and ``left-censor``. The
  default ``--sample-type=auto`` reads numeric files as before and
  keeps mixed labels as text. Use ``--sample-type=text`` to preserve
  numeric codes or ``--sample-type=numeric`` to enforce numeric input.
  Both commands read quoted UTF-8 CSV records, accept an optional
  byte order mark, and retain gzip and bzip2 support. Invalid labels,
  missing or extra entries, and malformed CSV records now report
  the class file and the offending row, column, or line.
- Both commands encode redirected results in UTF-8 so that text labels
  survive even when the default output encoding cannot represent them.
  Rank tables use standard CSV line endings to preserve carriage
  returns inside quoted labels on older Python versions. Verified
  Unicode, commas, quotes, and embedded line breaks with the
  subprocess output encoding set to Windows-1252.
- Checked both launchers on ``yeast_missing`` with numeric classes and
  with the original ``snf2`` and ``wt`` labels. Both matched the API's
  ordered values and feature statistics for all 6,880 retained genes
  in the SNF2 deletion strain and 6,881 in the wild type. Both also
  reproduced the left-censoring results.
- Added repeatable ``--na-value`` to all five commands. The reader
  matches whole fields after trimming whitespace and converts them
  to NaN before applying the command's numeric ``--replace`` policy.
  Checked each command against equivalent numeric input. With all
  100 missing entries in ``missing_dataset`` encoded as quoted text,
  both installed launchers reproduced all 11 matrices from the ICI
  Kendall, Pearson and pairwise completeness calls.
- Added ``--header`` for sample names and ``--feature-names`` for feature
  names to all five CLI commands. Either axis can be labeled separately.
  The reader preserves names as text, including leading zeros and
  missing-value tokens. Blank names and duplicate sample names report
  their original file coordinates. A lightweight table passes labels
  and the numeric buffer to the Python API without copying the values.
- With ``--header``, ``--include`` selects an exact sample name. Without
  it, sample positions still start at zero and exclude the feature
  column. Rank tables retain names through class grouping, filtering
  and sorting. Tested both launchers with quoted TSV names and checked
  named selections against the corresponding positional selections.
- Verified both installed launchers against the Python API using the
  original header of ``missing_dataset.csv``. All 14 matrices matched
  across ICI Kendall, Spearman, ordinary Kendall and pairwise
  completeness. With a compressed TSV of ``yeast_missing``, both
  launchers reproduced the censoring result and every retained gene
  name, sample name, feature statistic and ordered value in both classes.
- With ``--header``, ``ici-kendalltau``, ``correlate`` and
  ``pairwise-completeness`` now save sample names in the first row and
  column of each CSV matrix, with an empty top-left field. Names keep
  their input order and text, including leading zeros, commas, quotes
  and line breaks. Filenames, numeric precision and ``nan`` for undefined
  values are unchanged. Printed matrices and exports without ``--header``
  remain unlabeled. To read a named matrix back into icikt, pass
  ``--header --feature-names``. Tested that each named matrix contains
  the same numeric fields as its headerless counterpart.
- Added ``--long`` to ``ici-kendalltau``, ``correlate`` and
  ``pairwise-completeness`` for one CSV row per selected pair. The
  columns and row order match the Python tables returned with
  ``return_matrix=False``. The ``s1`` and ``s2`` columns hold sample names
  with ``--header`` and zero-based positions otherwise. ``--output`` saves
  the table as ``pairs.csv`` with the given prefix, refuses to overwrite
  an existing file and removes a partial one. Without it, the table
  goes to standard output in UTF-8 with the same precision and ``nan``
  encoding. Progress messages stay on standard error. The default
  matrix output is unchanged.
- Compared the vector functions, matrix functions and commands with icikt
  1.7.1, and the functions also with SciPy 1.18.1 and ICIKendallTau
  1.2.21, on identical inputs with single-threaded BLAS and 12 logical
  CPUs. Statistics agreed to within 1e-10 in all 28 cases, and 2.0 had
  the lowest median time in each. For all 4,560 pairs of samples in
  ``yeast_missing``, ICI Kendall took 0.9 seconds with one worker,
  compared with 9.6 for 1.7.1, 6.4 for a loop over SciPy's
  ``kendalltau()`` and 15.7 for R. The whole command took 1.4 seconds
  instead of 11.0, and 1.0 instead of 4.3 with four workers. A command on
  100 features and four samples took 0.17 seconds instead of 1.6. The
  comparison excluded 1.7.1 above 77,936 features, where an integer
  overflow makes its coefficients wrong. It also excluded R's Kendall
  functions above 65,536 features or with 1,024 or more ties, and R's
  p-values if both samples have at least three equal or missing values.
- Measured single pairs from 128 to 524,288 features with random, sorted,
  tied and missing values. Pearson time grew linearly and rank
  correlations as ``n log n``. Long vectors needed at most about 64
  bytes of traced memory per feature. Exact p-values took time
  proportional to ``n³``, about 1.6 seconds for 2,048 features. With eight
  selected pairs, a thousand times as many samples (100,000 instead of
  100) took at most 160 times as long, and memory grew linearly. A new
  test checks that such selections never allocate space for every pair.
- Measured worker scaling. Four workers analyzed ``yeast_missing`` 1.9
  times as fast as one, and more workers added little. With 50
  features and 200 samples, one worker was the fastest at 26 ms. One pair
  per task added about 0.3 ms per pair, which the automatic chunk size
  avoids. The defaults are unchanged.
- Added a command-line reference with the input and output files, examples
  and options of each command. The options come from the parser, so they
  match ``icikt COMMAND --help``. Moved the command details there from the
  tutorial. Linked standard library and some NumPy types in the API
  reference to their documentation. Removed the user guide page, which
  repeated the README, and a broken module index link. Pull requests now
  build the documentation and run its examples.
- Rewrote the README around the assumptions of the method, installation and
  short examples for vectors, matrices and the command line. Listed the
  matrix result fields and the remaining functions with their commands.
  Moved the detailed examples to the tutorial, where they run as doctests,
  and the full license to its own documentation page. The license is
  unchanged.
- Added generated tables of contents to the README, tutorial and API
  reference.
- Added a tutorial on analyzing data with missing values. It applies known
  detection limits, checks the example datasets for left censoring,
  locates missing values by rank, and compares the two perspectives. It
  explains scaling, completeness, p-values and the default diagonal, and
  warns that a small p-value does not show that every missing value is
  censored. The examples run as doctests.
- Added a guide for migrating from 1.x to 2.0. It lists the analyses whose
  results change, shows Python calls and commands for both versions, and
  explains how to compare saved results. Ran its examples with 1.7.1 and
  2.0. Apart from the grouped censoring counts, which 1.x computed with
  shifted labels, their statistics agreed to within 1e-10.
- Releases now include wheels for Python 3.10 through 3.15 on Linux
  (x86-64 and ARM64), macOS (Intel and Apple silicon) and Windows (x86-64
  and ARM64), so installing icikt there no longer needs a C compiler.
  Windows ARM64 wheels start at Python 3.11, since NumPy has none for 3.10.
  Alpine and other musl systems still build from source. Removed debug
  symbols from the Linux wheels, which reduced them from 7.4 to 3.4 MB.
- Each wheel passes the full test suite in an environment without Cython
  that allows no package to be built from source. The source distribution
  is installed and tested with the test files it contains. Added tests for
  the type marker and license notices of the installed package. The build
  also runs when a change touches the packaging files.
- Checked every export and both datasets again with ``ICIKendallTau``
  1.3.1. Compared random calls to each statistical function, vectors of
  70,000 features, samples with thousands of ties, and the examples from
  both R vignettes. The results agree apart from documented differences,
  such as NaN for Pearson and Spearman pairs with two observations. R
  still understates the Kendall variance if both samples have at least
  three equal or missing values, so those p-values were checked against a
  direct calculation. The regenerated R fixtures are unchanged except for
  the version.

Changed
~~~~~~~

- Replaced ``docopt`` with the standard library's ``argparse`` and removed
  the dependency. NumPy is now the only runtime requirement. Each
  subcommand has its own help, defaults, and validation. The parser
  rejects abbreviated options and options for another command.
- Resolved explicit pairs to column positions before starting workers.
  Each unordered pair is now compared once in full matrix order, even
  when repeated, reversed, or specified using negative indices. Explicit
  self-comparisons come last. Mixed Python sequences now preserve boolean
  values during validation so they cannot silently select column 0 or 1.
- Updated package metadata with authors, maintainer, project links, and
  classifiers for CPython 3.10 through 3.15. Declared icikt's license as
  ``LicenseRef-Modified-Clear-BSD`` and retained the full license text,
  including the citation requirement.
- Restricted package discovery to ``icikt`` under ``src`` and excluded the
  generated C source and Git placeholder from wheels.
- Replaced Git-derived versions with ``icikt.version.__version__`` for
  distribution metadata, the Python API, the CLI, and Sphinx. Builds and
  imports now work without Git metadata or setuptools-scm. Added checks
  for the expected version and explicitly included project documents,
  tests, and fixtures in source distributions.
- Moved Cython to the isolated build environment and dropped SciPy from
  the build requirements. Wheels run without Cython or a C compiler.
  Updated the installation instructions and configured Sphinx to use
  the installed package.
- Moved Sphinx and its theme out of the default installation. Updated
  the contributor instructions and CI workflows to use the new extras.
  Removed the deprecated theme lookup, an unused static directory
  setting, and a duplicate label in the rendered documentation.
- Normalized tracked text files to LF with a final newline. Configured
  Git to check out Windows batch files with CRLF.
- Configured Black for 80 columns and formatted the Python package,
  tests, build script, and Sphinx configuration.
- Standardized imports and aliases across the package, build script,
  and tests. Made public re-exports explicit and replaced ``typing.List``
  with the built-in ``list`` in missing-value annotations.
- Standardized internal names for missing values, tie counts, shared
  memory, and results across the package, CLI, and tests. CLI output
  filenames are unchanged.
- Completed Python function annotations across the package, CLI, and
  tests. Specified NumPy input and result types, shared-memory worker
  arguments, and the scalar and paired column selections accepted by
  ``include_only``. Removed an unreachable branch that would have dropped
  class labels from the left-censoring counts.
- Rewrote Python docstrings in Google style and enabled Napoleon in
  Sphinx. The API reference now covers the package-level functions
  and omits multiprocessing helpers. Documented missing values, ties,
  matrix scaling, and the sample classes of ``test_left_censorship()``.
  Updated CLI help to show the installed ``icikt`` command.
- Expanded the module docstrings of the package to describe what each
  module does and how the others use it. Every Python function in the
  package, including private and nested ones, now documents its arguments,
  return value and errors.
- Shared input format and missing-marker parsing between CLI commands.
  Switched option diagnostics to deferred logging and replaced shell-based
  error tests with assertions on stderr, stdout, and exit status.
- Documented exit status in CLI help and switched the remaining CLI
  smoke tests to subprocesses without a shell. Tested successful output
  with missing markers disabled, failures in both analyses, and a failed
  CSV write.
- Replaced vector smoke tests with checks for the effect of jointly
  missing features on tau-b, the p-value, and maximum tau. Added tests
  for invalid shapes, unequal lengths, empty vectors, and constant ranks.
- Built explicit sample pairs directly from ``include_only`` without first
  generating every column combination. Checked that each pair has one
  worker result and tested the contents of all four output matrices.
- Replaced the routine 1,500-column TSV test with a three-sample case
  that checks all four CSV matrices in a temporary directory. Kept the
  1,124,250-pair workload as a manual benchmark and configured CI to
  report the ten slowest test durations.
- Configured pytest to discover tests under ``test``, summarize non-passing
  results, and treat deprecation and pending deprecation warnings from
  ``icikt`` as errors. Shared local CSV paths across API and CLI tests so
  they work from any directory, including with pytest-xdist. Gave CLI
  cases readable IDs, passed arguments separately, and moved the version
  check alongside the other installed-command tests.
- Scoped shared memory to each ``ici_kendalltau()`` call. Workers attach once
  and rank private copies of the selected columns. Added tests for
  concurrent calls, shared input preservation, setup errors, and
  interruption during computation.
- Expanded the shared CI and release test matrix to Python 3.10 through
  3.15 on Linux and 3.10 and 3.15 on macOS and Windows. Added a Linux
  3.10 run with NumPy 2.0.0 and SciPy 1.13.0 alongside the runs with
  current compatible versions. Updated the README to match.
- Centralized installation under the selected Python interpreter and
  updated the checkout and Python setup actions. Pinned the retry action
  and reduced installation attempts from ten to five. Each job checks
  installed dependencies and verifies that the compiled extension loads.
  A failure leaves other matrix jobs running.
- Moved coverage collection from the compatibility matrix to a dedicated
  Linux job on Python 3.14. Enabled branch coverage, CLI subprocess and
  multiprocessing worker tracking, and missing-line reports. Configured
  separate Codecov uploads for Python and Cython.
- The coverage job now fails unless every Python line and branch is
  covered, including code that runs in the command and in workers.
  Workers record coverage once instead of through two nested collectors.
  Coverage.py could print their state to the output of a command under
  test and fail it. The tests also reach every Cython line. The number
  formatter now returns after freeing its buffers, since tracing missed
  that cleanup before.
- The release workflow now builds the package once and uploads the same
  files to TestPyPI and PyPI. Previously each index received its own
  build, so the files on PyPI had not been tested. Before testing, the
  workflow waits up to 15 minutes for each index to list the release
  and compares the served files with the build. The 1.7.0 release failed
  because the tests started before PyPI listed it.
- Releases stop before any upload if the tag does not match the version in
  the package and ``CITATION.cff``, or if the changelog has no dated
  section for it. Tests of a release install the built files, take
  dependencies and build requirements only from PyPI, and fail if they
  would import icikt from the checkout.
- PyPI uploads now use trusted publishing with attestations instead of an
  API token. A maintainer must register the workflow on PyPI before the
  next release.
- Removed four corrections from the number formatter that no float64
  value can reach, as an exact check of every binary exponent showed.
  Written values are unchanged. Added tests at each power of two and for
  text too large to allocate.
- Replaced the remaining matrix and CLI smoke tests with checks for all
  four correlation matrices, missing markers, worker warnings, and
  failures. Passed unprocessed missing values through the public API.
  Verified class labels, trial and success counts, and the one-sided
  binomial p-value for 1,520 successes in 1,900 trials.
- Separated worker configuration, process pools, and shared memory from
  correlation calculations. The pool rejects arrays containing Python
  objects, including those embedded in structured data types. Verified
  that repeated and reversed pairs return results in request order even
  when a comparison modifies its copies of both columns.
- Centralized the API and CLI defaults for missing markers, perspective,
  scaling, diagonal values, chunk size, and worker count. Replaced the
  mutable default marker lists with an immutable tuple. The CLI help
  now uses the same defaults as the Python functions. All default
  values are unchanged.
- Moved missing-value handling, the tau-b calculation, pair selection,
  and result matrix assembly out of ``icikt.methods`` into separate
  private modules. ``ici_kt()`` and ``ici_kendalltau()`` validate their
  arguments and combine these steps. File input and output remain in
  the CLI. Results are unchanged. Tested that
  local preparation keeps integers beyond floating-point precision
  distinct and leaves the input unchanged.
- Rewrote the discordance counter in Cython from the definition of a
  discordant pair instead of adapting SciPy's. It keeps a Fenwick tree
  over ``y`` ranks, without SciPy's cache-skipping layout, and documents
  how ties are excluded. SciPy's license notice moved to ``_kendall.py``,
  which still adapts the tie and variance calculations of
  ``scipy.stats.kendalltau()``. Counts are unchanged. Up to 100,000
  features the counter takes at most about as long as before, and up
  to 40% less. At 10 million untied features it is 1.4 to 2.8 times
  slower, which adds 7 to 14% to an ``ici_kt()`` call.
- Sped up each pair comparison without changing any result. Ranking
  now sorts only the observed values, because NumPy's fastest sort slows
  down when NaNs are present. The first of its two sorts no longer needs
  to be stable. P-values use ``scipy.special.ndtr()`` in place of
  ``scipy.stats.norm``, fewer temporary arrays are created, and NumPy
  inputs skip the protocol checks for labeled vectors. ``ici_kt()`` is
  2.1 to 2.8 times as fast up to 100 features, about twice as fast at
  1,000, 1.6 times at 10,000, and 17 to 27% faster from 100,000. With
  four workers, a matrix of 1,000 features and 200 samples took 2.7 s
  instead of 3.7 s, including about 1 s of pool startup. 208,992 seeded
  results matched the previous revision bit for bit.
- Removed explanatory comments from the Python sources and the Sphinx
  configuration. ``icikt.__all__`` is now sorted, so Ruff's sorting rule
  applies to it without a suppression.
- Exact p-values no longer call ``scipy.stats.kendalltau()``. The
  compiled extension sums the null distribution of the discordant count
  up to the observed count or its mirror image, whichever is smaller,
  in time proportional to the number of features times that bound and
  memory proportional to the bound. A comparison using the exact test
  took 0.081 ms instead of 0.60 ms at 10 features, 0.091 ms instead of
  0.76 ms at 33, and 0.18 s instead of 1.47 s at 1,000. With 100 pairs
  per task, a matrix of 200 samples with 20 features each took 1.5 s
  instead of 4.7 s. P-values agree with SciPy's within a relative
  1e-14 and with exact fractions within 2e-15 up to 60 features and
  8e-15 at 300. Of 208,992 seeded results, only 6,039 exact p-values
  changed, by at most 6e-15. With at most one concordant or discordant
  pair, 171 to 178 features now give subnormal p-values instead of
  zero. The ``method`` documentation of ``ici_kt()`` now states the
  cost of the exact test.
- Each comparison now ranks both samples, sums their tie groups, and
  counts discordant and jointly tied pairs in one native pass, which
  replaces the private ``count_discordant()``. A counter per rank finds
  the jointly tied pairs, so neither sort needs to be stable, and both
  use NumPy's fastest sort. Asymptotic p-values use ``math.erfc()`` in
  place of ``scipy.special.ndtr()``, so the Kendall module no longer
  uses SciPy. Inputs that do not hold float64 values are converted once
  per call. Floating-point values of at most double precision and
  integers of magnitude at most ``2**53`` convert exactly. Larger
  integers and extended precision values become dense ranks, which
  keeps their order. A float32 matrix therefore takes twice the shared
  memory.
  ``tau_b()`` took 0.018 ms instead of 0.124 ms at 10 features with 20%
  missing values, 0.090 ms instead of 0.255 ms at 1,000, and 0.84 ms
  instead of 1.5 ms at 10,000. It is 1.25 to 1.4 times as fast from
  100,000. ``ici_kt()`` is 3.9 times as fast at 10 features and 2.5
  times at 1,000. With four workers and 100 pairs per task, a matrix of
  1,000 features and 200 samples took 2.3 s instead of 3.3 s. With the
  default of one pair per task it took 5.8 s instead of 5.1 s, because
  task transfer dominates and slows down as tasks get shorter. Across
  208,992 seeded results, tau, its maximum, error messages, and exact
  p-values are unchanged. Asymptotic p-values moved by at most 5e-14.
  Against a 200-bit reference for the same z, ``math.erfc()`` erred by
  at most 1.8e-13 and ``ndtr()`` by 2.3e-13, both from rounding
  ``z / sqrt(2)``.
- ``ici_kendalltau()`` and the ``--chunk`` option now default to
  ``"auto"``, which splits the pairs into about 64 tasks per worker,
  instead of one pair per task. Sending a task costs about 0.2 ms, which
  outweighed comparisons of short samples. Results and their order are
  unchanged. With four workers, 19,900 pairs took 1.2 s instead of 5.1 s
  for 20 features and 1.9 s instead of 3.7 to 5.4 s for 1,000 features,
  including about 1 s of pool startup. Heavier comparisons, such as
  1,770 pairs of 20,000 features, take as long as before. Pass a
  positive integer to set the size as before.
- Centralized the defaults for square matrix reconstruction, CSV input,
  and automatic chunking. The CLI help and process pool now share the
  same target of 64 tasks per worker. All three values are unchanged.
- Expanded the 2.0.0 roadmap to evaluate Cython across the numerical
  routines and matrix operations, including Pearson and Spearman
  inference. The plan calls for adopting even small, reproducible
  speedups before comparing threads with processes.
- Used structural pattern matching in both correlation reshaping
  functions to select coefficients and labels together. This removed
  repeated type checks when rebuilding matrices from long tables.
  The accepted inputs and returned values are unchanged.
- Changed ``ici_kendalltau()`` and the CLI to run in the calling process
  when using one worker (the default) or when all selected pairs fit in
  one chunk. These calls skip pool startup and the shared-memory copy.
  Parallel calls start at most one worker per chunk. Verified results
  and ordering against serial execution. With one worker, 20% missing
  values and the global perspective, median call time over five runs
  fell from 208 ms to 0.53 ms for 20 features and two samples, and from
  197 ms to 25 ms for 1,000 features and 20 samples.
- Moved Pearson centering, scaling, and correlation to Cython. The
  calculation uses constant extra space for aligned native float64
  vectors and compensates for rounding when adding blocks of 16 terms.
  Coefficients and p-values can differ in the last few digits. Verified
  large offsets, extreme scales, and nearly perfect correlations.
  With one worker and about 20% missing values, median ``cor_fast()``
  time for 20 features and 64 samples fell from 126 ms to 21 ms.
  For two vectors of 100,000 values each, peak traced allocations
  fell from 3.73 MB to 1.67 MB.
- Moved the Student t probability calculation shared by Pearson and
  Spearman to Cython. The central series and tail continued fraction
  use compensated summation and release the GIL. Verified both sides
  of the switch, nearly perfect correlations, and small tails against
  high-precision values. At 68,572 observations the central series
  was about 7 times faster and the continued fraction about 41 times
  faster. On the same 20-by-64 matrix, median Pearson call time fell
  from 20–22 ms to 12–13 ms across two runs.
- Moved Spearman ranking and tie detection to Cython. After NumPy
  sorts the indices, one pass assigns centered average ranks without
  building arrays of unique values, inverse indices, and counts.
  Verified that wide integers and extended-precision floats retain
  distinct ranks and that removing the last tie by pairwise deletion
  restores exact inference for small samples. With 20 features, 64
  samples, and about 20% missing values, median ``cor_fast()`` time
  fell from 237–242 ms to 34–36 ms across two runs. For two vectors of
  100,000 values each, peak traced allocations fell from 7.93 MB to
  3.73 MB.
- Moved Spearman rank products to a single Cython pass that releases
  the GIL. Untied pairs use the known sum of squared ranks when each
  block can sum exactly. Compensated summation reduced rounding error
  on long vectors. Median ``cor_fast()`` time for 20 features and 64
  samples with ties and about 20% missing values fell from 34–35 ms to
  25–27 ms. At 300,000 tied observations the products alone took
  5–11% longer, with no measurable change in the full comparison.
- Moved exact Spearman probabilities and the AS 89 approximation for
  untied samples to Cython. The exact calculation skips unreachable
  distances and caches the resulting table as before. Verified every
  entry against all permutations for three through nine observations.
  Building the nine-observation table took 76 µs instead of 2.9–3.2 ms,
  with peak traced allocations down from 1.01 MB to 0.26 MB. Cached
  lookups still took about 0.1 µs. AS 89 now evaluates its polynomials
  in Horner form. This changed p-values by at most 2.8e-17 in the
  benchmark suite. With 20 features and 32 untied samples, median
  ``cor_fast()`` time fell from 4.9–5.9 ms to 4.0–4.4 ms.
- Expanded the Google-style docstrings for all Cython functions to
  describe input requirements, return values, error conditions and
  numerical methods. Added examples for each Python-callable function.
- Moved Kendall's tau-b, its upper bound, test selection, tie-adjusted
  variance and p-value calculations into the Cython extension that
  counts pairs. Large pair-count products still use Python integers
  to avoid overflow. With 20 features, 64 samples and about 20% missing
  values, median ``ici_kendalltau()`` time in the global perspective fell
  by 12–16%. At 100,000 features, single-pair times stayed within
  run-to-run variation.
- Local Kendall comparisons now skip jointly missing features during
  the first Cython ranking pass, avoiding a separate mask and two sample
  copies. Both perspectives now sort NumPy arrays directly and keep the
  sort order in a typed memoryview. With 20 features, 64 samples and
  about 20% missing values, median local ``ici_kendalltau()`` time fell
  from 64–66 ms to 34–37 ms. For a local ``ici_kt()`` call with 100,000
  features, peak traced allocations fell from 7.59 MB to 6.04 MB.
  With values 256 bytes apart in memory, pair counting took about 3%
  longer in one benchmark, with little change in the full call.
- Moved default missing-value masking into the new ``_masking`` Cython
  extension and included it in the build and CI checks. It marks zeros,
  NaNs and infinities in one pass over aligned native floating-point
  matrices. Integer matrices need only a NumPy comparison with zero.
  Censoring and rank ordering now include NaNs in the same mask
  without a second scan for them.
  Checked all 65,536 float16 bit patterns. For 12 columns of
  ``yeast_missing``, median ``pairwise_completeness()`` time fell from
  432–449 µs to 185–190 µs, and peak traced allocations for the mask
  fell from 175 KB to 83 KB.
- Moved custom missing-value masking into ``_masking``. Explicit marker
  lists from the CLI and Python can now reuse the default scan.
  For contiguous native float64 matrices, Cython can match a finite
  marker and check for NaNs or infinities in one pass. Single finite
  comparisons still use NumPy. With NaN, negative infinity and ``-99``
  as markers on 12 columns of ``yeast_missing``, median
  ``pairwise_completeness()`` time fell from 452–454 µs to 191–192 µs.
  Peak traced allocations for the mask fell from 175 KB to 83 KB.
- Optimized listwise deletion in ``cor_fast()`` and ``kt_fast()``.
  Cython checks contiguous rows of the NaN mask against an all-false
  row. NumPy handles column-major masks. Two-vector calls now fill a
  single mask directly. On a row-major matrix with 100,000 features,
  four samples and 20% missing values, a selected Pearson comparison
  ran about 1.7 times as fast. Peak traced allocations fell from
  2.14 MB to 1.64 MB. For two 100,000-element vectors with only 0.1%
  missing values, storing row indices raised the peak from 1.90 MB
  to 2.40 MB and the Pearson call took 2–4% longer.
- Shared the new Cython pair filter between pairwise deletion and
  two-vector listwise deletion in ``cor_fast()`` and ``kt_fast()``.
  It copies aligned float32 or float64 pairs together and gathers
  sparse or mixed-precision pairs by index. On two 100,000-element
  vectors with 20% missing values, pairwise Pearson ran about 1.9
  times as fast. With 0.1% missing values, listwise Pearson returned
  to a peak of 1.90 MB and ran 4% faster in a repeat benchmark.
  Filtering alone took 7% longer than the previous pairwise filter
  on those nearly complete vectors.
- Moved missing-feature counts for ``pairwise_completeness()`` into
  Cython. Small selections can scan the requested columns directly.
  Larger selections reuse packed masks and count missing features
  in groups of 64. On a row-major matrix with 6,887 features, 96
  samples and 20% missing values, median time for all pairs fell
  from 5.05 ms to 1.72 ms in a repeat benchmark. Peak traced
  allocations fell from 1.40 MB to 0.86 MB. With 100,000 features
  and four samples, packing a contiguous transpose increased the
  peak from 801 KB to 858 KB while cutting run time by 15%.
- Moved trial and success counts for ``test_left_censorship()`` into
  Cython. Each class now skips median calculation when no feature
  has both missing and observed values. Otherwise the counter scans
  columns or visits eligible rows by index, avoiding copies of
  incomplete rows. On the full yeast example, median run time fell
  from 8.08 ms to 7.28 ms and peak traced allocations fell from
  6.36 MB to 0.79 MB. With 100,000 features, 32 samples and 0.1%
  missing values, counting alone took 16% longer in a repeat benchmark.
- Moved fair-coin binomial probabilities into the ``_binomial`` Cython
  extension and added it to the build and CI checks. Pearson uses its
  point probabilities. ``test_left_censorship()`` uses symmetry for
  central tails and compensated summation without the GIL for longer
  tails. At 500,500 successes in a million trials, median tail time
  fell from 788 µs to 16 µs and peak traced allocations fell from
  928 bytes to 24 bytes. On a matrix with 1,000 features, 20 samples
  and 20% missing values, the full call fell from 523 µs to 400 µs.
  Peak traced allocations for the full call stayed at 219 KB.
- Moved median selection for ``calculate_matrix_medians()`` and
  ``test_left_censorship()`` into Cython. Both reuse a column buffer,
  sort short columns by insertion and partition longer columns once.
  Large strided scans can copy up to eight adjacent columns together.
  Ties between positive and negative zero can change the sign of a
  zero median without affecting censoring counts.
  On the full yeast example with ``na_rm=True``, row medians took
  10.25 ms, down from 34.63 ms, and peak traced allocations fell from
  722 KB to 61 KB. The censoring test fell from 7.13 ms to 3.24 ms.
  Omitting NaNs on a completely missing 6,887-by-12 matrix took
  173 µs, up from 114 µs. With 100,000 rows, four columns and 20%
  missing values, propagating NaNs took 9 µs, down from 150 µs, but
  reserving the column buffer raised the peak from 402 KB to 802 KB.
- Moved deviation checks and scaling for ``add_uniform_noise()`` into
  the ``_sampling`` Cython extension and included it in the build and
  CI checks. NumPy draws one standard normal per positive deviation.
  Repeating a vector now fills the result backward in place, preserving
  replicate order and generator state without allocating a repeated
  vector or a mask. If several arguments are invalid, errors in
  ``n_rep``, ``use_zero`` or ``rng`` now precede errors for empty vectors,
  negative deviations or nonfinite deviations.
  For 10,000 values and 100 replicates with deviations repeating
  ``[1.5, 0, 2, 0]``, median call time fell from 55.96 ms to 9.76 ms
  and peak traced allocations fell from 25.02 MB to 8.00 MB. With a
  single deviation of 1.5 the call fell from 13.57 ms to 12.57 ms.
  Validating 100,000 deviations for zero replicates took 147 µs, up
  from 131 µs, while the peak fell from 101 KB to 1.5 KB.
- Moved sample ranking for ``rank_order_data()`` into Cython. Each
  sample now sorts only observed values and reuses its missing count
  for column ordering. Temporary ranks use float32 through 8,388,608
  retained features, where half-integer ranks are still exact, and
  float64 above that. The shared median routine returns float64 ranks.
  On the full yeast example, median call time fell from 85.34 ms to
  56.70 ms and peak traced allocations fell from 14.90 MB to 12.52 MB.
  Computing median ranks alone for all 96 samples as one class took
  35.52 ms, down from 66.23 ms.
- Changed ``cor_fast()`` and ``kt_fast()`` to process at most 16,384
  comparisons per batch. Each batch fills the symmetric matrices or
  its rows in the long table. Self-comparisons still come last.
  Explicit pair lists are sorted and deduplicated before batching.
  Generating all pairs for 1,600 samples took 4.84 ms, down from
  6.35 ms, and peak traced allocations fell from 20.52 MB to 0.54 MB.
  For five observations and 256 samples, the Pearson matrix peaked at
  2.50 MB, down from 2.99 MB, and the long table at 1.73 MB, down from
  2.16 MB. For two samples the matrix peak rose from 5.7 KB to 7.2 KB.
- Changed ``pairwise_completeness()`` to process up to 16,384 pairs per
  batch. The Cython counter uses the full selection to choose between
  scanning columns directly and packing the mask once for all batches.
  Small tables reuse the batch's counts and fractions. Larger tables
  use the same label lookup as ``cor_fast()`` and ``kt_fast()``.
  For 65 features and 1,024 samples, peak traced allocations fell from
  34.63 MB to 19.10 MB for matrices and from 29.89 MB to 21.51 MB for
  long tables. Median table time fell from 90.53 ms to 51.84 ms.
  For 1,025 features and 512 samples in column-major order, matrix time
  rose from 14.57 ms to 14.85 ms as the peak fell from 8.67 MB to 5.78 MB.
- Changed ``ici_kendalltau()`` to generate and process up to 16,384 pairs
  at a time. Parallel calls reuse one worker pool and shared input.
  Automatic chunk sizing now targets about 64 tasks per worker per
  full batch. A ``chunk_size`` of 16,384 or more runs locally.
  Each batch fills the output in selection order. Scaling uses the
  largest defined maximum tau across all batches before adding the
  relative diagonal. Comparison time still excludes result assembly.
  For eight features and 256 samples, peak traced allocations fell from
  9.83 MB to 6.52 MB for serial matrices and from 9.12 MB to 5.53 MB
  in the parent process for two-worker tables with self-comparisons.
  For 20 features and 64 samples the serial matrix peak rose from
  620 KB to 684 KB. At eight features and 200 samples, median serial
  table time rose from 287 ms to 307 ms.
- Reused Spearman ranks and tie flags across batches in ``cor_fast()``.
  A Cython cache keeps ranks for repeated samples during one call.
  With pairwise deletion, each sample is ranked again whenever its
  partner removes any of its observed values. Self-comparisons share
  one ranking.
  For 6,887 complete observations and 12 samples, median call time fell
  from 35.37 ms to 3.37 ms and peak traced allocations rose from 264 KB
  to 818 KB. With 20% of entries missing independently, the same shape
  took 20.64 ms, down from 22.27 ms. With 20 observations and 64 samples
  under the same missingness pattern, time rose from 17.15 ms to 17.25 ms.
- Changed ``kt_fast()`` to sort each sample once and reuse its dense ranks
  and tie counts across batches when all comparisons retain the same
  rows. This includes pairwise deletion with identical missing positions.
  Self-comparisons now use the marginal tie counts directly, even when
  missing positions differ. Both counting paths share the Cython
  discordance scan and inference calculations.
  For 6,887 complete observations and 12 samples, median call time fell
  from 44.35 ms to 14.46 ms and peak traced allocations rose from
  0.54 MB to 1.65 MB. With every fifth row missing in all samples,
  pairwise deletion took 12.16 ms, down from 34.24 ms. With 20% of
  entries missing independently, it took 28.41 ms, down from 29.37 ms.
  On ``yeast_missing`` with zeros treated as missing, the median rose
  from 2.84 s to 2.92 s.
- Reused Cython sample rankings across serial ``ici_kendalltau()`` batches
  in both perspectives. Local comparisons remove jointly missing rows
  and recompute the affected tie counts before inference. Spearman and
  ICI Kendall comparisons now share the check for repeated samples in
  partial selections. Disjoint pairs still use direct comparisons.
  For 6,887 features and 12 samples with 20% of entries missing
  independently, median call time fell from 38.97 ms to 15.78 ms in
  global mode and from 38.80 ms to 16.33 ms in local mode. Peak traced
  allocations rose from 1.30 MB and 1.29 MB, respectively, to 2.30 MB.
  A single pair of four features took 0.154 ms, up from 0.152 ms.
- Changed ``ici_kendalltau()`` workers to reuse sample ranks and sort
  orders across tasks and batches. Each worker receives the selection
  flags once and ranks repeated samples on demand. It keeps up to
  16 MiB of rank and index arrays, evicting the least recently used
  sample first. Disjoint pairs still use direct comparisons.
  With two workers, 20,000 features, 40 samples and 20% missing values,
  median call time in local mode fell from 1.37 s to 0.66 s. Peak
  traced allocations per worker rose from 1.53 MB to 13.46 MB.
  For 20 features and four samples, median call time in global mode
  rose from 200 ms to 227 ms and from 192 ms to 199 ms on a repeat.
- Reused sample sort orders in ``kt_fast()`` when pairwise deletion
  retains different rows for each comparison. The Cython scan skips
  missing observations and rebuilds tie counts on each retained subset.
  Matrices with at least 16,384 rows and fewer than two observations
  per row on average still use direct filtering for different subsets.
  With 6,887 features, 12 samples and 20% of entries missing independently,
  median call time fell from 30.65 ms to 12.78 ms and peak traced
  allocations rose from 0.46 MB to 1.61 MB. On ``yeast_missing`` with
  zeros treated as missing, time fell from 3.08 s to 1.00 s and the
  peak rose from 1.55 MB to 11.92 MB. With 20 complete features and
  64 samples, median time rose from 7.27 ms to 7.62 ms.
- Reused observed sort orders in ``cor_fast()`` for Spearman comparisons
  with different pairwise subsets. Cython computes centered midranks
  and detects ties on the retained rows of each pair. Preparation now
  counts toward reported run time. Only selected samples are sorted.
  Selections with a sample used once, shared missing masks, small calls
  and very sparse tall matrices keep the previous ranking path.
  With 6,887 features, 12 samples and 20% of entries missing independently,
  median call time fell from 22.94 ms to 8.93 ms and peak traced
  allocations rose from 0.28 MB to 1.00 MB. On ``yeast_missing`` with
  zeros treated as missing, time fell from 2.41 s to 0.35 s and the
  peak rose from 1.35 MB to 7.88 MB. With 20 complete features and
  64 samples, median time rose from 5.50 ms to 5.75 ms.
- Moved sample pair generation into the ``_pairs`` Cython extension.
  Each iterator fills independent batches without holding the GIL and
  preserves comparison order across batch boundaries. For selections
  by sample, counting each sample's uses now takes time linear in the
  number of samples. Explicit pair lists still require a scan.
  For 1,500 samples, generating all pairs took 2.61 ms, down from
  4.55 ms, and peak traced allocations fell from 0.54 MB to 0.53 MB.
  With four features and 256 samples, median ``pairwise_completeness()``
  time for table output fell from 5.87 ms to 4.11 ms. Selecting only
  the last of 100,000 samples increased pair generation time from
  0.170 ms to 0.197 ms. The full table call took 16.30 ms, down from
  16.42 ms.
- Moved explicit pair normalization, duplicate removal and sample usage
  counts into Cython. For up to ``2**32`` samples, each unordered
  pair fits in one 64-bit sort key. Already ordered keys skip sorting.
  Wider sample indices retain separate coordinates. Both paths resolve
  negative indices before comparison and put self-comparisons last.
  For 100,000 random pairs, median selection time fell from 31.39 ms to
  3.59 ms and peak traced allocations fell from 6.71 MB to 2.40 MB.
  Counting sample uses took 0.51 ms, down from 0.89 ms. With four
  features and 512 disjoint pairs, median ``pairwise_completeness()``
  time for table output fell from 0.263 ms to 0.144 ms.
- Built both sample label columns of long tables in one Cython pass.
  Explicit pairs and single-batch completeness tables reuse existing
  indices. Other selections reuse one bounded index buffer. The tuples
  retain the original label objects, including those appended for
  relative counts. With 1,024 samples, median label assembly time fell
  from 47.63 ms to 8.19 ms and peak traced allocations fell from
  13.09 MB to 8.66 MB. With four features and the same samples, the
  full ``pairwise_completeness()`` table call fell from 58.67 ms to
  17.12 ms and its peak fell from 21.51 MB to 17.35 MB.
- Batched Pearson filtering, correlations and Student t probabilities
  in Cython for aligned, native ``float32`` and ``float64`` matrices.
  Complete ``float64`` samples need no copies. Other batches reuse
  two buffers across the call. With at least 16,384 features and fewer
  than 25% of values observed, ``cor_fast()`` still filters the masks
  first to avoid reading every value for each pair. Two vectors and
  other dtypes retain their original precision handling.
  With 20 features, 64 samples and 20% missing values, median
  ``float64`` comparison time fell from 8.83 ms to 0.72 ms and the
  full call fell from 8.90 ms to 0.87 ms. With 6,887 features,
  12 samples and 95% missing values, peak traced allocations rose
  from 0.10 MB to 0.21 MB. The full call took 1.52 ms, up from
  1.37 ms in one run, and 2.00 ms, down from 2.39 ms in another.
- Batched Spearman comparisons in Cython. Complete samples reuse
  cached ranks without extracting the columns again. When pairwise
  deletion changes which features remain, samples with prepared sort
  orders share one row map per batch. Single and batched comparisons
  use the same code for exact, AS 89 and Student t probabilities.
  With 20 features and 64 complete ``float64`` samples, median
  comparison time fell from 5.31 ms to 1.83 ms and the full
  ``cor_fast()`` call fell from 5.23 ms to 2.12 ms. With 20% missing
  values, the full call fell from 9.35 ms to 5.63 ms. With 100,000
  features, four ``float32`` samples and 20% missing values, peak
  traced allocations fell from 6.55 MB to 5.61 MB. With four
  ``float64`` samples and listwise deletion, time rose from 17.28 ms
  to 18.20 ms in one run and fell from 23.47 ms to 20.78 ms in another.
- Batched ordinary Kendall comparisons in Cython when ``kt_fast()``
  reuses sample rankings. Each batch reuses its own aligned rank
  buffers, Fenwick tree and joint tie counters. Self-comparisons
  skip these buffers. The scans release the GIL and preserve pairwise
  deletion, tie corrections and observation counts.
  With 20 features, 64 ``float64`` samples and 20% missing values,
  median comparison time fell from 6.97 ms to 1.71 ms and the full
  call fell from 7.00 ms to 1.89 ms. With 100,000 features and four
  samples at the same missing rate, peak traced allocations rose
  from 9.37 MB to 9.38 MB. The full call took 65.78 ms, up from
  57.09 ms in one run, and 60.83 ms, down from 63.35 ms in another.
- Batched ranked ``ici_kendalltau()`` comparisons in Cython for serial
  calls and workers. Each batch reuses its own scan buffers and releases
  the GIL while gathering ranks and counting inversions. Workers receive
  packed pairs of indices in selection order and retain up to 16 MiB
  of cached rank arrays each across chunks.
  With 20 features, 64 ``float64`` samples and 20% missing values,
  median global comparison time fell from 10.75 ms to 2.59 ms and the
  full serial call fell from 9.55 ms to 3.15 ms. Peak traced allocations
  rose from 0.782 MB to 0.784 MB. With two workers and automatic chunks,
  the full call for eight features and 180 samples fell from 278.43 ms
  to 208.45 ms. For 6,887 features and 20 samples it rose from 200.70 ms
  to 209.12 ms in one run and fell from 271.36 ms to 244.05 ms in another.
- Wrote ``ici_kendalltau()`` statistics and comparison masks directly
  into both triangles of the result matrices or into long table columns
  in Cython. The same pass tracks the largest defined maximum tau across
  batches for scaling before adding relative diagonals.
  With 200 samples, median time to store 19,900 comparisons fell from
  9.98 ms to 1.52 ms for matrices and from 10.64 ms to 0.68 ms for
  tables. With eight features and 20% missing values, the full matrix
  call fell from 38.18 ms to 25.84 ms and peak traced allocations fell
  from 5.94 MB to 4.90 MB. With 100,000 features and four samples, the
  full table call was slower in four of five runs. In a separate
  30-call check its median rose from 55.59 ms to 58.03 ms.
- Combined missing feature counts and completeness fractions in one
  Cython pass for ``pairwise_completeness()``. The scan releases the GIL
  and fills long table columns or both matrix triangles and their
  selection mask. Sparse scans that fit in one batch store the selected
  results first so the full missing-value mask can be released before
  allocating the matrices.
  With 65 features and 1,024 samples, median counting and matrix
  assembly time fell from 49.43 ms to 27.31 ms. The full matrix call
  fell from 54.66 ms to 30.81 ms and peak traced allocations fell from
  19.10 MB to 18.38 MB. With 1,025 features and 512 samples, the full
  table call rose from 12.65 ms to 13.46 ms in one run and fell from
  10.26 ms to 8.98 ms in another.
- Wrote Pearson, Spearman and ordinary Kendall results directly into
  both matrix triangles in Cython. Each comparison stores the coefficient,
  p-value and observation count and marks selected cells in partial
  matrices. The comparison timer now includes these writes. Long tables
  still use their final columns. Source distributions include the Cython
  declarations shared by the three methods.
  With eight features, 256 samples and 20% missing values, removing
  three temporary vectors reduced peak traced allocations by 0.39 MB
  per matrix call. Over 20 trials, median matrix time fell from 12.19 ms
  to 11.43 ms for Pearson, from 61.43 ms to 58.39 ms for Spearman and
  from 20.04 ms to 19.47 ms for Kendall. The Pearson table call rose
  from 10.28 ms to 10.47 ms in that run and fell from 17.68 ms to
  16.68 ms in a repeat.
- Compared serial, threaded and multiprocess ``ici_kendalltau()`` calls
  after the Cython optimizations. Kept one worker by default and spawned
  processes for parallel calls. Documented how to choose worker counts
  and chunk sizes. On Linux with Python 3.15, four threads started in
  1.34 ms and four processes in 228 ms. Threads shared the input directly
  and used about 18 MiB less private memory per idle worker.
  With 1,000 features and 200 samples, median matrix time over five
  runs was 435 ms serially, 411 ms with four processes and 1,117 ms
  with four threads. With 6,887 features and 48 samples, the same
  configurations took 207 ms, 334 ms and 108 ms. All result fields
  except elapsed time agreed.
- Replaced ``numpy.genfromtxt`` in the CLI with a shared CSV and TSV
  reader that fills a contiguous buffer of doubles one row at a time.
  Matrix and class files accept a UTF-8 byte order mark, quoted fields,
  gzip, bzip2, XZ and LZMA. For malformed records, the CLI reports
  the file and offending row, column or line before writing results.
  Verified exact float64 round trips for 205,602 entries across
  quoted CSV and TSV files, including single rows and columns.
  On Python 3.15, both readers returned bitwise identical values for
  headerless CSV exports of both example datasets. Over seven timed
  reads, median time for ``yeast_missing`` fell from 552 to 399 ms and
  peak traced allocations fell from 67.1 to 5.3 MiB. For
  ``missing_dataset``, median time rose from 9 to 12 ms and peak
  traced allocations fell from 2.19 to 0.31 MiB.
- Moved label repetition in ``cor_matrix_to_long()`` and matrix assembly
  in ``long_to_cor_matrix()`` to Cython. A single pass now looks up
  labels, rejects repeated pairs and fills missing reverse directions
  without index arrays. For 1,500 samples, median times fell from about
  99 ms to 39 ms for the full long table, from 231 ms to 107 ms for its
  reconstruction and from 131 ms to 46 ms for one triangle. Calls with
  two samples also became faster. The allocation peak for rebuilding
  a 1,000 by 1,000 matrix fell from 27 MB to 9 MB. Compared 30,000 calls
  with the previous build across mixed labels, dtypes and strides. All
  returned values matched exactly. In hand-built result tables that
  list a label missing from ``samples``, a repeated pair may now be
  reported first.
- Replayed the 54 workloads of the serial performance baseline against
  its original build and the current one. All 287 result fields matched
  the verified references. Median times fell for every numerical
  workload except ICI Kendall on 100,000 features, where sorting still
  dominates and the change is within run-to-run variation. Matrices
  with 20 features and 64 samples ran 26 to 150 times faster for all
  four correlation methods.
- Moved the conversion of matrix fields to numbers in the CLI to the new
  ``_parsing`` Cython extension. Source checkouts need a rebuild to
  use the CLI. Median read time fell from about 409 to 286 ms for
  ``yeast_missing``, from 9.4 to 5.4 ms for ``missing_dataset`` and from
  96 to 73 ms for a single column of 100,000 values. The full
  ``left-censor`` command on ``yeast_missing`` fell from 598 to 472 ms.
  A three-row file takes the same time as before. Peak traced
  allocations for ``yeast_missing`` rose from 5.3 to 6.1 MiB because the
  buffer grows in larger steps. Compared 25,000 random files with the
  previous reader, including Unicode whitespace and digits, missing
  tokens, labels, overflow and invalid fields. All values and error
  messages matched exactly.
- Moved number formatting for CLI matrix and long exports to the new
  ``_formatting`` Cython extension. Source checkouts need a rebuild to
  use the CLI. Numbers with decimal exponents from -9 through 18 are
  rounded to 19 significant digits with exact integer arithmetic.
  Smaller and larger magnitudes, such as extreme p-values, still use
  Python's formatter and take about as long as before. For 700
  samples, median write time fell from 294 to 34 ms for an unlabeled
  matrix, from 590 to 34 ms for a named one and from 861 to 76 ms for
  the long table. The full ``pairwise-completeness`` command with 1,500
  samples fell from 2.0 to 0.5 seconds. Peak traced allocations while
  writing rose by about 1 MiB because rows are formatted in batches.
  Output files are unchanged. Checked 166 million values against
  Python, including exact ties and neighbors of powers of ten, and
  compared 59 exports with the previous build byte for byte.

Removed
~~~~~~~

- Removed commented-out code from the p-value calculation and an unused
  ``addUniformNoise`` draft. Clarified the comments on
  rounding and ties and wrapped the worker-count warning.
- Removed the module-level ``globalShm`` and the worker helpers
  ``initialize_global_data()``, ``get_global_data()``, and ``icikt_mp_wrapper()``
  from ``icikt.methods``.
- Removed the Ruff exceptions for camelCase names and boolean positional
  arguments, which only the 1.x signatures needed, and 45 others that no
  longer matched any code. Fixed or marked the few violations behind ten
  more, and removed those too.
- Removed the empty ``.gitkeep`` files from ``docs``, ``src/icikt``, and
  ``test``, which all hold tracked files, and the packaging rule that
  kept the one in ``src/icikt`` out of wheels.
- Dropped SciPy from the runtime requirements, so NumPy is the only
  numerical dependency. ``test_left_censorship()`` computes its upper
  binomial tail in the package instead of calling
  ``scipy.stats.binom.sf()``. Terms beyond the mode are summed largest
  first, and every 64th term comes from Loader's saddle-point expansion
  instead of the ratio recurrence. Through 1,500 trials, p-values in
  the normal float64 range agree with exact fractions within a relative
  ``8.5e-16 * max(1, -log(p))``: 7e-16 above 0.1, 3e-14 down to 1e-19,
  and 4e-13 for the smallest normal values. SciPy 1.18 erred by up to
  9e-15 above 0.1 and 9e-14 down to 1e-19, and it returned zero for
  tails as large as 4e-254 from 1,075 trials. Up to a billion trials,
  p-values stay within 6e-14 of 40-digit mpmath references, where SciPy
  erred by up to 6e-11. The initial Python implementation took about
  0.8 ms at a million trials and 26 ms at a billion near the mode,
  against about 0.1 ms with SciPy. The medians that produce a hundred
  million trials took about 4 s. Code that relied on icikt to install
  SciPy must now require it directly. The CI
  run with minimum versions now pins only NumPy 2.0.0, and the Ruff
  import conventions for SciPy modules were removed.
- Dropped the proposed ``all`` extra from the 2.0 roadmap. No planned
  feature requires an optional runtime dependency.

Fixed
~~~~~

- Fixed ``python -m icikt`` exiting without running the requested command.
  It now shares the installed ``icikt`` entry point. Importing either
  module leaves the process arguments and output streams alone.
  Verified help, version, standard output and error, saved matrices,
  invalid class files, worker failures, and failed writes. Both entry
  points return 0 on success and 1 for usage, input, analysis, or
  output errors.
- Both CLI commands now report missing input files by path and exit
  with status 1. Fixed a ``KeyError`` when the ``--samples`` file was missing.
  Invalid option messages identify the option and rejected value, including
  ``--diag``, which previously reported the value of ``--scale``.
- Fixed CLI analysis and output errors that appeared on stdout with a
  successful exit status. Both commands now report these errors on stderr
  and exit with status 1.
- ``ici_kt()`` now checks that both arrays are one-dimensional and equally
  long before filtering missing features. Both perspectives raise
  ``ValueError`` for invalid shapes or lengths. Previously, local filtering
  could flatten matrices or raise a NumPy indexing error.
- Fixed ``ici_kendalltau()`` terminating the calling process for malformed
  ``include_only`` tuples. Before starting workers, it now raises
  ``ValueError`` for invalid pair shapes, ``TypeError`` for noninteger
  index sequences, and ``IndexError`` for out-of-bounds paired indices.
- Fixed a race that could make overlapping ``ici_kendalltau()`` calls use
  the same matrix. The function now releases shared memory if copying the
  input fails and raises ``TypeError`` before sharing arrays containing
  Python object references.
- Fixed indexing errors in ``ici_kendalltau()`` and ``test_left_censorship()``
  for inputs with missing or extra axes. Both now raise ``ValueError``
  with the input shape before filtering. The CLI preserves the feature
  and sample axes when reading a single row or column.
- Fixed nonpositive chunk sizes causing an unpacking error after the
  worker pool started. ``ici_kendalltau()`` now checks ``chunk_size`` and
  ``workers`` before selecting pairs or filtering data. Nonpositive
  counts raise ``ValueError``. Booleans and floats raise ``TypeError``.
  The CLI reports the offending ``--chunk`` or ``--nprocess`` value and
  exits with status 1 for nonpositive counts.
- Matched the ``ICIKendallTau`` 1.2.21 censoring counts on ``yeast_missing``
  in original, reversed, and shuffled column order. All 18,336 trials
  in ``snf2`` and all 20,424 trials in ``wt`` were successes.
- Fixed NaN asymptotic p-values, with a ``RuntimeWarning``, for pairs of
  two observations, including longer pairs that local filtering reduces
  to two. A score of ±1 now has unit variance, giving a two-sided p-value
  of about 0.317. The tie-group term of the variance, which is zero
  without tie groups of three, is skipped. R's ``ici_kt()`` and base R's
  ``cor.test()`` return NaN here. The default exact p-value of one is
  unchanged.
- ``ici_kendalltau()`` now accepts matrices without features or samples.
  Previously they failed while allocating shared memory. Without samples,
  every matrix is empty. Without features, every pair is NaN. When there
  are no pairs to compare, as for one sample with a relative diagonal or
  an empty ``include_only`` selection, no worker pool starts.
- With ``scale_max=True``, ``ici_kendalltau()`` now scales by the largest
  maximum tau among the compared pairs, as R does. Previously, when no
  compared pair was defined, the skipped pairs' zeros became NaN.
  Relative diagonals without any observed values are NaN, as before, but
  no longer emit a ``RuntimeWarning``.
- Fixed wrong statistics for long samples. The tau-b normalization
  multiplied pair totals in int64, which overflowed from 77,937 untied
  features. Identical samples then got tau -1 with a NaN maximum, or a
  maximum tau of 1.95 at 100,000 features. The product of tie counts in
  the variance overflowed the same way and shifted p-values silently,
  for example from 0.2059055 to 0.2058988 for two tie groups of 50,000
  in each sample. Pair counts and their products are now exact integers.
  Results for shorter samples are unchanged.
- Fixed NumPy's all-NaN median warning from ``test_left_censorship()``
  for a sample without observed values in its class. Such a sample still
  adds no trials, as in R.
- Fixed a race during matrix worker shutdown. After successful comparisons,
  the parent now closes the pool and waits for workers to exit before
  releasing shared memory. Terminating workers during cleanup could
  interrupt coverage.py while saving data and cause intermittent CLI
  test failures. Added a regression test for shutdown order and checked
  that an interrupted comparison still releases shared memory promptly.
- Fixed ``pairwise_completeness()`` raising ``ValueError`` on Python 3.15
  for inputs with multiple samples and more than eight features. Arranged
  each sample's missing-value mask contiguously before packing its bits
  so ``int.from_bytes()`` can read the entire row. Tested both matrix and
  long output across byte boundaries.
- Fixed workers that kept running, and the copy of the input that stayed
  in shared memory, after the main process was killed. This happened
  with ``kill`` and when a time or memory limit ended only the main
  process. Workers now exit as soon as it ends, which also releases the
  memory. Python may then warn about leaked shared memory while freeing
  it. Added tests that interrupt and terminate a running script.
- Fixed median rounding and overflow that could change success counts
  and p-values in ``test_left_censorship()``. For example, the midpoint
  of adjacent float32 values could round down to the smaller value,
  losing a success. Averaging two very large equal values could overflow
  to infinity and count a tie as a success.
- Kendall pair counting now raises ``OverflowError`` before allocating
  working arrays for more than 3,037,000,500 retained features. Above
  that limit, the product used to count tied pairs can overflow int64
  before division by two.
- Fixed premature underflow in very small p-values from
  ``test_left_censorship()``. The binomial sum now scales all terms by a
  power of two before accumulation. At 500,607,157 successes in a
  billion trials, the individual probabilities rounded to zero even
  though their sum rounds to 13 times the smallest positive float64.
- Fixed ``ici_kendalltau()`` waiting indefinitely when spawned workers
  could not import the calling script. Scripts read from standard input
  now get a ``RuntimeError`` before starting a pool. They can still run
  with one worker or a single chunk.
  Switched to ``ProcessPoolExecutor`` so unexpected worker exits reach
  the caller. Windows pools use at most 61 workers. On interruption,
  the parent cancels pending tasks and waits for running tasks before
  releasing shared memory. Added tests for failed imports, worker
  errors, interruption and ordered results across concurrent pools
  with different worker counts and chunk sizes.
  With four workers, 20 features and 64 samples, median time over five
  calls with ``chunk_size=1`` rose from 470 ms to 724 ms. With automatic
  chunks, 1,000 features and 200 samples, it rose from 369 ms to 418 ms
  in one run and fell from 435 ms to 430 ms in another.
- Fixed matrix exports overwriting input data or previous results
  and leaving partial sets of files after a failed write. Matrix and
  rank exports now share exclusive file creation and remove newly
  created files on failure or interruption. Write errors identify the
  affected path. Tested collisions at the first and later files,
  a partial write with a simulated full disk and a keyboard interrupt.
  On Linux, all 20 output files for ``missing_dataset`` matched the
  previous implementation byte for byte. A 4 KiB file limit forced
  failures in both completeness and rank exports. Neither left partial
  files. Checked hard links, symbolic links and five concurrent runs
  in which two commands competed for the same ``compared.csv`` path.
- Corrected the paper's volume and issue, which were swapped in
  ``CITATION.cff``, and added the article number there and in the README.
- Publishing the documentation now replaces the previous pages, so removed
  pages no longer stay online.

Security
~~~~~~~~

- The discordance counting no longer accepts ranks from its caller. The
  previous counter looped indefinitely on a zero rank and read past the
  end of ``y`` when it was shorter than ``x``. The package always passed
  valid ranks, but the extension could be called directly. The native
  pass now ranks the values itself and checks that both samples have the
  same length before entering its unchecked loops.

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
- Added a 1,000-feature, 20-sample example with known missingness and a
  test that checks the binomial statistic returned by
  ``leftCensorTest()``.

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
  ``int | str`` annotation on ``nProcess`` requires. CI now tests Python
  3.10, 3.12, and 3.14 on Linux, macOS, and Windows, and no longer opens
  a remote debugging session when a job fails.

Fixed
~~~~~

- Fixed ``leftCensorTest()`` creating one default sample class per row
  instead of one per column when ``sampleClasses`` was omitted. Depending
  on the shape of the data, it raised ``IndexError`` or tested the wrong
  set of samples.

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
- Replaced the ``test/test.py`` script and the 55,128-line
  ``test/bigTest.csv`` with the pytest suite and smaller samples.
- Replaced the original CI workflow with the workflows above.

Fixed
~~~~~

- ``icikt iciktArray`` now fills the diagonal by default. Since 1.1.0, a
  malformed default in the help text had left ``--diag`` unset, which
  turned off ``diagGood`` unless the option was given.
- ``--scale=False`` and ``--diag=False`` now turn those options off.
  Previously the command passed the text through unchanged, so any value
  turned them on.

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
- CI now times ``icikt()`` against ``scipy.stats.kendalltau`` on 50,000
  random pairs, averaged over 500 runs.

Changed
~~~~~~~

- Git now ignores build output: ``build/``, generated C files, compiled
  extensions, and ``icikt.egg-info/``.

1.1.2 (2021-11-29)
------------------

Added
~~~~~

- ``icikt()`` and ``iciktArray()`` can now be called directly from the
  package as ``icikt.icikt()`` and ``icikt.iciktArray()``.
- Added a GitHub Actions workflow for pushes and pull requests to
  ``main``. It checks for syntax errors and undefined names with flake8,
  installs the package, and runs both functions on the test data with
  Python 3.8, 3.9, and 3.10 on Linux.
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
