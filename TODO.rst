TODO
====

2.0.0
-----

1. Reference results and project conventions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Add
~~~

- Map all 16 exports and both example datasets in R's ``ICIKendallTau``
  1.2.21 to Python use cases and acceptance tests. Pin the reference
  revision and reconcile differences between the implementation, tests,
  and vignettes. Keep working notes and comparison tables local.
- Capture the 1.7.1 timing and memory baseline before changing the
  implementation. Separate import, input preparation, ranking, pair
  counting, inference, worker startup, result assembly, and file I/O.
  Flag cases where the baseline gives an incorrect answer.
- Add ``CONTRIBUTING.rst`` following ``recount3``. Cover editable installs,
  rebuilding the extension, local checks, coding and testing conventions,
  issue reports, Conventional Commits, pull requests, and releases.
- Start ``CHANGELOG.rst`` with an ``Unreleased`` section. Group changes by
  Keep a Changelog category. Flag changes that affect existing analyses,
  even when a call still works but its results change.

Change
~~~~~~

- Align package metadata and dependency management with ``recount3`` using
  setuptools, the ``src`` layout, and ``pyproject.toml``. Set tested Python
  and dependency bounds, classifiers, maintainers, project links, and
  license metadata that preserves icikt's additional citation clause.
- Use one importable ``__version__`` for distribution metadata, the API,
  CLI, and Sphinx. Check it against the expected release version. Support
  builds and imports outside a Git checkout.
- Separate isolated build requirements, runtime dependencies, and the
  ``dev`` and ``docs`` extras. Keep compilers, Cython, Sphinx, benchmark
  tools, and R out of wheel runtime requirements. Group optional features
  under ``all`` and test installation hints when dependencies are absent.
- Adopt Black at 80 columns, LF endings, and Ruff for linting and import
  sorting. Match ``recount3``'s stable ``ALL`` rules, pin the audited Ruff
  series, and document exceptions for package code, tests, and Sphinx.
  Establish equivalent checks for Cython code outside Ruff's scope.
- Standardize module-qualified imports, aliases, private names, icikt
  license headers, full annotations, and Google-style docstrings. Use
  the same terms for features, samples, ranks, ties, and missing values
  in code and tests.
- Follow ``recount3``'s offline pytest conventions with tests grouped by
  module, local data, shared fixtures, readable parameter IDs, temporary
  output paths, and support for pytest-xdist. Treat deprecations raised
  from package code as errors.
- Run Ruff, reusable test jobs, and coverage on pull requests, pushes to
  ``main``, and manual runs. Test each supported Python on Linux and the
  oldest and newest on macOS and Windows. Exercise minimum and current
  NumPy and SciPy versions with the compiled extension.
- Collect branch and subprocess coverage, report missing lines, and
  publish results to Codecov. Track coverage of compiled code separately
  so an untested native path stays visible.
- Replace smoke tests that only check for exceptions or exit status with
  assertions on values, labels, warnings, and failures. Exercise missing
  data through the public API before any manual replacement or ranking.
- Use a small TSV for routine CLI tests. Keep the existing 1,500-column
  example as a benchmark for 1,124,250 off-diagonal comparisons and the
  cost of writing four dense matrices.

2. Statistical tests and API design
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Add
~~~

- Generate small, reproducible fixtures from the R package and its tests.
  Compare counts and masks exactly, set tolerances for floating-point
  results, and check undefined values explicitly. Keep fixture generation
  separate from running the Python suite.
- Write an independent, exhaustive pair counter for small inputs. Check
  concordances, discordances, marginal and joint ties, tau-b, maximum
  tau, and completeness under both perspectives. Include hand-worked
  examples and randomized comparisons with repeated values.
- Check symmetry, invariance under joint row permutations and strictly
  increasing transformations of observed values, and the bound
  ``abs(tau) <= tau_max <= 1`` whenever the statistics are defined.

Change
~~~~~~

- Re-evaluate the object-oriented design for vector pairs, one-off matrix
  calculations, and repeated analyses of the same samples. Compare simple
  functions with objects that own validated data, reusable ranks, options,
  or named results.
- Prototype public calls and result access before choosing classes.
  Check the cost of copies, the lifetime of cached data, behavior after
  input mutation, and whether results remain usable outside a worker.
  Keep a direct function call available for a single pair.
- Define the boundaries between input validation, missingness, numerical
  routines, comparison selection, execution, and output. Share defaults
  and validation across the API and CLI. Keep process management and file
  handling out of the statistical routines.
- Map ``icikt()``, ``iciktArray()``, ``leftCensorTest()``, camelCase
  keywords, tuple unpacking, and existing CLI invocations to the 2.0 API.
  Decide which names and calling conventions to retain as aliases.
- Resolve the default perspective explicitly. R's ``ici_kt()`` defaults
  to local and ``ici_kendalltau()`` to global. Python 1.7.1 defaults to
  global for both. Make both analyses reproducible with explicit options.
- Define how callers select R's asymptotic test and Python's automatic
  choice of exact or asymptotic inference. Specify the default and how
  ties, small samples, and continuity correction affect each method.
- Define named, typed results for single pairs, matrices, and long tables.
  Distinguish a skipped comparison, an undefined statistic, and a measured
  zero, including when reproducing R's zero-filled partial matrices.
- Publish the supported names through ``__all__``, grouped by API role.
  Ship ``py.typed`` and check annotations on array inputs, options, and
  return types through runtime introspection and the API documentation.

3. Input handling and numerical correctness
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Add
~~~

- Support NumPy arrays and labeled data frames with features in rows and
  samples in columns. Preserve labels and order, define positional
  selection for unlabeled arrays, and handle ambiguous names explicitly.
- Evaluate feature- and sample-specific detection limits against real
  datasets. Distinguish these proposed extensions from R's existing
  ``global_na`` behavior and define precedence if they are needed.

Fix
~~~

- Validate vector lengths, numeric types, matrix shape, perspective, and
  option combinations before filtering. Replace process exits in the
  library with typed exceptions and preserve the original failure.
- Apply the configured missing values in both matrix perspectives.
  Cover NaN, both signs of infinity, zero, custom sentinels, and disabled
  replacement. Check that ``[0, -2, 4, 6]`` against ``[1, 2, 3, 4]`` gives
  raw tau one when zero is missing and two-thirds when it is observed.
- Keep jointly missing rows in global mode and drop only those rows in
  local mode. Rank remaining missing values together below observations
  without subtracting a fixed offset from the minimum. Preserve distinct
  large integers and closely spaced floating-point values.
- Leave caller arrays, views, and shared worker inputs unchanged. Check
  read-only and noncontiguous arrays, repeated calls, and comparisons
  that reuse the same column in different orders.
- Specify consistent results and warnings for empty, singleton, constant,
  entirely missing, and entirely tied inputs. Test two observations,
  zero variance, and pairs with no rows left after filtering.
- Guard pair totals, tie products, variance terms, and normalization
  against overflow. Check increasing and reversed vectors beyond 65,536
  observations and require a maximum tau of one for 100,000 distinct
  values in identical order.

4. Cython rewrite
^^^^^^^^^^^^^^^^^

Change
~~~~~~

- Establish the optimal complexity for the chosen input model. Target
  worst-case ``O(n log n)`` time including sorting and ``O(n)`` auxiliary
  space for two arbitrary vectors of length ``n``. Justify the bound and
  analyze pre-ranked inputs and exact inference separately.
- Compare the existing Fenwick tree approach with alternatives such as
  merge-based inversion counting. Demonstrate how equal ranks on either
  axis and joint ties are excluded from discordances.
- Rewrite the SciPy-derived discordance counter independently in Cython
  from the pair definitions. Document the algorithm and its invariants,
  retain applicable third-party notices, and use public dependency APIs.

Security
~~~~~~~~

- Prevent out-of-bounds access in the Cython counter. Validate buffer
  lengths and rank ranges before entering unchecked loops. Verify that
  indices and counters can represent the largest supported inputs.

Add
~~~

- Add exhaustive small cases and seeded stress tests comparing native
  counts with the independent pair counter. Profile copies, allocations,
  and Python calls before moving more work into Cython.

Remove
~~~~~~

- Remove import-time compilation and the empty fallback once the build
  reliably produces the extension. Verify that a missing or incompatible
  extension raises a useful error or invokes a tested fallback.

5. R feature parity
^^^^^^^^^^^^^^^^^^^

Fix
~~~

- Scale by the largest valid maximum tau among computed pairs before
  adding synthetic diagonals. Handle an undefined or zero scale and
  keep raw results independent when scaling is disabled.
- Match both diagonal modes. Test actual self-comparisons and the
  relative observed counts used for synthetic raw and scaled diagonals,
  with p-value zero, maximum tau one, and per-sample completeness.
- Correct the off-by-one sample grouping in ``leftCensorTest()``. Check
  that a missing value in the last column of one class can trigger
  trials only within that class.
- Match ``test_left_censorship()`` for per-class trial counts, successes
  strictly below sample medians, and the pooled one-sided binomial test.
  Cover complete groups, no missing values, and zero eligible trials.

Add
~~~

- Complete ``ici_kt()`` parity with tau-b, p-value, maximum tau, and the
  fraction observed in both vectors after perspective filtering. Expose
  optional diagnostics for pair and tie counts, adjusted score, variance,
  and test statistic.
- Support two-sided, less, and greater alternatives and optional continuity
  correction. Reconcile the different variance terms in R and Python
  for tie groups of size three or larger in both vectors.
- Check both the exact p-value of ``7 / 30`` and the asymptotic p-value
  of approximately ``0.141645`` for the existing five-element example.
  Test automatic selection around 33 observations and for nearly perfect
  orderings. Measure the cost of ranking twice for SciPy's exact test.
- Support ``include_only`` selection by one or several samples, paired
  sequences, or a two-column table. Distinguish all pairs involving a
  sample from explicitly listed pairs. Cover reversed pairs, duplicates,
  self-comparisons, one-to-many requests, and empty selections.
- Add standalone ``pairwise_completeness()`` with missing counts and
  fractions over all features, including the diagonal. Check agreement
  with global ICI results where defined and test the different denominator
  after local filtering.
- Complete ``ici_kendalltau()`` parity for raw and scaled correlations,
  p-values, maximum tau, completeness, the sample-by-feature ``keep``
  mask, and elapsed time. Offer symmetric matrices and a long table
  with sample identifiers and one record per comparison.
- Support ``cor_matrix_2_long_df()`` and ``long_df_2_cor_matrix()``
  workflows. Round-trip full and triangular inputs, preserve asymmetric
  values and labels, and allow rectangular output. Define how to handle
  duplicate pairs and missing cells.
- Add equivalents of ``kt_fast()`` for ordinary Kendall tau and ``cor_fast()``
  for Pearson and Spearman correlations. Accept two vectors or a matrix.
  Return coefficients and p-values in matrix or long form, elapsed time,
  and the number of observations used per pair.
- Match ``everything``, ``all.obs``, ``complete.obs``, and
  ``pairwise.complete.obs`` for ordinary correlations. Reject unsupported
  policies. Test a missing value in an unrelated column, insufficient
  observations, and selection by sample or pair in ``cor_fast()``.
- Verify inference against ``stats::cor.test()`` for each method. Resolve
  how to handle options accepted by R's ``kt_fast()`` but omitted from
  the underlying call. Test that changing a supported alternative or
  continuity correction actually changes the appropriate p-values.
- Expose row and column medians with configurable missing-value handling
  as in ``calculate_matrix_medians()``. Reproduce ``add_uniform_noise()``
  with a controllable random generator, replicate count, and centering.
  Document that R draws normal noise despite the name.
- Add ``rank_order_data()`` by sample class. Exclude features missing
  throughout a class, rank missing values first, and return the masked
  and reordered data, feature missing counts, and median ranks. Check
  row ordering by median rank and column ordering by missing fraction.
- Make the ``missing_dataset`` and ``yeast_missing`` examples reproducible
  in Python with source and attribution. Reuse the matching censoring
  fixture and check 1,520 successes in 1,900 trials. Verify the yeast
  results separately for the two sample classes.

6. Matrix execution and diagnostics
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Change
~~~~~~

- Provide a serial path that avoids a process pool and shared memory.
  Use it as the reference for parallel results and for small workloads.
- Generate only requested comparisons and process them in bounded batches.
  Avoid allocating every pair, collecting every worker result, or building
  square matrices when callers request selected pairs in long form.
- Evaluate reusing per-column masks, ranks, and sort orders. Verify that
  local removal of shared missing rows and pairwise deletion still give
  the correct tie counts and effective sample sizes.
- Compare threads with processes using the new extension. Measure startup,
  data transfer, memory per worker, and throughput before choosing the
  default. Preserve control over worker count and chunk size, including
  the option to use all available cores. Reject nonpositive values.
- Scope worker resources to a single call. Check deterministic results
  and ordering across platforms, chunk sizes, concurrent calls, and
  worker counts. Exercise cleanup on exceptions and interruption.

Add
~~~

- Add the equivalent of ``check_timing`` for the actual selection and
  options. Report sampled and total pair counts, measured time, and
  single-worker and parallel estimates. Handle fewer than five pairs
  and compare estimates with completed runs.
- Support ``enable_logging()``, ``disable_logging()``, ``log_message()``,
  ``log_memory()``, and ``show_progress()`` through Python logging and
  progress controls. Test file output, memory pressure warnings, and
  platforms without memory counters. Keep library calls quiet by default.

7. Command line and compatibility
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Change
~~~~~~

- Align the installed ``icikt`` command and ``python -m icikt`` behind one
  entry point. Follow ``recount3``'s argparse conventions for subcommands,
  help, version reporting, and validation. Keep imports free of side effects.

Fix
~~~

- Fix ``--include`` parsing so the CLI restricts comparisons as requested.
  Validate ``--samples`` against the input columns and report missing
  class files with the correct path.
- Return documented nonzero exit codes for usage, input, computation,
  and output failures. Test stdout, stderr, exit codes, and saved results
  for both entry points, including invalid class files and worker errors.

Add
~~~

- Expose the correlation methods, completeness, censoring, rank ordering,
  and timing estimates through the shared Python API. Check that defaults
  and explicit overrides give identical results from either interface.
- Support labeled and headerless CSV and TSV inputs, configurable
  missing markers, and text sample classes. Identify malformed data by
  path and offending row or column.
- Provide machine-readable matrix and long output with stable labels,
  precision, and missing-value encoding. Define output naming, overwrite
  behavior, and cleanup after failed writes. Keep progress on stderr.

Deprecate
~~~~~~~~~

- Deprecate only the legacy API and CLI forms selected for retirement
  once their replacements are available. Give the replacement and planned
  removal version in the changelog. Test compatibility and warnings for
  each deprecated alias.

8. Benchmarks and documentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Add
~~~

- Benchmark the new kernel, vector API, matrix API, and CLI against
  1.7.1, R's ``ICIKendallTau``, and public SciPy routines where comparable.
  Use identical inputs, missingness rules, inference methods, and worker
  counts. Check numerical agreement before comparing speed.
- Vary vector length geometrically, then vary column count and requested
  pair count independently. Include sorted, reversed, random, tie-heavy,
  sparse, and nearly empty inputs with shared and disjoint missingness.
  Cover both perspectives, real datasets, and different memory layouts.
- Measure wall time, CPU time, comparisons per second, and peak memory
  across workers. Compare cold and warm runs, dense and long output,
  selected and exhaustive pairs, and scaling across cores and batch sizes.
- Check time divided by ``n log n`` and memory divided by ``n`` over the
  size range for a single pair. Explain deviations and report separate
  costs for preprocessing, computing ``k`` requested pairs, and returning
  dense output for ``p`` columns, which alone needs ``O(p²)`` space.
- Hold ``k`` fixed while increasing ``p``. Verify that selecting a handful
  of pairs in long form avoids quadratic work and storage in the number
  of columns, including during selection and result assembly.
- Record hardware, compiler flags, dependency versions, thread limits,
  seeds, warmups, repetitions, and timing variability. Publish reproducible
  commands and results, including where parallel execution pays off.
- Run small correctness and scaling checks in CI. Keep long benchmarks
  on controlled runners and set regression thresholds from repeated
  measurements. Recheck accuracy and memory after each optimization.
- Use the Python tutorial to show how to assess evidence of left
  censoring, inspect rank patterns, choose a perspective, and interpret
  scaling, completeness, diagonals, and p-values with the 2.0 API.
- Write a 1.x to 2.0 migration guide once the API and CLI are stable.
  Show before-and-after Python calls and commands. Explain how changes
  to defaults, missing values, result shapes, and output files affect
  existing analyses, including when numerical results can change.

Change
~~~~~~

- Update the README with the method's assumptions, installation options,
  a dependency table, and runnable vector, matrix, and CLI examples.
  Match the documented result fields to the actual returns.
- Build the Sphinx tutorial, CLI reference, API reference, and license
  pages using ``recount3``'s theme, Napoleon, autodoc, and intersphinx.
  Check links, signatures, and examples against the installed package.
- Verify the migration examples against 1.7.1 and 2.0. Link to the
  relevant guide sections from the changelog.

9. Release verification and publication
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Change
~~~~~~

- Recheck every R export and dataset against the recorded revision and
  review subsequent changes. Regenerate the fixtures, run both example
  workflows, and resolve unexplained differences before release.
- Enforce ``recount3``'s 100 percent Python coverage threshold with branch
  and subprocess tracking. Verify native paths against the reference
  tests and run the full lint, test, benchmark, and documentation checks.
- Prepare reusable release jobs that verify the exact version on TestPyPI
  and promote the tested artifacts to PyPI with trusted publishing and
  attestations. Run the suite against each installed distribution with
  checkout imports disabled.
- Build and validate the source distribution and platform wheels. Test
  clean installs from each, including wheel installs without a compiler
  or Cython. Verify the extension, type marker, data, and license notices.
- Synchronize the package version, expected version, ``CITATION.cff``,
  and dated changelog. Reconcile the paper's volume and issue across
  the citation and README. Tag ``v2.0.0`` and deploy the documentation
  to GitHub Pages after PyPI verification succeeds.
