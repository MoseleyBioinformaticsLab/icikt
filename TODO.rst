TODO
====

2.0.0
-----

1. Input handling and numerical correctness
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Add
~~~

- Group optional runtime features under ``all`` as they are introduced.
  Test that each feature names the extra to install when its dependencies
  are missing and that unrelated features still work.

2. R feature parity
^^^^^^^^^^^^^^^^^^^

Add
~~~

- Expose Pearson and Spearman correlations through
  ``cor_fast()``. Accept two vectors or a matrix.
  Return coefficients and p-values in matrix or long form, elapsed time,
  and the number of observations used per pair.
- Match ``everything``, ``all.obs``, ``complete.obs``, and
  ``pairwise.complete.obs`` for ``cor_fast()``. Reject unsupported
  policies. Test a missing value in an unrelated column, insufficient
  observations, and selection by sample or pair in ``cor_fast()``.
- Check that ``cor_fast()`` honors all three alternatives for both methods
  and applies the continuity correction only where R does. Verify against
  ``stats::cor.test()`` that Spearman ranks and ties are determined after
  filtering each pair.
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
  fixture and check 1,520 successes in 1,900 trials. Include regression
  tests for the verified censoring counts in both yeast sample classes.

3. Cython optimization, matrix execution and diagnostics
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Change
~~~~~~

- Provide a serial path that avoids a process pool and shared memory.
  Use it as the reference for parallel results and for small workloads.
- Profile each analysis on short and long vectors and on representative
  matrices. Separate Python call overhead, array copies, sorting,
  numerical work, and result assembly. Keep these timings and verified
  outputs as a baseline for each Cython change.
- Benchmark Cython implementations against the existing Python and
  NumPy paths in release builds. Adopt even small speedups that exceed
  run-to-run variation. Measure both the operation and the full call,
  including peak memory and regressions on other input sizes. Verify
  numerical accuracy, input preservation, and supported dtypes and
  strides before switching implementations.
- Test whether combining Pearson centering, scaling, and accumulation
  in Cython reduces time and temporary allocations. Measure the
  Student t probability series and continued fraction separately.
  Preserve precision for large offsets, extreme scales, nearly perfect
  correlations, and small tail probabilities.
- Benchmark Cython for Spearman ranking, averaging ties, rank products,
  and p-values. Measure exact distribution construction separately from
  cached lookups. Check all three inference methods at the sample size
  cutoffs and when pairwise deletion removes the last tie.
- Apply the same Cython comparisons to remaining Kendall calculations,
  missing-value filtering, completeness, censoring and binomial tails,
  medians, noise generation, and rank ordering. Recheck complexity and
  agreement with the reference tests after each change.
- Generate and process requested comparisons in bounded batches. Avoid
  allocating every pair or collecting every worker result at once.
- Evaluate reusing per-column masks, ranks, and sort orders. Verify that
  local removal of shared missing rows and pairwise deletion still give
  the correct tie counts and effective sample sizes.
- Benchmark Cython for pair selection, batch processing, and result
  assembly. Measure the effect of reusing temporary buffers and reducing
  calls between Python and Cython, especially for many short pairs.
  Release the GIL around native work where safe and check concurrent
  calls for shared state and buffer lifetime errors.
- Compare threads with processes using the optimized paths. Measure
  startup, data transfer, memory per worker, and throughput before
  choosing the default. Preserve control over worker count and chunk
  size, including the option to use all available cores.
- Check deterministic results and ordering across platforms, chunk sizes,
  concurrent calls, and worker counts. Verify cleanup after worker
  failures and interruption on each supported platform. Fail instead of
  waiting indefinitely when spawned workers cannot import the calling
  script, as with a script read from standard input.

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

4. Command line and compatibility
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Change
~~~~~~

- Replace ``docopt`` with the standard library's ``argparse`` and drop the
  ``docopt`` dependency. Share one entry point between ``icikt`` and
  ``python -m icikt``. Follow ``recount3``'s conventions for subcommands,
  help, version reporting, and validation. Keep imports free of side effects.
  Replace the ``iciktArray`` and ``leftCensor`` commands with subcommands
  for the 2.0 analyses, without aliases.

Fix
~~~

- Keep exit codes documented when switching parsers. Verify stdout,
  stderr, exit codes, and saved results for both entry points, including
  usage errors, invalid class files, worker errors, and failed writes.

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

5. Benchmarks and documentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Add
~~~

- Benchmark each optimized kernel, the vector and matrix APIs, and the
  CLI against 1.7.1, R's ``ICIKendallTau``, and comparable SciPy routines.
  Use identical inputs, missingness rules, inference methods, and worker
  counts. Check numerical agreement before comparing speed. Keep R and
  benchmark tools out of the wheel's runtime requirements.
- Vary vector length geometrically, then vary column count and requested
  pair count independently. Include sorted, reversed, random, tie-heavy,
  sparse, and nearly empty inputs with shared and disjoint missingness.
  Cover both perspectives, real datasets, and different memory layouts.
- Measure wall time, CPU time, comparisons per second, and peak memory
  across workers. Compare cold and warm runs, dense and long output,
  selected and exhaustive pairs, and scaling across cores and batch sizes.
- Check time divided by ``n`` for Pearson and by ``n log n`` for rank
  correlations that require sorting. Measure exact inference separately.
  Check memory divided by ``n`` for a single pair over the size range.
  Explain deviations and report separate costs for preprocessing,
  computing ``k`` requested pairs, and returning dense output for ``p``
  columns, which alone needs ``O(p²)`` space.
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
  scaling, completeness, diagonals, and p-values with the 2.0 API. Show
  how to apply known feature or sample detection limits by marking
  values below them as NaN before the analysis.
- Write a 1.x to 2.0 migration guide once the API and CLI are stable.
  Show before-and-after Python calls and commands. Explain how changes
  to defaults, missing values, result shapes, and output files affect
  existing analyses, including when numerical results can change.

Change
~~~~~~

- Update the README with the method's assumptions, installation options,
  and runnable vector, matrix, and CLI examples.
  Match the documented result fields to the actual returns.
- Build the Sphinx tutorial, CLI reference, API reference, and license
  pages using ``recount3``'s theme, Napoleon, autodoc, and intersphinx.
  Check links, signatures, and examples against the installed package.
- Verify the migration examples against 1.7.1 and 2.0. Link to the
  relevant guide sections from the changelog. Restate unreleased entries
  that refer to 1.x names in terms of the 2.0 API.

6. Release verification and publication
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Change
~~~~~~

- Recheck every R export and dataset against the recorded revision and
  review subsequent changes. Regenerate the fixtures, run both example
  workflows, and resolve unexplained differences before release.
- Enforce ``recount3``'s 100 percent Python coverage threshold with branch
  and subprocess tracking. Verify native paths against the reference
  tests and run the full lint, test, benchmark, and documentation checks.
  Coverage.py 7.18.0 sometimes prints its collector stack to the stdout
  of a traced CLI subprocess, which failed ``test_tsv_output`` in two of
  five runs.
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
