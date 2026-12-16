Changelog
=========

Unreleased
----------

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
- Added offline comparisons with ``ICIKendallTau`` 1.2.21 for global and
  local correlations on vectors and matrices, and for left censoring.
  The tests check counts, observation masks, and NaN positions exactly
  and use explicit tolerances for floating-point results. Included the
  fixtures and their standalone R generator in the source distribution.
- Added an independent pair counter to the test suite. Checked concordant
  and discordant pairs, marginal and joint ties, tau-b, maximum tau, and
  completeness against hand-worked examples. Compared both coefficients
  with ``icikt()`` on 820 exhaustive and 128 seeded random cases per
  perspective. Extended the shared R fixture to check completeness.
- Checked symmetry, joint row permutations, and strictly increasing
  transformations of observed values in both perspectives. Verified
  ``abs(tau) <= tau_max <= 1`` for defined coefficients in the exhaustive
  and randomized comparisons.

Changed
~~~~~~~

- Moved dependency declarations from ``requirements.txt`` to ``pyproject.toml``.
  Raised the minimum versions of NumPy to 2.0, SciPy to 1.13, and Cython
  to 3.0.10. To install from a checkout, run ``python -m pip install .``
  in place of ``pip install -r requirements.txt``.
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
  memory, and results across the package, CLI, and tests. Renamed
  ``icikt.methods.globalShm`` to ``_shared_buffer``. Public function names,
  keyword arguments, and CLI output filenames are unchanged.
- Completed Python function annotations across the package, CLI, and
  tests. Specified NumPy input and result types, shared-memory worker
  arguments, and the scalar and paired column selections accepted by
  ``includeOnly``. Corrected the return type of ``leftCensorTest`` to a
  binomial test result and per-class counts. Removed an unreachable
  branch that would have dropped class labels.
- Rewrote Python docstrings in Google style and enabled Napoleon in
  Sphinx. The API reference now covers all three package-level functions
  and omits multiprocessing helpers. Documented missing values, ties,
  input mutation, matrix scaling, and the class-label shift in
  ``leftCensorTest``. Updated CLI help to show the installed ``icikt``
  command and clarify that ``--include`` currently has no effect.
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
- Built explicit sample pairs directly from ``includeOnly`` without first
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
- Scoped shared memory to each ``iciktArray()`` call. Workers attach once
  and rank private copies of the selected columns. Added tests for
  concurrent calls, shared input preservation, setup errors, and
  interruption during computation.
- Renamed two module helpers and their parameters. In ``icikt.utility``,
  ``setupMissingMatrix`` became ``missing_value_mask(data, markers)``. In
  ``icikt.left_censorship``, ``calcMatrixMedians`` became
  ``calculate_matrix_medians(data, use)``. Limited Ruff exceptions to the
  existing camelCase names and positional arguments in the signatures
  of ``iciktArray()`` and ``leftCensorTest()``.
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
- Replaced the remaining matrix and CLI smoke tests with checks for all
  four correlation matrices, missing markers, worker warnings, and
  failures. Passed unprocessed missing values through the public API.
  Verified class labels, trial and success counts, and the one-sided
  binomial p-value for 1,520 successes in 1,900 trials.

Removed
~~~~~~~

- Removed import-time compilation and the empty ``icikt.kendall_dis``
  fallback. If the compiled extension cannot load, icikt now raises an
  ``ImportError`` with rebuild instructions. From a source checkout, run
  ``python -m pip install -e .`` before importing icikt.
- Removed commented-out code from the p-value calculation and an unused
  ``addUniformNoise`` draft. Clarified the comments on
  rounding and ties and wrapped the worker-count warning.
- Removed the module-level ``_shared_buffer`` and the worker helpers
  ``initialize_global_data()``, ``get_global_data()``, and ``icikt_mp_wrapper()``
  from ``icikt.methods``.

Fixed
~~~~~

- Both CLI commands now report missing input files by path and exit
  with status 1. Fixed a ``KeyError`` when the ``--samples`` file was missing.
  Invalid option messages identify the option and rejected value, including
  ``--diag``, which previously reported the value of ``--scale``.
- Fixed CLI analysis and output errors that appeared on stdout with a
  successful exit status. Both commands now report these errors on stderr
  and exit with status 1.
- ``icikt()`` now checks that both arrays are one-dimensional and equally
  long before filtering missing features. Both perspectives raise
  ``ValueError`` for invalid shapes or lengths. Previously, local filtering
  could flatten matrices or raise a NumPy indexing error.
- Fixed ``iciktArray()`` terminating the calling process for malformed
  ``includeOnly`` tuples. Before starting workers, it now raises
  ``ValueError`` for invalid pair shapes, ``TypeError`` for noninteger
  index sequences, and ``IndexError`` for out-of-bounds paired indices.
- Fixed a race that could make overlapping ``iciktArray()`` calls use the
  same matrix. The function now releases shared memory if copying the
  input fails and raises ``TypeError`` before sharing arrays containing
  Python object references.
- Fixed spurious correlations when either sample consists entirely of
  NaNs. Both perspectives now return NaN for tau-b, its p-value, and
  maximum tau without warning. Checked both argument orders against
  ``ICIKendallTau`` 1.2.21 and added regression tests for vectors and
  matrix columns.
- Fixed false ties between missing values and large observations in
  ``icikt()``. NaNs now share a rank below every observation, even when
  subtracting 0.1 from the minimum would round back to the minimum.
  Ranking preserves distinct large integers, adjacent floats, and
  infinities. It leaves input vectors unchanged and accepts read-only
  and strided views.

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
