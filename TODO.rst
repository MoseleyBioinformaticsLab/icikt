TODO
====

2.0.0
-----

1. Documentation
^^^^^^^^^^^^^^^^

Add
~~~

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

2. Release verification and publication
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Change
~~~~~~

- Recheck every R export and dataset against the recorded revision and
  review subsequent changes. Regenerate the fixtures, run both example
  workflows, and resolve unexplained differences before release.
- Enforce ``recount3``'s 100 percent Python coverage threshold with branch
  and subprocess tracking. Verify native paths against the reference
  tests and run the full lint, test, and documentation checks.
  Coverage.py 7.18.0 sometimes prints its collector stack to the stdout
  of a traced CLI subprocess, which failed ``test_tsv_output`` in two of
  five runs.
- Prepare reusable release jobs that verify the exact version on TestPyPI
  and promote the tested artifacts to PyPI with trusted publishing and
  attestations. Run the suite against each installed distribution with
  checkout imports disabled.
- Build and validate the source distribution and platform wheels. Test
  clean installs from each, including wheel installs without a compiler
  or Cython. Verify the extensions, type marker, data, and license notices.
  Confirm that concurrent calls preserve result order and that workers
  and shared memory are released after errors and interruption on Linux,
  macOS and Windows.
- Synchronize the package version, expected version, ``CITATION.cff``,
  and dated changelog. Reconcile the paper's volume and issue across
  the citation and README. Tag ``v2.0.0`` and deploy the documentation
  to GitHub Pages after PyPI verification succeeds.
