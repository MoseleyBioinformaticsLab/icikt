Contributing to icikt
=====================

Use the `issue tracker`_ for bug reports, feature requests, and questions
about the statistical methods. See `the roadmap`_ for planned work.

.. _issue tracker: https://github.com/MoseleyBioinformaticsLab/icikt/issues
.. _the roadmap: TODO.rst

.. contents:: Contents
   :local:
   :depth: 1
   :backlinks: none

Reporting bugs and requesting features
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a bug report, include the output of ``icikt --version``, your operating
system, Python and NumPy versions, and a minimal example. Give the
expected and observed results and any traceback or CLI output. For a build
failure, include the installation command and the first compiler error.

For numerical discrepancies, a few rows of synthetic data usually suffice.
Preserve ties, missing values, and column order. Include the perspective,
missing-value settings, and any scaling or selection options. When comparing
against R, give the package version and the exact call on the same data.

For a feature request, describe the analysis you want to run and show the
input and output you would expect from Python or the CLI.

Development environment
~~~~~~~~~~~~~~~~~~~~~~~

Use Python 3.10 or newer, a C compiler, and the development headers for
your Python installation. Run these commands from the repository root on
Linux or macOS.

.. code:: bash

   python3 -m venv .venv
   . .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install -e ".[dev,docs]"
   icikt --version

Use ``.[dev]`` for testing, linting, and packaging, or ``.[docs]`` for
building the Sphinx documentation.

On Windows, create the environment with ``py -m venv .venv`` and activate
it in PowerShell with ``.\.venv\Scripts\Activate.ps1``. Run the same
``python`` and ``icikt`` commands in the activated environment.

Editing Python and Cython
~~~~~~~~~~~~~~~~~~~~~~~~~

The editable install picks up changes to Python modules in ``src/icikt``
on the next interpreter run. After editing the Cython source, rebuild the
extensions and check which binaries a fresh interpreter loads.

.. code:: bash

   python -m pip install --no-deps -e .
   python -c "from icikt import _binomial; print(_binomial.__file__)"
   python -c "from icikt import _discordance; print(_discordance.__file__)"
   python -c "from icikt import _formatting; print(_formatting.__file__)"
   python -c "from icikt import _masking; print(_masking.__file__)"
   python -c "from icikt import _moments; print(_moments.__file__)"
   python -c "from icikt import _pairs; print(_pairs.__file__)"
   python -c "from icikt import _parsing; print(_parsing.__file__)"
   python -c "from icikt import _sampling; print(_sampling.__file__)"

Edit the ``.pyx`` source directly. Leave generated C files and compiled
extensions out of your changes.

For new Python files in ``src/`` and ``test/``, copy the full license header
from ``src/icikt/version.py``, including the citation clause.

The ``dev`` extra includes Ruff and ``cython-lint``. Install Black separately
with ``python -m pip install black``. From the repository root, sort imports,
format Python files, and run both linters.

.. code:: bash

   python -m ruff check --select I --fix .
   python -m black src test docs/conf.py setup.py
   python -m ruff check .
   cython-lint src

``cython-lint`` checks ``.pyx``, ``.pxd``, and ``.pxi`` files under ``src``.
Use absolute imports and the same 80-column limit as for Python.

Use LF line endings and wrap comments and docstrings at 80 columns.
Import modules and qualify their members, for example ``import numpy as np``
and ``from icikt import _missing``. Use type annotations and Google-style
docstrings. Keep public keyword names stable when renaming local variables.
Describe array shapes, the meaning of each axis, missing-value handling,
and return values in public docstrings.

Explain in each package module's docstring what the module does, what it
contains and how the package uses it. Document every Python function in the
package, including private and nested ones, with the ``Args``, ``Returns`` or
``Yields``, and ``Raises`` sections that apply. Do not add other sections.

Ruff targets Python 3.10 and selects all stable rules compatible with
Google-style docstrings. The exceptions in ``pyproject.toml`` let Black
control trailing commas. The package root can re-export individual names.
Tests allow pytest assertions and unannotated fixture arguments. Sphinx
configuration can use its standard setting names.

When upgrading Ruff, review new rules and update the ``dev`` dependency
and ``required-version`` together.

Testing
~~~~~~~

Run the focused statistical tests while developing. Run the full suite
with branch coverage before submitting code changes. Every line and
branch of the Python code must be covered, including code that only runs
in the command or in a worker process.

.. code:: bash

   python -m pytest test/test_icikt.py test/test_left_censor.py
   python -m pytest --cov --cov-report=term-missing
   python -m coverage report --include="*.py" --fail-under=100

Run pytest from the repository root with the environment active. The CLI
tests invoke the installed ``icikt`` command and write to temporary directories.

The parity tests read checked-in results and run without R. To regenerate
them, install ``ICIKendallTau`` 1.3.1 and ``jsonlite`` in R, then run
``Rscript --vanilla test/fixtures/generate.R`` from the repository root.

To measure Cython line coverage locally, rebuild with tracing enabled.
Restore the normal build before benchmarking.

.. code:: bash

   ICIKT_CYTHON_COVERAGE=1 python -m pip install --no-deps -e .
   python -m pytest --cov --cov-report=term-missing
   python -m pip install --no-deps -e .

* Keep tests offline and use ``tmp_path`` for new file outputs. Parameterize
  related cases and give them readable IDs.
* Add a regression test for each fix. Pass the original input through the
  public API so preprocessing errors remain visible.
* Check counts and masks exactly. For floating-point results, choose a
  tolerance appropriate to the calculation and check where NaNs occur.
  Compare raw and scaled coefficients separately.
* For changes to pair counting, check a small example by hand. Include
  ties in one or both vectors and rows missing in one or both columns.
  Exercise global and local perspectives.
* For CLI changes, check exit status, stdout, stderr, and saved values.
  Compare the output with the equivalent Python call.

To benchmark all 1,124,250 pairs in the 1,500-column TSV, use a fresh
directory for the four output files.

.. code:: bash

   mkdir benchmark-output
   icikt ici-kendalltau test/small_sample.tsv --data-format=tsv --replace= \
       --output=benchmark-output/run-

Documentation
~~~~~~~~~~~~~

Update the public docstrings and relevant examples when behavior changes.
Keep installation and introductory examples in ``README.rst``. Build the
Sphinx documentation locally and open ``docs/_build/html/index.html`` to
check the affected pages. The second command runs the examples. The
command-line reference reads its options from the parser.

.. code:: bash

   python -m sphinx -W -b html docs docs/_build/html
   python -m sphinx -b doctest docs docs/_build/doctest

Describe changes that users notice under ``Unreleased`` in
``CHANGELOG.rst``. Write each entry relative to the last release, not to
earlier unreleased work. If a change affects a feature that is itself
unreleased, update the entry of that feature.

List changes that require users to update code, commands, or environments,
or that change existing results, under ``Breaking changes`` with a migration
example. Use the applicable Keep a Changelog categories for the rest and
explain any effect on existing analyses. Under ``Changed``, give the
speed or memory use measured against the last release. Use ``Internal``
for notable improvements to the code, tests, or releases. Leave out
roadmap changes, routine cleanup, and checks that led to no change.

Remove completed items from ``TODO.rst``. Start new items with an imperative
verb and place them in execution order under the target version.

Commits and pull requests
~~~~~~~~~~~~~~~~~~~~~~~~~

Use Conventional Commits with a scope naming the affected area. Keep the
subject imperative and at most 72 characters.

.. code:: text

   fix(matrix): apply missing-value markers in global mode

Branch from ``main``. Keep each commit focused on one logical change,
including its tests and documentation. Submit unrelated changes separately.
Open the pull request against ``main`` and link any relevant issues.
Summarize the motivation, effect on callers, and checks you ran. For a
performance change, include the input dimensions, missingness, worker
count, and comparable timings with verified results.

Releases
~~~~~~~~

Maintainers use semantic versioning. To prepare a release:

1. Set the new version in ``src/icikt/version.py`` (``__version__``),
   ``test/test_version.py`` (the expected version) and ``CITATION.cff``
   (``version``, with ``date-released`` set to the release date).
2. Rename the ``Unreleased`` section of ``CHANGELOG.rst`` to
   ``<version> (<YYYY-MM-DD>)``.
3. Check that CI passes on ``main``, including the build workflow.
4. Publish a GitHub release tagged ``v<version>``.

Publishing the release starts the release workflow. It builds a source
distribution and wheels, tests each of them, and stops if the package,
``CITATION.cff`` or changelog does not match the tag. It then uploads
them to TestPyPI, checks that the index serves identical files, and tests
an installation on every supported platform. After that it uploads the
same files to PyPI, repeats the checks, and deploys the documentation to
GitHub Pages.

If a release job fails, use "Re-run failed jobs". "Re-run all jobs"
builds new files, which the indexes do not accept for a version they
already have.

The build workflow also runs when a change to ``main`` or a pull request
touches the packaging files. Start it manually on GitHub to try a build.

Uploads to PyPI use trusted publishing instead of a token. The project on
PyPI must list this repository, the workflow ``package_release.yml`` and
the environment ``pypi`` as a trusted publisher.

License
~~~~~~~

Contributions are distributed under the project's
`modified Clear BSD license <LICENSE>`_, including its citation clause.
