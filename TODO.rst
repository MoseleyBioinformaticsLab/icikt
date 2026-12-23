TODO
====

2.0.0
-----

1. Release verification and publication
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Change
~~~~~~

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
