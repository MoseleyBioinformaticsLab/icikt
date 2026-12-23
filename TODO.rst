TODO
====

2.0.0
-----

Add
~~~

- Build and test Windows ARM64 wheels for Python 3.11 and later. NumPy
  has no Windows ARM64 wheels for Python 3.10. Also test releases on
  Windows ARM64.

Change
~~~~~~

- Expand the module docstrings to explain each module's purpose, contents
  and place in the package.
- Give every Python function, including private, nested and test functions,
  a Google-style docstring with ``Args``, ``Returns`` or ``Yields``, and
  ``Raises`` filled in. Allow no other sections. Check that existing
  docstrings are accurate. The Cython functions are already complete.
