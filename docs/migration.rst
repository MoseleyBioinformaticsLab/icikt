Migrating from 1.x to 2.0
=========================

Version 2.0 renames the functions and commands and returns named results.
Most correlations, p-values and maximum tau values stay the same. This
guide shows how to update your code and which analyses to rerun. It was
checked against version 1.7.1.

.. contents:: Contents
   :local:
   :backlinks: none

Will my results change?
-----------------------

For most data, every comparison between two different samples gives the
same correlation. P-values can differ in the last digits. Rerun an
analysis if any of these apply.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Your analysis
     - What changes
   * - Used the global perspective, the default for matrices, on data
       that combine zeros with NaN or negative values, or that contain
       positive infinity
     - Zeros and infinities now rank as missing. See
       :ref:`migration-missing`.
   * - Used class labels to test for left censoring
     - Version 1.x assigned each label to the wrong sample. The counts
       and p-value can change.
   * - Selected samples with ``--include``, a list, an array or a NumPy
       integer
     - Version 1.x ignored the selection and compared all pairs. Scaled
       correlations can change with the selection.
   * - Had more than 77,936 features
     - Version 1.x could return wrong correlations and maximum tau values
       because of an integer overflow.
   * - Included a sample without any observed values
     - Its statistics are now NaN. Scaled correlations of the other
       samples can change slightly.
   * - Had NaN together with very large values, above about 2 million for
       ``float32`` or 2 × 10\ :sup:`15` for ``float64``
     - Missing values no longer tie with the smallest observation.
   * - Read the diagonals of the raw correlations or maximum tau values
     - They were zero and now follow R. See :ref:`migration-results`.

Install version 2.0
-------------------

Version 2.0 needs Python 3.10 or later and NumPy 2.0 or later.

.. code:: bash

   python -m pip install --upgrade "icikt>=2"

NumPy is the only dependency. If your own code uses SciPy, install it
separately, because icikt no longer brings it in.

Update Python code
------------------

.. list-table::
   :header-rows: 1

   * - 1.x
     - 2.0
   * - ``icikt()``
     - :func:`~icikt.ici_kt`
   * - ``iciktArray()``
     - :func:`~icikt.ici_kendalltau`
   * - ``leftCensorTest()``
     - :func:`~icikt.test_left_censorship`
   * - ``left_censorship.calcMatrixMedians()``
     - :func:`~icikt.calculate_matrix_medians` with ``na_rm=True``

Import everything from ``icikt``. The ``icikt.methods``,
``icikt.left_censorship`` and ``icikt.utility`` modules are gone.

Pass options by name. These keywords changed:

.. list-table::
   :header-rows: 1

   * - 1.x
     - 2.0
   * - ``globalNA``
     - ``global_na``
   * - ``scaleMax``
     - ``scale_max``
   * - ``diagGood``
     - ``diag_good``
   * - ``includeOnly``
     - ``include_only``
   * - ``nProcess``
     - ``workers``, an integer or ``"all"``
   * - ``chunkSize``
     - ``chunk_size``, now ``"auto"`` by default
   * - ``sampleClasses``
     - ``sample_classes``

Two samples
~~~~~~~~~~~

.. testsetup::

   import numpy as np
   import icikt

   x = np.array([5.0, 4.0, 3.0, 2.0, 1.0, np.nan, np.nan, np.nan])
   y = np.array([4.0, 5.0, 3.0, 1.0, 2.0, np.nan, np.nan, np.nan])
   data = icikt.load_example("yeast_missing").to_numpy()[:, 44:52]
   data = data.astype(float)
   classes = np.repeat(["snf2", "wt"], 4)

.. code:: python

   # 1.x
   tau, pvalue, tau_max = icikt.icikt(x, y)

.. testcode::

   # 2.0
   result = icikt.ici_kt(x, y, perspective="global")
   tau, pvalue, tau_max = result.tau, result.pvalue, result.tau_max

**Pass the perspective.** The default for two samples changed from
``"global"`` to ``"local"``, as in R. Without the option, the call still
works but drops features missing from both samples.

Version 1.x could replace NaNs in ``x`` and ``y`` with numbers. Both
vectors now stay unchanged.

.. _migration-results:

Sample matrices
~~~~~~~~~~~~~~~

.. code:: python

   # 1.x
   out, raw, pvalues, maxima = icikt.iciktArray(
       data, scaleMax=False, nProcess=4
   )

.. testcode::

   # 2.0
   result = icikt.ici_kendalltau(data, scale_max=False)
   out, raw = result.cor, result.raw
   pvalues, maxima = result.pvalue, result.tau_max

To run in parallel, add ``workers=4``. In a script, keep such calls under
``if __name__ == "__main__":``. Calls with one worker no longer need it,
and they often run faster than several workers did in 1.x.

By default, the diagonals of ``raw`` and ``tau_max`` were zero in 1.x,
except that ``raw`` matched the output without scaling. Now ``raw`` has
the same diagonal as ``cor``, the relative number of observed values, and
the diagonal of ``tau_max`` is one. If your code relies on the zeros,
restore them.

.. testcode::

   result = icikt.ici_kendalltau(data)
   np.fill_diagonal(result.raw, 0)
   np.fill_diagonal(result.tau_max, 0)

Skipped pairs are still zero. Use ``result.compared`` to tell them from
pairs with a correlation of zero.

Selected pairs
~~~~~~~~~~~~~~

A single column number and a tuple of two equal-length lists work as
before. A list, an array of column numbers or a NumPy integer now also
selects samples instead of being ignored.

.. code:: python

   # 1.x
   out, raw, pvalues, maxima = icikt.iciktArray(
       data, includeOnly=([0, 1], [2, 3])
   )

.. testcode::

   # 2.0
   result = icikt.ici_kendalltau(data, include_only=([0, 1], [2, 3]))

To include a comparison of a sample with itself, pass
``diag_good=False``. Otherwise it raises an error.

Left censoring
~~~~~~~~~~~~~~

.. code:: python

   # 1.x
   test, counts = icikt.leftCensorTest(data, sampleClasses=classes)
   trials, successes, pvalue = test.n, test.k, test.pvalue

.. testcode::

   # 2.0
   result = icikt.test_left_censorship(data, sample_classes=classes)
   trials, successes = result.trials, result.successes
   pvalue = result.pvalue
   snf2_trials, snf2_successes = result.class_counts["snf2"]

**Rerun tests with class labels.** Version 1.x gave each label to the
sample before it, and the first label to the last sample. Pass one label
per sample in column order. If you shifted the labels to work around
this, remove the shift.

Version 1.x also replaced zeros and infinities in ``data`` with NaN.
The matrix now stays unchanged. If later steps relied on that, replace
the values yourself.

.. testcode::

   data = np.where(np.isinf(data) | (data == 0), np.nan, data)

.. _migration-missing:

Check missing values
--------------------

By default, both versions treat zero, NaN and infinities as missing. With
the global perspective, however, 1.x used this only to count observed
values. It still compared zeros and infinities as ordinary numbers. Now
they rank below every other value in the sample, as NaN does.

For example, the zero below used to rank above -2, for a raw correlation
of 0.67. Now it is missing and ranks lowest.

.. doctest::

   >>> values = np.array([[0, 1], [-2, 2], [4, 3], [6, 4]])
   >>> float(icikt.ici_kendalltau(values).raw[0, 1])
   1.0

Correlations do not change if zero is the only missing marker in the data
and no observed value is negative. The local perspective is unaffected.

If zero is a real measurement, leave it out of the markers. Pass only NaN
to repeat the comparisons of 1.x. The diagonals then count zeros and
infinities as observed.

.. doctest::

   >>> result = icikt.ici_kendalltau(values, global_na=[np.nan])
   >>> print(f"{result.raw[0, 1]:.2f}")
   0.67

Update commands
---------------

.. code:: bash

   # 1.x
   icikt iciktArray data.csv --mode=local --output=run-
   icikt leftCensor data.csv --samples=classes.csv

   # 2.0
   icikt ici-kendalltau data.csv --mode=local --output=run-
   icikt left-censor data.csv --samples=classes.csv

The other options keep their names and meaning, and the four output files
keep their names and layout. Check scripts for these differences:

- ``--include`` had no effect in 1.x. It now selects the pairs involving
  one sample. Remove it to compare all pairs.
- Existing output files are no longer overwritten. Use a new ``--output``
  prefix or remove the old files first.
- Errors now return status 1 and go to standard error. Version 1.x could
  print an error and return status 0.
- The defaults for missing values, the diagonals and the order of class
  labels changed as described above. Use ``--replace=nan`` for
  ``global_na=[np.nan]``.
- ``left-censor`` prints the new result, so update code that parses it.
- ``icikt --version`` prints ``icikt`` before the version number.
- ``python -m icikt`` now runs the command. It did nothing in 1.7.1.

Fix rejected input
------------------

Some input that 1.x accepted now raises an error.

- Text other than ``NA`` in a data file used to become NaN. Declare each
  other missing marker, for example ``--na-value=ND``. Remove comments
  and blank lines from data files and class files.
- A misspelled perspective used to mean global. Use ``"global"`` or
  ``"local"``.
- ``scale_max`` and ``diag_good`` must be booleans. The string
  ``"False"`` used to count as true.
- ``workers`` must be a positive integer or ``"all"``. The string ``"4"``
  no longer works in Python.
- Matrices must hold integers or floating-point numbers. Convert boolean
  data with ``data.astype(int)`` and pass ``global_na=[]`` if zero is a
  measurement. For left censoring, convert integers with
  ``data.astype(float)``.

Compare old and new results
---------------------------

To check an analysis, save its results with 1.x, rerun it with 2.0 under
another prefix and compare the matrices. Leave out the diagonals, which
are expected to differ.

.. code:: python

   import numpy as np

   for name in ("outArray", "corrArray", "pValArray", "tMaxArray"):
       old = np.loadtxt(f"old-{name}.csv", delimiter=",")
       new = np.loadtxt(f"new-{name}.csv", delimiter=",")
       pairs = np.triu_indices(len(old), 1)
       same = np.allclose(
           old[pairs], new[pairs], rtol=0, atol=1e-10, equal_nan=True
       )
       print(name, "same" if same else "different")

If they differ, look for the cause in the table at the top.
