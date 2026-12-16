icikt
=====

Description
--------------
The ``icikt`` package handles missing data before calculating a correlation
between datasets for variables. The missing values are treated as information from a 
left-centered distribution perspective and are included in the calculation of concordant
and discordant pairs used in calculating the correlation value.

Full API documentation, user guide, and tutorial can be found on Github_Pages_

Installation
--------------
The ``icikt`` package runs under Python 3.10+. Use pip_ to install.
Starting with Python 3.4, pip_ is included by default.


Install on Linux, Mac OS X
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   python3 -m pip install icikt


Install on Windows
~~~~~~~~~~~~~~~~~~

.. code:: bash

   py -3 -m pip install icikt


Upgrade on Linux, Mac OS X
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   python3 -m pip install icikt --upgrade


Upgrade on Windows
~~~~~~~~~~~~~~~~~~

.. code:: bash

   py -3 -m pip install icikt --upgrade



Get the source code
~~~~~~~~~~~~~~~~~~~
Code is available on GitHub: https://github.com/MoseleyBioinformaticsLab/icikt

To clone the repo, first make sure you have git_ installed:

.. code:: bash

   git clone https://github.com/MoseleyBioinformaticsLab/icikt.git


Dependencies
~~~~~~~~~~~~

A ✓ marks a tested platform. CI covers Python 3.10 through 3.15 on Linux
and Python 3.10 and 3.15 on macOS and Windows. On Linux, Python 3.10
also runs with the minimum supported versions of NumPy and SciPy.

.. list-table::
   :header-rows: 1

   * - Install target and feature
     - Linux
     - macOS
     - Windows
     - Direct dependencies
   * - | ``icikt``
       | Kendall tau correlations,
       | left-censoring tests, and CLI
     - ✓
     - ✓
     - ✓
     - | ``docopt>=0.6.2,<0.7``
       | ``numpy>=2.0,<3.0``
       | ``scipy>=1.13,<2.0``
   * - | Source build
       | Compiled extension
     - ✓
     - ✓
     - ✓
     - | ``setuptools>=77.0.3``
       | ``Cython>=3.0.10,<4``
       | ``numpy>=2.0,<3.0``

Wheels include the compiled extension. When building from source, pip_
installs the build dependencies in an isolated environment. You also need
a C compiler and the development headers for your Python version.

The `contributing guide`_ covers the ``dev`` and ``docs`` extras.


Basic usage
-----------

To use the ``icikt`` package, input a 2d array with n columns each representing
an array of data for a variable. The `iciktArray` will return two n x n 2d arrays for correlations and p-values.
Each element will correspond to the result of a combination of two columns in the input array. iciktArray can also
be called from the command-line interface given the file path for the data along with several optional parameters(more in docs/tutorial).

Running through command line :

.. code:: bash

        icikt iciktArray /path/to/file.tsv --data-format=tsv --replace=None

Running through python script :

.. code:: python

        import numpy as np
        import icikt

        dataArray = np.genfromtxt('/path/to/file.tsv', delimiter="\t")
        # or with random values
        dataArray = np.random.randn(100, 2)

        # running just 2 arrays with icikt
        corr, pVal, tMax = icikt.icikt(dataArray[:,0], dataArray[:,1])
        
        # running all combinations with iciktArray
        scaled, corrRaw, pVals, tauMax = icikt.iciktArray(dataArray)

        
Citation
--------

If you use the ``icikt`` package in your work, please cite the related publication:

* R.M. Flight, P.S. Bhatt, H.N.B. Moseley. "Information-Content-Informed Kendall-Tau Correlation Methodology: Interpreting Missing Values in Metabolomics as Potentially Useful Information." *Metabolites* (2026) 16:4, doi: `10.3390/metabo16040245`_

License
-------

A modified Clear BSD License


Copyright (c) 2021, Praneeth S. Bhatt, Robert M. Flight, Hunter N.B. Moseley
All rights reserved.


Redistribution and use in source and binary forms, with or without
modification, are permitted (subject to the limitations in the disclaimer
below) provided that the following conditions are met:


* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.
  
* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.
  
* Neither the name of the copyright holder nor the names of its contributors may be used
  to endorse or promote products derived from this software without specific
  prior written permission.
  
* If the source code is used in a published work, then proper citation of the source
  code must be included with the published work.
  
  
NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY THIS
LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
DAMAGE.


.. _Github_Pages: https://moseleybioinformaticslab.github.io/icikt/
.. _contributing guide: https://github.com/MoseleyBioinformaticsLab/icikt/blob/main/CONTRIBUTING.rst
.. _pip: https://pip.pypa.io/
.. _git: https://git-scm.com/book/en/v2/Getting-Started-Installing-Git/
.. _10.3390/metabo16040245: https://doi.org/10.3390/metabo16040245
