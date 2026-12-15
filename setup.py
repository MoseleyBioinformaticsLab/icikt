import Cython.Build
import numpy as np
import setuptools

ext_modules = [
    setuptools.Extension(
        "icikt.c_kendall_dis",
        sources=["src/icikt/c_kendall_dis.pyx"],
        include_dirs=[np.get_include()],
    )
]

setuptools.setup(ext_modules=Cython.Build.cythonize(ext_modules))
