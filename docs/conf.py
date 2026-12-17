from icikt import __version__

project = "icikt"
copyright = "2021, Praneeth S. Bhatt, Robert M. Flight, Hunter N.B. Moseley"
author = "Praneeth S. Bhatt, Robert M. Flight, Hunter N.B. Moseley"

release = __version__
version = __version__

extensions = [
    "sphinx_rtd_theme",
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.todo",
    "sphinx.ext.coverage",
    "sphinx.ext.viewcode",
    "sphinx.ext.githubpages",
]

autodoc_type_aliases = {"_Boolean": "bool | numpy.bool_"}

templates_path = ["_templates"]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "sphinx_rtd_theme"
