"""Configure the Sphinx documentation of icikt.

The version comes from the installed package, and autodoc reads the API
reference from its docstrings. The ``command-options`` directive lists the
options of a command from the parser itself, so the command-line reference
cannot disagree with ``--help``.
"""

from __future__ import annotations

import argparse
import re
from typing import TYPE_CHECKING

from docutils import nodes
from docutils import statemachine
from sphinx.util import docutils

from icikt import __version__
from icikt import cli

if TYPE_CHECKING:
    from sphinx import application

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

autodoc_typehints = "none"

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
}

templates_path = ["_templates"]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "sphinx_rtd_theme"


class CommandOptions(docutils.SphinxDirective):
    """List the arguments of one icikt command from its parser.

    Attributes:
        required_arguments: The directive takes the name of the command.
    """

    required_arguments = 1

    def run(self) -> list[nodes.Node]:
        """Describe every argument with its choices and default.

        Returns:
            One option description per argument, except ``--help``.

        Raises:
            KeyError: If icikt has no command with the given name.
        """
        command = self.arguments[0]
        subparsers = next(
            action
            for action in cli._build_parser()._actions
            if isinstance(action, argparse._SubParsersAction)
        )
        lines = [f".. program:: icikt {command}", ""]
        for action in subparsers.choices[command]._actions:
            if action.dest == "help":
                continue
            names = ", ".join(action.option_strings)
            value = action.metavar
            if action.choices:
                value = f"{{{','.join(action.choices)}}}"
            text = re.sub(
                r"--[a-z][a-z-]*=?|\w+\.csv", r"``\g<0>``", action.help
            )
            default = action.default
            if isinstance(default, list):
                default = ", ".join(default)
            if default not in (None, False):
                text += f" Default: ``{default}``."
            lines += [
                f".. option:: {' '.join(filter(None, (names, value)))}",
                "",
                f"   {text}",
                "",
            ]
        container = nodes.container()
        source, _ = self.get_source_info()
        self.state.nested_parse(
            statemachine.StringList(lines, source), 0, container
        )
        return container.children


def setup(app: application.Sphinx) -> None:
    """Register the directive that documents the command line.

    Args:
        app: Application that builds the documentation.
    """
    app.add_directive("command-options", CommandOptions)
