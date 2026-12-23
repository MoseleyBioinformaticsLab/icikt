# A modified Clear BSD License
#
# Copyright (c) 2021, Praneeth S. Bhatt, Robert M. Flight, Hunter N.B. Moseley
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted (subject to the limitations in the disclaimer
# below) provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its contributors
#   may be used to endorse or promote products derived from this software
#   without specific prior written permission.
#
# * If the source code is used in a published work, then proper citation of the
#   source code must be included with the published work.
#
# NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
# THIS LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
# CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
# BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
# IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
#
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
