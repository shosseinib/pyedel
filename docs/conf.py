"""Build the versioned public documentation from the installed distribution."""

from importlib.metadata import version

from pygments.lexers.special import TextLexer

project = "PyEDEL"
release = version("pyedel")
version = release
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "myst_parser"]
root_doc = "index"
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
exclude_patterns = ["_build", "**/.DS_Store"]
html_theme = "furo"
html_static_path = ["_static"]
templates_path = ["_templates"]
html_js_files = [("pyedel-versions.js", {"defer": "defer"})]
html_css_files = ["pyedel-polish.css"]
napoleon_numpy_docstring = True
napoleon_google_docstring = False
autodoc_typehints = "signature"
autodoc_inherit_docstrings = False
autodoc_preserve_defaults = True
myst_heading_anchors = 3


def setup(app):
    # Keep existing Markdown Mermaid sources readable without a JS renderer.
    app.add_lexer("mermaid", TextLexer)
