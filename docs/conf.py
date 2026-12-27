"""Sphinx configuration for the tmol documentation."""

from __future__ import annotations

import os
import re
import sys
import tomllib
from pathlib import Path

import nbformat
from docutils import nodes
from sphinx.application import Sphinx

DOCS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCS_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

try:
    import pypandoc

    pandoc_dir = str(Path(pypandoc.get_pandoc_path()).parent)
    os.environ["PATH"] = f"{pandoc_dir}{os.pathsep}{os.environ['PATH']}"
except ImportError:
    pass


def _project_version() -> str:
    pyproject = REPO_ROOT / "pyproject.toml"
    with pyproject.open("rb") as handle:
        return tomllib.load(handle)["project"]["version"]


def _module_name_from_path(path: Path) -> str:
    rel = path.relative_to(REPO_ROOT).with_suffix("")
    return ".".join(rel.parts)


def _compiled_module_mocks() -> list[str]:
    mocks: set[str] = set()
    for path in (REPO_ROOT / "tmol").rglob("*.py"):
        rel_parts = path.relative_to(REPO_ROOT).parts
        if "compiled" in rel_parts or path.stem.startswith("compiled"):
            mocks.add(_module_name_from_path(path))
            if path.name == "__init__.py":
                mocks.add(".".join(rel_parts[:-1]))
    return sorted(mocks)


project = "TMol"
author = "Institute for Protein Design"
copyright = "2018-2026, Institute for Protein Design"
version = _project_version()
release = version

extensions = [
    "myst_parser",
    "nbsphinx",
    "sphinx_togglebutton",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.githubpages",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}
master_doc = "index"

exclude_patterns = [
    "_build",
    "_static/brand/README.md",
    "Thumbs.db",
    ".DS_Store",
    "README.md",
]

myst_enable_extensions = [
    "alert",  # GitHub-style > [!NOTE] blocks, used in the style guide
    "colon_fence",
    "deflist",
    "linkify",
    "substitution",
]
myst_heading_anchors = 6

nbsphinx_execute = "never"
# nbsphinx loads RequireJS on every page. 3Dmol.js is a UMD bundle, so when an
# AMD loader is present it registers as an anonymous module and never exposes
# the ``$3Dmol`` global that the tmol viewers use, leaving an empty grey box.
# ITables, the only other interactive output, loads itself as an ES module and
# does not use RequireJS, so we disable it and load 3Dmol directly with a plain
# script tag.
nbsphinx_requirejs_path = ""
nbsphinx_epilog = r"""
----

:download:`Download this notebook <{{ env.doc2path(env.docname, base=None).name }}>`
"""

# Match the RF4 tutorial treatment: collapse setup and explicitly tagged
# presentation cells while leaving every modeling operation visible. The
# selector targets only notebook input, so tables, plots, and viewers remain
# open. ``_mark_tagged_cells`` bridges Jupyter metadata to rendered HTML.
togglebutton_selector = "#Setup .nbinput, .nbinput.collapse-code"
togglebutton_hint = "show code"
togglebutton_hint_hide = "hide code"

autodoc_member_order = "bysource"
autodoc_typehints = "signature"
autodoc_warningiserror = True
napoleon_google_docstring = True
napoleon_numpy_docstring = True

autodoc_mock_imports = _compiled_module_mocks()

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    # Pin the inventory to the current supported release. The ``stable`` URL
    # serves redirect stubs whose anchors cannot be validated by linkcheck.
    "torch": ("https://docs.pytorch.org/docs/2.14", None),
}
# Documentation builds must not consume an entire GPU allocation when an
# external inventory host is slow or unavailable.
intersphinx_timeout = 10

html_theme = "pydata_sphinx_theme"
html_copy_source = False
html_show_sourcelink = False
html_baseurl = (
    os.environ["TMOL_DOCS_BASE_URL"]
    if "TMOL_DOCS_BASE_URL" in os.environ
    else "https://rosettacommons.github.io/tmol/latest/"
)
html_static_path = ["_static"]
templates_path = ["_templates"]
html_css_files = ["custom.css", "page_feedback.css"]
html_js_files = [
    "tmol-explorers.js",
    (
        "https://scripts.simpleanalyticscdn.com/latest.js",
        {"async": "async", "defer": "defer"},
    ),
    "page_feedback.js",
]
html_title = "TMol"
html_logo = "_static/brand/tmol-logo-light.svg"
html_favicon = "_static/brand/favicon.ico"
html_theme_options = {
    "logo": {
        "image_light": "_static/brand/tmol-logo-light.svg",
        "image_dark": "_static/brand/tmol-logo-dark.svg",
        "alt_text": "TMol documentation — Home",
    },
    "show_nav_level": 2,
    "collapse_navigation": False,
    "navigation_depth": -1,
    "globaltoc_collapse": False,
    "globaltoc_includehidden": True,
    "globaltoc_maxdepth": 2,
    "header_links_before_dropdown": 5,
    "navbar_start": ["navbar-logo"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/RosettaCommons/tmol",
            "icon": "fa-brands fa-github",
        },
        {
            "name": "Paper (arXiv)",
            "url": "https://arxiv.org/abs/2611.21857",
            "icon": "fa-solid fa-file-lines",
        },
    ],
}


def _mark_tagged_cells(app: Sphinx, doctree: nodes.document, docname: str) -> None:
    """Copy the ``collapse-code`` notebook tag onto rendered input cells."""

    source = Path(str(app.env.doc2path(docname)))
    if source.suffix != ".ipynb":
        return
    tagged = {
        cell.source.strip()
        for cell in nbformat.read(source, as_version=4).cells
        if cell.cell_type == "code"
        and "collapse-code"
        in (cell.metadata["tags"] if "tags" in cell.metadata else [])
    }
    for node in doctree.findall(nodes.container):
        if "nbinput" not in node["classes"]:
            continue
        *_, code = node.findall(nodes.literal_block)
        if code.astext().strip() in tagged:
            node["classes"].append("collapse-code")


def _viewcode_backlinks(app, pagename, templatename, context, doctree):
    """Link each shared implementation back to its documented public name."""
    if not pagename.startswith("_modules/"):
        return

    # Sphinx uses one import prefix per source file (sphinx-doc/sphinx#6651).
    # Keep the destination page and match the full class/member name there.
    anchors = {}
    for _, _, _, doc, anchor, _ in app.env.get_domain("py").get_objects():
        uri = app.builder.get_relative_uri(pagename, doc)
        anchors.setdefault(uri, set()).add(anchor)

    def public_link(match):
        prefix, name, uri, target = match.groups()
        ids = anchors.get(uri, ())
        if target not in ids:
            found = [i for i in ids if i.endswith("." + name)]
            if len(found) == 1:
                return prefix + found[0]
        return match[0]

    context["body"] = re.sub(
        r'(<div class="viewcode-block" id="([^"]+)">\s*'
        r'<a class="viewcode-back" href="([^"#]+)#)([^"]+)',
        public_link,
        context["body"],
    )


def _strip_published_notebook_outputs(app: Sphinx, exception: Exception | None) -> None:
    """Clear code-cell outputs from emitted downloadable notebooks."""
    if exception is not None:
        return
    for path in Path(app.outdir).rglob("*.ipynb"):
        notebook = nbformat.read(path, as_version=4)
        changed = False
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            had_execution = cell.metadata.pop("execution", None) is not None
            if cell.outputs or cell.execution_count is not None or had_execution:
                cell.outputs = []
                cell.execution_count = None
                changed = True
        if changed:
            nbformat.write(notebook, path)


def setup(app: Sphinx) -> None:
    app.connect("doctree-resolved", _mark_tagged_cells)
    app.connect("html-page-context", _viewcode_backlinks)
    app.connect("build-finished", _strip_published_notebook_outputs)
