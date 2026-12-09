"""Sphinx configuration for the veyl-tfhe reference."""

from importlib.metadata import version as package_version
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

project = "veyl-tfhe"
copyright = "2026, Vladymyr"
author = "Vladymyr"
release = package_version("veyl-tfhe")
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.mathjax",
    "sphinx.ext.githubpages",
    "sphinx_autodoc_typehints",
]
source_suffix = {".rst": "restructuredtext"}
master_doc = "index"
language = "en"
html_theme = "alabaster"

# External standard-library and NumPy references emitted by sphinx_autodoc_typehints.
nitpick_ignore = [
    ("py:data", "typing.Optional"),
    ("py:class", "numpy.ndarray"),
]
