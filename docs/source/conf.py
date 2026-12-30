"""Sphinx configuration for the veyl-tfhe reference."""

from importlib.metadata import version as package_version
from pathlib import Path
import sys
import typing

from numpy import ndarray
from numpy.typing import NDArray


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from veyl_tfhe import _typing, integer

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


def typehints_formatter(annotation, config):
    """Describe the types that are too long or have no page."""
    if annotation == _typing.Bits:
        return "booleans, numbers or an array of them"
    if annotation is _typing.Thread:
        return ":py:class:`~veyl_tfhe.CpuThread` or ``NvidiaThread``"
    if annotation is integer.Evaluator:
        return (":py:class:`~veyl_tfhe.integer.SignedIntegerEvaluator` or "
                ":py:class:`~veyl_tfhe.integer.PlaintextSignedEvaluator`")
    origin = typing.get_origin(annotation)
    if origin in (ndarray, NDArray):  # NDArray is an alias object since NumPy 2.5
        dtype = typing.get_args(annotation)[-1]
        if origin is ndarray:
            dtype, = typing.get_args(dtype)
        return f":py:class:`numpy.ndarray` of ``{(typing.get_origin(dtype) or dtype).__name__}``"
    return None


# External standard-library and NumPy references emitted by sphinx_autodoc_typehints.
nitpick_ignore = [
    ("py:data", "types.EllipsisType"),
    ("py:data", "Ellipsis"),
    ("py:data", "False"),
    ("py:data", "True"),
    ("py:data", "typing.Any"),
    ("py:data", "typing.Literal"),
    ("py:data", "typing.Optional"),
    ("py:data", "typing.Union"),
    ("py:class", "numpy.bool"),
    ("py:class", "numpy.integer"),
    ("py:class", "numpy.ndarray"),
]
# Sphinx cannot store the function `typehints_formatter` in its cache.
suppress_warnings = ["config.cache"]
