"""
setup.py — Build .pyx files into compiled .pyd/.so extensions.

    python setup.py build_ext --inplace
    pip install -e .          # editable install (uses .pyx as .py fallback)
    pip install .             # full install with compiled extensions
"""

import os
from pathlib import Path
from setuptools import setup, find_packages

# Try Cython — fall back to plain .py for the .pyx files
try:
    from Cython.Build import cythonize
    HAS_CYTHON = True
except ImportError:
    HAS_CYTHON = False


def collect_extensions():
    """Find all .pyx files under src/rrdbnet/ (excluding __init__.py)."""
    src = Path("src")
    pyx_files = sorted(src.rglob("*.pyx"))
    if not pyx_files:
        return []

    from setuptools import Extension

    extensions = []
    for pyx in pyx_files:
        # Convert path to dotted module name:
        #   src/rrdbnet/model.pyx  →  rrdbnet.model
        parts = pyx.relative_to(src).with_suffix("").parts
        module_name = ".".join(parts)
        extensions.append(Extension(module_name, [str(pyx)]))

    return extensions


ext_modules = []
if HAS_CYTHON:
    exts = collect_extensions()
    if exts:
        ext_modules = cythonize(
            exts,
            compiler_directives={"language_level": "3"},
        )


setup(
    ext_modules=ext_modules,
)
