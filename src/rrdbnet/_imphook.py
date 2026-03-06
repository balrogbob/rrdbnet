"""
Import hook that lets Python load .pyx files as plain Python source.

When the compiled Cython extensions (.pyd / .so) are not available
(e.g. during development or testing), this hook transparently loads
the .pyx source files as regular Python modules.

Usage — add to the top of __init__.py (before any .pyx imports)::

    try:
        from rrdbnet.model import RRDBNet          # compiled path
    except ImportError:
        import rrdbnet._imphook                     # installs hook
        from rrdbnet.model import RRDBNet           # now works
"""

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parent   

class _PyxFinder(importlib.abc.MetaPathFinder):
    """Find ``rrdbnet.xxx`` modules backed by ``.pyx`` files."""

    def find_spec(self, fullname, path, target=None):
        if not fullname.startswith("rrdbnet."):
            return None
        parts = fullname.split(".")
        # Skip this module itself
        if parts[-1] == "_imphook":
            return None
        rel = Path(*parts[1:]).with_suffix(".pyx")
        pyx_path = _PKG_ROOT / rel
        if pyx_path.is_file():
            return importlib.util.spec_from_file_location(
                fullname,
                pyx_path,
                loader=_PyxLoader(pyx_path),
                submodule_search_locations=None,
            )
        return None


class _PyxLoader(importlib.abc.Loader):
    """Load a ``.pyx`` file as plain Python source."""

    def __init__(self, path):
        self._path = path

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        source = self._path.read_text(encoding="utf-8")
        code = compile(source, str(self._path), "exec")
        exec(code, module.__dict__)


def install():
    """Install the .pyx import hook (idempotent)."""
    for entry in sys.meta_path:
        if isinstance(entry, _PyxFinder):
            return
    sys.meta_path.insert(0, _PyxFinder())

install()
