"""Backward-compatibility shim re-exporting from ``hsk.engine``."""
from __future__ import annotations

try:
    import hsk.engine as _hsk_engine
except ModuleNotFoundError:
    import os as _os
    import sys as _sys

    _src_dir = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "src"))
    if _os.path.isdir(_os.path.join(_src_dir, "hsk")) and _src_dir not in _sys.path:
        _sys.path.insert(0, _src_dir)
    import hsk.engine as _hsk_engine

from hsk.engine import *  # noqa: F401, F403
from hsk.engine import __all__  # noqa: F401


def __getattr__(name: str):
    return getattr(_hsk_engine, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_hsk_engine)))