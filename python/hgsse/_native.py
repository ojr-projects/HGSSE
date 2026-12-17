"""Lazy access to the compiled extension ``hgsse._core``.

Pure-Python modules (``reference``, ``synth``, ...) must work without the extension, so
nothing imports ``_core`` at package import time. Code that needs it calls ``core()``,
which raises a clear ImportError if the extension has not been built.
"""

from __future__ import annotations

import importlib
from types import ModuleType

_core: ModuleType | None = None
_import_error: BaseException | None = None


def core() -> ModuleType:
    """Return the ``hgsse._core`` module, importing it on first use."""
    global _core, _import_error
    if _core is None:
        if _import_error is None:
            try:
                _core = importlib.import_module("hgsse._core")
            except ImportError as exc:
                _import_error = exc
        if _core is None:
            raise ImportError(
                "The compiled extension hgsse._core is not available "
                f"({_import_error}). Build it with scripts/build.sh (dev tree) or "
                "`pip install .`."
            ) from _import_error
    return _core


def core_available() -> bool:
    """True if ``hgsse._core`` can be imported."""
    try:
        core()
    except ImportError:
        return False
    return True


def has_cuda() -> bool:
    """True if ``_core`` is importable and was compiled with the CUDA backend."""
    return core_available() and bool(core().has_cuda())
