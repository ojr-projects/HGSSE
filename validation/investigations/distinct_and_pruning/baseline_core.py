"""M18: run this worktree's Python API on another build of the engine (e.g. the pre-M18 main
checkout's ``_core`` module), for "prune off versus the old engine" timings.

``use_core(path)`` must be called before ``import hgsse``: it loads the extension module at
``path`` as ``hgsse._core`` and wraps ``scan_cpu`` so that the M18 keyword ``prune`` is
dropped and the M18 result keys are filled in (``n_pruned`` 0, ``prune_pair_rule`` False).
Nothing else differs, so ``hgsse.scan(..., prune=False)`` then times the given engine.
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys


class _Wrapped:
    def __init__(self, mod):
        self._mod = mod

    def __getattr__(self, name):
        return getattr(self._mod, name)

    def scan_cpu(self, *args, **kwargs):
        kwargs.pop("prune", None)
        d = self._mod.scan_cpu(*args, **kwargs)
        d.setdefault("n_pruned", 0)
        d.setdefault("prune_pair_rule", False)
        return d


def use_core(path: str) -> None:
    import common  # noqa: F401  (puts this worktree's python/ on sys.path)
    path = os.path.abspath(path)
    loader = importlib.machinery.ExtensionFileLoader("hgsse._core", path)
    spec = importlib.util.spec_from_file_location("hgsse._core", path, loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    sys.modules["hgsse._core"] = mod
    import hgsse.scan as S  # noqa: E402  (after the module is in place)
    S.core = lambda: _Wrapped(mod)
