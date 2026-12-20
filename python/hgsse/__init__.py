"""HGSSE: Hard-Gap Sparse Substring Engine.

Importing the package never requires the compiled extension ``hgsse._core``; only the
operations that need it (e.g. ``Dataset.from_numpy``, which packs bits in C++) raise an
ImportError when it is missing. Submodules such as ``hgsse.reference`` and ``hgsse.synth``
are pure Python and are loaded lazily on attribute access (or by explicit import).
"""

from __future__ import annotations

import importlib

from ._native import core_available, has_cuda
from .dataset import Alphabet, Dataset

__version__ = "0.1.0"

__all__ = ["Alphabet", "Dataset", "Topology", "scan", "auto_tune", "allocate", "Hits",
           "core_available", "has_cuda", "__version__"]

# Submodules that may be reached as attributes (hgsse.synth, ...) without an explicit
# import. Loaded on first access so a missing or broken optional module never breaks
# `import hgsse`.
_LAZY_SUBMODULES = frozenset(
    {"dataset", "reference", "synth", "topology", "scan", "calibrate", "tuner", "hits", "strata",
     "samples", "rescore", "allocator", "permutation"}
)


# Public names living in submodules, resolved on first access: name -> (module, attribute).
_LAZY_ATTRS = {
    "Topology": ("topology", "Topology"),
    "scan": ("scan", "scan"),
    "auto_tune": ("tuner", "auto_tune"),
    "allocate": ("allocator", "allocate"),
    "Hits": ("hits", "Hits"),
}


def __getattr__(name: str):
    if name in _LAZY_ATTRS:
        mod_name, attr = _LAZY_ATTRS[name]
        value = getattr(importlib.import_module(f"{__name__}.{mod_name}"), attr)
        # Importing hgsse.scan binds the *module* as attribute "scan"; rebind the function.
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
