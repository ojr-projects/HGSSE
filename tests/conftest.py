"""Shared pytest configuration.

``python/`` is put on sys.path by ``pythonpath`` in pyproject.toml. Tests marked
``@pytest.mark.gpu`` are skipped unless the CUDA backend was compiled in and a device is
usable (device probing will move into _core with the GPU scan).
"""

import pytest


def _cuda_available() -> bool:
    try:
        from hgsse._native import has_cuda
    except ImportError:
        return False
    return has_cuda()


def pytest_collection_modifyitems(config, items):
    if _cuda_available():
        return
    skip_gpu = pytest.mark.skip(reason="hgsse._core built without CUDA")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)
