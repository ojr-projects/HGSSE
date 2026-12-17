"""Shared pytest configuration.

``python/`` is put on sys.path by ``pythonpath`` in pyproject.toml. Tests marked
``@pytest.mark.gpu`` are skipped unless the CUDA backend was compiled in and a device is
usable (``hgsse.scan_cuda.cuda_usable()``).
"""

import pytest


def _cuda_available() -> bool:
    try:
        from hgsse._native import has_cuda
    except ImportError:
        return False
    if not has_cuda():
        return False
    from hgsse.scan_cuda import cuda_usable  # compiled in: also require a device
    return cuda_usable()


def pytest_collection_modifyitems(config, items):
    if _cuda_available():
        return
    skip_gpu = pytest.mark.skip(reason="hgsse._core built without CUDA or no CUDA device")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)
