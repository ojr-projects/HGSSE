"""GPU scan front end (``device="cuda"``).

:func:`hgsse.scan` / :func:`hgsse.scan.scan_bits` route ``device="cuda"`` here with the
common arguments. Call :func:`scan_bits_cuda` / :func:`scan_cuda` directly for the
GPU-specific options.

Contract: the hits (ranks, loci, columns, scores), ``n_evaluated`` and
``n_skipped_invalid`` are identical to the CPU engine's. The GPU screens every candidate
(a certified float32 upper bound for ``g2``; bit-identical double values for ``coinfo`` and
``parity``) against the current K-th best exact score; survivors are recounted and
rescored on the host with the CPU's double code and the exact top-K rule.

Histogram: every candidate is binned (``extra["histogram_fraction"] == 1.0``). For
``coinfo`` and ``parity`` it equals the CPU histogram bin for bin
(``extra["histogram_exact"]``); for ``g2`` the GPU bins a float32 z (its own solve,
accurate also for near-degenerate tables whose fitted delta sits next to the end of its
feasible interval), so a candidate whose z lies within ~1e-4 of a bin edge (or with z ~ 0,
where the sign of delta is fragile) can land in the neighbouring bin: the g2 histogram is
approximate.

``extra["n_unidentifiable"]`` (every g2 scan) is exact and equal to the CPU's count.
:func:`hgsse.scan.scan_bits` with ``device="cuda"`` also sets ``truncated`` (by asking
this function for ``top_k + 1`` hits); calling it directly leaves ``truncated`` None.
The stratified histogram of the local empirical null (``strata=``, g2 only) uses the same
strata as the CPU; its counts per stratum are exact in total, and the bin within a stratum
is approximate in the same way as the global g2 histogram.
"""

from __future__ import annotations

import time

import numpy as np

from ._native import core

__all__ = ["scan_cuda", "scan_bits_cuda", "cuda_usable", "cuda_device_count"]


def cuda_device_count() -> int:
    """Number of usable CUDA devices (0 if the extension lacks CUDA or no device is up)."""
    try:
        c = core()
    except ImportError:
        return 0
    if not c.has_cuda():
        return 0
    return int(c.cuda_device_count())


def cuda_usable() -> bool:
    """True if the CUDA backend is compiled in and a device is present."""
    return cuda_device_count() > 0


def scan_bits_cuda(bits, c: int, col_valid, topology, *, metric: str = "g2", top_k: int = 100,
                   min_score: float | None = None, histogram: bool = False,
                   n_threads: int | None = None, device_id: int = 0, block_threads: int = 256,
                   capacity: int = 1 << 20, margin: float = 1e-3, initial_batch: int = 0,
                   target_launch_seconds: float = 0.15, variant: int = 0,
                   debug_verify: bool = False, debug_screen_all: bool = False,
                   debug_rows: bool = False, strata: dict | None = None):
    """GPU scan of a packed ``hgsse._core.BitMatrix`` (see :func:`hgsse.scan.scan_bits`).

    GPU options
    -----------
    n_threads : host threads for rescoring survivors (default: all)
    device_id : CUDA device ordinal
    block_threads : threads per block, multiple of 32 in [32, 256]
    capacity : survivor buffer entries; overflow re-runs a launch with a higher threshold
        or in smaller pieces (results never change)
    margin : relative screen margin for g2 (threshold * (1 - margin)); safety on top of the
        per-candidate certified error bound, never changes results
    initial_batch, target_launch_seconds : launch sizing (first launch size in candidates;
        later launches aim at this duration)
    variant : kernel organisation (benchmarking; 0 = default)
    debug_verify : check every survivor's GPU table / screen value against the CPU
        (raises RuntimeError on a mismatch); debug_screen_all makes every candidate a
        survivor; debug_rows returns per-survivor (rank, cpu score, cpu hist value, gpu
        values...) in ``extra["debug_rows"]``.
    strata : opt-in stratified histogram (g2 only), as for :func:`hgsse.scan.scan_bits`
    """
    from .scan import METRICS, HitArrays, ScanResult, _as_topology, _strata_kwargs

    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")
    top_k = int(top_k)
    if top_k < 0:
        raise ValueError("top_k must be >= 0")
    topo = _as_topology(topology)
    if col_valid is not None:
        col_valid = np.ascontiguousarray(np.asarray(col_valid) != 0, dtype=np.uint8)
    nt = 0 if n_threads is None else int(n_threads)
    if nt < 0:
        raise ValueError("n_threads must be positive")
    C = core()
    if not C.has_cuda():
        raise NotImplementedError("hgsse._core was built without the CUDA backend")
    if C.cuda_device_count() <= int(device_id):
        raise RuntimeError(f"no CUDA device {device_id} (found {C.cuda_device_count()})")
    t0 = time.perf_counter()
    d = C.scan_cuda(bits, int(c), col_valid, topo.native, metric, top_k,
                    None if min_score is None else float(min_score), bool(histogram),
                    int(device_id), int(block_threads), int(capacity), float(margin),
                    int(initial_batch), float(target_launch_seconds), nt, int(variant),
                    bool(debug_verify), bool(debug_screen_all), bool(debug_rows),
                    **_strata_kwargs(strata))
    wall = time.perf_counter() - t0
    st = dict(d["cuda_stats"])
    extra = {"cuda_stats": st, "histogram_exact": bool(st["histogram_exact"]),
             "histogram_fraction": float(st["histogram_fraction"]),
             "n_unidentifiable": int(d["n_unidentifiable"])}
    if "strat_histogram" in d:
        extra["strat_histogram"] = d["strat_histogram"]
        extra["strat_unidentifiable"] = d["strat_unidentifiable"]
    if debug_rows:
        extra["debug_rows"] = d["debug_rows"]
    return ScanResult(
        hits=HitArrays(d["rank"], d["loci"], d["columns"], d["score"]),
        n_evaluated=int(d["n_evaluated"]),
        n_skipped_invalid=int(d["n_skipped_invalid"]),
        histogram=d["histogram"],
        metric=metric,
        k=int(d["k"]),
        topology=topo,
        device=str(d["device"]),
        path=str(d["path"]),
        n_threads=int(d["n_threads"]),
        seconds=float(d["seconds"]),
        wall_seconds=wall,
        extra=extra,
    )


def scan_cuda(ds, topology=None, **kwargs):
    """GPU scan of dataset ``ds`` (keyword arguments as :func:`scan_bits_cuda`)."""
    if topology is None:
        raise ValueError("topology is required")
    return scan_bits_cuda(ds.bits, ds.c, ds.col_valid, topology, **kwargs)
