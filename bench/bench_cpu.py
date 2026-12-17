#!/usr/bin/env python
"""CPU throughput benchmark (M1): window scans at k = 3, 4, 5, M = 1024 and 4096, every
metric, fast vs simple path.

Reports evaluations/s (valid candidates scored per second) and sample-tuples/s
(evaluations x M per second). For g2 the fast path is reported twice: "topK" (no histogram;
the exact-result-preserving upper-bound skip avoids most full g2 solves) and "hist"
(histogram requested, so every candidate is fully scored).

Usage:  .venv/bin/python bench/bench_cpu.py [--threads N] [--target-seconds S] [--quick]
Prints a table; does not write files.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import hgsse  # noqa: E402
from hgsse._native import core  # noqa: E402
from hgsse.scan import scan_bits  # noqa: E402

W_BY_K = {3: 20, 4: 12, 5: 10}


MAX_CELLS = 400_000_000  # cap on M * L (dense uint8 staging buffer)


def max_L(M: int) -> int:
    return MAX_CELLS // M


def make_bits(M: int, L: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    f = rng.uniform(0.1, 0.5, L).astype(np.float32)
    X = np.empty((M, L), dtype=np.uint8)
    step = max(1, 50_000_000 // M)
    for a in range(0, L, step):
        b = min(L, a + step)
        X[:, a:b] = rng.random((M, b - a), dtype=np.float32) < f[None, a:b]
    return core().BitMatrix(X)


def run(bits, topo, metric, path, histogram, n_threads, top_k=100):
    res = scan_bits(bits, 1, None, topo, metric=metric, top_k=top_k, histogram=histogram,
                    path=path, n_threads=n_threads)
    return res


def calibrate_L(M, topo, metric, path, histogram, n_threads, target):
    """Pick L so one run takes ~target seconds (from a short pilot)."""
    L = 64
    while True:
        bits = make_bits(M, L)
        t0 = time.perf_counter()
        res = run(bits, topo, metric, path, histogram, n_threads)
        dt = time.perf_counter() - t0
        if dt > target / 8 or L >= max_L(M):
            rate = res.n_evaluated / max(res.seconds, 1e-9)
            per_locus = res.n_evaluated / L
            return min(max_L(M), max(64, int(target * rate / per_locus)))
        L = min(L * 4, max_L(M))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=0, help="OpenMP threads (0 = all)")
    ap.add_argument("--target-seconds", type=float, default=1.0)
    ap.add_argument("--quick", action="store_true", help="shorter runs")
    args = ap.parse_args()
    target = 0.25 if args.quick else args.target_seconds
    nt = args.threads or core().omp_max_threads()
    print(f"hgsse CPU benchmark: {nt} threads, target {target:.2f} s per run")
    print(f"{'k':>2} {'M':>5} {'W':>3} {'metric':>7} {'path':>12} {'L':>8} {'evals':>12} "
          f"{'sec':>7} {'evals/s':>10} {'sample-tuples/s':>16}")
    for k in (3, 4, 5):
        topo = hgsse.Topology.window(k, W_BY_K[k])
        for M in (1024, 4096):
            for metric in ("g2", "coinfo", "parity"):
                modes = [("fast", False, "fast")]
                if metric == "g2":
                    modes = [("fast", False, "fast/topK"), ("fast", True, "fast/hist")]
                modes.append(("simple", metric == "g2", "simple" + ("/hist" if metric == "g2" else "")))
                for path, hist, label in modes:
                    L = calibrate_L(M, topo, metric, path, hist, nt, target)
                    bits = make_bits(M, L, seed=1)
                    res = run(bits, topo, metric, path, hist, nt)
                    ev = res.n_evaluated / res.seconds
                    print(f"{k:>2} {M:>5} {W_BY_K[k]:>3} {metric:>7} {label:>12} {L:>8} "
                          f"{res.n_evaluated:>12} {res.seconds:>7.3f} {ev:>10.3g} {ev * M:>16.3g}",
                          flush=True)


if __name__ == "__main__":
    main()
