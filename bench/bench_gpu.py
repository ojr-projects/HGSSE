#!/usr/bin/env python
"""GPU vs CPU throughput benchmark (M2): window scans at k = 3, 4, 5 with M = 1024 and 4096,
every metric, plus the M3 gate scan (2+2 split, L = 10 000, M = 1024, unbounded gap).

Reports evaluations/s (valid candidates scored per second) and sample-tuples/s
(evaluations x M per second).

* GPU runs scan >= 1e9 candidates (W chosen per k so that L * P >= 1e9 with the dense
  staging matrix capped at 1e9 bytes). "end-to-end" rate = n_evaluated / engine seconds
  (upload, all launches, host rescoring); "kernel" rate = n_evaluated / summed kernel time.
  The GPU is warmed up first (clocks ramp up from idle under WSL2).
* CPU runs use bench/bench_cpu.py's approach (all threads, L calibrated so one run takes
  ~--cpu-seconds) on the same topology (same W), since the CPU rate per candidate does not
  depend on L.
* g2 is run twice: "topK" (no histogram; CPU uses its exact bound skip, GPU its screen) and
  "hist" (histogram requested: every candidate fully scored on both devices).

Usage:  .venv/bin/python bench/bench_gpu.py [--quick] [--cpu-seconds S] [--threads N]
Prints a markdown table; does not write files.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import hgsse  # noqa: E402
from hgsse import synth as S  # noqa: E402
from hgsse._native import core  # noqa: E402
from hgsse.scan import scan_bits  # noqa: E402
from hgsse.scan_cuda import scan_bits_cuda  # noqa: E402

# W per k: >= ~1e9 candidates at L = 1e9 / M for both M (C(92,2) = 4186, C(31,3) = 4495,
# C(20,4) = 4845 patterns).
W_BY_K = {3: 92, 4: 31, 5: 20}
MAX_CELLS = 1_000_000_000


def make_bits(M: int, L: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    f = rng.uniform(0.1, 0.5, L).astype(np.float32)
    X = np.empty((M, L), dtype=np.uint8)
    step = max(1, 50_000_000 // M)
    for a in range(0, L, step):
        b = min(L, a + step)
        X[:, a:b] = rng.random((M, b - a), dtype=np.float32) < f[None, a:b]
    bits = core().BitMatrix(X)
    del X
    return bits


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def warm_up(seconds: float = 3.0):
    bits = make_bits(1024, 50_000, seed=99)
    topo = hgsse.Topology.window(4, 12)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        scan_bits_cuda(bits, 1, None, topo, metric="g2", top_k=10)


def run_gpu(bits, topo, metric, hist, reps):
    best = None
    for _ in range(reps):
        r = scan_bits_cuda(bits, 1, None, topo, metric=metric, top_k=100, histogram=hist)
        if best is None or r.seconds < best.seconds:
            best = r
    return best


def run_cpu(M, topo, metric, hist, nt, target):
    # calibrate L from a short pilot (bench_cpu.py's approach)
    L = 2000
    while True:
        bits = make_bits(M, L, seed=1)
        r = scan_bits(bits, 1, None, topo, metric=metric, top_k=100, histogram=hist, n_threads=nt)
        if r.seconds > target / 8 or L * M >= MAX_CELLS // 4:
            break
        L = min(L * 4, MAX_CELLS // 4 // M)
    rate = r.n_evaluated / max(r.seconds, 1e-9)
    L = int(min(MAX_CELLS // 4 // M, max(2000, target * rate / (r.n_evaluated / L))))
    bits = make_bits(M, L, seed=1)
    r = scan_bits(bits, 1, None, topo, metric=metric, top_k=100, histogram=hist, n_threads=nt)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller scans (~1e8 candidates)")
    ap.add_argument("--cpu-seconds", type=float, default=3.0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no-cpu", action="store_true")
    ap.add_argument("--reps", type=int, default=2)
    args = ap.parse_args()
    C = core()
    nt = args.threads or C.omp_max_threads()
    print(f"GPU: {C.cuda_device_name(0)}; CPU: {cpu_name()}, {nt} threads; "
          f"hgsse {hgsse.__version__}; python {platform.python_version()}")
    warm_up()
    print()
    print("| k | W | M | metric | GPU candidates | GPU s (end-to-end) | GPU evals/s | GPU kernel evals/s "
          "| GPU sample-tuples/s | CPU evals/s | CPU sample-tuples/s | GPU/CPU |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in (3, 4, 5):
        W = W_BY_K[k]
        topo = hgsse.Topology.window(k, W)
        for M in (1024, 4096):
            L = MAX_CELLS // M
            if args.quick:
                L //= 10
            bits = make_bits(M, L)
            for metric, hist, label in (("g2", False, "g2 topK"), ("g2", True, "g2 hist"),
                                        ("coinfo", False, "coinfo"), ("parity", False, "parity")):
                g = run_gpu(bits, topo, metric, hist, args.reps)
                st = g.extra["cuda_stats"]
                ge = g.n_evaluated / g.seconds
                gk = g.n_evaluated / st["kernel_seconds"]
                if args.no_cpu:
                    ce = float("nan")
                else:
                    c = run_cpu(M, topo, metric, hist, nt, args.cpu_seconds)
                    ce = c.n_evaluated / c.seconds
                print(f"| {k} | {W} | {M} | {label} | {g.n_evaluated:.3g} | {g.seconds:.2f} | "
                      f"{ge:.3g} | {gk:.3g} | {ge * M:.3g} | {ce:.3g} | {ce * M:.3g} | "
                      f"{ge / ce:.1f}x |", flush=True)
            del bits

    # M3 gate scan
    M, L = 1024, 10_000
    X, _ = S.binary_ld(M, L, maf=(0.25, 0.5), rho=0.4, seed=11)
    loci = (1000, 1007, 7007, 7019)
    X, _ = S.plant_xor(X, loci, eps=0.5, rng=np.random.default_rng(3), eps_mode="added",
                       parity="auto", on_infeasible="clip")
    bits = C.BitMatrix(np.ascontiguousarray(X))
    topo = hgsse.Topology.split((2, 2), inner_w=15, gap_min=1, gap_max=None)
    t0 = time.perf_counter()
    r = scan_bits_cuda(bits, 1, None, topo, metric="g2", top_k=10)
    wall = time.perf_counter() - t0
    st = r.extra["cuda_stats"]
    print(f"\nM3 gate (2+2, L={L}, M={M}, inner_w=15, unbounded gap, plant {loci}): "
          f"{r.n_evaluated} candidates, wall {wall:.2f} s, kernel {st['kernel_seconds']:.2f} s, "
          f"{r.n_evaluated / wall:.3g} evals/s, rank-1 loci {tuple(r.hits.loci[0])} "
          f"score {r.hits.score[0]:.2f}, survivors {st['n_survivors']}, launches {st['n_launches']}")


if __name__ == "__main__":
    main()
