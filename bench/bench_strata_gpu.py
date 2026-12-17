#!/usr/bin/env python
"""Sample-strata (M6) throughput: GPU vs CPU, S = 2, 4, 8, 32 strata at k = 3, 4 and
M = 1024, 4096 (window topologies of bench_gpu.py: W = 92 for k = 3, 31 for k = 4), in three
modes: top-K with strata_score="common", top-K with "sum" (top_k = 100, no histogram) and
histogram (every candidate's signed common z). The unstratified g2 figures (S = 0) are
measured alongside with the same data and topology.

Data: independent binary sites (MAF 0.1-0.5), samples assigned to S strata uniformly at
random (equal expected sizes; min_stratum_size 20, so every stratum is counted). Rates are
evaluations/s = valid candidates scored per second of engine time (GPU end-to-end: upload,
all launches, host rescoring; CPU: all threads). Each run's L is calibrated from a pilot so
that one run takes about --seconds.

Usage:  .venv/bin/python bench/bench_strata_gpu.py [--seconds S] [--threads N] [--quick]
Prints a markdown table; does not write files.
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
from hgsse.scan_cuda import scan_bits_cuda  # noqa: E402
from hgsse.strata import SampleStrata  # noqa: E402

W_BY_K = {3: 92, 4: 31}
MAX_CELLS = 600_000_000


def make_bits(M: int, L: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    f = rng.uniform(0.1, 0.5, L).astype(np.float32)
    X = np.empty((M, L), dtype=np.uint8)
    step = max(1, 50_000_000 // M)
    for a in range(0, L, step):
        b = min(L, a + step)
        X[:, a:b] = rng.random((M, b - a), dtype=np.float32) < f[None, a:b]
    return core().BitMatrix(X)


def warm_up(seconds: float = 3.0):
    bits = make_bits(1024, 50_000, seed=99)
    topo = hgsse.Topology.window(4, 12)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        scan_bits_cuda(bits, 1, None, topo, metric="g2", top_k=10)


def run(dev, M, L, topo, S_, mode, nt):
    bits = make_bits(M, L, seed=1)
    kw = dict(top_k=100, histogram=(mode == "hist"))
    if S_:
        lab = np.random.default_rng(2).integers(0, S_, M)
        ss = SampleStrata.from_labels(lab, bits)
        kw.update(sample_strata=ss, strata_score="sum" if mode == "sum" else "common")
    if dev == "cpu":
        return scan_bits(bits, 1, None, topo, n_threads=nt, **kw)
    return scan_bits_cuda(bits, 1, None, topo, n_threads=nt, **kw)


def rate(dev, M, topo, S_, mode, nt, target, L_pilot):
    """Calibrate L from a pilot (twice: a short pilot underestimates GPU rates because of
    fixed per-scan costs), then time one run of about `target` seconds."""
    L = L_pilot
    for _ in range(3):
        r = run(dev, M, L, topo, S_, mode, nt)
        per_locus = r.n_evaluated / L   # (pilot edge effects only make L a little larger)
        rr = r.n_evaluated / max(r.seconds, 1e-9)
        L = int(min(MAX_CELLS // M, max(L_pilot, target * rr / max(per_locus, 1.0))))
        if r.seconds > 0.5 * target or L == MAX_CELLS // M:
            break
    r = run(dev, M, L, topo, S_, mode, nt)
    return r.n_evaluated / r.seconds, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    C = core()
    nt = args.threads or C.omp_max_threads()
    print(f"GPU: {C.cuda_device_name(0)}; CPU threads: {nt}")
    warm_up()
    print()
    print("| k | M | S | mode | GPU evals/s | CPU evals/s | GPU/CPU | GPU survivors / evaluated |")
    print("|---|---|---|---|---|---|---|---|")
    strata = (0, 2, 4, 8, 32)
    for k in (3, 4):
        topo = hgsse.Topology.window(k, W_BY_K[k])
        for M in (1024, 4096):
            for S_ in strata:
                for mode in ("common", "sum", "hist"):
                    if S_ == 0 and mode == "sum":
                        continue
                    pilot = 400 if args.quick else 1500
                    g, rg = rate("cuda", M, topo, S_, mode, nt, args.seconds, pilot)
                    c, _ = rate("cpu", M, topo, S_, mode, nt, args.seconds, 300)
                    st = rg.extra["cuda_stats"]
                    label = "topK common" if mode == "common" else ("topK sum" if mode == "sum"
                                                                    else "hist")
                    if S_ == 0:
                        label = "topK (unstratified)" if mode == "common" else "hist (unstratified)"
                    surv = st["n_survivors"] / max(rg.n_evaluated, 1)
                    print(f"| {k} | {M} | {S_ if S_ else '-'} | {label} | {g:.3g} | {c:.3g} | "
                          f"{g / c:.1f}x | {surv:.2g} |", flush=True)


if __name__ == "__main__":
    main()
