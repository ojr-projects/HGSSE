#!/usr/bin/env python
"""Group contrast (M9) throughput and synthetic gate summary.

Throughput: top-K (top_k = 100, no histogram) contrast scans against plain sample-strata
scans (strata_score="common") with the same number of counted cells, on the CPU and the GPU,
at k = 3, 4 (window topologies W = 92 / 31 as bench_strata_gpu.py), M = 4096 independent
binary sites (MAF 0.1-0.5). Designs: two groups (2 cells), two groups x 4 strata (8 cells),
four groups (4 cells). Rates are valid candidates scored per second of engine time (best of two runs).

Gates (``--gates``): power of the two-group contrast against the within-group test for a
3-way term present in one group only, over replicates (asymptotic p, Bonferroni over the
scan of a window(3, 5) on 30 blocks).

Usage:  .venv/bin/python bench/bench_contrast.py [--threads N] [--quick] [--gates]
Prints markdown tables; does not write files.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import hgsse  # noqa: E402
from hgsse import synth as S  # noqa: E402
from hgsse.contrast import build_contrast  # noqa: E402
from hgsse.scan import scan_bits  # noqa: E402
from hgsse.strata import SampleStrata  # noqa: E402
from hgsse.topology import Topology  # noqa: E402

W_BY_K = {3: 92, 4: 31}


def run(bits, topo, ss, score, device, nt, repeats=2):
    """Best of ``repeats`` runs (the first CUDA call of a process includes warm-up)."""
    best = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        r = scan_bits(bits, 1, None, topo, sample_strata=ss, strata_score=score,
                      device=device, top_k=100, n_threads=nt)
        rate = r.n_evaluated / r.seconds
        if best is None or rate > best[0]:
            best = (rate, time.perf_counter() - t0, r)
    return best


def throughput(args):
    rng = np.random.default_rng(0)
    M = 4096
    print("| k | design | cells | mode | CPU evals/s | GPU evals/s | GPU/CPU | hits equal |")
    print("|---|---|---:|---|---:|---:|---:|---|")
    for k in (3, 4):
        L = (300 if k == 3 else 400) if args.quick else (1500 if k == 3 else 2000)
        f = rng.uniform(0.1, 0.5, L)
        X = (rng.random((M, L)) < f).astype(np.uint8)
        ds = hgsse.Dataset.from_numpy(X)
        topo = Topology.window(k, W_BY_K[k])
        designs = {
            "2 groups": (rng.integers(0, 2, M), None),
            "2 groups x 4 strata": (rng.integers(0, 2, M), rng.integers(0, 4, M)),
            "4 groups": (rng.integers(0, 4, M), None),
        }
        for name, (g, st) in designs.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cs = build_contrast(g, ds.bits, strata=st)
            plain = SampleStrata.from_labels(g if st is None else g * 4 + st, ds.bits)
            for mode, ss, score in (("contrast", cs, "contrast"), ("strata common", plain,
                                                                   "common")):
                rc, _, a = run(ds.bits, topo, ss, score, "cpu", args.threads)
                rg, _, b = run(ds.bits, topo, ss, score, "cuda", args.threads)
                same = (np.array_equal(a.hits.rank, b.hits.rank)
                        and np.array_equal(a.hits.score, b.hits.score))
                print(f"| {k} | {name} | {ss.n_counted} | {mode} | {rc:.3g} | {rg:.3g} | "
                      f"{rg / rc:.1f} | {same} |")


def gates(args):
    reps = 10 if args.quick else 40
    k = 3
    found_c = found_w = top_c = 0
    for theta in (2.0, 3.0, 4.0):
        found_c = found_w = top_c = 0
        for rep in range(reps):
            th = np.zeros((2, 30))
            th[1, 7] = theta
            X, groups, tr = S.binary_groups_blocks([2000, 600], 30, k, theta=th, pair_sd=0.3,
                                                   group_maf_shift=0.3, maf=(0.25, 0.5),
                                                   seed=1000 + rep)
            ds = hgsse.Dataset.from_numpy(X)
            topo = Topology.window(3, 5)
            planted = tuple(tr["block_loci"][7])
            r = hgsse.scan(ds, topo, contrast=groups, top_k=20, device="cpu", exact_p=False)
            h = r.hits
            idx = [i for i in range(len(h)) if tuple(h.loci[i]) == planted]
            if idx and h.log10_p_bonf[idx[0]] <= np.log10(0.05):
                found_c += 1
            top_c += bool(idx and idx[0] == 0)
            w = hgsse.scan(hgsse.Dataset.from_numpy(X[groups == 1]), topo, top_k=20,
                           device="cpu", exact_p=False).hits
            idw = [i for i in range(len(w)) if tuple(w.loci[i]) == planted]
            if idw and w.log10_p_bonf[idw[0]] <= np.log10(0.05):
                found_w += 1
        print(f"theta={theta}: contrast power {found_c / reps:.2f} (top rank "
              f"{top_c / reps:.2f}), within-selected-group power {found_w / reps:.2f} "
              f"({reps} replicates, groups 2000 ref / 600 selected, Bonferroni 5 %)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--gates", action="store_true")
    args = ap.parse_args()
    throughput(args)
    if args.gates:
        gates(args)


if __name__ == "__main__":
    main()
