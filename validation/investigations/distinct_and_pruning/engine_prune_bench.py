"""M18: engine wall-clock with enumeration pruning off versus on (CPU, 6 threads).

For every (dataset, k, window) the plain g2 top-K scan (top_k 100, the scan() default) runs
with prune=False and prune=True, alternating, ``--reps`` times each; the engine seconds
(``res.seconds``) of the best run are reported with the pruned share
(``extra["n_pruned"] / n_evaluated``), whether the pair rule was used, and the 1-minute load
average before and after each pair of runs. Every pair of runs is checked bit-identical
(hits, scores, counters). Results: results/engine_prune.json and results/engine_prune.md.

usage: python engine_prune_bench.py [--reps 3] [--threads 6] [--quick] [--only NAME]
                                   [--histogram] [--density dense|sparse] [--out NAME]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

from common import HERE, REPO, hgsse  # noqa: F401  (sets sys.path)
import datasets as D

RESULTS = os.path.join(HERE, "results")

# (builder, kwargs, density, [(k, W), ...]). Windows chosen so that the unpruned scan takes
# roughly 0.1-20 s at 6 threads (a 3 % overhead is not measurable on millisecond scans).
CASES = [
    ("yeast", dict(pruned=True), "dense", [(3, 435), (4, 60), (5, 24), (6, 14)]),
    ("selex", dict(), "dense", [(4, 20), (5, 20), (6, 12)]),
    ("msa", dict(min_maf=0.05), "dense", [(3, 60), (4, 16), (5, 8)]),
    ("g1k_common", dict(), "sparse", [(3, 300), (4, 60), (5, 25), (6, 14)]),
    ("g1k_rare", dict(min_maf=0.002), "sparse", [(3, 600), (4, 100), (5, 35), (6, 18)]),
    ("g1k_rare", dict(min_maf=0.01), "sparse", [(3, 400), (4, 80), (5, 30), (6, 16)]),
    ("msa", dict(min_maf=0.01), "sparse", [(3, 30), (4, 8), (5, 5)]),
    ("synth_rare", dict(), "sparse", [(3, 302), (4, 80), (5, 30), (6, 16)]),
]
# the investigation's (smaller) windows; used by gpu_prepass.py (all candidates enumerated)
SMALL_CASES = [
    ("yeast", dict(pruned=True), "dense", [(3, 30), (4, 12), (5, 8), (6, 8)]),
    ("selex", dict(), "dense", [(3, 19), (4, 19), (5, 6), (6, 7)]),
    ("msa", dict(min_maf=0.05), "dense", [(3, 8), (4, 6), (5, 5)]),
    ("g1k_common", dict(), "sparse", [(3, 30), (4, 12), (5, 8), (6, 8)]),
    ("g1k_rare", dict(min_maf=0.002), "sparse", [(3, 30), (4, 12), (5, 8), (6, 8)]),
    ("g1k_rare", dict(min_maf=0.01), "sparse", [(3, 30), (4, 12), (5, 8)]),
    ("msa", dict(min_maf=0.01), "sparse", [(3, 4), (4, 3), (5, 4)]),
    ("synth_rare", dict(), "sparse", [(3, 30), (4, 12), (5, 8), (6, 8)]),
]


def _g1k_rare_cache_link():
    """The investigation built the 1000 Genomes rare-variant cache in its own worktree;
    reuse it (read-only copy) instead of re-reading the VCF."""
    dst = os.path.join(D.CACHE, "g1k_rare_chr21_EUR_3000.npz")
    if os.path.exists(dst):
        return
    src = os.path.join(os.path.dirname(REPO), "agent-ad8814abbb98c27d3", "validation", "cache",
                       "distinct_and_pruning", "g1k_rare_chr21_EUR_3000.npz")
    if os.path.exists(src):
        os.makedirs(D.CACHE, exist_ok=True)
        shutil.copyfile(src, dst)


def _load():
    return os.getloadavg()[0]


def _same(a, b):
    ha, hb = a.hits, b.hits
    return (np.array_equal(ha.rank, hb.rank) and np.array_equal(ha.columns, hb.columns)
            and np.array_equal(np.asarray(ha.score).view(np.uint64),
                               np.asarray(hb.score).view(np.uint64))
            and a.n_evaluated == b.n_evaluated
            and a.n_skipped_invalid == b.n_skipped_invalid
            and a.extra["n_unidentifiable"] == b.extra["n_unidentifiable"])
    # n_bound_skipped is not compared: with several threads it depends on scheduling


def run_case(ds, k, W, reps, nt, histogram=False):
    topo = hgsse.Topology.window(k, W)
    kw = dict(top_k=100, annotate=False, device="cpu", n_threads=nt, histogram=histogram)
    t_off, t_on, loads, same = [], [], [], True
    res_on = None
    for r in range(reps):
        l0 = _load()
        order = (False, True) if r % 2 == 0 else (True, False)
        out = {}
        for p in order:
            out[p] = hgsse.scan(ds, topo, prune=p, **kw)
        loads.append((l0, _load()))
        t_off.append(out[False].seconds)
        t_on.append(out[True].seconds)
        same = same and _same(out[True], out[False])
        res_on = out[True]
    ne = res_on.n_evaluated
    return dict(k=k, W=W, histogram=histogram, n_evaluated=int(ne),
                n_unidentifiable=int(res_on.extra["n_unidentifiable"]),
                n_pruned=int(res_on.extra["n_pruned"]),
                pruned_share=res_on.extra["n_pruned"] / max(ne, 1),
                unid_share=res_on.extra["n_unidentifiable"] / max(ne, 1),
                t_off=min(t_off), t_on=min(t_on), t_off_all=t_off, t_on_all=t_on,
                speedup=min(t_off) / max(min(t_on), 1e-9), loads=loads,
                identical=bool(same))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--quick", action="store_true", help="k = 3, 4 only")
    ap.add_argument("--small", action="store_true", help="the investigation's windows")
    ap.add_argument("--density", default=None, help="only 'dense' or 'sparse' cases")
    ap.add_argument("--only", default=None)
    ap.add_argument("--histogram", action="store_true", help="also histogram mode (dense)")
    ap.add_argument("--out", default="engine_prune")
    args = ap.parse_args(argv)
    _g1k_rare_cache_link()
    rows = []
    for builder, bkw, density, kws in (SMALL_CASES if args.small else CASES):
        if args.density and density != args.density:
            continue
        t0 = time.perf_counter()
        d = getattr(D, builder)(**bkw)
        name = d["name"]
        if args.only and args.only not in name:
            continue
        ds = d["ds"]
        print(f"{name}: M={ds.M} L={ds.L} c={ds.c} ({time.perf_counter() - t0:.1f} s load)",
              flush=True)
        for k, W in kws:
            if args.quick and k > 4:
                continue
            r = run_case(ds, k, W, args.reps, args.threads)
            r.update(dataset=name, density=density, M=int(ds.M), L=int(ds.L), c=int(ds.c))
            rows.append(r)
            print(f"  k={k} W={W}: off {r['t_off']:.3f}s on {r['t_on']:.3f}s "
                  f"x{r['speedup']:.2f} pruned {r['pruned_share']:.3f} "
                  f"unid {r['unid_share']:.3f} load {r['loads'][0][0]:.1f} "
                  f"identical={r['identical']}", flush=True)
            if args.histogram and density == "dense":
                r = run_case(ds, k, W, args.reps, args.threads, histogram=True)
                r.update(dataset=name, density=density, M=int(ds.M), L=int(ds.L), c=int(ds.c))
                rows.append(r)
                print(f"  k={k} W={W} hist: off {r['t_off']:.3f}s on {r['t_on']:.3f}s "
                      f"x{r['speedup']:.2f}", flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    meta = dict(threads=args.threads, reps=args.reps, ncpu=os.cpu_count(),
                note="engine seconds (res.seconds), best of reps; loads = 1-min load average "
                     "before / after each off+on pair")
    with open(os.path.join(RESULTS, args.out + ".json"), "w") as f:
        json.dump(dict(meta=meta, rows=rows), f, indent=1)
    lines = ["| dataset | density | k | W | n_evaluated | unidentifiable | pruned | off s | "
             "on s | speed-up | load (min-max) | identical |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ls = [x for p in r["loads"] for x in p]
        lines.append(f"| {r['dataset']}{' (hist)' if r['histogram'] else ''} | {r['density']} | "
                     f"{r['k']} | {r['W']} | {r['n_evaluated']:,} | {r['unid_share']:.3f} | "
                     f"{r['pruned_share']:.3f} | {r['t_off']:.4f} | {r['t_on']:.4f} | "
                     f"{r['speedup']:.2f}x | {min(ls):.1f}-{max(ls):.1f} | "
                     f"{'yes' if r['identical'] else 'NO'} |")
    with open(os.path.join(RESULTS, args.out + ".md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
