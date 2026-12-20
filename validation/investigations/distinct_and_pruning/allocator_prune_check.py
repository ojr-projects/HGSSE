"""M18: the allocator's CPU cost estimate versus the actual scan time, with and without the
pruning factor (two sparse and two dense datasets, 6 threads).

For each dataset a planner is built as ``allocate`` builds it (device "cpu", window family,
orders 3-5, default benchmark); for window configurations of each order whose estimate is
below ``--max-est`` seconds (the three largest per order) the script reports the estimate
with the M18 factor (``(1 - f_cfg) / (1 - f_bench)``, ``prune_factor``) and without it
(factor 1: what the cost model would say if it ignored the data-dependent pruned share),
and the actual seconds of the same scan as ``Plan.run`` runs it (``hgsse.scan`` with the
planner's retention threshold and top_k, annotated).

Result (2026-12-20): the factor is ~1 except on 1000 Genomes rare k = 3, where it made the
estimate worse (the cost model is benchmarked on the same data with the pruning engine), so
it is off by default (``_Planner.prune_costs``).

usage: python allocator_prune_check.py [--max-est 8] -> results/allocator_prune.json / .md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

from common import HERE, hgsse
import datasets as D
from engine_prune_bench import _g1k_rare_cache_link

RESULTS = os.path.join(HERE, "results")
CASES = [("g1k_rare", dict(min_maf=0.002), "sparse"), ("synth_rare", dict(), "sparse"),
         ("yeast", dict(pruned=True), "dense"), ("selex", dict(), "dense")]


def main(argv=None):
    from hgsse import allocator as A
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-est", type=float, default=8.0)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args(argv)
    _g1k_rare_cache_link()
    warnings.simplefilter("ignore")
    rows = []
    for builder, bkw, density in CASES:
        d = getattr(D, builder)(**bkw)
        ds = d["ds"]
        kw = A._planner_kwargs((3, 4, 5), ("window",), None, "cpu", 0.05, "union", None,
                               A.DEFAULT_EPS_CAP, A.DEFAULT_MIN_CELL, "median", None, None,
                               "common", None, None, None, 20000, 1000, True, args.threads, 0,
                               "testable", A.DEFAULT_RETAIN_FACTOR, 0.1)
        pl = A._Planner(ds, **kw)
        pl.prune_costs = True   # the factor is off by default since this check
        for k in (3, 4, 5):
            lad = sorted(pl.ladders.get((k, "window", ()), []), key=lambda c: c.candidates)
            picks = []
            for cfg in lad:
                cm = pl.cost("cpu", cfg.key)
                t_new = pl._seconds(cm, cfg)
                if t_new <= args.max_est:
                    picks.append((cfg, cm, t_new))
            for cfg, cm, t_new in picks[-3:]:
                f = pl._prune_factor(cm, cfg)
                pl.prune_costs = False
                t_old = pl._seconds(cm, cfg)
                pl.prune_costs = True
                t0 = time.perf_counter()
                load0 = os.getloadavg()[0]
                res = hgsse.scan(ds, cfg.topo, device="cpu", n_threads=args.threads,
                                 top_k=A.DEFAULT_TOP_K, min_score=pl._bench_min_score())
                actual = time.perf_counter() - t0
                ps = pl.power_sample(cfg)
                r = dict(dataset=d["name"], density=density, k=k, W=int(cfg.params["W"]),
                         candidates=int(cfg.candidates), est_old=float(t_old),
                         est_new=float(t_new), actual=float(actual),
                         ratio_old=float(actual / max(t_old, 1e-9)),
                         ratio_new=float(actual / max(t_new, 1e-9)),
                         prune_factor=float(f), f_bench=float(cm.get("prune_share", np.nan)),
                         f_cfg=float(ps.get("prune_fraction", np.nan)),
                         pruned_actual=float(res.extra["n_pruned"] / max(res.n_evaluated, 1)),
                         load=[load0, os.getloadavg()[0]])
                rows.append(r)
                print(f"{d['name']} k={k} W={r['W']}: est old {t_old:.3g}s new {t_new:.3g}s "
                      f"actual {actual:.3g}s (ratio {r['ratio_old']:.2f} -> "
                      f"{r['ratio_new']:.2f}); f_bench {r['f_bench']:.3f} f_cfg "
                      f"{r['f_cfg']:.3f} pruned {r['pruned_actual']:.3f}", flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "allocator_prune.json"), "w") as f:
        json.dump(rows, f, indent=1)
    lines = ["| dataset | density | k | W | candidates | pruned (scan) | f_bench | f_cfg | "
             "est. without factor s | est. with factor s | actual s | actual / est. without | "
             "actual / est. with |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['density']} | {r['k']} | {r['W']} | "
                     f"{r['candidates']:,} | {r['pruned_actual']:.3f} | {r['f_bench']:.3f} | "
                     f"{r['f_cfg']:.3f} | {r['est_old']:.3g} | {r['est_new']:.3g} | "
                     f"{r['actual']:.3g} | {r['ratio_old']:.2f} | {r['ratio_new']:.2f} |")
    with open(os.path.join(RESULTS, "allocator_prune.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
