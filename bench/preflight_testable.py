"""M7.11 gates: tuner pre-flight estimate of the testable fraction (synthetic data only).

Gate (a): ``hgsse.tuner.testable_fraction`` against the fraction a full scan measures
(``n_testable / n_evaluated``) in 39 designs (k = 2..5; iid, dense-LD chains, rare sites,
short sequences, sample strata, complete-case missingness; window / split / dilated).
Gate (b): pre-flight cost against the scan it precedes on a realistic size.
Gate (c): determinism under a fixed seed.

    python bench/preflight_testable.py [--quick] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import hgsse  # noqa: E402
from hgsse import synth as S  # noqa: E402
from hgsse.topology import Topology  # noqa: E402
from hgsse.tuner import testable_fraction  # noqa: E402


def _data(kind: str, M: int, L: int, seed: int):
    """(dataset, strata labels or None)."""
    if kind == "iid":
        X, _ = S.binary_iid(M, L, maf=(0.05, 0.5), seed=seed)
    elif kind == "ld":
        X, _ = S.binary_ld(M, L, maf=(0.05, 0.5), rho=0.9, seed=seed)
    elif kind == "ld_dense":
        X, _ = S.binary_ld(M, L, maf=(0.02, 0.5), rho=0.97, seed=seed)
    elif kind == "rare":
        X, _ = S.binary_iid(M, L, maf=(0.01, 0.06), seed=seed)
    elif kind == "rare_ld":
        X, _ = S.binary_ld(M, L, maf=(0.01, 0.08), rho=0.8, seed=seed)
    elif kind == "strata":
        X, bg = S.binary_mixture(M, L, K=4, fst=0.2, rho=0.6, seed=seed)
        return hgsse.Dataset.from_numpy(X, min_maf=0.01), np.asarray(bg.extra["labels"])
    elif kind == "cc":
        codes, _ = S.dna_background(M, L, maf=(0.05, 0.5), rho=0.5, seed=seed)
        rng = np.random.default_rng(seed + 1)
        miss = rng.random(codes.shape) < rng.uniform(0.02, 0.25, size=L)[None, :]
        seq = codes.astype(np.int16)
        seq[miss] = -1
        ds = hgsse.Dataset.from_numpy(seq, alphabet="DNA", reduction="major_minor",
                                      min_maf=0.02, missing="complete_case")
        return ds, None
    else:
        raise ValueError(kind)
    return hgsse.Dataset.from_numpy(X, min_maf=0.0 if kind.startswith("rare") else 0.01), None


def _designs():
    W = Topology.window
    SP = Topology.split
    D = Topology.dilated
    out = []
    add = lambda *a: out.append(a)                      # noqa: E731
    # (name, data kind, M, L, topology, strata?)
    for kind, M, L in (("iid", 200, 400), ("ld", 300, 400), ("ld_dense", 300, 400),
                       ("rare", 300, 400), ("rare_ld", 400, 400)):
        add(f"{kind} window k2 W50", kind, M, L, W(2, 50), False)
        add(f"{kind} window k3 W20", kind, M, L, W(3, 20), False)
        add(f"{kind} window k4 W10", kind, M, L, W(4, 10), False)
        add(f"{kind} window k5 W8", kind, M, L, W(5, 8), False)
    add("ld split 2+2 w5", "ld", 300, 300, SP((2, 2), inner_w=5, gap_min=50), False)
    add("ld split 1+3 w6", "ld", 300, 300, SP((1, 3), inner_w=6, gap_min=50), False)
    add("rare split 1+1", "rare", 300, 400, SP((1, 1), inner_w=1, gap_min=30), False)
    add("ld_dense split 2+1 w5", "ld_dense", 300, 300, SP((2, 1), inner_w=5, gap_min=40), False)
    add("rare_ld split 3+2 w4", "rare_ld", 400, 120, SP((3, 2), inner_w=4, gap_min=20), False)
    add("ld dilated k3", "ld", 300, 600, D(3, W_local=5, stride=50, W_far=500), False)
    add("ld_dense dilated k4", "ld_dense", 300, 600, D(4, W_local=5, stride=50, W_far=500),
        False)
    add("rare dilated k5", "rare", 300, 400, D(5, W_local=5, stride=50, W_far=300), False)
    # short sequences (whole sequence in a few windows)
    add("short ld k3 W15 L40", "ld", 300, 40, W(3, 15), False)
    add("short rare k4 W12 L30", "rare", 300, 30, W(4, 12), False)
    add("short ld_dense k5 W12 L25", "ld_dense", 300, 25, W(5, 12), False)
    # sample strata (4 populations, Fst 0.2)
    add("strata window k2 W40", "strata", 400, 300, W(2, 40), True)
    add("strata window k3 W15", "strata", 400, 300, W(3, 15), True)
    add("strata window k4 W8", "strata", 400, 300, W(4, 8), True)
    add("strata window k5 W8", "strata", 400, 300, W(5, 8), True)
    # complete-case missingness
    add("cc window k2 W40", "cc", 300, 300, W(2, 40), False)
    add("cc window k3 W15", "cc", 300, 300, W(3, 15), False)
    add("cc window k4 W10", "cc", 300, 300, W(4, 10), False)
    add("cc window k5 W8", "cc", 300, 300, W(5, 8), False)
    return out


def gate_a(n_samples: int, seed: int) -> list:
    rows = []
    cache = {}
    for i, (name, kind, M, L, topo, use_strata) in enumerate(_designs()):
        key = (kind, M, L)
        if key not in cache:
            cache[key] = _data(kind, M, L, seed=100 + len(cache))
        ds, lab = cache[key]
        strata = lab if use_strata else None
        est = testable_fraction(ds, topo, strata=strata, n_samples=n_samples, seed=seed + i)
        t0 = time.perf_counter()
        r = hgsse.scan(ds, topo, device="cpu", top_k=1, strata=strata, annotate=False)
        scan_s = time.perf_counter() - t0
        frac = r.n_testable / r.n_evaluated if r.n_evaluated else float("nan")
        inside = est.fraction_lo <= frac <= est.fraction_hi
        n_in = est.n_testable_lo <= r.n_testable <= est.n_testable_hi
        rows.append(dict(design=name, k=topo.k, n_candidates=est.n_candidates,
                         n_evaluated=int(r.n_evaluated), scan_fraction=frac,
                         est=est.fraction, lo=est.fraction_lo, hi=est.fraction_hi,
                         exact=est.exact, inside=bool(inside),
                         n_testable=int(r.n_testable), n_testable_est=est.n_testable,
                         n_testable_inside=bool(n_in), preflight_s=est.seconds,
                         scan_s=scan_s))
    return rows


def gate_b(seed: int, quick: bool) -> list:
    """Pre-flight cost vs the scan it precedes, M = 2000, L = 10,000 (LD chain)."""
    M, L = (1000, 5000) if quick else (2000, 10_000)
    X, _ = S.binary_ld(M, L, rho=0.5, seed=seed)
    ds = hgsse.Dataset.from_numpy(X)
    rows = []
    for topo in (Topology.window(2, 2000), Topology.window(3, 200), Topology.window(4, 40),
                 Topology.window(5, 15), Topology.split((1, 3), inner_w=20, gap_min=50),
                 Topology.dilated(4, W_local=5, stride=50, W_far=1000)):
        est = testable_fraction(ds, topo, seed=seed)
        r = hgsse.scan(ds, topo, device="cpu", top_k=100, histogram=True)
        rows.append(dict(topology=repr(topo), k=topo.k, n_candidates=est.n_candidates,
                         preflight_s=est.seconds, scan_s=r.wall_seconds,
                         ratio=est.seconds / r.wall_seconds,
                         passes=bool(est.seconds < 1.0 or est.seconds < 0.05 * r.wall_seconds)))
    t0 = time.perf_counter()
    pf = hgsse.auto_tune(ds, budget_minutes=15, device="cpu")
    rows.append(dict(topology="auto_tune (all front candidates)", k=None,
                     n_candidates=None, preflight_s=pf.preflight_seconds,
                     scan_s=time.perf_counter() - t0,
                     ratio=pf.preflight_seconds / max(time.perf_counter() - t0, 1e-9),
                     passes=None))
    return rows


def gate_c(seed: int) -> bool:
    X, _ = S.binary_ld(300, 500, rho=0.9, seed=seed)
    ds = hgsse.Dataset.from_numpy(X)
    t = Topology.window(4, 12)
    a = testable_fraction(ds, t, seed=7).to_dict()
    b = testable_fraction(ds, t, seed=7).to_dict()
    a.pop("seconds"), b.pop("seconds")
    return a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-samples", type=int, default=2000)
    a = ap.parse_args()
    rows = gate_a(a.n_samples, a.seed)
    print(f"{'design':30s} {'k':>2s} {'cand':>10s} {'scan':>6s} {'est':>6s} "
          f"{'lo':>6s} {'hi':>6s} in  pre s  scan s")
    for r in rows:
        print(f"{r['design']:30s} {r['k']:2d} {r['n_candidates']:10d} "
              f"{r['scan_fraction']:6.3f} {r['est']:6.3f} {r['lo']:6.3f} {r['hi']:6.3f} "
              f"{'Y' if r['inside'] else 'N'}{'e' if r['exact'] else ' '} "
              f"{r['preflight_s']:6.3f} {r['scan_s']:6.3f}")
    n_in = sum(r["inside"] for r in rows)
    sampled = [r for r in rows if not r["exact"]]
    print(f"gate (a): {n_in}/{len(rows)} inside ({sum(r['inside'] for r in sampled)}/"
          f"{len(sampled)} sampled designs); n_testable inside: "
          f"{sum(r['n_testable_inside'] for r in rows)}/{len(rows)}")
    rb = gate_b(a.seed, a.quick)
    for r in rb:
        print(f"gate (b): {r['topology']:60s} pre {r['preflight_s']:.3f} s, scan "
              f"{r['scan_s']:.3f} s, ratio {r['ratio']:.3f}, pass {r['passes']}")
    rc = gate_c(a.seed)
    print(f"gate (c): deterministic = {rc}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(gate_a=rows, gate_b=rb, gate_c=rc), f, indent=1)


if __name__ == "__main__":
    main()
