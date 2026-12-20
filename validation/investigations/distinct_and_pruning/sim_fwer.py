"""FWER of distinct-test denominators on null data with many duplicated columns (Q1d).

Per replicate: every candidate of a window topology is scanned with the engine (tarone="full",
top_k = all, exact p for every candidate). Rejection rules, each "reject if exact p <= a / D":

  minimal      D = n_testable                          (engine default)
  partition    D = distinct labelled row partitions among testable candidates
               (= distinct sorted multisets of column classes; identical or complementary
               columns share a class)
  counts       D = distinct count tables among testable candidates, up to site permutation
               and complement (NOT a valid rule; included to show why)
  tarone       full Tarone over all testable candidates (exact, unbinned p_min from the engine)
  tarone_part  full Tarone over one representative per partition class

usage: sim_fwer.py [--reps N] -> results/sim_fwer.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

import common as C

OUT = os.path.join(C.HERE, "results")
ALPHAS = (0.05, 0.2)


def gen(design, rng):
    if design.startswith("dup"):
        M, nb = 400, 30
        if design == "dup_indep":
            f = rng.uniform(0.2, 0.5, nb)
            B = (rng.random((M, nb)) < f).astype(np.uint8)
        else:   # dup_ld: Markov chain along base columns, lag-1 agreement 0.85
            B = np.empty((M, nb), np.uint8)
            B[:, 0] = rng.random(M) < 0.35
            for j in range(1, nb):
                flip = rng.random(M) < 0.15
                B[:, j] = B[:, j - 1] ^ flip
        cols, base = [], []
        for j in range(nb):
            d = rng.integers(1, 7)
            for t in range(d):
                cols.append(B[:, j] if (t == 0 or rng.random() < 0.5) else 1 - B[:, j])
                base.append(j)
        return np.stack(cols, axis=1), np.array(base)
    if design == "sparse":
        M, L = 300, 60
        f = rng.uniform(0.02, 0.08, L)
        return (rng.random((M, L)) < f).astype(np.uint8), np.arange(L)
    if design == "fixed_mac":
        # every column has exactly 3 ones among 300 samples: all tables share their margins,
        # so few distinct count tables exist although the tests are (nearly) independent
        M, L = 300, 60
        X = np.zeros((M, L), np.uint8)
        for j in range(L):
            X[rng.choice(M, 3, replace=False), j] = 1
        return X, np.arange(L)
    if design == "sparse_dup":
        M, nb = 300, 25
        f = rng.uniform(0.02, 0.08, nb)
        B = (rng.random((M, nb)) < f).astype(np.uint8)
        idx = np.repeat(np.arange(nb), rng.integers(1, 5, nb))
        return B[:, idx], idx
    raise ValueError(design)


def one(design, k, W, seed):
    rng = np.random.default_rng(seed)
    X, base = gen(design, rng)
    ds = C.hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=0.01,
                                    compact=False)
    topo = C.hgsse.Topology.window(k, W)
    n_all = topo.count(ds.L, ds.c)
    res = C.hgsse.scan(ds, topo, top_k=n_all, n_threads=6, device="cpu", tarone="full",
                       tarone_alpha=0.05)
    h = res.hits
    test = ~np.asarray(h.unidentifiable)
    lp = np.asarray(h.log10_p_exact)[test]
    lpm = np.asarray(h.log10_p_min)[test]
    cols = np.asarray(h.columns)[test]
    tabs = np.asarray(h.table)[test]
    cls, _, _ = C.column_classes(ds)
    key = np.sort(cls[cols], axis=1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    D_part = first.shape[0]
    D_cnt = C.distinct_count_tables(tabs.astype(np.int64), k) if tabs.shape[0] else 0
    out = dict(n_eval=int(res.n_evaluated), n_testable=int(test.sum()), D_part=int(D_part),
               D_counts=int(D_cnt))
    # true nulls: tuples whose columns come from distinct base columns (k = 2 pairs of copies of
    # one base column are real, perfect associations and are not counted as false rejections)
    bt = np.sort(base[cols], axis=1)
    null = (np.diff(bt, axis=1) != 0).all(axis=1)
    out["n_true_null_testable"] = int(null.sum())
    minp = lp[null].min() if null.any() else 0.0
    for a in ALPHAS:
        la = math.log10(a)
        rej = {}
        rej["minimal"] = null.any() and minp <= la - math.log10(max(1, test.sum()))
        rej["partition"] = null.any() and minp <= la - math.log10(max(1, D_part))
        rej["counts"] = null.any() and minp <= la - math.log10(max(1, D_cnt))
        j, _ = C.tarone_j(lpm, a) if lp.size else (1, 0)
        rej["tarone"] = null.any() and minp <= la - math.log10(j)
        jp, _ = C.tarone_j(lpm[first], a) if lp.size else (1, 0)
        rej["tarone_part"] = null.any() and minp <= la - math.log10(jp)
        out[f"rej_{a}"] = {r: bool(v) for r, v in rej.items()}
        out[f"j_{a}"] = int(j)
        out[f"jpart_{a}"] = int(jp)
    return out


def cp_upper(x, n, conf=0.95):
    from scipy.stats import beta
    return 1.0 if x == n else float(beta.ppf(conf, x + 1, n - x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    designs = [("dup_indep", 2, 10), ("dup_indep", 3, 10), ("dup_ld", 3, 10),
               ("sparse", 2, 20), ("sparse", 3, 12), ("sparse_dup", 3, 12), ("fixed_mac", 2, 20)]
    summary = []
    for di, (d, k, W) in enumerate(designs):
        t0 = time.time()
        reps = [one(d, k, W, 1_000_003 * (di + 1) + r) for r in range(args.reps)]
        s = dict(design=d, k=k, W=W, reps=args.reps,
                 mean_n_eval=float(np.mean([r["n_eval"] for r in reps])),
                 mean_n_testable=float(np.mean([r["n_testable"] for r in reps])),
                 mean_D_part=float(np.mean([r["D_part"] for r in reps])),
                 mean_D_counts=float(np.mean([r["D_counts"] for r in reps])))
        for a in ALPHAS:
            s[f"mean_j_tarone_{a}"] = float(np.mean([r[f"j_{a}"] for r in reps]))
            s[f"mean_j_tarone_part_{a}"] = float(np.mean([r[f"jpart_{a}"] for r in reps]))
            for rule in ("minimal", "partition", "counts", "tarone", "tarone_part"):
                x = int(sum(r[f"rej_{a}"][rule] for r in reps))
                s[f"fwer_{rule}_{a}"] = x / args.reps
                s[f"fwer_{rule}_{a}_cp95"] = cp_upper(x, args.reps)
        s["seconds"] = time.time() - t0
        summary.append(s)
        print(json.dumps(s), flush=True)
        json.dump(summary, open(os.path.join(OUT, "sim_fwer.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
