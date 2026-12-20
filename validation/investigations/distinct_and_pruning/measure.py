"""Measure, per (dataset, window topology):

  Q1  distinct tests: column classes; distinct labelled partitions among testable / evaluated
      candidates; distinct count tables (raw and up to site permutation + complement).
  Q2  enumeration pruning: share of candidates whose prefix table has an empty cell (exact,
      never changes any output), share unidentifiable (upper bound for minimal-Tarone
      pruning), share with any empty (k-1)-margin; with tarone="full", the share whose prefix
      p_min bound exceeds alpha / j* (j* from the engine's own tarone="full" scan);
      estimated popcount work skipped.

Every candidate is enumerated (no sampling). Engine counts (n_evaluated, n_unidentifiable)
are cross-checked against the NumPy recount.

usage: measure.py [--quick] [--only NAME]  -> results/measure.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import common as C
import datasets as D

OUT = os.path.join(C.HERE, "results")
N_THREADS = 6
ALPHA = 0.05


def enumerate_valid(ds, k, W):
    """All evaluated candidates of Topology.window(k, W): (cols (N,k) int64)."""
    topo = C.hgsse.Topology.window(k, W)
    _, loci, _ = topo.enumerate(ds.L, 1)
    loci = loci.astype(np.int64)
    valid = ds.col_valid.reshape(ds.L, ds.c).astype(bool)
    chans = [np.flatnonzero(valid[l]) for l in range(ds.L)]
    nv = np.array([len(x) for x in chans])
    off = np.concatenate([[0], np.cumsum(nv)])
    flat = np.concatenate([l * ds.c + chans[l] for l in range(ds.L)] + [np.zeros(0, np.int64)])
    rows = loci
    cols = np.zeros((rows.shape[0], 0), np.int64)
    for j in range(k):
        n = nv[rows[:, j]]
        keep = n > 0
        rows, cols, n = rows[keep], cols[keep], n[keep]
        rep = np.repeat(np.arange(rows.shape[0]), n)
        start = np.repeat(np.cumsum(n) - n, n)
        within = np.arange(rep.shape[0]) - start
        newc = flat[off[rows[rep, j]] + within]
        rows = rows[rep]
        cols = np.concatenate([cols[rep], newc[:, None]], axis=1)
    return topo, cols


def run_one(spec, k, W, tarone=True):
    ds = spec["ds"]
    t0 = time.time()
    topo, cols = enumerate_valid(ds, k, W)
    N = cols.shape[0]
    rec = dict(dataset=spec["name"], k=k, W=W, M=int(ds.M), L=int(ds.L), c=int(ds.c),
               n_valid_cols=int(ds.n_valid_cols), n_evaluated=int(N))
    if N == 0:
        return rec
    # engine counts (and the full-Tarone denominator)
    res = C.hgsse.scan(ds, topo, top_k=0, n_threads=N_THREADS, device="cpu",
                       tarone="full" if tarone else "minimal", tarone_alpha=ALPHA)
    assert res.n_evaluated == N, (res.n_evaluated, N)
    rec["engine_seconds"] = res.seconds
    rec["engine_n_unidentifiable"] = int(res.n_unidentifiable)
    rec["n_testable"] = int(res.n_testable)
    if tarone:
        rec["n_testable_tarone"] = int(res.n_testable_tarone)

    cls, n_cls, n_valid = C.column_classes(ds)
    rec["n_column_classes"] = n_cls
    W64 = ds.words
    unid = np.zeros(N, bool)
    pre = np.zeros(N, bool)
    anym = np.zeros(N, bool)
    bound = np.zeros(N)
    uniq_tabs = []
    CH = 200_000
    for s in range(0, N, CH):
        cells = C.cell_tables(W64, cols[s:s + CH], ds.M)
        u = C.unidentifiable(cells, k)
        unid[s:s + CH] = u
        pre[s:s + CH] = C.prefix_empty(cells, k)
        anym[s:s + CH] = C.any_margin_empty(cells, k)
        bound[s:s + CH] = C.prefix_pmin_bound(cells, k)
        if k <= 4:
            uniq_tabs.append(np.unique(cells[~u].astype(np.int32), axis=0))
    assert int(unid.sum()) == rec["engine_n_unidentifiable"], (unid.sum(), rec)
    assert not (pre & ~unid).any()          # prefix-empty => unidentifiable (proof check)
    test = ~unid
    rec["distinct_partitions_evaluated"] = C.distinct_partitions(cls, cols, np.ones(N, bool))
    rec["distinct_partitions_testable"] = C.distinct_partitions(cls, cols, test)
    if k <= 4:
        U = np.unique(np.concatenate(uniq_tabs), axis=0) if uniq_tabs else np.zeros((0, 1 << k))
        rec["distinct_count_tables_raw"] = int(U.shape[0])
        rec["distinct_count_tables_canon"] = C.distinct_count_tables(U.astype(np.int64), k)
    rec["frac_unidentifiable"] = float(unid.mean())
    rec["frac_prefix_empty"] = float(pre.mean())
    rec["frac_any_margin_empty"] = float(anym.mean())
    # popcount work: per candidate 2^(k-1) AND+popcount sweeps over the words; per distinct
    # prefix column tuple one rebuild of 2^(k-1) monomials (~ the same cost). Pruning skips the
    # candidate sweeps under an empty prefix (the prefix is still built: it is the test).
    n_pref = int(np.unique(cols[:, :k - 1], axis=0).shape[0])
    rec["n_prefix_tuples"] = n_pref
    rec["work_frac_skipped_prefix_rule"] = float(pre.sum() / (N + n_pref))
    if tarone:
        j = rec["n_testable_tarone"]
        thr = np.log10(ALPHA / j)
        tp = pre | (bound > thr)
        rec["frac_tarone_prefix_prunable_at_final_j"] = float(tp.mean())
        rec["work_frac_skipped_tarone_rule"] = float(tp.sum() / (N + n_pref))
        # soundness spot check of the bound: exact p_min on prefix-bound-prunable candidates
        # that are NOT unidentifiable (and on a random sample of small-support tables)
        rng = np.random.default_rng(1)
        cand = np.flatnonzero(tp & ~unid)
        small = np.flatnonzero(~unid & (bound > -40))
        chk = np.unique(np.concatenate([rng.choice(cand, min(300, cand.size), replace=False)
                                        if cand.size else np.zeros(0, int),
                                        rng.choice(small, min(300, small.size), replace=False)
                                        if small.size else np.zeros(0, int)]))
        viol = 0
        worst = np.inf
        if chk.size:
            cells = C.cell_tables(W64, cols[chk], ds.M)
            for i in range(chk.size):
                lp = C.log10_pmin_exact(cells[i], k)
                if bound[chk[i]] > lp + 1e-9:
                    viol += 1
                worst = min(worst, lp - bound[chk[i]])
        rec["bound_checked"] = int(chk.size)
        rec["bound_violations"] = viol
        rec["bound_min_slack_decades"] = float(worst) if chk.size else None
        rec["n_tarone_prunable_testable"] = int((tp & ~unid).sum())
    rec["seconds"] = time.time() - t0
    return rec


def configs(quick):
    if quick:
        return [(lambda: D.yeast(600), [(2, 20), (3, 10)]),
                (lambda: D.synth_rare(L=150), [(3, 10)])]
    bin_w = [(2, 50), (3, 30), (4, 12), (5, 8), (6, 8)]
    return [
        (lambda: D.yeast(3000), bin_w),
        (lambda: D.yeast(pruned=True), bin_w),
        (lambda: D.g1k_common(1500, "EUR"), bin_w),
        (lambda: D.g1k_rare(3000, 0.002), bin_w),
        (lambda: D.g1k_rare(3000, 0.01), bin_w),
        (lambda: D.synth_rare(), bin_w),
        (lambda: D.selex("ALX3_TGCAAG20NGA_AE"), [(2, 99), (3, 99), (4, 99), (5, 6), (6, 7)]),
        (lambda: D.msa("fs_fam_3uyi_3uyi"), [(2, 30), (3, 8), (4, 6), (5, 5), (6, 6)]),
        (lambda: D.msa("fs_fam_4aal_4aan"), [(2, 30), (3, 8), (4, 6), (5, 5)]),
        (lambda: D.msa("fs_fam_3uyi_3uyi", min_maf=0.01), [(2, 30), (3, 4), (4, 3)]),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "measure.quick.json" if args.quick else "measure.json")
    recs = []
    if os.path.exists(path) and not args.quick:
        recs = json.load(open(path))
    done = {(r["dataset"], r["k"], r["W"]) for r in recs}
    for mk, tops in configs(args.quick):
        spec = mk()
        if args.only and args.only not in spec["name"]:
            continue
        print(spec["name"], spec["note"], "L=", spec["ds"].L, flush=True)
        for k, W in tops:
            W = min(W, spec["ds"].L - 1)
            if (spec["name"], k, W) in done:
                continue
            r = run_one(spec, k, W)
            r["note"] = spec["note"]
            recs.append(r)
            print(json.dumps({x: r.get(x) for x in (
                "dataset", "k", "W", "n_evaluated", "n_testable", "n_testable_tarone",
                "n_column_classes", "n_valid_cols", "distinct_partitions_testable",
                "distinct_count_tables_canon", "frac_unidentifiable", "frac_prefix_empty",
                "frac_tarone_prefix_prunable_at_final_j", "bound_violations", "seconds")}),
                flush=True)
            json.dump(recs, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
