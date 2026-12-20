"""M18: how much GPU work a prefix pre-pass would remove (estimate for the owner's decision).

The GPU kernel (src/cuda/kernels.cu) gives each thread one prefix placement (anchor aB of a
segment, prefix pattern of a group chunk gci, prefix channel combo qp) and up to R last
options; a block runs consecutive anchors of one (gci, qp). A pre-pass would compute every
prefix's (k-1)-site table, drop the dead ones (an empty cell: every extension untestable)
and compact the work list. Measured here, per (dataset, k, window), over every evaluated
valid candidate (window topology; each valid prefix column tuple weighted by its valid
last options, so the candidates themselves are not materialised):

* items_dead:      share of distinct prefixes (k-1 columns) with an empty prefix cell;
* work_dead:       candidate-weighted share (each prefix weighted by its last options), i.e.
                   the share of the main kernel's (prefix, last option) work a compacted
                   pre-pass removes;
* warp_dead:       candidate-weighted share in groups of 32 consecutive anchors of one
                   (prefix pattern, channel combo) in which *every* prefix is dead: what
                   skipping would save without compaction (a warp runs in lockstep);
* prepass_cost:    prefixes / candidates (the pre-pass is a (k-1)-order count over the
                   prefixes; its cost relative to the main kernel is about this times
                   2^(k-2) / 2^(k-1), i.e. half of it).

usage: python gpu_prepass.py [--only NAME]   -> results/gpu_prepass.json / .md
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np

from common import HERE, cell_tables, hgsse
import datasets as D
from engine_prune_bench import SMALL_CASES as CASES, _g1k_rare_cache_link

RESULTS = os.path.join(HERE, "results")


def _window_prefixes(L, k, W):
    """Window topology (offsets: k - 1 distinct values in 1..W): the prefix placements
    (anchor a, prefix offsets o_1 < ... < o_{k-2}) and, per prefix, the admissible last
    offsets (o_{k-2}, W]. Returns (pre_loci (P, k-1), last_lo (P,)) with last_lo the first
    admissible last offset; checked against Topology.enumerate in --selftest."""
    offs = [np.array(c, np.int64) for c in itertools.combinations(range(1, W + 1), k - 2)]
    if k == 2:
        offs = [np.zeros(0, np.int64)]
    rows, lo = [], []
    for o in offs:
        top = int(o[-1]) if o.size else 0
        if top >= W:
            continue
        a = np.arange(L, dtype=np.int64)
        a = a[a + top + 1 < L]          # at least one last locus in bounds
        rows.append(np.concatenate([a[:, None], a[:, None] + o[None, :]], axis=1))
        lo.append(np.full(a.shape[0], top + 1, np.int64))
    return np.concatenate(rows), np.concatenate(lo)


def measure(ds, k, W, chunk=2_000_000):
    """Dead shares over every valid candidate of window(k, W), without enumerating the
    candidates: each valid prefix column tuple is weighted by its valid last options."""
    L, c = int(ds.L), int(ds.c)
    valid = np.asarray(ds.col_valid, bool).reshape(L, c)
    nvalid = valid.sum(axis=1).astype(np.int64)
    cum = np.concatenate([[0], np.cumsum(nvalid)])
    pre_loci, last_lo = _window_prefixes(L, k, W)
    a = pre_loci[:, 0]
    hi = np.minimum(a + W, L - 1)                       # last locus in [a + lo, a + W]
    n_last = cum[hi + 1] - cum[a + last_lo]            # valid last columns per placement
    keep = n_last > 0
    pre_loci, n_last = pre_loci[keep], n_last[keep]
    words = np.asarray(ds.bits.words)
    tot = dead_w = 0.0
    n_pre = n_dead = 0
    warp_alive = {}
    warp_w = {}
    # expand prefix channel combos (valid columns only), chunked over placements
    combos = np.array(list(itertools.product(range(c), repeat=k - 1)), np.int64)
    step = max(1, chunk // combos.shape[0])
    for s in range(0, pre_loci.shape[0], step):
        pl, nl = pre_loci[s:s + step], n_last[s:s + step]
        cols = pl[:, None, :] * c + combos[None, :, :]          # (P, C, k-1)
        ok = valid.reshape(-1)[cols].all(axis=2)
        pidx, cidx = np.nonzero(ok)
        if pidx.size == 0:
            continue
        cc = cols[pidx, cidx]
        w = nl[pidx].astype(np.float64)
        dead = (cell_tables(words, cc, int(ds.M)) == 0).any(axis=1)
        tot += w.sum()
        dead_w += w[dead].sum()
        n_pre += dead.size
        n_dead += int(dead.sum())
        # warp groups: (prefix offset pattern, channel combo, anchor // 32)
        pat = pl[pidx, 1:] - pl[pidx, :1]
        key = np.concatenate([pat, combos[cidx], (pl[pidx, 0] // 32)[:, None]], axis=1)
        uk, kinv = np.unique(key, axis=0, return_inverse=True)
        kinv = kinv.reshape(-1)
        alive = np.bincount(kinv, weights=(~dead).astype(np.float64), minlength=len(uk))
        wsum = np.bincount(kinv, weights=w, minlength=len(uk))
        for t, al, ws in zip(map(tuple, uk), alive, wsum):
            warp_alive[t] = warp_alive.get(t, 0.0) + al
            warp_w[t] = warp_w.get(t, 0.0) + ws
    if tot == 0:
        return None
    warp_dead = sum(warp_w[t] for t in warp_w if warp_alive[t] == 0) / tot
    return dict(k=k, W=W, n_candidates=int(tot), n_prefixes=int(n_pre),
                items_dead=n_dead / n_pre, work_dead=dead_w / tot, warp_dead=warp_dead,
                prepass_cost=n_pre / tot)


def selftest():
    """measure() against a brute-force enumeration on small data."""
    rng = np.random.default_rng(1)
    for onehot in (False, True):
        for k, W in ((3, 5), (4, 6), (5, 7)):
            if onehot:   # DNA one-hot, skewed symbol frequencies: some channels invalid
                X = rng.choice(4, size=(300, 40), p=[0.85, 0.1, 0.04, 0.01])
                ds = hgsse.Dataset.from_numpy(X, alphabet="DNA", reduction="onehot",
                                              min_maf=0.02, compact=False)
            else:
                X = (rng.random((300, 40)) < rng.uniform(0.005, 0.2, 40)).astype(np.uint8)
                ds = hgsse.Dataset.from_numpy(X, min_maf=0.02, compact=False)
            _, loci, cols = hgsse.Topology.window(k, W).enumerate(ds.L, ds.c)
            ok = ds.col_valid[cols].all(axis=1)
            cols = cols[ok]
            tabs = cell_tables(np.asarray(ds.bits.words), cols[:, :k - 1], int(ds.M))
            want = float((tabs == 0).any(axis=1).mean())
            got = measure(ds, k, W)
            assert got["n_candidates"] == cols.shape[0], (got, cols.shape)
            assert abs(got["work_dead"] - want) < 1e-12, (got, want)
    print("selftest ok")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    _g1k_rare_cache_link()
    rows = []
    for builder, bkw, density, kws in CASES:
        d = getattr(D, builder)(**bkw)
        if args.only and args.only not in d["name"]:
            continue
        ds = d["ds"]
        for k, W in kws:
            r = measure(ds, k, W)
            if r is None:
                continue
            r.update(dataset=d["name"], density=density)
            rows.append(r)
            print(f"{d['name']} k={k} W={W}: work_dead {r['work_dead']:.3f} warp_dead "
                  f"{r['warp_dead']:.3f} items_dead {r['items_dead']:.3f} "
                  f"prefixes/candidates {r['prepass_cost']:.3f}", flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "gpu_prepass.json"), "w") as f:
        json.dump(rows, f, indent=1)
    lines = ["| dataset | density | k | W | candidates | prefixes / candidates | dead prefixes | "
             "dead work (compacted) | dead work (whole warps only) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['density']} | {r['k']} | {r['W']} | "
                     f"{r['n_candidates']:,} | {r['prepass_cost']:.3f} | {r['items_dead']:.3f} | "
                     f"{r['work_dead']:.3f} | {r['warp_dead']:.3f} |")
    with open(os.path.join(RESULTS, "gpu_prepass.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
