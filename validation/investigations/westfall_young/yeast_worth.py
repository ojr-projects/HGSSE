"""What a WY threshold would be worth on the M14 yeast detection scan: all 19 binarised
traits with a published QTL-QTL list, k = 2 contrast on every 4th marker (7,055 markers,
as in validation/head_to_head.py), per trait J label permutations on the GPU (chunks are
short; the GPU is checked before each trait). Counts significant pairs and 50-kb clumps at
the exact-p Bonferroni threshold and at the per-trait WY threshold.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

import wy_common as wc


def clumps(a, b, chrom, pos, sig, bp=50_000):
    """Greedy clumping of significant pairs (positions of both ends within bp)."""
    ix = np.flatnonzero(sig)
    taken = []
    for i in ix:
        ok = True
        for j in taken:
            if (chrom[a[i]] == chrom[a[j]] and chrom[b[i]] == chrom[b[j]]
                    and abs(pos[a[i]] - pos[a[j]]) <= bp and abs(pos[b[i]] - pos[b[j]]) <= bp):
                ok = False
                break
        if ok:
            taken.append(i)
    return len(taken)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--top-k", type=int, default=5000)
    a = ap.parse_args()
    import head_to_head as hh
    Y = hh.load_yeast()
    idx = np.arange(0, hh.YEAST_SHAPE[1], hh.YEAST_DETECT_STEP)
    path = os.path.join(wc.RESULTS, "yeast_worth.json")
    import json
    out = json.load(open(path)) if os.path.exists(path) else {}
    for ti, tr in enumerate(sorted(Y["published"])):
        if tr in out:
            continue
        if a.device == "cuda":
            while wc.gpu_busy():
                print("GPU busy; waiting 300 s", flush=True)
                time.sleep(300)
        keep, y, _ = hh.binarise(Y["traits"][tr])
        X = Y["X"][keep][:, idx]
        ds = hh.binary_dataset(X)
        topo = hh.topo_all(2, ds.L)
        t0 = time.time()
        obs, r = wc.scan_minp(ds, topo, contrast=y, top_k=a.top_k, device=a.device, threads=1)
        rng = np.random.default_rng(1000 + ti)
        mins = [wc.scan_minp(ds, topo, contrast=wc.permute_within(y, None, rng), top_k=30,
                             device=a.device, threads=1)[0]["min_log10_p_exact"]
                for _ in range(a.perms)]
        se = wc.summarize(mins, obs["n_testable"])
        h = r.hits
        le = np.asarray(h.log10_p_exact, float)
        loc = np.asarray(h.loci)
        ga, gb = idx[loc[:, 0]], idx[loc[:, 1]]
        sb = le <= se["log10_t_bonf"]
        sw = le <= se["log10_t_wy"]
        pubs = Y["published"][tr]

        def n_pub(sig):
            n = 0
            for q in pubs:
                m = sig & (((Y["chrom"][ga] == q["chr1"]) & (np.abs(Y["pos"][ga] - q["pos1"]) <= hh.MATCH_BP)
                            & (Y["chrom"][gb] == q["chr2"]) & (np.abs(Y["pos"][gb] - q["pos2"]) <= hh.MATCH_BP))
                           | ((Y["chrom"][gb] == q["chr1"]) & (np.abs(Y["pos"][gb] - q["pos1"]) <= hh.MATCH_BP)
                              & (Y["chrom"][ga] == q["chr2"]) & (np.abs(Y["pos"][ga] - q["pos2"]) <= hh.MATCH_BP)))
                n += bool(m.any())
            return n
        rec = dict(trait=tr, M=int(X.shape[0]), n_testable=obs["n_testable"], J=a.perms,
                   fold=se["fold_vs_bonf"], fold_lo=se["fold_vs_bonf_lo"], fold_hi=se["fold_vs_bonf_hi"],
                   log10_t_bonf=se["log10_t_bonf"], log10_t_wy=se["log10_t_wy"],
                   obs_min_log10_p_exact=obs["min_log10_p_exact"],
                   sig_pairs_bonf=int(sb.sum()), sig_pairs_wy=int(sw.sum()),
                   clumps_bonf=clumps(ga, gb, Y["chrom"], Y["pos"], sb),
                   clumps_wy=clumps(ga, gb, Y["chrom"], Y["pos"], sw),
                   published_found_bonf=n_pub(sb), published_found_wy=n_pub(sw),
                   n_published=len(pubs), truncated=bool(sw.sum() >= a.top_k),
                   secs=time.time() - t0)
        out[tr] = rec
        print(rec, flush=True)
        wc.jdump(path, out)


if __name__ == "__main__":
    main()
