"""Westfall-Young loosening on real data (prototype: one hgsse.scan per permutation).

Subcommands
-----------
yeast  : BYxRM segregants (validation/head_to_head.py loader), binarised trait as contrast=,
         k = 2 on an evenly thinned marker subset and k = 3 on a smaller one; trait labels
         permuted.
selex  : HT-SELEX bound (fg) versus background (bg) reads (validation/selex_replicates.py
         loader), deduplicated raw reads, one-hot DNA; library labels permuted; k = 2, 3.
human  : 1000 Genomes EUR haplotypes of chr21 (validation/human_ld.py cache, read-only), plain
         g2, no phenotype. Two label-free schemes: per-site independent row permutation and a
         parametric bootstrap from a fitted first-order Markov chain; also full Tarone.

Every run records, per permutation, the family minimum of the asymptotic and exact p, the
time per permutation, and the thresholds (WY with an order-statistic 95 % interval,
Bonferroni, full Tarone where defined).
"""
from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np

import wy_common as wc
from wy_common import hgsse

MAIN_CACHE = "/home/oliver/code/HGSSE/validation/cache"   # read-only


def run_perms(label, ds, topo, y, J, seed, *, strata=None, top_k=30, device="cpu",
              reference=None, log=print):
    rng = np.random.default_rng(seed)
    obs, r = wc.scan_minp(ds, topo, contrast=y, strata=strata, top_k=top_k, device=device,
                          reference=reference)
    mins_a, mins_e, ranks, secs, esecs = [], [], [], [], []
    t0 = time.time()
    for j in range(J):
        yp = wc.permute_within(y, strata, rng)
        o, _ = wc.scan_minp(ds, topo, contrast=yp, strata=strata, top_k=top_k, device=device,
                            reference=reference)
        mins_a.append(o["min_log10_p"])
        mins_e.append(o["min_log10_p_exact"])
        ranks.append(o["rank_exact"])
        secs.append(o["secs"])
        esecs.append(o["engine_secs"])
        if (j + 1) % max(1, J // 10) == 0:
            log(f"  {label}: {j + 1}/{J} perms, {time.time() - t0:.0f}s")
    sa = wc.summarize(mins_a, obs["n_evaluated"])
    se = wc.summarize(mins_e, max(obs["n_testable"], 1))
    # observed hits at each threshold
    h = r.hits
    lp = np.asarray(h.log10_p, float)
    le = np.asarray(h.log10_p_exact, float)
    rec = dict(label=label, device=obs["device"], n_evaluated=obs["n_evaluated"],
               n_testable=obs["n_testable"], J=J, top_k=top_k,
               secs_obs=obs["secs"], secs_per_perm_median=float(np.median(secs)),
               secs_per_perm_mean=float(np.mean(secs)),
               engine_secs_per_perm_median=float(np.median(esecs)),
               asymptotic=sa, exact=se,
               rank_of_exact_min_max=int(max(ranks)), rank_of_exact_min_p99=float(np.percentile(ranks, 99)),
               obs_hits_retained=int(len(h)),
               obs_hits_bonf_a=int(np.sum(lp <= sa["log10_t_bonf"])),
               obs_hits_wy_a=int(np.sum(lp <= sa["log10_t_wy"])),
               obs_hits_bonf_e=int(np.sum(le <= se["log10_t_bonf"])),
               obs_hits_wy_e=int(np.sum(le <= se["log10_t_wy"])),
               mins_a=mins_a, mins_e=mins_e)
    log(f"{label}: n_eval={obs['n_evaluated']:,} n_testable={obs['n_testable']:,} "
        f"fold(asym)={sa['fold_vs_bonf']:.2f} [{sa['fold_vs_bonf_lo']:.2f},{sa['fold_vs_bonf_hi']:.2f}] "
        f"fold(exact)={se['fold_vs_bonf']:.2f} [{se['fold_vs_bonf_lo']:.2f},{se['fold_vs_bonf_hi']:.2f}] "
        f"t/perm={rec['secs_per_perm_median']:.3f}s")
    return rec


# ----------------------------------------------------------------------------- yeast

def yeast(args, log):
    import head_to_head as hh
    Y = hh.load_yeast()
    out = []
    for tr in args.traits.split(","):
        keep, y, med = hh.binarise(Y["traits"][tr])
        X = Y["X"][keep]
        for k, nm in ((2, args.yeast_k2_markers), (3, args.yeast_k3_markers)):
            idx = hh.thin(X.shape[1], nm)
            ds = hh.binary_dataset(X[:, idx])
            topo = hh.topo_all(k, ds.L)
            rec = run_perms(f"yeast {tr} k={k} markers={len(idx)}", ds, topo, y, args.perms,
                            args.seed + k, top_k=args.top_k, device=args.device, log=log)
            rec.update(dataset="yeast", trait=tr, k=k, markers=int(len(idx)),
                       M=int(X.shape[0]), n_high=int(y.sum()), L_valid=int(np.sum(ds.col_valid)))
            # marker correlation: mean |r| of adjacent thinned markers
            G = X[:, idx].astype(float)
            r_adj = [abs(np.corrcoef(G[:, i], G[:, i + 1])[0, 1]) for i in range(len(idx) - 1)]
            rec["adjacent_abs_r_median"] = float(np.nanmedian(r_adj))
            out.append(rec)
            wc.jdump(os.path.join(wc.RESULTS, f"real_yeast{args.tag}.json"), out)
    return out


# ----------------------------------------------------------------------------- selex

def selex(args, log):
    import selex_replicates as sr
    from hgsse import samples as hs
    out = []
    for d in args.selex_libs.split(","):
        lib = sr.load_library(d)
        fg = lib["fg_dedup"]
        bg = hs.collapse_duplicates(lib["bg"]).unique
        rng = np.random.default_rng(args.seed)
        if args.selex_max_bg and len(bg) > args.selex_max_bg:
            bg = [bg[i] for i in np.sort(rng.choice(len(bg), args.selex_max_bg, replace=False))]
        seqs = list(bg) + list(fg)
        y = np.array(["bg"] * len(bg) + ["fg"] * len(fg))
        with wc.quiet():
            ds = hgsse.Dataset.from_numpy(seqs, alphabet="DNA", reduction="onehot",
                                          missing="major", min_maf=sr.MIN_MAF, compact=False)
        for k in [int(x) for x in args.ks.split(",")]:
            topo = hgsse.Topology.window(k, ds.L - 1)
            rec = run_perms(f"selex {d} k={k}", ds, topo, y, args.perms, args.seed + k,
                            top_k=args.top_k, device=args.device, reference="bg", log=log)
            rec.update(dataset="selex", lib=d, k=k, M_fg=len(fg), M_bg=len(bg), L=int(ds.L),
                       cols_valid=int(np.sum(ds.col_valid)))
            out.append(rec)
            wc.jdump(os.path.join(wc.RESULTS, f"real_selex{args.tag}.json"), out)
    return out


# ----------------------------------------------------------------------------- human

def fit_chain(X):
    X = np.asarray(X, np.uint8)
    f0 = X[:, 0].mean()
    p = X[:, :-1] == 1
    n1 = p.sum(0)
    n0 = (~p).sum(0)
    a = np.where(n1 > 0, (X[:, 1:] * p).sum(0) / np.maximum(n1, 1), 0.0)
    b = np.where(n0 > 0, (X[:, 1:] * ~p).sum(0) / np.maximum(n0, 1), 0.0)
    return f0, a, b


def sample_chain(fit, M, rng):
    f0, a, b = fit
    L = a.size + 1
    X = np.empty((M, L), np.uint8)
    X[:, 0] = rng.random(M) < f0
    U = rng.random((M, L))
    for l in range(1, L):
        X[:, l] = U[:, l] < np.where(X[:, l - 1] == 1, a[l - 1], b[l - 1])
    return X


def human(args, log):
    z = np.load(os.path.join(MAIN_CACHE, "human_ld_slice.npz"), allow_pickle=False)
    H = np.unpackbits(z["haps_packed"], axis=1, count=int(z["n_snps"]))
    chrom = z["chrom"].astype(str)
    sup = z["hap_super"].astype(str)
    H = H[sup == "EUR"][:, chrom == "chr21"]
    # MAF filter first so that the fitted chain is over the scanned columns
    f = H.mean(0)
    keep = (f >= 0.05) & (f <= 0.95)
    H = H[:, np.flatnonzero(keep)[:args.human_snps]]
    M, L = H.shape
    log(f"human: EUR haplotypes M={M}, L={L}")

    def mk(X):
        with wc.quiet():
            return hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)

    fit = fit_chain(H)
    out = []
    for k, W in ((2, 50), (3, 30)):
        topo = hgsse.Topology.window(k, W)
        ds = mk(H)
        obs, r = wc.scan_minp(ds, topo, top_k=args.top_k, tarone=wc.ALPHA)
        for scheme in ("site_perm", "markov_boot"):
            rng = np.random.default_rng(args.seed + 10 * k + (scheme == "markov_boot"))
            mins_a, mins_e, secs, ntar = [], [], [], []
            t0 = time.time()
            for j in range(args.perms):
                if scheme == "site_perm":
                    Xp = np.empty_like(H)
                    for l in range(L):
                        Xp[:, l] = H[rng.permutation(M), l]
                else:
                    Xp = sample_chain(fit, M, rng)
                tg = time.time() - t0
                o, _ = wc.scan_minp(mk(Xp), topo, top_k=args.top_k, tarone=wc.ALPHA)
                mins_a.append(o["min_log10_p"])
                mins_e.append(o["min_log10_p_exact"])
                ntar.append(o["n_testable_tarone"])
                secs.append(o["secs"])
                if (j + 1) % max(1, args.perms // 5) == 0:
                    log(f"  human k={k} {scheme}: {j + 1}/{args.perms} {time.time() - t0:.0f}s")
            sa = wc.summarize(mins_a, obs["n_evaluated"])
            se = wc.summarize(mins_e, max(obs["n_testable"], 1), n_tarone=obs["n_testable_tarone"])
            h = r.hits
            le = np.asarray(h.log10_p_exact, float)
            rec = dict(dataset="human", k=k, W=W, scheme=scheme, M=M, L=L, J=args.perms,
                       n_evaluated=obs["n_evaluated"], n_testable=obs["n_testable"],
                       n_testable_tarone=obs["n_testable_tarone"],
                       n_testable_tarone_resampled_median=float(np.median(ntar)),
                       asymptotic=sa, exact=se,
                       secs_per_rep_median=float(np.median(secs)),
                       obs_hits_retained=int(len(h)),
                       obs_hits_bonf_e=int(np.sum(le <= se["log10_t_bonf"])),
                       obs_hits_tarone_e=int(np.sum(le <= se["log10_t_tarone"])),
                       obs_hits_wy_e=int(np.sum(le <= se["log10_t_wy"])),
                       mins_a=mins_a, mins_e=mins_e)
            log(f"human k={k} {scheme}: fold vs bonf (exact) {se['fold_vs_bonf']:.2f} "
                f"[{se['fold_vs_bonf_lo']:.2f},{se['fold_vs_bonf_hi']:.2f}], vs tarone "
                f"{se['fold_vs_tarone']:.2f}; asym {sa['fold_vs_bonf']:.2f}; "
                f"Meff/n_testable={se['m_eff'] / max(obs['n_testable'], 1):.3f}")
            out.append(rec)
            wc.jdump(os.path.join(wc.RESULTS, f"real_human{args.tag}.json"), out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["yeast", "selex", "human"])
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--top-k", type=int, default=30)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="")
    ap.add_argument("--traits", default="CopperSulfate,Lactate")
    ap.add_argument("--yeast-k2-markers", type=int, default=5000)
    ap.add_argument("--yeast-k3-markers", type=int, default=300)
    ap.add_argument("--selex-libs", default="ELK1_TCGGAA20NAGT_AG,GBX2_TCCCGA20NGCC_Y,"
                                            "HNF4A_TGACAG20NGA_AF")
    ap.add_argument("--selex-max-bg", type=int, default=0)
    ap.add_argument("--human-snps", type=int, default=1000)
    ap.add_argument("--ks", default="2,3", help="orders for selex")
    a = ap.parse_args()
    logf = open(os.path.join(wc.RESULTS, f"real_{a.what}{a.tag}.log"), "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()
    log(f"=== {time.ctime()} {vars(a)}")
    {"yeast": yeast, "selex": selex, "human": human}[a.what](a, log)


if __name__ == "__main__":
    main()
