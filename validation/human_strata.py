#!/usr/bin/env python
"""Real-data validation of sample strata (M6b gates, plan §15.4 / §16.11): 1000 Genomes 30x
phased haplotypes, chr21 x chr22, with pedigree labels for all 3,202 individuals.

Run from the repository root:

    .venv/bin/python validation/human_strata.py              # full -> results/human_strata.{json,md}
    .venv/bin/python validation/human_strata.py --quick      # reduced -> results/human_strata.quick.*

CPU only (sample strata run on the CPU; --device is accepted for symmetry and must be cpu).
Threads: --threads (default 12). Seeds fixed (--seed, default 0); results are deterministic.

Data (read-only, never modified):
  * the haplotype slice of validation/human_ld.py (same SNPs: the first 5,000 biallelic
    PASS SNVs per chromosome from chr21:15.0 Mb and chr22:17.0 Mb with ALT frequency in
    [0.05, 0.95] in every human_ld subset; cached in validation/cache/human_ld_slice.npz and
    rebuilt from the VCFs by human_ld's loader when missing);
  * the 1000 Genomes pedigree (registry §1.2): super-population and 26-population labels and
    founder status for all 3,202 individuals.

Arms (haplotypes; each person contributes two):
  EUR, AFR            single ancestry (pedigree labels, all individuals): the reference
  EUR_F, AFR_F        the same, founders only
  POOLED_MAGE         the 1,372 individuals labelled in the MAGE PC file (= human_ld POOLED),
                      for reproducing the ad hoc numbers of plan §16.1
  ALL                 all 3,202 individuals (612 offspring: trios / relatives included)
  FOUNDERS            the 2,590 founders (relatedness removed)
Labelings (sample strata): none; super (5 super-populations); pop (26 populations); PC
strata from the subset's own principal components (randomised SVD on LD-pruned columns):
pc2x2 (PC1, PC2 x 2 quantile bins), pc3x3 (PC1..3 x 3 bins, small cells merged), km5 /
km12 (k-means on PC1..4 / PC1..6). Designs: cross-chromosome split tuples (block 1 on
chr21, block 2 on chr22: an exact null within one homogeneous population) k = 2..5, and
the dense window designs of human_ld (k = 2..4; not nulls: haplotype structure).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, HERE)

import hgsse  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402
from hgsse import strata as hst  # noqa: E402
from hgsse._native import core  # noqa: E402
from hgsse.hits import clump as hgsse_clump  # noqa: E402

import human_ld  # noqa: E402  (same slice, same loader, same cache)

PED = "/home/oliver/data/hgsse_val_extras/20130606_g1k_3202_samples_ped_population.txt"
RESULTS = os.path.join(HERE, "results")
ALPHAS = (0.05, 0.01, 0.001)
AK = ("05", "01", "001")
CLUMP_D = 5
LOG05 = math.log10(0.05)


# ---------------------------------------------------------------------------------------
# Labels and subsets
# ---------------------------------------------------------------------------------------
def read_pedigree(samples):
    """Per haplotype: super-population, population, founder flag (pedigree, all 3,202)."""
    ped = {}
    with open(PED) as f:
        head = f.readline().split()
        ix = {h: i for i, h in enumerate(head)}
        for line in f:
            p = line.split()
            if p:
                ped[p[ix["SampleID"]]] = p
    missing = [s for s in samples if s not in ped]
    if missing:
        raise RuntimeError(f"{len(missing)} VCF samples not in the pedigree file")
    sup = np.array([ped[s][ix["Superpopulation"]] for s in samples])
    pop = np.array([ped[s][ix["Population"]] for s in samples])
    founder = np.array([ped[s][ix["FatherID"]] == "0" and ped[s][ix["MotherID"]] == "0"
                        for s in samples])
    return np.repeat(sup, 2), np.repeat(pop, 2), np.repeat(founder, 2)


def subset_masks(lab, mage_super):
    sup, fnd = lab["super"], lab["founder"]
    return {
        "EUR": sup == "EUR", "AFR": sup == "AFR",
        "EUR_F": (sup == "EUR") & fnd, "AFR_F": (sup == "AFR") & fnd,
        "POOLED_MAGE": mage_super != "NA",
        "ALL": np.ones(sup.shape[0], bool),
        "FOUNDERS": fnd.copy(),
    }


# ---------------------------------------------------------------------------------------
# Designs
# ---------------------------------------------------------------------------------------
def designs(n_per_chr, quick):
    g = n_per_chr
    S, W = hgsse.Topology.split, hgsse.Topology.window
    if quick:
        cross = [(2, "split(1+1)", lambda: S((1, 1), inner_w=1, gap_min=g)),
                 (3, "split(1+2,inner_w=5)", lambda: S((1, 2), inner_w=5, gap_min=g)),
                 (4, "split(2+2,inner_w=4)", lambda: S((2, 2), inner_w=4, gap_min=g))]
        win = [(3, "window(k=3,W=20)", lambda: W(3, 20))]
    else:
        cross = [(2, "split(1+1)", lambda: S((1, 1), inner_w=1, gap_min=g)),
                 (3, "split(1+2,inner_w=10)", lambda: S((1, 2), inner_w=10, gap_min=g)),
                 (4, "split(2+2,inner_w=10)", lambda: S((2, 2), inner_w=10, gap_min=g)),
                 (5, "split(2+3,inner_w=5)", lambda: S((2, 3), inner_w=5, gap_min=g))]
        win = [(2, "window(k=2,W=50)", lambda: W(2, 50)),
               (3, "window(k=3,W=30)", lambda: W(3, 30)),
               (4, "window(k=4,W=20)", lambda: W(4, 20))]
    return cross, win


def labelings_for(subset, quick):
    """Which labelings each subset is scanned with."""
    if subset in ("ALL", "FOUNDERS"):
        return (["none", "super", "pop", "pc2x2", "km5"] if quick else
                ["none", "super", "pop", "pc2x2", "pc3x3", "km5", "km12"])
    if subset == "POOLED_MAGE":
        return ["none", "super"]
    return ["none", "pop"]


def build_labelings(subset, X, lab, mask, mage_super, seed, log):
    """name -> (labels or None, description dict)."""
    out = {"none": (None, dict(n_strata=1))}
    sup = lab["super"][mask]
    pop = lab["pop"][mask]
    if subset == "POOLED_MAGE":
        out["super"] = (mage_super[mask], dict(source="MAGE PC file super-population"))
        return out
    out["super"] = (sup, dict(source="pedigree super-population"))
    out["pop"] = (pop, dict(source="pedigree 26 populations"))
    if subset in ("ALL", "FOUNDERS"):
        t0 = time.time()
        pca = hst.principal_components(X, n_pcs=8, n_columns=3000, select="ld", r2_max=0.2,
                                       ld_window=50, seed=seed)
        log(f"  {subset}: PCA on {pca.columns.size} LD-pruned columns in {pca.seconds:.1f} s; "
            f"variance explained {np.round(pca.variance_explained, 4).tolist()}")
        # how well do the PCs separate the labels? (between-label share of each PC)
        def r2(labels):
            res = []
            for j in range(pca.n_pcs):
                z = pca.scores[:, j]
                u, inv = np.unique(labels, return_inverse=True)
                cnt = np.bincount(inv).astype(float)
                mu = np.bincount(inv, weights=z) / cnt
                res.append(float(np.sum(cnt * (mu - z.mean()) ** 2) / (np.var(z) * z.size)))
            return res
        pinfo = dict(pca=pca.to_dict(), r2_super=r2(sup), r2_pop=r2(pop))
        specs = {"pc2x2": dict(n_pcs=2, method="bins", n_bins=2),
                 "pc3x3": dict(n_pcs=3, method="bins", n_bins=3),
                 "km5": dict(n_pcs=4, method="kmeans", n_clusters=5),
                 "km12": dict(n_pcs=6, method="kmeans", n_clusters=12)}
        for name, kw in specs.items():
            st = hst.strata_from_pcs(None, pca=pca, seed=seed, **kw)
            d = dict(st.summary(), pca_r2=pinfo)
            d.pop("pca", None)
            # agreement with the super-population labels (adjusted Rand)
            d["ari_super"] = adjusted_rand(st.labels, sup)
            d["ari_pop"] = adjusted_rand(st.labels, pop)
            out[name] = (st.labels, d)
        out["_pca"] = (pca, pinfo)
    return out


def adjusted_rand(a, b):
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    n = ia.size
    ct = np.zeros((ia.max() + 1, ib.max() + 1))
    np.add.at(ct, (ia, ib), 1)
    c2 = lambda x: x * (x - 1) / 2.0  # noqa: E731
    s = c2(ct).sum()
    sa, sb = c2(ct.sum(1)).sum(), c2(ct.sum(0)).sum()
    e = sa * sb / c2(n)
    mx = 0.5 * (sa + sb)
    return float((s - e) / (mx - e)) if mx != e else 1.0


# ---------------------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------------------
def sample_rates(ds, ss, cols, n_exact, nt):
    """Rates over the random candidate sample (identifiable / informative ones only)."""
    if ss is None:
        a = core().annotate_columns(ds.bits, np.ascontiguousarray(cols), False, nt)
        g2, lp = np.asarray(a["g2"], float), np.asarray(a["log10_p"], float)
        unid = np.asarray(a["unidentifiable"]).astype(bool)
        ninf = None
        ce = np.ascontiguousarray(cols[:n_exact])
        lpe = np.asarray(core().annotate_columns(ds.bits, ce, True, nt)["log10_p_exact"])
    else:
        a = ss.annotate(cols, exact=False, n_threads=nt)
        g2, lp = np.asarray(a["g2_common"], float), np.asarray(a["log10_p_common"], float)
        ninf = np.asarray(a["n_informative"])
        unid = ninf == 0
        lpe = np.asarray(ss.annotate(cols[:n_exact], exact=True, n_threads=nt)["log10_p_exact"])
    keep = ~unid
    ke = keep[:n_exact]
    out = dict(n_sample=int(cols.shape[0]), sample_testable_fraction=float(keep.mean()),
               n_sample_exact=int(min(n_exact, cols.shape[0])))
    if ninf is not None:
        out["sample_mean_n_informative"] = float(ninf.mean())
        out["sample_n_informative_hist"] = np.bincount(ninf).tolist()
    if keep.any():
        g = g2[keep]
        out["sample_lambda_gc"] = float(np.median(g) / cal.CHI2_1_MEDIAN)
        out["sample_lambda_q95"] = float(np.quantile(g, 0.95) / stats.chi2.ppf(0.95, 1))
        for al, key in zip(ALPHAS, AK):
            out[f"rej_asym_{key}"] = float(np.mean(lp[keep] <= math.log10(al)))
            out[f"rej_exact_{key}"] = (float(np.mean(lpe[ke] <= math.log10(al)))
                                       if ke.any() else None)
    return out


def scan_arm(ds, topo, ss_labels, mss, args, *, histogram, top_k):
    kw = {} if ss_labels is None else dict(strata=ss_labels, min_stratum_size=mss)
    t0 = time.time()
    res = hgsse.scan(ds, topo, top_k=top_k, histogram=histogram,
                     max_log10_p_bonf=LOG05, exact_p=True, n_threads=args.threads,
                     device="cpu", **kw)
    rec = dict(seconds=round(time.time() - t0, 2), engine_seconds=round(res.seconds, 2),
               n_evaluated=int(res.n_evaluated), n_unidentifiable=int(res.n_unidentifiable),
               n_testable=int(res.n_testable),
               testable_fraction=res.n_testable / res.n_evaluated if res.n_evaluated else None,
               truncated=bool(res.truncated))
    if histogram:
        rec.update(lambda_gc=res.lambda_gc, lambda_gc_censored=res.lambda_gc_censored,
                   lambda_q95=res.lambda_q95, lambda_q95_censored=res.lambda_q95_censored,
                   lambda_source="scan histogram")
    h = res.hits
    n = len(h)
    rec["n_retained"] = n
    if n:
        sa = np.asarray(h["log10_p_bonf"]) <= LOG05
        se = np.asarray(h["log10_p_exact_bonf"]) <= LOG05
        st = np.asarray(h["log10_p_exact_testable_bonf"]) <= LOG05
        rec.update(n_bonferroni_asym=int(sa.sum()), n_bonferroni_exact=int(se.sum()),
                   n_bonferroni_exact_testable=int(st.sum()))
        if sa.any():
            c = hgsse_clump(np.asarray(h.loci)[sa], CLUMP_D)
            rec["n_bonferroni_index"] = int(c.n_index)
        else:
            rec["n_bonferroni_index"] = 0
        if se.any():
            rec["n_bonferroni_exact_index"] = int(hgsse_clump(np.asarray(h.loci)[se],
                                                              CLUMP_D).n_index)
        else:
            rec["n_bonferroni_exact_index"] = 0
        if ss_labels is not None:
            rec["hits_mean_n_informative"] = float(np.mean(h["n_informative"]))
            top = int(np.argmax(np.asarray(h.score)))
            rec["top_hit"] = dict(loci=[int(x) for x in h.loci[top]],
                                  g2_common=float(h["g2_common"][top]),
                                  g2_pooled=float(h["g2_pooled"][top]),
                                  g2_het=float(h["g2_het"][top]),
                                  n_informative=int(h["n_informative"][top]),
                                  log10_p_bonf=float(h["log10_p_bonf"][top]))
        else:
            top = 0
            rec["top_hit"] = dict(loci=[int(x) for x in h.loci[0]], g2=float(h["g2"][0]),
                                  log10_p_bonf=float(h["log10_p_bonf"][0]))
    else:
        rec.update(n_bonferroni_asym=0, n_bonferroni_exact=0, n_bonferroni_exact_testable=0,
                   n_bonferroni_index=0, n_bonferroni_exact_index=0)
    return rec, res


def run_subset(subset, data, lab, masks, mage_super, cross, win, args, log, records):
    mask = masks[subset]
    X = data["H"][mask]
    ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=0.0)
    if ds.L != X.shape[1] or ds.n_valid_cols != X.shape[1]:
        raise RuntimeError(f"{subset}: columns dropped ({ds.n_valid_cols} of {X.shape[1]})")
    f = X.mean(0)
    maf_min = float(np.min(np.minimum(f, 1 - f)))
    # near-duplicate haplotypes: offspring carry copies of parental haplotypes (trios)
    dup_all = cal._dup_fraction(ds)  # exact over all columns (M7.4b signature)
    labs = build_labelings(subset, X, lab, mask, mage_super, args.seed, log)
    pca_info = labs.pop("_pca", None)
    names = [n for n in labelings_for(subset, args.quick) if n in labs]
    meta = dict(subset=subset, M=int(ds.M), L=int(ds.L), maf_min=maf_min,
                n_individuals=int(ds.M // 2),
                n_offspring_individuals=int((~lab["founder"][mask]).sum() // 2),
                duplicate_haplotype_fraction=dup_all,
                labelings={n: labs[n][1] for n in names})
    if pca_info is not None:
        meta["pca"] = pca_info[1]
    built = {}
    for n in names:
        if labs[n][0] is not None:
            built[n] = hst.SampleStrata.from_labels(labs[n][0], ds.bits,
                                                    min_stratum_size=args.min_stratum_size,
                                                    n_threads=args.threads)
            meta["labelings"][n] = dict(meta["labelings"][n], **built[n].describe())
    for design, entries in (("cross_chr", cross), ("window", win)):
        for ci, (k, tdesc, mk) in enumerate(entries):
            topo = mk()
            if design == "window" and subset in ("POOLED_MAGE",) and k != 3:
                continue
            _, cols, kind = cal.sample_candidates(topo, ds.L, ds.c, ds.col_valid,
                                                  args.n_sample,
                                                  seed=[args.seed, ci, 7 if design == "window"
                                                        else 3])
            for n in names:
                if design == "cross_chr" and k == 5 and n not in ("none", "super"):
                    continue
                if design == "window" and n not in ("none", "super", "pop", "km5"):
                    continue
                ss = built.get(n)
                histogram = design == "window" or k <= args.hist_max_k
                top_k = args.top_k
                rec = dict(subset=subset, labeling=n, design=design, k=int(k),
                           topology=tdesc, M=int(ds.M), L=int(ds.L),
                           n_strata=1 if ss is None else int(ss.n_strata),
                           n_counted_strata=1 if ss is None else int(ss.n_counted))
                r, _res = scan_arm(ds, topo, None if ss is None else ss.codes,
                                   args.min_stratum_size, args, histogram=histogram,
                                   top_k=top_k)
                rec.update(r)
                rec.update(sample_rates(ds, ss, cols, args.n_exact, args.threads))
                rec["sample_kind"] = kind
                if "lambda_gc" not in rec:
                    rec.update(lambda_gc=rec.get("sample_lambda_gc"),
                               lambda_q95=rec.get("sample_lambda_q95"),
                               lambda_gc_censored=False, lambda_q95_censored=False,
                               lambda_source="random candidate sample")
                records.append(rec)
                log(f"{subset:11s} {n:6s} {design:9s} k={k} n={rec['n_evaluated']:>13,} "
                    f"test={rec['testable_fraction']:.3f} lgc={rec['lambda_gc']:.3f} "
                    f"l95={rec['lambda_q95']:.3f}{'*' if rec['lambda_source'] != 'scan histogram' else ''} "
                    f"rej5={rec.get('rej_asym_05', float('nan')):.4f}/"
                    f"{rec.get('rej_exact_05') if rec.get('rej_exact_05') is not None else float('nan'):.4f} "
                    f"bonf a/e={rec['n_bonferroni_asym']}{'+' if rec['truncated'] else ''}/"
                    f"{rec['n_bonferroni_exact']} idx={rec['n_bonferroni_index']} "
                    f"{rec['seconds']:.1f}s")
    return meta, ds, built, labs


def reproduce_adhoc(data, masks, mage_super, n_per_chr, args, log):
    """Plan §16.1 ad hoc numbers: POOLED (MAGE-labelled 1,372 individuals) cross-chromosome
    Bonferroni counts without / with super-population strata at k = 2, 3, and the k = 3,
    W = 30 window counts; uncapped (top_k up to --repro-top-k)."""
    mask = masks["POOLED_MAGE"]
    X = data["H"][mask]
    ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=0.0)
    g = n_per_chr
    S, W = hgsse.Topology.split, hgsse.Topology.window
    cfg = [("cross_chr", 2, "split(1+1)", S((1, 1), inner_w=1, gap_min=g)),
           ("cross_chr", 3, "split(1+2,inner_w=10)", S((1, 2), inner_w=10, gap_min=g)),
           # the ad hoc k = 3 numbers used human_ld's block-permutation topology (inner_w=4)
           ("cross_chr", 3, "split(1+2,inner_w=4)", S((1, 2), inner_w=4, gap_min=g)),
           ("window", 3, "window(k=3,W=30)", W(3, 30))]
    if args.quick:
        cfg = [("cross_chr", 2, "split(1+1)", S((1, 1), inner_w=1, gap_min=g)),
               ("window", 3, "window(k=3,W=20)", W(3, 20))]
    out = []
    for design, k, tdesc, topo in cfg:
        for n, labels in (("none", None), ("super", mage_super[mask])):
            kw = {} if labels is None else dict(strata=labels)
            t0 = time.time()
            res = hgsse.scan(ds, topo, top_k=args.repro_top_k, histogram=True,
                             max_log10_p_bonf=LOG05, exact_p=False, n_threads=args.threads,
                             device="cpu", **kw)
            nb = int(np.sum(np.asarray(res.hits["log10_p_bonf"]) <= LOG05))
            rec = dict(design=design, k=k, topology=tdesc, labeling=n, M=int(ds.M),
                       n_evaluated=int(res.n_evaluated), n_bonferroni_asym=nb,
                       truncated=bool(res.truncated), lambda_gc=res.lambda_gc,
                       lambda_gc_censored=res.lambda_gc_censored, lambda_q95=res.lambda_q95,
                       lambda_q95_censored=res.lambda_q95_censored,
                       seconds=round(time.time() - t0, 1))
            out.append(rec)
            log(f"[repro] POOLED_MAGE {design} k={k} {n}: bonf={nb:,}"
                f"{'+' if rec['truncated'] else ''} lgc={rec['lambda_gc']:.3f} "
                f"l95={rec['lambda_q95']:.3f} {rec['seconds']}s")
    return out


def real_structure_report(ds, built, cross, args, log):
    ks = [k for k, _, _ in cross if k <= 4]
    topo = {k: mk() for k, _, mk in cross if k <= 4}
    strata = {n: built[n] for n in ("super", "pop", "km5") if n in built}
    t0 = time.time()
    rep = cal.structure_report(ds, topo, ks=ks, strata=strata, scan=False,
                               n_candidates=args.n_report, n_twin_targets=args.n_twin_targets,
                               seed=args.seed, n_threads=args.threads,
                               min_stratum_size=args.min_stratum_size)
    log(f"structure_report (ALL) in {time.time() - t0:.1f} s")
    log(rep.summary())
    return rep


def synthetic_structure_report(args, log):
    from hgsse import synth
    X, bg = synth.binary_mixture(3000, 600, K=3, fst=0.1, seed=args.seed)
    ds = hgsse.Dataset.from_numpy(X)
    pcs = hst.strata_from_pcs(ds, n_pcs=2, method="kmeans", n_clusters=3, seed=args.seed)
    rep = cal.structure_report(ds, ks=(2, 3, 4),
                               strata={"true": bg.extra["labels"], "pc_km3": pcs,
                                       "pc_bins2": hst.strata_from_pcs(ds, 1, n_bins=2)},
                               n_candidates=args.n_report, n_twin_targets=1000,
                               seed=args.seed, n_threads=args.threads)
    log("structure_report (synthetic 3-population mixture, Fst 0.1)")
    log(rep.summary())
    return rep


def gradient_two_stage(args, log):
    """Synthetic continuous gradient: coarse PC strata vs two-stage logistic rescoring."""
    from hgsse import synth
    from hgsse.rescore import RescoreBatch, logistic_kway
    out = []
    X, bg = synth.binary_gradient(4000, 300, fst=0.3, seed=args.seed)
    ds = hgsse.Dataset.from_numpy(X)
    pca = hst.principal_components(ds, 4, seed=args.seed)
    corr = float(abs(np.corrcoef(pca.scores[:, 0], bg.extra["ancestry"])[0, 1]))
    S = hgsse.Topology.split
    for k, topo in ((2, S((1, 1), inner_w=1, gap_min=1)),
                    (3, S((1, 1, 1), inner_w=1, gap_min=1, gap_max=20))):
        _, cols, _ = cal.sample_candidates(topo, ds.L, 1, ds.col_valid, 5000, seed=args.seed)
        uniq, inv = np.unique(cols, return_inverse=True)
        batch = RescoreBatch(cols, cols, np.arange(cols.shape[0]), None,
                             hst.unpack_columns(ds, uniq), inv.reshape(cols.shape), None, None)
        for name, lab in (("none", None), ("pc1_2bins", 2), ("pc1_4bins", 4),
                          ("pc1_8bins", 8)):
            kw = {} if lab is None else dict(strata=hst.strata_from_pcs(ds, 1, n_bins=lab,
                                                                         pca=pca))
            res = hgsse.scan(ds, topo, top_k=5000, histogram=True, max_log10_p_bonf=0.0,
                             exact_p=False, n_threads=args.threads, **kw)
            h = res.hits
            rec = dict(k=k, treatment=f"strata {name}" if lab else "none",
                       n_evaluated=int(res.n_evaluated), lambda_gc=res.lambda_gc,
                       lambda_q95=res.lambda_q95,
                       n_bonferroni=int(np.sum(np.asarray(h["log10_p_bonf"]) <= LOG05)),
                       truncated=bool(res.truncated))
            if lab:
                a = hst.SampleStrata.from_labels(kw["strata"], ds.bits).annotate(cols, exact=False)
                rec["random_rej_05"] = float(np.mean(a["log10_p_common"] <= LOG05))
                rec["random_lambda_q95"] = float(np.quantile(a["g2_common"], .95) / 3.841459)
            else:
                a = core().annotate_columns(ds.bits, np.ascontiguousarray(cols), False, 0)
                rec["random_rej_05"] = float(np.mean(a["log10_p"] <= LOG05))
                rec["random_lambda_q95"] = float(np.quantile(a["g2"], .95) / 3.841459)
            out.append(rec)
            if lab is None:   # two-stage: survivors with p_bonf <= 1, rescored with PC1
                for deg in (1, 2):
                    fn = logistic_kway(pca.scores[:, :1], degree=deg)
                    t0 = time.time()
                    add = res.rescore(fn, name="lr")
                    sec = time.time() - t0
                    o = fn(batch)
                    out.append(dict(k=k, treatment=f"two-stage logistic (PC1, degree {deg})",
                                    n_rescored=len(h), rescore_seconds=round(sec, 2),
                                    n_bonferroni=int(np.nansum(add["lr_log10_p_bonf"] <= LOG05)),
                                    random_rej_05=float(np.mean(o["log10_p"] <= LOG05)),
                                    random_lambda_q95=float(np.quantile(o["g2"], .95) / 3.841459),
                                    random_converged=float(np.mean(o["converged"]))))
    for r in out:
        log(f"[gradient] k={r['k']} {r['treatment']:40s} bonf={r['n_bonferroni']} "
            f"random rej5={r['random_rej_05']:.4f} λq95={r['random_lambda_q95']:.3f}")
    return dict(M=4000, L=300, fst=0.3, pc1_ancestry_abs_corr=corr, rows=out)


# ---------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", choices=("cpu",), default="cpu")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--n-per-chr", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--repro-top-k", type=int, default=None)
    ap.add_argument("--n-sample", type=int, default=None)
    ap.add_argument("--n-exact", type=int, default=None)
    ap.add_argument("--n-report", type=int, default=None)
    ap.add_argument("--n-twin-targets", type=int, default=None)
    ap.add_argument("--hist-max-k", type=int, default=3,
                    help="cross-chr orders up to this get a histogram scan (higher: sample λ)")
    ap.add_argument("--min-stratum-size", type=int, default=20)
    ap.add_argument("--subsets", default=None, help="comma list (default: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--md-only", action="store_true",
                    help="rewrite the .md from the existing .json (no scans)")
    ap.add_argument("--only-repro", action="store_true",
                    help="recompute only the §16.1 reproduction section of the existing .json")
    args = ap.parse_args(argv)
    q = args.quick
    args.n_per_chr = args.n_per_chr or (1500 if q else 5000)
    args.top_k = args.top_k or (3000 if q else 20000)
    args.repro_top_k = args.repro_top_k or (200000 if q else 2000000)
    args.n_sample = args.n_sample or (20000 if q else 100000)
    args.n_exact = args.n_exact or (5000 if q else 20000)
    args.n_report = args.n_report or (5000 if q else 20000)
    args.n_twin_targets = args.n_twin_targets or (500 if q else 2000)
    stem = args.out or os.path.join(RESULTS, "human_strata" + (".quick" if q else ""))
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    warnings.simplefilter("ignore", cal.TwinSelectionWarning)
    if args.md_only or args.only_repro:
        with open(stem + ".json") as f:
            prev = json.load(f)
        if args.only_repro:
            data = human_ld.load_slice(args.n_per_chr, False, print)
            sup, pop, fnd = read_pedigree(list(data["samples"]))
            masks = subset_masks(dict(super=sup, pop=pop, founder=fnd), data["hap_super"])
            t0 = time.time()
            prev["reproduction"] = reproduce_adhoc(data, masks, data["hap_super"],
                                                   args.n_per_chr, args, print)
            prev["meta"]["repro_seconds"] = round(time.time() - t0, 1)
            prev["meta"]["repro_rerun_argv"] = sys.argv[1:]
            with open(stem + ".json", "w") as f:
                json.dump(cal._clean_json(prev), f, indent=1)
        write_md(prev, stem + ".md")
        return

    def log(msg):
        print(msg, flush=True)

    T0 = time.time()
    data = human_ld.load_slice(args.n_per_chr, args.rebuild_cache, log)
    sup, pop, fnd = read_pedigree(list(data["samples"]))
    lab = dict(super=sup, pop=pop, founder=fnd)
    mage_super = data["hap_super"]
    masks = subset_masks(lab, mage_super)
    order = (["EUR", "AFR", "POOLED_MAGE", "ALL", "FOUNDERS"] if q else
             ["EUR", "AFR", "EUR_F", "AFR_F", "POOLED_MAGE", "ALL", "FOUNDERS"])
    if args.subsets:
        order = [s for s in args.subsets.split(",") if s in masks]
    log(f"slice: {data['H'].shape[0]} haplotypes x {data['H'].shape[1]} SNPs; "
        + ", ".join(f"{s}={int(masks[s].sum())}" for s in order))
    cross, win = designs(args.n_per_chr, q)
    records, subset_meta = [], {}
    report_all = None
    for s in order:
        t0 = time.time()
        m, ds, built, labs = run_subset(s, data, lab, masks, mage_super, cross, win, args, log,
                                        records)
        m["seconds"] = round(time.time() - t0, 1)
        subset_meta[s] = m
        if s == "ALL":
            report_all = real_structure_report(ds, built, cross, args, log)
    t0 = time.time()
    repro = reproduce_adhoc(data, masks, mage_super, args.n_per_chr, args, log)
    repro_seconds = round(time.time() - t0, 1)
    syn = synthetic_structure_report(args, log)
    grad = gradient_two_stage(args, log)
    meta = dict(regime="human_strata", script="validation/human_strata.py",
                argv=sys.argv[1:], quick=q, device="cpu", threads=args.threads,
                seed=args.seed, n_per_chr=args.n_per_chr, top_k=args.top_k,
                repro_top_k=args.repro_top_k, n_sample=args.n_sample, n_exact=args.n_exact,
                hist_max_k=args.hist_max_k, min_stratum_size=args.min_stratum_size,
                clump_distance_loci=CLUMP_D, subsets=subset_meta,
                provenance=human_ld.provenance(), repro_seconds=repro_seconds,
                total_seconds=round(time.time() - T0, 1),
                notes=[
                    "lambda_source 'scan histogram': exact over all evaluated candidates; "
                    "'random candidate sample': n_sample uniformly drawn candidates (used "
                    "for cross-chr k > hist_max_k, where a stratified histogram scan is slow).",
                    "Bonferroni counts at 0.05 over n_evaluated (exact_testable: over "
                    "n_testable), counted among hits retained by max_log10_p_bonf, capped at "
                    "top_k (truncated = lower bound); index = greedy clumps at 5 loci.",
                    "rej_* rates are over identifiable (unstratified) / informative "
                    "(stratified) sampled candidates; exact rates over the first n_exact.",
                    "Stratified statistics are the common-effect g2_common (1 df).",
                ])
    out = dict(meta=meta, records=records, reproduction=repro,
               structure_report_real=None if report_all is None else report_all.to_dict(),
               structure_report_real_text=None if report_all is None else report_all.summary(),
               structure_report_synthetic=syn.to_dict(),
               structure_report_synthetic_text=syn.summary(), gradient_two_stage=grad)
    with open(stem + ".json", "w") as f:
        json.dump(cal._clean_json(out), f, indent=1)
    write_md(cal._clean_json(out), stem + ".md")
    log(f"wrote {stem}.json and {stem}.md in {time.time() - T0:.1f} s")


# ---------------------------------------------------------------------------------------
# Write-up
# ---------------------------------------------------------------------------------------
def _f(x, nd=2):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    return f"{x:.{nd}f}"


def _pct(x, nd=1):
    return "n/a" if x is None else f"{100 * x:.{nd}f}%"


def _lam(r, key):
    v = r.get(key)
    star = "" if r.get("lambda_source") == "scan histogram" else "*"
    return ("≥" if r.get(key + "_censored") else "") + _f(v, 2) + star


def _cnt(r, key):
    v = r.get(key)
    if v is None:
        return "n/a"
    return ("≥" if r.get("truncated") and key == "n_bonferroni_asym" else "") + f"{v:,}"


def write_md(out, path):
    meta, recs = out["meta"], out["records"]
    L = []
    w = L.append

    def R(sub, lab, design, k):
        for r in recs:
            if (r["subset"], r["labeling"], r["design"], r["k"]) == (sub, lab, design, k):
                return r
        return None

    subs = [s for s in ("EUR", "AFR", "EUR_F", "AFR_F", "POOLED_MAGE", "ALL", "FOUNDERS")
            if s in meta["subsets"]]
    ks = sorted({r["k"] for r in recs if r["design"] == "cross_chr"})
    w("# Real-data validation: sample strata on 1000 Genomes (M6b gates)\n")
    w(f"Generated by `validation/human_strata.py` ({'quick' if meta['quick'] else 'full'} run, "
      f"CPU, {meta['threads']} threads, seed {meta['seed']}, {meta['total_seconds']:.0f} s). "
      f"Every number below is read from `{os.path.basename(path)[:-3]}.json`.\n")
    w("## Data and arms\n")
    w(f"- Same SNP slice as `human_ld.py`: L = {2 * meta['n_per_chr']:,} biallelic SNVs "
      "(chr21 then chr22), haplotypes as binary samples (bit 1 = ALT).")
    w("- Labels: the 1000 Genomes pedigree file (all 3,202 individuals: super-population, "
      "26 populations, founder = both parent IDs 0). `POOLED_MAGE` uses the 1,372 "
      "individuals labelled in the MAGE PC file (the `POOLED` subset of human_ld) and its "
      "super-population labels.")
    w("- Subsets (haplotypes / minimum MAF on the slice): " + ", ".join(
        f"{s} {meta['subsets'][s]['M']:,} / {meta['subsets'][s]['maf_min']:.3f}" for s in subs)
      + ". `_F` and `FOUNDERS` = founders only (no offspring of trios or other relatives).")
    w("- Haplotypes identical to an earlier haplotype on all L SNPs of the slice: " + ", ".join(
        f"{s} {100 * meta['subsets'][s]['duplicate_haplotype_fraction']:.2f}%" for s in subs)
      + " (offspring transmit recombined parental haplotypes, so exact copies over the whole "
        "slice are rare; the relatedness acts through long shared segments, not duplicates).")
    w("- Labelings: `none`; `super` (5); `pop` (26); PC strata from the subset's own PCs "
      "(randomised SVD on 3,000 LD-pruned columns, r² < 0.2): `pc2x2` (PC1, PC2 × 2 "
      "quantile bins), `pc3x3` (PC1–3 × 3 bins, cells < 20 merged), `km5` / `km12` (k-means "
      f"on PC1–4 / PC1–6). `min_stratum_size` = {meta['min_stratum_size']}; statistic "
      "`g2_common` (1 df).")
    w("- Designs: `cross_chr` = split tuples with block 1 on chr21 and block 2 on chr22 (an "
      "exact null within one homogeneous population; violations are structure and "
      "relatedness); `window` = dense within-chromosome windows (not a null).")
    w("- λ marked `*` is from " + f"{meta['n_sample']:,} random candidates (cross-chr k > "
      f"{meta['hist_max_k']}); unmarked from the full scan histogram. Rejection rates are "
      f"over {meta['n_sample']:,} random candidates (exact p over the first "
      f"{meta['n_exact']:,}), informative ones only. Bonferroni counts at 0.05 over "
      f"`n_evaluated` among hits retained by `max_log10_p_bonf` (cap {meta['top_k']:,}; `≥` = "
      f"truncated); `index` = greedy clumps at {meta['clump_distance_loci']} loci.\n")
    for s in subs:
        sm = meta["subsets"][s]
        if "pca" in sm:
            p = sm["pca"]
            w(f"- PCA ({s}): variance explained by PC1–8 "
              + ", ".join(f"{100 * x:.2f}%" for x in p["pca"]["variance_explained"])
              + "; share of each PC's variance between super-populations "
              + ", ".join(f"{x:.2f}" for x in p["r2_super"][:4]) + " (PC1–4), between "
              "the 26 populations " + ", ".join(f"{x:.2f}" for x in p["r2_pop"][:4]) + ".")
            for n in ("pc2x2", "pc3x3", "km5", "km12"):
                d = sm["labelings"].get(n)
                if d:
                    w(f"  - `{n}`: {d.get('n_counted')} counted strata, sizes "
                      f"{min(d['sizes'])}–{max(d['sizes'])}; adjusted Rand vs super "
                      f"{d['ari_super']:.2f}, vs pop {d['ari_pop']:.2f}; between-strata "
                      "share of PC1–3 variance "
                      + ", ".join("n/a" if x is None else f"{x:.2f}"
                                  for x in d['pc_variance_captured'][:3]) + ".")
    w("")
    w("## Cross-chromosome null (chr21 × chr22)\n")
    w("| subset | strata | counted | M | k | n_evaluated | testable | mean n_inf | λ_gc | λ_q95 "
      "| rej 5% asym / exact | rej 1% | rej 0.1% | Bonf asym / exact (index) | s |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in subs:
        for k in ks:
            for n in ("none", "super", "pop", "pc2x2", "pc3x3", "km5", "km12"):
                r = R(s, n, "cross_chr", k)
                if not r:
                    continue
                w(f"| {s} | {n} | {r['n_counted_strata']} | {r['M']:,} | {k} "
                  f"| {r['n_evaluated']:,} | {_pct(r['testable_fraction'])} "
                  f"| {_f(r.get('sample_mean_n_informative'), 2)} "
                  f"| {_lam(r, 'lambda_gc')} | {_lam(r, 'lambda_q95')} "
                  f"| {_pct(r.get('rej_asym_05'), 2)} / {_pct(r.get('rej_exact_05'), 2)} "
                  f"| {_pct(r.get('rej_asym_01'), 2)} | {_pct(r.get('rej_asym_001'), 3)} "
                  f"| {_cnt(r, 'n_bonferroni_asym')} / {_cnt(r, 'n_bonferroni_exact')} "
                  f"({r['n_bonferroni_index']:,}) | {r['seconds']:.0f} |")
    w("")
    w("## Dense windows (not a null: haplotype structure)\n")
    w("| subset | strata | k | topology | n_evaluated | testable | λ_gc | λ_q95 | rej 5% asym "
      "| Bonf asym / exact (index) |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for s in subs:
        for r in recs:
            if r["subset"] == s and r["design"] == "window":
                w(f"| {s} | {r['labeling']} | {r['k']} | {r['topology']} | {r['n_evaluated']:,} "
                  f"| {_pct(r['testable_fraction'])} | {_lam(r, 'lambda_gc')} "
                  f"| {_lam(r, 'lambda_q95')} | {_pct(r.get('rej_asym_05'), 2)} "
                  f"| {_cnt(r, 'n_bonferroni_asym')} / {_cnt(r, 'n_bonferroni_exact')} "
                  f"({r['n_bonferroni_index']:,}) |")
    w("")
    w("## Reproduction of the plan §16.1 ad hoc numbers (POOLED_MAGE, uncapped)\n")
    w("Plan §16.1 quotes: cross-chromosome Bonferroni hits 1,273,192 → 0 (k = 2) and "
      "459,991 → 0 (k = 3) with super-population strata, stratified λ_gc 1.03 and 1.36; "
      "window k = 3, W = 30: 319,137 → 200,292.\n")
    w("The k = 2 and window numbers come from the same topologies as human_ld's main "
      "scans; the ad hoc k = 3 numbers came from human_ld's block-permutation topology "
      "`split(1+2, inner_w=4)`, which is reported next to the main `inner_w=10` design.\n")
    w("| design | k | topology | strata | M | n_evaluated | Bonferroni (asym) | λ_gc | λ_q95 | s |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for r in out["reproduction"]:
        w(f"| {r['design']} | {r['k']} | {r['topology']} | {r['labeling']} | {r['M']:,} "
          f"| {r['n_evaluated']:,} | {('≥' if r['truncated'] else '')}{r['n_bonferroni_asym']:,} "
          f"| {('≥' if r['lambda_gc_censored'] else '')}{_f(r['lambda_gc'], 3)} "
          f"| {('≥' if r['lambda_q95_censored'] else '')}{_f(r['lambda_q95'], 3)} "
          f"| {r['seconds']:.0f} |")
    w("")
    if out.get("structure_report_real_text"):
        w("## `structure_report` on real data (ALL, cross-chromosome designs, sample-based)\n")
        w("```")
        w(out["structure_report_real_text"])
        w("```\n")
    w("## `structure_report` on a synthetic 3-population mixture (M = 3,000, Fst 0.1)\n")
    w("```")
    w(out["structure_report_synthetic_text"])
    w("```\n")
    g = out["gradient_two_stage"]
    w("## Two-stage hook on a continuous gradient (synthetic)\n")
    w(f"`synth.binary_gradient` (M = {g['M']:,}, L = {g['L']}, Fst {g['fst']}; ancestry "
      f"Uniform(0, 1); |corr(PC1, ancestry)| = {g['pc1_ancestry_abs_corr']:.3f}). Survivors "
      "= every candidate with Bonferroni log10 p ≤ 0, rescored by "
      "`hgsse.rescore.logistic_kway(PC1)`; Bonferroni over all candidates. Random-candidate "
      "columns: 5,000 random tuples of the same design, rescored or stratified.\n")
    w("| k | treatment | Bonferroni hits | random rej 5% | random λ_q95 | note |")
    w("|---|---|---|---|---|---|")
    for r in g["rows"]:
        note = (f"{r['n_rescored']:,} survivors in {r['rescore_seconds']:.1f} s"
                if "n_rescored" in r else f"λ_q95 (scan) {_f(r.get('lambda_q95'), 2)}")
        w(f"| {r['k']} | {r['treatment']} | {r['n_bonferroni']:,}"
          f"{'+' if r.get('truncated') else ''} | {_pct(r['random_rej_05'], 2)} "
          f"| {_f(r['random_lambda_q95'], 3)} | {note} |")
    w("")
    w(conclusions(out, R, ks))
    p = meta["provenance"]
    w(f"\n_Provenance: git {p.get('git_head')}, engine tree dirty: "
      f"{p.get('engine_tree_dirty')}; hgsse {p.get('hgsse_version')}._\n")
    with open(path, "w") as f:
        f.write("\n".join(L))


def conclusions(out, R, ks):
    """Plain-language conclusions, every number from the records."""
    L = []
    w = L.append
    recs = out["records"]

    def lq(sub, lab, k, design="cross_chr"):
        r = R(sub, lab, design, k)
        return None if r is None else r.get("lambda_q95")

    def fmt(vals):
        return ", ".join("n/a" if v is None else f"{v:.2f}" for v in vals)

    def bonf(sub, lab, k, design="cross_chr"):
        r = R(sub, lab, design, k)
        if r is None:
            return "n/a"
        return ("≥" if r.get("truncated") else "") + f"{r['n_bonferroni_asym']:,}"

    w("## Conclusions\n")
    refs = [s for s in ("EUR", "AFR", "EUR_F", "AFR_F") if R(s, "none", "cross_chr", ks[0])]
    w("**Reference (single ancestry, cross-chromosome).** λ_q95 at k = "
      + ", ".join(map(str, ks)) + ": " + "; ".join(
          f"{s} {fmt([lq(s, 'none', k) for k in ks])}" for s in refs)
      + ". Bonferroni hits: " + "; ".join(
          f"{s} " + "/".join(bonf(s, 'none', k) for k in ks) for s in refs) + ".\n")
    for s in ("ALL", "FOUNDERS"):
        if not R(s, "none", "cross_chr", ks[0]):
            continue
        labs = [n for n in ("none", "super", "pop", "pc2x2", "pc3x3", "km5", "km12")
                if R(s, n, "cross_chr", ks[0])]
        w(f"**{s}, λ_q95 by order (k = {', '.join(map(str, ks))}) and Bonferroni hits.** "
          + "; ".join(f"`{n}` {fmt([lq(s, n, k) for k in ks])} "
                      f"[{'/'.join(bonf(s, n, k) for k in ks)}]" for n in labs) + ".\n")
    # founders vs all
    if R("ALL", "none", "cross_chr", ks[0]) and R("FOUNDERS", "none", "cross_chr", ks[0]):
        def lg(sub, lab, k):
            r = R(sub, lab, "cross_chr", k)
            return None if r is None else r.get("lambda_gc")
        w("**Founders vs all (relatedness).** λ_gc ALL / FOUNDERS with super-population "
          "strata: " + "; ".join(f"k={k} {fmt([lg('ALL', 'super', k)])} / "
                                 f"{fmt([lg('FOUNDERS', 'super', k)])}" for k in ks)
          + "; λ_q95 " + "; ".join(f"k={k} {fmt([lq('ALL', 'super', k)])} / "
                                   f"{fmt([lq('FOUNDERS', 'super', k)])}" for k in ks)
          + ". With 26-population strata λ_q95 " + "; ".join(
              f"k={k} {fmt([lq('ALL', 'pop', k)])} / {fmt([lq('FOUNDERS', 'pop', k)])}"
              for k in ks) + ".\n")
    win = [r for r in recs if r["design"] == "window" and r["subset"] in ("ALL", "FOUNDERS")]
    if win:
        w("**Within-window haplotype terms.** Bonferroni hits in dense windows, none → super "
          "→ pop: " + "; ".join(
              f"{s} k={k} {bonf(s, 'none', k, 'window')} → {bonf(s, 'super', k, 'window')} → "
              f"{bonf(s, 'pop', k, 'window')}"
              for s in ("ALL", "FOUNDERS") for k in sorted({r['k'] for r in win})
              if R(s, "none", "window", k)) + ". Single ancestry (EUR / AFR, none): " + "; ".join(
              f"k={k} {bonf('EUR', 'none', k, 'window')} / {bonf('AFR', 'none', k, 'window')}"
              for k in sorted({r['k'] for r in win}) if R("EUR", "none", "window", k)) + ".\n")
    w(narrative(out, R, ks))
    return "\n".join(L)


def narrative(out, R, ks):
    """The plain statements of the write-up; every number is read from the records."""
    L = []
    w = L.append
    recs = out["records"]
    subsets = out["meta"]["subsets"]

    def g(sub, lab, k, key, design="cross_chr"):
        r = R(sub, lab, design, k)
        return None if r is None else r.get(key)

    def fv(x, nd=2):
        return "n/a" if x is None else f"{x:.{nd}f}"

    def rng(vals, nd=2):
        v = [x for x in vals if x is not None]
        return "n/a" if not v else (f"{min(v):.{nd}f}" if len(v) == 1 or min(v) == max(v)
                                    else f"{min(v):.{nd}f}–{max(v):.{nd}f}")

    def nb(sub, lab, design="cross_chr", key="n_bonferroni_asym"):
        v = [g(sub, lab, k, key, design) for k in ks]
        v = [x for x in v if x is not None]
        return None if not v else int(sum(v))

    refs = [s for s in ("EUR_F", "AFR_F") if R(s, "none", "cross_chr", ks[0])] or \
        [s for s in ("EUR", "AFR") if R(s, "none", "cross_chr", ks[0])]
    w("### Plain statements\n")
    # 1. where strata fix it
    ref_l = {k: rng([g(s, "none", k, "lambda_q95") for s in refs]) for k in ks}
    fixed = []
    for sub in ("POOLED_MAGE", "FOUNDERS"):
        if R(sub, "super", "cross_chr", ks[0]):
            fixed.append(f"{sub} with super-population strata: λ_q95 "
                         + ", ".join(f"{fv(g(sub, 'super', k, 'lambda_q95'))} (k={k})"
                                     for k in ks if R(sub, 'super', 'cross_chr', k))
                         + f", {nb(sub, 'super')} Bonferroni hits summed over k (without "
                         f"strata ≥ {nb(sub, 'none'):,}: lists capped at top_k per scan)")
    w("1. **Strata fix the pooled-ancestry null at every order.** " + "; ".join(fixed)
      + ". The single-ancestry reference reads λ_q95 "
      + ", ".join(f"{ref_l[k]} (k={k})" for k in ks) + f" ({' / '.join(refs)}). The "
      "inflation of pooled continental samples on unlinked tuples is not a k = 2 problem: "
      "without strata λ_q95 is " + ", ".join(
          f"{fv(g('FOUNDERS', 'none', k, 'lambda_q95'))} (k={k})" for k in ks
          if R('FOUNDERS', 'none', 'cross_chr', k)) + " in FOUNDERS, and super-population "
      "labels remove it at k = " + ", ".join(map(str, ks)) + " alike, as the neutral coalescent "
      "simulation predicted for unlinked tuples.")
    # 2. relatedness
    if R("ALL", "super", "cross_chr", ks[0]) and R("FOUNDERS", "super", "cross_chr", ks[0]):
        w("2. **Strata do not fix relatedness.** ALL (612 offspring included) keeps λ_q95 "
          + ", ".join(f"{fv(g('ALL', 'super', k, 'lambda_q95'))}" for k in ks) + " with "
          "super-population strata and " + ", ".join(
              f"{fv(g('ALL', 'pop', k, 'lambda_q95'))}" for k in ks) + " with 26-population "
          "strata (k = " + ", ".join(map(str, ks)) + "), against " + ", ".join(
              f"{fv(g('FOUNDERS', 'super', k, 'lambda_q95'))}" for k in ks) + " and "
          + ", ".join(f"{fv(g('FOUNDERS', 'pop', k, 'lambda_q95'))}" for k in ks)
          + " for FOUNDERS. The same holds within one ancestry: EUR / AFR with offspring read "
          + ", ".join(f"{fv(g('EUR', 'none', k, 'lambda_q95'))} / "
                      f"{fv(g('AFR', 'none', k, 'lambda_q95'))} (k={k})" for k in ks) +
          ", EUR_F / AFR_F " + ", ".join(f"{fv(g('EUR_F', 'none', k, 'lambda_q95'))} / "
                                         f"{fv(g('AFR_F', 'none', k, 'lambda_q95'))}"
                                         for k in ks) + ". Offspring share long segments with "
          "their parents (identical by descent) though few haplotypes are exact copies over the "
          "whole slice (" + f"{100 * subsets['ALL']['duplicate_haplotype_fraction']:.2f} % in ALL, "
          f"{100 * subsets['FOUNDERS']['duplicate_haplotype_fraction']:.2f} % in FOUNDERS), so "
          "deduplication does not help either. "
          "A family is far below `min_stratum_size`, so this needs founders only (or one "
          "sample per family), not strata. Residual Bonferroni hits in ALL with strata: "
          + ", ".join(f"{n} {nb('ALL', n)}" for n in ("super", "pop", "km5", "km12")
                      if nb("ALL", n) is not None) + "; in FOUNDERS: " + ", ".join(
              f"{n} {nb('FOUNDERS', n)}" for n in ("super", "pop", "km5", "km12")
              if nb("FOUNDERS", n) is not None) + ".")
    # 3. within-continent structure
    if R("FOUNDERS", "pop", "cross_chr", ks[0]):
        w("3. **Within-continent structure and admixture (AMR) are a small residue at "
          "k = 2–3.** FOUNDERS λ_q95 super → pop: " + ", ".join(
              f"{fv(g('FOUNDERS', 'super', k, 'lambda_q95'))} → "
              f"{fv(g('FOUNDERS', 'pop', k, 'lambda_q95'))} (k={k})" for k in ks)
          + ". The 26-population labels help slightly at k = 2 and cost from k = 3 on (most at k ≥ 4), where 26 strata "
          "split the tables: testable fraction " + ", ".join(
              f"{100 * (g('FOUNDERS', 'super', k, 'testable_fraction') or 0):.0f} % → "
              f"{100 * (g('FOUNDERS', 'pop', k, 'testable_fraction') or 0):.0f} % (k={k})"
              for k in ks if g('FOUNDERS', 'pop', k, 'testable_fraction') is not None)
          + ", mean informative strata per sampled candidate " + ", ".join(
              f"{fv(g('FOUNDERS', 'super', k, 'sample_mean_n_informative'), 1)} → "
              f"{fv(g('FOUNDERS', 'pop', k, 'sample_mean_n_informative'), 1)}"
              for k in ks if g('FOUNDERS', 'pop', k, 'sample_mean_n_informative') is not None)
          + ". With many sparse strata the χ²₁ reference of g2_common is anti-conservative "
          "at k ≥ 4 (asymptotic / exact 5 % rate with pop strata: " + ", ".join(
              f"{100 * (g('FOUNDERS', 'pop', k, 'rej_asym_05') or 0):.1f} / "
              f"{100 * (g('FOUNDERS', 'pop', k, 'rej_exact_05') or 0):.1f} % (k={k})"
              for k in ks if k >= 4 and R('FOUNDERS', 'pop', 'cross_chr', k))
          + "); the exact p stays at or below nominal.")
    # 4. windows
    if R("FOUNDERS", "none", "window", 3):
        wk = sorted({r["k"] for r in recs if r["design"] == "window"})
        w("4. **Strata do not remove within-window haplotype terms (LD).** Dense windows, "
          "FOUNDERS, Bonferroni hits (index hits) none → super: " + ", ".join(
              f"k={k} {g('FOUNDERS', 'none', k, 'n_bonferroni_asym', 'window'):,}"
              f"{'+' if g('FOUNDERS', 'none', k, 'truncated', 'window') else ''} "
              f"({g('FOUNDERS', 'none', k, 'n_bonferroni_index', 'window'):,}) → "
              f"{g('FOUNDERS', 'super', k, 'n_bonferroni_asym', 'window'):,}"
              f"{'+' if g('FOUNDERS', 'super', k, 'truncated', 'window') else ''} "
              f"({g('FOUNDERS', 'super', k, 'n_bonferroni_index', 'window'):,})"
              for k in wk if R('FOUNDERS', 'super', 'window', k)) + "; λ_q95 " + ", ".join(
              f"{fv(g('FOUNDERS', 'none', k, 'lambda_q95', 'window'))} → "
              f"{fv(g('FOUNDERS', 'super', k, 'lambda_q95', 'window'))} (k={k})"
              for k in wk if R('FOUNDERS', 'super', 'window', k)) + ". Single-ancestry "
          "founders keep similar counts (EUR_F: " + ", ".join(
              f"k={k} {g('EUR_F', 'none', k, 'n_bonferroni_asym', 'window')}"
              f"{'+' if g('EUR_F', 'none', k, 'truncated', 'window') else ''}"
              for k in wk if R('EUR_F', 'none', 'window', k)) + "). These are haplotype "
          "structure, which strata do not and should not remove (the coalescent null "
          "reproduces them).")
    # 5. PC vs labels
    pcs = [n for n in ("pc2x2", "pc3x3", "km5", "km12") if R("FOUNDERS", n, "cross_chr", ks[0])]
    if pcs:
        lab = subsets["FOUNDERS"]["labelings"]
        w("5. **PC strata vs label strata (FOUNDERS).** λ_q95 by k (" + ", ".join(map(str, ks))
          + "): " + "; ".join(
              f"`{n}` {', '.join(fv(g('FOUNDERS', n, k, 'lambda_q95')) for k in ks)} "
              f"({lab[n].get('n_counted')} strata; adjusted Rand vs super "
              f"{lab[n].get('ari_super', float('nan')):.2f})"
              for n in pcs) + "; labels: super "
          + ", ".join(fv(g('FOUNDERS', 'super', k, 'lambda_q95')) for k in ks) + ", pop "
          + ", ".join(fv(g('FOUNDERS', 'pop', k, 'lambda_q95')) for k in ks) + ". Crossed "
          "quantile bins of two PCs do not separate five continents (adjacent clusters share "
          "bins) and leave most of the inflation; k-means on several PCs recovers the "
          "continental clusters and performs like the labels.")
    # 6. cost
    if R("FOUNDERS", "pop", "cross_chr", ks[0]):
        def sec(lab, k):
            return g("FOUNDERS", lab, k, "seconds")
        w("6. **Compute.** Scan seconds (FOUNDERS, CPU, "
          f"{out['meta']['threads']} threads; k ≤ {out['meta']['hist_max_k']} with "
          "histogram, above top-K only) none / super / pop: " + ", ".join(
              f"k={k} {fv(sec('none', k), 0)} / {fv(sec('super', k), 0)} / "
              f"{fv(sec('pop', k), 0)}" for k in ks if sec('pop', k) is not None) + ".")
    w("")
    w("### Recommendation\n")
    w("- Pooled ancestries: stratify at **every** order (k = 2–5), with super-population "
      "labels where they exist, otherwise k-means clusters on the leading PCs (LD-pruned "
      "columns) with at least as many clusters as there are continental groups. Crossed "
      "quantile bins of one or two PCs are too coarse for discrete continents; use them "
      "for gradients only with several bins, or rescore survivors with PC covariates "
      "(`hgsse.rescore.logistic_kway`).")
    w("- Prefer the coarsest labels that bring λ_q95 to the single-ancestry level: finer "
      "labels (26 populations) gain little at k = 2, cost a little at k = 3 and cost testable candidates and "
      "χ²₁ calibration at k ≥ 4; with many strata read the exact p.")
    w("- Not for relatedness: drop offspring (founders only) or keep one sample per family. "
      "Not for LD: within-window terms are haplotype structure.")
    return "\n".join(L)


if __name__ == "__main__":
    main()
