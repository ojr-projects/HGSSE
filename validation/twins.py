#!/usr/bin/env python
"""M7.6: the matched local background ("k-twins", hgsse.calibrate.twin_background) on real data.

Run from the repository root:

    .venv/bin/python validation/twins.py              # full  -> results/twins.{json,md}
    .venv/bin/python validation/twins.py --quick      # ~1-2 min -> results/twins.quick.*
    .venv/bin/python validation/twins.py --md-only    # re-render the .md from the .json
    .venv/bin/python validation/twins.py --only q1 --search nearest
        # M10 (plan §21.3 gate 2): every twin draw with search="nearest"
        # -> results/twins_nearest.{json,md}; the stored default results are not touched

Answers the six questions of docs/IMPLEMENTATION_PLAN.md §16.9:
  Q1 calibration of the aggregate tests (z_paired, z_perm, z_rank, rank uniformity) on real
     nulls: random pre-specified target sets on 1000 Genomes EUR / AFR founders chr21 x chr22,
     yeast BYxRM cross-chromosome tuples (all segregants, one per true tetrad), HT-SELEX
     background reads; k = 2, 3, 4.
  Q2 twin rescaling vs known failures (pooled ancestries, cleaned protein alignments, yeast with
     siblings): Bonferroni counts on clumped index hits under plain / site-side local null /
     twins / sample strata / strata + twins.
  Q3 local background inside LD: dense within-ancestry windows (founders) and the same analysis
     on a neutral coalescent simulation (validation/coalescent.py's generator).
  Q4 power with real backgrounds: (a) planted weak XORs, n_twins in {1, 2, 4, 8, 16};
     (b) split-half; (c) SELEX motif positions; (d) residue contacts; (e) cross-cohort
     replication 1000 Genomes -> HGDP chr21.
  Q5 tuning on real frequency spectra (shortfall and calibration across the parameters).
  Q6 the selection-bias guard on real scan hits.

Conventions as the other validation scripts: external data are read-only (paths in
docs/VALIDATION_DATA.md), small caches under validation/cache/ (gitignored), fixed seeds,
flat JSON records, every number of the write-up read from the JSON. Loaders are imported from
the sibling scripts that own them (human_ld / human_strata / yeast / selex / msa_phylo /
coalescent), as human_strata.py does; nothing is fetched. CPU by default (--device cuda only
moves the plain scans of Q2/Q3/Q4b to the GPU; strata scans, twins and annotation stay on the
CPU).
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
import os
import subprocess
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
from hgsse import samples as hs  # noqa: E402
from hgsse import synth  # noqa: E402
from hgsse import tuner  # noqa: E402,F401
from hgsse._native import core  # noqa: E402
from hgsse.hits import clump as hgsse_clump  # noqa: E402
from hgsse.strata import SampleStrata  # noqa: E402

import human_ld  # noqa: E402
import human_strata  # noqa: E402

RESULTS = os.path.join(HERE, "results")
CACHE_DIR = os.path.join(HERE, "cache")
LOG05 = math.log10(0.05)
Z05 = float(stats.norm.isf(0.05))
CLUMP_D = 5
PAD = 4100                 # invalid loci between chr21 and chr22 (> 4 x the largest max_shift)
PAD_Y = 500                # yeast: between chromosomes (> max_shift 30 x widen x16, M7.10)
YEAST_THIN = 10
YEAST_MAX_SHIFT = 30
CROSS_BLOCKS = {2: (1, 1), 3: (1, 2), 4: (2, 2)}
INNER_W = 10
DEEP = 64                  # deep pool: draw this many twins, keep the first n identifiable
G1K_CHR21 = os.path.join(human_ld.DATA_DIR, "chr21.phased.vcf.gz")
HGDP_VCF = "/home/oliver/code/weft-repair/scratch/p3a_germline/hgdp_wgs.20190516.full.chr21.vcf.gz"
HGDP_META = "/home/oliver/data/hgsse_val_extras/hgdp_wgs.20190516.metadata.txt"
HGDP_CACHE = os.path.join(CACHE_DIR, "twins_hgdp_chr21_matched.npz")
G1K_ALLELE_CACHE = os.path.join(CACHE_DIR, "twins_g1k_chr21_alleles.npz")


def log(msg):
    print(msg, flush=True)


# =======================================================================================
# Data
# =======================================================================================
def human_data(n_per_chr):
    d = human_ld.load_slice(n_per_chr, False, log)
    sup, pop, fnd = human_strata.read_pedigree(list(d["samples"]))
    d.update(super=sup, pop=pop, founder=fnd, n1=int((d["chrom"] == "chr21").sum()),
             n2=int((d["chrom"] == "chr22").sum()))
    ind = np.repeat(np.arange(len(d["samples"])), 2)
    d["individual"] = ind
    return d


def human_mask(d, name):
    sup, fnd = d["super"], d["founder"]
    return {"EUR_F": (sup == "EUR") & fnd, "AFR_F": (sup == "AFR") & fnd,
            "FOUNDERS": fnd.copy()}[name]


def pad_chr(X, n1, pad=PAD):
    """chr21 | pad constant columns (invalid) | chr22."""
    return np.ascontiguousarray(np.concatenate(
        [X[:, :n1], np.zeros((X.shape[0], pad), np.uint8), X[:, n1:]], axis=1))


def map_padded(loci, n1, pad=PAD):
    loci = np.asarray(loci, np.int64)
    return np.where(loci >= n1, loci + pad, loci)


def dset(X, min_maf=0.01):
    return hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=min_maf,
                                    compact=False)


def sim_data(quick):
    import coalescent
    n, length = (1500, 2.0e6) if quick else (5000, 5.0e6)
    sim = coalescent.build_model("OOA", n, length, 0, log)
    sim["n1"] = int((sim["chrom"] == "chrA").sum())
    sim["cached"] = bool(sim.get("cached"))
    return sim


def yeast_data():
    import yeast
    d = yeast.load(False, log)
    fam, _ = yeast.load_families()
    d["family"] = fam
    return d


def yeast_layout(d, step=YEAST_THIN, pad=PAD_Y):
    """Contiguous chromosomes (every `step`-th marker plus the LD-pruned markers) with `pad`
    invalid loci between chromosomes. Returns X, mol (marker per locus, -1 = pad), segs
    [(start, length)] per chromosome, locus_of_marker (-1 if absent)."""
    X, chrom = d["X"], d["chrom"]
    keep = np.zeros(X.shape[1], bool)
    for c in range(1, 17):
        keep[np.flatnonzero(chrom == c)[::step]] = True
    keep[d["pruned"]] = True
    parts, mol, segs, at = [], [], [], 0
    for c in range(1, 17):
        ic = np.flatnonzero(keep & (chrom == c))
        if parts:
            parts.append(np.zeros((X.shape[0], pad), np.uint8))
            mol.append(np.full(pad, -1))
            at += pad
        parts.append(X[:, ic])
        mol.append(ic)
        segs.append((at, ic.size))
        at += ic.size
    Xl = np.ascontiguousarray(np.concatenate(parts, axis=1))
    mol = np.concatenate(mol)
    lom = np.full(X.shape[1], -1, np.int64)
    lom[mol[mol >= 0]] = np.flatnonzero(mol >= 0)
    return Xl, mol, segs, lom


# =======================================================================================
# Twin helpers
# =======================================================================================
SEARCH = "staged"          # --search: twin_background(search=) for every draw of tb()


def tb(ds, targets, n_twins=8, **kw):
    """twin_background with the selection / plain-array warnings silenced (Q6 tests them
    explicitly)."""
    kw.setdefault("n_permutations", 0)
    if SEARCH != "staged":
        kw.setdefault("search", SEARCH)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cal.TwinSelectionWarning)
        warnings.simplefilter("ignore", cal.TwinTargetsWarning)
        return cal.twin_background(ds, targets, n_twins, **kw)


def first_n(tr, n, alternative="greater"):
    """Aggregate statistics of a deep draw restricted to each target's first n identifiable
    twins in key order (what the library returns for n_twins = n when its replacement pool is
    deep enough; twins are nested in n)."""
    W = tr.twin_score[:, :n]
    G = tr.twin_g2[:, :n]
    nf = np.isfinite(W).sum(axis=1)
    used = tr.target_valid & (nf > 0) & ~tr.target_unidentifiable
    agg = cal._twin_aggregate(tr.target_score, W, used, alternative=alternative,
                              n_permutations=0, seed=0, selected=False)
    pool = G[used]
    pool = pool[np.isfinite(pool)]
    with np.errstate(invalid="ignore"):
        rank = (W < tr.target_score[:, None]).sum(1) + 0.5 * (W == tr.target_score[:, None]).sum(1)
    return dict(aggregate=agg, n_found=nf, used=used, rank=rank,
                lambda_q95=float(np.quantile(pool, .95) / stats.chi2.ppf(.95, 1)) if pool.size else None,
                lambda_median=float(np.median(pool) / cal.CHI2_1_MEDIAN) if pool.size else None,
                n_pool=int(pool.size))


def agg_of(tr, n=None, deep=False):
    """(aggregate dict, n_found, used, rank) for a library result or a deep draw."""
    if deep:
        r = first_n(tr, n)
        return r["aggregate"], r["n_found"], r["used"], r["rank"]
    return tr.aggregate, tr.n_found, tr.used, tr.rank


def zsum(z):
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    n = int(z.size)
    if n < 2:
        return dict(n=n)
    rej = int((z > Z05).sum())
    lo, hi = stats.binom.interval(0.95, n, 0.05)
    m, s = float(z.mean()), float(z.std(ddof=1))
    return dict(n=n, mean=m, sd=s, rej05=rej, rej05_frac=rej / n, binom95=[int(lo), int(hi)],
                gate_mean=abs(m) <= 0.2, gate_sd=0.85 <= s <= 1.15,
                gate_rej=bool(lo <= rej <= hi),
                gate=bool(abs(m) <= 0.2 and 0.85 <= s <= 1.15 and lo <= rej <= hi))


def identifiable(ds, T, strata=None):
    T = np.ascontiguousarray(T, np.int64)
    if strata is not None:
        a = strata.annotate(T, exact=False)
        return np.asarray(a["n_informative"]) > 0
    return np.asarray(core().annotate_columns(ds.bits, T, False, 0)["unidentifiable"]) == 0


def draw_identifiable(ds, gen, n, rng, strata=None, max_rounds=200):
    """n targets from `gen(rng, m)` (columns), valid and identifiable (an ancillary property
    of the table, not its score)."""
    valid = np.asarray(ds.col_valid) != 0
    out, got = [], 0
    for _ in range(max_rounds):
        T = gen(rng, max(4 * n, 64))
        T = T[valid[T].all(axis=1)]
        if T.size:
            T = T[identifiable(ds, T, strata)]
        out.append(T)
        got += T.shape[0]
        if got >= n:
            break
    T = np.concatenate(out)[:n]
    return T


def gen_cross(n1, n2, k, pad=PAD, inner_w=INNER_W):
    b1, b2 = CROSS_BLOCKS[k]

    def blk(rng, size, lo, length, m):
        s = rng.integers(0, length - inner_w, m)
        if size == 1:
            return (s + lo)[:, None]
        return np.stack([s, s + rng.integers(1, inner_w + 1, m)], 1) + lo

    def g(rng, m):
        return np.concatenate([blk(rng, b1, 0, n1, m), blk(rng, b2, n1 + pad, n2, m)], 1)
    return g


def gen_window(L_segments, k, W, c=1, valid=None):
    """Random window(k, W) tuples inside one segment (start, length); channel random among the
    valid ones when c > 1."""
    segs = np.asarray(L_segments, np.int64)

    def g(rng, m):
        si = rng.integers(0, segs.shape[0], m)
        st, ln = segs[si, 0], segs[si, 1]
        s = st + (rng.random(m) * (ln - W)).astype(np.int64)
        offs = np.stack([np.sort(rng.choice(np.arange(1, W + 1), k - 1, replace=False))
                         for _ in range(m)])
        loci = np.concatenate([s[:, None], s[:, None] + offs], 1)
        if c == 1:
            return loci
        ch = rng.integers(0, c, loci.shape)
        return loci * c + ch
    return g


def gen_yeast_cross(segs, k):
    segs = np.asarray(segs, np.int64)

    def g(rng, m):
        out = np.zeros((m, k), np.int64)
        for i in range(m):
            cs = np.sort(rng.choice(segs.shape[0], k, replace=False))
            out[i] = segs[cs, 0] + (rng.random(k) * segs[cs, 1]).astype(np.int64)
        return out
    return g


# =======================================================================================
# Q1: calibration of the aggregate tests on real nulls
# =======================================================================================
def calib(ds, gen, *, n_sets, n_targets, seed, blocks, block_shift, twin_kw=None,
          strata=None, deep=False, n_twins=8):
    rng = np.random.default_rng(seed)
    kw = dict(blocks=blocks, block_shift=block_shift)
    kw.update(twin_kw or {})
    if strata is not None:
        kw["strata"] = strata
    Z = {"z_paired": [], "z_perm": [], "z_rank": []}
    rh = np.zeros(n_twins + 1)
    ties = nrank = 0
    nf, short, nused, lam95, lammed, zero = [], [], [], [], [], []
    t0 = time.time()
    for s in range(n_sets):
        T = draw_identifiable(ds, gen, n_targets, rng, strata)
        if deep:
            tr = tb(ds, T, DEEP, seed=seed * 1000 + s, **kw)
            r = first_n(tr, n_twins)
            a, n_found, used, rank = r["aggregate"], r["n_found"], r["used"], r["rank"]
            lam95.append(r["lambda_q95"])
            lammed.append(r["lambda_median"])
        else:
            tr = tb(ds, T, n_twins, seed=seed * 1000 + s, **kw)
            a, n_found, used, rank = tr.aggregate, tr.n_found, tr.used, tr.rank
            lam95.append(tr.pooled.get("lambda_q95"))
            lammed.append(tr.pooled.get("lambda_median"))
        for key in Z:
            Z[key].append(a.get(key, float("nan")))
        nf.append(float(np.mean(n_found)))
        short.append(float(np.mean(n_found < n_twins)))
        zero.append(float(np.mean(n_found == 0)))
        nused.append(int(used.sum()))
        full = used & (n_found == n_twins)
        r = rank[full]
        ties += int(np.sum(r % 1 != 0))
        nrank += int(r.size)
        rh += np.bincount(np.floor(r).astype(int), minlength=n_twins + 1)[: n_twins + 1]
    out = {key: zsum(v) for key, v in Z.items()}
    out["gate_all"] = bool(all(out[k].get("gate") for k in Z))
    chi = stats.chisquare(rh) if rh.sum() > 0 else None
    out.update(n_sets=n_sets, n_targets=n_targets, n_twins=n_twins, deep_pool=deep,
               mean_twins_found=float(np.mean(nf)), frac_short=float(np.mean(short)),
               frac_no_twin=float(np.mean(zero)), mean_used=float(np.mean(nused)),
               pooled_lambda_q95_median=_med(lam95), pooled_lambda_median_median=_med(lammed),
               rank_hist=rh.astype(int).tolist(), rank_n=nrank,
               rank_tie_frac=ties / nrank if nrank else None,
               rank_chi2_p=float(chi.pvalue) if chi is not None else None,
               rank_top_frac=float(rh[-1] / rh.sum()) if rh.sum() else None,
               rank_top_expected=1.0 / (n_twins + 1),
               z_raw={k: [_r(x) for x in v] for k, v in Z.items()},
               seconds=round(time.time() - t0, 1))
    return out


def _med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


def _r(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def q1(ctx, args):
    recs = []
    q = args.quick
    ns, nt = (100, 100) if q else (args.n_sets, args.n_targets)
    hd = ctx["human"]

    def add(rec, res):
        rec.update(res)
        recs.append(rec)
        zp, zm, zr = res["z_paired"], res["z_perm"], res["z_rank"]
        log(f"[Q1] {rec['regime']:28s} k={rec['k']} {rec.get('variant', ''):10s} "
            f"z_paired {zp.get('mean', float('nan')):+.3f}/{zp.get('sd', float('nan')):.3f}/{zp.get('rej05')} "
            f"z_perm {zm.get('mean', float('nan')):+.3f}/{zm.get('sd', float('nan')):.3f}/{zm.get('rej05')} "
            f"z_rank {zr.get('mean', float('nan')):+.3f}/{zr.get('sd', float('nan')):.3f}/{zr.get('rej05')} "
            f"found {res['mean_twins_found']:.2f} rank p {res['rank_chi2_p'] if res['rank_chi2_p'] is None else round(res['rank_chi2_p'], 3)} "
            f"{res['seconds']}s")

    # --- human founders, chr21 x chr22 (independent block shifts)
    subsets = ["EUR_F"] if q else ["EUR_F", "AFR_F"]
    ks = [3] if q else [2, 3, 4]
    for sub in subsets:
        X = hd["H"][human_mask(hd, sub)]
        ds = dset(pad_chr(X, hd["n1"]))
        for k in ks:
            g = gen_cross(hd["n1"], hd["n2"], k)
            variants = [("default", False, None)]
            if not q and k == 4:
                variants += [("deep pool", True, None)]
                if sub == "EUR_F":
                    # M7.10 Task 1: the pre-M7.10 widen='auto' levels (MAF tolerance x2, x4)
                    variants += [("widen=True", False, dict(widen=True))]
            for variant, deep, tkw in variants:
                rec = dict(regime=f"human_{sub}_cross", data=f"1000G {sub} chr21 x chr22",
                           M=int(ds.M), k=k, blocks=list(CROSS_BLOCKS[k]),
                           block_shift="independent", gated=variant != "widen=True",
                           variant=variant)
                add(rec, calib(ds, g, n_sets=ns, n_targets=nt, seed=11 + k, blocks=CROSS_BLOCKS[k],
                               block_shift="independent", deep=deep, twin_kw=tkw))
    # pooled founders: structure, with and without strata (extra rows, not gated: exchangeable
    # but not a homogeneous null)
    if not q:
        X = hd["H"][human_mask(hd, "FOUNDERS")]
        ds = dset(pad_chr(X, hd["n1"]))
        lab = hd["super"][human_mask(hd, "FOUNDERS")]
        ss = SampleStrata.from_labels(lab, ds.bits, n_threads=args.threads)
        for k in (2, 3):
            g = gen_cross(hd["n1"], hd["n2"], k)
            for name, st in (("none", None), ("super", ss)):
                rec = dict(regime="human_FOUNDERS_cross", data="1000G all founders (5 super-populations)",
                           M=int(ds.M), k=k, blocks=list(CROSS_BLOCKS[k]), block_shift="independent",
                           strata=name, gated=False, variant=f"strata={name}")
                add(rec, calib(ds, g, n_sets=ns // 2, n_targets=nt, seed=31 + k,
                               blocks=CROSS_BLOCKS[k], block_shift="independent", strata=st))
        # random window targets inside LD (not a null for the statistic, but target and twins
        # are exchangeable): EUR founders and the neutral coalescent
        X = hd["H"][human_mask(hd, "EUR_F")]
        ds = dset(pad_chr(X, hd["n1"]))
        segs = [(0, hd["n1"]), (hd["n1"] + PAD, hd["n2"])]
        rec = dict(regime="human_EUR_F_window", data="1000G EUR founders, dense windows", M=int(ds.M),
                   k=3, blocks=[3], block_shift="joint", gated=False, variant="window W=30")
        add(rec, calib(ds, gen_window(segs, 3, 30), n_sets=ns // 2, n_targets=nt, seed=41,
                       blocks=(3,), block_shift="joint"))
        sim = ctx["sim"]
        Xs = sim["H"][sim["hap_pop"] == "EUR"]
        dss = dset(pad_chr(Xs, sim["n1"]))
        segs = [(0, sim["n1"]), (sim["n1"] + PAD, Xs.shape[1] - sim["n1"])]
        rec = dict(regime="sim_OOA_EUR_window", data="coalescent OOA_EUR, dense windows",
                   M=int(dss.M), k=3, blocks=[3], block_shift="joint", gated=False,
                   variant="window W=30")
        add(rec, calib(dss, gen_window(segs, 3, 30), n_sets=ns // 2, n_targets=nt, seed=42,
                       blocks=(3,), block_shift="joint"))

    # --- yeast: all segregants and one per true tetrad (cross-chromosome tuples)
    yd = ctx["yeast"]
    Xl, mol, segs, lom = ctx["yeast_layout"]
    one = np.zeros(Xl.shape[0], bool)
    one[hs.one_per_group(yd["family"], seed=args.seed)] = True
    yk = [2] if q else [2, 3, 4]
    for sub, m in (("all", np.ones(Xl.shape[0], bool)), ("one_per_tetrad", one)):
        if q and sub != "all":
            continue
        ds = dset(Xl[m], min_maf=0.05)
        for k in yk:
            rec = dict(regime=f"yeast_{sub}_cross", data=f"yeast BYxRM {sub}, k chromosomes",
                       M=int(ds.M), k=k, blocks=[1] * k, block_shift="independent", gated=True,
                       variant="default", max_shift=YEAST_MAX_SHIFT)
            add(rec, calib(ds, gen_yeast_cross(segs, k), n_sets=ns, n_targets=nt, seed=51 + k,
                           blocks=(1,) * k, block_shift="independent",
                           twin_kw=dict(max_shift=YEAST_MAX_SHIFT)))

    # --- SELEX background reads (onehot; window targets, joint shifts; targets cover every
    # position, so exclude_targets must be False)
    for tf in (["BARHL2_TCCAGT40NGAC_AI"] if q else ctx["selex_tfs"]):
        bg = ctx["selex"][tf]["bg_sub"]
        ds = hgsse.Dataset.from_numpy(bg, alphabet="DNA", reduction="onehot", missing="major",
                                      min_maf=0.05, compact=False)
        for k in ([2] if q else [2, 3, 4]):
            g = gen_window([(0, ds.L)], k, 6, c=ds.c)
            rec = dict(regime=f"selex_bg_{tf.split('_')[0]}", data=f"HT-SELEX {tf} background reads",
                       M=int(ds.M), L=int(ds.L), k=k, blocks=[k], block_shift="joint", gated=True,
                       variant="default", exclude_targets=False, max_shift=int(ds.L))
            add(rec, calib(ds, g, n_sets=ns, n_targets=nt, seed=61 + k, blocks=(k,),
                           block_shift="joint",
                           twin_kw=dict(exclude_targets=False, max_shift=int(ds.L))))
    return recs


# =======================================================================================
# Q2: twin rescaling against known failures (Bonferroni counts on clumped index hits)
# =======================================================================================
def scan_arm(ds, topo, args, labels=None, top_k=None, local_null=True):
    kw = dict(top_k=int(top_k or args.top_k), max_log10_p_bonf=LOG05, exact_p=False,
              n_threads=args.threads, device="cpu" if labels is not None else args.device)
    if local_null:
        kw["local_null"] = True
    if labels is not None:
        kw["strata"] = labels
    t0 = time.time()
    res = hgsse.scan(ds, topo, **kw)
    h = res.hits
    n = len(h)
    lp = np.asarray(h["log10_p_bonf"]) if n else np.zeros(0)
    rows = np.flatnonzero(lp <= LOG05)
    if rows.size:
        c = hgsse_clump(np.asarray(h.loci)[rows], CLUMP_D)
        idx = rows[c.is_index]
    else:
        idx = rows
    rec = dict(n_evaluated=int(res.n_evaluated), n_unidentifiable=int(res.n_unidentifiable),
               n_bonf=int(rows.size), truncated=bool(res.truncated), n_index=int(idx.size),
               lambda_gc=res.lambda_gc, lambda_q95=res.lambda_q95,
               scan_seconds=round(time.time() - t0, 2))
    if local_null and idx.size:
        rec["n_index_local"] = int(np.sum(np.asarray(h["log10_p_local_bonf"])[idx] <= LOG05))
        rec["lambda_local_global_q95"] = float(res.local_null.lambda_global)
    elif local_null:
        rec["n_index_local"] = 0
    return rec, h, idx, res


def rescale_stats(tr, n_eval, n=8, deep=False):
    """Pooled-twin rescaling and the per-target F(1, n) test of the targets (hits)."""
    if deep:
        W = tr.twin_g2[:, :n]
    else:
        W = tr.twin_g2
    nf = np.isfinite(W).sum(axis=1)
    used = tr.target_valid & (nf > 0) & ~tr.target_unidentifiable
    pool = W[used]
    pool = pool[np.isfinite(pool)]
    out = dict(n_targets=int(len(tr)), n_used=int(used.sum()), mean_twins_found=float(nf.mean()),
               frac_short=float(np.mean(nf < n)), n_pooled_twins=int(pool.size))
    if pool.size == 0:
        z = np.zeros(len(tr), bool)
        out.update(lambda_q95=None, lambda_median=None, n_survive_rescaled=None,
                   n_survive_f=None, survive_rescaled_mask=z, survive_f_mask=z)
        return out
    lam = float(np.quantile(pool, .95) / stats.chi2.ppf(.95, 1))
    lam50 = float(np.median(pool) / cal.CHI2_1_MEDIAN)
    lp = cal.gc_adjust_log10_p(tr.target_g2, lam)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lam_i = np.nanmean(W, axis=1)
        lpf = np.where(nf > 0, stats.f.logsf(tr.target_g2 / lam_i, 1, np.maximum(nf, 1)) / np.log(10),
                       np.nan)
        beats = np.where(nf > 0, (W < tr.target_g2[:, None]).sum(1) == nf, False)
    sb = cal.bonferroni_log10(lp, n_eval) <= LOG05
    sf = cal.bonferroni_log10(np.nan_to_num(lpf, nan=0.0), n_eval) <= LOG05
    out.update(lambda_q95=lam, lambda_median=lam50, n_survive_rescaled=int(np.sum(sb & used)),
               n_survive_f=int(np.sum(sf & used)), frac_beat_all_twins=float(np.mean(beats[used])),
               survive_rescaled_mask=sb & used, survive_f_mask=sf & used)
    return out


def twin_arm(ds_tw, cols, n_eval, blocks, block_shift, strata=None, twin_kw=None):
    """Twins of index hits (selected=True): library default and a deep replacement pool."""
    if cols.shape[0] == 0:
        return dict(default=dict(n_targets=0), deep=dict(n_targets=0))
    kw = dict(blocks=blocks, block_shift=block_shift, selected=True)
    kw.update(twin_kw or {})
    if strata is not None:
        kw["strata"] = strata
    t0 = time.time()
    tr = tb(ds_tw, cols, 8, **kw)
    d = rescale_stats(tr, n_eval)
    trd = tb(ds_tw, cols, DEEP, **kw)
    dd = rescale_stats(trd, n_eval, 8, deep=True)
    for x in (d, dd):
        x.pop("survive_rescaled_mask", None)
        x.pop("survive_f_mask", None)
    return dict(default=d, deep=dd, seconds=round(time.time() - t0, 2))


def q2_arms(regime, k, topo_desc, ds_scan, topo, ds_tw, to_cols, blocks, block_shift, labels,
            labels_name, args, twin_kw=None, extra=None):
    """plain scan (+ local null, + twins) and, with labels, a stratified scan (+ its local
    null, + stratified twins)."""
    out = []
    rec = dict(regime=regime, k=k, topology=topo_desc, M=int(ds_scan.M), L=int(ds_scan.L),
               strata="none", **(extra or {}))
    r, h, idx, _ = scan_arm(ds_scan, topo, args)
    rec.update(r)
    cols = to_cols(np.asarray(h.columns)[idx]) if idx.size else np.zeros((0, k), np.int64)
    rec["twins"] = twin_arm(ds_tw, cols, r["n_evaluated"], blocks, block_shift, twin_kw=twin_kw)
    out.append(rec)
    _log_q2(rec)
    if labels is not None:
        rec = dict(regime=regime, k=k, topology=topo_desc, M=int(ds_scan.M), L=int(ds_scan.L),
                   strata=labels_name, **(extra or {}))
        r, h, idx, _ = scan_arm(ds_scan, topo, args, labels=labels)
        rec.update(r)
        cols = to_cols(np.asarray(h.columns)[idx]) if idx.size else np.zeros((0, k), np.int64)
        ss = SampleStrata.from_labels(labels, ds_tw.bits, n_threads=args.threads)
        rec["twins"] = twin_arm(ds_tw, cols, r["n_evaluated"], blocks, block_shift, strata=ss,
                                twin_kw=twin_kw)
        out.append(rec)
        _log_q2(rec)
    return out


def _log_q2(rec):
    t = rec["twins"]
    log(f"[Q2] {rec['regime']:24s} k={rec['k']} strata={rec['strata']:9s} "
        f"bonf={rec['n_bonf']}{'+' if rec['truncated'] else ''} index={rec['n_index']} "
        f"local={rec.get('n_index_local')} twins={t['default'].get('n_survive_rescaled')}"
        f"/deep {t['deep'].get('n_survive_rescaled')} (λq95 {_fmt(t['default'].get('lambda_q95'))}/"
        f"{_fmt(t['deep'].get('lambda_q95'))}, found {_fmt(t['default'].get('mean_twins_found'))}) "
        f"F={t['default'].get('n_survive_f')} {rec['scan_seconds']}s")


def _fmt(x, nd=2):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def q2(ctx, args):
    recs = []
    q = args.quick
    hd = ctx["human"]
    # --- pooled ancestries (all founders), chr21 x chr22, super-population strata
    m = human_mask(hd, "FOUNDERS")
    X = hd["H"][m]
    ds_scan = dset(X)
    ds_tw = dset(pad_chr(X, hd["n1"]))
    lab = hd["super"][m]
    g = hd["n1"]
    S = hgsse.Topology.split
    designs = [(2, "split(1+1)", S((1, 1), inner_w=1, gap_min=g))]
    if not q:
        designs += [(3, "split(1+2,inner_w=10)", S((1, 2), inner_w=10, gap_min=g)),
                    (4, "split(2+2,inner_w=10)", S((2, 2), inner_w=10, gap_min=g))]
    for k, desc, topo in designs:
        recs += q2_arms("human_FOUNDERS_cross", k, desc, ds_scan, topo, ds_tw,
                        lambda c: map_padded(c, hd["n1"]), CROSS_BLOCKS[k], "independent",
                        lab, "super", args)
    # --- yeast with siblings: interleaved pruned layout for the scan (yeast.py's design),
    # contiguous thin layout for the twins
    import yeast
    yd = ctx["yeast"]
    Xl, mol, segs, lom = ctx["yeast_layout"]
    Xi, mol_i = yeast.layout_interleaved(yd, yd["pruned"])
    one = np.zeros(Xi.shape[0], bool)
    one[hs.one_per_group(yd["family"], seed=args.seed)] = True
    Lpad = Xi.shape[1]
    plan = [(2, Lpad - 1)] if q else [(2, Lpad - 1), (3, Lpad - 1), (4, 191)]
    for sub, mm in (("all", np.ones(Xi.shape[0], bool)), ("one_per_tetrad", one)):
        ds_scan = dset(Xi[mm], min_maf=0.05)
        ds_tw = dset(Xl[mm], min_maf=0.05)
        for k, W in plan:
            topo = yeast.cross_topology(k, W)
            recs += q2_arms(f"yeast_{sub}_cross", k, f"cross_chr_interleaved(k={k},W_far={W})",
                            ds_scan, topo, ds_tw, lambda c: lom[mol_i[c]], (1,) * k,
                            "independent", None, None, args,
                            twin_kw=dict(max_shift=YEAST_MAX_SHIFT),
                            extra=dict(note="strata cannot express tetrads (yeast.md); "
                                            "one_per_tetrad is the remedy"))
    # --- cleaned protein alignments, clade strata (identity clusters at 0.4)
    for fam in ctx["msa"]:
        md = ctx["msa"][fam]
        ds = hgsse.Dataset.from_numpy(md["C"], alphabet="protein", reduction="major_minor",
                                      missing="major", min_maf=0.05, compact=False)
        for k, W in ([(2, 30)] if q else [(2, 30), (3, 30)]):
            topo = hgsse.Topology.window(k, W)
            recs += q2_arms(f"msa_{fam}_clean", k, f"window(k={k},W={W})", ds, topo, ds,
                            lambda c: c, (k,), "joint", md["clade"], "clade_id0.4", args,
                            twin_kw=dict(max_shift=int(ds.L), widen=True),
                            extra=dict(n_clade_strata=int(np.unique(md["clade"]).size),
                                       twin_note="max_shift = L (short alignment), widen=True"))
    return recs


# =======================================================================================
# Q3: local background inside LD (founders vs a neutral coalescent)
# =======================================================================================
def r2_tuples(X, loci):
    """Mean pairwise r² inside each tuple (rows of loci; -1 rows give NaN)."""
    loci = np.asarray(loci, np.int64)
    n, k = loci.shape
    out = np.full(n, np.nan)
    ok = (loci >= 0).all(axis=1)
    if not ok.any():
        return out
    Xf = X.astype(np.float32)
    mu = Xf.mean(0)
    sd = Xf.std(0)
    vals = []
    for a, b in itertools.combinations(range(k), 2):
        la, lb = loci[ok, a], loci[ok, b]
        cov = (Xf[:, la] * Xf[:, lb]).mean(0) - mu[la] * mu[lb]
        with np.errstate(invalid="ignore", divide="ignore"):
            vals.append((cov / (sd[la] * sd[lb])) ** 2)
    out[ok] = np.mean(vals, axis=0)
    return out


def q3_configs(decay, d05, quick):
    """(name, kwargs, kind): twins inside the LD range vs beyond it. ``d05`` = first lag with
    mean r² < 0.05 (practical decay); ``decay`` = tuner.ld_decay's length (r² within 2 SE of
    the 1/M background). max_shift must exceed the tuple span (W = 30) or no shift is eligible
    (min_shift defaults to span + 1)."""
    d05 = int(max(d05, 10))
    cfg = [("max_shift=20", dict(max_shift=20), "below the window span"),
           ("max_shift=50", dict(max_shift=50), "within LD"),
           ("max_shift=200 (default)", dict(max_shift=200), "default"),
           (f"min_shift={d05},max_shift={4 * d05}", dict(min_shift=d05, max_shift=4 * d05),
            "beyond r2<0.05 lag"),
           (f"exclusion={d05},max_shift={4 * d05}", dict(exclusion=d05, max_shift=4 * d05),
            "beyond r2<0.05 lag")]
    if not quick:
        cfg += [("max_shift=1000", dict(max_shift=1000), "regional"),
                (f"min_shift={decay},max_shift={decay + 1000}",
                 dict(min_shift=int(decay), max_shift=int(decay) + 1000),
                 "beyond the ld_decay length")]
    return cfg


def lag_below(ld, thr=0.05):
    for lag, r2 in zip(ld["lags"], ld["r2"]):
        if r2 is not None and np.isfinite(r2) and r2 < thr:
            return int(lag)
    return int(ld["lags"][-1])


def q3(ctx, args):
    q = args.quick
    hd, sim = ctx["human"], ctx["sim"]
    rng = np.random.default_rng(args.seed + 3)
    # real EUR founders subsampled (by individual) to the simulated EUR sample size
    Xs = sim["H"][sim["hap_pop"] == "EUR"]
    n_ind = Xs.shape[0] // 2
    mF = human_mask(hd, "EUR_F")
    inds = np.unique(hd["individual"][mF])
    pick = np.sort(rng.choice(inds, size=min(n_ind, inds.size), replace=False))
    mR = np.isin(hd["individual"], pick)
    Xr = hd["H"][mR]
    sources = [("real_EUR_F", "1000G EUR founders (subsampled to the simulated M)", Xr, hd["n1"]),
               ("sim_OOA_EUR", "coalescent OOA_EUR (neutral, zero epistasis)", Xs, sim["n1"])]
    designs = [(3, 30)] if q else [(3, 30), (4, 20)]
    out = dict(records=[], ld={})
    for name, desc, X, n1 in sources:
        Xp = pad_chr(X, n1)
        ds = dset(Xp)
        ld = tuner.ld_decay(ds, max_lag=1000)
        out["ld"][name] = dict(decay_length=int(ld["decay_length"]), reached=bool(ld["reached"]),
                              lags=[int(x) for x in ld["lags"]][:60],
                              r2=[_r(x, 5) for x in ld["r2"]][:60], background=ld["background"])
        decay = int(ld["decay_length"])
        d05 = lag_below(ld, 0.05)
        out["ld"][name]["lag_r2_below_0.05"] = d05
        out["ld"][name]["lag_r2_below_0.1"] = lag_below(ld, 0.1)
        log(f"[Q3] {name}: M={ds.M}, LD decay length {decay} loci (reached {ld['reached']}); "
            f"r2 < 0.05 from lag {d05}")
        for k, W in designs:
            topo = hgsse.Topology.window(k, W)
            r, h, idx, res = scan_arm(ds, topo, args, top_k=args.top_k)
            cols = np.asarray(h.columns)[idx]
            n_eval = r["n_evaluated"]
            base = dict(source=name, description=desc, k=k, topology=f"window(k={k},W={W})",
                        M=int(ds.M), decay_length=decay, **r)
            r2_hit = r2_tuples(Xp, np.asarray(h.loci)[idx]) if idx.size else np.zeros(0)
            for cname, ckw, kind in q3_configs(decay, d05, q):
                t0 = time.time()
                rec = dict(base, config=cname, kind=kind, twin_params=ckw)
                if idx.size == 0:
                    rec.update(n_targets=0)
                    out["records"].append(rec)
                    continue
                trd = tb(ds, cols, DEEP, blocks=(k,), selected=True, **ckw)
                st = rescale_stats(trd, n_eval, 8, deep=True)
                sb, sf = st.pop("survive_rescaled_mask"), st.pop("survive_f_mask")
                tr = tb(ds, cols, 8, blocks=(k,), selected=True, **ckw)
                sd_ = rescale_stats(tr, n_eval)
                sd_.pop("survive_rescaled_mask", None)
                sd_.pop("survive_f_mask", None)
                rec.update(deep=st, default=sd_)
                # characterise survivors: LD inside the target tuple vs inside its twins
                tl = trd.twin_columns[:, :8, :] // ds.c
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    r2_tw = np.nanmean(np.stack([r2_tuples(Xp, tl[:, j, :]) for j in range(8)], 1),
                                       axis=1)
                with np.errstate(invalid="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    rec["r2_inside_hits_mean"] = _r(np.nanmean(r2_hit), 4)
                    rec["r2_inside_twins_mean"] = _r(np.nanmean(r2_tw), 4)
                    for nm, msk in (("rescaled", sb), ("f", sf)):
                        if msk.any():
                            rec[f"survivors_{nm}_r2_inside_mean"] = _r(np.nanmean(r2_hit[msk]), 4)
                            rec[f"survivors_{nm}_r2_twins_mean"] = _r(np.nanmean(r2_tw[msk]), 4)
                            rec[f"survivors_{nm}_median_g2"] = _r(float(np.median(trd.target_g2[msk])), 2)
                            rec[f"survivors_{nm}_median_twin_mean_g2"] = _r(
                                float(np.nanmedian(np.nanmean(trd.twin_g2[msk, :8], 1))), 3)
                            sp = np.asarray(h.loci)[idx][msk]
                            rec[f"survivors_{nm}_median_span"] = float(np.median(sp[:, -1] - sp[:, 0]))
                rec["seconds"] = round(time.time() - t0, 2)
                out["records"].append(rec)
                log(f"[Q3] {name:12s} k={k} {cname:28s} index={r['n_index']} λq95 "
                    f"{_fmt(st['lambda_q95'])} survivors rescaled {st['n_survive_rescaled']} "
                    f"F {st['n_survive_f']} beat-all {_fmt(st.get('frac_beat_all_twins'))} "
                    f"(default pool: found {_fmt(sd_['mean_twins_found'])}, survivors "
                    f"{sd_['n_survive_rescaled']}) r2 hit/twin {rec['r2_inside_hits_mean']}/"
                    f"{rec['r2_inside_twins_mean']}")
    return out


# =======================================================================================
# Q4a: planted weak XORs at pre-specified tuples, aggregate z by n_twins
# =======================================================================================
N_TWINS_CURVE = (1, 2, 4, 8, 16)


def spaced(T, min_gap=3):
    """Greedy subset of target rows whose loci are pairwise >= min_gap apart across targets."""
    used = set()
    keep = []
    for i, row in enumerate(T):
        if all(all(abs(int(x) - u) >= min_gap for u in near) for x in row
               for near in [[u for u in used if abs(u - int(x)) < min_gap]]):
            keep.append(i)
            used.update(int(x) for x in row)
    return T[keep]


def var_decomp(tr, n):
    t = tr.target_score
    W = tr.twin_score[:, :n]
    nf = np.isfinite(W).sum(1)
    u = tr.target_valid & ~tr.target_unidentifiable & (nf >= 2)
    if u.sum() < 10:
        return {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        within = float(np.nanmean(np.nanvar(W[u], axis=1, ddof=1)))
        means = np.nanmean(W[u], axis=1)
    between = max(float(np.var(means, ddof=1)) - within / max(float(np.mean(nf[u])), 1.0), 0.0)
    d1 = t[u] - W[u, 0]
    return dict(var_target=float(np.var(t[u], ddof=1)), var_twin_within=within,
                var_twin_between=between, icc_twins=between / (between + within) if within > 0 else None,
                corr_target_twin1=float(np.corrcoef(t[u], np.nan_to_num(W[u, 0]))[0, 1]),
                sd_contrast_1=float(np.std(d1[np.isfinite(d1)], ddof=1)))


def q4a_regimes(ctx, quick):
    hd, yd = ctx["human"], ctx["yeast"]
    Xl, mol, segs, lom = ctx["yeast_layout"]
    regs = []
    XE = pad_chr(hd["H"][human_mask(hd, "EUR_F")], hd["n1"])
    regs.append(dict(name="EUR_F_cross_k3", desc="EUR founders chr21 x chr22, k=3 (1+2)",
                     background="homogeneous (single ancestry, unlinked blocks)", X=XE, k=3,
                     gen=gen_cross(hd["n1"], hd["n2"], 3), blocks=(1, 2), shift="independent",
                     D=(1, 2), twin_kw={}))
    if quick:
        return regs
    regs.append(dict(name="EUR_F_cross_k2", desc="EUR founders chr21 x chr22, k=2 (1+1)",
                     background="homogeneous", X=XE, k=2, gen=gen_cross(hd["n1"], hd["n2"], 2),
                     blocks=(1, 1), shift="independent", D=(2, 4), twin_kw={}))
    XP = pad_chr(hd["H"][human_mask(hd, "FOUNDERS")], hd["n1"])
    regs.append(dict(name="FOUNDERS_cross_k3", desc="all founders (5 ancestries, no strata), k=3",
                     background="heterogeneous: population structure", X=XP, k=3,
                     gen=gen_cross(hd["n1"], hd["n2"], 3), blocks=(1, 2), shift="independent",
                     D=(2, 4), twin_kw={}))
    segs_h = [(0, hd["n1"]), (hd["n1"] + PAD, hd["n2"])]
    regs.append(dict(name="EUR_F_window_k3", desc="EUR founders dense windows, k=3, W=30",
                     background="heterogeneous: haplotype blocks (LD)", X=XE, k=3,
                     gen=gen_window(segs_h, 3, 30), blocks=(3,), shift="joint",
                     D=(1, 2), twin_kw={}))
    regs.append(dict(name="yeast_all_cross_k3", desc="yeast BYxRM all segregants, 3 chromosomes",
                     background="relatedness (tetrads), recombination LD", X=Xl, k=3,
                     gen=gen_yeast_cross(segs, 3), blocks=(1, 1, 1), shift="independent",
                     D=(1, 3), twin_kw=dict(max_shift=YEAST_MAX_SHIFT), min_maf=0.05))
    return regs


def q4a(ctx, args):
    q = args.quick
    R = 1 if q else args.reps_power
    N = 200 if q else args.n_power
    recs = []
    for reg in q4a_regimes(ctx, q):
        X0 = reg["X"]
        mm = reg.get("min_maf", 0.01)
        ds0 = dset(X0, mm)
        for rep in range(R):
            rng = np.random.default_rng(1000 + rep)
            T = draw_identifiable(ds0, reg["gen"], 3 * N, rng)
            T = spaced(T)[:N]
            for Dp in (0,) + tuple(reg["D"]):
                eps = Dp * 2 ** reg["k"] / X0.shape[0]
                t0 = time.time()
                if Dp > 0:
                    Xp = X0.copy()
                    prng = np.random.default_rng(2000 + rep)
                    realized, clipped = [], 0
                    Dreq = Dp
                    for row in T:
                        # parity drawn independently of the data: parity="auto" picks the class
                        # with more room, which opposes the target's chance deviation when D is
                        # comparable to sampling noise (planted g2 then falls; seen in yeast)
                        _, pt = synth.plant_xor(Xp, [int(x) for x in row], eps, prng,
                                                parity=int(prng.integers(0, 2)),
                                                eps_mode="added", on_infeasible="clip", inplace=True)
                        realized.append(abs(pt.D) * 2 ** reg["k"] / Xp.shape[0])
                        clipped += int(abs(pt.D) < Dreq)
                    ds = dset(Xp, mm)
                else:
                    ds, realized, clipped = ds0, [0.0], 0
                trd = tb(ds, T, DEEP, blocks=reg["blocks"], block_shift=reg["shift"],
                         seed=rep, **reg["twin_kw"])
                rec = dict(regime=reg["name"], description=reg["desc"], background=reg["background"],
                           M=int(ds.M), k=reg["k"], rep=rep, n_targets=int(T.shape[0]), D=Dp, eps=eps,
                           mean_realized_added_eps=float(np.mean(realized)),
                           frac_clipped=clipped / max(1, T.shape[0]) if eps > 0 else 0.0)
                lpb = cal.bonferroni_log10(cal.log10_p_chi2_1(trd.target_g2), T.shape[0])
                rec["n_targets_bonferroni_over_targets"] = int(np.sum(lpb <= LOG05))
                rec["mean_target_g2"] = float(np.mean(trd.target_g2))
                curve = {}
                for n in N_TWINS_CURVE:
                    r = first_n(trd, n)
                    a = r["aggregate"]
                    curve[str(n)] = dict(z_paired=a.get("z_paired"), z_perm=a.get("z_perm"),
                                         z_rank=a.get("z_rank"), sd_contrast=a.get("sd_contrast"),
                                         mean_twins_found=float(np.mean(r["n_found"])),
                                         n_used=int(r["used"].sum()))
                rec["curve"] = curve
                rec["var"] = var_decomp(trd, 16)
                tr8 = tb(ds, T, 8, blocks=reg["blocks"], block_shift=reg["shift"], seed=rep,
                         **reg["twin_kw"])
                rec["library_n8"] = dict(z_paired=tr8.aggregate.get("z_paired"),
                                         z_rank=tr8.aggregate.get("z_rank"),
                                         mean_twins_found=float(tr8.n_found.mean()))
                rec["seconds"] = round(time.time() - t0, 2)
                recs.append(rec)
                c = rec["curve"]
                log(f"[Q4a] {reg['name']:20s} rep{rep} D={Dp} eps={eps:.4f} g2 {rec['mean_target_g2']:.2f} z_paired by n "
                    + " ".join(f"{n}:{_fmt(c[str(n)]['z_paired'])}" for n in N_TWINS_CURVE)
                    + f" | z_rank 1/8 {_fmt(c['1']['z_rank'])}/{_fmt(c['8']['z_rank'])} "
                    f"icc {_fmt(rec['var'].get('icc_twins'), 3)} bonf/targets "
                    f"{rec['n_targets_bonferroni_over_targets']} lib8 {_fmt(rec['library_n8']['z_paired'])}"
                    f" ({rec['library_n8']['mean_twins_found']:.1f} twins) {rec['seconds']}s")
    return recs


# =======================================================================================
# Q4b: split-half (targets selected in one half, tested against twins in the other)
# =======================================================================================
def split_individuals(ind, rng):
    u = np.unique(ind)
    a = rng.permutation(u)[: u.size // 2]
    return np.isin(ind, a)


def q4b(ctx, args):
    q = args.quick
    hd, sim = ctx["human"], ctx["sim"]
    recs = []
    nmax = 300
    mE = human_mask(hd, "EUR_F")
    sources = [("real_EUR_F", hd["H"][mE], hd["individual"][mE], hd["n1"], hd["n2"])]
    Xs = sim["H"][sim["hap_pop"] == "EUR"]
    sources.append(("sim_OOA_EUR", Xs, np.arange(Xs.shape[0]) // 2, sim["n1"],
                    Xs.shape[1] - sim["n1"]))
    n_splits = 1 if q else 3
    for name, X, ind, n1, n2 in sources:
        for sp in range(n_splits):
            rng = np.random.default_rng(500 + sp)
            A = split_individuals(ind, rng)
            dA, dB = dset(pad_chr(X[A], n1)), dset(pad_chr(X[~A], n1))
            designs = [("window", 3, hgsse.Topology.window(3, 30), (3,), "joint")]
            if not q and name == "real_EUR_F":
                designs += [("cross", 2, hgsse.Topology.split((1, 1), inner_w=1, gap_min=n1),
                             (1, 1), "independent"),
                            ("cross", 3, hgsse.Topology.split((1, 2), inner_w=10, gap_min=n1),
                             (1, 2), "independent")]
            for design, k, topo, blocks, bsh in designs:
                t0 = time.time()
                if design == "window":
                    r, h, idx, _ = scan_arm(dA, topo, args, local_null=False)
                    cols = np.asarray(h.columns)[idx][:nmax]
                    how = "clumped Bonferroni index hits in half A (strongest first)"
                else:
                    dsA = dset(X[A])
                    res = hgsse.scan(dsA, topo, top_k=5 * nmax, exact_p=False,
                                     n_threads=args.threads, device=args.device)
                    h = res.hits
                    c = hgsse_clump(np.asarray(h.loci), CLUMP_D)
                    cols = map_padded(np.asarray(h.columns)[c.is_index][:nmax], n1)
                    r = dict(n_evaluated=int(res.n_evaluated), n_bonf=int(np.sum(
                        np.asarray(h["log10_p_bonf"]) <= LOG05)))
                    how = "clumped top hits in half A (null design: no Bonferroni hits expected)"
                us, uc = np.unique(cols, return_counts=True)
                rec = dict(source=name, split=sp, design=design, k=k, M_A=int(dA.M), M_B=int(dB.M),
                           n_targets=int(cols.shape[0]), target_rule=how,
                           frac_distinct_sites=float(us.size / max(1, cols.size)),
                           max_site_reuse=int(uc.max()) if uc.size else 0,
                           n_bonf_A=r.get("n_bonf"), n_index_A=r.get("n_index"))
                if cols.shape[0] == 0:
                    recs.append(rec)
                    continue
                trd = tb(dB, cols, DEEP, blocks=blocks, block_shift=bsh, selected=False)
                f8 = first_n(trd, 8)
                a = f8["aggregate"]
                a1 = first_n(trd, 1)["aggregate"]
                tr8 = tb(dB, cols, 8, blocks=blocks, block_shift=bsh, selected=False)
                lpB = cal.log10_p_chi2_1(trd.target_g2)
                rec.update(z_paired=a.get("z_paired"), z_perm=a.get("z_perm"), z_rank=a.get("z_rank"),
                           z_paired_n1=a1.get("z_paired"), z_rank_n1=a1.get("z_rank"),
                           mean_rank_frac=a.get("mean_rank_frac"), n_used=int(f8["used"].sum()),
                           frac_beat_all_8=float(np.mean((f8["rank"] == 8)[f8["used"] & (f8["n_found"] == 8)]))
                           if np.any(f8["used"] & (f8["n_found"] == 8)) else None,
                           frac_p05_in_B=float(np.mean(lpB <= LOG05)),
                           pooled_lambda_q95_B=f8["lambda_q95"],
                           library_n8=dict(z_paired=tr8.aggregate.get("z_paired"),
                                           z_rank=tr8.aggregate.get("z_rank"),
                                           mean_twins_found=float(tr8.n_found.mean())),
                           seconds=round(time.time() - t0, 2))
                recs.append(rec)
                log(f"[Q4b] {name:12s} split{sp} {design:6s} k={k} targets={rec['n_targets']} "
                    f"z_paired {_fmt(rec['z_paired'])} z_perm {_fmt(rec['z_perm'])} z_rank "
                    f"{_fmt(rec['z_rank'])} (n=1: {_fmt(rec['z_paired_n1'])}) beat-all8 "
                    f"{_fmt(rec['frac_beat_all_8'])} p<.05 in B {_fmt(rec['frac_p05_in_B'])}")
    return recs


# =======================================================================================
# Q4c: SELEX motif positions vs twins outside the motif
# =======================================================================================
def selex_load(tfs, args):
    import selex
    out = {}
    for tf in tfs:
        d = os.path.join(selex.SELEX_DIR, tf)
        fg = selex.read_fasta(os.path.join(d, "fg.fa"))
        bg = selex.read_fasta(os.path.join(d, "bg.fa"))
        with open(os.path.join(d, "truth.json")) as f:
            truth = json.load(f)
        rng = np.random.default_rng(args.seed + 9)
        nb = min(len(bg), 5000 if args.quick else 20000)
        bsub = [bg[i] for i in np.sort(rng.choice(len(bg), nb, replace=False))]
        out[tf] = dict(fg=fg, bg=bg, bg_sub=bsub, truth=truth, read_length=len(fg[0]))
    return out


def selex_aligned(seqs, lo, F):
    """Motif-centred windows (core PWM, best site >= 0.7 of the maximum log-odds, either
    strand) of length w + 2F that lie entirely inside the read (no missing positions)."""
    import selex
    w = lo.shape[0]
    thr = 0.7 * float(lo.max(axis=1).sum())
    sc, of, st = selex.best_motif_sites(seqs, lo)
    Lr = len(seqs[0])
    out = []
    for s, scv, o, sd in zip(seqs, sc, of, st):
        if scv < thr or o - F < 0 or o + w + F > Lr:
            continue
        win = s[o - F:o + w + F]
        out.append(win if sd == 1 else selex.revcomp(win))
    return out, thr


def q4c(ctx, args):
    import selex
    q = args.quick
    recs = []
    for tf in (["BARHL2_TCCAGT40NGAC_AI"] if q else ctx["selex_tfs"]):
        sd = ctx["selex"][tf]
        lo = selex.pwm_logodds(sd["truth"]["pwms"][-1])
        w = lo.shape[0]
        F = max(4, min(12, (sd["read_length"] - w) // 2 - 3))
        fg_u = hs.collapse_duplicates(sd["fg"]).unique
        bg_u = hs.collapse_duplicates(sd["bg"]).unique
        sets = {}
        for nm, seqs in (("fg_dedup", fg_u), ("bg_dedup", bg_u)):
            al, thr = selex_aligned(seqs, lo, F)
            sets[nm] = al
        for nm, al in sets.items():
            base = dict(tf=tf, reads=nm, motif=sd["truth"]["truth"][0], core_pwm_length=w,
                        flank=F, n_aligned=len(al), n_reads_dedup=len(fg_u if nm == "fg_dedup" else bg_u))
            if len(al) < 300:
                recs.append(dict(base, skipped=f"only {len(al)} aligned reads"))
                log(f"[Q4c] {tf} {nm}: only {len(al)} aligned reads, skipped")
                continue
            # min_maf 0.01: the motif positions of selected reads are nearly fixed, so at 0.05
            # almost no motif channel is valid
            ds = hgsse.Dataset.from_numpy(al, alphabet="DNA", reduction="onehot", missing="major",
                                          min_maf=0.01, compact=False)
            valid = np.asarray(ds.col_valid) != 0
            motif_loci = np.arange(F, F + w)
            base["n_valid_motif_channels"] = int(valid.reshape(ds.L, ds.c)[motif_loci].sum())
            base["n_valid_flank_channels"] = int(valid.reshape(ds.L, ds.c).sum()) - base["n_valid_motif_channels"]
            for k in ([2] if q else [2, 3]):
                rng = np.random.default_rng(args.seed + 13 * k)
                T = []
                for loc in itertools.combinations(motif_loci.tolist(), k):
                    chans = [[l * ds.c + ch for ch in range(ds.c) if valid[l * ds.c + ch]] for l in loc]
                    T += list(itertools.product(*chans))
                T = np.asarray(T, np.int64).reshape(-1, k)
                if T.shape[0] > 3000:
                    T = T[np.sort(rng.choice(T.shape[0], 3000, replace=False))]
                if T.shape[0]:
                    T = T[identifiable(ds, T)]
                if T.shape[0] < 10:
                    recs.append(dict(base, k=k, n_targets=int(T.shape[0]),
                                     skipped=f"only {T.shape[0]} identifiable motif targets (< 10)"))
                    log(f"[Q4c] {tf} {nm} k={k}: {T.shape[0]} targets, skipped")
                    continue
                t0 = time.time()
                trd = tb(ds, T, DEEP, blocks=(k,), block_shift="joint", exclude_targets=True,
                         max_shift=int(ds.L), widen=True)
                f8 = first_n(trd, 8)
                a = f8["aggregate"]
                tw_loci = trd.twin_columns[:, :8, :] // ds.c
                inside = np.isin(tw_loci, motif_loci) & (tw_loci >= 0)
                rec = dict(base, k=k, M=int(ds.M), L=int(ds.L), n_targets=int(T.shape[0]),
                           n_used=int(f8["used"].sum()),
                           mean_twins_found=float(np.mean(f8["n_found"])),
                           frac_twin_sites_in_motif=float(inside.sum() / max(1, (tw_loci >= 0).sum())),
                           z_paired=a.get("z_paired"), z_perm=a.get("z_perm"), z_rank=a.get("z_rank"),
                           mean_rank_frac=a.get("mean_rank_frac"),
                           median_ratio=_r(float(np.nanmedian(trd.target_g2[f8["used"]] /
                                                              np.nanmean(trd.twin_g2[f8["used"], :8], 1))), 3)
                           if f8["used"].any() else None,
                           n_targets_bonf_over_targets=int(np.sum(cal.bonferroni_log10(
                               cal.log10_p_chi2_1(trd.target_g2), T.shape[0]) <= LOG05)),
                           seconds=round(time.time() - t0, 2))
                recs.append(rec)
                log(f"[Q4c] {tf.split('_')[0]:7s} {nm:9s} k={k} M={ds.M} targets={T.shape[0]} "
                    f"used={rec['n_used']} twins {rec['mean_twins_found']:.1f} z_paired "
                    f"{_fmt(rec['z_paired'])} z_rank {_fmt(rec['z_rank'])} median ratio "
                    f"{rec['median_ratio']}")
    return recs


# =======================================================================================
# Q4d: residue contacts as targets on the cleaned alignments
# =======================================================================================
def q4d(ctx, args):
    recs = []
    for fam, md in ctx["msa"].items():
        ds = hgsse.Dataset.from_numpy(md["C"], alphabet="protein", reduction="major_minor",
                                      missing="major", min_maf=0.05, compact=False)
        valid = np.asarray(ds.col_valid) != 0
        qc = md["core_cols"]                      # query position of each core column
        Cq = md["contacts"]
        L = ds.L
        I, J = np.triu_indices(L, 1)
        sep = np.abs(qc[J] - qc[I])
        ok = valid[I] & valid[J] & (sep >= 6)
        con = ok & Cq[qc[I], qc[J]]
        pairs = np.stack([I[con], J[con]], 1)
        CC = np.zeros((L, L), bool)
        CC[pairs[:, 0], pairs[:, 1]] = CC[pairs[:, 1], pairs[:, 0]] = True
        tri = []
        for a, b in pairs:
            for c3 in np.flatnonzero(CC[b] & CC[a]):
                if c3 > b:
                    tri.append((a, b, c3))
        tri = np.asarray(tri, np.int64).reshape(-1, 3)
        rng = np.random.default_rng(args.seed + 17)
        if tri.shape[0] > 3000:
            tri = tri[np.sort(rng.choice(tri.shape[0], 3000, replace=False))]
        # control: non-contact pairs with the same column offsets (shifted contact pairs that
        # are not contacts), as many as contact pairs
        nc = ok & ~Cq[qc[I], qc[J]]
        ncp = np.stack([I[nc], J[nc]], 1)
        dset_off = {}
        for a, b in ncp:
            dset_off.setdefault(int(b - a), []).append((a, b))
        ctrl = []
        for a, b in pairs:
            lst = dset_off.get(int(b - a))
            if lst:
                ctrl.append(lst[rng.integers(0, len(lst))])
        ctrl = np.asarray(ctrl, np.int64).reshape(-1, 2)
        base = dict(family=fam, M=int(ds.M), L=int(L), n_valid_cols=int(valid.sum()),
                    n_contact_pairs=int(pairs.shape[0]), n_contact_triples=int(tri.shape[0]))
        for tname, T in (("contact pairs", pairs), ("contact triples", tri),
                         ("non-contact pairs (offset-matched)", ctrl)):
            if T.shape[0] < 10:
                recs.append(dict(base, targets=tname, skipped=f"{T.shape[0]} targets"))
                continue
            T = T[identifiable(ds, T)]
            k = T.shape[1]
            for sname, lab in (("none", None), ("clade_id0.4", md["clade"])):
                t0 = time.time()
                st = None if lab is None else SampleStrata.from_labels(lab, ds.bits,
                                                                       n_threads=args.threads)
                trd = tb(ds, T, DEEP, blocks=(k,), block_shift="joint", exclude_targets=False,
                         max_shift=50, strata=st)
                f8 = first_n(trd, 8)
                a = f8["aggregate"]
                f1 = first_n(trd, 1)["aggregate"]
                tl = trd.twin_columns[:, :8, :]
                okt = (tl >= 0).all(axis=2)
                is_con = np.zeros(okt.shape, bool)
                for jj in range(8):
                    rows = okt[:, jj]
                    if rows.any():
                        tt = tl[rows, jj, :]
                        cc = np.ones(tt.shape[0], bool)
                        for x, y in itertools.combinations(range(k), 2):
                            cc &= Cq[qc[tt[:, x]], qc[tt[:, y]]]
                        is_con[rows, jj] = cc
                rec = dict(base, targets=tname, k=k, strata=sname, n_targets=int(T.shape[0]),
                           n_used=int(f8["used"].sum()), mean_twins_found=float(np.mean(f8["n_found"])),
                           frac_twins_also_contacts=float(is_con.sum() / max(1, okt.sum())),
                           z_paired=a.get("z_paired"), z_perm=a.get("z_perm"), z_rank=a.get("z_rank"),
                           z_paired_n1=f1.get("z_paired"), mean_rank_frac=a.get("mean_rank_frac"),
                           pooled_lambda_q95=f8["lambda_q95"],
                           seconds=round(time.time() - t0, 2))
                recs.append(rec)
                log(f"[Q4d] {fam:16s} {tname:36s} strata={sname:11s} n={rec['n_targets']} "
                    f"z_paired {_fmt(rec['z_paired'])} (n=1 {_fmt(rec['z_paired_n1'])}) z_rank "
                    f"{_fmt(rec['z_rank'])} twins-also-contacts {rec['frac_twins_also_contacts']:.2f}")
    return recs


# =======================================================================================
# Q4e: cross-cohort replication, 1000 Genomes founders -> HGDP chr21
# =======================================================================================
def g1k_chr21_alleles(hd):
    """REF/ALT of the cached chr21 SNPs (streamed once from the 1000 Genomes VCF)."""
    pos21 = hd["pos"][hd["chrom"] == "chr21"]
    if os.path.exists(G1K_ALLELE_CACHE):
        z = np.load(G1K_ALLELE_CACHE)
        if np.array_equal(z["pos"], pos21):
            return z["pos"], z["ref"].astype(str), z["alt"].astype(str)
    log("streaming 1000 Genomes chr21 for the alleles of the cached SNPs")
    want = set(int(p) for p in pos21)
    got = {}
    proc = subprocess.Popen(["gzip", "-dc", G1K_CHR21], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, bufsize=1 << 22)
    try:
        for line in proc.stdout:
            if line[:1] == b"#":
                continue
            p = line.split(b"\t", 6)
            pos = int(p[1])
            if pos > pos21[-1]:
                break
            if pos in want and pos not in got:
                got[pos] = (p[3].decode(), p[4].decode())
    finally:
        proc.kill()
        proc.wait()
    ref = np.array([got[int(p)][0] for p in pos21])
    alt = np.array([got[int(p)][1] for p in pos21])
    np.savez_compressed(G1K_ALLELE_CACHE, pos=pos21, ref=ref, alt=alt)
    return pos21, ref, alt


def read_hgdp_meta():
    meta = {}
    with open(HGDP_META) as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            r = dict(zip(head, line.rstrip("\n").split("\t")))
            meta[r["sample"]] = r
    return meta


def hgdp_matched(hd):
    """HGDP carrier codes (0/1, -1 missing) at the 1000 Genomes chr21 SNPs of the slice that
    HGDP has with the same position, REF and ALT (biallelic SNV records only)."""
    pos21, ref, alt = g1k_chr21_alleles(hd)
    if os.path.exists(HGDP_CACHE):
        z = np.load(HGDP_CACHE, allow_pickle=False)
        if int(z["n_g1k"]) == pos21.size and int(z["g1k_last"]) == int(pos21[-1]):
            return {k: z[k] for k in z.files}
    log("streaming HGDP chr21 up to the end of the 1000 Genomes slice (several minutes)")
    want = {int(p): (r.encode(), a.encode()) for p, r, a in zip(pos21, ref, alt)}
    lo, hi = int(pos21[0]), int(pos21[-1])
    rec_pos, rec_codes, rec_filter = [], [], []
    seen, dup = set(), set()
    n_pos_hit = n_allele_mismatch = n_rec = 0
    samples = None
    t0 = time.time()
    proc = subprocess.Popen(["gzip", "-dc", HGDP_VCF], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, bufsize=1 << 22)
    try:
        for line in proc.stdout:
            if line[:1] == b"#":
                if line.startswith(b"#CHROM"):
                    samples = [s.decode() for s in line.rstrip(b"\n").split(b"\t")[9:]]
                continue
            n_rec += 1
            p = line.split(b"\t", 7)
            pos = int(p[1])
            if pos < lo:
                continue
            if pos > hi:
                break
            if pos in seen:
                dup.add(pos)
                continue
            seen.add(pos)
            if pos not in want:
                continue
            n_pos_hit += 1
            if (p[3], p[4]) != want[pos]:
                n_allele_mismatch += 1
                continue
            g = line.rstrip(b"\n").split(b"\t")[9:]
            c = np.fromiter(((-1 if b"." in x[:3] else (1 if b"1" in x[:3] else 0)) for x in g),
                            dtype=np.int8, count=len(g))
            rec_pos.append(pos)
            rec_codes.append(c)
            rec_filter.append(p[6].decode())
    finally:
        proc.kill()
        proc.wait()
    keep = [i for i, q in enumerate(rec_pos) if q not in dup]
    pos = np.asarray([rec_pos[i] for i in keep], np.int64)
    codes = np.stack([rec_codes[i] for i in keep], axis=1)
    filt = np.asarray([rec_filter[i] for i in keep])
    out = dict(pos=pos, codes=codes, filter=filt, samples=np.asarray(samples),
               n_g1k=pos21.size, g1k_last=int(pos21[-1]), n_pos_hit=n_pos_hit,
               n_allele_mismatch=n_allele_mismatch, n_dup_positions=len(dup),
               n_records_streamed=n_rec, stream_seconds=round(time.time() - t0, 1))
    np.savez_compressed(HGDP_CACHE, **out)
    log(f"  HGDP: {pos.size} matched SNPs ({n_pos_hit} positions hit, {n_allele_mismatch} allele "
        f"mismatches, {len(dup)} duplicate positions) after {n_rec:,} records, "
        f"{time.time() - t0:.0f} s")
    return out


def q4e(ctx, args):
    hd = ctx["human"]
    t0 = time.time()
    hg = hgdp_matched(hd)
    meta = read_hgdp_meta()
    samples = [str(s) for s in hg["samples"]]
    pos21 = hd["pos"][hd["chrom"] == "chr21"]
    n1 = hd["n1"]
    loc_of = {int(p): i for i, p in enumerate(hg["pos"])}
    g2h = np.array([loc_of.get(int(p), -1) for p in pos21])     # 1000G chr21 locus -> HGDP locus
    codes = hg["codes"].astype(np.int16)                          # (929, n_matched)
    out = dict(n_g1k_chr21=int(pos21.size), n_matched=int(hg["pos"].size),
               n_pos_hit=int(hg["n_pos_hit"]), n_allele_mismatch=int(hg["n_allele_mismatch"]),
               n_dup_positions=int(hg["n_dup_positions"]),
               filter_counts={str(k): int(v) for k, v in zip(*np.unique(hg["filter"], return_counts=True))},
               stream_seconds=float(hg["stream_seconds"]),
               encoding="carrier indicator: 1 if the genotype carries >= 1 ALT allele (0/1, 1/1), "
                        "0 for 0/0; ./. missing")
    # sample overlap: IDs, then genotype concordance of carriers on the matched SNPs
    g1k_ids = set(str(s) for s in hd["samples"])
    out["id_overlap"] = sorted(set(samples) & g1k_ids)
    Hc = hd["H"][:, :n1][:, g2h >= 0]
    G1 = (Hc[0::2] | Hc[1::2]).astype(np.float32)                 # 3202 individuals
    hcols = g2h[g2h >= 0]
    A = codes[:, hcols]
    O = (A >= 0).astype(np.float32)
    Af = np.where(A > 0, 1.0, 0.0).astype(np.float32)
    eq = Af @ G1.T + (O - Af) @ (1.0 - G1).T
    conc = eq / np.maximum(O.sum(1, keepdims=True), 1.0)
    mx = conc.max(1)
    out["genotype_concordance"] = dict(
        n_snps=int(hcols.size), max_per_hgdp_sample_quantiles=[_r(x) for x in np.quantile(mx, [0, .5, .99, 1])],
        n_hgdp_samples_ge_0_95=int(np.sum(mx >= 0.95)),
        typical_pair=_r(float(np.median(conc))))
    dup_hgdp = np.flatnonzero(mx >= 0.95)
    log(f"[Q4e] matched {out['n_matched']} of {out['n_g1k_chr21']} SNPs; ID overlap "
        f"{len(out['id_overlap'])}; max carrier concordance per HGDP sample (median, 99%, max) "
        f"{out['genotype_concordance']['max_per_hgdp_sample_quantiles'][1:]}, >=0.95: {dup_hgdp.size}")
    region = np.array([meta[s]["region"] for s in samples])
    libt = np.array([meta[s]["library_type"] for s in samples])
    keep_s = np.ones(len(samples), bool)
    keep_s[dup_hgdp] = False
    # HGDP layouts: matched SNPs in position order; missing imputed to the major class at SNPs
    # with <= 10 % missing (others dropped -> invalid)
    miss = (codes < 0).mean(0)
    def hgdp_ds(mask):
        C = codes[mask].copy()
        for j in range(C.shape[1]):
            o = C[:, j] >= 0
            maj = 1 if (C[o, j] == 1).mean() > 0.5 else 0
            C[~o, j] = maj
        C[:, miss > 0.10] = 0
        return dset(C.astype(np.uint8), min_maf=0.05)
    arms = {"EUROPE": keep_s & (region == "EUROPE"), "ALL_strata": keep_s}
    out["hgdp_M"] = {k: int(v.sum()) for k, v in arms.items()}
    out["frac_snps_dropped_missing"] = float(np.mean(miss > 0.10))
    strata_lab = np.array([f"{r}|{l}" for r, l in zip(region, libt)])
    # discovery in 1000 Genomes founders (chr21 only): EUR single ancestry, and all founders
    # with super-population strata
    recs = []
    disc = [("EUR_F", None)] if args.quick else [("EUR_F", None), ("FOUNDERS", "super")]
    for dname, sname in disc:
        m = human_mask(hd, dname)
        X = hd["H"][m][:, :n1]
        ds1 = dset(X)
        lab = hd["super"][m] if sname else None
        for k, W in (((3, 30),) if args.quick else ((2, 30), (3, 30))):
            topo = hgsse.Topology.window(k, W)
            r, h, idx, _ = scan_arm(ds1, topo, args, labels=lab, local_null=False)
            loci = np.asarray(h.loci)[idx]
            mapped = g2h[loci]
            okm = (mapped >= 0).all(1)
            T = mapped[okm][:300]
            for arm, mask in arms.items():
                ds2 = hgdp_ds(mask)
                st = None
                if arm == "ALL_strata":
                    st = SampleStrata.from_labels(strata_lab[mask], ds2.bits, n_threads=args.threads)
                v = np.asarray(ds2.col_valid)[T].all(1) if T.size else np.zeros(0, bool)
                TT = T[v]
                rec = dict(discovery=f"1000G {dname}" + (f" + {sname} strata" if sname else ""),
                           k=k, topology=f"window(k={k},W={W})", n_index_1000G=int(idx.size),
                           n_bonf_1000G=r["n_bonf"], n_mapped=int(okm.sum()),
                           replication=f"HGDP {arm}", M_hgdp=int(mask.sum()),
                           hgdp_strata="region x library_type" if st is not None else "none",
                           n_targets=int(TT.shape[0]))
                if TT.shape[0] >= 10:
                    trd = tb(ds2, TT, DEEP, blocks=(k,), block_shift="joint", selected=False,
                             strata=st)
                    f8 = first_n(trd, 8)
                    a = f8["aggregate"]
                    f1 = first_n(trd, 1)["aggregate"]
                    lpB = cal.log10_p_chi2_1(trd.target_g2)
                    rec.update(z_paired=a.get("z_paired"), z_perm=a.get("z_perm"),
                               z_rank=a.get("z_rank"), z_paired_n1=f1.get("z_paired"),
                               n_used=int(f8["used"].sum()),
                               mean_twins_found=float(np.mean(f8["n_found"])),
                               mean_rank_frac=a.get("mean_rank_frac"),
                               frac_p05_hgdp=float(np.mean(lpB <= LOG05)),
                               pooled_lambda_q95=f8["lambda_q95"])
                recs.append(rec)
                log(f"[Q4e] {rec['discovery']:28s} k={k} -> {rec['replication']:16s} "
                    f"n={rec['n_targets']} z_paired {_fmt(rec.get('z_paired'))} z_rank "
                    f"{_fmt(rec.get('z_rank'))} (n=1 {_fmt(rec.get('z_paired_n1'))}) p<.05 "
                    f"{_fmt(rec.get('frac_p05_hgdp'))}")
    # null control in HGDP: random window targets, aggregate calibration
    ctrl = []
    for arm, mask in arms.items():
        ds2 = hgdp_ds(mask)
        st = (SampleStrata.from_labels(strata_lab[mask], ds2.bits, n_threads=args.threads)
              if arm == "ALL_strata" else None)
        for k in ((3,) if args.quick else (2, 3)):
            res = calib(ds2, gen_window([(0, ds2.L)], k, 30), n_sets=30 if args.quick else 100,
                        n_targets=100, seed=71 + k, blocks=(k,), block_shift="joint", strata=st,
                        deep=True)
            res.pop("z_raw", None)
            ctrl.append(dict(arm=arm, k=k, **res))
            log(f"[Q4e] null control HGDP {arm} k={k}: z_paired mean {res['z_paired'].get('mean'):+.3f} "
                f"sd {res['z_paired'].get('sd'):.3f} rej {res['z_paired'].get('rej05')}")
    out.update(records=recs, null_control=ctrl, seconds=round(time.time() - t0, 1))
    return out


# =======================================================================================
# Q5: tuning on real frequency spectra
# =======================================================================================
def q5(ctx, args):
    q = args.quick
    hd = ctx["human"]
    ns = 40 if q else 100
    nt = 100 if q else 200
    recs = []
    XE = pad_chr(hd["H"][human_mask(hd, "EUR_F")], hd["n1"])
    dsE = dset(XE)
    segs = [(0, hd["n1"]), (hd["n1"] + PAD, hd["n2"])]
    regs = [("EUR_F_cross_k3", dsE, gen_cross(hd["n1"], hd["n2"], 3), (1, 2), "independent")]
    if not q:
        regs += [("EUR_F_cross_k2", dsE, gen_cross(hd["n1"], hd["n2"], 2), (1, 1), "independent"),
                 ("EUR_F_window_k3", dsE, gen_window(segs, 3, 30), (3,), "joint")]
    grid = [("default", {})]
    grid += [(f"max_shift={v}", dict(max_shift=v)) for v in ((25, 100, 400) if not q else (25,))]
    grid += [(f"maf_tol={v}", dict(maf_tol=v)) for v in ((0.02, 0.05, 0.2) if not q else (0.02,))]
    if not q:
        grid += [("maf_match=rel,tol=0.25", dict(maf_match="rel", maf_tol=0.25)),
                 ("maf_match=bin", dict(maf_match="bin")),
                 ("exclusion=10", dict(exclusion=10)), ("exclusion=50", dict(exclusion=50)),
                 ("min_shift=50", dict(min_shift=50)), ("widen=True", dict(widen=True)),
                 ("maf_tol=0.02,widen=True", dict(maf_tol=0.02, widen=True))]
    for rname, ds, g, blocks, bsh in regs:
        for cname, kw in grid:
            res = calib(ds, g, n_sets=ns, n_targets=nt, seed=81, blocks=blocks, block_shift=bsh,
                        twin_kw=kw)
            res.pop("z_raw", None)
            recs.append(dict(regime=rname, config=cname, params=kw, **res))
            log(f"[Q5] {rname:16s} {cname:24s} found {res['mean_twins_found']:.2f} short "
                f"{res['frac_short']:.2f} none {res['frac_no_twin']:.3f} z_paired "
                f"{res['z_paired'].get('mean'):+.3f}/{res['z_paired'].get('sd'):.3f} rej "
                f"{res['z_paired'].get('rej05')}/{ns} {res['seconds']}s")
    # dense target sets: exclude_targets
    dense = []
    rng = np.random.default_rng(91)
    for N in ((200, 2000) if q else (200, 1000, 3000, 8000)):
        for k, g, blocks, bsh in ((3, gen_cross(hd["n1"], hd["n2"], 3), (1, 2), "independent"),
                                  (3, gen_window(segs, 3, 30), (3,), "joint")):
            T = draw_identifiable(dsE, g, N, rng)
            cover = np.unique(T).size / float(dsE.n_valid_cols)
            for ex in (True, False, "auto"):
                t0 = time.time()
                tr = tb(dsE, T, 8, blocks=blocks, block_shift=bsh, exclude_targets=ex)
                dense.append(dict(design="cross 1+2" if bsh == "independent" else "window W=30",
                                  n_targets=N, frac_loci_covered=cover, exclude_targets=ex,
                                  exclude_targets_used=tr.params.get("exclude_targets"),
                                  mean_twins_found=float(tr.n_found.mean()),
                                  frac_short=float(tr.shortfall.mean()),
                                  frac_no_twin=float(np.mean(tr.n_found == 0)),
                                  z_paired=tr.aggregate.get("z_paired"),
                                  z_rank=tr.aggregate.get("z_rank"),
                                  seconds=round(time.time() - t0, 2)))
                d = dense[-1]
                log(f"[Q5] dense {d['design']:12s} N={N:5d} cover {cover:.2f} exclude_targets={ex!s:5s}"
                    f" found {d['mean_twins_found']:.2f} none {d['frac_no_twin']:.3f} z {_fmt(d['z_paired'])}")
    # SELEX: targets on every position of a short read
    sel = []
    tf = "BARHL2_TCCAGT40NGAC_AI"
    dsS = hgsse.Dataset.from_numpy(ctx["selex"][tf]["bg_sub"], alphabet="DNA", reduction="onehot",
                                   missing="major", min_maf=0.05, compact=False)
    T = draw_identifiable(dsS, gen_window([(0, dsS.L)], 3, 6, c=dsS.c), 200, rng)
    for ex in (True, False, "auto"):
        tr = tb(dsS, T, 8, blocks=(3,), block_shift="joint", exclude_targets=ex, max_shift=int(dsS.L))
        sel.append(dict(tf=tf, n_targets=200, exclude_targets=ex,
                        mean_twins_found=float(tr.n_found.mean()),
                        frac_no_twin=float(np.mean(tr.n_found == 0))))
    # pool depth: default replacement pool vs deep pool (k = 4 under LD)
    pool = []
    g4 = gen_cross(hd["n1"], hd["n2"], 4)
    T = draw_identifiable(dsE, g4, 200, rng)
    for name, kw in (("default", {}), ("widen=True", dict(widen=True)),
                     ("widen=False", dict(widen=False))):
        tr = tb(dsE, T, 8, blocks=(2, 2), block_shift="independent", **kw)
        pool.append(dict(config=name, mean_twins_found=float(tr.n_found.mean()),
                         frac_short=float(tr.shortfall.mean())))
    trd = tb(dsE, T, DEEP, blocks=(2, 2), block_shift="independent")
    nf = np.isfinite(trd.twin_g2[:, :8]).sum(1)
    pool.append(dict(config=f"deep pool (n_twins={DEEP}, first 8)", mean_twins_found=float(nf.mean()),
                     frac_short=float(np.mean(nf < 8))))
    a = core().annotate_columns(dsE.bits, np.ascontiguousarray(g4(np.random.default_rng(5), 20000)),
                                False, 0)
    return dict(records=recs, dense=dense, selex=sel, pool=pool,
                k4_random_unidentifiable=float(np.mean(a["unidentifiable"])))


# =======================================================================================
# Q6: the selection-bias guard on real scan hits
# =======================================================================================
def q6(ctx, args):
    hd = ctx["human"]
    ds = dset(pad_chr(hd["H"][human_mask(hd, "EUR_F")], hd["n1"]))
    res = hgsse.scan(ds, hgsse.Topology.window(3, 30), top_k=200, exact_p=False,
                     n_threads=args.threads, device=args.device)
    out = []
    for how in ("twin_background(ds, res.hits)", "res.hits.twins(ds)",
                "twin_background(ds, res)", "twin_background(ds, hits.columns) [plain array]",
                "twin_background(ds, hits.columns, selected=True)"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            if how == "twin_background(ds, res.hits)":
                tr = cal.twin_background(ds, res.hits, 8, n_permutations=0)
            elif how == "res.hits.twins(ds)":
                tr = res.hits.twins(ds, n_permutations=0)
            elif how == "twin_background(ds, res)":
                tr = cal.twin_background(ds, res, 8, n_permutations=0)
            elif how.endswith("[plain array]"):
                tr = cal.twin_background(ds, np.asarray(res.hits.columns), 8, n_permutations=0,
                                         blocks=(3,))
            else:
                tr = cal.twin_background(ds, np.asarray(res.hits.columns), 8, n_permutations=0,
                                         blocks=(3,), selected=True)
        warned = any(issubclass(x.category, cal.TwinSelectionWarning) for x in w)
        warned_t = any(issubclass(x.category, cal.TwinTargetsWarning) for x in w)
        a = tr.aggregate
        out.append(dict(call=how, warned=warned, warned_targets=warned_t,
                        targets_prespecified=tr.params.get("targets_prespecified"),
                        selected=bool(tr.selected),
                        p_values_withheld=a.get("p_paired") is None and a.get("p_rank") is None,
                        aggregate_valid=a.get("valid"), z_paired=a.get("z_paired"),
                        z_rank=a.get("z_rank"), p_paired=a.get("p_paired"),
                        pooled_lambda_median=tr.pooled.get("lambda_median"),
                        pooled_lambda_q95=tr.pooled.get("lambda_q95"), n_targets=len(tr)))
        log(f"[Q6] {how:52s} warned={warned} withheld={out[-1]['p_values_withheld']} "
            f"z_paired={_fmt(a.get('z_paired'))} p_paired={a.get('p_paired')}")
    return out


# =======================================================================================
# Context and main
# =======================================================================================
SELEX_TFS = ["BARHL2_TCCAGT40NGAC_AI", "ATF7_TGGGCG30NCGT_AI"]


def msa_load(args):
    import msa_phylo
    man = msa_phylo.read_manifest()
    files = msa_phylo.MSA_FILES[:1] if args.quick else msa_phylo.MSA_FILES
    out = {}
    for fname in files:
        name = fname.replace(".a3m", "")
        fam = "_".join(name.split("_")[:3])
        qlen = int(man[fname]["query_len"])
        A = msa_phylo.load_a3m(fname, qlen)
        rows, cols, q_core = msa_phylo.clean_alignment(A)
        if args.quick:
            rs = np.random.default_rng(args.seed).choice(rows.size, size=min(1500, rows.size),
                                                         replace=False)
            rows = rows[np.sort(rs)]
        C = A[np.ix_(rows, cols)]
        cache = os.path.join(CACHE_DIR, f"twins_clade_{name}_{C.shape[0]}.npy")
        if os.path.exists(cache):
            lab = np.load(cache)
        else:
            t0 = time.time()
            ic = hs.identity_clusters(msa_phylo.aa_codes(C), 0.4)
            lab = hs.strata_from_groups(ic.labels, min_size=20, small="merge").labels
            np.save(cache, lab)
            log(f"  {name}: clade strata (identity 0.4) in {time.time() - t0:.1f} s")
        Cq, _ = msa_phylo.load_contacts(fam, qlen)
        out[name] = dict(C=C, core_cols=np.asarray(cols, np.int64), contacts=Cq, clade=lab,
                         q_core=q_core, M_raw=int(A.shape[0]), query_len=qlen)
        log(f"  {name}: clean {C.shape[0]} x {C.shape[1]}, {int(np.unique(lab).size)} clade strata, "
            f"{int(Cq.sum() // 2)} contacts")
    return out


def provenance():
    def git(*a):
        try:
            return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except Exception:  # pragma: no cover
            return None
    dirty = git("status", "--porcelain", "--", "python", "src")
    return dict(git_head=git("rev-parse", "HEAD"), engine_tree_dirty=bool(dirty),
                hgsse_version=hgsse.__version__, numpy=np.__version__)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-sets", type=int, default=500)
    ap.add_argument("--n-targets", type=int, default=200)
    ap.add_argument("--n-power", type=int, default=500)
    ap.add_argument("--reps-power", type=int, default=6)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--only", default=None, help="comma list of q1..q6,q4a..q4e")
    ap.add_argument("--skip", default="", help="comma list of sections to skip")
    ap.add_argument("--md-only", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--search", choices=("staged", "nearest"), default="staged",
                    help="twin search of every tb() draw (M10); 'nearest' writes to "
                         "results/twins_nearest[.quick].* unless --out is given")
    ap.add_argument("--previous", default=None,
                    help="JSON of an earlier run (e.g. the pre-M7.6b one); its key numbers are "
                         "stored as out['previous_run'] and compared in the write-up")
    args = ap.parse_args(argv)
    global SEARCH
    SEARCH = args.search
    q = args.quick
    args.top_k = args.top_k or (3000 if q else 20000)
    stem = args.out or os.path.join(
        RESULTS, "twins" + ("_nearest" if args.search == "nearest" else "")
        + (".quick" if q else ""))
    if args.md_only:
        with open(stem + ".json") as f:
            out = json.load(f)
        if args.previous:
            out["previous_run"] = previous_run(args.previous)
            with open(stem + ".json", "w") as f:
                json.dump(cal._clean_json(out), f, indent=1)
        write_md(out, stem + ".md")
        return
    os.makedirs(RESULTS, exist_ok=True)
    T0 = time.time()
    secs = ["q1", "q2", "q3", "q4a", "q4b", "q4c", "q4d", "q4e", "q5", "q6"]
    if args.only:
        secs = [s for s in secs if s in args.only.split(",")]
    secs = [s for s in secs if s not in args.skip.split(",")]
    if q and "q4e" in secs and not os.path.exists(HGDP_CACHE):
        secs.remove("q4e")
    ctx = dict(selex_tfs=SELEX_TFS)
    t0 = time.time()
    ctx["human"] = human_data(5000)
    need = set(secs)
    if need & {"q1", "q3", "q4b"}:
        ctx["sim"] = sim_data(q)
    if need & {"q1", "q2", "q4a"}:
        ctx["yeast"] = yeast_data()
        ctx["yeast_layout"] = yeast_layout(ctx["yeast"])
    if need & {"q1", "q4c", "q5"}:
        ctx["selex"] = selex_load(SELEX_TFS[:1] if q else SELEX_TFS, args)
    if need & {"q2", "q4d"}:
        ctx["msa"] = msa_load(args)
    load_seconds = round(time.time() - t0, 1)
    log(f"data loaded in {load_seconds} s")
    prev = {}
    if args.only and os.path.exists(stem + ".json"):
        with open(stem + ".json") as f:
            prev = json.load(f)
    out = dict(prev)
    if args.previous:
        out["previous_run"] = previous_run(args.previous)
    timing = dict(prev.get("meta", {}).get("section_seconds", {}))
    fns = dict(q1=q1, q2=q2, q3=q3, q4a=q4a, q4b=q4b, q4c=q4c, q4d=q4d, q4e=q4e, q5=q5, q6=q6)
    for s in secs:
        t0 = time.time()
        out[s] = fns[s](ctx, args)
        timing[s] = round(time.time() - t0, 1)
        log(f"== {s} done in {timing[s]} s")
        _write(out, stem, args, timing, load_seconds, T0)
    _write(out, stem, args, timing, load_seconds, T0)
    log(f"wrote {stem}.json and {stem}.md in {time.time() - T0:.1f} s")


def _write(out, stem, args, timing, load_seconds, T0):
    hd_meta = dict(regime="twins", script="validation/twins.py", argv=sys.argv[1:],
                   search=SEARCH,
                   quick=args.quick, device=args.device, threads=args.threads, seed=args.seed,
                   n_sets=100 if args.quick else args.n_sets,
                   n_targets=100 if args.quick else args.n_targets,
                   n_power=200 if args.quick else args.n_power,
                   reps_power=1 if args.quick else args.reps_power, top_k=args.top_k,
                   pad_loci_between_chromosomes=PAD, yeast_layout=f"every {YEAST_THIN}th marker + "
                   f"LD-pruned markers, chromosomes contiguous, {PAD_Y} invalid loci between them",
                   yeast_max_shift=YEAST_MAX_SHIFT, deep_pool=DEEP, clump_distance=CLUMP_D,
                   load_seconds=load_seconds, section_seconds=timing,
                   total_seconds_this_invocation=round(time.time() - T0, 1),
                   sum_section_seconds=round(sum(timing.values()), 1),
                   provenance=provenance())
    out["meta"] = hd_meta
    clean = cal._clean_json(out)
    with open(stem + ".json", "w") as f:
        json.dump(clean, f, indent=1)
    try:
        write_md(clean, stem + ".md")
    except Exception as e:  # the JSON is the record; a write-up bug must not lose it
        log(f"write_md failed: {e!r}")


# =======================================================================================
# Write-up (every number read from the JSON)
# =======================================================================================
def f_(x, nd=2):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, float):
        if not math.isfinite(x):
            return "n/a"
        if abs(x) >= 1000:
            return f"{x:,.0f}"
        return f"{x:.{nd}f}"
    return str(x)


def pc(x, nd=1):
    return "n/a" if x is None else f"{100 * x:.{nd}f}%"


def table(head, rows):
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    for r in rows:
        s += "| " + " | ".join(str(c) for c in r) + " |\n"
    return s


def zcell(z):
    if not z or "mean" not in z:
        return "n/a"
    mark = "" if z.get("gate") else " ✗"
    return f"{z['mean']:+.2f} / {z['sd']:.2f} / {z['rej05']} [{z['binom95'][0]}–{z['binom95'][1]}]{mark}"


def _mean(v):
    v = [x for x in v if x is not None and isinstance(x, (int, float)) and math.isfinite(x)]
    return float(np.mean(v)) if v else None


def _sd(v):
    v = [x for x in v if x is not None and isinstance(x, (int, float)) and math.isfinite(x)]
    return float(np.std(v, ddof=1)) if len(v) > 1 else None


def q1_verdict(r):
    g = {k: r[k].get("gate") for k in ("z_paired", "z_perm", "z_rank")}
    ok = [k for k, v in g.items() if v]
    bad = [k for k, v in g.items() if not v]
    return ok, bad


def md_q1(out, s):
    R = out.get("q1")
    if not R:
        return
    s.append("\n## Q1. Is the aggregate test calibrated on real nulls?\n")
    s.append(
        "Each row is `n_sets` independent random target sets of `n_targets` pre-specified tuples "
        "(drawn uniformly, kept if valid and identifiable — an ancillary property of the table, "
        "not its score), each tested against its own twins with `twin_background` defaults "
        "(n_twins = 8, max_shift max(200, 2 × span), maf_tol 0.1 absolute, exclusion 1, "
        "exclude_targets 'auto', widen 'auto', pool in rounds) except where stated. Cells give **mean / sd / number of one-sided 5 % rejections "
        "[binomial 95 % range]**; ✗ marks a gate failure (|mean| ≤ 0.2, sd 0.85–1.15, rejections "
        "inside the binomial range). Rank χ² tests the uniformity of each target's rank among 8 "
        "twins (targets with 8 twins, pooled over all sets; very many targets, so it detects small "
        "departures). Human cross-chromosome tuples use independent block shifts on chr21 | "
        f"{out['meta']['pad_loci_between_chromosomes']} invalid loci | chr22, so no twin crosses a "
        "chromosome. Yeast uses a contiguous layout ("
        f"{out['meta']['yeast_layout']}, max_shift {out['meta']['yeast_max_shift']}); SELEX uses "
        "onehot background reads with window(k, 6) targets, max_shift = read length and "
        "exclude_targets False (the targets cover every position).\n")
    rows = []
    for r in R:
        rows.append([r["regime"], r["k"], r.get("variant", ""), f_(r["M"]),
                     f"{r['n_sets']}×{r['n_targets']}", f_(r["mean_twins_found"]),
                     zcell(r["z_paired"]), zcell(r["z_perm"]), zcell(r["z_rank"]),
                     f_(r.get("rank_chi2_p"), 3), f_(r.get("rank_top_frac"), 3),
                     f_(r.get("pooled_lambda_q95_median")),
                     "yes" if r.get("gated") else "extra"])
    s.append(table(["regime", "k", "variant", "M", "sets×targets", "twins found",
                    "z_paired", "z_perm", "z_rank", "rank χ² p", "top-rank frac (1/9 = 0.111)",
                    "pooled twin λq95 (median over sets)", "gated"], rows))
    gated = [r for r in R if r.get("gated")]
    n_all = sum(1 for r in gated if r["gate_all"])
    by = {k: sum(1 for r in gated if r[k].get("gate")) for k in ("z_paired", "z_perm", "z_rank")}
    s.append(f"\n**Gate summary (gated rows: {len(gated)}).** All three statistics pass in "
             f"{n_all} of {len(gated)}; z_paired passes in {by['z_paired']}, z_perm in "
             f"{by['z_perm']}, z_rank in {by['z_rank']}.\n")
    fails = []
    for r in gated:
        ok, bad = q1_verdict(r)
        if bad:
            fails.append(f"{r['regime']} k={r['k']} ({r.get('variant')}): " + ", ".join(
                f"{b} (mean {r[b]['mean']:+.2f}, sd {r[b]['sd']:.2f}, {r[b]['rej05']} rejections, "
                f"range {r[b]['binom95'][0]}–{r[b]['binom95'][1]})" for b in bad))
    if fails:
        s.append("Failures:\n\n" + "\n".join(f"- {x}" for x in fails) + "\n")
    zp = [r["z_paired"]["mean"] for r in gated if "mean" in r["z_paired"]]
    zr = [r["z_rank"]["mean"] for r in gated if "mean" in r["z_rank"]]
    s.append(f"\nAcross gated rows the mean of z_paired averages {_mean(zp):+.3f} and that of "
             f"z_rank {_mean(zr):+.3f}. g2 contrasts are right-skewed, so the paired t-type "
             "statistic is shifted down and rejects too rarely in the upper tail; the "
             "randomisation (z_perm) and rank (z_rank) statistics do not rely on the contrast "
             "being symmetric.\n")
    ext = [r for r in R if not r.get("gated")]
    if ext:
        s.append("\n**Extra rows (not gated).** Pooled founders are not a homogeneous null "
                 "(population structure inflates every cross-chromosome tuple; pooled twin λq95 "
                 + ", ".join(f"k={r['k']} {r.get('variant')}: {f_(r['pooled_lambda_q95_median'])}"
                             for r in ext if r["regime"] == "human_FOUNDERS_cross")
                 + "), and dense windows are haplotype structure, not a null for g2 "
                 "(pooled twin λq95 " + ", ".join(
                     f"{r['regime']}: {f_(r['pooled_lambda_q95_median'])}" for r in ext
                     if r["regime"].endswith("window")) + "). The aggregate is a *relative* "
                 "test, so it can stay calibrated where g2 itself is not: "
                 + "; ".join(f"{r['regime']} k={r['k']} {r.get('variant')}: z_perm "
                             f"{r['z_perm'].get('mean', float('nan')):+.2f}/{r['z_perm'].get('sd', float('nan')):.2f}, "
                             f"z_rank {r['z_rank'].get('mean', float('nan')):+.2f}/{r['z_rank'].get('sd', float('nan')):.2f}, "
                             f"z_paired {r['z_paired'].get('mean', float('nan')):+.2f}/{r['z_paired'].get('sd', float('nan')):.2f}"
                             for r in ext) + ".\n")
    ys = [r for r in R if r["regime"].startswith("yeast") and r.get("rank_hist")]
    if ys:
        r = ys[0]
        h = r["rank_hist"]
        s.append(f"\n**Rank shape in yeast.** Rank uniformity is rejected in yeast (χ² p "
                 + ", ".join(f"{f_(x['rank_chi2_p'], 3)}" for x in ys)
                 + f") although ties are rare (tie fraction {f_(r['rank_tie_frac'], 4)} for "
                 f"{r['regime']} k={r['k']}). The histogram is hump-shaped: {h} (ranks 0–8). "
                 "Twins are shifted to both sides of the target along a chromosome with very long "
                 "LD, so on a smooth score landscape the target lies between its left and right "
                 "twins more often than chance: the target is the spatial centre of its twin set, "
                 "which breaks exchangeability. The aggregate means stay unbiased (the bias is "
                 "symmetric), but per-target empirical p-values are conservative at both ends.\n")


def md_q2(out, s):
    R = out.get("q2")
    if not R:
        return
    s.append("\n## Q2. Does twin rescaling calibrate hits where other nulls fail?\n")
    s.append(
        "Each scan keeps its asymptotic Bonferroni hits (≤ 0.05 over `n_evaluated`, capped at "
        f"top_k = {f_(out['meta']['top_k'])}; `+` = cap reached), clumps them (greedy, "
        f"{out['meta']['clump_distance']} loci) and counts the **index hits** that stay "
        "Bonferroni-significant under each correction: `local` = the scan's site-side stratified "
        "local null (`local_null=True`); `twins` = χ²₁ at g2 / λq95 of the pooled twins of the "
        "index hits (`rescaled_log10_p`, library defaults: n_twins 8, `selected=True`); "
        "`twins deep` = the same with a deep replacement pool (first 8 identifiable of "
        f"{out['meta']['deep_pool']} drawn, a cross-check of the library pool); `F` = per-hit F(1, n) test against its own "
        "twins. Rows with strata are a separate stratified scan (`strata=`), whose index hits are "
        "rescaled by stratified twins (`strata=` passed to the twins). Yeast cannot be stratified "
        "by tetrad (strata of ≤ 4 samples; validation/results/yeast.md), so the remedy row there "
        "is one segregant per true tetrad. Human pooled = all 2,590 founders, chr21 × chr22, "
        "super-population strata; alignments = cleaned alignments (core columns, near-complete "
        "rows; validation/msa_phylo.py) with clade strata from identity clusters at 0.4 "
        "(twins: max_shift = L and widen=True, set explicitly as in the first run).\n")
    rows = []
    for r in R:
        t = r["twins"]
        d, dd = t.get("default", {}), t.get("deep", {})
        rows.append([r["regime"], r["k"], r["strata"], f_(r["n_evaluated"]),
                     f"{f_(r['n_bonf'])}{'+' if r['truncated'] else ''}", f_(r["n_index"]),
                     f_(r.get("n_index_local")), f_(d.get("n_survive_rescaled")),
                     f_(dd.get("n_survive_rescaled")), f_(d.get("n_survive_f")),
                     f_(d.get("lambda_q95")), f_(dd.get("lambda_q95")),
                     f_(d.get("mean_twins_found")), f_(dd.get("mean_twins_found")),
                     f_(dd.get("n_pooled_twins")), f_(r.get("lambda_gc"))])
    s.append(table(["regime", "k", "strata", "n_evaluated", "Bonf hits", "index hits",
                    "local", "twins", "twins deep", "F", "twin λq95", "twin λq95 deep",
                    "twins found", "twins found deep", "pooled twins (deep)", "scan λgc"], rows))
    # per-regime verdicts
    s.append("\n**Per regime.**\n")
    by = {}
    for r in R:
        by.setdefault((r["regime"], r["k"]), {})[r["strata"]] = r
    for (reg, k), d in by.items():
        p = d.get("none")
        if p is None:
            continue
        tw = p["twins"].get("deep", {}).get("n_survive_rescaled")
        line = (f"- {reg} k={k}: plain {f_(p['n_index'])} index hits; local null leaves "
                f"{f_(p.get('n_index_local'))}; twins leave {f_(tw)} (λq95 "
                f"{f_(p['twins'].get('deep', {}).get('lambda_q95'))})")
        st = [v for kk, v in d.items() if kk != "none"]
        if st:
            v = st[0]
            line += (f"; {v['strata']} strata: {f_(v['n_index'])} index hits, local "
                     f"{f_(v.get('n_index_local'))}, strata + twins "
                     f"{f_(v['twins'].get('deep', {}).get('n_survive_rescaled'))}")
        s.append(line + ".\n")


def md_q3(out, s):
    Q = out.get("q3")
    if not Q:
        return
    s.append("\n## Q3. Local background inside LD: do twins separate tuples that exceed their "
             "local haplotype background?\n")
    ld = Q["ld"]
    s.append("Dense windows (k = 3, W = 30; k = 4, W = 20) on EUR founders (subsampled by "
             "individual to the simulated sample size) and on the neutral coalescent OOA_EUR "
             "simulation of validation/coalescent.py (zero epistasis, so every hit is haplotype "
             "structure and the right local background should leave ≈ 0 Bonferroni survivors). "
             "LD: " + "; ".join(
                 f"{n}: tuner.ld_decay length {v['decay_length']} loci (reached {v['reached']}), "
                 f"mean r² < 0.1 from lag {v.get('lag_r2_below_0.1')}, < 0.05 from lag "
                 f"{v.get('lag_r2_below_0.05')}" for n, v in ld.items()) + ". Twins are drawn for "
             "the clumped Bonferroni index hits with a deep pool and with the library defaults "
             "(`default` columns). Survivors: "
             "`rescaled` = Bonferroni after dividing g2 by the pooled twin λq95; `F` = per-hit "
             "F(1, n) test against its own twins, Bonferroni over n_evaluated.\n")
    rows = []
    for r in Q["records"]:
        d, dd = r.get("deep", {}), r.get("default", {})
        rows.append([r["source"], r["k"], r["config"], r.get("kind"), f_(r.get("n_index")),
                     f_(dd.get("mean_twins_found")), f_(d.get("mean_twins_found")),
                     f_(d.get("lambda_q95")), f_(d.get("n_survive_rescaled")),
                     f_(dd.get("n_survive_rescaled")), f_(d.get("n_survive_f")),
                     f_(r.get("r2_inside_hits_mean"), 3), f_(r.get("r2_inside_twins_mean"), 3)])
    s.append(table(["data", "k", "twin config", "kind", "index hits", "twins found (default)",
                    "twins found (deep)", "pooled twin λq95", "survivors rescaled",
                    "survivors rescaled (default pool)", "survivors F", "mean r² inside hits",
                    "mean r² inside their twins"], rows))
    sim = [r for r in Q["records"] if r["source"].startswith("sim") and r.get("deep")]
    real = [r for r in Q["records"] if r["source"].startswith("real") and r.get("deep")]
    if sim:
        mx = max(sim, key=lambda r: r["deep"].get("n_survive_rescaled") or 0)
        mn = min(sim, key=lambda r: r["deep"].get("n_survive_rescaled") if r["deep"].get("n_survive_rescaled") is not None else 1e9)
        k3s = [r for r in sim if r["k"] == 3]
        k3r = [r for r in real if r["k"] == 3]
        s.append(
            f"\n**Answer.** On the neutral simulation the twins leave between "
            f"{f_(mn['deep'].get('n_survive_rescaled'))} ({mn['config']}, k={mn['k']}) and "
            f"{f_(mx['deep'].get('n_survive_rescaled'))} ({mx['config']}, k={mx['k']}) of its "
            f"index hits significant after pooled rescaling, against ≈ 0 expected; at k = 3 the "
            f"neutral simulation keeps " + ", ".join(
                f"{r['deep'].get('n_survive_rescaled')}/{r['n_index']} ({r['config']})" for r in k3s)
            + " and the real founders " + ", ".join(
                f"{r['deep'].get('n_survive_rescaled')}/{r['n_index']} ({r['config']})" for r in k3r)
            + ". **Twins drawn from the same region do not provide a usable local background "
            "inside LD**: pooled rescaling cannot separate neutral haplotype terms from anything "
            "else. The per-hit F test is far stricter (simulation: " + ", ".join(
                f"{r['deep'].get('n_survive_f')}" for r in k3s) + " survivors at k = 3; real: "
            + ", ".join(f"{r['deep'].get('n_survive_f')}" for r in k3r) + "), but it is still "
            "not at the nominal ≈ 0 on the neutral data for the wider configurations, and with "
            "8 twins it has almost no power for anything below an extreme ratio. What the "
            "survivors are: hit tuples carry less LD inside the tuple than their twins (mean r² "
            + ", ".join(f"{r['source']} {r['config']}: {f_(r.get('r2_inside_hits_mean'), 3)} vs "
                        f"{f_(r.get('r2_inside_twins_mean'), 3)}" for r in (k3s[2:3] + k3r[2:3]))
            + "): k = 3 terms are large where three sites are in moderate, unequal LD (an "
            "identifiable table with a strong haplotype pattern), whereas a random shift of the "
            "same geometry lands on tuples of typical LD. Twins match geometry, neighbourhood "
            "and per-site MAF, not the LD pattern inside the tuple, which is exactly what "
            "generates the neutral k = 3 terms. Moving twins beyond the LD decay length does not "
            "help: survivors do not fall (" + ", ".join(
                f"{r['config']}: {r['deep'].get('n_survive_rescaled')}" for r in k3s) + ").\n")


def md_q4a(out, s):
    R = out.get("q4a")
    if not R:
        return
    s.append("\n## Q4a. Power from real backgrounds: planted weak XORs, aggregate z by n_twins\n")
    s.append(
        f"Per replicate, {out['meta']['n_power']} pre-specified identifiable tuples (sites at least "
        "3 loci apart across targets) receive a planted k-way XOR (`synth.plant_xor`, "
        "eps_mode='added', on_infeasible='clip', parity drawn at random) that moves each "
        "table by D (eps = D·2^k/M; D = 0 is the unplanted control on the same targets). "
        "Twins: deep pool, first n of each target (the library's nested twins); `library n=8` "
        "is the plain library call. Curves are means over "
        f"{out['meta']['reps_power']} replicates (independent target sets). The synthetic "
        "reference (docs/STATISTICS.md) is z_paired 8.33 → 10.66 from 1 to 8 twins, i.e. "
        "1.28×; the ceiling for a pure-noise target with an exchangeable, uncorrelated "
        "background is √(2/(1+1/8)) = 1.33×.\n")
    agg = {}
    for r in R:
        agg.setdefault((r["regime"], r["D"]), []).append(r)
    rows = []
    gains = []
    for (reg, D), rs in agg.items():
        zc = {n: _mean([x["curve"][str(n)]["z_paired"] for x in rs]) for n in N_TWINS_CURVE}
        zr = {n: _mean([x["curve"][str(n)]["z_rank"] for x in rs]) for n in N_TWINS_CURVE}
        zp = {n: _mean([x["curve"][str(n)]["z_perm"] for x in rs]) for n in N_TWINS_CURVE}
        sdc = {n: _mean([x["curve"][str(n)]["sd_contrast"] for x in rs]) for n in (1, 8)}
        # a ratio is only meaningful when the one-twin z is clearly away from 0
        g = zc[8] / zc[1] if D > 0 and zc[1] is not None and zc[1] >= 1 else None
        gr = zr[8] / zr[1] if D > 0 and zr[1] is not None and zr[1] >= 1 else None
        gains.append(dict(reg=reg, D=D, g=g, gr=gr, rs=rs, zc=zc, zr=zr))
        rows.append([reg, rs[0]["background"], D, f_(rs[0]["eps"], 4), len(rs),
                     f_(_mean([x["mean_target_g2"] for x in rs])),
                     f_(_mean([x["n_targets_bonferroni_over_targets"] for x in rs]), 1),
                     " → ".join(f_(zc[n]) for n in N_TWINS_CURVE),
                     f_(g), " → ".join(f_(zr[n]) for n in N_TWINS_CURVE), f_(gr),
                     f_(zp[1]) + " → " + f_(zp[8]),
                     f_(sdc[1] / sdc[8] if sdc[1] and sdc[8] else None),
                     f_(_mean([x["var"].get("icc_twins") for x in rs]), 3),
                     f_(_mean([x["var"].get("corr_target_twin1") for x in rs]), 3),
                     f_(_mean([x["library_n8"]["z_paired"] for x in rs])),
                     f_(_mean([x["library_n8"]["mean_twins_found"] for x in rs]), 1),
                     f_(_sd([x["curve"]["8"]["z_paired"] for x in rs]))])
    s.append(table(["regime", "background", "D", "eps", "reps", "mean target g2",
                    "targets Bonf over targets (mean)", "z_paired n = 1 → 2 → 4 → 8 → 16",
                    "gain 8/1", "z_rank n = 1 → … → 16", "gain 8/1 (rank)", "z_perm 1 → 8",
                    "sd contrast 1/8", "ICC of twin means", "corr(target, twin)",
                    "library n=8 z_paired", "library twins found", "sd of z(8) over reps"],
                   rows))
    pos = [x for x in gains if x["D"] > 0 and x["g"] is not None]
    if pos:
        s.append("\n**n_twins curves.** The 1 → 8 gain in z_paired with real backgrounds is "
                 + ", ".join(f"{x['reg']} D={x['D']}: {f_(x['g'])}×" for x in pos)
                 + " (synthetic 1.28×; ratios shown only where the one-twin z ≥ 1). For z_rank it is " + ", ".join(
                     f"{x['reg']} D={x['D']}: {f_(x['gr'])}×" for x in pos if x["gr"])
                 + ". The rank statistic gains more because with one twin it is a sign test "
                 "(each target either beats its twin or not) and a finer rank uses the extra "
                 "twins directly. The paired-mean gain is bounded by √(2/(1+1/n)) and falls "
                 "further when the target's own variance (sampling noise plus the planted "
                 "signal's spread) dominates the twin variance, or when twins are correlated with "
                 "the target (twins nearby in LD).\n")
        null = [x for x in gains if x["D"] == 0]
        s.append("\n**Unplanted controls (D = 0)**: mean z_paired at n = 8 over replicates "
                 + ", ".join(f"{x['reg']}: {f_(x['zc'][8])} (sd {f_(_sd([r['curve']['8']['z_paired'] for r in x['rs']]))})"
                             for x in null)
                 + "; z_rank " + ", ".join(f"{x['reg']}: {f_(x['zr'][8])}" for x in null) + ".\n")


def md_q4b(out, s):
    R = out.get("q4b")
    if not R:
        return
    s.append("\n## Q4b. Split-half: targets selected in one half, tested against twins in the "
             "other\n")
    s.append("Founders are split by individual (both haplotypes of a person in the same half). "
             "Window design: up to 300 clumped Bonferroni index hits of a k = 3, W = 30 scan in "
             "half A; cross-chromosome designs: the 300 strongest clumped hits of half A (a null "
             "design: there are no Bonferroni hits). Targets are tested in half B with "
             "`selected=False` (valid: the selection used other individuals). The same window "
             "analysis on the neutral coalescent is the control.\n")
    rows = []
    for r in R:
        rows.append([r["source"], r["split"], r["design"], r["k"], f_(r["n_targets"]),
                     f_(r.get("frac_distinct_sites")), f_(r.get("max_site_reuse")),
                     f_(r.get("z_paired")), f_(r.get("z_perm")), f_(r.get("z_rank")),
                     f_(r.get("z_paired_n1")), pc(r.get("frac_p05_in_B")),
                     pc(r.get("frac_beat_all_8")), f_(r.get("pooled_lambda_q95_B"))])
    s.append(table(["data", "split", "design", "k", "targets", "distinct-site fraction",
                    "max reuse of a site", "z_paired", "z_perm", "z_rank", "z_paired (1 twin)",
                    "targets p < 0.05 in B", "targets beating all 8 twins", "pooled twin λq95 (B)"],
                   rows))
    win_r = [r for r in R if r["design"] == "window" and r["source"].startswith("real")]
    win_s = [r for r in R if r["design"] == "window" and r["source"].startswith("sim")]
    cr = [r for r in R if r["design"] == "cross"]
    if win_r and win_s:
        s.append(f"\nWindow hits replicate against their twins in the other half on real data "
                 f"(z_paired {f_(_mean([r['z_paired'] for r in win_r]))}, z_rank "
                 f"{f_(_mean([r['z_rank'] for r in win_r]))}) **and equally on the neutral "
                 f"simulation** (z_paired {f_(_mean([r['z_paired'] for r in win_s]))}, z_rank "
                 f"{f_(_mean([r['z_rank'] for r in win_s]))}). Split-half replication against "
                 "twins measures replicable haplotype structure; it does not distinguish "
                 "epistasis from it.\n")
    if cr:
        zz = [r["z_paired"] for r in cr]
        zrk = [r["z_rank"] for r in cr]
        s.append(f"\nIn the null cross-chromosome design the aggregate z over {len(cr)} split × "
                 f"design runs has mean {f_(_mean(zz))} and sd {f_(_sd(zz))} (z_paired), mean "
                 f"{f_(_mean(zrk))} and sd {f_(_sd(zrk))} (z_rank). Selected hit lists reuse "
                 f"sites (distinct-site fraction "
                 f"{f_(min(r['frac_distinct_sites'] for r in cr))}–{f_(max(r['frac_distinct_sites'] for r in cr))}, "
                 f"a single site in up to {max(r['max_site_reuse'] for r in cr)} targets), so the "
                 "targets are not independent and the aggregate z is over-dispersed, as "
                 "docs/STATISTICS.md warns for overlapping targets.\n")


def md_q4c(out, s):
    R = out.get("q4c")
    if not R:
        return
    s.append("\n## Q4c. SELEX: motif positions against twins outside the motif\n")
    s.append("Selected (fg) and background (bg) reads are de-duplicated, aligned on the core "
             "PWM of truth.json (best site ≥ 0.7 of the maximum log-odds, either strand) and cut "
             "to motif ± flank windows lying entirely inside the read. Targets: every k-subset of "
             "motif positions × valid onehot channels (min_maf 0.01: at 0.05 almost no motif "
             "channel of selected reads is valid); twins: joint shifts, exclude_targets=True "
             "(every motif locus is a target locus, so twins fall outside the motif), widen=True, "
             "deep pool.\n")
    rows = []
    for r in R:
        rows.append([r["tf"].split("_")[0], r["reads"], r.get("k", "–"), f_(r.get("n_aligned")),
                     f_(r.get("n_valid_motif_channels")), f_(r.get("n_targets")),
                     f_(r.get("n_used")), f_(r.get("mean_twins_found")),
                     f_(r.get("frac_twin_sites_in_motif")), f_(r.get("z_paired")),
                     f_(r.get("z_rank")), f_(r.get("median_ratio")), r.get("skipped", "")])
    s.append(table(["TF", "reads", "k", "aligned reads", "valid motif channels", "targets",
                    "used", "twins found", "twin sites in motif", "z_paired", "z_rank",
                    "median target/twin g2", "skipped"], rows))
    s.append("\nThis design is not informative here, for two reasons visible in the table: "
             "(1) in selected reads the motif positions are nearly fixed, so few motif channels "
             "pass even a 1 % frequency filter and the frequency-matched twins outside the motif "
             "are scarce; (2) aligning reads on a PWM threshold selects reads by an additive "
             "score over the motif positions, which by itself creates dependence among those "
             "positions — background reads aligned the same way show it (bg rows), with no "
             "binding selection at all. A usable SELEX target set needs the anchor to be chosen "
             "independently of the positions tested (for example, align on one half of the "
             "motif and test the other half).\n")


def md_q4d(out, s):
    R = out.get("q4d")
    if not R:
        return
    s.append("\n## Q4d. Residue contacts as targets on the cleaned alignments\n")
    s.append("Targets: contacting pairs (either fold, sequence separation ≥ 6, both columns "
             "valid) and contact triples (3-cliques) of the cleaned alignments; control: "
             "non-contacting pairs with the same column offsets. Twins: joint shifts (same "
             "column offset), max_shift 50, exclude_targets False (contacts cover most columns), "
             "deep pool, with and without clade strata.\n")
    rows = []
    for r in R:
        rows.append([r["family"], r["targets"], r.get("strata", "–"), f_(r.get("n_targets")),
                     f_(r.get("n_used")), f_(r.get("mean_twins_found")),
                     f_(r.get("frac_twins_also_contacts")), f_(r.get("z_paired")),
                     f_(r.get("z_paired_n1")), f_(r.get("z_perm")), f_(r.get("z_rank")),
                     f_(r.get("pooled_lambda_q95")), r.get("skipped", "")])
    s.append(table(["family", "targets", "strata", "n", "used", "twins found",
                    "twins that are contacts", "z_paired", "z_paired (1 twin)", "z_perm",
                    "z_rank", "pooled twin λq95", "skipped"], rows))
    cp = [r for r in R if r.get("targets") == "contact pairs" and r.get("z_rank") is not None]
    ct = [r for r in R if r.get("targets") == "contact triples" and r.get("z_rank") is not None]
    nc = [r for r in R if r.get("targets", "").startswith("non-contact") and r.get("z_rank") is not None]
    if cp:
        s.append("\nContact pairs: z_rank " + ", ".join(
            f"{r['family'].split('_')[2]} {r['strata']}: {f_(r['z_rank'])}" for r in cp)
            + ". Non-contact controls: z_rank " + ", ".join(
            f"{r['family'].split('_')[2]} {r['strata']}: {f_(r['z_rank'])}" for r in nc)
            + ". Contact triples: z_rank " + ", ".join(
            f"{r['family'].split('_')[2]} {r['strata']}: {f_(r['z_rank'])}" for r in ct) + ".\n")


def md_q4e(out, s):
    Q = out.get("q4e")
    if not Q:
        return
    s.append("\n## Q4e. Cross-cohort replication: 1000 Genomes founders → HGDP chr21\n")
    gc = Q["genotype_concordance"]
    s.append(f"HGDP chr21 was streamed up to the end of the 1000 Genomes slice "
             f"({Q['stream_seconds']:.0f} s). Of the {Q['n_g1k_chr21']:,} chr21 SNPs of the slice, "
             f"{Q['n_pos_hit']:,} positions occur in HGDP, {Q['n_allele_mismatch']} with different "
             f"REF/ALT (dropped) and {Q['n_dup_positions']} duplicated, leaving {Q['n_matched']:,} "
             f"matched SNPs (FILTER: {Q['filter_counts']}). Encoding: {Q['encoding']}; SNPs with "
             f"> 10 % missing calls in an arm are invalid ({pc(Q['frac_snps_dropped_missing'])}), "
             "other missing calls are imputed to the major class. **Sample overlap**: "
             f"{len(Q['id_overlap'])} shared sample IDs; carrier concordance of each HGDP genome "
             f"with its closest 1000 Genomes individual on {gc['n_snps']:,} SNPs has quantiles "
             f"(min, median, 99 %, max) {gc['max_per_hgdp_sample_quantiles']}, with "
             f"{gc['n_hgdp_samples_ge_0_95']} ≥ 0.95, so no HGDP genome duplicates a 1000 Genomes "
             f"one. Arms: HGDP EUROPE (M = {Q['hgdp_M']['EUROPE']}) unstratified, and all HGDP "
             f"(M = {Q['hgdp_M']['ALL_strata']}) with region × library_type strata. Targets: up to "
             "300 clumped Bonferroni index hits of a chr21 window scan of 1000 Genomes founders "
             "(EUR founders, or all founders with super-population strata), mapped by position "
             "and alleles (window geometry in HGDP loci is kept; twins are joint shifts in the "
             "HGDP layout); `selected=False` is valid because the selection used another cohort.\n")
    rows = []
    for r in Q["records"]:
        rows.append([r["discovery"], r["k"], f_(r["n_index_1000G"]), f_(r["n_mapped"]),
                     r["replication"], f_(r["M_hgdp"]), r["hgdp_strata"], f_(r["n_targets"]),
                     f_(r.get("mean_twins_found")), f_(r.get("z_paired")), f_(r.get("z_perm")),
                     f_(r.get("z_rank")), f_(r.get("z_paired_n1")), pc(r.get("frac_p05_hgdp"))])
    s.append(table(["discovery", "k", "1000G index hits", "mapped", "replication", "M",
                    "HGDP strata", "targets", "twins found", "z_paired", "z_perm", "z_rank",
                    "z_paired (1 twin)", "targets p < 0.05 in HGDP"], rows))
    s.append("\n**Null control in HGDP** (random window targets, deep pool, 8 twins):\n\n")
    rows = [[c["arm"], c["k"], f"{c['n_sets']}×{c['n_targets']}", zcell(c["z_paired"]),
             zcell(c["z_perm"]), zcell(c["z_rank"]), f_(c["mean_twins_found"])]
            for c in Q["null_control"]]
    s.append(table(["arm", "k", "sets×targets", "z_paired", "z_perm", "z_rank", "twins found"],
                   rows))
    s.append("\n1000 Genomes window hits beat their HGDP twins by a wide margin, as the "
             "split-half hits did (Q4b). On the neutral coalescent the same kind of target "
             "replicates as strongly, so this is replication of shared haplotype structure "
             "across cohorts, not evidence of epistasis. The random-target null control in HGDP "
             "is itself shifted downwards (means above), so the HGDP layout (sparse SNPs, "
             "strong haplotype structure) is not a calibrated background either; the replication "
             "z values are far beyond that bias but carry the same interpretation.\n")


def md_q5(out, s):
    Q = out.get("q5")
    if not Q:
        return
    s.append("\n## Q5. Tuning on real frequency spectra\n")
    s.append("One parameter at a time around the defaults, the same target sets for every "
             "configuration of a regime (seeded), EUR founders. Cells: mean / sd / rejections "
             "[range] over the sets.\n")
    rows = []
    for r in Q["records"]:
        rows.append([r["regime"], r["config"], f_(r["mean_twins_found"]), pc(r["frac_short"]),
                     pc(r["frac_no_twin"]), zcell(r["z_paired"]), zcell(r["z_perm"]),
                     zcell(r["z_rank"]), f_(r.get("pooled_lambda_q95_median")),
                     f_(r["seconds"], 1)])
    s.append(table(["regime", "config", "twins found", "short", "none", "z_paired", "z_perm",
                    "z_rank", "pooled twin λq95", "s"], rows))
    s.append("\n**Dense target sets and `exclude_targets`** (one set each; z is a single draw):\n\n")
    rows = [[d["design"], f_(d["n_targets"]), pc(d["frac_loci_covered"]), f_(d["exclude_targets"]),
             f_(d["mean_twins_found"]), pc(d["frac_short"]), pc(d["frac_no_twin"]),
             f_(d["z_paired"]), f_(d["z_rank"])] for d in Q["dense"]]
    s.append(table(["design", "targets", "valid loci covered by targets", "exclude_targets",
                    "twins found", "short", "no twin", "z_paired", "z_rank"], rows))
    au = [d for d in Q["dense"] if d["exclude_targets"] == "auto"]
    if au:
        s.append("\n`exclude_targets='auto'` resolved to " + ", ".join(
            f"{f_(d.get('exclude_targets_used'))} ({d['design']}, {f_(d['n_targets'])} targets, "
            f"{pc(d['frac_loci_covered'])} of loci)" for d in au) + ".\n")
    s.append("\nSELEX background, 200 window targets on a " + "40-position read: " + "; ".join(
        f"exclude_targets={x['exclude_targets']}: {f_(x['mean_twins_found'])} twins found, "
        f"{pc(x['frac_no_twin'])} with none" for x in Q["selex"]) + ".\n")
    s.append(f"\n**Replacement pool** (EUR founders, k = 4 2+2 cross-chromosome, "
             f"{pc(Q['k4_random_unidentifiable'])} of random tuples unidentifiable): " + "; ".join(
                 f"{x['config']}: {f_(x['mean_twins_found'])} twins found, {pc(x['frac_short'])} short"
                 for x in Q["pool"]) + ".\n")


def md_q6(out, s):
    R = out.get("q6")
    if not R:
        return
    s.append("\n## Q6. The selection-bias guard on real scan hits\n")
    s.append("Top 200 hits of a k = 3, W = 30 window scan of EUR founders, passed to the twins "
             "in five ways.\n")
    rows = [[r["call"], f_(r["warned"]), f_(r.get("warned_targets")), f_(r["p_values_withheld"]),
             f_(r["z_paired"]), f_(r["z_rank"]),
             "None" if r["p_paired"] is None else f_(r["p_paired"], 3),
             f_(r["pooled_lambda_median"]), f_(r["pooled_lambda_q95"])] for r in R]
    s.append(table(["call", "TwinSelectionWarning", "TwinTargetsWarning", "aggregate p withheld",
                    "z_paired", "z_rank", "p_paired", "pooled λ median", "pooled λq95"], rows))
    arr = [r for r in R if r["call"].endswith("[plain array]")]
    txt = ""
    if arr:
        a = arr[0]
        txt = (f"When the hit columns are passed as a plain array (`selected=None` treats arrays "
               f"as pre-specified) the selection guard does not fire and z_paired = "
               f"{f_(a['z_paired'])} comes with p = {f_(a['p_paired'], 3)}; since M7.6b that call "
               + ("emits a `TwinTargetsWarning` (`params['targets_prespecified'] = "
                  f"{a.get('targets_prespecified')!r}`)" if a.get("warned_targets") else
                  "should emit a `TwinTargetsWarning`, **but none was recorded here**")
               + ". It remains the easiest way to misuse the aggregate test.")
    s.append("\nThe guard fires for every hit object (Hits, ScanResult, `hits.twins`) and for "
             "`selected=True`. " + txt + "\n")


def key_numbers(out):
    """Headline numbers of a run, for comparing runs made with different library defaults."""
    kn = {}
    q1 = out.get("q1") or []
    gated = [r for r in q1 if r.get("gated")]
    kn["q1_gate_counts"] = {k: sum(1 for r in gated if r[k].get("gate"))
                            for k in ("z_paired", "z_perm", "z_rank")}
    kn["q1_n_gated"] = len(gated)
    kn["q1_rows"] = [dict(regime=r["regime"], k=r["k"], variant=r.get("variant"),
                          gated=r.get("gated"), twins_found=r.get("mean_twins_found"),
                          z_rank=r["z_rank"].get("mean"), z_rank_sd=r["z_rank"].get("sd"),
                          z_rank_rej=r["z_rank"].get("rej05"),
                          z_rank_gate=r["z_rank"].get("gate"),
                          z_perm_gate=r["z_perm"].get("gate"),
                          z_paired_gate=r["z_paired"].get("gate")) for r in q1]
    agg = {}
    for r in out.get("q4a") or []:
        agg.setdefault((r["regime"], r["D"]), []).append(r)
    q4 = []
    for (reg, D), rs in agg.items():
        def m(stat, n):
            return _mean([x["curve"][str(n)][stat] for x in rs])
        zr1, zr8, zp1, zp8 = m("z_rank", 1), m("z_rank", 8), m("z_paired", 1), m("z_paired", 8)
        q4.append(dict(regime=reg, D=D, z_rank_1=zr1, z_rank_8=zr8, z_paired_1=zp1, z_paired_8=zp8,
                       gain_rank=zr8 / zr1 if D > 0 and zr1 and zr1 >= 1 else None,
                       gain_paired=zp8 / zp1 if D > 0 and zp1 and zp1 >= 1 else None,
                       library_n8_z_rank=_mean([x["library_n8"].get("z_rank") for x in rs]),
                       library_n8_twins_found=_mean([x["library_n8"]["mean_twins_found"]
                                                     for x in rs])))
    kn["q4a"] = q4
    kn["q2"] = [dict(regime=r["regime"], k=r["k"], strata=r["strata"], n_index=r["n_index"],
                     survive_default=(r["twins"].get("default") or {}).get("n_survive_rescaled"),
                     found_default=(r["twins"].get("default") or {}).get("mean_twins_found"),
                     survive_deep=(r["twins"].get("deep") or {}).get("n_survive_rescaled"),
                     lambda_q95_default=(r["twins"].get("default") or {}).get("lambda_q95"))
                for r in out.get("q2") or []]
    kn["q3"] = [dict(source=r["source"], k=r["k"], config=r["config"], n_index=r.get("n_index"),
                     survive_default=(r.get("default") or {}).get("n_survive_rescaled"),
                     found_default=(r.get("default") or {}).get("mean_twins_found"),
                     survive_deep=(r.get("deep") or {}).get("n_survive_rescaled"))
                for r in (out.get("q3") or {}).get("records", [])]
    q5 = out.get("q5") or {}
    kn["q5_pool"] = q5.get("pool")
    kn["q5_dense"] = [dict(design=d["design"], n_targets=d["n_targets"],
                           exclude_targets=d["exclude_targets"],
                           twins_found=d["mean_twins_found"], frac_no_twin=d["frac_no_twin"])
                      for d in q5.get("dense", [])]
    kn["q4d"] = [dict(family=r["family"], targets=r["targets"], strata=r.get("strata"),
                      z_rank=r.get("z_rank"), twins_found=r.get("mean_twins_found"))
                 for r in out.get("q4d") or []]
    return kn


def previous_run(path):
    with open(path) as f:
        old = json.load(f)
    m = old.get("meta", {})
    return dict(path=os.path.relpath(path, REPO) if path.startswith(REPO) else os.path.basename(path),
                git_head=(m.get("provenance") or {}).get("git_head"), quick=m.get("quick"),
                key_numbers=key_numbers(old))


def md_changes(out, s):
    P = out.get("previous_run")
    if not P:
        return
    old, new = P["key_numbers"], key_numbers(out)
    s.append("\n## Changes since the M7.6b run\n")
    s.append(f"The previous run (git {str(P.get('git_head'))[:9]}, M7.6b defaults: "
             "`widen='auto'` = levels ((2, 1), (2, 2), (4, 4)) at k ≥ 3, i.e. the shift range "
             "and the MAF tolerance doubled, then both ×4) is compared with this one (M7.10: "
             "`widen='auto'` widens only the shift range at k ≥ 4, levels ((2, 1), (4, 1), "
             "(8, 1), (16, 1)); at k = 3 the same followed by (16, 2), (16, 4) as a last resort "
             "for short sequences; nothing else changed in the library). The script changed in "
             "two places: the yeast layout pads chromosomes with 500 invalid loci (was 130, "
             "below the widened shift range) and Q1 adds an EUR k = 4 row with `widen=True` "
             "(the M7.6b levels; not gated). The comparison with the pre-M7.6b run is in the "
             "git history of this file. Old numbers are read from `previous_run.key_numbers` "
             "in the JSON.\n")
    # Q1
    og, ng = old["q1_gate_counts"], new["q1_gate_counts"]
    s.append(f"\n**Q1 gate counts** (gated rows {old['q1_n_gated']} → {new['q1_n_gated']}): "
             f"z_rank {og['z_rank']} → {ng['z_rank']}, z_perm {og['z_perm']} → {ng['z_perm']}, "
             f"z_paired {og['z_paired']} → {ng['z_paired']}.\n\n")
    ob = {(r["regime"], r["k"], r["variant"]): r for r in old["q1_rows"]}
    rows = []
    for r in new["q1_rows"]:
        o = ob.get((r["regime"], r["k"], r["variant"]), {})
        rows.append([r["regime"], r["k"], r["variant"], "yes" if r["gated"] else "extra",
                     f"{f_(o.get('twins_found'))} → {f_(r['twins_found'])}",
                     f"{f_(o.get('z_rank'))} / {f_(o.get('z_rank_sd'))} / {o.get('z_rank_rej', 'n/a')}"
                     f" {'' if o.get('z_rank_gate') else '✗'}",
                     f"{f_(r['z_rank'])} / {f_(r['z_rank_sd'])} / {r['z_rank_rej']}"
                     f" {'' if r['z_rank_gate'] else '✗'}",
                     f"{'✓' if o.get('z_perm_gate') else '✗'} → {'✓' if r['z_perm_gate'] else '✗'}",
                     f"{'✓' if o.get('z_paired_gate') else '✗'} → {'✓' if r['z_paired_gate'] else '✗'}"])
    s.append(table(["regime", "k", "variant", "gated", "twins found (old → new)",
                    "z_rank mean / sd / rej. (old)", "z_rank (new)", "z_perm gate", "z_paired gate"],
                   rows))
    # Q4a
    oq = {(r["regime"], r["D"]): r for r in old["q4a"]}
    rows = []
    for r in new["q4a"]:
        o = oq.get((r["regime"], r["D"]), {})
        rows.append([r["regime"], r["D"], f"{f_(o.get('gain_rank'))} → {f_(r['gain_rank'])}",
                     f"{f_(o.get('gain_paired'))} → {f_(r['gain_paired'])}",
                     f"{f_(o.get('z_rank_8'))} → {f_(r['z_rank_8'])}",
                     f"{f_(o.get('library_n8_twins_found'))} → {f_(r['library_n8_twins_found'])}",
                     f"{f_(o.get('library_n8_z_rank'))} → {f_(r['library_n8_z_rank'])}"])
    s.append("\n**Q4a n_twins curve** (first n of a deep draw, so the curve itself does not "
             "depend on the library pool; `library n = 8` is the plain library call):\n\n")
    s.append(table(["regime", "D", "z_rank gain 1 → 8", "z_paired gain 1 → 8", "z_rank at n = 8",
                    "library n = 8: twins found", "library n = 8: z_rank"], rows))
    # Q2
    o2 = {(r["regime"], r["k"], r["strata"]): r for r in old["q2"]}
    rows = []
    for r in new["q2"]:
        o = o2.get((r["regime"], r["k"], r["strata"]), {})
        rows.append([r["regime"], r["k"], r["strata"], f"{f_(o.get('n_index'))} → {f_(r['n_index'])}",
                     f"{f_(o.get('found_default'))} → {f_(r['found_default'])}",
                     f"{f_(o.get('survive_default'))} → {f_(r['survive_default'])}",
                     f"{f_(o.get('survive_deep'))} → {f_(r['survive_deep'])}"])
    s.append("\n**Q2 index hits surviving twin rescaling** (library defaults vs the deep pool):\n\n")
    s.append(table(["regime", "k", "strata", "index hits", "twins found (library)",
                    "survivors (library)", "survivors (deep pool)"], rows))
    # Q3
    o3 = {(r["source"], r["k"], r["config"]): r for r in old["q3"]}
    rows = []
    for r in new["q3"]:
        o = o3.get((r["source"], r["k"], r["config"]), {})
        rows.append([r["source"], r["k"], r["config"], f_(r["n_index"]),
                     f"{f_(o.get('found_default'))} → {f_(r['found_default'])}",
                     f"{f_(o.get('survive_default'))} → {f_(r['survive_default'])}",
                     f"{f_(o.get('survive_deep'))} → {f_(r['survive_deep'])}"])
    s.append("\n**Q3 window hits inside LD**:\n\n")
    s.append(table(["data", "k", "twin config", "index hits", "twins found (library)",
                    "survivors (library)", "survivors (deep pool)"], rows))
    # Q5 pool
    op = {x["config"]: x for x in old.get("q5_pool") or []}
    s.append("\n**Q5 replacement pool** (EUR founders, k = 4, 2+2 cross-chromosome, 200 "
             "targets): " + "; ".join(
                 f"{x['config']}: {f_(op.get(x['config'], {}).get('mean_twins_found'))} → "
                 f"{f_(x['mean_twins_found'])} twins found, "
                 f"{pc(op.get(x['config'], {}).get('frac_short'))} → {pc(x['frac_short'])} short"
                 for x in new.get("q5_pool") or []) + ".\n")
    od = {(x["design"], x["n_targets"], str(x["exclude_targets"])): x for x in old["q5_dense"]}
    rows = [[x["design"], f_(x["n_targets"]), str(x["exclude_targets"]),
             f"{f_(od.get((x['design'], x['n_targets'], str(x['exclude_targets'])), {}).get('twins_found'))}"
             f" → {f_(x['twins_found'])}"] for x in new["q5_dense"]]
    s.append("\n**Q5 dense target sets**:\n\n")
    s.append(table(["design", "targets", "exclude_targets", "twins found (old → new)"], rows))
    o4 = {(r["family"], r["targets"], r["strata"]): r for r in old["q4d"]}
    rows = [[r["family"], r["targets"], r["strata"],
             f"{f_(o4.get((r['family'], r['targets'], r['strata']), {}).get('twins_found'))} → "
             f"{f_(r['twins_found'])}",
             f"{f_(o4.get((r['family'], r['targets'], r['strata']), {}).get('z_rank'))} → "
             f"{f_(r['z_rank'])}"] for r in new["q4d"]]
    s.append("\n**Q4d contact targets** (explicit max_shift 50, exclude_targets False; "
             "affected by the pool rounds and `widen='auto'` at k = 3):\n\n")
    s.append(table(["family", "targets", "strata", "twins found", "z_rank"], rows))


def write_md(out, path):
    m = out["meta"]
    s = ["# k-twins (matched local background) on real data — M7.6\n"]
    s.append(f"Generated by `validation/twins.py` ({'quick' if m['quick'] else 'full'} run, device "
             f"`{m['device']}`, {m['threads']} threads, seed {m['seed']}). Every number below is "
             f"read from `{os.path.basename(path).replace('.md', '.json')}`. Section run times "
             f"(s): {m['section_seconds']} (sum {round(sum(m['section_seconds'].values()), 1)}); data loading "
             f"{m['load_seconds']} s.\n")
    if m.get("search") == "nearest":
        s.append("\n**M10: every twin draw here uses `search=\"nearest\"`** (plan §21): no "
                 "default `max_shift`, no widening, the match never relaxed, eligible shifts "
                 "in order of distance from `min_shift` (span + 1, overlap fallback to 1) "
                 "outward. Explicit settings of a row (yeast `max_shift` 30, SELEX "
                 "`max_shift` = read length, `widen=True`) are honoured. The text on library "
                 "defaults below describes the staged search; the side-by-side comparison "
                 "with `\"staged\"` is in docs/IMPLEMENTATION_PLAN.md (M10 progress log).\n")
    s.append("\n**Statistics.** For a target set, `contrast` = target g2 − mean g2 of its twins; "
             "`z_paired` = mean contrast / its standard error; `z_perm` = randomisation test "
             "(target label exchangeable within each target-and-twins set); `z_rank` = sum of "
             "the targets' mid-ranks among their twins (generalised sign test). The aggregate "
             "tests are valid only for targets chosen independently of the statistic on the "
             "data tested.\n")
    s.append("\n**Library defaults (M7.6b, widening revised in M7.10).** Replacement pool "
             "drawn in rounds until n_twins identifiable twins are found or the eligible shifts "
             "run out (Bug 1 of the first run: a fixed pool of n_twins + n_twins // 2 + 2 shifts "
             "left targets with 0–3 twins, `validation/repro/repro_twin_pool_shortfall.py`); "
             "`widen='auto'`: at k ≥ 4 the shift range is widened ×2, ×4, ×8, ×16 for targets "
             "short of twins and the MAF tolerance is never relaxed, at k = 3 the same followed "
             "by two tolerance levels (×2, ×4) as a last resort, none at k = 2 (M7.10: relaxing "
             "the tolerance biased the k = 4 aggregate test, "
             "`validation/repro/repro_twins_k4_widen.py`); `exclude_targets='auto'` (exclude "
             "target loci only when targets cover < 10 % of the valid loci); `max_shift` "
             "max(200, 2 × span) capped at L − 1; `min_shift` span + 1 with a per-target "
             "fallback on short sequences; `z_rank` primary. The `deep` columns (n_twins = "
             f"{m['deep_pool']}, first 8 identifiable kept) are kept as a cross-check of the "
             "library's pool. What changed relative to the M7.6b run is in the section "
             "'Changes since the M7.6b run'.\n")
    for fn in (md_q1, md_q2, md_q3, md_q4a, md_q4b, md_q4c, md_q4d, md_q4e, md_q5, md_q6,
               md_changes):
        try:
            fn(out, s)
        except Exception as e:  # keep the rest of the write-up
            s.append(f"\n_(section {fn.__name__} failed to render: {e!r})_\n")
    s.append(conclusions(out))
    p = m.get("provenance", {})
    s.append(f"\n_Provenance: git {p.get('git_head')}, engine tree dirty: "
             f"{p.get('engine_tree_dirty')}; hgsse {p.get('hgsse_version')}, numpy "
             f"{p.get('numpy')}._\n")
    with open(path, "w") as f:
        f.write("".join(x if x.endswith("\n") else x + "\n" for x in s))


def conclusions(out):
    s = ["\n## Conclusions and recommended defaults\n"]
    q1 = out.get("q1") or []
    gated = [r for r in q1 if r.get("gated")]
    if gated:
        regs = {}
        for r in gated:
            regs.setdefault(r["regime"], []).append(r)
        s.append("**Gates per regime (Q1)** — which aggregate statistics meet all three gates at "
                 "every order tested:\n")
        for reg, rs in regs.items():
            ok = [k for k in ("z_paired", "z_perm", "z_rank") if all(r[k].get("gate") for r in rs)]
            s.append(f"- {reg} (k = {', '.join(str(r['k']) + ('' if r.get('variant') == 'default' else ' ' + r['variant']) for r in rs)}): "
                     f"{', '.join(ok) if ok else 'none'} pass at every order.\n")
    s.append("\n**What restores calibration (Q2–Q3), stated per regime; numbers quoted from the full run, validation/results/twins.md**: "
             "pooled ancestries — sample strata (super-population) remove the cross-chromosome "
             "index hits (thousands → at most 1 per order); twins remove them only at k = 2, by a "
             "huge pooled λ that would remove any real signal too, and leave nearly all at "
             "k = 3–4 — strata, not twins. Yeast with siblings — neither twins nor strata express "
             "tetrads; one segregant per tetrad is the remedy (it removes most of the few hits; "
             "twins on all segregants also cut them, but only because their pooled λ absorbs the "
             "sibling inflation). Cleaned alignments — clade strata cut the Bonferroni hits but "
             "few index hits. With the M7.6b pool, twins on the short alignments now find all 8 "
             "twins (the first run found 0.1-1.5 at k = 3) and remove most index hits (0-8 "
             "survivors per family and order without strata, 0-12 with clade strata; the first "
             "run left up to 72); a residue remains in most families - neither fully. Dense "
             "windows inside LD - neither: with twins now found for every hit, about 380-440 of "
             "2,075 real EUR k = 3 window hits and 62-86 of 1,461 neutral-coalescent hits "
             "survive (Q3); matching the twins on the LD inside the tuple (M7.10, "
             "`validation/results/twins_ld.md`) does not change that conclusion.\n")
    s.append("\n**The k = 4 regression and its fix (M7.10; full run).** The M7.6b run failed "
             "the EUR k = 4 default row for all three statistics (z_rank mean +0.25, 40 of 500 "
             "rejected). Toggling one setting at a time "
             "(`validation/repro/repro_twins_k4_widen.py`, 300 sets) isolates the cause: the "
             "M7.6b widening levels relax the MAF tolerance (×2, ×4) for the targets that are "
             "short of twins, which are the sparse, rare-site ones; their twins then come from "
             "more common sites whose sparse-table g2 is smaller, so these targets rank high "
             "(+0.27 with the M7.6b levels, +0.25 with tolerance-only levels, -0.01 with widening "
             "off; pool rounds, exclude_targets and max_shift have no effect). `widen='auto'` "
             "now widens only the shift range at k >= 4: the EUR k = 4 default row passes "
             "z_rank (+0.11, 26 rejections; the `widen=True` row on the same targets keeps "
             "+0.25, 40), z_rank passes 19 of 20 gated rows (17 in the M7.6b run). The cost is "
             "a partial return of the shortfall at k = 4: 7.82 twins per target on EUR k = 4 "
             "(was 7.99), 10 % of Q5's k = 4 targets short of 8 (was 1.5 %), and dense k = 4 "
             "window hits (Q3) find 0.2-4 twins on real EUR (were 1.1-8) and 0.06-0.4 on the "
             "simulation (were 0.06-4.3). z_perm now fails the k = 4 rows "
             "(36-40 rejections, ranges up to 35); z_rank is the primary statistic.\n")
    s.append("\n**Defaults (applied in M7.6b; this run uses them).** The first run's "
             "recommendations are now the library defaults: (1) `z_rank` is the primary "
             "aggregate statistic (z_paired is pulled down by the right skew of g2 contrasts "
             "and rejects too rarely); (2) `exclude_targets='auto'` excludes target loci only "
             "when the targets cover < 10 % of valid loci; (3) the replacement pool is drawn in "
             "rounds until n_twins are found or the candidates run out, and `widen='auto'` "
             "widens the shift range at k >= 3 (and, at k = 3 only, the MAF tolerance as a "
             "last resort; M7.10); (4) maf_tol stays 0.1 absolute; (5) `max_shift` "
             "defaults to max(200, 2 x span), capped at L - 1, and `min_shift` falls back on "
             "short sequences; (6) for split / cross-chromosome targets use "
             "block_shift='independent' with invalid padding between chromosomes, or twins "
             "cross chromosome boundaries. The section 'Changes since the pre-M7.6b run' shows "
             "what this did to each table.\n")
    s.append("\n**Not done, and why.** Complete-case counting on the raw alignments with twins: "
             "twins with strata on complete-case data now run (§16.14a) but were not added "
             "here, because the cleaned alignments already carry the phylogenetic question. "
             "The SELEX motif design (Q4c) ran but is not informative (reasons in Q4c). Strata "
             "for yeast tetrads: not expressible (validation/results/yeast.md). GPU: not used "
             "(--device cuda moves only the plain scans; every number here is from the CPU).\n")
    return "".join(s)


if __name__ == "__main__":
    main()
