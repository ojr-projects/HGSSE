#!/usr/bin/env python
"""M7.12 (plan, M7.12 progress log): one frequency-match rule for the twins at every k?
Task B (candidate rules against the residual k = 4 bias) and Task C (direction of the z_rank
shift caused by the k = 3 tolerance levels).

Run from the repository root (CPU):

    .venv/bin/python validation/repro/repro_twins_maf_match.py --cands abs,scaled_r05_f02 \
        --suites q1,synth,k3x [--workers 12]       -> results/twins_maf_match.{json,md}
    .venv/bin/python validation/repro/repro_twins_maf_match.py --suites direction
    .venv/bin/python validation/repro/repro_twins_maf_match.py --md-only

Results of earlier invocations in the JSON are kept (keyed by suite, candidate, row), so the
suites and candidates can be run separately. The stored results of validation/twins.py,
validation/twins_k3_exception.py and validation/repro/repro_twins_nearest.py are read, never
written.

Task B. Under search="staged" the default frequency match is per column, |dMAF| <= 0.1. On
1000 Genomes EUR k = 4 nulls the default leaves z_rank about +0.1 (M7.10: rare-site tuples are
matched with less rare twins inside the absolute tolerance). Candidate rules, all the same
at every k (``CANDS``):
  abs            the default (reference; must reproduce the stored rows)
  rel_03         |d| <= 0.3 MAF (M7.10's relative rule)
  scaled_rX_fY   |d| <= max(Y, X MAF)  (relative with an absolute floor)
  ratio_X        twin MAF / target MAF within [1 / (1 + X), 1 + X]
  prod_X         the default per-column rule plus: the product of the MAFs of each shifted
                 unit within a factor exp(X) of the target's
Suites (seeds, targets and settings of the scripts they come from; only the match changes):
  q1     validation/twins.py Q1 rows (all k, all datasets; the widen=True row is left out)
  synth  validation/repro/repro_twins_nearest.py gate-1 designs, staged arm
  k3x    validation/twins_k3_exception.py null designs (gated and real-MSA rows), k = 2 and 3,
         pure defaults
Gate for proposing a default change (plan M7.12): EUR k = 4 |z_rank mean| <= 0.05 with the
rejections inside the binomial range; no gated row that passes under abs fails; twins found
not lower than under abs by more than 0.5 (of 8) on any gated row; one rule for every k.

Task C (suite ``direction``). On the twins_k3_exception null designs, k = 3 defaults against
shift-only (and k = 2 defaults against WIDEN_K2_TOLERANCE_TAIL) on the same targets: for the
twins of targets whose kept draw came from a tolerance level, the signed MAF difference twin -
target per column, the share of columns where the twin is the more common one, and the null
g2 of those twins against their target's; then whether the sign predicts the z_rank shift.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
VAL = os.path.dirname(HERE)
REPO = os.path.dirname(VAL)
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, VAL)
sys.path.insert(0, HERE)

import hgsse  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402

RESULTS = os.path.join(VAL, "results")
STEM = os.path.join(RESULTS, "twins_maf_match")

# name -> (twin_background kwargs, scaled floor, unit-product log tolerance)
CANDS = {
    "abs": ({}, None, None),
    "rel_03": (dict(maf_match="rel", maf_tol=0.3), None, None),
    "scaled_r03_f02": (dict(maf_match="scaled", maf_tol=0.3), 0.02, None),
    "scaled_r03_f04": (dict(maf_match="scaled", maf_tol=0.3), 0.04, None),
    "scaled_r035_f02": (dict(maf_match="scaled", maf_tol=0.35), 0.02, None),
    "scaled_r035_f03": (dict(maf_match="scaled", maf_tol=0.35), 0.03, None),
    "scaled_r04_f02": (dict(maf_match="scaled", maf_tol=0.4), 0.02, None),
    "scaled_r04_f03": (dict(maf_match="scaled", maf_tol=0.4), 0.03, None),
    "scaled_r04_f04": (dict(maf_match="scaled", maf_tol=0.4), 0.04, None),
    "scaled_r04_f05": (dict(maf_match="scaled", maf_tol=0.4), 0.05, None),
    "scaled_r05_f02": (dict(maf_match="scaled", maf_tol=0.5), 0.02, None),
    "clip_r04_f05": (dict(maf_match="clipped", maf_tol=0.4), 0.05, None),
    "clip_r05_f05": (dict(maf_match="clipped", maf_tol=0.5), 0.05, None),
    "clip_r05_f07": (dict(maf_match="clipped", maf_tol=0.5), 0.07, None),
    "clip_r07_f07": (dict(maf_match="clipped", maf_tol=0.7), 0.07, None),
    "clip_r10_f07": (dict(maf_match="clipped", maf_tol=1.0), 0.07, None),
    "scaled_r05_f03": (dict(maf_match="scaled", maf_tol=0.5), 0.03, None),
    "scaled_r05_f05": (dict(maf_match="scaled", maf_tol=0.5), 0.05, None),
    "scaled_r075_f02": (dict(maf_match="scaled", maf_tol=0.75), 0.02, None),
    "ratio_05": (dict(maf_match="ratio", maf_tol=0.5), None, None),
    "ratio_10": (dict(maf_match="ratio", maf_tol=1.0), None, None),
    "abs_sym": (dict(maf_match="abs_sym"), None, None),
    "rank_05": (dict(maf_match="rank", maf_tol=0.05), None, None),
    "rank_10": (dict(maf_match="rank", maf_tol=0.10), None, None),
    "rank_sym_10": (dict(maf_match="rank_sym", maf_tol=0.10), None, None),
    "rank_sym_20": (dict(maf_match="rank_sym", maf_tol=0.20), None, None),
    "prod_04": ({}, None, 0.4),
    "prod_07": ({}, None, 0.7),
}



def describe(name):
    """The rule of a candidate in words (|d| = |MAF twin - MAF target| per column)."""
    kw, floor, prod = CANDS[name]
    m, t = kw.get("maf_match", "abs"), kw.get("maf_tol", 0.1)
    return {"abs": f"|d| <= {t:g} (default)",
            "rel": f"|d| <= {t:g} MAF",
            "scaled": f"|d| <= max({floor:g}, {t:g} MAF)" if floor is not None else "",
            "clipped": f"|d| <= min(0.1, max({floor:g}, {t:g} MAF))" if floor is not None else "",
            "ratio": f"MAF ratio within [1/{1 + t:g}, {1 + t:g}]",
            "abs_sym": f"|d| <= min({t:g}, MAF - min MAF, 0.5 - MAF) (symmetric window)",
            "rank": f"|d rank-CDF| <= {t:g}",
            "rank_sym": f"|d rank-CDF| <= {t:g}, window symmetric"}.get(m, m) + (
        f"; and unit MAF product within a factor exp({prod:g})" if prod else "")


CTX = {}                       # raw data for the q1 rows, shared with the workers by fork


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------------------
# Screening rules that are not library options: installed here by replacing the library's
# private per-column feature / matcher functions (looked up at call time), with the dataset's
# valid columns set per call (none of them is a library option). The unit product uses the
# library's private hook _MAF_PRODUCT_TOL inside the shift search.
# ---------------------------------------------------------------------------------------
_LIB_FEATURE, _LIB_MATCHER, _LIB_TB = cal._maf_feature, cal._maf_matcher, cal.twin_background
_SCREEN = dict(valid=None, sym=(0.0, 0.5), floor=0.02)
_SCREEN_MODES = ("scaled", "clipped", "ratio", "abs_sym", "rank", "rank_sym")


def _rank_cdf(maf, valid):
    out = np.zeros(maf.shape, np.float32)
    v = np.flatnonzero(valid)
    if v.size:
        out[v] = ((stats.rankdata(maf[v]) - 0.5) / v.size).astype(np.float32)
    return out


def _feature(mode, maf, edges):
    if mode in ("rank", "rank_sym"):
        return _rank_cdf(maf, _SCREEN["valid"])
    if mode in ("scaled", "clipped", "ratio", "abs_sym"):
        return maf.astype(np.float32)
    return _LIB_FEATURE(mode, maf, edges)


def _matcher(mode, tol, ft=1.0):
    e = np.float32(1e-6)
    if mode == "ratio":                      # twin / target MAF within [1/(1+tol), 1+tol]
        r = np.float32(1.0 + tol)
        return lambda m, x: (m <= r * x + e) & (m * r >= x - e)
    if mode in ("abs_sym", "rank_sym"):      # |d| <= min(tol, distance to either bound)
        t = np.float32(tol)
        lo, hi = (np.float32(b) for b in _SCREEN["sym"])
        return lambda m, x: np.abs(m - x) <= np.minimum(t, np.minimum(x - lo, hi - x)) + e
    if mode == "scaled":                     # |d| <= max(floor, tol * MAF)
        t, fl = np.float32(tol), np.float32(_SCREEN["floor"] * ft + 1e-6)
        return lambda m, x: np.abs(m - x) <= np.maximum(fl, t * x + e)
    if mode == "clipped":                    # |d| <= min(cap, max(floor, tol * MAF))
        t, fl = np.float32(tol), np.float32(_SCREEN["floor"] * ft)
        cap = np.float32(_SCREEN["cap"] * ft)
        return lambda m, x: np.abs(m - x) <= np.minimum(cap, np.maximum(fl, t * x)) + e
    if mode == "rank":                       # absolute tolerance on the rank CDF
        t = np.float32(tol) + e
        return lambda m, x: np.abs(m - x) <= t
    return _LIB_MATCHER(mode, tol, ft)


def _twin_background(ds, targets, n_twins=8, **kw):
    mode = kw.get("maf_match", "abs")
    if mode in _SCREEN_MODES:
        valid = np.asarray(ds.col_valid) != 0
        f = np.asarray(ds.col_freq, np.float64)
        maf = np.minimum(f, 1.0 - f)
        _SCREEN["valid"] = valid
        if mode == "abs_sym":
            _SCREEN["sym"] = (float(maf[valid].min()), 0.5) if valid.any() else (0.0, 0.5)
        elif mode == "rank_sym":
            fv = _rank_cdf(maf, valid)[valid]
            _SCREEN["sym"] = (float(fv.min()), float(fv.max())) if fv.size else (0.0, 1.0)
    return _LIB_TB(ds, targets, n_twins, **kw)


def set_cand(name):
    kw, floor, prod = CANDS[name]
    kw = dict(kw)
    if kw.get("maf_match") in ("scaled", "clipped"):
        _SCREEN["floor"], _SCREEN["cap"] = floor, 0.1
    cal._MAF_PRODUCT_TOL = prod
    cal._maf_feature, cal._maf_matcher = _feature, _matcher
    cal.twin_background = _twin_background
    return kw


# =======================================================================================
# Q1 rows (validation/twins.py q1(), same seeds; run row by row in the workers)
# =======================================================================================
def q1_rows():
    R = []
    for sub in ("EUR_F", "AFR_F"):
        for k in (2, 3, 4):
            R.append(dict(regime=f"human_{sub}_cross", k=k, variant="default", gated=True))
            if k == 4:
                R.append(dict(regime=f"human_{sub}_cross", k=k, variant="deep pool", gated=True))
    for k in (2, 3):
        for st in ("none", "super"):
            R.append(dict(regime="human_FOUNDERS_cross", k=k, variant=f"strata={st}", gated=False))
    R.append(dict(regime="human_EUR_F_window", k=3, variant="window W=30", gated=False))
    R.append(dict(regime="sim_OOA_EUR_window", k=3, variant="window W=30", gated=False))
    for sub in ("all", "one_per_tetrad"):
        for k in (2, 3, 4):
            R.append(dict(regime=f"yeast_{sub}_cross", k=k, variant="default", gated=True))
    for tf in ("BARHL2", "ATF7"):
        for k in (2, 3, 4):
            R.append(dict(regime=f"selex_bg_{tf}", k=k, variant="default", gated=True))
    return R


def q1_load():
    import twins as tw
    CTX["human"] = tw.human_data(5000)
    CTX["sim"] = tw.sim_data(False)
    CTX["yeast"] = tw.yeast_data()
    CTX["yeast_layout"] = tw.yeast_layout(CTX["yeast"])

    class _A:
        seed = 0
        quick = False
    CTX["selex"] = tw.selex_load(tw.SELEX_TFS, _A)


def q1_job(job):
    import twins as tw
    from hgsse import samples as hs
    from hgsse.strata import SampleStrata
    cand, row = job
    warnings.simplefilter("ignore")
    extra = set_cand(cand)
    extra["n_threads"] = 2
    orig = tw.tb

    def tb(ds, targets, n_twins=8, **kw):
        kw.update(extra)
        return orig(ds, targets, n_twins, **kw)
    tw.tb = tb
    try:
        hd, reg, k, var = CTX["human"], row["regime"], row["k"], row["variant"]
        ns, nt = 500, 200
        if reg.startswith("human_") and reg.endswith("_cross") and "FOUNDERS" not in reg:
            sub = reg[len("human_"):-len("_cross")]
            ds = tw.dset(tw.pad_chr(hd["H"][tw.human_mask(hd, sub)], hd["n1"]))
            res = tw.calib(ds, tw.gen_cross(hd["n1"], hd["n2"], k), n_sets=ns, n_targets=nt,
                           seed=11 + k, blocks=tw.CROSS_BLOCKS[k], block_shift="independent",
                           deep=var == "deep pool")
        elif reg == "human_FOUNDERS_cross":
            m = tw.human_mask(hd, "FOUNDERS")
            ds = tw.dset(tw.pad_chr(hd["H"][m], hd["n1"]))
            st = None
            if var == "strata=super":
                st = SampleStrata.from_labels(hd["super"][m], ds.bits, n_threads=2)
            res = tw.calib(ds, tw.gen_cross(hd["n1"], hd["n2"], k), n_sets=ns // 2,
                           n_targets=nt, seed=31 + k, blocks=tw.CROSS_BLOCKS[k],
                           block_shift="independent", strata=st)
        elif reg == "human_EUR_F_window":
            ds = tw.dset(tw.pad_chr(hd["H"][tw.human_mask(hd, "EUR_F")], hd["n1"]))
            segs = [(0, hd["n1"]), (hd["n1"] + tw.PAD, hd["n2"])]
            res = tw.calib(ds, tw.gen_window(segs, 3, 30), n_sets=ns // 2, n_targets=nt,
                           seed=41, blocks=(3,), block_shift="joint")
        elif reg == "sim_OOA_EUR_window":
            sim = CTX["sim"]
            Xs = sim["H"][sim["hap_pop"] == "EUR"]
            ds = tw.dset(tw.pad_chr(Xs, sim["n1"]))
            segs = [(0, sim["n1"]), (sim["n1"] + tw.PAD, Xs.shape[1] - sim["n1"])]
            res = tw.calib(ds, tw.gen_window(segs, 3, 30), n_sets=ns // 2, n_targets=nt,
                           seed=42, blocks=(3,), block_shift="joint")
        elif reg.startswith("yeast_"):
            Xl, mol, segs, lom = CTX["yeast_layout"]
            msk = np.ones(Xl.shape[0], bool)
            if "one_per_tetrad" in reg:
                msk = np.zeros(Xl.shape[0], bool)
                msk[hs.one_per_group(CTX["yeast"]["family"], seed=0)] = True
            ds = tw.dset(Xl[msk], min_maf=0.05)
            res = tw.calib(ds, tw.gen_yeast_cross(segs, k), n_sets=ns, n_targets=nt,
                           seed=51 + k, blocks=(1,) * k, block_shift="independent",
                           twin_kw=dict(max_shift=tw.YEAST_MAX_SHIFT))
        else:
            tf = [t for t in tw.SELEX_TFS if t.startswith(reg.split("_")[2])][0]
            ds = hgsse.Dataset.from_numpy(CTX["selex"][tf]["bg_sub"], alphabet="DNA",
                                          reduction="onehot", missing="major", min_maf=0.05,
                                          compact=False)
            res = tw.calib(ds, tw.gen_window([(0, ds.L)], k, 6, c=ds.c), n_sets=ns,
                           n_targets=nt, seed=61 + k, blocks=(k,), block_shift="joint",
                           twin_kw=dict(exclude_targets=False, max_shift=int(ds.L)))
    finally:
        tw.tb = orig
    zr = res["z_rank"]
    return dict(row, cand=cand, z_mean=zr.get("mean"), z_sd=zr.get("sd"), rej=zr.get("rej05"),
                n_sets=zr.get("n"), binom95=zr.get("binom95"), gate=bool(zr.get("gate")),
                gate_rej=bool(zr.get("gate_rej")), found=res["mean_twins_found"],
                short=res["frac_short"], zero=res["frac_no_twin"], seconds=res["seconds"])


def stored_q1():
    with open(os.path.join(RESULTS, "twins.json")) as f:
        d = json.load(f)
    return {(r["regime"], r["k"], r.get("variant")): r for r in d["q1"]}


# =======================================================================================
# synth: repro_twins_nearest gate-1 designs, staged arm
# =======================================================================================
def synth_job(job):
    import repro_twins_nearest as rn
    cand, fn, kw, s = job
    warnings.simplefilter("ignore")
    extra = set_cand(cand)
    ds, T, tk = rn.FNS[fn](s, **kw)
    tr = cal.twin_background(ds, T, units="loci", seed=s, search="staged", **rn.QUIET, **tk,
                             **extra)
    return rn._one(tr)


# =======================================================================================
# k3x: twins_k3_exception null designs
# =======================================================================================
def k3x_job(job):
    import twins_k3_exception as k3x
    cand, key, k, s = job
    warnings.simplefilter("ignore")
    extra = set_cand(cand)
    ds, T, kw, info = k3x.build(key, k, s)
    if T.shape[0] == 0:
        return None
    tr = k3x.twins(ds, T, seed=1000 * k + s, **kw, **extra)
    return k3x.one(tr, ds)


DESIGN_FILTER = None


def k3x_keys():
    import twins_k3_exception as k3x
    with open(os.path.join(RESULTS, "twins_k3_exception.json")) as f:
        d = json.load(f)
    keys = []
    for r in d["null"]:
        if r["design"] not in keys:
            keys.append(r["design"])
    stored = {(r["design"], r["k"]): r for r in d["null"]}
    return [k for k in keys if k in k3x.DESIGNS
            and (DESIGN_FILTER is None or k in DESIGN_FILTER)], stored


def summ(rows):
    """z_rank summary with the gate of repro_twins_nearest / twins_k3_exception."""
    rows = [r for r in rows if r]
    z = np.array([r["z"] for r in rows], float)
    p = np.array([r["p"] for r in rows], float)
    ok = np.isfinite(z) & np.isfinite(p)
    n = int(ok.sum())
    rec = dict(n_sets=len(rows), n_sets_with_z=n,
               found=float(np.mean([r["found"] for r in rows])) if rows else None,
               zero=float(np.mean([r["zero"] for r in rows])) if rows else None)
    if n >= 2:
        rej = int((p[ok] < 0.05).sum())
        lo, hi = stats.binom.interval(0.95, n, 0.05)
        m = float(z[ok].mean())
        rec.update(z_mean=m, z_sd=float(z[ok].std(ddof=1)), rej=rej, binom95=[int(lo), int(hi)],
                   gate=bool(abs(m) <= 0.15 and lo <= rej <= hi), gate_rej=bool(lo <= rej <= hi))
    else:
        rec["gate"] = False
    return rec


# =======================================================================================
# Task C: direction of the tolerance-level shift
# =======================================================================================
def direction_job(job):
    import twins_k3_exception as k3x
    key, k, s = job
    warnings.simplefilter("ignore")
    set_cand("abs")
    ds, T, kw, info = k3x.build(key, k, s)
    if T.shape[0] == 0:
        return None
    arms = k3x.ARMS[k]
    f = np.asarray(ds.col_freq, np.float64)
    maf = np.minimum(f, 1.0 - f)
    out = {}
    trs = {}
    for arm, widen in arms:
        kk = dict(kw)
        if widen is not None:
            kk["widen"] = widen
        trs[arm] = k3x.twins(ds, T, seed=1000 * k + s, **kk)
    tol_arm, ref_arm = arms[0][0] if k == 3 else arms[1][0], arms[1][0] if k == 3 else arms[0][0]
    tr, rf = trs[tol_arm], trs[ref_arm]
    lv = np.array([ft for _, ft in [(1.0, 1.0)] + [tuple(x) for x in tr.params["widen"]]])
    at_tol = (lv[tr.widen_level.astype(int)] > 1.0) & tr.used
    tc, tw_ = tr.target_columns, tr.twin_columns
    okc = tw_ >= 0
    okt = okc.all(axis=2)
    d = np.where(okc, maf[np.where(okc, tw_, 0)] - maf[tc][:, None, :], np.nan)   # (n, nt, k)
    out_col = (np.abs(d) > k3x.MAF_TOL + 1e-9)
    # loosened twins: twins of targets at a tolerance level with a column outside maf_tol
    lt = okt & out_col.any(axis=2) & at_tol[:, None]
    dl = d[lt]                                   # (n_loosened_twins, k) signed differences
    dl_out = d[lt][out_col[lt]]                  # only the columns outside the tolerance
    tmaf = maf[tc]
    # null g2 of the loosened twins against their target, and against the same target's twins
    # in the reference arm (shift-only / defaults)
    tg2 = tr.target_g2
    g2_l = np.where(lt, tr.twin_g2, np.nan)
    tgt = lt.any(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows_g = np.nanmean(g2_l[tgt], axis=1) if tgt.any() else np.zeros(0)
        ref_g = np.nanmean(rf.twin_g2[tgt], axis=1) if tgt.any() else np.zeros(0)
        rank_l = np.nanmean(np.where(lt, (tr.twin_g2 < tg2[:, None]) +
                                     0.5 * (tr.twin_g2 == tg2[:, None]), np.nan)[tgt], axis=1) \
            if tgt.any() else np.zeros(0)
    # per loosened twin: is its null g2 above its target's (drives the target's rank down),
    # split by the sign of its summed MAF difference (commoner / rarer twin)
    gt = (tr.twin_g2 > tg2[:, None]) + 0.5 * (tr.twin_g2 == tg2[:, None])
    sd = np.nansum(np.where(okc, d, 0.0), axis=2)
    up, dn = lt & (sd > 0), lt & (sd < 0)
    cdf = lambda g: stats.chi2.cdf(np.asarray(g, float), 1)  # noqa: E731
    out = dict(
        n_up=int(up.sum()), n_dn=int(dn.sum()),
        sum_gt_up=float(gt[up].sum()), sum_gt_dn=float(gt[dn].sum()),
        sum_gt=float(gt[lt].sum()),
        sum_cdf_loose=float(np.nansum(cdf(tr.twin_g2[lt]))),
        sum_cdf_tgt=float(np.nansum(cdf(np.repeat(tg2[:, None], lt.shape[1], 1)[lt]))),
        z_tol=tr.aggregate.get("z_rank", float("nan")),
        z_ref=rf.aggregate.get("z_rank", float("nan")),
        p_tol=tr.aggregate.get("p_rank", float("nan")),
        p_ref=rf.aggregate.get("p_rank", float("nan")),
        n_used=int(tr.used.sum()), n_at_tol=int(at_tol.sum()), n_loose_twins=int(lt.sum()),
        n_twins_used=int(okt[tr.used].sum()),
        sum_d=float(np.nansum(dl)), n_d=int(np.isfinite(dl).sum()),
        sum_d_out=float(np.nansum(dl_out)), n_d_out=int(dl_out.size),
        n_out_up=int((dl_out > 0).sum()),
        sum_tmaf=float(tmaf[at_tol].sum()), n_tmaf=int(at_tol.sum() * tmaf.shape[1]),
        sum_minmaf_t=float(tmaf[at_tol].min(axis=1).sum()) if at_tol.any() else 0.0,
        sum_g2_loose=float(np.nansum(rows_g)), sum_g2_tgt=float(np.nansum(tg2[tgt])),
        sum_g2_ref=float(np.nansum(ref_g)), n_ref=int(np.isfinite(ref_g).sum()),
        n_g=int(np.isfinite(rows_g).sum()),
        sum_rank_loose=float(np.nansum(rank_l)), n_rank=int(np.isfinite(rank_l).sum()),
        # the targets' rank among all their twins, tolerance arm and reference arm
        frac_rank_tol=float(np.nanmean(tr.rank[tgt] / np.maximum(tr.n_found[tgt], 1)))
        if tgt.any() else float("nan"),
        frac_rank_ref=float(np.nanmean(rf.rank[tgt] / np.maximum(rf.n_found[tgt], 1)))
        if tgt.any() and (rf.n_found[tgt] > 0).any() else float("nan"))
    return out


def direction_summary(rows):
    rows = [r for r in rows if r]
    S = lambda key: float(np.sum([r[key] for r in rows]))  # noqa: E731
    zt = np.array([r["z_tol"] for r in rows], float)
    zr = np.array([r["z_ref"] for r in rows], float)
    ok = np.isfinite(zt) & np.isfinite(zr)
    rec = dict(n_sets=len(rows),
               share_at_tol=S("n_at_tol") / max(S("n_used"), 1),
               share_loose_twins=S("n_loose_twins") / max(S("n_twins_used"), 1),
               mean_d=S("sum_d") / max(S("n_d"), 1),
               mean_d_out=S("sum_d_out") / max(S("n_d_out"), 1),
               frac_out_up=S("n_out_up") / max(S("n_d_out"), 1),
               mean_target_maf=S("sum_tmaf") / max(S("n_tmaf"), 1),
               mean_g2_loose=S("sum_g2_loose") / max(S("n_g"), 1),
               mean_g2_target=S("sum_g2_tgt") / max(S("n_g"), 1),
               mean_g2_ref=S("sum_g2_ref") / max(S("n_ref"), 1),
               rank_vs_loose=S("sum_rank_loose") / max(S("n_rank"), 1),
               n_loose_twins=int(S("n_loose_twins")),
               share_up=S("n_up") / max(S("n_up") + S("n_dn"), 1),
               p_twin_above=S("sum_gt") / max(S("n_loose_twins"), 1),
               p_twin_above_up=S("sum_gt_up") / max(S("n_up"), 1) if S("n_up") else None,
               p_twin_above_dn=S("sum_gt_dn") / max(S("n_dn"), 1) if S("n_dn") else None,
               cdf_loose=S("sum_cdf_loose") / max(S("n_loose_twins"), 1),
               cdf_target=S("sum_cdf_tgt") / max(S("n_loose_twins"), 1),
               dz=float(np.mean(zt[ok] - zr[ok])) if ok.any() else None,
               z_tol=float(np.nanmean(zt)), z_ref=float(np.nanmean(zr)),
               dz_se=float(np.std(zt[ok] - zr[ok], ddof=1) / math.sqrt(ok.sum()))
               if ok.sum() > 2 else None)
    return rec


# =======================================================================================
# Main
# =======================================================================================
def load(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save(out):
    os.makedirs(RESULTS, exist_ok=True)
    out["meta"] = dict(script="validation/repro/repro_twins_maf_match.py",
                       candidates={k: dict(kw=v[0], floor=v[1], product_log_tol=v[2])
                                   for k, v in CANDS.items()},
                       provenance=provenance())
    write_md(out, STEM + ".md")            # also fills out["direction_summary"]
    with open(STEM + ".json", "w") as f:
        json.dump(cal._clean_json(out), f, indent=1)


def provenance():
    import subprocess
    try:
        head = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except Exception:  # pragma: no cover
        head = None
    return dict(git_head=head, numpy=np.__version__, hgsse_version=hgsse.__version__)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cands", default="abs")
    ap.add_argument("--suites", default="q1,synth,k3x")
    ap.add_argument("--q1-rows", default=None, help="comma list of 'regime:k:variant' filters")
    ap.add_argument("--synth-only", default=None, help="';' list of design name substrings")
    ap.add_argument("--designs", default=None, help="comma list of k3x design keys")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--sets", type=int, default=200)
    ap.add_argument("--first-set", type=int, default=0,
                    help="first set index of the synth suite (confirmation runs on further, "
                         "disjoint sets are stored under 'synth_confirm')")
    ap.add_argument("--md-only", action="store_true")
    ap.add_argument("--merge", default=None,
                    help="comma list of JSON files of other invocations (--out) whose q1 / "
                         "synth / k3x / direction rows are merged into this one")
    ap.add_argument("--out", default=None, help="output stem (default results/twins_maf_match)")
    args = ap.parse_args(argv)
    global STEM, DESIGN_FILTER
    if args.designs:
        DESIGN_FILTER = set(args.designs.split(","))
    if args.out:
        STEM = args.out
    out = load(STEM + ".json")
    if args.merge:
        for path in args.merge.split(","):
            other = load(path)
            for suite in ("q1", "synth", "k3x", "direction", "synth_confirm"):
                for key, rec in other.get(suite, {}).items():
                    old_ = out.setdefault(suite, {}).get(key)
                    if old_ is not None and old_.get("z_mean") != rec.get("z_mean") \
                            and suite != "direction":
                        log(f"merge: {suite} {key} differs ({old_.get('z_mean')} vs "
                            f"{rec.get('z_mean')}); keeping the merged one")
                    out[suite][key] = rec
        save(out)
        return
    if args.md_only:
        write_md(out, STEM + ".md")
        return
    cands = args.cands.split(",")
    suites = args.suites.split(",")
    import twins_k3_exception as k3x
    import repro_twins_nearest as rn
    # raw data first, then fork the workers (no OpenMP in the parent before the fork)
    t0 = time.time()
    if "q1" in suites:
        q1_load()
    if {"k3x", "direction"} & set(suites):
        keys, _ = k3x_keys()
        k3x.load_for(keys, False)
    log(f"data loaded in {time.time() - t0:.1f} s")
    with Pool(args.workers) as pool:
        if "q1" in suites:
            rows = q1_rows()
            if args.q1_rows:
                flt = [x.split(":") for x in args.q1_rows.split(",")]
                rows = [r for r in rows if any(r["regime"] == a and r["k"] == int(b)
                                               and (len(c) == 0 or r["variant"] == c[0])
                                               for a, b, *c in flt)]
            jobs = [(c, r) for c in cands for r in rows]
            # longest rows first
            jobs.sort(key=lambda j: -(10 if j[1]["k"] == 4 and "human" in j[1]["regime"] else 1))
            res = pool.map(q1_job, jobs, chunksize=1)
            q = out.setdefault("q1", {})
            for r in res:
                q[f"{r['cand']}|{r['regime']}|{r['k']}|{r['variant']}"] = r
                log(f"[q1] {r['cand']:16s} {r['regime']:28s} k={r['k']} {r['variant']:12s} "
                    f"z {r['z_mean']:+.3f} sd {r['z_sd']:.2f} rej {r['rej']} "
                    f"found {r['found']:.2f} {'pass' if r['gate'] else 'FAIL'}")
            save(out)
        if "synth" in suites:
            s = out.setdefault("synth" if args.first_set == 0 else "synth_confirm", {})
            for name, fn, kw in rn.gate1_designs():
                if args.synth_only and not any(o in name for o in args.synth_only.split(";")):
                    continue
                n = args.sets if fn != "d_k4cross" else args.sets
                for c in cands:
                    t1 = time.time()
                    rows = pool.map(synth_job, [(c, fn, kw, i) for i in
                                                range(args.first_set, args.first_set + n)],
                                    chunksize=1)
                    rec = dict(design=name, cand=c, **summ(rows), seconds=round(time.time() - t1, 1))
                    s[f"{c}|{name}"] = rec
                    log(f"[synth] {c:16s} {name:40s} z {rec.get('z_mean', float('nan')):+.3f} rej "
                        f"{rec.get('rej')} found {rec['found']:.2f} "
                        f"{'pass' if rec['gate'] else 'FAIL'} ({rec['seconds']} s)")
                save(out)
        if "k3x" in suites:
            keys, stored = k3x_keys()
            s = out.setdefault("k3x", {})
            for key in keys:
                for k in (3, 2):
                    for c in cands:
                        t1 = time.time()
                        rows = pool.map(k3x_job, [(c, key, k, i) for i in range(args.sets)],
                                        chunksize=1)
                        rec = dict(design=key, k=k, cand=c, gated=stored[(key, k)]["gated"],
                                   **summ(rows), seconds=round(time.time() - t1, 1))
                        s[f"{c}|{key}|{k}"] = rec
                        log(f"[k3x] {c:16s} {key:24s} k={k} z {rec.get('z_mean', float('nan')):+.3f}"
                            f" rej {rec.get('rej')} found {rec['found']:.2f} "
                            f"{'pass' if rec['gate'] else 'FAIL'} ({rec['seconds']} s)")
                save(out)
        if "direction" in suites:
            keys, stored = k3x_keys()
            s = out.setdefault("direction", {})
            for key in keys:
                for k in (3, 2):
                    t1 = time.time()
                    rows = pool.map(direction_job, [(key, k, i) for i in range(args.sets)],
                                    chunksize=1)
                    rec = dict(design=key, k=k, gated=stored[(key, k)]["gated"],
                               **direction_summary(rows), seconds=round(time.time() - t1, 1))
                    s[f"{key}|{k}"] = rec
                    log(f"[dir] {key:24s} k={k} at-tol {rec['share_at_tol']:.2f} mean dMAF "
                        f"{rec['mean_d']:+.4f} (out-of-tol cols {rec['mean_d_out']:+.4f}, "
                        f"up {rec['frac_out_up']:.2f}) g2 loose {rec['mean_g2_loose']:.3f} "
                        f"target {rec['mean_g2_target']:.3f} ref {rec['mean_g2_ref']:.3f} "
                        f"dz {rec['dz']:+.3f} ({rec['seconds']} s)")
                save(out)
    save(out)
    log(f"wrote {STEM}.json / .md")


# =======================================================================================
# Write-up (every number from the JSON)
# =======================================================================================
def _f(x, nd=3, sign=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def gate_report(out):
    """Per candidate: the plan's M7.12 gate against the abs reference."""
    rep = {}
    cands = sorted({k.split("|")[0] for s in ("q1", "synth", "k3x") for k in out.get(s, {})})
    for c in cands:
        if c == "abs":
            continue
        g = dict(newly_failing=[], twin_loss=[], missing=[])
        eur = out.get("q1", {}).get(f"{c}|human_EUR_F_cross|4|default")
        g["eur_k4"] = None if eur is None else dict(z=eur["z_mean"], rej=eur["rej"],
                                                    found=eur["found"],
                                                    ok=bool(abs(eur["z_mean"]) <= 0.05
                                                            and eur["gate_rej"]))
        for suite, gate_key in (("q1", "gated"), ("synth", None), ("k3x", "gated")):
            S = out.get(suite, {})
            for key, ref in S.items():
                if not key.startswith("abs|"):
                    continue
                if gate_key and not ref.get(gate_key):
                    continue
                rk = c + key[3:]
                r = S.get(rk)
                if r is None:
                    g["missing"].append(f"{suite}:{key[4:]}")
                    continue
                if ref.get("gate") and not r.get("gate"):
                    g["newly_failing"].append(f"{suite}:{key[4:]} ({_f(r.get('z_mean'), 3, True)}, "
                                              f"{r.get('rej')})")
                if ref["found"] - r["found"] > 0.5:
                    g["twin_loss"].append(f"{suite}:{key[4:]} ({ref['found']:.2f} -> "
                                          f"{r['found']:.2f})")
        g["pass"] = bool(g["eur_k4"] and g["eur_k4"]["ok"] and not g["newly_failing"]
                         and not g["twin_loss"] and not g["missing"])
        failed = (not (g["eur_k4"] and g["eur_k4"]["ok"]) or g["newly_failing"]
                  or g["twin_loss"])
        g["verdict"] = ("PASS" if g["pass"] else
                        ("fail" + (" (screened only)" if g["missing"] else "")) if failed
                        else "incomplete")
        rep[c] = g
    return rep


def repro_check(out):
    """The abs rows against the stored results they come from."""
    res = {}

    def add(name, pairs):
        if pairs:
            d = [abs(a - b) for a, b, _, _ in pairs]
            res[name] = dict(n=len(pairs), same=sum(1 for a, b, r1, r2 in pairs
                                                    if abs(a - b) < 1e-6 and r1 == r2),
                             max_dz=float(max(d)))
    try:
        st = stored_q1()
        add("q1 (twins.json)", [(r["z_mean"], st[(r["regime"], r["k"], r["variant"])]["z_rank"]["mean"],
                                 r["rej"], st[(r["regime"], r["k"], r["variant"])]["z_rank"]["rej05"])
                                for k_, r in out.get("q1", {}).items() if k_.startswith("abs|")
                                and (r["regime"], r["k"], r["variant"]) in st])
        with open(os.path.join(RESULTS, "twins_nearest_synth.json")) as f:
            sy = {r["design"]: r["staged"] for r in json.load(f)["gate1"]}
        add("synth (twins_nearest_synth.json, staged)",
            [(r["z_mean"], sy[r["design"]]["z_mean"], r["rej"], sy[r["design"]]["rej"])
             for k_, r in out.get("synth", {}).items() if k_.startswith("abs|")
             and r["design"] in sy and r.get("z_mean") is not None])
        _, kx = k3x_keys()
        add("k3x (twins_k3_exception.json, defaults)",
            [(r["z_mean"], kx[(r["design"], r["k"])]["arms"]["defaults"]["z_mean"], r["rej"],
              kx[(r["design"], r["k"])]["arms"]["defaults"]["rej"])
             for k_, r in out.get("k3x", {}).items() if k_.startswith("abs|")
             and (r["design"], r["k"]) in kx])
    except (OSError, KeyError):
        pass
    return res


def write_md(out, path):
    L = ["# M7.12: one frequency-match rule for the twins at every k", "",
         "Script `validation/repro/repro_twins_maf_match.py` (docstring: candidates, suites, "
         "gate). z_rank cells: mean, sets with p_rank < 0.05 (binomial range), twins found of 8. "
         "Only the frequency match differs from the scripts the rows come from; `abs` is the "
         "default and reproduces their stored rows.", ""]
    q = out.get("q1", {})

    def complete(S):
        n_abs = sum(1 for k in S if k.startswith("abs|"))
        return [c for c in CANDS if sum(1 for k in S if k.startswith(c + "|")) >= n_abs > 0]
    if q:
        L += ["## Task B: candidates and the 1000 Genomes k = 4 screen", "",
              "`twins.py` Q1 1000 Genomes founders, chr21 × chr22 2 + 2 cross tuples, 500 sets × "
              "200 targets, same seeds (binomial range 16–35). Candidates whose EUR row fails "
              "the gate (|z_rank mean| <= 0.05, rejections in range) were not run further.", "",
              "| candidate | rule | EUR k = 4 | AFR k = 4 |", "|---|---|---|---|"]
        for c in CANDS:
            e = q.get(f"{c}|human_EUR_F_cross|4|default")
            a = q.get(f"{c}|human_AFR_F_cross|4|default")
            if e is None:
                continue
            cell = lambda r: "" if r is None else (  # noqa: E731
                f"{_f(r['z_mean'], 3, True)}, {r['rej']}, {r['found']:.2f}")
            L.append(f"| {c} | {describe(c)} | {cell(e)} | {cell(a)} |")
        L.append("")
        cands = complete(q)
        rows = []
        for key in q:
            rr = key.split("|", 1)[1]
            if rr not in rows:
                rows.append(rr)
        L += ["## Task B: twins.py Q1 rows", "",
              "| row | gated | " + " | ".join(cands) + " |",
              "|---|---|" + "---|" * len(cands)]
        for rr in rows:
            cells = []
            g = None
            for c in cands:
                r = q.get(f"{c}|{rr}")
                if r is None:
                    cells.append("")
                    continue
                g = r["gated"]
                cells.append(f"{_f(r['z_mean'], 3, True)}, {r['rej']}/{r['n_sets']} "
                             f"({r['binom95'][0]}–{r['binom95'][1]}), {r['found']:.2f}"
                             + ("" if r["gate"] else " **FAIL**"))
            L.append(f"| {rr.replace('|', ' ')} | {'yes' if g else 'no'} | " + " | ".join(cells) + " |")
        L.append("")
    for suite, title in (("synth", "repro_twins_nearest.py gate-1 designs (staged)"),
                         ("k3x", "twins_k3_exception.py null designs (pure defaults)")):
        S = out.get(suite, {})
        if not S:
            continue
        cands = complete(S)
        rows = []
        for key in S:
            rr = key.split("|", 1)[1]
            if rr not in rows:
                rows.append(rr)
        L += [f"## Task B: {title}", "",
              "Criterion: |z_rank mean| <= 0.15 and rejections inside the binomial range.", "",
              "| design | " + " | ".join(cands) + " |", "|---|" + "---|" * len(cands)]
        for rr in rows:
            cells = []
            gated = True
            for c in cands:
                r = S.get(f"{c}|{rr}")
                if r is None:
                    cells.append("")
                    continue
                gated = r.get("gated", True)
                cells.append(f"{_f(r.get('z_mean'), 3, True)}, {r.get('rej')}/"
                             f"{r['n_sets_with_z']}, {r['found']:.2f}"
                             + ("" if r["gate"] else " **FAIL**"))
            L.append(f"| {rr.replace('|', ' k = ')}{'' if gated else ' (not gated)'} | "
                     + " | ".join(cells) + " |")
        L.append("")
    rc = repro_check(out)
    if rc:
        out["abs_reproduces_stored"] = rc
        L += ["## `abs` against the stored results of the source scripts", "",
              "| suite | rows compared | identical (z_rank mean within 1e-6, same rejections) "
              "| largest |Δ z_rank mean| |", "|---|---|---|---|"]
        for k_, v in rc.items():
            L.append(f"| {k_} | {v['n']} | {v['same']} | {v['max_dz']:.2g} |")
        L.append("")
    sc = out.get("synth_confirm", {})
    if sc:
        L += ["## Task B: confirmation on further, disjoint sets (informational, after the gate)",
              "", "Set indices from 200 on, 1,000 sets; not part of the gate (decided after "
              "seeing the 200-set row).", "",
              "| candidate | design | z_rank mean | rejections (range) | twins found | within |",
              "|---|---|---|---|---|---|"]
        for key, r in sc.items():
            L.append(f"| {r['cand']} | {r['design']} | {_f(r.get('z_mean'), 3, True)} | "
                     f"{r.get('rej')}/{r['n_sets_with_z']} ({r['binom95'][0]}–{r['binom95'][1]})"
                     f" | {r['found']:.2f} | {'yes' if r['gate'] else 'no'} |")
        L.append("")
    rep = gate_report(out)
    if rep:
        L += ["## Task B: gate per candidate (against `abs`)", "",
              "| candidate | EUR k = 4 z_rank, rej, twins | ≤ 0.05 and in range | gated rows "
              "newly failing | rows losing > 0.5 twins | rows not run | verdict |",
              "|---|---|---|---|---|---|---|"]
        for c, g in rep.items():
            e = g["eur_k4"]
            ecell = "n/a" if e is None else f"{e['z']:+.3f}, {e['rej']}, {e['found']:.2f}"
            L.append(f"| {c} | {ecell} | "
                     f"{'n/a' if e is None else ('yes' if e['ok'] else 'no')} | "
                     f"{len(g['newly_failing'])}: {'; '.join(g['newly_failing'][:6])} | "
                     f"{len(g['twin_loss'])}: {'; '.join(g['twin_loss'][:6])} | "
                     f"{len(g['missing'])} | {g['verdict']} |")
        L.append("")
    D = out.get("direction", {})
    if D:
        L += ["## Task C: direction of the tolerance-level shift", "",
              "k = 3: defaults (tolerance levels) against shift-only; k = 2: the opt-in "
              "`WIDEN_K2_TOLERANCE_TAIL` against defaults; same targets and seeds as "
              "`twins_k3_exception.py`. Loosened twins: twins of a target whose kept draw came "
              "from a tolerance level, with a column outside `maf_tol`. ΔMAF = twin − target per "
              "column (all columns of loosened twins; and only the columns outside the "
              "tolerance, with the share where the twin is the more common). g2: mean null g2 "
              "of the loosened twins, of their targets, and of the same targets' twins in the "
              "reference arm. Δz = z_rank(tolerance arm) − z_rank(reference arm), per-set mean "
              "(± se). 'commoner' = share of loosened twins whose MAF differences sum to > 0. "
              "P(twin above) = share of loosened twins whose null g2 exceeds their target's "
              "(ties ½; above 0.5 pushes the target's rank, and z_rank, down), overall and for "
              "commoner / rarer twins. CDF = mean χ²₁ CDF of g2 (robust to the heavy tail).", "",
              "| design | k | targets at tol level | loosened twins | ΔMAF all cols | ΔMAF "
              "out-of-tol cols | commoner | P(twin above): all / commoner / rarer | CDF twins / "
              "targets | Δz (± se) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for key, r in D.items():
            if not r.get("n_loose_twins"):
                L.append(f"| {r['design']}{'' if r['gated'] else ' (not a null)'} | {r['k']} | "
                         f"{r['share_at_tol']:.0%} | 0 | | | | | | "
                         f"{_f(r['dz'], 3, True)} (± {_f(r['dz_se'], 3)}) |")
                continue
            L.append(f"| {r['design']}{'' if r['gated'] else ' (not a null)'} | {r['k']} | "
                     f"{r['share_at_tol']:.0%} | {r['share_loose_twins']:.0%} | "
                     f"{_f(r['mean_d'], 4, True)} | {_f(r['mean_d_out'], 4, True)} | "
                     f"{r['share_up']:.2f} | {_f(r['p_twin_above'], 2)} / "
                     f"{_f(r['p_twin_above_up'], 2)} / {_f(r['p_twin_above_dn'], 2)} | "
                     f"{_f(r['cdf_loose'], 3)} / {_f(r['cdf_target'], 3)} | "
                     f"{_f(r['dz'], 3, True)} (± {_f(r['dz_se'], 3)}) |")
        # which measure predicts the sign of the shift across the gated designs that use the
        # tolerance levels (>= 5 % of the used targets at a tolerance level)
        G = [r for r in D.values() if r["gated"] and r["share_at_tol"] >= 0.05
             and r.get("n_loose_twins") and r.get("dz") is not None]
        if len(G) >= 4:
            dz = np.array([r["dz"] for r in G])
            pa = np.array([r["p_twin_above"] for r in G])
            dm = np.array([r["mean_d"] for r in G])
            rho_p = stats.spearmanr(pa, dz)
            rho_d = stats.spearmanr(dm, dz)
            sig = [r for r in G if r.get("dz_se") and abs(r["dz"]) > 2 * r["dz_se"]]
            agree = sum(1 for r in sig if (r["p_twin_above"] > 0.5) == (r["dz"] < 0))
            out_ = out.setdefault("direction_summary", {})
            out_.update(n_designs=len(G), spearman_p_above=float(rho_p[0]),
                        spearman_p_above_p=float(rho_p[1]), spearman_dmaf=float(rho_d[0]),
                        spearman_dmaf_p=float(rho_d[1]), n_sig=len(sig), n_sig_agree=agree)
            L += ["", f"Across the {len(G)} gated rows with at least 5 % of the used targets at "
                  f"a tolerance level: Spearman correlation of Δz with P(twin above) "
                  f"{rho_p[0]:+.2f} (p {rho_p[1]:.2g}), with ΔMAF (all columns) {rho_d[0]:+.2f} "
                  f"(p {rho_d[1]:.2g}). Rows with |Δz| > 2 se: {len(sig)}; in {agree} of them "
                  "P(twin above) > 0.5 goes with Δz < 0 (and < 0.5 with Δz > 0)."]
        L.append("")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
