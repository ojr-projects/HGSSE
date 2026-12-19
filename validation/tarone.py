#!/usr/bin/env python
"""M12 validation: opt-in full Tarone testability (``scan(..., tarone="full")``).

Gates (docs/IMPLEMENTATION_PLAN.md, "M12 progress log"):

T1 correctness   the scan's ``n_testable_tarone`` equals the brute-force solve on the same
                 histogram of exact p_min (``hgsse.reference.brute_force_tarone``: exact p
                 of the extreme tables of every candidate) and is >= the unbinned exact
                 full-Tarone denominator, within one bin (0.01 decade); k = 2..6, with and
                 without strata, sparse and dense.
T2 FWER          null data: the statistical audit's 6 designs (every candidate enumerated)
                 plus stratified and LD-structured nulls (1000 Genomes and coalescent
                 haplotypes, k independently permuted segments: LD within each member's
                 segment, independence between members by construction); family-wise error
                 of exact p <= alpha / n_testable_tarone.
T3 power         planted table shifts on candidates of the full-Tarone family (the audit's
                 protocol): power with the minimal (n_testable) vs full denominator.
T4 cost          scan slowdown of tarone="full" per k on the CPU benchmark designs (window
                 topologies, M = 1024 / 4096), base build vs this build, default mode
                 included (medians of 3, same session).
T5 determinism   identical histograms and counts across thread counts and paths.

Usage:  python validation/tarone.py [--quick] [--only t1,t2,...] [--base-python DIR]
Writes validation/results/tarone[.quick].{json,md}.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.environ.get("HGSSE_PYPATH", os.path.join(REPO, "python")))

import hgsse  # noqa: E402
from hgsse import synth  # noqa: E402
from hgsse._native import core  # noqa: E402

RESULTS = os.path.join(HERE, "results")
NT = 4
ALPHA = 0.05
PED = "/home/oliver/data/hgsse_val_extras/20130606_g1k_3202_samples_ped_population.txt"


def _cache_path(name):
    """validation/cache/<name> of this checkout, else of the main checkout (read-only)."""
    p = os.path.join(HERE, "cache", name)
    if os.path.exists(p):
        return p
    out = subprocess.run(["git", "-C", REPO, "rev-parse", "--path-format=absolute",
                          "--git-common-dir"], capture_output=True, text=True).stdout.strip()
    q = os.path.join(os.path.dirname(out), "validation", "cache", name)
    if os.path.exists(q):
        return q
    raise FileNotFoundError(name)


def make_ds(X, min_maf=0.05):
    return hgsse.Dataset.from_numpy(np.ascontiguousarray(X, dtype=np.uint8), alphabet="binary",
                                    min_maf=min_maf)


def cp_hi(x, n):
    return float(stats.beta.ppf(0.975, x + 1, n - x)) if x < n else 1.0


# =======================================================================================
# T1: scan vs brute force
# =======================================================================================
def t1(quick, log):
    from hgsse import reference as ref
    W = {2: 12, 3: 8, 4: 7, 5: 7, 6: 7}
    rows = []
    ks = (2, 3, 4, 5, 6)
    kinds = {"rare": ((0.02, 0.1), 300), "wide": ((0.05, 0.5), 150),
             "dense": ((0.2, 0.5), 400)}
    for k in ks:
        for kind, (maf, M0) in kinds.items():
            for strat in (False, True):
                if quick and (kind == "wide" or (strat and k in (2, 6))):
                    continue
                L = (24 if quick else 36) if k <= 4 else (16 if quick else 24)
                seed = 1000 * k + len(kind) + 7 * strat
                M = M0 * (6 if k >= 5 else 1)   # k = 5, 6 need more samples to be testable
                if strat:
                    X, tr = synth.binary_mixture(M + 60, L, K=3, fst=0.05, maf=maf, rho=0.4,
                                                 seed=seed)
                    lab = tr.extra["labels"]
                else:
                    X, _ = synth.binary_ld(M, L, maf=maf, rho=0.5, seed=seed)
                    lab = None
                ds = make_ds(X, 0.0)
                t0 = time.time()
                res = hgsse.scan(ds, hgsse.Topology.window(k, W[k]), top_k=1, tarone="full",
                                 device="cpu", n_threads=NT, annotate=False,
                                 **({"strata": lab, "min_stratum_size": 20} if strat else {}))
                ts = time.time() - t0
                bf = ref.brute_force_tarone(X, ref.window(k, W[k]), alpha=ALPHA, labels=lab,
                                            min_stratum_size=20)
                t = res.extra["tarone"]
                je = bf["exact"][0]
                nt = res.n_testable
                cum_ok = bool(np.all(np.cumsum(t["histogram"]) >= np.cumsum(bf["hist"])))
                row = dict(k=k, kind=kind, strata=3 if strat else None, M=int(X.shape[0]),
                           n_evaluated=res.n_evaluated, n_testable=nt,
                           n_counted=t["n_counted"], j_scan=res.n_testable_tarone,
                           j_ref_binned=bf["binned"][0], j_exact=je,
                           equal_binned=res.n_testable_tarone == bf["binned"][0],
                           ge_exact=res.n_testable_tarone >= je,
                           gap_decades=math.log10(res.n_testable_tarone / je),
                           shift_exact=math.log10(max(nt, 1) / je),
                           shift_scan=math.log10(max(nt, 1) / res.n_testable_tarone),
                           cumulative_dominates=cum_ok, n_certain=t["n_certain"],
                           n_exact=t["n_exact"], n_bound=t["n_bound"],
                           scan_seconds=round(ts, 3))
                rows.append(row)
                log(f"  T1 k={k} {kind:5s} strata={row['strata']}: n_test {nt}, j scan "
                    f"{row['j_scan']} ref {row['j_ref_binned']} exact {je} "
                    f"(shift {row['shift_scan']:.2f} vs {row['shift_exact']:.2f}) "
                    f"bound {t['n_bound']} -> {'OK' if row['equal_binned'] and cum_ok else 'FAIL'}")
    return dict(rows=rows, all_equal=all(r["equal_binned"] for r in rows),
                all_ge=all(r["ge_exact"] for r in rows),
                all_dominate=all(r["cumulative_dominates"] for r in rows),
                max_gap_decades=max(r["gap_decades"] for r in rows))


# =======================================================================================
# T2: FWER on null data
# =======================================================================================
def _family_rejections(ds, cols, j, alphas, lab=None, ss=None, mss=20):
    """Exact-p rejections at alpha / j(alpha) over all candidates ``cols``: only candidates
    with p_min <= alpha / j can reject (p >= p_min), so the exact p is computed for those."""
    C = core()
    if ss is None:
        a = C.annotate_columns(ds.bits, cols, False, NT)
        T = np.ascontiguousarray(np.asarray(a["table"], dtype=np.int64))
        pm = np.asarray(C.tarone_log10_p_min(T, 0, NT))
    else:
        sa = ss.annotate(cols, exact=False, n_threads=NT)
        T = np.ascontiguousarray(np.asarray(sa["strata_table"], dtype=np.int64))
        pm = np.asarray(C.tarone_log10_p_min(T, mss, NT))
    out = {}
    for a_, jj in zip(alphas, j):
        thr = math.log10(a_ / jj)
        idx = np.flatnonzero(pm <= thr + 1e-9)
        v = 0
        for i in idx:
            lp = (C.exact_log10_p(T[i]) if ss is None
                  else C.exact_log10_p_stratified(T[i], mss))
            v += lp <= thr
        out[a_] = int(v)
    return out, pm


def _fwer_rep(ds, topo, alphas, lab=None, mss=20, check_columns=False):
    kw = {}
    ss = None
    if lab is not None:
        from hgsse.strata import SampleStrata
        ss = SampleStrata.from_labels(np.asarray(lab), ds.bits, min_stratum_size=mss,
                                      n_threads=NT)
        kw = dict(strata=ss)
    res = hgsse.scan(ds, topo, top_k=1, tarone="full", tarone_alpha=min(alphas),
                     device="cpu", n_threads=NT, annotate=False, **kw)
    js = [res.tarone_count(a)["n_testable_tarone"] for a in alphas]
    _, _, cols = topo.enumerate(int(ds.L), int(ds.c))
    cols = np.ascontiguousarray(cols[np.asarray(ds.col_valid)[cols].all(axis=1)], dtype=np.int64)
    V, pm = _family_rejections(ds, cols, js, alphas, lab, ss, mss)
    # minimal Tarone for comparison (exact p of every candidate with p_min <= alpha / n_test)
    nt = max(res.n_testable, 1)
    Vmin, _ = _family_rejections(ds, cols, [nt] * len(alphas), alphas, lab, ss, mss)
    chk = None
    if check_columns:   # the annotated column gives the same rejections
        r2 = hgsse.scan(ds, topo, top_k=len(cols) + 1, tarone="full",
                        tarone_alpha=min(alphas), device="cpu", n_threads=NT, **kw)
        col = np.asarray(r2.hits.data["log10_p_exact_tarone_bonf"])
        chk = int(np.sum(col <= math.log10(min(alphas)))) == V[min(alphas)]
    return dict(n_evaluated=res.n_evaluated, n_testable=res.n_testable, j=js, V=V, Vmin=Vmin,
                check=chk)


FWER_DESIGNS = [
    # the audit's six (validation/audit_stats.py q1)
    ("k2_iid_rare", dict(k=2, M=150, L=150, W=40, maf=(0.02, 0.1), min_maf=0.01, rho=0.0,
                         iid=True)),
    ("k3_ld_rare", dict(k=3, M=200, L=100, W=20, maf=(0.03, 0.12), min_maf=0.01, rho=0.5)),
    ("k4_ld_wide", dict(k=4, M=300, L=80, W=12, maf=(0.05, 0.5), min_maf=0.05, rho=0.5)),
    ("k5_ld_wide", dict(k=5, M=500, L=60, W=10, maf=(0.05, 0.5), min_maf=0.05, rho=0.5)),
    ("k3_strata4", dict(k=3, M=400, L=80, W=15, maf=(0.05, 0.5), min_maf=0.05, rho=0.3,
                        strata_K=4)),
    ("k4_strata8", dict(k=4, M=480, L=60, W=12, maf=(0.05, 0.5), min_maf=0.05, rho=0.3,
                        strata_K=8)),
    # added: stratified with many thin strata, k = 3 rare
    ("k4_strata20_thin", dict(k=4, M=1000, L=50, W=10, maf=(0.05, 0.5), min_maf=0.05,
                              rho=0.3, strata_K=20)),
    ("k3_ld_rare_M1000", dict(k=3, M=1000, L=80, W=15, maf=(0.02, 0.08), min_maf=0.01,
                              rho=0.5)),
]


def synthetic_null(kw, sd):
    lab = None
    if kw.get("strata_K"):
        X, tr = synth.binary_mixture(kw["M"], kw["L"], K=kw["strata_K"], fst=0.05,
                                     maf=kw["maf"], rho=kw["rho"], seed=sd)
        lab = tr.extra["labels"]
    elif kw.get("iid"):
        X, _ = synth.binary_iid(kw["M"], kw["L"], maf=kw["maf"], seed=sd)
    else:
        X, _ = synth.binary_ld(kw["M"], kw["L"], maf=kw["maf"], rho=kw["rho"], seed=sd)
    return X, lab


_REAL = {}


def load_haps(which):
    """Founder haplotypes of the 1000 Genomes slice (EUR / all with super-population labels)
    or the coalescent OOA simulation (EUR / pooled with population labels); read-only."""
    if which in _REAL:
        return _REAL[which]
    if which.startswith("1kG"):
        z = np.load(_cache_path("human_ld_slice.npz"), allow_pickle=False)
        H = np.unpackbits(z["haps_packed"], axis=1, count=int(z["n_snps"]))
        samples = list(z["samples"].astype(str))
        ped = {}
        with open(PED) as f:
            head = f.readline().split()
            ix = {h: i for i, h in enumerate(head)}
            for line in f:
                p = line.split()
                if p:
                    ped[p[ix["SampleID"]]] = p
        sup = np.repeat([ped[s][ix["Superpopulation"]] for s in samples], 2)
        fnd = np.repeat([ped[s][ix["FatherID"]] == "0" and ped[s][ix["MotherID"]] == "0"
                         for s in samples], 2)
        chrom = z["chrom"].astype(str)
        _REAL[which] = dict(H=H[fnd], lab=sup[fnd], chrom=chrom)
    else:
        z = np.load(_cache_path("coalescent_OOA_5000_s0.npz"), allow_pickle=False)
        H = np.unpackbits(z["haps_packed"], axis=1, count=int(z["n_snps"]))
        _REAL[which] = dict(H=H, lab=z["hap_pop"].astype(str), chrom=z["chrom"].astype(str))
    return _REAL[which]


def segment_null(which, k, L0, w, rng, pop=None, strat=False, min_maf=0.05):
    """k segments of L0 consecutive SNPs (random starts; LD within each), haplotype rows of
    each segment permuted independently (within the stratum label when ``strat``), laid out
    with w invalid (monomorphic) padding columns between segments. With the topology
    split(blocks=(1,)*k, gap_min=L0, gap_max=L0 + 2w) every valid candidate has one site per
    segment, so the k sites are independent (exactly, by the permutation): a null of every
    order with LD-structured dependence between candidates."""
    d = load_haps(which)
    H, lab = d["H"], d["lab"]
    if pop is not None:
        keep = lab == pop
        H, lab = H[keep], lab[keep]
    M, Ltot = H.shape
    f = H.mean(axis=0)
    ok = np.minimum(f, 1 - f) >= min_maf
    good = np.flatnonzero(ok)
    parts = []
    for b in range(k):
        while True:
            s0 = int(rng.integers(0, Ltot - 4 * L0))
            seg = good[(good >= s0)][:L0]
            if seg.size == L0:
                break
        Xs = H[:, seg]
        if strat:
            perm = np.arange(M)
            for g in np.unique(lab):
                ix = np.flatnonzero(lab == g)
                perm[ix] = ix[rng.permutation(ix.size)]
        else:
            perm = rng.permutation(M)
        parts.append(Xs[perm])
        if b < k - 1:
            parts.append(np.zeros((M, w), np.uint8))
    X = np.concatenate(parts, axis=1)
    return X, (lab if strat else None)


def segment_topology(k, L0, w):
    """One site per segment. k <= 3: split(blocks=(1,)*k) (gaps L0..L0 + 2w). k >= 4 (split
    has at most 3 blocks): one pattern block with offsets i (L0 + w) + d_i, |d_i| <= w, so a
    site that leaves its segment lands in the w monomorphic padding columns (invalid)."""
    if k <= 3:
        return hgsse.Topology.split(blocks=(1,) * k, inner_w=1, gap_min=L0, gap_max=L0 + 2 * w)
    P = L0 + w
    rows = list(itertools.product(*[range(i * P - w, i * P + w + 1) for i in range(1, k)]))
    return hgsse.Topology.from_patterns([rows], max_rows=len(rows))


def t2(quick, log):
    alphas = (0.05, 0.2, 0.5)
    nrep = 12 if quick else 1000
    out = []
    designs = list(FWER_DESIGNS)
    if quick:
        designs = [designs[1], designs[4]]
    for i, (name, kw) in enumerate(designs):
        t0 = time.time()
        reps = []
        topo = hgsse.Topology.window(kw["k"], kw["W"])
        for r in range(nrep):
            X, lab = synthetic_null(kw, (500 + i) * 100003 + r)
            ds = make_ds(X, kw["min_maf"])
            reps.append(_fwer_rep(ds, topo, alphas, lab, check_columns=(r == 0)))
        out.append(_fwer_summary(name, kw, reps, alphas, time.time() - t0, log))
    # LD-structured real-haplotype nulls (independently permuted segments)
    real = [("1kG_EUR_seg_k3", "1kG", dict(k=3, L0=40, w=5, pop="EUR", strat=False)),
            ("1kG_EUR_seg_k4", "1kG", dict(k=4, L0=30, w=3, pop="EUR", strat=False)),
            ("1kG_super5_seg_k3_strata", "1kG", dict(k=3, L0=30, w=4, pop=None, strat=True)),
            ("1kG_super5_seg_k4_strata", "1kG", dict(k=4, L0=24, w=3, pop=None, strat=True)),
            ("coal_EUR_seg_k4", "coal", dict(k=4, L0=30, w=3, pop="EUR", strat=False))]
    nrep_real = 6 if quick else 1000
    if quick:
        real = real[:1]
    for j, (name, which, kw) in enumerate(real):
        t0 = time.time()
        rng = np.random.default_rng(9000 + j)
        topo = segment_topology(kw["k"], kw["L0"], kw["w"])
        reps = []
        for r in range(nrep_real):
            X, lab = segment_null(which, kw["k"], kw["L0"], kw["w"], rng, pop=kw["pop"],
                                  strat=kw["strat"])
            ds = make_ds(X, 0.05)
            reps.append(_fwer_rep(ds, topo, alphas, lab, check_columns=(r == 0)))
        out.append(_fwer_summary(name, dict(kw, source=which), reps, alphas,
                                 time.time() - t0, log))
    return out


def _fwer_summary(name, kw, reps, alphas, secs, log):
    n = len(reps)
    rec = dict(design=name, params={k: (list(v) if isinstance(v, tuple) else v)
                                    for k, v in kw.items()}, n_rep=n,
               n_evaluated_median=float(np.median([r["n_evaluated"] for r in reps])),
               n_testable_median=float(np.median([r["n_testable"] for r in reps])),
               j_median=float(np.median([r["j"][0] for r in reps])),
               shift_median=float(np.median([math.log10(max(r["n_testable"], 1) / r["j"][0])
                                             for r in reps])),
               column_check=[r["check"] for r in reps if r["check"] is not None],
               seconds=round(secs, 1), rates={})
    for ai, a_ in enumerate(alphas):
        d = {}
        for key, field in (("full", "V"), ("minimal", "Vmin")):
            v = np.array([r[field][a_] for r in reps])
            x = int((v > 0).sum())
            d[key] = dict(fwer=x / n, fwer_hi95=cp_hi(x, n), mean_V=float(v.mean()),
                          within=bool(x / n <= a_ or cp_lo(x, n) <= a_))
        rec["rates"][str(a_)] = d
    a = rec["rates"][str(ALPHA)]
    log(f"  T2 {name}: n_test {rec['n_testable_median']:.0f} -> j {rec['j_median']:.0f} "
        f"({rec['shift_median']:+.2f} dec); FWER@0.05 full {a['full']['fwer']:.3f} "
        f"(hi95 {a['full']['fwer_hi95']:.3f}) minimal {a['minimal']['fwer']:.3f}; "
        f"@0.5 full {rec['rates']['0.5']['full']['fwer']:.3f} [{rec['seconds']}s]")
    return rec


def cp_lo(x, n):
    return float(stats.beta.ppf(0.025, x, n - x + 1)) if x > 0 else 0.0


# =======================================================================================
# T3: power (the audit's protocol, with the scan's denominators)
# =======================================================================================
def _sgn(k):
    x = np.arange(1 << k)
    pc = np.array([bin(int(v)).count("1") for v in x])
    return np.where(((k - pc) & 1) == 1, -1, 1).astype(np.int64)


def t3(quick, log):
    from hgsse.tuner import _draw_candidates
    W = {2: 50, 3: 20, 4: 12, 5: 10, 6: 9}
    designs = [("syn_ld_wide", 4, 200, None), ("syn_ld_rare", 3, 1000, None),
               ("syn_ld_rare", 4, 1000, None), ("syn_ld_rare", 4, 5000, None),
               ("syn_mix_strata20", 4, 1000, 20), ("1kG_EUR_founders", 4, None, None)]
    spectra = {"syn_ld_wide": ((0.05, 0.5), 0.05), "syn_ld_rare": ((0.02, 0.08), 0.01)}
    if quick:
        designs = designs[:2]
    L = 600 if quick else 2000
    n_pow = 150 if quick else 400
    out = []
    C = core()
    for name, k, M, S in designs:
        t0 = time.time()
        lab = None
        if name == "1kG_EUR_founders":
            d = load_haps("1kG")
            X = d["H"][d["lab"] == "EUR"]
            ds = make_ds(X, 0.05)
        elif S:
            X, tr = synth.binary_mixture(M, L, K=S, fst=0.05, maf=(0.05, 0.5), rho=0.5,
                                         seed=77 + S)
            lab = tr.extra["labels"]
            ds = make_ds(X, 0.05)
        else:
            maf, mm = spectra[name]
            X, _ = synth.binary_ld(M, L, maf=maf, rho=0.5, seed=1000 + M)
            ds = make_ds(X, mm)
        topo = hgsse.Topology.window(k, W[k])
        ss = None
        kw = {}
        if lab is not None:
            from hgsse.strata import SampleStrata
            ss = SampleStrata.from_labels(np.asarray(lab), ds.bits, min_stratum_size=20,
                                          n_threads=NT)
            kw = dict(strata=ss)
        res = hgsse.scan(ds, topo, top_k=1, tarone="full", device="cpu", n_threads=NT,
                         annotate=False, **kw)
        nt, j = res.n_testable, res.n_testable_tarone
        thr_min, thr_full = math.log10(ALPHA / max(nt, 1)), math.log10(ALPHA / j)
        rng = np.random.default_rng(k * 31 + (M or 0))
        Ccount = topo.count(int(ds.L), int(ds.c))
        cols, _, _ = _draw_candidates(topo, int(ds.L), int(ds.c), ds.col_valid, 20000, rng,
                                      Ccount, topo.rank_space_size(int(ds.L), int(ds.c)))
        if ss is None:
            T = np.asarray(C.annotate_columns(ds.bits, cols, False, NT)["table"], np.int64)
            pm = np.asarray(C.tarone_log10_p_min(np.ascontiguousarray(T), 0, NT))
            testable = np.array([_support(t, k) > 1 for t in T])
        else:
            sa = ss.annotate(cols, exact=False, n_threads=NT)
            TS = np.asarray(sa["strata_table"], np.int64)
            inf = np.asarray(sa["strata_informative"]).astype(bool)
            pm = np.asarray(C.tarone_log10_p_min(np.ascontiguousarray(TS), 20, NT))
            testable = inf.any(axis=1)
        fam = np.flatnonzero(testable & (pm <= thr_full))
        share = fam.size / max(int(testable.sum()), 1)
        idx = rng.choice(fam, size=min(n_pow, fam.size), replace=False) if fam.size else fam
        zN = float(stats.norm.isf(ALPHA / max(nt, 1) / 2))
        s_ = _sgn(k)
        curve = []
        for mult in ((0.6, 1.0, 1.5) if quick else (0.6, 0.8, 1.0, 1.2, 1.5, 2.0)):
            if idx.size == 0:
                break
            if ss is None:
                T0 = T[idx]
                V = np.sum(1.0 / (T0 + 0.5), axis=1)
                D = np.maximum(1, np.round(mult * zN / np.sqrt(V))).astype(np.int64)
                room_p = np.min(np.where(s_[None, :] < 0, T0, 1 << 62), axis=1)
                room_m = np.min(np.where(s_[None, :] > 0, T0, 1 << 62), axis=1)
                sign = np.where(room_p >= room_m, 1, -1)
                Dc = np.minimum(D, np.maximum(room_p, room_m))
                Tp = T0 + (sign * Dc)[:, None] * s_[None, :]
                lp = np.array([C.exact_log10_p(np.ascontiguousarray(t)) for t in Tp])
            else:
                T0 = TS[idx]
                infi = inf[idx]
                Vh = np.sum(1.0 / (T0 + 0.5), axis=2)
                I = np.where(infi, 1.0 / Vh, 0.0).sum(1)
                th = mult * zN / np.sqrt(np.maximum(I, 1e-300))
                D = np.where(infi, np.round(th[:, None] / Vh), 0).astype(np.int64)
                room_p = np.min(np.where(s_[None, None, :] < 0, T0, 1 << 62), axis=2)
                room_m = np.min(np.where(s_[None, None, :] > 0, T0, 1 << 62), axis=2)
                gp = np.minimum(D, room_p).sum(1)
                gm = np.minimum(D, room_m).sum(1)
                sign = np.where(gp >= gm, 1, -1)
                Dc = np.where(sign[:, None] > 0, np.minimum(D, room_p), np.minimum(D, room_m))
                TSp = T0 + (sign[:, None] * Dc)[:, :, None] * s_[None, None, :]
                lp = np.array([C.exact_log10_p_stratified(np.ascontiguousarray(t), 20)
                               for t in TSp])
            curve.append(dict(z_mult=mult, power_minimal=float(np.mean(lp <= thr_min)),
                              power_full=float(np.mean(lp <= thr_full))))
        rec = dict(design=name, k=k, M=int(ds.M), strata=S, n_testable=nt, j=j,
                   shift=math.log10(max(nt, 1) / j), share_testable_in_family=share,
                   n_planted=int(idx.size), curve=curve,
                   gain_at_zN=next((c["power_full"] - c["power_minimal"] for c in curve
                                    if c["z_mult"] == 1.0), None),
                   gain_max=max((c["power_full"] - c["power_minimal"] for c in curve),
                                default=None),
                   seconds=round(time.time() - t0, 1))
        out.append(rec)
        c1 = next((c for c in curve if c["z_mult"] == 1.0), None)
        log(f"  T3 {name} k={k} M={rec['M']} S={S}: shift {rec['shift']:.2f} dec, family "
            f"{share:.3f} of testable; power at z_N "
            + (f"{c1['power_minimal']:.2f} -> {c1['power_full']:.2f}" if c1 else "-")
            + f" (max gain {rec['gain_max']}) [{rec['seconds']}s]")
    return out


def _support(t, k):
    s = _sgn(k)
    return int(t[s > 0].min()) + int(t[s < 0].min()) + 1


# =======================================================================================
# T4: cost (subprocess per build so the base and this build run in one session)
# =======================================================================================
COST_W = {2: 50, 3: 20, 4: 12, 5: 10, 6: 9}
COST_L = {(2, 1024): 150000, (3, 1024): 60000, (4, 1024): 15000, (5, 1024): 6000,
          (6, 1024): 3000, (2, 4096): 40000, (3, 4096): 20000, (4, 4096): 6000,
          (5, 4096): 2000, (6, 4096): 1000}


def cost_worker(spec):
    """Run in a subprocess: time scans of the given designs (median of `reps`)."""
    from hgsse.scan import scan_bits
    out = []
    for d in spec["designs"]:
        rng = np.random.default_rng(d["seed"])
        f = rng.uniform(0.1, 0.5, d["L"]).astype(np.float32)
        X = (rng.random((d["M"], d["L"]), dtype=np.float32) < f[None, :]).astype(np.uint8)
        bits = core().BitMatrix(X)
        topo = hgsse.Topology.window(d["k"], COST_W[d["k"]])
        kw = {}
        ss = None
        if d.get("strata"):
            from hgsse.strata import SampleStrata
            lab = np.arange(d["M"]) % d["strata"]
            ss = SampleStrata.from_labels(lab, bits, min_stratum_size=20, n_threads=NT)
            kw = dict(sample_strata=ss)
        for mode in d["modes"]:
            if mode == "full":
                kw2 = dict(kw, tarone="full")
            else:
                kw2 = dict(kw)
            ts = []
            res = None
            for _ in range(spec["reps"]):
                res = scan_bits(bits, 1, None, topo, top_k=100, n_threads=NT, device="cpu",
                                **kw2)
                ts.append(res.seconds)
            rec = dict(k=d["k"], M=d["M"], L=d["L"], strata=d.get("strata"), mode=mode,
                       seconds=float(np.median(ts)), all_seconds=ts,
                       n_evaluated=res.n_evaluated,
                       hits_digest=float(np.sum(res.hits.score)) + float(np.sum(res.hits.rank)))
            if mode == "full":
                t = res.extra["tarone"]
                rec.update(n_testable=res.n_testable, j=res.n_testable_tarone,
                           certain=t["n_certain"], exact=t["n_exact"], bound=t["n_bound"])
            out.append(rec)
    print(json.dumps(out))


def t4(quick, log, base_python):
    reps = 3
    designs = []
    for M in ((1024,) if quick else (1024, 4096)):
        for k in (2, 3, 4, 5, 6):
            L = COST_L[(k, M)] // (8 if quick else 1)
            designs.append(dict(k=k, M=M, L=L, seed=k * 7 + M))
    if not quick:
        designs += [dict(k=3, M=2048, L=10000, seed=5, strata=4),
                    dict(k=4, M=2048, L=4000, seed=6, strata=4)]
    env = dict(os.environ)
    results = {}
    load = []
    for build, pypath in (("base", base_python), ("new", os.path.join(REPO, "python"))):
        if pypath is None or not os.path.isdir(pypath):
            log(f"  T4: no {build} build at {pypath}; skipped")
            continue
        modes = ("minimal",) if build == "base" else ("minimal", "full")
        spec = dict(reps=reps, designs=[dict(d, modes=modes) for d in designs])
        env["HGSSE_PYPATH"] = pypath
        load.append(os.getloadavg()[0])
        p = subprocess.run([sys.executable, __file__, "--cost-worker", json.dumps(spec)],
                           env=env, capture_output=True, text=True, cwd=REPO)
        if p.returncode != 0:
            raise RuntimeError(p.stderr[-3000:])
        results[build] = json.loads(p.stdout.strip().splitlines()[-1])
    load.append(os.getloadavg()[0])
    rows = []
    for i, d in enumerate(designs):
        def pick(build, mode):
            for r in results.get(build, []):
                if (r["k"], r["M"], r["L"], r["strata"], r["mode"]) == (
                        d["k"], d["M"], d["L"], d.get("strata"), mode):
                    return r
            return None
        b, nm, nf = pick("base", "minimal"), pick("new", "minimal"), pick("new", "full")
        row = dict(k=d["k"], M=d["M"], L=d["L"], strata=d.get("strata"),
                   n_evaluated=nm["n_evaluated"], base_s=b["seconds"] if b else None,
                   minimal_s=nm["seconds"], full_s=nf["seconds"],
                   default_ratio=(nm["seconds"] / b["seconds"]) if b else None,
                   full_ratio=nf["seconds"] / nm["seconds"],
                   hits_identical=(b is None or b["hits_digest"] == nm["hits_digest"])
                   and nm["hits_digest"] == nf["hits_digest"],
                   n_testable=nf["n_testable"], j=nf["j"], certain=nf["certain"],
                   exact=nf["exact"], bound=nf["bound"])
        rows.append(row)
        log(f"  T4 k={d['k']} M={d['M']} S={d.get('strata')}: base "
            f"{row['base_s'] if row['base_s'] is None else round(row['base_s'], 3)} s, "
            f"minimal {row['minimal_s']:.3f} s, full {row['full_s']:.3f} s "
            f"(x{row['full_ratio']:.2f}); certain {row['certain']}, exact {row['exact']}, "
            f"bound {row['bound']}")
    return dict(rows=rows, reps=reps, threads=NT, loadavg=load)


# =======================================================================================
# T5: determinism
# =======================================================================================
def t5(quick, log):
    from hgsse.scan import scan_bits
    rows = []
    designs = [("rare_k4", 4, 7, None), ("wide_k3", 3, 10, None), ("strata_k3", 3, 8, 5),
               ("dense_k2", 2, 30, None), ("rare_k5", 5, 8, None)]
    if quick:
        designs = designs[:3]
    for name, k, W, S in designs:
        if S:
            X, tr = synth.binary_mixture(600, 120, K=S, fst=0.05, maf=(0.05, 0.5), rho=0.4,
                                         seed=k)
            lab = tr.extra["labels"]
        else:
            maf = (0.02, 0.1) if "rare" in name else (0.05, 0.5)
            X, _ = synth.binary_ld(800, 150, maf=maf, rho=0.5, seed=k)
            lab = None
        ds = make_ds(X, 0.01)
        topo = hgsse.Topology.window(k, W)
        hs, js = [], []
        configs = [("fast", 1), ("fast", 2), ("fast", 4), ("simple", 3), ("fast", 4)]
        for path, nt in configs:
            r = hgsse.scan(ds, topo, top_k=10, tarone="full", device="cpu", path=path,
                           n_threads=nt, annotate=False,
                           **({"strata": lab} if lab is not None else {}))
            hs.append(r.extra["tarone"]["histogram"])
            js.append(r.n_testable_tarone)
        same = all(np.array_equal(h, hs[0]) for h in hs) and len(set(js)) == 1
        rows.append(dict(design=name, k=k, configs=[f"{p}/{n}" for p, n in configs], j=js[0],
                         identical=same))
        log(f"  T5 {name}: j {js[0]} identical over {len(configs)} runs: {same}")
    return dict(rows=rows, all_identical=all(r["identical"] for r in rows))


# =======================================================================================
# Report
# =======================================================================================
def write_md(out, path):
    L = []
    q = out["quick"]
    L.append(f"# M12 full Tarone validation{' (quick)' if q else ''}\n")
    L.append(f"Generated by `validation/tarone.py{' --quick' if q else ''}` "
             f"({out['date']}, git {out['git']}, {out['seconds']:.0f} s). At most {NT} threads; "
             "machine shared with other jobs. alpha = 0.05 familywise unless stated.\n")
    if "t1" in out:
        t = out["t1"]
        L.append("## T1 — scan count vs brute force\n")
        L.append("Every candidate of a window topology; brute force = exact p of both extreme "
                 "tables of every testable candidate (`reference.brute_force_tarone`). "
                 "`j scan` = `n_testable_tarone`; `j ref` = the same histogram solve on the "
                 "exact values; `j exact` = unbinned full-Tarone denominator.\n")
        L.append(f"All equal to the binned reference: **{t['all_equal']}**; all >= exact: "
                 f"**{t['all_ge']}**; cumulative histogram dominates the reference at every "
                 f"bin: **{t['all_dominate']}**; largest gap to the exact denominator "
                 f"{t['max_gap_decades']:.4f} decades.\n")
        L.append("| k | spectrum | strata | M | n_testable | j scan | j ref | j exact | "
                 "shift scan / exact (dec) | certain / exact / bound |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in t["rows"]:
            L.append(f"| {r['k']} | {r['kind']} | {r['strata'] or '–'} | {r['M']} | "
                     f"{r['n_testable']} | {r['j_scan']} | {r['j_ref_binned']} | {r['j_exact']} "
                     f"| {r['shift_scan']:.3f} / {r['shift_exact']:.3f} | {r['n_certain']} / "
                     f"{r['n_exact']} / {r['n_bound']} |")
        L.append("")
    if "t2" in out:
        L.append("## T2 — family-wise error on null data\n")
        L.append("Rejection: exact p <= alpha / n_testable_tarone(alpha) (full) or alpha / "
                 "n_testable (minimal), over every candidate. FWER = share of replicates "
                 "with any rejection; hi95 = Clopper–Pearson upper bound; mean V = mean "
                 "number of rejections (bounded by alpha under Bonferroni/Tarone). `seg` "
                 "designs: k segments of real haplotypes (LD within each), rows permuted "
                 "independently per segment (within super-population with strata), one site "
                 "per segment (exact null of every order).\n")
        L.append("| design | reps | n_testable | j | shift (dec) | FWER full 0.05 (hi95) | "
                 "minimal 0.05 | full 0.2 | full 0.5 | mean V full 0.05 / 0.2 / 0.5 | "
                 "column check |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in out["t2"]:
            a = r["rates"]
            L.append(f"| {r['design']} | {r['n_rep']} | {r['n_testable_median']:.0f} | "
                     f"{r['j_median']:.0f} | {r['shift_median']:.2f} | "
                     f"{a['0.05']['full']['fwer']:.3f} ({a['0.05']['full']['fwer_hi95']:.3f}) | "
                     f"{a['0.05']['minimal']['fwer']:.3f} | {a['0.2']['full']['fwer']:.3f} | "
                     f"{a['0.5']['full']['fwer']:.3f} | {a['0.05']['full']['mean_V']:.3f} / "
                     f"{a['0.2']['full']['mean_V']:.3f} / {a['0.5']['full']['mean_V']:.3f} | "
                     f"{all(r['column_check']) if r['column_check'] else '–'} |")
        L.append("")
    if "t3" in out:
        L.append("## T3 — power, minimal vs full denominator\n")
        L.append("Random candidates of the full-Tarone family (p_min <= alpha / j; the others "
                 "cannot reject under either rule) get a planted table shift putting their "
                 "Woolf z at a multiple of z_N (two-sided normal quantile at alpha / "
                 "n_testable), clipped to the table's room; exact p; the audit's protocol "
                 "with the scan's own denominators.\n")
        L.append("| design | k | M | strata | n_testable | j | shift | family share | "
                 "power at z_N minimal → full | max gain |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in out["t3"]:
            c1 = next((c for c in r["curve"] if c["z_mult"] == 1.0), None)
            L.append(f"| {r['design']} | {r['k']} | {r['M']} | {r['strata'] or '–'} | "
                     f"{r['n_testable']} | {r['j']} | {r['shift']:.2f} | "
                     f"{r['share_testable_in_family']:.3f} | "
                     + (f"{c1['power_minimal']:.2f} → {c1['power_full']:.2f}" if c1 else "–")
                     + f" | {r['gain_max'] if r['gain_max'] is None else round(r['gain_max'], 2)} |")
        L.append("")
    if "t4" in out:
        t = out["t4"]
        L.append("## T4 — cost\n")
        L.append(f"Window topologies (W = 50/20/12/10/9 at k = 2..6), MAF U(0.1, 0.5), top-K "
                 f"(100) g2 scans, {t['threads']} threads, median of {t['reps']} runs, base "
                 f"build and this build in the same session (load average "
                 f"{', '.join(f'{x:.1f}' for x in t['loadavg'])}). `default/base`: this "
                 "build's default mode over the base build; `full/default`: tarone='full' "
                 "over the default mode.\n")
        L.append("| k | M | strata | candidates | base s | default s | full s | default/base | "
                 "full/default | hits identical | certain / exact / bound |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in t["rows"]:
            base = "–" if r["base_s"] is None else f"{r['base_s']:.3f}"
            dr = "–" if r["default_ratio"] is None else f"{r['default_ratio']:.2f}"
            L.append(f"| {r['k']} | {r['M']} | {r['strata'] or '–'} | {r['n_evaluated']:,} | "
                     f"{base} | {r['minimal_s']:.3f} | {r['full_s']:.3f} | {dr} | "
                     f"{r['full_ratio']:.2f} | {r['hits_identical']} | {r['certain']:,} / "
                     f"{r['exact']:,} / {r['bound']:,} |")
        L.append("")
    if "t5" in out:
        t = out["t5"]
        L.append("## T5 — determinism\n")
        L.append(f"All identical: **{t['all_identical']}**.\n")
        L.append("| design | k | runs (path/threads) | j | identical |")
        L.append("|---|---|---|---|---|")
        for r in t["rows"]:
            L.append(f"| {r['design']} | {r['k']} | {', '.join(r['configs'])} | {r['j']} | "
                     f"{r['identical']} |")
        L.append("")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        f = float(x)
        return f if math.isfinite(f) else None
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="t1,t2,t3,t4,t5")
    ap.add_argument("--base-python", default=os.path.join(REPO, "build_base", "src_tree", "python"),
                    help="python/ directory of the base build for T4 (with its _core .so)")
    ap.add_argument("--cost-worker", default=None)
    ap.add_argument("--merge", action="store_true",
                    help="with --only: update those gates in the existing tarone[.quick].json")
    args = ap.parse_args(argv)
    if args.cost_worker:
        cost_worker(json.loads(args.cost_worker))
        return
    only = set(args.only.split(","))
    t00 = time.time()
    lines = []

    def log(m):
        print(m, flush=True)
        lines.append(m)

    git = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    if subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--untracked-files=no",
                       "--", "src", "python", "CMakeLists.txt"],
                      capture_output=True, text=True).stdout.strip():
        git += "+dirty"
    out = dict(quick=bool(args.quick), date=time.strftime("%Y-%m-%d"), git=git)
    if "t1" in only:
        out["t1"] = t1(args.quick, log)
    if "t5" in only:
        out["t5"] = t5(args.quick, log)
    if "t4" in only:
        out["t4"] = t4(args.quick, log, args.base_python)
    if "t3" in only:
        out["t3"] = t3(args.quick, log)
    if "t2" in only:
        out["t2"] = t2(args.quick, log)
    out["seconds"] = time.time() - t00
    os.makedirs(RESULTS, exist_ok=True)
    stem = "tarone.quick" if args.quick else "tarone"
    if args.merge and os.path.exists(os.path.join(RESULTS, stem + ".json")):
        with open(os.path.join(RESULTS, stem + ".json")) as f:
            prev = json.load(f)
        prev.update({k: v for k, v in out.items() if k != "seconds"})
        prev.setdefault("merged", []).append(dict(only=sorted(only), git=git,
                                                  date=out["date"]))
        out = prev
    elif only != {"t1", "t2", "t3", "t4", "t5"}:
        stem += "." + "_".join(sorted(only))
    with open(os.path.join(RESULTS, stem + ".json"), "w") as f:
        json.dump(_jsonable(out), f, indent=1)
    write_md(out, os.path.join(RESULTS, stem + ".md"))
    log(f"done in {out['seconds']:.0f} s -> validation/results/{stem}.{{json,md}}")


if __name__ == "__main__":
    main()
