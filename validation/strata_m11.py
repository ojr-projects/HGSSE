"""M11 gates: fast exact stratified p (tilted computation) and the conditional score / sparse
strata flag at annotation.

Run from the repository root (the virtualenv is the main checkout's .venv):

    .venv/bin/python validation/strata_m11.py            # full  -> results/strata_m11.{json,md}
    .venv/bin/python validation/strata_m11.py --quick    # minutes -> results/strata_m11.quick.*
    .venv/bin/python validation/strata_m11.py --only p1a,p2b

Sections (docs/IMPLEMENTATION_PLAN.md "M11"):
  p1a  tilted vs convolution on >= 2,000 random tables (k = 2..6, S = 2..100, balanced and
       rare, null to extreme effects, p down to the underflow regime), the pure-Python
       reference on small tables, and an independent linear-space check at M = 1e5..1e6
       (where the convolution is infeasible; also the audit prototype's values)
  p1b  automatic choice below the switch: bit-identical to the convolution
  p1c  cost per hit table before (convolution) / after (automatic), k = 2, 3, 4,
       M = 5e3..1e6, S = 2, 10, 100; single-threaded medians of 3
  p1d  thousands of strata (S = 1,000-5,000): agreement and cost
  p2a  z_score (engine) = audit statistic (sign convention: z = -audit z) = reference
  p2b  null calibration on the audit's Q3 grid from the engine columns, and the real
       founders arms (26 population / 5 super-population strata)
  p2c  calibration at small p (1e-2 .. 1e-5) with many null candidates
  p2d  the sparse_strata flag: false alarms / misses against "asymptotic p within tolerance"
  cost the added annotation cost of the new columns

Threads: at most 4 for annotation; timings single-threaded (OMP_NUM_THREADS=1 for the table
functions, which are serial). Data: synthetic, plus the 1000 Genomes founders slice cached
by human_ld.py (read-only, via audit_stats.load_founders).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, HERE)

import audit_stats as A  # noqa: E402
from hgsse import reference as ref  # noqa: E402
from hgsse._native import core  # noqa: E402
from hgsse.strata import SampleStrata, SPARSE_MFC  # noqa: E402

RESULTS = os.path.join(HERE, "results")
NT = 4
C = core()
MSS = 20


def med_time(f, n=3):
    ts = []
    v = None
    for _ in range(n):
        t0 = time.perf_counter()
        v = f()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), v


# =======================================================================================
# Table generators
# =======================================================================================
def random_strata_tables(rng, k=None, S=None):
    """One random (S, 2^k) set of stratum tables: k 2..6, S 2..100, per-stratum sizes and
    allele frequencies varying around a base (balanced .. rare), effect none .. extreme
    (a common shift along s in most strata, sometimes opposite)."""
    k = int(rng.integers(2, 7)) if k is None else k
    S = int(rng.choice([2, 3, 5, 10, 20, 50, 100])) if S is None else S
    base = float(rng.choice([0.5, 0.3, 0.1, 0.05, 0.02]))
    Mh = int(rng.choice([25, 60, 150, 400, 1000, 3000]))
    eff = str(rng.choice(["null", "null", "weak", "mid", "strong", "extreme"]))
    x = np.arange(1 << k)
    bits = (x[:, None] >> np.arange(k - 1, -1, -1)[None, :]) & 1
    s = ref.sign_vector(k).astype(np.int64)
    out = []
    for _ in range(S):
        n = max(5, int(Mh * rng.uniform(0.3, 1.7)))
        ph = np.clip(base * rng.uniform(0.5, 1.5, size=k), 0.005, 0.995)
        pr = np.prod(np.where(bits == 1, ph, 1 - ph), axis=1)
        t = rng.multinomial(n, pr).astype(np.int64)
        if eff != "null":
            frac = dict(weak=0.02, mid=0.08, strong=0.3, extreme=1.0)[eff]
            sg = 1 if rng.random() < 0.85 else -1
            cap = int(t[s < 0].min()) if sg > 0 else int(t[s > 0].min())
            u = min(cap, int(round(frac * n / (1 << k) + 0.5)))
            t = t + sg * u * s
        out.append(t)
    return dict(k=k, S=S, base=base, Mh=Mh, effect=eff, T=np.stack(out))


def lin_check(T, mss=MSS):
    """Independent computation for large M: per-stratum pmf in linear space (kept where
    >= e^-140 of its maximum), numpy direct convolution, running truncation at 1e-60 of the
    maximum; the two-sided rule. Accurate while p >> 1e-45 (scipy's gammaln, not glibc's)."""
    k = int(T.shape[1]).bit_length() - 1
    s = ref.sign_vector(k)
    inf = ref.stratum_informative(T, mss)
    dist, off = np.ones(1), 0
    for h in np.flatnonzero(inf):
        ulo, lp = ref._log_pmf_stratum(T[h], s)
        lp = lp - lp.max()
        keep = np.flatnonzero(lp >= -140)
        a, b = keep[0], keep[-1]
        dist = np.convolve(dist, np.exp(lp[a:b + 1]))
        off += ulo + a
        kk = np.flatnonzero(dist >= dist.max() * 1e-60)
        dist = dist[kk[0]:kk[-1] + 1]
        off += kk[0]
    t = off + np.arange(dist.size)
    p0 = dist[int(np.flatnonzero(t == 0)[0])]
    sel = dist <= p0 * (1 + 1e-7)
    return math.log10(dist[sel].sum() / dist.sum())


# =======================================================================================
# P1
# =======================================================================================
def p1a(quick, log):
    rng = np.random.default_rng(2026)
    target = 200 if quick else 2000
    cap = 3e6 if quick else 3e7
    rows = []
    n_drawn = 0
    while len(rows) < target:
        n_drawn += 1
        g = random_strata_tables(rng)
        T = g["T"]
        d = C.exact_stratified_detail(T, MSS, "auto")
        if d["method"] == "closed" or d["pair_terms"] > cap:
            continue
        conv = C.exact_log10_p_stratified(T, MSS, "convolution")
        til = C.exact_stratified_detail(T, MSS, "tilted")
        rows.append(dict(k=g["k"], S=g["S"], base=g["base"], Mh=g["Mh"], effect=g["effect"],
                         pair_terms=d["pair_terms"], conv=conv, tilted=til["log10_p"],
                         err=abs(til["log10_p"] - conv), fallback=bool(til["fallback"]),
                         bound_ln=til["error_bound"], n_windows=til["n_windows"]))
    err = np.array([r["err"] for r in rows])
    lp = np.array([r["conv"] for r in rows])
    fb = sum(r["fallback"] for r in rows)
    by = []
    for name, m in (("p > 1e-2", lp > -2), ("1e-2 .. 1e-12", (lp <= -2) & (lp > -12)),
                    ("1e-12 .. 1e-100", (lp <= -12) & (lp > -100)),
                    ("1e-100 .. 1e-300", (lp <= -100) & (lp > -300)),
                    ("< 1e-300", (lp <= -300) & (lp > -308)), ("< 1e-308 (underflow)", lp <= -308)):
        if m.any():
            by.append(dict(range=name, n=int(m.sum()), max_err=float(err[m].max()),
                           median_err=float(np.median(err[m]))))
    byk = [dict(k=k, n=int(np.sum([r["k"] == k for r in rows])),
                max_err=float(max([r["err"] for r in rows if r["k"] == k], default=0.0)))
           for k in range(2, 7)]
    log(f"  P1a tilted vs convolution: n={len(rows)} (drawn {n_drawn}), max |dlog10 p| "
        f"{err.max():.2e}, median {np.median(err):.1e}, fallbacks {fb}, min log10 p "
        f"{lp.min():.1f}, max bound (ln) {max(r['bound_ln'] for r in rows):.1e}")
    # pure-Python reference on small tables
    refrows = []
    rng2 = np.random.default_rng(77)
    while len(refrows) < (30 if quick else 300):
        g = random_strata_tables(rng2, S=int(rng2.choice([2, 3, 5, 10])))
        T = g["T"]
        d = C.exact_stratified_detail(T, MSS, "auto")
        if d["method"] == "closed" or d["pair_terms"] > 2e4:
            continue
        rv = ref.exact_log10_p_stratified(T, MSS)
        til = C.exact_log10_p_stratified(T, MSS, "tilted")
        refrows.append(dict(k=g["k"], S=g["S"], ref=rv, tilted=til, err=abs(til - rv)))
    eref = np.array([r["err"] for r in refrows])
    log(f"  P1a tilted vs Python reference: n={len(refrows)}, max {eref.max():.2e}, "
        f"min log10 p {min(r['ref'] for r in refrows):.1f}")
    # independent linear-space check at large M (convolution infeasible), with the audit
    # prototype's values for the same tables
    big = []
    cases = ([(2, 100000, 10, True)] if quick else
             [(2, 100000, 10, True), (2, 1000000, 2, True), (2, 1000000, 10, False),
              (2, 1000000, 10, True), (2, 1000000, 100, True), (3, 1000000, 10, True),
              (4, 1000000, 10, True), (4, 1000000, 100, False)])
    for k, M, S, planted in cases:
        T = A.bench_tables(k, M, S, 0.5, seed=k * 7 + S)
        if planted:
            T = A._plant_strata(T[None], 6.0 / math.sqrt(M), (T.sum(1) >= 20)[None], seed=1)[0]
        d = C.exact_stratified_detail(T, MSS, "auto")
        lc = lin_check(T)
        proto = A.tilted_exact_l10p(T)
        big.append(dict(k=k, M=M, S=S, planted=planted, engine=d["log10_p"], method=d["method"],
                        linear_check=lc, audit_prototype=proto, err=abs(d["log10_p"] - lc),
                        prototype_err=abs(proto - lc)))
        log(f"  P1a large k={k} M={M} S={S} {'planted' if planted else 'null'}: engine "
            f"{d['log10_p']:.10f} linear {lc:.10f} (|d| {abs(d['log10_p'] - lc):.1e}); audit "
            f"prototype {proto:.4f}")
    return dict(n=len(rows), n_drawn=n_drawn, pair_cap=cap, max_err=float(err.max()),
                median_err=float(np.median(err)), n_fallback=int(fb),
                min_log10_p=float(lp.min()), n_below_1e300=int(np.sum(lp <= -300)),
                n_underflow=int(np.sum(lp <= -308)),
                max_bound_ln=float(max(r["bound_ln"] for r in rows)), by_p=by, by_k=byk,
                n_by_S={int(S): int(np.sum([r["S"] == S for r in rows])) for S in
                        sorted({r["S"] for r in rows})},
                reference=dict(n=len(refrows), max_err=float(eref.max()),
                               min_log10_p=float(min(r["ref"] for r in refrows))),
                large=big)


def p1b(quick, log):
    rng = np.random.default_rng(99)
    n = 0
    same = 0
    above = 0
    target = 300 if quick else 3000
    while n < target:
        g = random_strata_tables(rng)
        T = g["T"]
        d = C.exact_stratified_detail(T, MSS, "auto")
        if d["method"] == "closed":
            continue
        if d["pair_terms"] > C.EXACT_TILTED_SWITCH_PAIRS:
            above += 1
            assert d["method"] == "tilted" or d["fallback"]
            continue
        n += 1
        a = d["log10_p"]
        b = C.exact_log10_p_stratified(T, MSS, "convolution")
        same += int(np.float64(a).tobytes() == np.float64(b).tobytes())
    log(f"  P1b below the switch ({C.EXACT_TILTED_SWITCH_PAIRS:.0e} pair terms): {same}/{n} "
        f"bit-identical to the convolution; {above} drawn tables above it went tilted")
    return dict(n=n, bit_identical=same, n_above=above, switch_pairs=C.EXACT_TILTED_SWITCH_PAIRS)


def p1_switch(quick, log):
    """Measured cost of both computations by predicted pair terms (the switch choice)."""
    rng = np.random.default_rng(11)
    rows = []
    for _ in range(300 if quick else 1500):
        g = random_strata_tables(rng)
        T = g["T"]
        d = C.exact_stratified_detail(T, MSS, "auto")
        if d["method"] == "closed" or d["pair_terms"] > 2e7 or d["pair_terms"] < 1e3:
            continue
        to, _ = med_time(lambda: C.exact_log10_p_stratified(T, MSS, "convolution"))
        tn, _ = med_time(lambda: C.exact_log10_p_stratified(T, MSS, "tilted"))
        rows.append((d["pair_terms"], to, tn))
    rows = np.array(rows)
    out = []
    edges = [1e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7, 2e7]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
        if m.sum():
            r = rows[m]
            out.append(dict(lo=lo, hi=hi, n=int(m.sum()), conv_median_ms=float(np.median(r[:, 1]) * 1e3),
                            tilted_median_ms=float(np.median(r[:, 2]) * 1e3),
                            tilted_faster=float(np.mean(r[:, 2] < r[:, 1])),
                            tilted_max_ms=float(r[:, 2].max() * 1e3)))
            log(f"  switch pairs [{lo:.0e}, {hi:.0e}) n={m.sum()}: convolution "
                f"{out[-1]['conv_median_ms']:.3f} ms, tilted {out[-1]['tilted_median_ms']:.3f} ms, "
                f"tilted faster {100 * out[-1]['tilted_faster']:.0f} %")
    return out


def p1c(quick, log):
    lg_s = A._lgamma_term_seconds()
    pair_s = 9.2e-9          # audit Q4 fit (seconds per pair term)
    cap = 1.5 if quick else 45.0
    ks = (2, 3) if quick else (2, 3, 4)
    Ms = (5000, 20000) if quick else (5000, 20000, 100000, 300000, 1000000)
    Ss = (2, 10) if quick else (2, 10, 100)
    rows = []
    for k in ks:
        for M in Ms:
            for S in Ss:
                for al, p in (("balanced", 0.5), ("rare", 0.05)):
                    T0 = A.bench_tables(k, M, S, p, seed=k * 7 + S)
                    for planted in (False, True):
                        T = T0
                        if planted:
                            T = A._plant_strata(T0[None], 6.0 / math.sqrt(M),
                                                (T0.sum(1) >= 20)[None], seed=1)[0]
                        pt, lgt, _ = A.conv_terms(T)
                        model = pair_s * pt + lg_s * lgt
                        ta, da = med_time(lambda: C.exact_stratified_detail(T, MSS, "auto"))
                        row = dict(k=k, M=M, S=S, alleles=al, planted=planted, pair_terms=pt,
                                   before_model_s=model, after_s=ta, method=da["method"],
                                   log10_p=da["log10_p"], n_windows=da["n_windows"])
                        if model <= cap:
                            tb, vb = med_time(lambda: C.exact_log10_p_stratified(T, MSS, "convolution"))
                            row.update(before_s=tb, agree=abs(vb - da["log10_p"]))
                        rows.append(row)
                        bs = (f"{row['before_s'] * 1e3:10.2f} ms" if "before_s" in row else
                              f"{model:10.1f} s (model)")
                        log(f"  P1c k={k} M={M:>7} S={S:>3} {al:<8} {'planted' if planted else 'null   '}:"
                            f" before {bs}, after {ta * 1e3:8.2f} ms ({da['method']}, "
                            f"log10 p {da['log10_p']:.2f})")
    worst = max(r["after_s"] for r in rows if r["M"] == max(Ms))
    return dict(rows=rows, lgamma_s=lg_s, pair_s=pair_s, worst_after_s_at_max_M=worst)


def p1d(quick, log):
    rng = np.random.default_rng(5)
    rows = []
    Ss = (1000,) if quick else (1000, 2000, 5000)
    for S in Ss:
        for k in (2, 3, 4):
            for Mh in (20, 50, 200):
                for eff in ("null", "mid"):
                    x = np.arange(1 << k)
                    bits = (x[:, None] >> np.arange(k - 1, -1, -1)[None, :]) & 1
                    s = ref.sign_vector(k).astype(np.int64)
                    T = []
                    for _ in range(S):
                        ph = rng.uniform(0.1, 0.5, size=k)
                        pr = np.prod(np.where(bits == 1, ph, 1 - ph), axis=1)
                        t = rng.multinomial(Mh, pr).astype(np.int64)
                        if eff == "mid" and rng.random() < 0.5:
                            t = t + min(1, int(t[s < 0].min())) * s
                        T.append(t)
                    T = np.stack(T)
                    ta, da = med_time(lambda: C.exact_stratified_detail(T, MSS, "auto"))
                    row = dict(S=S, k=k, Mh=Mh, effect=eff, after_s=ta, method=da["method"],
                               pair_terms=da["pair_terms"], log10_p=da["log10_p"],
                               bound_ln=da["error_bound"], fallback=da["fallback"])
                    if da["pair_terms"] <= (3e8 if not quick else 5e7):
                        tb, vb = med_time(lambda: C.exact_log10_p_stratified(T, MSS, "convolution"), n=1)
                        row.update(before_s=tb, err=abs(vb - da["log10_p"]))
                    rows.append(row)
                    log(f"  P1d S={S} k={k} Mh={Mh} {eff}: after {ta * 1e3:.1f} ms ({da['method']}), "
                        + (f"convolution {row['before_s'] * 1e3:.0f} ms, |d| {row['err']:.1e}"
                           if "before_s" in row else f"pairs {da['pair_terms']:.1e} (not run)")
                        + f", log10 p {da['log10_p']:.2f}")
    errs = [r["err"] for r in rows if "err" in r]
    return dict(rows=rows, max_err=float(max(errs)) if errs else None, n_compared=len(errs),
                n_fallback=int(sum(r["fallback"] for r in rows)))


# =======================================================================================
# P2
# =======================================================================================
def cell_tables(k, S, Ms, maf_name, n_c, seed, exact=True):
    X, lab = A.strata_null(S, Ms, 60, A.Q3_MAF[maf_name], 0.05, seed)
    ds = A.make_ds(X)
    rng = np.random.default_rng(seed + 1)
    cols = A.random_tuples(int(ds.L), k, n_c, rng)
    return annot(ds, lab, cols, exact)


def annot(ds, lab, cols, exact=True):
    ss = SampleStrata.from_labels(np.asarray(lab), ds.bits, min_stratum_size=MSS, n_threads=NT)
    t0 = time.perf_counter()
    sa = ss.annotate(np.ascontiguousarray(cols, dtype=np.int64), exact=exact, n_threads=NT)
    sa["seconds"] = time.perf_counter() - t0
    return sa


def calib(lp, te, levels=(0.05, 0.01, 0.001)):
    lp = np.asarray(lp, float)[te]
    ok = np.isfinite(lp)
    if ok.sum() < 20:
        return None
    lp = lp[ok]
    return dict(n=int(lp.size), **{f"rej_{a:g}": float(np.mean(lp <= math.log10(a))) for a in levels})


def p2a(quick, log):
    errs_a, errs_r, errs_m = [], [], []
    for i, (k, S, Ms, m) in enumerate([(2, 10, 50, "wide"), (3, 25, 50, "wide"), (4, 10, 100, "rare"),
                                       (5, 5, 200, "balanced"), (3, 2, 400, "wide")]):
        sa = cell_tables(k, S, Ms, m, 100 if quick else 400, 50000 + i, exact=False)
        TS = np.asarray(sa["strata_table"], np.int64)
        st = A.strat_stats(TS, MSS, moments=True)
        te = st["n_inf"] > 0
        z = np.asarray(sa["z_score"])
        errs_a.append(float(np.max(np.abs(z[te] + st["z"][te]))))
        for j in np.flatnonzero(te)[: (10 if quick else 60)]:
            r = ref.conditional_score_stratified(TS[j], MSS)
            errs_r.append(abs(r["z"] - z[j]))
            errs_r.append(abs(r["log10_p"] - sa["log10_p_score"][j]))
            errs_m.append(abs(ref.mean_min_fitted_cell(TS[j], MSS) - sa["mfc"][j]))
    out = dict(max_err_vs_audit=max(errs_a), max_err_vs_reference=max(errs_r),
               max_err_mfc_vs_reference=max(errs_m), n_reference=len(errs_m))
    log(f"  P2a z_score vs audit (-z): {out['max_err_vs_audit']:.1e}; vs reference (z, log10 p): "
        f"{out['max_err_vs_reference']:.1e}; mfc vs reference {out['max_err_mfc_vs_reference']:.1e}")
    return out


MFC_BINS = [0, 0.5, 1, 2, 3, 5, 8, np.inf]


def p2b(quick, log):
    if quick:
        grid = [(k, S, Ms, "wide") for k in (2, 4) for S in (5, 25) for Ms in (40, 200)]
        n_c = 400
    else:
        grid = [(k, S, Ms, m) for m in ("wide", "balanced", "rare") for k in (2, 3, 4, 5)
                for S in (2, 5, 10, 25, 50) for Ms in (25, 50, 100, 200, 400)]
        n_c = 3000
    cells = []
    pooled = {key: [] for key in ("k", "mfc", "ninf", "lpc", "lps", "lpe", "g2", "z2", "sec")}
    for i, (k, S, Ms, m) in enumerate(grid):
        sa = cell_tables(k, S, Ms, m, n_c, seed=40000 + i)   # the audit's seeds
        ninf = np.asarray(sa["n_informative"])
        te = ninf > 0
        lpc = np.asarray(sa["log10_p_common"])
        lps = np.asarray(sa["log10_p_score"])
        lpe = np.asarray(sa["log10_p_exact"])
        g2 = np.asarray(sa["g2_common"])
        z2 = np.asarray(sa["z_score"]) ** 2
        mfc = np.asarray(sa["mfc"])
        rec = dict(k=k, S=S, Ms=Ms, maf=m, n_testable=int(te.sum()),
                   mfc_median=float(np.median(mfc[te])) if te.any() else 0.0,
                   share_flagged=float(np.mean((mfc[te] < SPARSE_MFC) & (k >= 3))) if te.any() else 0.0,
                   common=calib(lpc, te), score=calib(lps, te), exact=calib(lpe, te),
                   seconds=sa["seconds"])
        if rec["common"] is None:
            continue
        rec["lambda_q95_common"] = float(np.quantile(g2[te], 0.95) / stats.chi2.ppf(0.95, 1))
        rec["lambda_q95_score"] = float(np.quantile(z2[te], 0.95) / stats.chi2.ppf(0.95, 1))
        rec["bad"] = bool(rec["common"]["rej_0.05"] > 0.06 or rec["lambda_q95_common"] > 1.1)
        cells.append(rec)
        for key, v in (("k", np.full(int(te.sum()), k)), ("mfc", mfc[te]), ("ninf", ninf[te]),
                       ("lpc", lpc[te]), ("lps", lps[te]), ("lpe", lpe[te]), ("g2", g2[te]),
                       ("z2", z2[te])):
            pooled[key].append(v)
        log(f"  P2b k={k} S={S:>2} Ms={Ms:>3} {m:<8}: g2c {rec['common']['rej_0.05']:.3f} "
            f"score {rec['score']['rej_0.05'] if rec['score'] else float('nan'):.3f} exact "
            f"{rec['exact']['rej_0.05']:.3f} | mfc {rec['mfc_median']:.2f} [{sa['seconds']:.1f}s]")
    # real founders: 26 population / 5 super-population strata, cross-chromosome tuples
    real = []
    f = A.load_founders()
    fm = f["fnd"]
    H = f["H"][fm]
    chrom = f["chrom"]
    rng = np.random.default_rng(99)
    sel21 = np.flatnonzero(chrom == "chr21")[::25]
    sel22 = np.flatnonzero(chrom == "chr22")[::25]
    sel = np.concatenate([sel21, sel22])
    Xr = H[:, sel]
    for lab_name, lab in (("pop26", A.codes(f["pop"][fm])), ("super5", A.codes(f["sup"][fm]))):
        for k in ((4,) if quick else (2, 3, 4, 5)):
            ds = A.make_ds(Xr)
            is21 = np.concatenate([np.ones(sel21.size, bool), np.zeros(sel22.size, bool)])
            L = int(ds.L)
            orig = np.asarray(getattr(ds, "orig_pos", np.arange(L)))[:L]
            c21 = np.flatnonzero(is21[orig])
            c22 = np.flatnonzero(~is21[orig])
            nn = 400 if quick else 3000
            cols = np.empty((nn, k), np.int64)
            for i in range(nn):
                m1 = int(rng.integers(1, k))
                cols[i] = np.sort(np.concatenate([rng.choice(c21, m1, replace=False),
                                                  rng.choice(c22, k - m1, replace=False)]))
            sa = annot(ds, lab, cols)
            ninf = np.asarray(sa["n_informative"])
            te = ninf > 0
            mfc = np.asarray(sa["mfc"])
            rec = dict(design=f"1kG_founders_{lab_name}_crosschr", k=k, n_testable=int(te.sum()),
                       mfc_median=float(np.median(mfc[te])),
                       share_flagged=float(np.mean((mfc[te] < SPARSE_MFC) & (k >= 3))),
                       common=calib(sa["log10_p_common"], te), score=calib(sa["log10_p_score"], te),
                       exact=calib(sa["log10_p_exact"], te),
                       lambda_q95_common=float(np.quantile(np.asarray(sa["g2_common"])[te], 0.95)
                                               / stats.chi2.ppf(0.95, 1)),
                       lambda_q95_score=float(np.quantile(np.asarray(sa["z_score"])[te] ** 2, 0.95)
                                              / stats.chi2.ppf(0.95, 1)),
                       seconds=sa["seconds"])
            real.append(rec)
            for key, v in (("k", np.full(int(te.sum()), k)), ("mfc", mfc[te]), ("ninf", ninf[te]),
                           ("lpc", np.asarray(sa["log10_p_common"])[te]),
                           ("lps", np.asarray(sa["log10_p_score"])[te]),
                           ("lpe", np.asarray(sa["log10_p_exact"])[te]),
                           ("g2", np.asarray(sa["g2_common"])[te]),
                           ("z2", np.asarray(sa["z_score"])[te] ** 2)):
                pooled[key].append(v)
            log(f"  P2b real {lab_name} k={k}: g2c {rec['common']['rej_0.05']:.3f} (lq95 "
                f"{rec['lambda_q95_common']:.2f}) score {rec['score']['rej_0.05']:.3f} (lq95 "
                f"{rec['lambda_q95_score']:.2f}) exact {rec['exact']['rej_0.05']:.3f} | mfc "
                f"{rec['mfc_median']:.2f}, flagged {100 * rec['share_flagged']:.0f} %")
    P = {key: np.concatenate(v) for key, v in pooled.items() if v}
    bins = []
    for k in sorted(set(P["k"].tolist())):
        for lo, hi in zip(MFC_BINS[:-1], MFC_BINS[1:]):
            m = (P["k"] == k) & (P["mfc"] >= lo) & (P["mfc"] < hi)
            if m.sum() < 200:
                continue
            row = dict(k=k, lo=lo, hi=None if hi == np.inf else hi, n=int(m.sum()))
            for key in ("lpc", "lps", "lpe"):
                v = P[key][m]
                v = v[np.isfinite(v)]
                row[f"rej05_{key}"] = float(np.mean(v <= math.log10(0.05))) if v.size else None
                row[f"rej001_{key}"] = float(np.mean(v <= -3.0)) if v.size else None
            m3 = m & (P["ninf"] >= 3)
            v = P["lps"][m3]
            row["n_ninf3"] = int(m3.sum())
            row["rej05_lps_ninf3"] = float(np.mean(v <= math.log10(0.05))) if v.size >= 100 else None
            row["rej001_lps_ninf3"] = float(np.mean(v <= -3.0)) if v.size >= 100 else None
            bins.append(row)
    # score calibration by number of informative strata (the NaN rule)
    by_ninf = []
    for k in sorted(set(P["k"].tolist())):
        for lo, hi in ((1, 2), (2, 3), (3, 5), (5, 10), (10, 10**6)):
            m = (P["k"] == k) & (P["ninf"] >= lo) & (P["ninf"] < hi)
            if m.sum() < 200:
                continue
            raw = ref_score_raw(P, m)
            by_ninf.append(dict(k=k, ninf_lo=lo, ninf_hi=hi if hi < 10**6 else None, n=int(m.sum()),
                                score_rej05=float(np.mean(raw <= math.log10(0.05))),
                                score_rej001=float(np.mean(raw <= -3.0)),
                                common_rej05=float(np.mean(P["lpc"][m] <= math.log10(0.05))),
                                common_rej001=float(np.mean(P["lpc"][m] <= -3.0)),
                                exact_rej05=float(np.mean(P["lpe"][m] <= math.log10(0.05))),
                                exact_rej001=float(np.mean(P["lpe"][m] <= -3.0))))
    good = [c for c in cells if c["score"] is not None]
    rng05 = [c["score"]["rej_0.05"] for c in good]
    sparse_bins = [b for b in bins if b["k"] >= 3 and b["lo"] < SPARSE_MFC]
    log("  P2b score rejection at 5 %: cells " + f"{min(rng05):.3f}-{max(rng05):.3f}; mfc<3 bins "
        + ", ".join(f"k{b['k']}[{b['lo']},{b['hi']}) {b['rej05_lps']:.3f}" for b in sparse_bins))
    return dict(cells=cells, real=real, bins=bins, by_ninf=by_ninf,
                n_candidates=int(P["k"].size), _pooled=P)


def ref_score_raw(P, m):
    """log10 p of the score without the n_informative < 3 NaN rule (from z^2)."""
    from hgsse.reference import asymptotic_log10_p
    return np.array([asymptotic_log10_p(v) for v in P["z2"][m]])


def p2c(quick, log):
    designs = ([(4, 10, 100, "wide", 2), (3, 2, 200, "wide", 2)] if quick else
               [(3, 25, 50, "wide", 20), (4, 10, 100, "wide", 20), (4, 26, 100, "wide", 20),
                (5, 10, 100, "balanced", 20), (4, 50, 50, "wide", 20), (4, 2, 200, "wide", 10),
                (3, 5, 100, "rare", 10)])
    per = 20000 if quick else 50000
    levels = (1e-2, 1e-3, 1e-4, 1e-5)
    out = []
    for di, (k, S, Ms, m, nrep) in enumerate(designs):
        acc = {key: [] for key in ("lpc", "lps", "lpe", "ninf", "mfc")}
        t0 = time.time()
        for r in range(nrep):
            sa = cell_tables(k, S, Ms, m, per, seed=900000 + 1000 * di + r)
            ninf = np.asarray(sa["n_informative"])
            te = ninf > 0
            acc["lpc"].append(np.asarray(sa["log10_p_common"])[te])
            acc["lps"].append(np.asarray(sa["log10_p_score"])[te])
            acc["lpe"].append(np.asarray(sa["log10_p_exact"])[te])
            acc["ninf"].append(ninf[te])
            acc["mfc"].append(np.asarray(sa["mfc"])[te])
        P = {key: np.concatenate(v) for key, v in acc.items()}
        n = int(P["lpc"].size)
        row = dict(k=k, S=S, Ms=Ms, maf=m, n=n, mfc_median=float(np.median(P["mfc"])),
                   ninf_median=float(np.median(P["ninf"])), seconds=round(time.time() - t0, 1),
                   rates={})
        for key in ("lpc", "lps", "lpe"):
            v = P[key]
            v = v[np.isfinite(v)]
            rr = {}
            for a in levels:
                x = int(np.sum(v <= math.log10(a)))
                lo, hi = stats.beta.ppf([0.025, 0.975], [x, x + 1], [v.size - x + 1, v.size - x])
                rr[f"{a:g}"] = dict(x=x, n=int(v.size), rate=x / v.size,
                                    ratio=(x / v.size) / a, ci=[float(np.nan_to_num(lo)),
                                                                float(np.nan_to_num(hi, nan=1.0))])
            row["rates"][key] = rr
        out.append(row)
        log(f"  P2c k={k} S={S} Ms={Ms} {m} (n={n}, mfc {row['mfc_median']:.2f}, n_inf "
            f"{row['ninf_median']:.0f}): " + "; ".join(
                f"{a:g}: g2c {row['rates']['lpc'][f'{a:g}']['ratio']:.2f}x score "
                f"{row['rates']['lps'][f'{a:g}']['ratio']:.2f}x exact {row['rates']['lpe'][f'{a:g}']['ratio']:.2f}x"
                for a in levels))
    return out


def p2d(b, log):
    """The flag against 'asymptotic p within tolerance': candidate level (pooled (k, mfc) bins:
    a bin is bad when g2_common rejects > 6 % at 5 %) and cell level (the audit's rule: bad
    when rejection > 6 % or lambda_q95 > 1.1; a cell is flagged when most of its candidates
    are)."""
    P = b["_pooled"]
    out = dict(candidate=[], cell=[])
    edges = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 12, np.inf]
    fine = []
    for k in sorted(set(P["k"].tolist())):
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (P["k"] == k) & (P["mfc"] >= lo) & (P["mfc"] < hi)
            if m.sum() < 100:
                continue
            rej = float(np.mean(P["lpc"][m] <= math.log10(0.05)))
            fine.append((k, lo, hi, int(m.sum()), rej))
    for t in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0):
        for kmin in (2, 3):
            fa = miss = nf = nu = 0
            for k, lo, hi, n, rej in fine:
                flagged = k >= kmin and hi <= t
                bad = rej > 0.06
                if flagged:
                    nf += n
                    fa += n * (not bad)
                else:
                    nu += n
                    miss += n * bad
            out["candidate"].append(dict(threshold=t, k_min=kmin, false_alarm=fa / max(nf, 1),
                                         miss=miss / max(nu, 1), flagged=nf / max(nf + nu, 1)))
    cells = b["cells"] + [dict(c, bad=bool(c["common"]["rej_0.05"] > 0.06 or c["lambda_q95_common"] > 1.1))
                          for c in b["real"]]
    for t in (1.0, 2.0, 3.0, 5.0):
        flagged = np.array([(c["k"] >= 3) and c["mfc_median"] < t for c in cells])
        bad = np.array([c["bad"] for c in cells])
        out["cell"].append(dict(threshold=t, n_cells=len(cells), n_bad=int(bad.sum()),
                                false_alarm=float(np.mean(~bad[flagged])) if flagged.any() else 0.0,
                                miss=float(np.mean(~flagged[bad])) if bad.any() else 0.0,
                                bad_k2=int(np.sum(bad & np.array([c["k"] == 2 for c in cells])))))
    out["fine_bins"] = [dict(k=k, lo=lo, hi=None if hi == np.inf else hi, n=n, rej05_common=rej)
                        for k, lo, hi, n, rej in fine]
    for r in out["candidate"]:
        if r["threshold"] == SPARSE_MFC and r["k_min"] == 3:
            log(f"  P2d rule k>=3, mfc<3 (candidate bins): false alarm {r['false_alarm']:.2f}, "
                f"miss {r['miss']:.2f}, flagged {r['flagged']:.2f}")
    for r in out["cell"]:
        log(f"  P2d cell rule median mfc < {r['threshold']} (k>=3): false alarm "
            f"{r['false_alarm']:.2f}, miss {r['miss']:.2f} ({r['n_bad']}/{r['n_cells']} bad, "
            f"{r['bad_k2']} of them k=2)")
    return out


def cost(quick, log):
    """Added annotation cost of z_score / log10_p_score / mfc: annotate with exact=False on
    the M11 build vs the per-candidate cost of the conditional score alone (single thread)."""
    rows = []
    for (k, S, Ms, m) in [(3, 25, 50, "wide"), (4, 10, 100, "wide"), (2, 5, 400, "balanced"),
                          (3, 2, 5000, "balanced")]:
        n_c = 300 if quick else 2000
        X, lab = A.strata_null(S, Ms, 60, A.Q3_MAF[m], 0.05, 123)
        ds = A.make_ds(X)
        cols = A.random_tuples(int(ds.L), k, n_c, np.random.default_rng(5))
        ss = SampleStrata.from_labels(np.asarray(lab), ds.bits, min_stratum_size=MSS, n_threads=1)
        cc = np.ascontiguousarray(cols, dtype=np.int64)
        t_ann, sa = med_time(lambda: ss.annotate(cc, exact=False, n_threads=1))
        t_ex, _ = med_time(lambda: ss.annotate(cc, exact=True, n_threads=1))
        TS = np.asarray(sa["strata_table"], np.int64)
        t_sc, _ = med_time(lambda: [C.conditional_score_stratified(TS[i], MSS) for i in range(TS.shape[0])])
        t_py, _ = med_time(lambda: [None for i in range(TS.shape[0])])
        rows.append(dict(k=k, S=S, Ms=Ms, maf=m, n=n_c, annotate_us=t_ann / n_c * 1e6,
                         annotate_exact_us=t_ex / n_c * 1e6,
                         score_us=max(t_sc - t_py, 0.0) / n_c * 1e6))
        log(f"  cost k={k} S={S} Ms={Ms}: annotate (no exact) {rows[-1]['annotate_us']:.1f} us/cand, "
            f"with exact {rows[-1]['annotate_exact_us']:.1f}; score alone (binding) "
            f"{rows[-1]['score_us']:.1f} us/cand")
    return rows


# =======================================================================================
# Output
# =======================================================================================
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        f = float(x)
        return f if math.isfinite(f) else None
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    return x


def write_md(out, path):
    L = []
    w = L.append
    w("# M11: fast exact stratified p and the conditional score (validation/strata_m11.py)\n")
    w(f"Generated {out['meta']['date']}; mode {'quick' if out['meta']['quick'] else 'full'}; "
      f"load average at start {out['meta']['load']}.\n")
    if "p1a" in out:
        a = out["p1a"]
        w("## P1a agreement (tilted vs convolution)\n")
        w(f"{a['n']} tables (k = 2..6, S = 2..100; drawn {a['n_drawn']}, convolution feasible "
          f"<= {a['pair_cap']:.0e} pair terms): max |Δlog10 p| {a['max_err']:.2e}, median "
          f"{a['median_err']:.1e}; fallbacks {a['n_fallback']}; min log10 p {a['min_log10_p']:.1f} "
          f"({a['n_below_1e300']} below 1e-300, {a['n_underflow']} below 1e-308); largest proven "
          f"bound (ln p) {a['max_bound_ln']:.1e}.\n")
        w("| p range | n | max error | median |\n|---|---|---|---|")
        for r in a["by_p"]:
            w(f"| {r['range']} | {r['n']} | {r['max_err']:.1e} | {r['median_err']:.1e} |")
        w("\n| k | n | max error |\n|---|---|---|")
        for r in a["by_k"]:
            w(f"| {r['k']} | {r['n']} | {r['max_err']:.1e} |")
        w(f"\nPython reference (small tables): n {a['reference']['n']}, max |Δ| "
          f"{a['reference']['max_err']:.1e}.\n")
        w("Large M (convolution infeasible): engine vs an independent linear-space numpy "
          "convolution, and the audit's Python prototype on the same tables.\n")
        w("| k | M | S | planted | engine | method | linear check | |Δ| | audit prototype |\n"
          "|---|---|---|---|---|---|---|---|---|")
        for r in a["large"]:
            w(f"| {r['k']} | {r['M']:,} | {r['S']} | {r['planted']} | {r['engine']:.8f} | "
              f"{r['method']} | {r['linear_check']:.8f} | {r['err']:.1e} | {r['audit_prototype']:.4f} |")
    if "p1b" in out:
        b = out["p1b"]
        w(f"\n## P1b below the switch\n\n{b['bit_identical']} / {b['n']} tables below "
          f"{b['switch_pairs']:.0e} predicted pair terms bit-identical to the convolution "
          f"({b['n_above']} drawn tables above it used the tilted computation).\n")
    if "switch" in out:
        w("## Switch threshold (measured)\n\n| pair terms | n | convolution ms | tilted ms | "
          "tilted faster |\n|---|---|---|---|---|")
        for r in out["switch"]:
            w(f"| {r['lo']:.0e}–{r['hi']:.0e} | {r['n']} | {r['conv_median_ms']:.3f} | "
              f"{r['tilted_median_ms']:.3f} | {100 * r['tilted_faster']:.0f} % |")
    if "p1c" in out:
        w("\n## P1c cost per hit table (single thread, median of 3)\n")
        w("Before = the convolution (measured where its model predicts <= the cap, else the "
          "audit's cost model 9.2 ns per pair term + lgamma terms); after = automatic.\n")
        w("| k | M | S | alleles | effect | before | after | method | log10 p |\n"
          "|---|---|---|---|---|---|---|---|---|")
        for r in out["p1c"]["rows"]:
            bs = f"{r['before_s'] * 1e3:.2f} ms" if "before_s" in r else f"{r['before_model_s']:.1f} s (model)"
            w(f"| {r['k']} | {r['M']:,} | {r['S']} | {r['alleles']} | "
              f"{'planted' if r['planted'] else 'null'} | {bs} | {r['after_s'] * 1e3:.2f} ms | "
              f"{r['method']} | {r['log10_p']:.2f} |")
    if "p1d" in out:
        d = out["p1d"]
        w(f"\n## P1d thousands of strata\n\nCompared with the convolution on {d['n_compared']} "
          f"designs: max |Δ| {d['max_err']}; fallbacks {d['n_fallback']}.\n")
        w("| S | k | M_h | effect | after | method | convolution | |Δ| | log10 p |\n"
          "|---|---|---|---|---|---|---|---|---|")
        for r in d["rows"]:
            w(f"| {r['S']} | {r['k']} | {r['Mh']} | {r['effect']} | {r['after_s'] * 1e3:.1f} ms | "
              f"{r['method']} | " + (f"{r['before_s'] * 1e3:.0f} ms | {r['err']:.1e}" if "before_s" in r
                                     else f"(pairs {r['pair_terms']:.1e}) | –")
              + f" | {r['log10_p']:.2f} |")
    if "p2a" in out:
        a = out["p2a"]
        w(f"\n## P2a\n\nz_score vs the audit statistic (z = −audit z): max |Δ| "
          f"{a['max_err_vs_audit']:.1e}; vs reference.conditional_score_stratified (z and "
          f"log10 p, {a['n_reference']} tables): {a['max_err_vs_reference']:.1e}; mfc vs "
          f"reference.mean_min_fitted_cell: {a['max_err_mfc_vs_reference']:.1e}.\n")
    if "p2b" in out:
        b = out["p2b"]
        w("## P2b null calibration (engine columns, the audit's Q3 grid and seeds)\n")
        w("Rejection at nominal 5 % and 0.1 % pooled by candidate mfc bin (g2_common χ²₁ / "
          "score (all candidates) / exact; 'score n_inf ≥ 3': the score where the library "
          "reports it).\n")
        w("| k | mfc | n | g2_common | score | exact | g2c 0.1 % | score 0.1 % | exact 0.1 % | "
          "score n_inf ≥ 3 (n): 5 % / 0.1 % |\n|---|---|---|---|---|---|---|---|---|---|")
        for r in b["bins"]:
            f = lambda v: "–" if v is None else f"{100 * v:.1f} %"  # noqa: E731
            f3 = lambda v: "–" if v is None else f"{100 * v:.2f} %"  # noqa: E731
            w(f"| {r['k']} | {r['lo']}–{r['hi'] if r['hi'] is not None else '∞'} | {r['n']:,} | "
              f"{f(r['rej05_lpc'])} | {f(r['rej05_lps'])} | {f(r['rej05_lpe'])} | "
              f"{f3(r['rej001_lpc'])} | {f3(r['rej001_lps'])} | {f3(r['rej001_lpe'])} | "
              f"({r['n_ninf3']:,}) {f(r['rej05_lps_ninf3'])} / {f3(r['rej001_lps_ninf3'])} |")
        w("\nScore without the NaN rule, by number of informative strata (pooled):\n")
        w("| k | n_inf | n | score 5 % | score 0.1 % | g2c 5 % | g2c 0.1 % | exact 5 % | exact 0.1 % |\n"
          "|---|---|---|---|---|---|---|---|---|")
        for r in b["by_ninf"]:
            w(f"| {r['k']} | {r['ninf_lo']}–{r['ninf_hi'] - 1 if r['ninf_hi'] else '∞'} | {r['n']:,} | "
              f"{100 * r['score_rej05']:.1f} % | {100 * r['score_rej001']:.2f} % | "
              f"{100 * r['common_rej05']:.1f} % | {100 * r['common_rej001']:.2f} % | "
              f"{100 * r['exact_rej05']:.1f} % | {100 * r['exact_rej001']:.2f} % |")
        w("\nReal founders (cross-chromosome tuples):\n")
        w("| strata | k | testable | mfc | flagged | g2c 5 % (λ_q95) | score 5 % (λ_q95) | exact 5 % |\n"
          "|---|---|---|---|---|---|---|---|")
        for r in b["real"]:
            w(f"| {r['design']} | {r['k']} | {r['n_testable']:,} | {r['mfc_median']:.2f} | "
              f"{100 * r['share_flagged']:.0f} % | {100 * r['common']['rej_0.05']:.1f} % "
              f"({r['lambda_q95_common']:.2f}) | {100 * r['score']['rej_0.05']:.1f} % "
              f"({r['lambda_q95_score']:.2f}) | {100 * r['exact']['rej_0.05']:.1f} % |")
        w("\nGrid cells (rejection at 5 %):\n")
        w("| k | S | M_s | MAF | testable | mfc | g2c | score | exact | flagged |\n"
          "|---|---|---|---|---|---|---|---|---|---|")
        for c in b["cells"]:
            sc = c["score"]["rej_0.05"] if c["score"] else None
            w(f"| {c['k']} | {c['S']} | {c['Ms']} | {c['maf']} | {c['n_testable']} | "
              f"{c['mfc_median']:.2f} | {100 * c['common']['rej_0.05']:.1f} | "
              + ("–" if sc is None else f"{100 * sc:.1f}")
              + f" | {100 * c['exact']['rej_0.05']:.1f} | {100 * c['share_flagged']:.0f} % |")
    if "p2c" in out:
        w("\n## P2c small p (rate / nominal; 95 % Clopper–Pearson interval of the rate)\n")
        w("| k | S | M_s | n | mfc | n_inf | level | g2_common | score | exact |\n"
          "|---|---|---|---|---|---|---|---|---|---|")
        for r in out["p2c"]:
            for a, _ in r["rates"]["lpc"].items():
                cell = []
                for key in ("lpc", "lps", "lpe"):
                    x = r["rates"][key][a]
                    cell.append(f"{x['ratio']:.2f}× ({x['x']}; {x['ci'][0] / float(a):.2f}–"
                                f"{x['ci'][1] / float(a):.2f})")
                w(f"| {r['k']} | {r['S']} | {r['Ms']} | {r['n']:,} | {r['mfc_median']:.2f} | "
                  f"{r['ninf_median']:.0f} | {a} | " + " | ".join(cell) + " |")
    if "p2d" in out:
        d = out["p2d"]
        w("\n## P2d the sparse_strata flag\n\nCandidate level (pooled (k, mfc) bins; bad = "
          "g2_common rejects > 6 % at 5 %):\n")
        w("| flag: mfc < | k ≥ | flagged | false alarm | miss |\n|---|---|---|---|---|")
        for r in d["candidate"]:
            w(f"| {r['threshold']} | {r['k_min']} | {100 * r['flagged']:.0f} % | "
              f"{100 * r['false_alarm']:.0f} % | {100 * r['miss']:.0f} % |")
        w("\nCell level (audit rule: bad when rejection > 6 % or λ_q95 > 1.1; flagged when the "
          "cell's median mfc is below the threshold and k ≥ 3):\n")
        w("| median mfc < | cells | bad | bad at k = 2 | false alarm | miss |\n|---|---|---|---|---|---|")
        for r in d["cell"]:
            w(f"| {r['threshold']} | {r['n_cells']} | {r['n_bad']} | {r['bad_k2']} | "
              f"{100 * r['false_alarm']:.0f} % | {100 * r['miss']:.0f} % |")
    if "cost" in out:
        w("\n## Added annotation cost (single thread)\n\n| k | S | M_s | annotate (exact=False) | "
          "with exact | conditional score alone |\n|---|---|---|---|---|---|")
        for r in out["cost"]:
            w(f"| {r['k']} | {r['S']} | {r['Ms']} | {r['annotate_us']:.1f} µs | "
              f"{r['annotate_exact_us']:.1f} µs | {r['score_us']:.1f} µs |")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="p1a,p1b,switch,p1c,p1d,p2a,p2b,p2c,p2d,cost")
    args = ap.parse_args(argv)
    only = set(args.only.split(","))
    t_start = time.time()

    def log(m):
        print(f"[{time.time() - t_start:7.1f}s] {m}", flush=True)
    out = dict(meta=dict(date=time.strftime("%Y-%m-%d %H:%M"), quick=args.quick,
                         load=os.getloadavg()[0], threads=NT))
    serial = {"p1a": p1a, "p1b": p1b, "switch": p1_switch, "p1c": p1c, "p1d": p1d}
    for key, fn in serial.items():
        if key in only:
            log(f"{key} ...")
            out[key] = fn(args.quick, log)
    if "p2a" in only:
        out["p2a"] = p2a(args.quick, log)
    if "p2b" in only or "p2d" in only:
        b = p2b(args.quick, log)
        out["p2b"] = b
        if "p2d" in only:
            out["p2d"] = p2d(b, log)
    if "p2c" in only:
        out["p2c"] = p2c(args.quick, log)
    if "cost" in only:
        out["cost"] = cost(args.quick, log)
    out["meta"]["seconds"] = round(time.time() - t_start, 1)
    out["meta"]["counters"] = C.exact_stratified_counters()
    stem = "strata_m11" + (".quick" if args.quick else "")
    suffix = "" if args.only == ap.get_default("only") else "." + args.only.replace(",", "_")
    with open(os.path.join(RESULTS, stem + suffix + ".json"), "w") as f:
        json.dump(_jsonable(out), f, indent=1)
    write_md(out, os.path.join(RESULTS, stem + suffix + ".md"))
    log(f"done -> results/{stem}{suffix}.{{json,md}}")


if __name__ == "__main__":
    main()
