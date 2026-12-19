#!/usr/bin/env python
"""Statistical audit investigation (owner request, 2026-12-19): full Tarone testability,
top-K ranking by g2 versus the exact p, sparse strata (incidental-parameter bias of
g2_common) and the cost of the exact stratified p.  Measurement and prototypes only: nothing
here changes the library.

Run from the repository root (the virtualenv is the main checkout's .venv):

    .venv/bin/python validation/audit_stats.py            # full  -> results/audit_stats.{json,md}
    .venv/bin/python validation/audit_stats.py --quick    # < 2 min -> results/audit_stats.quick.*
    .venv/bin/python validation/audit_stats.py --only q1,q4

Threads: at most 4 (OpenMP calls get n_threads=4; numpy BLAS pinned to 1). Q4 timings are
single-threaded, medians of 3 repeats, on a machine shared with other jobs.

Data: synthetic generators of hgsse.synth; the 1000 Genomes founders slice and the coalescent
OOA simulation cached by validation/human_ld.py / validation/coalescent.py (read-only, from
the main checkout's validation/cache when this worktree has none); the 1000 Genomes pedigree
(read-only). Nothing is downloaded or written outside validation/results.

Definitions used throughout (engine conventions, spec §4.5 / §15.1):
  * A k-table c (2^k cells) with sign vector s has the conditional support u in [ulo, uhi],
    ulo = -min_{s=-1} c, uhi = min_{s=+1} c, P(u) ∝ prod_x 1/(c_x - u s_x)!; observed u = 0.
    P is log-concave in u, so the smallest attainable two-sided p (engine rule: sum of P(u)
    over P(u) <= P(u_obs)(1 + 1e-7)) is reached at an endpoint: p_min = min(P(ulo), P(uhi))
    (both if tied).  It depends only on the (k-1)-way margins.
  * With strata, T = sum_h u_h over informative strata is a convolution of log-concave
    distributions (log-concave), so p_min = min(prod_h P_h(ulo_h), prod_h P_h(uhi_h)).
  * Minimal Tarone (engine): n_testable = candidates with support > 1 point.  Full Tarone:
    j* = min{j >= 1 : m(alpha / j) <= j}, m(d) = #{candidates with p_min <= d}; reject when
    exact p <= alpha / j*.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy import special, stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))

import hgsse  # noqa: E402
from hgsse import synth  # noqa: E402
from hgsse import reference as ref  # noqa: E402
from hgsse._native import core  # noqa: E402
from hgsse.complete_case import annotate_columns  # noqa: E402
from hgsse.strata import SampleStrata  # noqa: E402
from hgsse.tuner import _draw_candidates  # noqa: E402

RESULTS = os.path.join(HERE, "results")
NT = 4                      # thread cap (shared machine)
ALPHA = 0.05
LN10 = math.log(10.0)
TIE = math.log1p(1e-7)      # the engine's tie tolerance
PED = "/home/oliver/data/hgsse_val_extras/20130606_g1k_3202_samples_ped_population.txt"


def _cache_path(name):
    """validation/cache/<name> of this checkout, else of the main checkout (read-only)."""
    p = os.path.join(HERE, "cache", name)
    if os.path.exists(p):
        return p
    out = subprocess.run(["git", "-C", REPO, "rev-parse", "--path-format=absolute",
                          "--git-common-dir"], capture_output=True, text=True).stdout.strip()
    if out:
        q = os.path.join(os.path.dirname(out), "validation", "cache", name)
        if os.path.exists(q):
            return q
    raise FileNotFoundError(name)


# =======================================================================================
# Core math: conditional support, p_min, moments
# =======================================================================================
_SIGN = {}


def sgn(k):
    if k not in _SIGN:
        _SIGN[k] = ref.sign_vector(k).astype(np.int64)
    return _SIGN[k]


def _k_of(T):
    return int(T.shape[-1]).bit_length() - 1


def logP_at(T, u, s):
    """Unnormalised ln P(u) = -sum_x lnGamma(c_x - u s_x + 1); T (n, 2^k), u (n,)."""
    cells = T - u[:, None] * s[None, :]
    return -special.gammaln(cells.astype(np.float64) + 1.0).sum(axis=1)


def _support(T, s):
    ulo = -np.min(np.where(s[None, :] < 0, T, np.iinfo(np.int64).max), axis=1)
    uhi = np.min(np.where(s[None, :] > 0, T, np.iinfo(np.int64).max), axis=1)
    return ulo.astype(np.int64), uhi.astype(np.int64)


def _mode(T, s, ulo, uhi):
    """Mode of the log-concave P(u): smallest u with P(u+1) < P(u) (else uhi). Bisection on
    ln r(u) = sum_{s=+1} ln(c - u) - sum_{s=-1} ln(c + u + 1), decreasing in u."""
    lo, hi = ulo.copy(), uhi.copy()
    pos, neg = s > 0, s < 0
    Tp = T[:, pos].astype(np.float64)
    Tn = T[:, neg].astype(np.float64)
    while True:
        act = lo < hi
        if not act.any():
            return lo
        mid = (lo + hi) // 2
        with np.errstate(divide="ignore"):
            r = (np.log(Tp - mid[:, None]).sum(1) - np.log(Tn + mid[:, None] + 1.0).sum(1))
        down = r < 0
        hi = np.where(act & down, mid, hi)
        lo = np.where(act & ~down, mid + 1, lo)


def _enum_block(T, s, start, width, nsup_eff):
    """lp (n, width) = ln P(start + j) for j < nsup_eff (else -inf)."""
    off = np.arange(width, dtype=np.int64)
    U = start[:, None] + off[None, :]
    ok = off[None, :] < nsup_eff[:, None]
    cells = T[:, None, :] - U[:, :, None] * s[None, None, :]
    cells = np.where(ok[:, :, None], cells, 0)
    lp = -special.gammaln(cells.astype(np.float64) + 1.0).sum(axis=2)
    return np.where(ok, lp, -np.inf), U


NFULL = 2048


def support_stats(T, moments=False, bounds=False):
    """Per table (rows of T, int64 (n, 2^k)): conditional support, normalised endpoint log
    probabilities, ln P(0), log10 p_min under the engine's two-sided rule, and optionally the
    mean / variance of u and cheap bounds on p_min.

    Exact (full enumeration) when the support has <= NFULL points; otherwise a window of
    +-(13 sd + 8) around the mode, widened until both window edges that are not support
    endpoints are >= 70 nats below the mode (neglected mass < support * e^-70), with the
    endpoints evaluated directly (interior ties with an endpoint cannot occur there)."""
    T = np.ascontiguousarray(np.asarray(T, dtype=np.int64))
    n = T.shape[0]
    k = _k_of(T)
    s = sgn(k)
    ulo, uhi = _support(T, s)
    nsup = uhi - ulo + 1
    out = dict(ulo=ulo, uhi=uhi, nsup=nsup, lp_lo=np.zeros(n), lp_hi=np.zeros(n),
               lp0=np.zeros(n), l10pmin=np.zeros(n), logZ=np.zeros(n))
    if moments:
        out["mean"] = np.zeros(n)
        out["var"] = np.zeros(n)
    one = nsup <= 1
    # full enumeration in power-of-two buckets
    small = (~one) & (nsup <= NFULL)
    if small.any():
        idx = np.flatnonzero(small)
        bw = 1 << np.ceil(np.log2(nsup[idx])).astype(int)
        for B in np.unique(bw):
            rows = idx[bw == B]
            step = max(1, int(4_000_000 // (int(B) * (1 << k))))
            for a in range(0, rows.size, step):
                r = rows[a:a + step]
                lp, U = _enum_block(T[r], s, ulo[r], int(B), nsup[r])
                lz = special.logsumexp(lp, axis=1)
                lo_ = lp[:, 0]
                hi_ = lp[np.arange(r.size), nsup[r] - 1]
                thr = np.minimum(lo_, hi_) + TIE
                lsel = special.logsumexp(np.where(lp <= thr[:, None], lp, -np.inf), axis=1)
                out["logZ"][r] = lz
                out["lp_lo"][r] = lo_ - lz
                out["lp_hi"][r] = hi_ - lz
                out["lp0"][r] = lp[np.arange(r.size), -ulo[r]] - lz
                out["l10pmin"][r] = np.minimum(0.0, (lsel - lz) / LN10)
                if moments:
                    P = np.exp(lp - lz[:, None])
                    off = (U - ulo[r][:, None]).astype(np.float64)
                    m1 = (P * off).sum(1)
                    out["mean"][r] = ulo[r] + m1
                    out["var"][r] = np.maximum((P * off * off).sum(1) - m1 * m1, 0.0)
    big = np.flatnonzero(nsup > NFULL)
    if big.size:
        Tb = T[big]
        md = _mode(Tb, s, ulo[big], uhi[big])
        cm = (Tb - md[:, None] * s[None, :]).astype(np.float64) + 0.5
        sd = 1.0 / np.sqrt(np.sum(1.0 / cm, axis=1))
        h = np.ceil(13.0 * sd).astype(np.int64) + 8
        lmode = logP_at(Tb, md, s)
        done = np.zeros(big.size, bool)
        while not done.all():
            todo = np.flatnonzero(~done)
            a = np.maximum(ulo[big][todo], md[todo] - h[todo])
            b = np.minimum(uhi[big][todo], md[todo] + h[todo])
            w = b - a + 1
            W = int(w.max())
            step = max(1, int(4_000_000 // (W * (1 << k))))
            for j0 in range(0, todo.size, step):
                tt = todo[j0:j0 + step]
                sel = slice(j0, j0 + step)
                lp, U = _enum_block(Tb[tt], s, a[sel], W, w[sel])
                ok_lo = (a[sel] == ulo[big][tt]) | (lp[:, 0] <= lmode[tt] - 70.0)
                last = lp[np.arange(tt.size), w[sel] - 1]
                ok_hi = (b[sel] == uhi[big][tt]) | (last <= lmode[tt] - 70.0)
                good = ok_lo & ok_hi
                h[tt[~good]] *= 2
                g = tt[good]
                if g.size == 0:
                    continue
                lpg = lp[good]
                lz = special.logsumexp(lpg, axis=1)
                rows = big[g]
                e_lo = logP_at(T[rows], ulo[rows], s)
                e_hi = logP_at(T[rows], uhi[rows], s)
                out["logZ"][rows] = lz
                out["lp_lo"][rows] = e_lo - lz
                out["lp_hi"][rows] = e_hi - lz
                out["lp0"][rows] = logP_at(T[rows], np.zeros(rows.size, np.int64), s) - lz
                m_ = np.minimum(e_lo, e_hi)
                tie = np.abs(e_lo - e_hi) <= TIE
                lsel = np.where(tie, np.logaddexp(e_lo, e_hi), m_)
                out["l10pmin"][rows] = np.minimum(0.0, (lsel - lz) / LN10)
                if moments:
                    P = np.exp(lpg - lz[:, None])
                    off = (U[good] - md[g][:, None]).astype(np.float64)
                    m1 = (P * off).sum(1)
                    out["mean"][rows] = md[g] + m1
                    out["var"][rows] = np.maximum((P * off * off).sum(1) - m1 * m1, 0.0)
                done[g] = True
    if bounds:
        # cheap bounds on ln p_min from 3 (UB) or 5 + mode-search (LB) point evaluations
        lo_u = logP_at(T, ulo, s)
        hi_u = logP_at(T, uhi, s)
        l0 = logP_at(T, np.zeros(n, np.int64), s)
        e = np.minimum(lo_u, hi_u)
        ub = e - np.maximum(l0, np.maximum(lo_u, hi_u))   # Z >= max(P(0), P(ends))
        md = _mode(T, s, ulo, uhi)
        lm = logP_at(T, md, s)
        lp1 = np.where(md < uhi, logP_at(T, np.minimum(md + 1, uhi), s), -np.inf)
        lm1 = np.where(md > ulo, logP_at(T, np.maximum(md - 1, ulo), s), -np.inf)
        rp = np.exp(np.minimum(lp1 - lm, 0.0))
        rm = np.exp(np.minimum(lm1 - lm, 0.0))
        with np.errstate(divide="ignore"):
            geo = 1.0 + np.where(rp < 1, rp / (1 - rp), np.inf) + np.where(rm < 1, rm / (1 - rm),
                                                                            np.inf)
        zfac = np.minimum(nsup.astype(np.float64), geo)
        lb = e - lm - np.log(zfac)                        # Z <= P(mode) min(n, geometric)
        out["ub_l10"] = np.where(one, 0.0, np.minimum(0.0, ub / LN10))
        out["lb_l10"] = np.where(one, 0.0, np.minimum(0.0, lb / LN10))
        out["mode"] = md
    return out


def strat_stats(TS, mss=20, moments=False):
    """Stratified versions: TS (n, S, 2^k). log10 p_min of the stratified exact test, number
    of informative strata, and (moments) the conditional score z = -sum E_h / sqrt(sum V_h)."""
    TS = np.asarray(TS, dtype=np.int64)
    n, S, size = TS.shape
    flat = TS.reshape(n * S, size)
    st = support_stats(flat, moments=moments)
    inf = ((flat.sum(1) >= mss) & (st["nsup"] > 1)).reshape(n, S)
    A = np.where(inf, st["lp_lo"].reshape(n, S), 0.0).sum(1)
    B = np.where(inf, st["lp_hi"].reshape(n, S), 0.0).sum(1)
    m_ = np.minimum(A, B)
    lsel = np.where(np.abs(A - B) <= TIE, np.logaddexp(A, B), m_)
    l10 = np.minimum(0.0, lsel / LN10)
    ninf = inf.sum(1)
    one = ninf == 1
    if one.any():
        h = np.argmax(inf[one], axis=1)
        l10[one] = st["l10pmin"].reshape(n, S)[np.flatnonzero(one), h]
    l10[ninf == 0] = 0.0
    out = dict(l10pmin=l10, n_inf=ninf, informative=inf)
    if moments:
        mu = np.where(inf, st["mean"].reshape(n, S), 0.0).sum(1)
        v = np.where(inf, st["var"].reshape(n, S), 0.0).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(v > 0, -mu / np.sqrt(v), 0.0)
        out.update(mean=mu, var=v, z=z, l10p_score=chi2_l10(z * z))
    return out


def chi2_l10(x):
    """log10 of the chi^2_1 survival at x (= 2 Phi(-sqrt x)), vectorised, stable."""
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    return np.minimum(0.0, (math.log(2.0) + special.log_ndtr(-np.sqrt(x))) / LN10)


# =======================================================================================
# Tarone
# =======================================================================================
def tarone_exact(l10pmin, alpha=ALPHA):
    """j* = min{j >= 1 : #{p_min <= alpha / j} <= j} over a complete list of p_min."""
    lp = np.sort(np.asarray(l10pmin)[np.asarray(l10pmin) < 0.0])
    if lp.size == 0:
        return 1
    la = math.log10(alpha)
    lo, hi = 1, int(lp.size)
    while lo < hi:
        mid = (lo + hi) // 2
        m = int(np.searchsorted(lp, la - math.log10(mid) + 1e-12, side="right"))
        if m <= mid:
            hi = mid
        else:
            lo = mid + 1
    return lo


def tarone_est(l10pmin_sample, scale, alpha=ALPHA):
    """Same with m(d) estimated as scale * (share of a random sample with p_min <= d)
    (planning estimate; continuous j)."""
    lp = np.sort(np.asarray(l10pmin_sample))
    nn = lp.size
    if nn == 0:
        return 1.0
    la = math.log10(alpha)

    def m(lj):
        return scale * np.searchsorted(lp, la - lj + 1e-12, side="right") / nn
    lo, hi = 0.0, max(1.0, math.log10(max(scale, 1.0)) + 1.0)
    if m(lo) <= 1.0:
        return 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if m(mid) <= 10 ** mid:
            hi = mid
        else:
            lo = mid
    return 10 ** hi


# =======================================================================================
# Data
# =======================================================================================
def make_ds(X, min_maf=0.05):
    return hgsse.Dataset.from_numpy(np.ascontiguousarray(X, dtype=np.uint8), alphabet="binary",
                                    min_maf=min_maf)


def pooled_tables(ds, cols, exact=False):
    a = annotate_columns(ds, cols, exact=exact, n_threads=NT)
    return a


def strata_annot(ds, labels, cols, mss=20, exact=False):
    ss = SampleStrata.from_labels(np.asarray(labels), ds.bits, min_stratum_size=mss,
                                  n_threads=NT)
    return ss.annotate(np.ascontiguousarray(cols, dtype=np.int64), exact=exact, n_threads=NT)


def sample_cols(ds, topo, n, seed):
    L, c = int(ds.L), int(ds.c)
    C = topo.count(L, c)
    rs = topo.rank_space_size(L, c)
    rng = np.random.default_rng(seed)
    cols, n_in, n_valid = _draw_candidates(topo, L, c, ds.col_valid, n, rng, C, rs)
    exact = C <= n
    n_eval = float(cols.shape[0]) if exact else C * (n_valid / max(n_in, 1))
    return cols, n_eval, exact


def random_tuples(L, k, n, rng):
    """n random k-subsets of range(L) (columns of a binary dataset), sorted."""
    out = np.empty((n, k), np.int64)
    for i in range(n):
        out[i] = np.sort(rng.choice(L, size=k, replace=False))
    return out


_REAL = {}


def load_founders():
    if "founders" in _REAL:
        return _REAL["founders"]
    z = np.load(_cache_path("human_ld_slice.npz"), allow_pickle=False)
    H = np.unpackbits(z["haps_packed"], axis=1, count=int(z["n_snps"]))
    chrom = z["chrom"].astype(str)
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
    pop = np.repeat([ped[s][ix["Population"]] for s in samples], 2)
    fnd = np.repeat([ped[s][ix["FatherID"]] == "0" and ped[s][ix["MotherID"]] == "0"
                     for s in samples], 2)
    _REAL["founders"] = dict(H=H, chrom=chrom, sup=sup, pop=pop, fnd=fnd)
    return _REAL["founders"]


def load_coalescent():
    if "coal" in _REAL:
        return _REAL["coal"]
    z = np.load(_cache_path("coalescent_OOA_5000_s0.npz"), allow_pickle=False)
    H = np.unpackbits(z["haps_packed"], axis=1, count=int(z["n_snps"]))
    _REAL["coal"] = dict(H=H, chrom=z["chrom"].astype(str), pop=z["hap_pop"].astype(str))
    return _REAL["coal"]


def codes(labels):
    _, c = np.unique(np.asarray(labels), return_inverse=True)
    return c.astype(np.int64)


# =======================================================================================
# Self-check of the p_min / moment code against the engine
# =======================================================================================
def self_check(log, quick):
    rng = np.random.default_rng(11)
    C = core()
    errs, errs_s, errs_m = [], [], []
    for k in (2, 3, 4, 5):
        s = sgn(k)
        for M in (40, 300, 3000, 40000):
            p = rng.uniform(0.03, 0.5, size=k)
            for _ in range(4 if quick else 12):
                X = (rng.random((M, k)) < p).astype(np.int64)
                t = np.bincount(X @ (1 << np.arange(k - 1, -1, -1)), minlength=1 << k)
                st = support_stats(t[None, :], moments=True)
                if st["nsup"][0] <= 1:
                    continue
                ends = [t - st["ulo"][0] * s, t - st["uhi"][0] * s]
                e = min(C.exact_log10_p(np.ascontiguousarray(x, dtype=np.int64)) for x in ends)
                errs.append(abs(e - st["l10pmin"][0]))
                # moments vs brute force (python reference pmf)
                ulo, lp = ref._log_pmf_stratum(t, s)
                P = np.exp(lp - special.logsumexp(lp))
                u = np.arange(ulo, ulo + lp.size)
                mu = float((P * u).sum())
                errs_m.append(abs(mu - st["mean"][0]) / max(1.0, abs(mu)))
    # stratified p_min vs the engine's exact stratified p at the extreme table set
    for k in (2, 3, 4):
        s = sgn(k)
        for S in (2, 5):
            for _ in range(4 if quick else 10):
                tabs = []
                for h in range(S):
                    p = rng.uniform(0.05, 0.5, size=k)
                    X = (rng.random((int(rng.integers(20, 400)), k)) < p).astype(np.int64)
                    tabs.append(np.bincount(X @ (1 << np.arange(k - 1, -1, -1)),
                                            minlength=1 << k))
                TS = np.array(tabs)[None]
                st = strat_stats(TS, 20)
                flat = support_stats(TS[0])
                inf = st["informative"][0]
                if inf.sum() < 2:
                    continue
                ends = []
                for which in ("ulo", "uhi"):
                    tt = TS[0].copy()
                    for h in np.flatnonzero(inf):
                        tt[h] = TS[0][h] - flat[which][h] * s
                    ends.append(C.exact_log10_p_stratified(np.ascontiguousarray(tt), 20))
                errs_s.append(abs(min(ends) - st["l10pmin"][0]))
    r = dict(n=len(errs), max_abs_err_l10pmin=float(max(errs)), n_strat=len(errs_s),
             max_abs_err_l10pmin_strat=float(max(errs_s)) if errs_s else None,
             max_rel_err_mean=float(max(errs_m)))
    log(f"self-check: p_min vs engine max |err| {r['max_abs_err_l10pmin']:.2e} "
        f"(n={r['n']}), stratified {r['max_abs_err_l10pmin_strat']:.2e} (n={r['n_strat']}), "
        f"mean rel err {r['max_rel_err_mean']:.2e}")
    assert r["max_abs_err_l10pmin"] < 1e-6 and (not errs_s or r["max_abs_err_l10pmin_strat"] < 1e-6)
    return r


# =======================================================================================
# Q1: full Tarone testability
# =======================================================================================
WIN = {2: 50, 3: 20, 4: 12, 5: 10, 6: 9}
SPECTRA = {"balanced": ((0.2, 0.5), 0.05), "wide": ((0.05, 0.5), 0.05),
           "rare": ((0.02, 0.08), 0.01)}


def _plant_tables(T, D):
    """c + D s with the sign that has room (else -D), rows where neither fits -> None."""
    k = _k_of(T)
    s = sgn(k)
    room_p = np.min(np.where(s[None, :] < 0, T, 1 << 62), axis=1)   # +D lowers s=-1 cells
    room_m = np.min(np.where(s[None, :] > 0, T, 1 << 62), axis=1)
    D = np.broadcast_to(np.asarray(D, dtype=np.int64), (T.shape[0],))
    sign = np.where(room_p >= D, 1, np.where(room_m >= D, -1, 0))
    return T + (sign * D)[:, None] * s[None, :], sign != 0


def _plant_strata(TS, eps, inf, seed=0, total=None):
    """Common planted effect: a total shift D = max(1, round(eps sum_h M_h / 2^k)) over the
    strata in ``inf`` (or ``total``), allocated in proportion to stratum size (multinomial,
    seeded), one sign for all strata (the side with more room in total), clipped to each
    stratum's room."""
    n, S, size = TS.shape
    k = _k_of(TS)
    s = sgn(k)
    Mh = TS.sum(2) * inf
    rng = np.random.default_rng(seed)
    Dt = (np.maximum(1, np.round(eps * Mh.sum(1) / size)) if total is None
          else np.broadcast_to(total, (n,))).astype(np.int64)
    D = np.zeros((n, S), np.int64)
    for i in range(n):
        w = Mh[i] / max(Mh[i].sum(), 1)
        if w.sum() > 0:
            D[i] = rng.multinomial(int(Dt[i]), w)
    room_p = np.min(np.where(s[None, None, :] < 0, TS, 1 << 62), axis=2)
    room_m = np.min(np.where(s[None, None, :] > 0, TS, 1 << 62), axis=2)
    gp = np.minimum(D, room_p).sum(1)
    gm = np.minimum(D, room_m).sum(1)
    sign = np.where(gp >= gm, 1, -1)
    Dc = np.where(sign[:, None] > 0, np.minimum(D, room_p), np.minimum(D, room_m))
    return TS + (sign[:, None] * Dc)[:, :, None] * s[None, None, :]


def q1_design(name, ds, k, labels, n_samp, n_pow, seed, log, mss=20, power=True):
    t0 = time.time()
    topo = hgsse.Topology.window(k, WIN[k])
    cols, n_eval, exact = sample_cols(ds, topo, n_samp, seed)
    M = int(ds.M)
    rec = dict(design=name, k=k, M=M, W=WIN[k], strata=None if labels is None else
               int(len(np.unique(labels))), n_evaluated=float(n_eval), n_sampled=int(len(cols)),
               enumerated=bool(exact))
    if labels is None:
        T = pooled_tables(ds, cols)["table"].astype(np.int64)
        st = support_stats(T, bounds=True)
        l10 = st["l10pmin"]
        testable = st["nsup"] > 1
    else:
        sa = strata_annot(ds, labels, cols, mss)
        TS = np.asarray(sa["strata_table"], dtype=np.int64)
        st = strat_stats(TS, mss)
        l10 = st["l10pmin"]
        testable = st["n_inf"] > 0
    f_test = float(testable.mean()) if len(cols) else 0.0
    n_testable = n_eval * f_test
    jstar = tarone_est(l10, n_eval)
    thr_min = math.log10(ALPHA / max(n_testable, 1.0))
    thr_full = math.log10(ALPHA / jstar)
    lt = l10[testable]
    q = (np.quantile(lt, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist() if lt.size else [None] * 5)
    rec.update(testable_fraction=f_test, n_testable=n_testable, j_star=jstar,
               tarone_fraction=jstar / n_eval if n_eval else 0.0,
               log10_thr_minimal=thr_min, log10_thr_full=thr_full,
               threshold_shift_log10=thr_full - thr_min,
               denominator_ratio=n_testable / jstar if jstar else None,
               l10pmin_quantiles_testable=q,
               share_testable_pmin_above_minimal_thr=float(np.mean(lt > thr_min)) if lt.size else 0.0,
               share_testable_pmin_gt={str(c): float(np.mean(lt > -c)) if lt.size else 0.0
                                       for c in (2, 4, 6, 8, 10)},
               share_all_pmin_le_full_thr=float(np.mean(l10 <= thr_full)))
    if labels is None:
        # cost of p_min: which candidates the cheap bounds settle at the relevant thresholds
        ub, lb = st["ub_l10"], st["lb_l10"]
        cert_t = testable & (ub <= thr_min)           # p_min <= alpha / n_testable <= alpha / j*
        cert_u = testable & (lb > math.log10(ALPHA))  # p_min > alpha >= alpha / j*
        amb = testable & ~cert_t & ~cert_u
        j_lb = tarone_est(np.where(testable, lb, 0.0), n_eval)
        rec.update(res_support1=float(np.mean(~testable)), res_cert_testable=float(cert_t.mean()),
                   res_cert_untestable=float(cert_u.mean()), res_ambiguous=float(amb.mean()),
                   mean_support_all=float(st["nsup"].mean()),
                   mean_support_ambiguous=float(st["nsup"][amb].mean()) if amb.any() else 0.0,
                   mean_log2_support=float(np.mean(np.log2(np.maximum(st["nsup"], 1)))),
                   j_star_lowerbound_hist=j_lb,
                   threshold_shift_lowerbound_hist=math.log10(ALPHA / j_lb) - thr_min,
                   lb_gap_median=float(np.median((l10 - lb)[testable])) if testable.any() else 0.0)
    # power on planted interactions at the two thresholds. Per-table effect sizes, as in the
    # allocator's power sample: the planted shift puts the table's Woolf z at mult x z_N
    # (z_N = two-sided normal quantile at the minimal-Tarone level), i.e. D = mult z_N / sqrt(V)
    # with V = sum_x 1/(c_x + 1/2); with strata a common log-contrast theta = mult z_N /
    # sqrt(sum_h 1/V_h), D_h = theta / V_h. Shifts are clipped to the room the table has
    # (one sign), so sparse tables get their strongest feasible plant.
    if power and n_pow > 0 and testable.any() and rec["threshold_shift_log10"] > 0.01:
        # Candidates with p_min > alpha / j* have power 0 under both rules (p >= p_min), so
        # the sample is drawn from the candidates that stay in the full-Tarone family; power
        # over all testable candidates = share_in_full_family x this power.
        rng = np.random.default_rng(seed + 7)
        idx = np.flatnonzero(testable & (l10 <= thr_full))
        rec["share_testable_in_full_family"] = float(idx.size / max(testable.sum(), 1))
        idx = rng.choice(idx, size=min(n_pow, idx.size), replace=False)
        zN = float(stats.norm.isf(ALPHA / max(n_testable, 1.0) / 2))
        C = core()
        s_ = sgn(k)
        curve = []
        if idx.size == 0:
            mults = ()
        else:
            mults = (0.6, 0.8, 1.0, 1.2, 1.5, 2.0)
        for mult in mults:
            if labels is None:
                T0 = T[idx]
                V = np.sum(1.0 / (T0 + 0.5), axis=1)
                D = np.maximum(1, np.round(mult * zN / np.sqrt(V))).astype(np.int64)
                room_p = np.min(np.where(s_[None, :] < 0, T0, 1 << 62), axis=1)
                room_m = np.min(np.where(s_[None, :] > 0, T0, 1 << 62), axis=1)
                sign = np.where(room_p >= room_m, 1, -1)
                Dc = np.minimum(D, np.maximum(room_p, room_m))
                Tp = T0 + (sign * Dc)[:, None] * s_[None, :]
                clipped = float(np.mean(Dc < D))
                lp = np.array([C.exact_log10_p(np.ascontiguousarray(t)) for t in Tp])
            else:
                T0 = TS[idx]
                inf = st["informative"][idx]
                Vh = np.sum(1.0 / (T0 + 0.5), axis=2)
                I = np.where(inf, 1.0 / Vh, 0.0).sum(1)
                th = mult * zN / np.sqrt(np.maximum(I, 1e-300))
                D = np.where(inf, np.round(th[:, None] / Vh), 0).astype(np.int64)
                room_p = np.min(np.where(s_[None, None, :] < 0, T0, 1 << 62), axis=2)
                room_m = np.min(np.where(s_[None, None, :] > 0, T0, 1 << 62), axis=2)
                gp = np.minimum(D, room_p).sum(1)
                gm = np.minimum(D, room_m).sum(1)
                sign = np.where(gp >= gm, 1, -1)
                Dc = np.where(sign[:, None] > 0, np.minimum(D, room_p), np.minimum(D, room_m))
                clipped = float(np.mean(Dc.sum(1) < D.sum(1)))
                TSp = T0 + (sign[:, None] * Dc)[:, :, None] * s_[None, None, :]
                lp = np.array([C.exact_log10_p_stratified(np.ascontiguousarray(t), mss)
                               for t in TSp])
            curve.append(dict(z_mult=mult, clipped=clipped,
                              power_minimal=float(np.mean(lp <= thr_min)),
                              power_full=float(np.mean(lp <= thr_full))))
        if curve:
            rec["power"] = curve
            rec["power_gain_max"] = max(c["power_full"] - c["power_minimal"] for c in curve)
    rec["seconds"] = round(time.time() - t0, 2)
    log(f"  Q1 {name:<26} k={k} M={M:>5} S={rec['strata']}: testable {f_test:.3f}, "
        f"shift {rec['threshold_shift_log10']:+.2f} dec (n_test {n_testable:.3g} -> j* {jstar:.3g})"
        + (f", power gain max {rec['power_gain_max']:+.3f}" if "power_gain_max" in rec else "")
        + f" [{rec['seconds']}s]")
    return rec


def q1_fwer_design(name, k, M, L, W, maf, min_maf, rho, n_rep, seed, strata_K=None, iid=False):
    """Null replicates: every candidate of a window topology enumerated; exact-Bonferroni
    rejections with n_testable (minimal) and the full-Tarone denominator j*."""
    alphas = (0.05, 0.2, 0.5)
    V = {a: {"minimal": [], "full": [], "evaluated": []} for a in alphas}
    shifts, ntest, jst, neval = [], [], [], []
    topo = hgsse.Topology.window(k, W)
    for r in range(n_rep):
        sd = seed * 100003 + r
        if strata_K:
            X, tr = synth.binary_mixture(M, L, K=strata_K, fst=0.05, maf=maf, rho=rho, seed=sd)
            lab = tr.extra["labels"]
        elif iid:
            X, _ = synth.binary_iid(M, L, maf=maf, seed=sd)
            lab = None
        else:
            X, _ = synth.binary_ld(M, L, maf=maf, rho=rho, seed=sd)
            lab = None
        ds = make_ds(X, min_maf)
        _, _, cols = topo.enumerate(int(ds.L), int(ds.c))
        cols = cols[np.asarray(ds.col_valid)[cols].all(axis=1)]
        if lab is None:
            a = pooled_tables(ds, cols, exact=True)
            st = support_stats(a["table"].astype(np.int64))
            l10, lpe = st["l10pmin"], np.asarray(a["log10_p_exact"])
            nt = int((st["nsup"] > 1).sum())
        else:
            sa = strata_annot(ds, lab, cols, exact=True)
            st = strat_stats(np.asarray(sa["strata_table"], np.int64))
            l10, lpe = st["l10pmin"], np.asarray(sa["log10_p_exact"])
            nt = int((st["n_inf"] > 0).sum())
        ne = int(len(cols))
        neval.append(ne)
        ntest.append(nt)
        for a_ in alphas:
            j = tarone_exact(l10, a_)
            V[a_]["evaluated"].append(int(np.sum(lpe <= math.log10(a_ / max(ne, 1)))))
            V[a_]["minimal"].append(int(np.sum(lpe <= math.log10(a_ / max(nt, 1)))))
            V[a_]["full"].append(int(np.sum(lpe <= math.log10(a_ / j))))
            if a_ == ALPHA:
                jst.append(j)
                shifts.append(math.log10(max(nt, 1) / j))
    out = dict(design=name, k=k, M=M, L=L, W=W, maf=list(maf), rho=rho, strata=strata_K,
               n_rep=n_rep, n_evaluated_median=float(np.median(neval)),
               n_testable_median=float(np.median(ntest)), j_star_median=float(np.median(jst)),
               shift_median_log10=float(np.median(shifts)), rates={})
    for a_ in alphas:
        d = {}
        for key in ("evaluated", "minimal", "full"):
            v = np.array(V[a_][key])
            x = int((v > 0).sum())
            hi = float(stats.beta.ppf(0.975, x + 1, n_rep - x)) if x < n_rep else 1.0
            d[key] = dict(fwer=x / n_rep, fwer_hi95=hi, mean_V=float(v.mean()))
        out["rates"][str(a_)] = d
    return out


def q1(args, log):
    quick = args.quick
    n_samp = 1500 if quick else 12000
    n_pow = 0 if quick else 400
    recs = []
    L = 400 if quick else 2000
    ks = (3, 5) if quick else (2, 3, 4, 5, 6)
    Ms = (500,) if quick else (200, 1000, 5000)
    specs = ("wide",) if quick else ("balanced", "wide", "rare")
    for spec in specs:
        maf, mm = SPECTRA[spec]
        for M in Ms:
            X, _ = synth.binary_ld(M, L, maf=maf, rho=0.5, seed=1000 + M)
            ds = make_ds(X, mm)
            for k in ks:
                recs.append(q1_design(f"syn_ld_{spec}", ds, k, None, n_samp, n_pow,
                                      seed=k * 31 + M, log=log))
    # synthetic strata (mixtures, labels as strata)
    for K, M in (((4, 1000),) if quick else ((4, 1000), (4, 5000), (20, 1000), (20, 5000))):
        X, tr = synth.binary_mixture(M, L, K=K, fst=0.05, maf=(0.05, 0.5), rho=0.5, seed=77 + K)
        ds = make_ds(X)
        for k in ((3,) if quick else ks):
            recs.append(q1_design(f"syn_mix_strata{K}", ds, k, tr.extra["labels"], n_samp,
                                  n_pow // 2, seed=k * 17 + K, log=log))
    # real spectra
    f = load_founders()
    fm = f["fnd"]
    eur = fm & (f["sup"] == "EUR")
    real = [("1kG_EUR_founders", f["H"][eur], None),
            ("1kG_founders_super5", f["H"][fm], codes(f["sup"][fm])),
            ("1kG_founders_pop26", f["H"][fm], codes(f["pop"][fm]))]
    if not quick:
        c = load_coalescent()
        real += [("coal_OOA_EUR", c["H"][c["pop"] == "EUR"], None),
                 ("coal_OOA_pooled4", c["H"], codes(c["pop"]))]
    for name, H, lab in (real[:1] + real[2:3] if quick else real):
        ds = make_ds(H)
        for k in ((4,) if quick else ks):
            recs.append(q1_design(name, ds, k, lab, n_samp, n_pow // 2 if lab is not None else n_pow,
                                  seed=k * 13 + len(name), log=log))
    # FWER on null data (complete enumeration)
    fw = []
    nrep = 12 if quick else 1000
    fdes = [("k2_iid_rare", dict(k=2, M=150, L=150, W=40, maf=(0.02, 0.1), min_maf=0.01, rho=0.0,
                                 iid=True)),
            ("k3_ld_rare", dict(k=3, M=200, L=100, W=20, maf=(0.03, 0.12), min_maf=0.01, rho=0.5)),
            ("k4_ld_wide", dict(k=4, M=300, L=80, W=12, maf=(0.05, 0.5), min_maf=0.05, rho=0.5)),
            ("k5_ld_wide", dict(k=5, M=500, L=60, W=10, maf=(0.05, 0.5), min_maf=0.05, rho=0.5)),
            ("k3_strata4", dict(k=3, M=400, L=80, W=15, maf=(0.05, 0.5), min_maf=0.05, rho=0.3,
                                strata_K=4)),
            ("k4_strata8", dict(k=4, M=480, L=60, W=12, maf=(0.05, 0.5), min_maf=0.05, rho=0.3,
                                strata_K=8))]
    if quick:
        fdes = [fdes[1], fdes[4]]
    for i, (name, kw) in enumerate(fdes):
        t0 = time.time()
        kw = dict(kw)
        r = q1_fwer_design(name, kw.pop("k"), kw.pop("M"), kw.pop("L"), kw.pop("W"),
                           kw.pop("maf"), kw.pop("min_maf"), kw.pop("rho"), nrep, seed=500 + i,
                           **kw)
        r["seconds"] = round(time.time() - t0, 1)
        fw.append(r)
        a = r["rates"][str(ALPHA)]
        log(f"  Q1 FWER {name}: n_test {r['n_testable_median']:.0f} -> j* {r['j_star_median']:.0f}"
            f" ({r['shift_median_log10']:+.2f} dec); FWER@0.05 minimal {a['minimal']['fwer']:.3f}"
            f" full {a['full']['fwer']:.3f} (hi {a['full']['fwer_hi95']:.3f}); "
            f"@0.5 full {r['rates']['0.5']['full']['fwer']:.3f} [{r['seconds']}s]")
    cost = q1_cost(args, log)
    return dict(designs=recs, fwer=fw, cost=cost)


def q1_cost(args, log):
    """Per-term cost of the engine's lgamma loop and the scan kernel's cost per candidate."""
    C = core()
    t = np.array([60000, 40000, 40000, 60000], np.int64)     # k = 2, support 80,001 points
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        C.exact_log10_p(t)
        ts.append(time.perf_counter() - t0)
    ns_term = float(np.median(ts)) / (80001 * 4) * 1e9
    out = dict(ns_per_lgamma_term=ns_term, kernel=[])
    for M in ((1000,) if args.quick else (1000, 5000)):
        X, _ = synth.binary_ld(M, 2000 if not args.quick else 200, maf=(0.05, 0.5), rho=0.5,
                               seed=9)
        ds = make_ds(X)
        for k in ((3,) if args.quick else (2, 3, 4, 5, 6)):
            topo = hgsse.Topology.window(k, WIN[k])
            row = dict(M=M, k=k)
            for hist in (False, True):
                ts = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    r = hgsse.scan(ds, topo, top_k=100, histogram=hist, device="cpu",
                                   n_threads=NT, annotate=False, exact_p=False)
                    ts.append(time.perf_counter() - t0)
                ne = int(r.n_evaluated)
                row["ns_per_candidate_thread_" + ("hist" if hist else "topk")] = (
                    float(np.median(ts)) * NT / max(ne, 1) * 1e9)
            out["kernel"].append(row)
            log(f"  Q1 kernel M={M} k={k}: top-K {row['ns_per_candidate_thread_topk']:.0f} ns, "
                f"histogram {row['ns_per_candidate_thread_hist']:.0f} ns per candidate-thread")
    log(f"  Q1 engine lgamma term: {ns_term:.1f} ns")
    return out


# =======================================================================================
# Q2: ranking by g2 under top-K versus the exact p
# =======================================================================================
def _ranks(key_desc):
    """0-based rank of each element when sorting by key descending (ties: lower index)."""
    order = np.lexsort((np.arange(key_desc.size), -key_desc))
    r = np.empty(key_desc.size, np.int64)
    r[order] = np.arange(key_desc.size)
    return r


def haldane_z2(T):
    k = _k_of(T)
    s = sgn(k).astype(np.float64)
    c = T.astype(np.float64) + 0.5
    th = (np.log(c) * s[None, :]).sum(1)
    return th * th / (1.0 / c).sum(1)


Q2_MULTS = (1, 2, 5, 10, 20, 100)
Q2_NS = (1, 10, 100)


def q2_metrics(lpe, keys, testable, alpha=ALPHA):
    """keys: name -> descending score. Ranks of the top-n by exact p under each key."""
    n = lpe.size
    order_ex = np.lexsort((-keys["g2"], lpe))       # exact p asc, ties by g2 desc
    ntest = int(testable.sum())
    thr = math.log10(alpha / max(ntest, 1))
    sig = lpe <= thr
    out = dict(n_candidates=int(n), n_testable=ntest, log10_thr=thr, n_sig=int(sig.sum()), keys={})
    for name, kd in keys.items():
        r = _ranks(kd)
        d = {}
        for nn in Q2_NS:
            top = order_ex[:nn]
            rr = r[top]
            d[f"n{nn}"] = dict(
                outside={str(m): float(np.mean(rr >= m * nn)) for m in Q2_MULTS},
                K_needed=int(rr.max()) + 1, K_needed_over_n=(int(rr.max()) + 1) / nn,
                displacement_median=float(np.median(rr - np.arange(nn))),
                displacement_max=int(np.max(rr - np.arange(nn))))
        if sig.any():
            rs = r[sig]
            ns_ = int(sig.sum())
            d["sig"] = dict(lost_at_100=int(np.sum(rs >= 100)), lost_at_nsig=int(np.sum(rs >= ns_)),
                            lost_at_2nsig=int(np.sum(rs >= 2 * ns_)),
                            lost_at_5nsig=int(np.sum(rs >= 5 * ns_)),
                            K_needed=int(rs.max()) + 1, K_needed_over_nsig=(int(rs.max()) + 1) / ns_)
            if name == "g2":
                gmin = float(kd[sig].min())
                out["nonsig_above_weakest_sig_per_1e6"] = float(
                    np.sum((kd >= gmin) & ~sig) / n * 1e6)
        rho = stats.spearmanr(-lpe[testable], kd[testable]).statistic if testable.sum() > 2 else None
        d["spearman_vs_exact_testable"] = float(rho) if rho is not None else None
        out["keys"][name] = d
    return out


def q2_replicate(dz, rep, log):
    k, M, L, W = dz["k"], dz["M"], dz["L"], dz["W"]
    sd = dz["seed"] * 1009 + rep
    rng = np.random.default_rng(sd)
    lab = None
    if dz.get("real"):
        f = load_founders()
        m = f["fnd"] & ((f["sup"] == "EUR") if dz["real"] == "EUR" else True)
        off = int(rng.integers(0, 4000))
        X = f["H"][m][:, off:off + L].copy()
        if dz.get("strata") == "super":
            lab = codes(f["sup"][m])
    elif dz.get("strata_K"):
        X, tr = synth.binary_mixture(M, L, K=dz["strata_K"], fst=0.05, maf=dz["maf"], rho=0.5,
                                     seed=sd)
        lab = tr.extra["labels"]
    elif dz.get("iid"):
        X, _ = synth.binary_iid(M, L, maf=dz["maf"], seed=sd)
    else:
        X, _ = synth.binary_ld(M, L, maf=dz["maf"], rho=0.5, seed=sd)
    M = X.shape[0]
    # plants: 20 XORs at a geometric ladder of strengths, 0.7-4x the Bonferroni detection
    # level for balanced cells (sparse tables clip to their strongest feasible plant)
    n_guess = L * math.comb(W - 1, k - 1)
    zN = float(stats.norm.isf(ALPHA / n_guess / 2))
    eps0 = zN / math.sqrt(M)
    starts = rng.choice(np.arange(5, L - W - 5), size=20, replace=False)
    for i, mult in enumerate(np.geomspace(0.7, 4.0, 20)):
        loci = np.sort(starts[i] + np.concatenate([[0], rng.choice(np.arange(1, W), k - 1,
                                                                    replace=False)]))
        synth.plant_xor(X, list(map(int, loci)), eps0 * mult, rng, parity="auto",
                        eps_mode="added", on_infeasible="clip", inplace=True)
    ds = make_ds(X, dz.get("min_maf", 0.05))
    topo = hgsse.Topology.window(k, W)
    _, _, cols = topo.enumerate(int(ds.L), int(ds.c))
    cols = cols[np.asarray(ds.col_valid)[cols].all(axis=1)]
    if lab is None:
        a = pooled_tables(ds, cols, exact=True)
        T = a["table"].astype(np.int64)
        lpe = np.asarray(a["log10_p_exact"], dtype=np.float64)
        g2 = np.asarray(a["g2"], dtype=np.float64)
        st = support_stats(T)
        testable = st["nsup"] > 1
        lasym = np.asarray(a["log10_p"], dtype=np.float64)
        keys = {"g2": g2, "clip_pmin": -np.maximum(lasym, st["l10pmin"]),
                "haldane_z2": np.where(testable, haldane_z2(T), 0.0)}
    else:
        sa = strata_annot(ds, lab, cols, exact=True)
        TS = np.asarray(sa["strata_table"], np.int64)
        lpe = np.asarray(sa["log10_p_exact"], dtype=np.float64)
        g2 = np.asarray(sa["g2_common"], dtype=np.float64)
        st = strat_stats(TS, moments=True)
        testable = st["n_inf"] > 0
        lasym = np.asarray(sa["log10_p_common"], dtype=np.float64)
        keys = {"g2": g2, "clip_pmin": -np.maximum(lasym, st["l10pmin"]),
                "cond_score": np.where(testable, st["z"] ** 2, 0.0)}
    return q2_metrics(lpe, keys, testable)


def _agg(reps):
    """Average numeric leaves over replicates (max for K_needed / displacement_max / lost)."""
    def walk(xs, key=""):
        x0 = xs[0]
        if isinstance(x0, dict):
            return {kk: walk([x[kk] for x in xs if kk in x], kk) for kk in x0
                    if all(kk in x for x in xs) or isinstance(x0[kk], dict)}
        if x0 is None or isinstance(x0, str):
            return x0
        v = np.array([np.nan if x is None else x for x in xs], dtype=float)
        if key.startswith(("K_needed", "displacement_max", "lost")):
            return float(np.nanmax(v))
        return float(np.nanmean(v))
    return walk(reps)


def q2(args, log):
    quick = args.quick
    nrep = 1 if quick else 6
    designs = [
        dict(name="k2_iid_wide", k=2, M=500, L=300, W=50, maf=(0.05, 0.5), iid=True, seed=1),
        dict(name="k3_ld_rare", k=3, M=500, L=200, W=20, maf=(0.02, 0.08), min_maf=0.01, seed=2),
        dict(name="k3_ld_wide", k=3, M=300, L=200, W=20, maf=(0.05, 0.5), seed=3),
        dict(name="k4_ld_wide", k=4, M=500, L=150, W=12, maf=(0.05, 0.5), seed=4),
        dict(name="k4_ld_rare", k=4, M=2000, L=150, W=12, maf=(0.02, 0.08), min_maf=0.01, seed=5),
        dict(name="k5_ld_wide", k=5, M=1000, L=120, W=10, maf=(0.05, 0.5), seed=6),
        dict(name="k3_strata5", k=3, M=1000, L=150, W=15, maf=(0.05, 0.5), strata_K=5, seed=7),
        dict(name="k4_strata20", k=4, M=1000, L=120, W=12, maf=(0.05, 0.5), strata_K=20, seed=8),
        dict(name="1kG_EUR_founders_k3", k=3, M=0, L=300, W=20, real="EUR", seed=9),
        dict(name="1kG_EUR_founders_k4", k=4, M=0, L=200, W=12, real="EUR", seed=10),
        dict(name="1kG_founders_super5_k3", k=3, M=0, L=250, W=20, real="ALL", strata="super",
             seed=11),
    ]
    if quick:
        designs = [designs[3], designs[6]]
    out = []
    for dz in designs:
        t0 = time.time()
        reps = [q2_replicate(dz, r, log) for r in range(nrep)]
        agg = _agg(reps)
        agg.update(design=dz["name"], k=dz["k"], n_rep=nrep, seconds=round(time.time() - t0, 1),
                   per_rep_n_sig=[r["n_sig"] for r in reps],
                   per_rep_lost_at_100=[r["keys"]["g2"].get("sig", {}).get("lost_at_100", 0)
                                        for r in reps])
        out.append(agg)
        g = agg["keys"]["g2"]
        log(f"  Q2 {dz['name']:<24} cands {agg['n_candidates']:.0f}: top10-by-exact outside "
            f"top-10/20/100 by g2 {g['n10']['outside']['1']:.2f}/{g['n10']['outside']['2']:.2f}/"
            f"{g['n10']['outside']['10']:.2f}; K_needed(100) {g['n100']['K_needed']}; "
            f"sig {agg['n_sig']:.1f}, lost@100 {g.get('sig', {}).get('lost_at_100', 0)}, "
            f"K_needed(sig)/nsig {g.get('sig', {}).get('K_needed_over_nsig', float('nan')):.1f}"
            f" [{agg['seconds']}s]")
    return dict(designs=out)


# =======================================================================================
# Q3: sparse strata — calibration of g2_common, a warning rule, a conditional score
# =======================================================================================
Q3_MAF = {"wide": (0.05, 0.5), "balanced": (0.2, 0.5), "rare": (0.05, 0.15)}
EXACT_BUDGET = 4e8          # estimated log-sum-exp terms per grid cell for the exact p


def strata_null(S, Ms, L, maf, fst, seed):
    """S equal strata of Ms samples; independent sites with Balding–Nichols frequencies per
    stratum (Fst = fst): the k-way null holds within every stratum at every k."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(maf[0], maf[1], size=L)
    a, b = p * (1 - fst) / fst, (1 - p) * (1 - fst) / fst
    pf = np.clip(rng.beta(a[None, :], b[None, :], size=(S, L)), 0.01, 0.99)
    lab = np.repeat(np.arange(S), Ms)
    X = (rng.random((S * Ms, L)) < pf[lab]).astype(np.uint8)
    return X, lab


def _conv_cost(TS, inf):
    """Estimated log-sum-exp terms of the engine's convolution, per candidate."""
    st = support_stats(TS.reshape(-1, TS.shape[2]))
    n = np.where(inf, st["nsup"].reshape(inf.shape), 0).astype(np.float64)
    cum = np.cumsum(n, axis=1) - n
    return (cum * n).sum(1)


def q3_score_tables(TS, mss=20):
    """Candidate-level quantities from stratified tables: pooled engine stats (C++), the
    conditional score, p_min and the predictors."""
    st = strat_stats(TS, mss, moments=True)
    return st


def q3_cell(k, S, Ms, maf_name, n_c, seed, want_exact=True, X=None, lab=None, cols=None,
            mss=20):
    if X is None:
        X, lab = strata_null(S, Ms, 60, Q3_MAF[maf_name], 0.05, seed)
    ds = make_ds(X)
    if cols is None:
        rng = np.random.default_rng(seed + 1)
        cols = random_tuples(int(ds.L), k, n_c, rng)
    sa = strata_annot(ds, lab, cols, mss, exact=False)
    TS = np.asarray(sa["strata_table"], np.int64)
    inf = np.asarray(sa["strata_informative"]).astype(bool)
    t0 = time.perf_counter()
    st = strat_stats(TS, mss, moments=True)
    t_score = (time.perf_counter() - t0) / max(len(cols), 1)
    te = st["n_inf"] > 0
    g2 = np.asarray(sa["g2_common"], float)
    lpc = np.asarray(sa["log10_p_common"], float)
    lps = st["l10p_score"]
    cost = _conv_cost(TS, inf)
    lpe = np.full(len(cols), np.nan)
    t_exact = None
    if want_exact and cost[te].sum() <= EXACT_BUDGET:
        t0 = time.perf_counter()
        lpe = np.asarray(strata_annot(ds, lab, cols, mss, exact=True)["log10_p_exact"], float)
        t_exact = (time.perf_counter() - t0) / max(len(cols), 1)
    s = sgn(k)
    d0 = np.asarray(sa["strata_delta_null"], float)
    fit = TS[:, :, :] - d0[:, :, None] * s[None, None, :]
    mfc_h = fit.min(axis=2)
    ninf = np.maximum(inf.sum(1), 1)
    mfc = np.where(inf, mfc_h, 0).sum(1) / ninf          # mean min fitted cell per inf stratum
    moc = np.where(inf, TS.min(axis=2), 0).sum(1) / ninf  # mean min observed cell
    Msz = TS.sum(2)
    ecell = np.where(inf, Msz, 0).sum(1) / ninf / (1 << k)
    out = dict(te=te, g2=g2, lpc=lpc, lps=lps, lpe=lpe, z2=st["z"] ** 2, mfc=mfc, moc=moc,
               ecell=ecell, n_inf=st["n_inf"], cost=cost, t_score=t_score, t_exact=t_exact,
               TS=TS, inf=inf)
    return out


def _calib(lp, g, te):
    lp, g = lp[te], g[te]
    ok = np.isfinite(lp)
    if ok.sum() < 20:
        return None
    lp, g = lp[ok], g[ok]
    n = lp.size
    return dict(n=int(n), rej05=float(np.mean(lp <= math.log10(0.05))),
                rej01=float(np.mean(lp <= -2.0)), rej001=float(np.mean(lp <= -3.0)),
                lambda_q95=float(np.quantile(g, 0.95) / stats.chi2.ppf(0.95, 1)),
                lambda_med=float(np.median(g) / stats.chi2.ppf(0.5, 1)))


def _rule_eval(cells, pred, bad_key="bad"):
    """Threshold rules 'warn if pred < t': false-alarm / miss rates over grid cells."""
    vals = np.array([c[pred] for c in cells])
    bad = np.array([c[bad_key] for c in cells])
    res = []
    for t in np.unique(np.concatenate([vals, [np.inf]])):
        warn = vals < t
        fa = float(np.mean(warn[~bad])) if (~bad).any() else 0.0
        miss = float(np.mean(~warn[bad])) if bad.any() else 0.0
        res.append((t, fa, miss))
    zero_miss = [r for r in res if r[2] == 0.0]
    best0 = min(zero_miss, key=lambda r: r[1]) if zero_miss else None
    bal = min(res, key=lambda r: r[1] + r[2])
    return dict(predictor=pred, n_cells=len(cells), n_bad=int(bad.sum()),
                zero_miss_threshold=None if best0 is None else float(best0[0]),
                zero_miss_false_alarm=None if best0 is None else best0[1],
                balanced_threshold=float(bal[0]), balanced_false_alarm=bal[1],
                balanced_miss=bal[2])


def q3_power(k, S, Ms, maf_name, n_c, seed, log, mss=20):
    """Power and ranking in one sparse cell: planted common effects and one-stratum effects
    on the cell's own null tables; statistics: g2_common (chi2_1), conditional score
    (chi2_1), exact stratified p."""
    c = q3_cell(k, S, Ms, maf_name, n_c, seed)
    C = core()
    te = c["te"]
    idx = np.flatnonzero(te)
    TS0, inf0 = c["TS"][idx], c["inf"][idx]
    null = dict(lpc=c["lpc"][idx], lps=c["lps"][idx], lpe=c["lpe"][idx])
    have_exact = np.isfinite(null["lpe"]).all()
    a = 0.01
    adj = {key: float(np.quantile(null[key], a)) for key in null if np.isfinite(null[key]).all()}
    rng = np.random.default_rng(seed + 3)
    pick = rng.choice(idx.size, size=min(300, idx.size), replace=False)
    M = int(TS0[0].sum())
    res = dict(k=k, S=S, Ms=Ms, maf=maf_name, n_null=int(idx.size), alpha=a, curves={})
    z0 = float(stats.norm.isf(a / 2))
    for kind in ("common", "one_stratum"):
        curve = []
        for mult in ((1.0, 1.5, 2.0, 3.0) if kind == "common" else (1.0,)):
            eps = mult * z0 / math.sqrt(M)
            if kind == "common":
                TSp = _plant_strata(TS0[pick], eps, inf0[pick], seed=seed + int(mult * 10))
            else:
                # all of the effect in the largest informative stratum, the strongest
                # feasible shift there (a sparse stratum saturates: no strength ladder)
                h = np.argmax(np.where(inf0[pick], TS0[pick].sum(2), -1), axis=1)
                one = np.zeros_like(inf0[pick])
                one[np.arange(len(pick)), h] = True
                TSp = _plant_strata(TS0[pick], eps, one, seed=0, total=1 << 30)
            g = np.array([C.g2_stratified(np.ascontiguousarray(t), mss)["g2_common"] for t in TSp])
            lpc = chi2_l10(g)
            lps = strat_stats(TSp, mss, moments=True)["l10p_score"]
            lpe = (np.array([C.exact_log10_p_stratified(np.ascontiguousarray(t), mss) for t in TSp])
                   if have_exact else np.full(len(pick), np.nan))
            row = dict(eps_mult=mult)
            for key, v in (("lpc", lpc), ("lps", lps), ("lpe", lpe)):
                row[key + "_nominal"] = float(np.mean(v <= math.log10(a))) if np.isfinite(v).all() else None
                row[key + "_size_adj"] = (float(np.mean(v <= adj[key])) if key in adj and
                                          np.isfinite(v).all() else None)
            curve.append(row)
            if kind == "common" and mult == 2.0:
                allc = dict(lpc=np.concatenate([null["lpc"], lpc]),
                            lps=np.concatenate([null["lps"], lps]),
                            lpe=np.concatenate([null["lpe"], lpe]))
                if have_exact:
                    ex = allc["lpe"]
                    order = np.lexsort((allc["lpc"], ex))
                    top = set(order[:50].tolist())
                    rk = {}
                    for key in ("lpc", "lps"):
                        rk[key] = dict(
                            spearman=float(stats.spearmanr(ex, allc[key]).statistic),
                            top50_overlap=len(top & set(np.argsort(allc[key], kind="stable")[:50]
                                                        .tolist())) / 50)
                    res["ranking_vs_exact"] = rk
        res["curves"][kind] = curve
    res["size_null"] = {key: dict(nominal=float(np.mean(v <= math.log10(a))), adj_log10=adj.get(key))
                        for key, v in null.items() if np.isfinite(v).all()}
    res["t_score_per_candidate_s"] = c["t_score"]
    res["t_exact_per_candidate_s"] = c["t_exact"]
    log(f"  Q3 power k={k} S={S} Ms={Ms}: size@1% g2c {res['size_null']['lpc']['nominal']:.3f} "
        f"score {res['size_null']['lps']['nominal']:.3f}"
        + (f" exact {res['size_null']['lpe']['nominal']:.3f}" if 'lpe' in res['size_null'] else "")
        + "; common x2 (size-adj) g2c/score/exact "
        + "/".join(f"{res['curves']['common'][2].get(kk + '_size_adj') or float('nan'):.2f}"
                   for kk in ('lpc', 'lps', 'lpe'))
        + "; one-stratum (max) " + "/".join(
            f"{res['curves']['one_stratum'][0].get(kk + '_size_adj') or float('nan'):.2f}"
            for kk in ('lpc', 'lps', 'lpe')))
    return res


PRED_BINS = [0, 0.5, 1, 2, 3, 5, 8, 13, 20, 50, np.inf]


def q3(args, log):
    quick = args.quick
    if quick:
        grid = [(k, S, Ms, "wide") for k in (2, 4) for S in (5, 25) for Ms in (40, 200)]
        n_c = 400
    else:
        grid = [(k, S, Ms, m) for m in ("wide", "balanced", "rare") for k in (2, 3, 4, 5)
                for S in (2, 5, 10, 25, 50) for Ms in (25, 50, 100, 200, 400)]
        n_c = 3000
    cells = []
    pooled = {key: [] for key in ("mfc", "moc", "ecell", "lpc", "lps", "lpe", "k")}
    for i, (k, S, Ms, m) in enumerate(grid):
        t0 = time.time()
        c = q3_cell(k, S, Ms, m, n_c, seed=40000 + i)
        te = c["te"]
        rec = dict(k=k, S=S, Ms=Ms, maf=m, n_testable=int(te.sum()),
                   testable_fraction=float(te.mean()),
                   e_cell=Ms / (1 << k), mfc_median=float(np.median(c["mfc"][te])) if te.any() else 0.0,
                   moc_median=float(np.median(c["moc"][te])) if te.any() else 0.0,
                   n_inf_median=float(np.median(c["n_inf"][te])) if te.any() else 0.0,
                   common=_calib(c["lpc"], c["g2"], te), score=_calib(c["lps"], c["z2"], te),
                   exact=_calib(c["lpe"], c["g2"], te),
                   t_score_per_cand_s=c["t_score"], t_exact_per_cand_s=c["t_exact"],
                   mean_conv_cost=float(c["cost"][te].mean()) if te.any() else 0.0,
                   seconds=round(time.time() - t0, 2))
        if rec["common"] is None:
            continue
        rec["bad"] = bool(rec["common"]["rej05"] > 0.06 or rec["common"]["lambda_q95"] > 1.1)
        rec["score_bad"] = bool(rec["score"]["rej05"] > 0.06 or rec["score"]["lambda_q95"] > 1.1)
        cells.append(rec)
        for key in ("mfc", "moc", "ecell", "lpc", "lps", "lpe"):
            pooled[key].append(c[key][te])
        pooled["k"].append(np.full(int(te.sum()), k))
        log(f"  Q3 k={k} S={S:>2} Ms={Ms:>3} {m:<8}: g2c rej05 {rec['common']['rej05']:.3f} "
            f"lq95 {rec['common']['lambda_q95']:.2f} | score {rec['score']['rej05']:.3f} "
            f"{rec['score']['lambda_q95']:.2f} | exact "
            + (f"{rec['exact']['rej05']:.3f}" if rec["exact"] else "  -  ")
            + f" | mfc {rec['mfc_median']:.2f} e_cell {rec['e_cell']:.1f} [{rec['seconds']}s]")
    # real: founders, 26 population / 5 super-population strata, cross-chromosome tuples
    real = []
    f = load_founders()
    fm = f["fnd"]
    H = f["H"][fm]
    chrom = f["chrom"]
    rng = np.random.default_rng(99)
    sel21 = np.flatnonzero(chrom == "chr21")[::25]
    sel22 = np.flatnonzero(chrom == "chr22")[::25]
    sel = np.concatenate([sel21, sel22])
    ds_cols = H[:, sel]
    for lab_name, lab in (("pop26", codes(f["pop"][fm])), ("super5", codes(f["sup"][fm]))):
        for k in ((4,) if quick else (2, 3, 4, 5)):
            ds = make_ds(ds_cols)
            # map surviving columns back to chromosome membership
            keep = np.asarray(ds.col_valid).astype(bool)
            is21 = np.concatenate([np.ones(sel21.size, bool), np.zeros(sel22.size, bool)])
            L = int(ds.L)
            # with compact=True the valid loci are renumbered in order; use the dataset's
            # own orig positions when available
            orig = np.asarray(getattr(ds, "orig_pos", np.arange(L)))[:L]
            c21 = np.flatnonzero(is21[orig])
            c22 = np.flatnonzero(~is21[orig])
            nn = 400 if quick else 3000
            cols = np.empty((nn, k), np.int64)
            for i in range(nn):
                m1 = int(rng.integers(1, k))
                cols[i] = np.sort(np.concatenate([rng.choice(c21, m1, replace=False),
                                                  rng.choice(c22, k - m1, replace=False)]))
            cols = cols[keep[cols].all(1)] if keep.size == L else cols
            c = q3_cell(k, None, None, None, None, 0, X=ds_cols, lab=lab, cols=cols)
            te = c["te"]
            rec = dict(design=f"1kG_founders_{lab_name}_crosschr", k=k,
                       n_testable=int(te.sum()), mfc_median=float(np.median(c["mfc"][te])),
                       moc_median=float(np.median(c["moc"][te])),
                       e_cell=float(np.median(c["ecell"][te])),
                       common=_calib(c["lpc"], c["g2"], te), score=_calib(c["lps"], c["z2"], te),
                       exact=_calib(c["lpe"], c["g2"], te))
            real.append(rec)
            for key in ("mfc", "moc", "ecell", "lpc", "lps", "lpe"):
                pooled[key].append(c[key][te])
            pooled["k"].append(np.full(int(te.sum()), k))
            log(f"  Q3 real {rec['design']} k={k}: g2c rej05 {rec['common']['rej05']:.3f} lq95 "
                f"{rec['common']['lambda_q95']:.2f} | score {rec['score']['rej05']:.3f} "
                f"{rec['score']['lambda_q95']:.2f} | exact "
                + (f"{rec['exact']['rej05']:.3f}" if rec["exact"] else "-")
                + f" | mfc {rec['mfc_median']:.2f}")
    # rules over grid cells (design-level predictors)
    rules = [_rule_eval(cells, p) for p in ("mfc_median", "moc_median", "e_cell")]
    for r in rules:
        log(f"  Q3 rule warn if {r['predictor']} < t: zero-miss t={r['zero_miss_threshold']} "
            f"(false alarm {r['zero_miss_false_alarm']}), balanced t={r['balanced_threshold']:.2f} "
            f"FA {r['balanced_false_alarm']:.2f} miss {r['balanced_miss']:.2f} "
            f"({r['n_bad']}/{r['n_cells']} bad)")
    # candidate-level calibration by predictor bin (pooled over every cell and the real arms)
    P = {key: np.concatenate(v) for key, v in pooled.items()}
    bins = []
    for pred in ("mfc", "ecell"):
        for k in sorted(set(P["k"].tolist())):
            for lo, hi in zip(PRED_BINS[:-1], PRED_BINS[1:]):
                m = (P["k"] == k) & (P[pred] >= lo) & (P[pred] < hi)
                if m.sum() < 200:
                    continue
                ex = P["lpe"][m]
                exm = np.isfinite(ex)
                bins.append(dict(predictor=pred, k=k, lo=lo, hi=None if hi == np.inf else hi,
                                 n=int(m.sum()),
                                 rej05_common=float(np.mean(P["lpc"][m] <= math.log10(0.05))),
                                 rej05_score=float(np.mean(P["lps"][m] <= math.log10(0.05))),
                                 rej05_exact=float(np.mean(ex[exm] <= math.log10(0.05)))
                                 if exm.sum() >= 200 else None))
    # power / ranking in sparse cells
    pw = []
    pcells = ([(3, 25, 50, "wide")] if quick else
              [(2, 50, 25, "wide"), (3, 25, 50, "wide"), (4, 10, 100, "wide"),
               (4, 26, 100, "wide"), (3, 5, 200, "wide"), (5, 10, 100, "balanced")])
    for i, (k, S, Ms, m) in enumerate(pcells):
        pw.append(q3_power(k, S, Ms, m, 1000 if quick else 3000, 70000 + i, log))
    return dict(cells=cells, real=real, rules=rules, bins=bins, power=pw)


# =======================================================================================
# Q4: cost of the exact stratified p, and a remedy
# =======================================================================================
def bench_tables(k, M, S, p, seed):
    """(S, 2^k) tables: S equal strata of M // S samples, k independent sites at frequency p,
    cell counts multinomial (seeded)."""
    rng = np.random.default_rng(seed)
    x = np.arange(1 << k)
    bits = (x[:, None] >> np.arange(k - 1, -1, -1)[None, :]) & 1
    pr = np.prod(np.where(bits == 1, p, 1 - p), axis=1)
    return np.stack([rng.multinomial(M // S, pr) for _ in range(S)]).astype(np.int64)


def conv_terms(TS, mss=20):
    """(convolution pair terms, lgamma terms) of the engine's exact stratified p."""
    st = support_stats(TS)
    inf = (TS.sum(1) >= mss) & (st["nsup"] > 1)
    n = st["nsup"][inf].astype(np.float64)
    cum = np.cumsum(n) - n
    return float((cum * n).sum()), float(n.sum() * TS.shape[1]), float(n.sum())


def _lgamma_term_seconds():
    """Seconds per lgamma term of the engine's support enumeration (median of 3, one large
    unstratified k = 2 support of 80,001 points)."""
    t = np.array([60000, 40000, 40000, 60000], np.int64)
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        core().exact_log10_p(t)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) / (80001 * 4)


def _pair_coef(xs, ys, lg_s):
    r = [(y - lg * lg_s) / pt for (pt, lg), y in zip(xs, ys) if y >= 1e-3 and pt > 0]
    return float(np.median(r)) if r else 10e-9


def q4_fit(rows, lg_s):
    """Cost model and scaling exponents from the measured rows (also used to refit stored
    results)."""
    xs = [[r["pair_terms"], r["lgamma_terms"]] for r in rows if "measured_s" in r]
    ys = [r["measured_s"] for r in rows if "measured_s" in r]
    a = _pair_coef(xs, ys, lg_s)
    for r in rows:
        r["model_s"] = float(a * r["pair_terms"] + lg_s * r["lgamma_terms"])
    expo = []
    for al in sorted(set(r["alleles"] for r in rows)):
        for k in sorted(set(r["k"] for r in rows)):
            for S in sorted(set(r["S"] for r in rows)):
                pts_ = [(r["M"], r["measured_s"]) for r in rows if r["k"] == k and r["S"] == S
                        and r["alleles"] == al and "measured_s" in r and r["measured_s"] >= 1e-3]
                if len(pts_) >= 2:
                    x = np.log([p[0] for p in pts_])
                    y = np.log([p[1] for p in pts_])
                    expo.append(dict(k=k, S=S, alleles=al,
                                     exponent_M=float(np.polyfit(x, y, 1)[0]), n=len(pts_),
                                     M_range=[int(min(p[0] for p in pts_)),
                                              int(max(p[0] for p in pts_))]))
    return (a, lg_s), expo


# ---------------------------------------------------------------------------------------
# Remedy prototype: exponentially tilted, truncated convolution (exact up to a stated bound)
# ---------------------------------------------------------------------------------------
class _Stratum:
    def __init__(self, c, s, tau, depth=None):
        self.c, self.s = c, s
        self.ulo = -int(np.min(c[s < 0]))
        self.uhi = int(np.min(c[s > 0]))
        md = int(_mode(c[None, :], s, np.array([self.ulo]), np.array([self.uhi]))[0])
        cm = (c - md * s).astype(np.float64) + 0.5
        self.sd = float(1.0 / math.sqrt(np.sum(1.0 / cm)))
        self.mode = md
        self.lmax = float(logP_at(c[None, :], np.array([md]), s)[0])
        self.lp0 = float(logP_at(c[None, :], np.array([0]), s)[0])
        self.lterms = 0
        d = tau if depth is None else depth
        self.set_window(int(math.ceil(math.sqrt(2.0 * d) * 1.3 * self.sd)) + 8)

    def set_window(self, h):
        # the window always contains the observed point u = 0
        self.h = h
        a = max(self.ulo, min(self.mode - h, 0))
        b = min(self.uhi, max(self.mode + h, 0))
        self.U = np.arange(a, b + 1, dtype=np.int64)
        cells = self.c[None, :] - self.U[:, None] * self.s[None, :]
        self.lpu = -special.gammaln(cells.astype(np.float64) + 1.0).sum(1)
        self.lterms += self.U.size * self.c.size
        # normalise over the window (neglected mass checked by the caller via edge depth)
        self.logZ = float(special.logsumexp(self.lpu))

    def tilt(self, lam):
        a = self.lpu + lam * self.U
        lm = float(special.logsumexp(a))
        q = np.exp(a - lm)
        mu = float(np.sum(q * self.U))
        var = float(np.sum(q * (self.U - mu) ** 2))
        return lm - self.logZ, q, mu, var


def _tilted_window(strata, tstar, tau, stats_):
    """ln P_T(t) for t in a window around ``tstar`` (tilt so that E_lambda[T] = tstar)."""
    lo_T = sum(st.ulo for st in strata)
    hi_T = sum(st.uhi for st in strata)
    tstar = min(max(tstar, lo_T), hi_T)

    def solve_lam():
        lam = 0.0
        a_, b_ = -60.0, 60.0
        for _ in range(200):
            mu = var = 0.0
            for st in strata:
                _, _, m_, v_ = st.tilt(lam)
                mu += m_
                var += v_
            f = mu - tstar
            if abs(f) < 0.25 or b_ - a_ < 1e-12:
                break
            if f > 0:
                b_ = lam
            else:
                a_ = lam
            nl = lam - f / max(var, 1e-12)
            lam = nl if a_ < nl < b_ else 0.5 * (a_ + b_)
        return lam
    # solve the tilt; widen any window whose tilted mass at a non-endpoint edge is not
    # negligible; repeat until no window changes
    for _ in range(40):
        lam = solve_lam()
        again = False
        for st in strata:
            _, q, _, _ = st.tilt(lam)
            qm = q.max()
            e_lo = st.U[0] > st.ulo and q[0] > qm * math.exp(-tau)
            e_hi = st.U[-1] < st.uhi and q[-1] > qm * math.exp(-tau)
            if e_lo or e_hi:
                st.set_window(st.h * 2)
                again = True
        if not again:
            break
    logM = 0.0
    dist, off = np.ones(1), 0
    for st in strata:
        lm, q, _, _ = st.tilt(lam)
        logM += lm
        keep = np.flatnonzero(q >= q.max() * math.exp(-tau - 5))
        q = q[keep[0]:keep[-1] + 1]
        o = int(st.U[keep[0]])
        if dist.size * q.size > 2_000_000:
            from scipy.signal import fftconvolve
            dist = np.maximum(fftconvolve(dist, q), 0.0)
        else:
            dist = np.convolve(dist, q)
        stats_["mult_adds"] += dist.size * q.size if dist.size * q.size <= 2_000_000 else \
            int(3 * (dist.size) * math.log2(max(dist.size, 2)))
        off += o
        m = dist.max()
        keep = np.flatnonzero(dist >= m * 1e-22)
        dist = dist[keep[0]:keep[-1] + 1]
        off += int(keep[0])
    t = off + np.arange(dist.size)
    with np.errstate(divide="ignore"):
        lp = np.log(dist) - lam * t + logM
    return t, lp


def tilted_exact_l10p(TS, mss=20, tau=40.0, stats_=None):
    """Prototype remedy for the exact stratified p (same rule as the engine): per-stratum
    log pmfs on windows around the mode, exponential tilting to the observed point (and to
    the opposite crossing), truncated linear-space convolution.  Neglected mass per stratum
    and per truncation is below e^-tau of the tilted maximum."""
    if stats_ is None:
        stats_ = {}
    stats_.setdefault("mult_adds", 0)
    TS = np.asarray(TS, dtype=np.int64)
    k = _k_of(TS)
    s = sgn(k)
    st_all = support_stats(TS)
    inf = (TS.sum(1) >= mss) & (st_all["nsup"] > 1)
    idx = np.flatnonzero(inf)
    if idx.size == 0:
        return 0.0
    if idx.size == 1:
        return float(core().exact_log10_p(np.ascontiguousarray(TS[idx[0]])))
    strata = [_Stratum(TS[h], s, tau) for h in idx]
    dtot = sum(st.lmax - st.lp0 for st in strata)     # depth of the observed point
    strata = [_Stratum(TS[h], s, tau, depth=dtot + tau) for h in idx]
    lo_T = sum(st.ulo for st in strata)
    hi_T = sum(st.uhi for st in strata)
    pts = {}

    def add(t, lp):
        for a, b in zip(t.tolist(), lp.tolist()):
            if a not in pts or b > pts[a]:
                pts[a] = b
    t1, l1 = _tilted_window(strata, 0, tau, stats_)
    add(t1, l1)
    L0 = pts[0]
    # mean / sd of T at lambda = 0
    mu = sum(st.tilt(0.0)[2] for st in strata)
    sd = math.sqrt(max(sum(st.tilt(0.0)[3] for st in strata), 1e-12))
    # far crossing: first t beyond the mode on the other side with ln P(t) <= L0 + TIE
    side = 1 if mu > 0 else -1
    c2 = int(round(2 * mu))
    for _ in range(40):
        c2 = min(max(c2, lo_T), hi_T)
        t2, l2 = _tilted_window(strata, c2, tau, stats_)
        add(t2, l2)
        tt = np.array(sorted(pts))
        ll = np.array([pts[x] for x in tt])
        far = (tt * side > 0) & (tt * side >= mu * side)
        below = far & (ll <= L0 + TIE)
        if not below.any():
            if (side > 0 and tt.max() >= hi_T) or (side < 0 and tt.min() <= lo_T):
                break            # no crossing on that side: the support ends first
            c2 = int((tt.max() if side > 0 else tt.min()) + side * max(1, int(2 * sd)))
            continue
        first = tt[below].min() if side > 0 else tt[below].max()
        # resolved when the point just inside `first` was computed (it is then above L0);
        # otherwise re-centre inward
        inner = first - side
        if inner in pts or abs(inner - mu) < 1:
            # final window centred on the crossing itself: the crossing and the tail beyond
            # it are then central (window edges carry truncation error)
            t3, l3 = _tilted_window(strata, int(first), tau, stats_)
            add(t3, l3)
            break
        c2 = int(inner - side * max(1, int(sd)))
    tt = np.array(sorted(pts))
    ll = np.array([pts[x] for x in tt])
    sel = ll <= L0 + TIE
    lp = special.logsumexp(ll[sel])
    return min(0.0, float(lp) / LN10)


def q4(args, log):
    quick = args.quick
    C = core()
    cap = 1.5 if quick else 45.0
    ks = (2, 3) if quick else (2, 3, 4)
    Ms = (5000, 20000) if quick else (5000, 20000, 100000, 300000, 1000000)
    Ss = (2, 10) if quick else (2, 10, 100)
    alle = {"balanced": 0.5, "rare": 0.05}
    rows = []
    # cost model t = a * pair_terms + b * lgamma_terms: b measured directly (one large
    # unstratified support), a = median of (t - b lg) / pairs over measured cells >= 1 ms
    lg_s = _lgamma_term_seconds()
    fit_x, fit_y = [], []

    def predict(pt, lg):
        a = _pair_coef(fit_x, fit_y, lg_s) if len(fit_y) >= 3 else 10e-9
        return pt * a + lg * lg_s
    cells = [(k, M, S, a) for a in alle for k in ks for S in Ss for M in Ms]
    for k, M, S, a in sorted(cells, key=lambda c: (c[1], c[2])):
        TS = bench_tables(k, M, S, alle[a], seed=k * 7 + S)
        pt, lg, nsum = conv_terms(TS)
        pred = predict(pt, lg)
        row = dict(k=k, M=M, S=S, alleles=a, support_total=nsum, pair_terms=pt,
                   lgamma_terms=lg, predicted_s=pred,
                   peak_bytes_model=8.0 * (2 * nsum + nsum / max(S, 1)) if S > 1 else 8.0 * nsum)
        if pred <= cap:
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                v = C.exact_log10_p_stratified(TS, 20)
                ts.append(time.perf_counter() - t0)
            row.update(measured_s=float(np.median(ts)), log10_p=float(v))
            fit_x.append([pt, lg])
            fit_y.append(row["measured_s"])
        rows.append(row)
        log(f"  Q4 k={k} M={M:>7} S={S:>3} {a:<8}: support {nsum:>9.0f}, pairs {pt:.2e}, "
            + (f"measured {row['measured_s'] * 1e3:9.2f} ms" if "measured_s" in row else
               f"predicted {pred:9.2f} s (not run)"))
    co, expo = q4_fit(rows, lg_s)
    # Python reference (spec oracle) for a few small cells
    pyref = []
    for k, M, S in ((2, 5000, 2), (3, 5000, 10)) + ((() if quick else ((2, 20000, 2),))):
        TS = bench_tables(k, M, S, 0.5, seed=k * 7 + S)
        t0 = time.perf_counter()
        ref.exact_log10_p_stratified(TS)
        pyref.append(dict(k=k, M=M, S=S, seconds=time.perf_counter() - t0))
    # peak memory of the engine call (fresh process, ru_maxrss delta)
    mem = []
    for k, M, S in (((2, 20000, 2),) if quick else ((2, 100000, 2), (2, 100000, 100))):
        code = ("import sys,resource;sys.path.insert(0,%r);sys.path.insert(0,%r);"
                "import audit_stats as A;from hgsse._native import core;"
                "T=A.bench_tables(%d,%d,%d,0.5,%d);core();"
                "r0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;"
                "core().exact_log10_p_stratified(T,20);"
                "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss-r0)"
                % (os.path.join(REPO, "python"), HERE, k, M, S, k * 7 + S))
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env=dict(os.environ, OMP_NUM_THREADS="1"))
        try:
            kb = int(r.stdout.strip().splitlines()[-1])
        except Exception:
            kb = None
        nsum = conv_terms(bench_tables(k, M, S, 0.5, seed=k * 7 + S))[2]
        mem.append(dict(k=k, M=M, S=S, maxrss_delta_kb=kb, model_bytes=8.0 * (2 * nsum + nsum / S)))
        log(f"  Q4 memory k={k} M={M} S={S}: maxrss +{kb} kB (model {8 * 2.5 * nsum / 1024:.0f} kB)")
    # remedy: validation against the engine, then timing at scale
    val = []
    rng = np.random.default_rng(4242)
    nval = 40 if quick else 400
    for i in range(nval):
        k = int(rng.choice([2, 3, 4]))
        S = int(rng.choice([2, 5, 10, 30]))
        M = int(rng.choice([2000, 6000, 20000] if not quick else [2000, 6000]))
        p = float(rng.choice([0.5, 0.2, 0.05]))
        TS = bench_tables(k, M, S, p, seed=900000 + i)
        if rng.random() < 0.5:   # planted common effect of random strength
            inf = (TS.sum(1) >= 20)
            eps = float(rng.uniform(0.0, 8.0)) / math.sqrt(M)
            TS = _plant_strata(TS[None], eps, inf[None], seed=i)[0]
        pt, lg, _ = conv_terms(TS)
        if pt > 5e7:
            continue
        ex = C.exact_log10_p_stratified(TS, 20)
        sst = {}
        tl = tilted_exact_l10p(TS, stats_=sst)
        sc = float(strat_stats(TS[None], 20, moments=True)["l10p_score"][0])
        val.append(dict(k=k, S=S, M=M, p=p, exact=ex, tilted=tl, score=sc,
                        err_tilted=abs(tl - ex), err_score=abs(sc - ex)))
    et = np.array([v["err_tilted"] for v in val])
    es = np.array([v["err_score"] for v in val])
    ex_all = np.array([v["exact"] for v in val])
    log(f"  Q4 remedy validation (n={len(val)}, log10 p down to {ex_all.min():.1f}): tilted "
        f"max |err| {et.max():.2e} median {np.median(et):.1e}; normal/score max {es.max():.2f} "
        f"median {np.median(es):.3f}")
    rem = []
    for k, M, S, a in (((2, 20000, 2, "balanced"), (2, 20000, 10, "balanced")) if quick else
                       [(k, M, S, a) for k in (2, 4) for M in (100000, 1000000)
                        for S in (2, 10, 100) for a in ("balanced", "rare")]):
        TS = bench_tables(k, M, S, alle[a], seed=k * 7 + S)
        for planted in (False, True):
            T2 = TS
            if planted:
                T2 = _plant_strata(TS[None], 6.0 / math.sqrt(M), (TS.sum(1) >= 20)[None],
                                   seed=1)[0]
            sst = {}
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                v = tilted_exact_l10p(T2, stats_=sst)
                ts.append(time.perf_counter() - t0)
            pt, lg, _ = conv_terms(T2)
            mrow = [r for r in rows if r["k"] == k and r["M"] == M and r["S"] == S
                    and r["alleles"] == a]
            eng = mrow[0].get("measured_s") if mrow else None
            rem.append(dict(k=k, M=M, S=S, alleles=a, planted=planted, log10_p=v,
                            prototype_python_s=float(np.median(ts)),
                            mult_adds=sst["mult_adds"] / 3,
                            engine_measured_s=eng,
                            engine_model_s=float(co[0] * pt + co[1] * lg)))
            log(f"  Q4 remedy k={k} M={M:>7} S={S:>3} {a:<8} {'planted' if planted else 'null   '}:"
                f" log10 p {v:8.2f}, prototype {np.median(ts) * 1e3:8.1f} ms (python), engine "
                + (f"{eng:.2f} s measured" if eng else f"{rem[-1]['engine_model_s']:.1f} s model"))
    return dict(rows=rows, cost_model=dict(s_per_pair_term=float(co[0]),
                                           s_per_lgamma_term=float(co[1])),
                exponents=expo, python_reference=pyref, memory=mem,
                remedy_validation=dict(n=len(val), max_err_tilted=float(et.max()),
                                       median_err_tilted=float(np.median(et)),
                                       max_err_score=float(es.max()),
                                       median_err_score=float(np.median(es)),
                                       p90_err_score=float(np.quantile(es, 0.9)),
                                       min_log10_p=float(ex_all.min()),
                                       by_p=[dict(range=r_, n=int(m.sum()),
                                                  max_err_tilted=float(et[m].max()) if m.any() else None,
                                                  median_err_score=float(np.median(es[m])) if m.any() else None,
                                                  max_err_score=float(es[m].max()) if m.any() else None)
                                             for r_, m in (("> -2", ex_all > -2),
                                                           ("-2..-6", (ex_all <= -2) & (ex_all > -6)),
                                                           ("-6..-12", (ex_all <= -6) & (ex_all > -12)),
                                                           ("< -12", ex_all <= -12))]),
                remedy_timing=rem)


# =======================================================================================
# Output
# =======================================================================================
def _f(x, nd=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    if abs(x) >= 1e5:
        return f"{x:.3g}"
    return f"{x:.{nd}f}"


def _pct(x, nd=1):
    return "–" if x is None else f"{100 * x:.{nd}f} %"


def write_md(out, path):
    L = []
    w = L.append
    meta = out["meta"]
    w("# Statistical audit investigation: full Tarone, top-K ranking, sparse strata, exact "
      "stratified p cost\n")
    w(f"Generated by `validation/audit_stats.py`{' --quick' if meta['quick'] else ''} "
      f"({meta['date']}, git {meta['git']}, {meta['seconds']:.0f} s). At most {NT} threads; "
      "Q4 timings single-threaded, median of 3, on a machine shared with other jobs. "
      "alpha = 0.05 familywise throughout unless stated.\n")
    if "self_check" in out:
        sc = out["self_check"]
        w(f"Self-check: p_min from the margins equals the engine's exact p of the extreme table "
          f"(max |Δ log10| {sc['max_abs_err_l10pmin']:.1e} over {sc['n']} tables; stratified "
          f"{sc['max_abs_err_l10pmin_strat']:.1e} over {sc['n_strat']}).\n")
    if "q1" in out:
        q = out["q1"]
        w("## Q1 — Full Tarone testability\n")
        w("Window topologies (W = 50, 20, 12, 10, 9 at k = 2..6); p_min from a seeded random "
          "sample of candidates; n_testable = candidates with a support of more than one "
          "point (the engine's count); j* = full-Tarone denominator solved on the sample "
          "(m(d) = n_evaluated x share with p_min <= d). Shift = log10(n_testable / j*): how "
          "many decades the exact-p Bonferroni threshold loosens. Power: random candidates "
          "of the full-Tarone family (p_min <= α/j*; the others have power 0 under both rules) "
          "get a planted shift that puts their Woolf z at 0.6–2x z_N (z_N at the "
          "minimal-Tarone level; clipped to the room the table has); 'gain' = largest power "
          "difference over that ladder, exact p, familywise α = 0.05.\n")
        w("| design | k | M | S | testable | n_testable | j* | shift (dec) | testable with p_min > α/n_test | shift, LB histogram | testable in full family | power minimal → full at z_N (gain max) |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in q["designs"]:
            w(f"| {r['design']} | {r['k']} | {r['M']:,} | {r['strata'] or '–'} | "
              f"{_pct(r['testable_fraction'])} | {_f(r['n_testable'], 0)} | {_f(r['j_star'], 0)} | "
              f"{_f(r['threshold_shift_log10'])} | {_pct(r['share_testable_pmin_above_minimal_thr'])} | "
              f"{_f(r.get('threshold_shift_lowerbound_hist'))} | "
              f"{_pct(r.get('share_testable_in_full_family'))} | "
              + (f"{r['power'][2]['power_minimal']:.2f} → {r['power'][2]['power_full']:.2f} "
                 f"({r['power_gain_max']:+.2f})" if r.get("power") and
                 r["power"][2].get("power_minimal") is not None else "–") + " |")
        w("\n**Validity on null data** (every candidate enumerated; rejections with the exact p; "
          "FWER = share of replicates with any rejection, hi95 = Clopper–Pearson upper bound; "
          "mean V = mean number of rejections, which Bonferroni/Tarone bound by alpha):\n")
        w("| design | reps | n_evaluated | n_testable | j* | shift | α | FWER evaluated | FWER minimal | FWER full (hi95) | mean V full |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in q["fwer"]:
            for a, d in r["rates"].items():
                w(f"| {r['design']} | {r['n_rep']} | {_f(r['n_evaluated_median'], 0)} | "
                  f"{_f(r['n_testable_median'], 0)} | {_f(r['j_star_median'], 0)} | "
                  f"{_f(r['shift_median_log10'])} | {a} | {d['evaluated']['fwer']:.3f} | "
                  f"{d['minimal']['fwer']:.3f} | {d['full']['fwer']:.3f} ({d['full']['fwer_hi95']:.3f}) | "
                  f"{d['full']['mean_V']:.3f} |")
        c = q["cost"]
        w(f"\n**Cost.** Engine lgamma term: {c['ns_per_lgamma_term']:.1f} ns. Scan kernel "
          "(4 threads, ns per candidate per thread):\n")
        w("| M | k | top-K | histogram |")
        w("|---|---|---|---|")
        for r in c["kernel"]:
            w(f"| {r['M']:,} | {r['k']} | {r['ns_per_candidate_thread_topk']:.0f} | "
              f"{r['ns_per_candidate_thread_hist']:.0f} |")
        w("\nWhat the cheap bounds settle (unstratified designs; UB = P(end) / max(P(0), "
          "P(other end)) <= α/n_testable means certainly testable; LB = P(end) / (P(mode) "
          "min(n, geometric)) > α means certainly untestable; the rest is ambiguous):\n")
        w("| design | k | M | support 1 | certainly testable | certainly untestable | ambiguous | mean support (ambiguous) | mean support (all) | LB gap median (dec) |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for r in q["designs"]:
            if "res_support1" in r:
                w(f"| {r['design']} | {r['k']} | {r['M']:,} | {_pct(r['res_support1'])} | "
                  f"{_pct(r['res_cert_testable'])} | {_pct(r['res_cert_untestable'])} | "
                  f"{_pct(r['res_ambiguous'])} | {_f(r['mean_support_ambiguous'], 1)} | "
                  f"{_f(r['mean_support_all'], 1)} | {_f(r['lb_gap_median'])} |")
        w("")
    if "q2" in out:
        q = out["q2"]
        w("## Q2 — Ranking by g2 under top-K versus the exact p\n")
        w("Every candidate of a window topology enumerated (20 planted XORs per dataset at "
          "0.7–4x the Bonferroni detection strength, plus the background); exact p for "
          "all. 'outside' = share of the top-n by exact p that fall outside the top-K by the "
          "key, K = multiple x n. K_needed = the K that keeps all of them. Significant = exact "
          "p <= α / n_testable over the enumerated set. Means over replicates; K_needed and "
          "'lost' are maxima over replicates.\n")
        w("| design | key | cands | sig | top-10 outside K=10/20/50/100 | K_needed/n (n=10, 100) | top-100 displacement median / max | sig lost @K=100 / @nsig / @2nsig | K_needed/nsig | Spearman (testable) |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for r in q["designs"]:
            for key, d in r["keys"].items():
                sg = d.get("sig", {})
                o = d["n10"]["outside"]
                w(f"| {r['design']} | {key} | {_f(r['n_candidates'], 0)} | {_f(r['n_sig'], 1)} | "
                  f"{o['1']:.2f} / {o['2']:.2f} / {o['5']:.2f} / {o['10']:.2f} | "
                  f"{d['n10']['K_needed_over_n']:.1f}, {d['n100']['K_needed_over_n']:.1f} | "
                  f"{d['n100']['displacement_median']:.0f} / {d['n100']['displacement_max']:.0f} | "
                  f"{_f(sg.get('lost_at_100'), 0)} / {_f(sg.get('lost_at_nsig'), 0)} / "
                  f"{_f(sg.get('lost_at_2nsig'), 0)} | {_f(sg.get('K_needed_over_nsig'), 1)} | "
                  f"{_f(d['spearman_vs_exact_testable'], 3)} |")
        w("\nNon-significant candidates with g2 at or above the weakest significant one, per "
          "million candidates (g2 key): " + "; ".join(
              f"{r['design']} {_f(r.get('nonsig_above_weakest_sig_per_1e6'), 0)}"
              for r in q["designs"]) + ".\n")
    if "q3" in out:
        q = out["q3"]
        w("## Q3 — Sparse strata: calibration of g2_common, a warning rule, a conditional score\n")
        w("Null data: S equal strata of M_s samples, independent sites with Balding–Nichols "
          "frequencies per stratum (Fst 0.05), random k-tuples of 60 sites; rates among "
          "testable candidates at nominal 5 %; λ_q95 = q95(statistic) / 3.84. g2c = "
          "g2_common χ²₁; score = conditional score z² χ²₁ (z = −Σ_h E_h[u] / sqrt(Σ_h Var_h[u]) "
          "from each stratum's exact conditional distribution); exact = engine exact "
          "stratified p ('–' where its cost exceeded the per-cell budget). 'mfc' = mean over "
          "informative strata of the smallest fitted null cell (median over candidates).\n")
        for maf in ("wide", "balanced", "rare"):
            sub = [c for c in q["cells"] if c["maf"] == maf]
            if not sub:
                continue
            Mss = sorted(set(c["Ms"] for c in sub))
            w(f"\nMAF {maf}: g2c rej % / λ_q95 — score rej % / λ_q95 — exact rej % (mfc)\n")
            w("| k | S | " + " | ".join(f"M_s = {m}" for m in Mss) + " |")
            w("|---|---|" + "---|" * len(Mss))
            for k in sorted(set(c["k"] for c in sub)):
                for S in sorted(set(c["S"] for c in sub)):
                    cells = []
                    for m in Mss:
                        c = [x for x in sub if x["k"] == k and x["S"] == S and x["Ms"] == m]
                        if not c:
                            cells.append("–")
                            continue
                        c = c[0]
                        e = c["exact"]["rej05"] if c["exact"] else None
                        cells.append(f"{100 * c['common']['rej05']:.1f}/{c['common']['lambda_q95']:.2f}"
                                     f" — {100 * c['score']['rej05']:.1f}/{c['score']['lambda_q95']:.2f}"
                                     f" — {'–' if e is None else f'{100 * e:.1f}'} ({c['mfc_median']:.2f})")
                    w(f"| {k} | {S} | " + " | ".join(cells) + " |")
        w("\n**Real data** (1000 Genomes founders, cross-chromosome tuples: an exact null within "
          "each population):\n")
        w("| design | k | testable | mfc | g2c rej / λ_q95 | score rej / λ_q95 | exact rej |")
        w("|---|---|---|---|---|---|---|")
        for r in q["real"]:
            w(f"| {r['design']} | {r['k']} | {r['n_testable']:,} | {r['mfc_median']:.2f} | "
              f"{_pct(r['common']['rej05'])} / {r['common']['lambda_q95']:.2f} | "
              f"{_pct(r['score']['rej05'])} / {r['score']['lambda_q95']:.2f} | "
              f"{_pct(r['exact']['rej05']) if r['exact'] else '–'} |")
        w("\n**Warning rules over grid cells** ('bad' = g2c rejection > 6 % or λ_q95 > 1.1):\n")
        w("| predictor | cells | bad | zero-miss threshold (false alarm) | balanced threshold | FA | miss |")
        w("|---|---|---|---|---|---|---|")
        for r in q["rules"]:
            w(f"| {r['predictor']} | {r['n_cells']} | {r['n_bad']} | "
              f"{_f(r['zero_miss_threshold'])} ({_pct(r['zero_miss_false_alarm'])}) | "
              f"{_f(r['balanced_threshold'])} | {_pct(r['balanced_false_alarm'])} | "
              f"{_pct(r['balanced_miss'])} |")
        nb = sum(c["score_bad"] for c in q["cells"])
        w(f"\nCells where the conditional score itself is 'bad' by the same rule: {nb} of "
          f"{len(q['cells'])}.\n")
        w("**Candidate-level calibration by predictor bin** (all cells and real arms pooled; "
          "rejection at nominal 5 %):\n")
        w("| predictor | k | bin | n | g2c | score | exact |")
        w("|---|---|---|---|---|---|---|")
        for b in q["bins"]:
            w(f"| {b['predictor']} | {b['k']} | [{b['lo']}, {b['hi'] if b['hi'] is not None else '∞'}) | "
              f"{b['n']:,} | {_pct(b['rej05_common'])} | {_pct(b['rej05_score'])} | "
              f"{_pct(b['rej05_exact'])} |")
        w("\n**Power and ranking in sparse cells** (α = 0.01 per test; nominal and size-adjusted "
          "to each statistic's own null 1 % quantile; common effect at 1–3x the detection "
          "strength; one-stratum = strongest feasible shift in the largest stratum):\n")
        w("| k | S | M_s | null size g2c / score / exact | common x1 (adj) | common x2 (adj) | common x2 (nominal) | one stratum (adj) | Spearman vs exact g2c / score | top-50 overlap g2c / score | s per candidate score (py) / exact (C++) |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in q["power"]:
            sn = r["size_null"]
            c1, c2 = r["curves"]["common"][0], r["curves"]["common"][2]
            o = r["curves"]["one_stratum"][0]
            rk = r.get("ranking_vs_exact", {})

            def tri(d, suf):
                return " / ".join(_f(d.get(kk + suf)) for kk in ("lpc", "lps", "lpe"))
            w(f"| {r['k']} | {r['S']} | {r['Ms']} | "
              + " / ".join(_f(sn.get(kk, {}).get("nominal"), 3) for kk in ("lpc", "lps", "lpe"))
              + f" | {tri(c1, '_size_adj')} | {tri(c2, '_size_adj')} | {tri(c2, '_nominal')} | "
              f"{tri(o, '_size_adj')} | {_f(rk.get('lpc', {}).get('spearman'), 3)} / "
              f"{_f(rk.get('lps', {}).get('spearman'), 3)} | "
              f"{_f(rk.get('lpc', {}).get('top50_overlap'))} / {_f(rk.get('lps', {}).get('top50_overlap'))} | "
              f"{r['t_score_per_candidate_s'] * 1e6:.0f} µs / "
              + ("–" if r["t_exact_per_candidate_s"] is None else
                 f"{r['t_exact_per_candidate_s'] * 1e6:.0f} µs") + " |")
        w("")
    if "q4" in out:
        q = out["q4"]
        w("## Q4 — Cost of the exact stratified p\n")
        cm = q["cost_model"]
        w("Engine path used by annotation: `hgsse::exact_log10_p_stratified` (src/core/strata.cpp), "
          "called per hit from `annotate_strata` / `annotate_strata_cc` (src/bindings/module.cpp) "
          "inside an OpenMP loop over hits; `reference.exact_log10_p_stratified` is the Python "
          "oracle. It enumerates every informative stratum's full support (lgamma per cell) and "
          "convolves in log space pair by pair (one exp per pair term). Tables: S equal strata, "
          "k independent sites at frequency 0.5 (balanced) or 0.05 (rare), multinomial cell "
          f"counts. Cost model fitted on the measured cells: {cm['s_per_pair_term'] * 1e9:.2f} ns "
          f"per pair term + {cm['s_per_lgamma_term'] * 1e9:.2f} ns per lgamma term. Cells whose "
          "predicted time exceeded the cap were not run ('model').\n")
        w("| k | M | S | alleles | total support | pair terms | measured | model |")
        w("|---|---|---|---|---|---|---|---|")
        for r in sorted(q["rows"], key=lambda r: (r["alleles"], r["k"], r["S"], r["M"])):
            ms = r.get("measured_s")
            w(f"| {r['k']} | {r['M']:,} | {r['S']} | {r['alleles']} | {r['support_total']:,.0f} | "
              f"{r['pair_terms']:.2e} | {'–' if ms is None else f'{ms * 1e3:.2f} ms'} | "
              f"{r['model_s']:.3g} s |")
        w("\nScaling exponents in M (measured cells, fixed k, S, alleles): " + "; ".join(
            f"k={e['k']} S={e['S']} {e['alleles']}: {e['exponent_M']:.2f}" for e in q["exponents"])
          + ".\n")
        w("Python oracle: " + "; ".join(f"k={r['k']} M={r['M']:,} S={r['S']}: {r['seconds']:.2f} s"
                                       for r in q["python_reference"]) + ".\n")
        w("Memory: " + "; ".join(
            f"k={m['k']} M={m['M']:,} S={m['S']}: maxrss +{m['maxrss_delta_kb']} kB, model "
            f"{m['model_bytes'] / 1024:.0f} kB" for m in q["memory"]) + ".\n")
        v = q["remedy_validation"]
        w(f"**Remedy prototype** (exponentially tilted, truncated convolution; same two-sided "
          f"rule): against the engine on {v['n']} tables (null and planted, log10 p down to "
          f"{v['min_log10_p']:.1f}) max |Δ log10 p| = {v['max_err_tilted']:.1e} (median "
          f"{v['median_err_tilted']:.1e}). Normal approximation (the conditional score): median "
          f"{v['median_err_score']:.3f}, 90th percentile {v['p90_err_score']:.2f}, max "
          f"{v['max_err_score']:.1f} decades.\n")
        w("| exact log10 p | n | tilted max err | score median err | score max err |")
        w("|---|---|---|---|---|")
        for b in v["by_p"]:
            w(f"| {b['range']} | {b['n']} | {_f(b['max_err_tilted'] and float(b['max_err_tilted']), 12) if b['max_err_tilted'] is not None else '–'} | "
              f"{_f(b['median_err_score'], 3)} | {_f(b['max_err_score'])} |")
        w("\n| k | M | S | alleles | planted | log10 p | prototype (Python) | engine |")
        w("|---|---|---|---|---|---|---|---|")
        for r in q["remedy_timing"]:
            eng = (f"{r['engine_measured_s']:.3g} s" if r["engine_measured_s"] is not None
                   else f"{r['engine_model_s']:.3g} s (model)")
            w(f"| {r['k']} | {r['M']:,} | {r['S']} | {r['alleles']} | {r['planted']} | "
              f"{r['log10_p']:.2f} | {r['prototype_python_s'] * 1e3:.1f} ms | {eng} |")
        w("")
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
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="q1,q2,q3,q4")
    ap.add_argument("--md-only", action="store_true")
    ap.add_argument("--refit-q4", action="store_true",
                    help="refit the Q4 cost model and exponents on the stored measurements")
    args = ap.parse_args(argv)
    stem = os.path.join(RESULTS, "audit_stats" + (".quick" if args.quick else ""))
    os.makedirs(RESULTS, exist_ok=True)
    only = [x.strip() for x in args.only.split(",") if x.strip()]
    out = {}
    if os.path.exists(stem + ".json") and (args.md_only or args.refit_q4
                                     or set(only) != {"q1", "q2", "q3", "q4"}):
        with open(stem + ".json") as f:
            out = json.load(f)
    if args.refit_q4 and "q4" in out:
        q = out["q4"]
        co, q["exponents"] = q4_fit(q["rows"], _lgamma_term_seconds())
        q["cost_model"] = dict(s_per_pair_term=co[0], s_per_lgamma_term=co[1])
        for r in q.get("remedy_timing", []):
            m = [x for x in q["rows"] if all(x[c] == r[c] for c in ("k", "M", "S", "alleles"))]
            if m:
                r["engine_model_s"] = m[0]["model_s"]
        with open(stem + ".json", "w") as f:
            json.dump(_jsonable(out), f, indent=1)
        args.md_only = True
    if args.md_only:
        write_md(out, stem + ".md")
        return

    def log(m):
        print(m, flush=True)
    T0 = time.time()
    out["self_check"] = self_check(log, args.quick)
    fns = dict(q1=q1, q2=q2, q3=q3, q4=q4)
    secs = out.get("meta", {}).get("seconds_by_question", {})
    for q in only:
        t0 = time.time()
        log(f"== {q} ==")
        out[q] = fns[q](args, log)
        secs[q] = round(time.time() - t0, 1)
        log(f"== {q} done in {secs[q]} s ==")
    git = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    out["meta"] = dict(quick=args.quick, date=time.strftime("%Y-%m-%d"), git=git,
                       seconds=float(sum(secs.values())), seconds_by_question=secs,
                       threads=NT, argv=sys.argv[1:], hgsse=getattr(hgsse, "__version__", None))
    out = _jsonable(out)
    with open(stem + ".json", "w") as f:
        json.dump(out, f, indent=1)
    write_md(out, stem + ".md")
    log(f"wrote {stem}.json / .md in {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
