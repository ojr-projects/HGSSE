#!/usr/bin/env python
"""Twins unification investigation: are the order-specific twin rules symptoms of one cause?

Run from the repository root (CPU; at most --workers processes, one native thread each):

    .venv/bin/python validation/twins_unify.py                # full -> results/twins_unify.{json,md}
    .venv/bin/python validation/twins_unify.py --quick        # results/twins_unify.quick.*
    .venv/bin/python validation/twins_unify.py --md-only      # re-render the .md from the .json

Nothing in the library changes: every quantity below is computed here from the tables of the
targets and of the twins that `twin_background` returns (`twin_columns`), or from twins this
script selects itself (prototype). No library default, hook or option is used beyond the
public keywords.

Hypotheses (try to falsify; plan §21, "Twins unification investigation")
------------------------------------------------------------------------
H1 (supply).  Twins are a one-parameter family (block shifts), so the candidates do not grow
    with k, while k per-column constraints each passing with probability q leave about q^k.
    Measured: for random pre-specified targets, joint shifts in the default base range
    (span + 1 .. max(200, 2 span)), the share of shifts whose k columns are all valid and
    MAF-matched, against prod_j q_j (independence) and mean(q)^k.
H2 (one nuisance scalar).  The dependence of the null g2 on the margins goes through one
    tuple-level sparseness scalar. Candidates: n_eff = 1 / V, V = sum_c 1 / m_c (m = fitted
    table under no k-way interaction; V is the Wald variance of the interaction term), the
    smallest fitted cell, the sd of the exact conditional null. Measured: binned curves of mean
    g2 and P(g2 > 3.84) against each scalar for k = 2, 3, 4 on null tuples (do they collapse?),
    and, per target-twin pair, whether the signed twin-minus-target difference in log n_eff
    predicts "twin g2 > target g2" with one slope across k, better than the signed MAF
    difference.
H3 (pivot instead of match).  Given all (k-1)-way margins a 2^k table is fixed up to an
    integer u times the parity pattern; P(u) is proportional to 1 / prod_c (c - u s_c)!
    (reference.exact_log10_p). The two-sided exact mid-p (probability ordering) has mean 1/2
    under that conditional null whatever the margins; the randomised version is exactly
    uniform. Ranking targets among their twins on -log(mid-p) instead of g2 should remove the
    part of the twins' MAF sensitivity that comes from the sparseness / discreteness of the
    per-tuple null (source a), and keep the part that comes from sample-side dependence
    (structure, phylogeny, relatedness: source b). Measured on the same twins: z_rank on g2
    and on the pivots, for the current defaults and for one tight / loosened pair used at
    every k: shift-only levels x2..x16 against the same followed by MAF tolerance x2, x4 (the
    k = 3 "auto" ladder; at k = 3 that is the default, at k = 4 shift-only is the default);
    k = 4 also with widen=True (M7.10). Designs with only (a): synthetic chains and i.i.d. data, cross-
    chromosome tuples in one ancestry, within-site permutations. With (b): phylogeny nulls,
    chrMT permuted within super-population, pooled 1000 Genomes founders (ungated).
H4 (one rule).  Prototype, here only: rank on the mid-p pivot; candidates = every shift
    1 <= |s| <= max(200, 2 span) (capped at L - 1; per block for independent blocks, at most
    PROTO_MAX_CAND random combinations) whose columns are valid, whose loci avoid the target's
    own loci (and all target loci when the targets cover < 10 % of the valid loci, as
    exclude_targets="auto") and whose table is identifiable; the n_twins candidates nearest to
    the target in log n_eff are the twins. No MAF tolerance, no widening, no order-specific
    branch. The scalar (log n_eff) and the rule were fixed before any run. Two further
    variants are read from the library arms without new code: the library's search with
    shift-only levels at every k, and with the tolerance ladder at every k, both ranked on the
    mid-p pivot (one rule each, no order-specific branch).

Amendment after the pilot (20-set --quick run, before the full run): the mid-p is not a pivot
for ranking when the tables are very sparse. On the 1000 Genomes EUR k = 4 cross design it
gave z_rank -0.46 with the default twins and +0.89 with the prototype's twins, while the
randomised p gave -0.02 and +0.01 on the same twins (and |(0 - E u) / sd u| +0.79 / -1.56):
comparing two discrete mid-p values with different lattices is not fair. The primary pivot was
therefore changed, before the full run, to the "fuzzy" rank: the target's rank among its twins
averaged over the randomisation of the exact p (sum over twins of P(U_t < U_w), U = p_less +
V p_eq, V ~ U(0, 1); computed in closed form, deterministic). Under the per-tuple conditional
null its expectation is exactly n / 2 for any tables; its variance is at most that of the
ordinary rank, so z_rank on it is conservative in spread. Mid-p, randomised and standardised
pivots stay in the output. Everything said below about "the pivot" refers to the fuzzy rank.

Gates (fixed before the runs)
-----------------------------
Calibration, per gated null design and k, as validation/twins.py / twins_k3_exception.py: z_rank
mean within +-0.15 and the number of sets with p_rank < 0.05 inside the exact binomial 95 %
range. Twins: mean found and share of targets with none. Power: the planted-XOR designs of
validation/repro/repro_twins_nearest.py gate 4 (same eps, targets, seeds); M10 gate 4: power not
more than 10 % (relative) below the current defaults.
H3 is supported if, on the (a)-only designs, every loosening shift of z_rank that is beyond
2 SE on g2 is within 2 SE of zero on the mid-p pivot and at most half its size, and the EUR
k = 4 default offset on the pivot is within +-0.05 (the M7.12 gate). H4 is supported if the
prototype passes the calibration gate on every gated design where the defaults pass, finds no
fewer than (defaults - 0.5) twins per target on every gated design, leaves no larger share of
targets without twins, and meets the power gate at k = 2, 3, 4.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")   # native calls with n_threads=0 use one thread

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
from scipy import special, stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "repro"))

import hgsse  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402
from hgsse import synth  # noqa: E402
from hgsse.complete_case import annotate_columns  # noqa: E402

RESULTS = os.path.join(HERE, "results")
SEED = 20261220
N_TWINS = 8
MAF_TOL = 0.1
SHIFT_ONLY = ((2.0, 1.0), (4.0, 1.0), (8.0, 1.0), (16.0, 1.0))
LADDER = SHIFT_ONLY + ((16.0, 2.0), (16.0, 4.0))      # the k = 3 "auto" levels, at every k
# Library arms per k. "shift" = shift-only levels x2..x16 for every target short of twins;
# "ladder" = the same followed by MAF tolerance x2, x4 (the k = 3 exception's levels). At k = 3
# the defaults are the ladder, at k = 4 the defaults are shift-only; k = 4 also runs widen=True
# (the M7.10 levels behind the +0.27 EUR bias).
ARMS = {2: (("defaults", None), ("shift", SHIFT_ONLY), ("ladder", LADDER)),
        3: (("shift", SHIFT_ONLY), ("defaults", None)),
        4: (("defaults", None), ("ladder", LADDER), ("widen_true", True))}
# (tight = shift-only, loose = ladder) at every k: the uniform loosening of H3
LOOSE_OF = {2: ("shift", "ladder"), 3: ("shift", "defaults"), 4: ("defaults", "ladder")}
PROTO_MAX_CAND = 400
PAIR_SETS = 60          # sets per design whose target-twin pairs are kept for H2b
H1_SETS = 10            # sets per design measured for H1
PIVOTS = ("g2", "mid", "rand", "std")
ALLP = PIVOTS + ("fuzzy",)   # fuzzy: primary (see the amendment in the docstring)

D = {}                  # data shared with the workers by fork
Q1T = {}                # pre-drawn target sets of the twins.py Q1 designs


def log(msg):
    print(msg, flush=True)


def rng_for(*parts):
    return np.random.default_rng([SEED] + [zlib.crc32(str(p).encode()) for p in parts])


# =======================================================================================
# Exact conditional null of the k-way term (given all (k-1)-way margins)
# =======================================================================================
_SIGN = {}


def sign_vector(k):
    if k not in _SIGN:
        pc = np.array([bin(x).count("1") for x in range(1 << k)])
        _SIGN[k] = np.where((k - pc) % 2 == 0, 1, -1).astype(np.int64)
    return _SIGN[k]


def fitted_scalars(tables, delta):
    """Per table: n_eff = 1 / sum(1 / m_c) and the smallest fitted cell, m = c - delta s (the
    no-k-way fit; delta from the native g2). NaN for unidentifiable tables."""
    C = np.asarray(tables, np.float64)
    k = int(round(math.log2(C.shape[1])))
    s = sign_vector(k).astype(np.float64)
    m = C - np.asarray(delta, np.float64)[:, None] * s[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        V = np.where((m > 0).all(axis=1), (1.0 / np.where(m > 0, m, np.nan)).sum(axis=1), np.nan)
        neff = 1.0 / V
    return neff, np.where(np.isfinite(neff), m.min(axis=1), np.nan)


def pivots(tables, delta, rng, width_sd=14.0, chunk_elems=3_000_000):
    """Exact conditional null of each table's k-way term: u in [lo, hi], P(u) proportional to
    1 / prod_c (c_c - u s_c)!; the observed table is u = 0. Returns dict of arrays:
    log_mid (log of the two-sided mid-p, probability ordering), log_rand (randomised p,
    exactly uniform under the conditional null), zstd ((0 - E u) / sd u), sd_u, support.
    The sum runs over u within width_sd conditional sds of the mode (delta); outside that
    window the mass is below 1e-40 (checked against the full support in self_test)."""
    C = np.ascontiguousarray(tables, np.int64)
    n, nc = C.shape
    k = int(round(math.log2(nc)))
    s = sign_vector(k)
    hi = C[:, s > 0].min(axis=1)
    lo = -C[:, s < 0].min(axis=1)
    d = np.asarray(delta, np.float64)
    m = C - d[:, None] * s[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        V = (1.0 / np.where(m > 0, m, np.nan)).sum(axis=1)
    sd0 = np.where(np.isfinite(V) & (V > 0), 1.0 / np.sqrt(V), 1.0)
    half = np.ceil(width_sd * sd0 + 6.0).astype(np.int64)
    wlo = np.maximum(lo, np.floor(d).astype(np.int64) - half)
    whi = np.minimum(hi, np.ceil(d).astype(np.int64) + half)
    wlo = np.minimum(wlo, whi)
    width = whi - wlo + 1
    logp0 = -special.gammaln(C + 1.0).sum(axis=1)
    out = {x: np.full(n, np.nan) for x in ("log_mid", "log_rand", "zstd", "sd_u", "p_less",
                                           "p_eq")}
    out["support"] = (hi - lo + 1).astype(np.int64)
    v = rng.random(n)
    order = np.argsort(width, kind="stable")
    ws = width[order]
    i = 0
    while i < n:
        step = max(1, chunk_elems // max(1, int(ws[i]) * nc))
        while step > 1 and step * int(ws[min(n - 1, i + step - 1)]) * nc > chunk_elems:
            step = max(1, chunk_elems // max(1, int(ws[min(n - 1, i + step - 1)]) * nc))
        idx = order[i:i + step]
        wmax = int(width[idx].max())
        u = wlo[idx, None] + np.arange(wmax)[None, :]
        ok = u <= whi[idx, None]
        cells = C[idx, None, :] - u[:, :, None] * s[None, None, :]
        cells = np.where(ok[:, :, None], cells, 0)
        lp = -special.gammaln(cells + 1.0).sum(axis=2)
        lp = np.where(ok, lp, -np.inf)
        lz = special.logsumexp(lp, axis=1)
        l0 = logp0[idx]
        eps = 1e-9 * np.maximum(1.0, np.abs(l0))
        less = lp < (l0 - eps)[:, None]
        eq = np.abs(lp - l0[:, None]) <= eps[:, None]
        inwin = (wlo[idx] <= 0) & (0 <= whi[idx])
        l_less = special.logsumexp(np.where(less, lp, -np.inf), axis=1)
        l_eq = special.logsumexp(np.where(eq, lp, -np.inf), axis=1)
        l_eq = np.where(inwin, l_eq, np.logaddexp(l_eq, l0))   # u = 0 outside the window
        out["log_mid"][idx] = np.logaddexp(l_less, l_eq + math.log(0.5)) - lz
        out["log_rand"][idx] = np.logaddexp(l_less, l_eq + np.log(np.maximum(v[idx], 1e-300))) - lz
        out["p_less"][idx] = np.exp(l_less - lz)
        out["p_eq"][idx] = np.exp(l_eq - lz)
        P = np.exp(lp - lz[:, None])
        Eu = (P * u).sum(axis=1)
        Vu = np.maximum((P * (u - Eu[:, None]) ** 2).sum(axis=1), 0.0)
        out["sd_u"][idx] = np.sqrt(Vu)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["zstd"][idx] = np.where(Vu > 0, -Eu / np.sqrt(Vu), 0.0)
        i += idx.size
    out["log_mid"] = np.minimum(out["log_mid"], 0.0)
    out["log_rand"] = np.minimum(out["log_rand"], 0.0)
    return out


def self_test():
    """Pivot code against hgsse.reference.exact_log10_p (full support) on random tables."""
    from hgsse import reference as ref
    rng = np.random.default_rng(1)
    worst = 0.0
    mids = []
    for k in (2, 3, 4):
        for _ in range(150):
            M = int(rng.choice([30, 200, 1500]))
            f = rng.uniform(0.01, 0.5, k)
            X = (rng.random((M, k)) < f).astype(np.uint8)
            t = ref.cell_table(X, list(range(k)))
            r = ref.g2(t)
            if r.unidentifiable:
                continue
            pv = pivots(t[None, :], np.array([r.delta]), rng)
            # full-support two-sided p (probability ordering, <=) from the mid-p pieces
            c = np.asarray(t, np.int64)
            s = sign_vector(k)
            u = np.arange(-c[s < 0].min(), c[s > 0].min() + 1)
            lp = -special.gammaln(c[None, :] - u[:, None] * s[None, :] + 1.0).sum(axis=1)
            lz = special.logsumexp(lp)
            l0 = lp[u == 0][0]
            eps = 1e-9 * max(1.0, abs(l0))
            lmid = np.logaddexp(special.logsumexp(np.where(lp < l0 - eps, lp, -np.inf)),
                                special.logsumexp(np.where(np.abs(lp - l0) <= eps, lp, -np.inf))
                                + math.log(0.5)) - lz
            worst = max(worst, abs(lmid - pv["log_mid"][0]))
            lfull = ref.exact_log10_p(t) * math.log(10)
            mids.append((lmid, lfull))
    m = np.array(mids)
    return dict(max_abs_diff_log_mid_window_vs_full=float(worst),
                mid_le_full_share=float(np.mean(m[:, 0] <= m[:, 1] + 1e-9)), n=len(mids))


# =======================================================================================
# Scoring helpers
# =======================================================================================
def score(ds, cols):
    """tables, g2, delta, unidentifiable for an (n, k) column array (one native thread)."""
    cols = np.ascontiguousarray(cols, np.int64)
    if cols.shape[0] == 0:
        k = cols.shape[1]
        return dict(table=np.zeros((0, 1 << k), np.int64), g2=np.zeros(0), delta=np.zeros(0),
                    unidentifiable=np.zeros(0, bool))
    a = annotate_columns(ds, cols, exact=False, n_threads=1)
    return dict(table=np.asarray(a["table"]), g2=np.asarray(a["g2"], np.float64),
                delta=np.asarray(a["delta"], np.float64),
                unidentifiable=np.asarray(a["unidentifiable"]) != 0)


def z_rank(t, W):
    """z_rank of the library (_twin_aggregate) for target scores t (n,) and twin scores W
    (n, m) with NaN where no twin; rows without twins are skipped."""
    nf = np.isfinite(W).sum(axis=1).astype(np.float64)
    use = nf > 0
    if not use.any():
        return float("nan")
    t, W, nf = t[use], W[use], nf[use]
    with np.errstate(invalid="ignore"):
        r = (W < t[:, None]).sum(axis=1) + 0.5 * (W == t[:, None]).sum(axis=1)
    vr = float((nf * (nf + 2.0) / 12.0).sum())
    return float((r.sum() - nf.sum() / 2.0) / math.sqrt(vr)) if vr > 0 else float("nan")


def _p_below(ax, lx, ay, ly, mx=None, my=None):
    """P(X < Y) for independent X ~ U(ax, ax + lx), Y ~ U(ay, ay + ly) (lx, ly >= 0; point
    masses when 0, ties counted 1/2). Intervals are rescaled by the larger length; an interval
    below 1e-12 of the other is a point. mx, my (optional): log mid-p, used where both upper
    ends are below 1e-250 (dense tables, where p underflows and discreteness does not matter)."""
    ax, lx, ay, ly = np.broadcast_arrays(*(np.asarray(v, np.float64) for v in (ax, lx, ay, ly)))
    out = np.empty(ax.shape)
    sc = np.maximum(np.maximum(lx, ly), 1e-300)
    a, L_, c, M_ = ax / sc, lx / sc, ay / sc, ly / sc
    px, py = L_ < 1e-12, M_ < 1e-12
    both0 = px & py
    out[both0] = (ax[both0] < ay[both0]) + 0.5 * (ax[both0] == ay[both0])
    x0 = px & ~py                                  # X a point: P(Y > x)
    out[x0] = np.clip((c[x0] + M_[x0] - a[x0]) / M_[x0], 0.0, 1.0)
    y0 = py & ~px                                  # Y a point: P(X < y)
    out[y0] = np.clip((c[y0] - a[y0]) / L_[y0], 0.0, 1.0)
    g = ~(px | py)
    a, L_, c, M_ = a[g], L_[g], c[g], M_[g]

    def H(y):    # integral of clip(y - a, 0, L) dy
        t = y - a
        return np.where(t <= 0, 0.0, np.where(t <= L_, 0.5 * t * t, 0.5 * L_ * L_ + L_ * (t - L_)))
    out[g] = np.clip((H(c + M_) - H(c)) / (L_ * M_), 0.0, 1.0)
    if mx is not None:
        mx, my = np.broadcast_arrays(np.asarray(mx, np.float64), np.asarray(my, np.float64))
        deep = (ax + lx < 1e-250) & (ay + ly < 1e-250)
        out[deep] = (mx[deep] < my[deep]) + 0.5 * (mx[deep] == my[deep])
    return out


def z_rank_fuzzy(tl, te, Wl, We, tm=None, Wm=None):
    """z_rank on the randomised exact p-value, averaged over the randomisation: the target's
    rank among its twins is sum_w P(U_t < U_w), U = p_less + V p_eq, V ~ U(0, 1). Under the
    per-tuple conditional null its mean is exactly n/2 whatever the tables' discreteness; its
    variance is at most n (n + 2) / 12 (used, so z is conservative in spread). tm / Wm: log
    mid-p of target / twins for the underflow fallback of _p_below."""
    has = np.isfinite(Wl)
    nf = has.sum(axis=1).astype(np.float64)
    use = nf > 0
    if not use.any():
        return float("nan")
    P = np.where(has, _p_below(tl[:, None], te[:, None], np.where(has, Wl, 0.0),
                               np.where(has, We, 0.0),
                               None if tm is None else tm[:, None],
                               None if Wm is None else np.where(has, Wm, 0.0)), 0.0)
    r = P[use].sum(axis=1)
    nf = nf[use]
    vr = float((nf * (nf + 2.0) / 12.0).sum())
    return float((r.sum() - nf.sum() / 2.0) / math.sqrt(vr)) if vr > 0 else float("nan")


def tuple_stats(ds, cols, rng):
    """Per tuple: g2, pivots, log n_eff, unidentifiable (cols (n, k), all >= 0)."""
    a = score(ds, cols)
    unid = a["unidentifiable"]
    neff, mmin = fitted_scalars(a["table"], a["delta"])
    out = dict(g2=a["g2"], unid=unid, lneff=np.log(neff), lmmin=np.log(np.maximum(mmin, 1e-12)))
    pv = dict(log_mid=np.zeros(len(unid)), log_rand=np.zeros(len(unid)),
              zstd=np.zeros(len(unid)), sd_u=np.zeros(len(unid)), p_less=np.zeros(len(unid)),
              p_eq=np.ones(len(unid)))
    ok = ~unid
    if ok.any():
        p = pivots(a["table"][ok], a["delta"][ok], rng)
        for key in pv:
            pv[key][ok] = p[key]
    out.update(mid=-pv["log_mid"], rand=-pv["log_rand"], std=np.abs(pv["zstd"]),
               lsd=np.log(np.maximum(pv["sd_u"], 1e-12)), pl=pv["p_less"], pe=pv["p_eq"],
               lm=pv["log_mid"])
    return out


def maf_of(ds):
    f = np.asarray(ds.col_freq, np.float64)
    return np.minimum(f, 1.0 - f)


# =======================================================================================
# Prototype twin selection (H4): one shift range, nearest in log n_eff, no MAF tolerance
# =======================================================================================
def _units(k, blocks, block_shift):
    if block_shift == "joint" or blocks is None or len(blocks) <= 1:
        return [np.arange(k)]
    out, a = [], 0
    for b in blocks:
        out.append(np.arange(a, a + b))
        a += b
    return out


def proto_candidates(ds, T, blocks, block_shift, seed):
    """Per target: (n_cand, k) candidate twin columns (see module docstring, H4)."""
    L, c = int(ds.L), int(ds.c)
    valid = np.asarray(ds.col_valid) != 0
    loci, ch = T // c, T % c
    n, k = T.shape
    n_valid_loci = int(valid.reshape(L, c).any(axis=1).sum())
    excl = np.unique(loci).size / max(n_valid_loci, 1) < 0.10
    tmask = np.zeros(L, bool)
    if excl:
        tmask[loci.ravel()] = True
    units = _units(k, blocks, block_shift)
    out = []
    for i in range(n):
        rng = np.random.default_rng([seed, i, 77])
        per = []
        for J in units:
            lj = loci[i, J]
            span = int(lj.max() - lj.min())
            R = min(max(200, 2 * span), L - 1)
            sh = np.concatenate([np.arange(-R, 0), np.arange(1, R + 1)])
            nl = lj[None, :] + sh[:, None]
            ok = ((nl >= 0) & (nl < L)).all(axis=1)
            nl, sh = nl[ok], sh[ok]
            cc = nl * c + ch[i, J][None, :]
            ok = valid[cc].all(axis=1) & ~np.isin(nl, loci[i]).any(axis=1) & ~tmask[nl].any(axis=1)
            per.append(cc[ok])
        if any(p.shape[0] == 0 for p in per):
            out.append(np.zeros((0, k), np.int64))
            continue
        if len(per) == 1:
            cand = per[0]
            if cand.shape[0] > PROTO_MAX_CAND:
                cand = cand[np.sort(rng.choice(cand.shape[0], PROTO_MAX_CAND, replace=False))]
        else:
            tot = int(np.prod([p.shape[0] for p in per], dtype=np.float64))
            m = min(PROTO_MAX_CAND, tot)
            if tot <= PROTO_MAX_CAND:
                grids = np.meshgrid(*[np.arange(p.shape[0]) for p in per], indexing="ij")
                ix = [g.ravel() for g in grids]
            else:
                lin = np.sort(rng.choice(tot, size=m, replace=False))
                ix = list(np.unravel_index(lin, [p.shape[0] for p in per]))
            cand = np.concatenate([p[j] for p, j in zip(per, ix)], axis=1)
            ok = np.array([np.unique(r // c).size == k for r in cand]) if cand.size else \
                np.zeros(0, bool)
            cand = cand[ok]
        out.append(np.ascontiguousarray(cand, np.int64))
    return out


def proto_select(ds, T, tstat, blocks, block_shift, seed, rng):
    """(twin columns (n, N_TWINS, k) with -1 where none, |shift| per twin, candidate counts)."""
    n, k = T.shape
    cands = proto_candidates(ds, T, blocks, block_shift, seed)
    nc = np.array([c_.shape[0] for c_ in cands])
    allc = np.concatenate([c_ for c_ in cands if c_.shape[0]] or [np.zeros((0, k), np.int64)])
    a = score(ds, allc)
    neff, _ = fitted_scalars(a["table"], a["delta"])
    x = np.log(neff)
    tw = np.full((n, N_TWINS, k), -1, np.int64)
    dist = np.full((n, N_TWINS), np.nan)
    n_ident = np.zeros(n, np.int64)
    at = 0
    for i in range(n):
        m = nc[i]
        if m == 0:
            continue
        sl = slice(at, at + m)
        at += m
        ok = ~a["unidentifiable"][sl] & np.isfinite(x[sl])
        n_ident[i] = int(ok.sum())
        if not ok.any() or not np.isfinite(tstat["lneff"][i]):
            continue
        cc = cands[i][ok]
        dx = np.abs(x[sl][ok] - tstat["lneff"][i])
        key = np.random.default_rng([seed, i, 91]).random(dx.size)
        o = np.lexsort((key, dx))[:N_TWINS]
        tw[i, :o.size] = cc[o]
        dist[i, :o.size] = np.abs((cc[o] // ds.c) - (T[i] // ds.c)[None, :]).max(axis=1)
    return tw, dist, nc, n_ident


# =======================================================================================
# Designs
# =======================================================================================
DESIGNS = {}


def _add(name, **kw):
    DESIGNS[name] = kw


# synthetic, only source (a): rows i.i.d., no k-way term in the generating model
# (d_long k = 2: window pairs in LD; target and twins are exchangeable but the tested 2-way
# term is the LD itself, so at k = 2 it is not a per-tuple null; k >= 3 is: a Markov chain has
# no k-way term)
_add("syn_long_rho0.5", src="repro", fn="d_long", kw=dict(rho=0.5), ks=(2, 3, 4), gated=True,
     source="a", label="LD chain L 3,000, rho 0.5, MAF 0.1-0.5 (repro_twins_nearest d_long)")
_add("syn_short_L200_rho0.2", src="repro", fn="d_short",
     kw=dict(L=200, pattern="random", rho=0.2), ks=(2, 3, 4), gated=True, source="a",
     label="short chain L 200, half the columns invalid (d_short)")
_add("syn_span60_L200", src="repro", fn="d_span", kw=dict(L=200), ks=(2, 3, 4), gated=True,
     source="a", label="tuples spanning >= 60 % of L 200 (d_span)")
_add("syn_k4cross", src="repro", fn="d_k4cross", kw={}, ks=(4,), gated=True, source="a",
     label="k = 4 cross 2 + 2, MAF classes 0.03-0.5 (test_twins_k4_calibration)")
_add("syn_rare_iid_L200", src="rare", ks=(2, 3, 4), gated=True, source="a",
     label="i.i.d. sites, MAF log-uniform 0.01-0.5, L 200, half the columns invalid (new)")
# real data, cross-chromosome / permutation nulls: (a) plus whatever structure the ancestry has
_add("g1k_EUR_cross", src="q1", sub="EUR_F", seed0=11, ks=(2, 3, 4), gated=True, source="a",
     label="1000G EUR founders chr21 x chr22 (twins.py Q1 row, same seeds)")
_add("g1k_AFR_cross", src="q1", sub="AFR_F", seed0=11, ks=(4,), gated=True, source="a",
     label="1000G AFR founders chr21 x chr22 (twins.py Q1 row, same seeds)")
_add("g1k_EUR_seg100", src="k3x", key="g1k_EUR_F_seg100", ks=(2, 3, 4), gated=True, source="a",
     label="1000G EUR founders, segments of 100 SNPs (twins_k3_exception)")
_add("coal_EUR_seg100", src="k3x", key="coal_EUR_seg100", ks=(2, 3, 4), gated=True, source="a",
     label="coalescent OOA EUR, segments of 100 SNPs (twins_k3_exception)")
_add("hgdp_shuffled_drop0.3", src="k3x", key="hgdp_shuffled_drop0.3", ks=(2, 3), gated=True,
     source="a", label="HGDP chr21, values permuted within sites (twins_k3_exception)")
# with sample-side dependence (b)
for _f in ("3uyi_3uyi", "4cmq_4zt0"):
    _add(f"msa_null_{_f[:4]}", src="k3x", key=f"msa_null_{_f}", ks=(2, 3, 4), gated=True,
         source="b", label=f"{_f[:4]} AliSim phylogeny null (twins_k3_exception)")
_add("chrmt_perm_compact", src="ext", key="chrmt_perm_superpop_compact", ks=(2, 3, 4),
     gated=True, source="b",
     label="1000G chrMT compact, permuted within super-population (twins_external)")
for _l in ("adk", "fumC"):
    _add(f"mlst_{_l}_null", src="ext", key=f"mlst_{_l}_null", ks=(2, 3), gated=True, source="b",
         label=f"Neisseria MLST {_l}, AliSim GTR+F+I+G4 null (twins_external)", needs_tools=True)
_add("g1k_FOUNDERS_cross", src="q1", sub="FOUNDERS", seed0=31, ks=(2, 3), gated=False,
     source="b", label="1000G all founders, 5 super-populations pooled (twins.py Q1; not a "
                       "homogeneous null, ungated)")


def rare_design(s, k, L=200, M=1000, n=40):
    rng = np.random.default_rng([SEED, 31, k, s])
    f = np.exp(rng.uniform(np.log(0.01), np.log(0.5), L))
    f = np.where(rng.random(L) < 0.5, f, 1 - f)
    X = (rng.random((M, L)) < f[None, :]).astype(np.uint8)
    X[:, rng.choice(L, L // 2, replace=False)] = 0
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.01, compact=False)
    v = np.flatnonzero(np.asarray(ds.col_valid) != 0)
    T = []
    while len(T) < n:
        t = np.sort(rng.choice(v, k, replace=False))
        if not score(ds, t[None, :])["unidentifiable"][0]:
            T.append(t)
    return ds, np.array(T, np.int64), {}


def build(name, k, s):
    """(ds, targets as columns, twin kwargs, library seed)"""
    p = DESIGNS[name]
    if p["src"] == "repro":
        import repro_twins_nearest as rn
        fn = rn.FNS[p["fn"]]
        ds, T, tk = fn(s, **p["kw"]) if p["fn"] == "d_k4cross" else fn(s, k=k, **p["kw"])
        return ds, np.asarray(T, np.int64), dict(tk), s
    if p["src"] == "rare":
        ds, T, tk = rare_design(s, k)
        return ds, T, tk, s
    if p["src"] == "k3x":
        import twins_k3_exception as kx
        ds, T, tk, _ = kx.build(p["key"], k, s)
        return ds, np.asarray(T, np.int64), dict(tk), 1000 * k + s
    if p["src"] == "ext":
        import twins_external as te
        ds, T, _ = te.build(p["key"], k, s)
        return ds, np.asarray(T, np.int64), {}, 1000 * k + s
    if p["src"] == "q1":
        import twins as tw
        ds = D["q1ds"][p["sub"]]
        T = Q1T[(name, k)][s]
        return ds, T, dict(blocks=tw.CROSS_BLOCKS[k], block_shift="independent"), \
            (p["seed0"] + k) * 1000 + s
    raise KeyError(name)


# =======================================================================================
# Data loading (parent, before the fork)
# =======================================================================================
def load(names, n_sets, quick):
    srcs = {DESIGNS[n]["src"] for n in names}
    t0 = time.time()
    if any(DESIGNS[n]["src"] == "k3x" for n in names):
        import twins_k3_exception as kx
        keys = [DESIGNS[n]["key"] for n in names if DESIGNS[n]["src"] == "k3x"]
        kx.load_for(keys, quick)
    if "ext" in srcs:
        import twins_external as te
        te.PHYLO_THREADS = 6
        for n in names:
            p = DESIGNS[n]
            if p["src"] != "ext":
                continue
            data = te.DESIGNS[p["key"]]["data"]
            if data == "chrmt":
                load_chrmt_matrix(te)
            else:
                te.load_data(data)
    if "q1" in srcs:
        import twins as tw
        hd = tw.human_data(5000)
        D["q1ds"] = {}
        for n in names:
            p = DESIGNS[n]
            if p["src"] != "q1":
                continue
            if p["sub"] not in D["q1ds"]:
                X = hd["H"][tw.human_mask(hd, p["sub"])]
                D["q1ds"][p["sub"]] = tw.dset(tw.pad_chr(X, hd["n1"]))
            ds = D["q1ds"][p["sub"]]
            for k in p["ks"]:
                # twins.py q1 / calib: one rng per row, target sets drawn in order
                rng = np.random.default_rng(p["seed0"] + k)
                g = tw.gen_cross(hd["n1"], hd["n2"], k)
                Q1T[(n, k)] = [np.asarray(tw.draw_identifiable(ds, g, 200 if not quick else 200,
                                                               rng), np.int64)
                               for _ in range(n_sets(n, k))]
    log(f"data loaded ({', '.join(sorted(srcs))}) in {time.time() - t0:.1f} s")


class _StopAfterParse(Exception):
    pass


def load_chrmt_matrix(te):
    """twins_external.load_mt up to the parsed matrix (the permutation null needs no tree): the
    loader is run with its tree builder replaced by a stop, after it has written chrmt.npz."""
    if "chrmt" in te.D:
        return
    orig = te.fasttree

    def stop(*a, **k):
        raise _StopAfterParse()
    te.fasttree = stop
    try:
        te.load_mt()
    except _StopAfterParse:
        pass
    finally:
        te.fasttree = orig
    z = np.load(os.path.join(te.CACHE, "chrmt", "chrmt.npz"), allow_pickle=False)
    te.D["chrmt"] = dict(A=z["A"], pos=z["pos"], sp=z["sp"], nulls=[], info=json.loads(str(z["info"])))


def tools_ok():
    import msa_phylo as mp
    return os.access(mp.FASTTREE, os.X_OK) and os.access(mp.IQTREE, os.X_OK)


# =======================================================================================
# One set: library arms, pivots on their twins, prototype, H1 supply, H2 pairs
# =======================================================================================
def lib_twins(ds, T, seed, tk, widen):
    kw = dict(tk)
    if widen is not None:
        kw["widen"] = widen
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cal.twin_background(ds, T, N_TWINS, seed=seed, selected=False, n_permutations=0,
                                   n_threads=1, **kw)


def h1_supply(ds, T, maf):
    """Joint shifts span+1 .. max(200, 2 span) (capped): per target the share of in-sequence
    shifts whose k columns are all valid and within MAF_TOL, and the per-column pass rates."""
    L, c = int(ds.L), int(ds.c)
    valid = np.asarray(ds.col_valid) != 0
    loci, ch = T // c, T % c
    n, k = T.shape
    rec = dict(elig=[], indep=[], qmean=[], valid_all=[], maf_all=[], qv=[], qm=[])
    for i in range(n):
        span = int(loci[i].max() - loci[i].min())
        R = min(max(200, 2 * span), L - 1)
        sh = np.concatenate([np.arange(-R, -span), np.arange(span + 1, R + 1)])
        nl = loci[i][None, :] + sh[:, None]
        ok = ((nl >= 0) & (nl < L)).all(axis=1)
        if not ok.any():
            continue
        cc = nl[ok] * c + ch[i][None, :]
        pv = valid[cc]
        pm = np.abs(maf[cc] - maf[T[i]][None, :]) <= MAF_TOL + 1e-12
        pb = pv & pm
        q = pb.mean(axis=0)
        rec["elig"].append(float(pb.all(axis=1).mean()))
        rec["indep"].append(float(np.prod(q)))
        rec["qmean"].append(float(q.mean()))
        rec["valid_all"].append(float(pv.all(axis=1).mean()))
        rec["maf_all"].append(float(pm.all(axis=1).mean()))
        rec["qv"].append(float(pv.mean()))
        rec["qm"].append(float(pm.mean()))
    return {x: (float(np.mean(v)) if v else float("nan")) for x, v in rec.items()} | dict(
        qmean_pow_k=float(np.mean(rec["qmean"]) ** k) if rec["qmean"] else float("nan"),
        n=len(rec["elig"]))


def run_set(job):
    name, k, s = job
    warnings.simplefilter("ignore")
    t0 = time.time()
    try:
        ds, T, tk, lseed = build(name, k, s)
    except Exception as e:  # noqa: BLE001
        return dict(error=repr(e))
    if T.shape[0] == 0:
        return dict(error="no targets")
    rng = np.random.default_rng([SEED, zlib.crc32(name.encode()), k, s])
    maf = maf_of(ds)
    valid = np.asarray(ds.col_valid) != 0
    out = dict(n_targets=int(T.shape[0]), L=int(ds.L), M=int(ds.M))
    ts = tuple_stats(ds, T, rng)
    t_used = valid[T].all(axis=1) & ~ts["unid"]
    arms = {}
    for arm, widen in ARMS[k]:
        tr = lib_twins(ds, T, lseed, tk, widen)
        arms[arm] = dict(tr=tr, cols=tr.twin_columns)
    tw, dist, ncand, nident = proto_select(ds, T, ts, tk.get("blocks"), tk.get("block_shift",
                                                                              "joint"), lseed, rng)
    arms["proto"] = dict(tr=None, cols=tw, dist=dist, ncand=ncand, nident=nident)
    # score every twin of every arm once
    flat, owner = [], []
    for arm, a in arms.items():
        cc = a["cols"].reshape(-1, k)
        okc = (cc >= 0).all(axis=1)
        flat.append(cc[okc])
        owner.append((arm, okc))
    allc = np.concatenate(flat)
    st = tuple_stats(ds, allc, rng)
    at = 0
    for (arm, okc), fl in zip(owner, flat):
        m = fl.shape[0]
        a = arms[arm]
        a["stat"] = {}
        for key in ("g2", "mid", "rand", "std", "lneff", "unid", "pl", "pe", "lm"):
            v = np.full(okc.shape[0], np.nan)
            v[okc] = st[key][at:at + m]
            a["stat"][key] = v.reshape(T.shape[0], N_TWINS)
        at += m
    for arm, a in arms.items():
        has = (a["cols"] >= 0).all(axis=2)
        nf = has.sum(axis=1)
        used = t_used & (nf > 0)
        # twins per target over the valid, identifiable targets (the ones a test can use);
        # found_all: over all targets (the library's n_found convention)
        nfu = nf[t_used] if t_used.any() else np.zeros(1)
        rec = dict(found=float(nfu.mean()), zero=float((nfu == 0).mean()),
                   short=float((nfu < N_TWINS).mean()), used=int(used.sum()),
                   found_all=float(nf.mean()))
        for pv in PIVOTS:
            W = np.where(has, a["stat"][pv], np.nan)[used]
            rec[f"z_{pv}"] = z_rank(ts[pv][used], W)
        rec["z_fuzzy"] = z_rank_fuzzy(ts["pl"][used], ts["pe"][used],
                                      np.where(has, a["stat"]["pl"], np.nan)[used],
                                      np.where(has, a["stat"]["pe"], np.nan)[used],
                                      ts["lm"][used], np.where(has, a["stat"]["lm"], 0.0)[used])
        if a["tr"] is not None:
            tr = a["tr"]
            rec["z_lib"] = float(tr.aggregate.get("z_rank", float("nan")))
            rec["lib_used_match"] = bool(np.array_equal(tr.used, used))
            g2d = np.abs(np.where(has, a["stat"]["g2"], 0) - np.where(has, tr.twin_g2, 0))
            rec["g2_maxdiff"] = float(g2d.max()) if g2d.size else 0.0
            d = np.abs(maf[np.where(a["cols"] >= 0, a["cols"], 0)] - maf[T][:, None, :])
            outc = ((d > MAF_TOL + 1e-9) & (a["cols"] >= 0)).any(axis=2) & has
            rec["eff"] = float(outc[used].any(axis=1).mean()) if used.any() else 0.0
            rec["n_widen_tol"] = int(tr.params.get("n_widen_tol", 0))
        else:
            dd = a["dist"][has]
            rec["dist_median"] = float(np.median(dd)) if dd.size else float("nan")
            rec["cand_median"] = float(np.median(a["ncand"]))
            rec["ident_median"] = float(np.median(a["nident"]))
            ok = has & used[:, None]
            dx = (a["stat"]["lneff"] - ts["lneff"][:, None])[ok]
            rec["abs_dlneff_median"] = float(np.median(np.abs(dx))) if dx.size else float("nan")
            dm = np.abs(maf[np.where(a["cols"] >= 0, a["cols"], 0)] - maf[T][:, None, :])
            rec["maf_out_share"] = float(((dm > MAF_TOL + 1e-9).any(axis=2))[ok].mean()) \
                if ok.any() else float("nan")
        out[arm] = rec
    # mean |delta log n_eff| of the library twins, for comparison with the prototype
    for arm in ARMS[k]:
        a = arms[arm[0]]
        has = (a["cols"] >= 0).all(axis=2) & t_used[:, None]
        dx = (a["stat"]["lneff"] - ts["lneff"][:, None])[has]
        out[arm[0]]["abs_dlneff_median"] = float(np.median(np.abs(dx))) if dx.size else float("nan")
    # H2b pairs: signed twin - target differences and outcomes (twin above target)
    if s < PAIR_SETS:
        pairs = {}
        for arm in (LOOSE_OF[k][1], "proto"):
            a = arms[arm]
            has = (a["cols"] >= 0).all(axis=2) & t_used[:, None]
            cols = np.where(a["cols"] >= 0, a["cols"], 0)
            dmaf = (maf[cols] - maf[T][:, None, :]).sum(axis=2)
            rec = dict(dlneff=(a["stat"]["lneff"] - ts["lneff"][:, None])[has],
                       dmaf=dmaf[has])
            for pv in ("g2", "mid"):
                tw_, tt = a["stat"][pv], ts[pv][:, None]
                y = (tw_ > tt).astype(np.float64) + 0.5 * (tw_ == tt)
                rec[f"y_{pv}"] = y[has]
            yf = _p_below(np.where(has, a["stat"]["pl"], 0), np.where(has, a["stat"]["pe"], 1),
                          ts["pl"][:, None], ts["pe"][:, None],
                          np.where(has, a["stat"]["lm"], 0), ts["lm"][:, None])
            rec["y_fuzzy"] = yf[has]
            pairs[arm] = {x: v.astype(np.float32) for x, v in rec.items()}
        out["pairs"] = pairs
    if s < H1_SETS:
        out["h1"] = h1_supply(ds, T, maf)
    out["seconds"] = round(time.time() - t0, 2)
    return out


# =======================================================================================
# Power (repro_twins_nearest gate 4 designs)
# =======================================================================================
POWER = {2: (0.03, 60), 3: (0.015, 250), 4: (0.03, 15)}


def power_set(job):
    k, s = job
    warnings.simplefilter("ignore")
    import repro_twins_nearest as rn
    eps, n_t = POWER[k]
    spacing = 40
    L = n_t * spacing + 200
    X, _ = synth.binary_ld(M=1000, L=L, maf=(0.2, 0.5), rho=0.3, seed=40_000 + 100 * k + s)
    rng = np.random.default_rng(s)
    starts = np.arange(100, 100 + n_t * spacing, spacing)
    T = starts[:, None] + np.array(rn.POWER_OFFS[k])[None, :]
    for t in T:
        synth.plant_xor(X, tuple(int(x) for x in t), eps, rng, eps_mode="added",
                        parity="auto", inplace=True, on_infeasible="clip")
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
    T = np.asarray(T, np.int64)
    prng = np.random.default_rng([SEED, 5, k, s])
    ts = tuple_stats(ds, T, prng)
    tr = lib_twins(ds, T, s, {}, None)
    tw, _, _, _ = proto_select(ds, T, ts, None, "joint", s, prng)
    out = dict(z_lib=float(tr.aggregate["z_rank"]))
    valid = np.asarray(ds.col_valid) != 0
    used = valid[T].all(axis=1) & ~ts["unid"]
    for arm, cols in (("defaults", tr.twin_columns), ("proto", tw)):
        has = (cols >= 0).all(axis=2)
        cc = cols.reshape(-1, k)
        okc = (cc >= 0).all(axis=1)
        st = tuple_stats(ds, cc[okc], prng)
        u = used & (has.sum(axis=1) > 0)
        vv = {}
        for pv in ("g2", "mid", "rand", "pl", "pe", "lm"):
            v = np.full(okc.shape[0], np.nan)
            v[okc] = st[pv]
            vv[pv] = np.where(has, v.reshape(T.shape[0], N_TWINS), np.nan)[u]
        for pv in ("g2", "mid", "rand"):
            out[f"{arm}_{pv}"] = z_rank(ts[pv][u], vv[pv])
        out[f"{arm}_fuzzy"] = z_rank_fuzzy(ts["pl"][u], ts["pe"][u], vv["pl"], vv["pe"],
                                           ts["lm"][u], np.nan_to_num(vv["lm"]))
        out[f"{arm}_found"] = float(has.sum(axis=1).mean())
    return out


# =======================================================================================
# H2a: null curves against the candidate scalars
# =======================================================================================
H2_DATA = ("iid_wide", "g1k_EUR_cross", "msa_null_3uyi", "chrmt_perm_compact")


def h2_tuples(job):
    data, k, n, part = job
    warnings.simplefilter("ignore")
    rng = np.random.default_rng([SEED, 41, zlib.crc32(data.encode()), k, part])
    if data == "iid_wide":
        M, L = 1000, 600
        f = np.exp(rng.uniform(np.log(0.005), np.log(0.5), L))
        X = (rng.random((M, L)) < f[None, :]).astype(np.uint8)
        ds = hgsse.Dataset.from_numpy(X, min_maf=0.005, compact=False)
        v = np.flatnonzero(np.asarray(ds.col_valid) != 0)
        T = np.array([np.sort(rng.choice(v, k, replace=False)) for _ in range(n)], np.int64)
    elif data == "g1k_EUR_cross":
        import twins as tw
        hd = D["hd"]
        ds = D["q1ds"]["EUR_F"]
        T = np.asarray(tw.gen_cross(hd["n1"], hd["n2"], k)(rng, n), np.int64)
    else:
        name = data
        ds, _, _, _ = build(name, k, part)
        v = np.flatnonzero(np.asarray(ds.col_valid) != 0)
        T = np.array([np.sort(rng.choice(v, k, replace=False)) for _ in range(n)], np.int64)
    valid = np.asarray(ds.col_valid) != 0
    T = T[valid[T].all(axis=1)]
    st = tuple_stats(ds, T, rng)
    ok = ~st["unid"]
    maf = maf_of(ds)
    m = maf[T]
    emin = float(ds.M) * np.prod(m, axis=1)          # expected all-minor cell (independence)
    return dict(g2=st["g2"][ok], mid=st["mid"][ok], lneff=st["lneff"][ok],
                lmmin=st["lmmin"][ok], lsd=st["lsd"][ok], lminmaf=np.log(m.min(axis=1))[ok],
                lemin=np.log(np.maximum(emin, 1e-12))[ok])


def h2_curves(pool, args):
    n_per = 600 if args.quick else 2500
    parts = 2 if args.quick else 12
    res = {}
    for data in H2_DATA:
        if data not in args.h2_data:
            continue
        per_k = {}
        for k in (2, 3, 4):
            rows = pool.map(h2_tuples, [(data, k, n_per, p) for p in range(parts)])
            per_k[k] = {x: np.concatenate([r[x] for r in rows]) for x in rows[0]}
        res[data] = curves_summary(per_k, min_n=60 if args.quick else 300)
        log(f"[H2a] {data}: " + ", ".join(
            f"{x} gap mean g2 {res[data]['collapse'][x]['gap_mean_g2']:.3f} "
            f"P {res[data]['collapse'][x]['gap_p05']:.3f}" for x in res[data]["collapse"]))
    return res


SCALARS = ("lneff", "lmmin", "lsd", "lemin", "lminmaf")


def curves_summary(per_k, n_bins=12, min_n=300):
    out = dict(n={str(k): int(v["g2"].size) for k, v in per_k.items()}, collapse={}, curves={})
    for x in SCALARS:
        pooled = np.concatenate([per_k[k][x] for k in per_k])
        pooled = pooled[np.isfinite(pooled)]
        edges = np.unique(np.quantile(pooled, np.linspace(0, 1, n_bins + 1)))
        cur = {}
        gaps_m, gaps_p, gaps_mid, wts = [], [], [], []
        for b in range(len(edges) - 1):
            row = {}
            for k, v in per_k.items():
                sel = (v[x] >= edges[b]) & ((v[x] < edges[b + 1]) if b < len(edges) - 2
                                            else (v[x] <= edges[b + 1]))
                if sel.sum() >= min_n:
                    g = v["g2"][sel]
                    row[str(k)] = dict(n=int(sel.sum()), mean_g2=float(g.mean()),
                                       p05=float((g > 3.841458820694124).mean()),
                                       mid_p05=float((v["mid"][sel] > -math.log(0.05)).mean()))
            cur[f"{edges[b]:.3f}..{edges[b + 1]:.3f}"] = row
            if len(row) >= 2:
                mg = [r["mean_g2"] for r in row.values()]
                pp = [r["p05"] for r in row.values()]
                mm = [r["mid_p05"] for r in row.values()]
                gaps_m.append(max(mg) - min(mg))
                gaps_p.append(max(pp) - min(pp))
                gaps_mid.append(max(mm) - min(mm))
                wts.append(sum(r["n"] for r in row.values()))
        w = np.array(wts, float)
        out["curves"][x] = cur
        out["collapse"][x] = dict(
            bins_compared=len(wts),
            gap_mean_g2=float(np.average(gaps_m, weights=w)) if wts else float("nan"),
            gap_p05=float(np.average(gaps_p, weights=w)) if wts else float("nan"),
            gap_mid_p05=float(np.average(gaps_mid, weights=w)) if wts else float("nan"),
            max_gap_mean_g2=float(max(gaps_m)) if wts else float("nan"))
    # overall per k (no binning): what a pivot changes
    out["overall"] = {str(k): dict(mean_g2=float(v["g2"].mean()),
                                   p05=float((v["g2"] > 3.841458820694124).mean()),
                                   mid_p05=float((v["mid"] > -math.log(0.05)).mean()))
                      for k, v in per_k.items()}
    return out


# =======================================================================================
# Summaries
# =======================================================================================
def gate_of(z):
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    n = int(z.size)
    if n < 2:
        return dict(n_sets=n, gate=False)
    rej = int((z > stats.norm.isf(0.05)).sum())
    lo, hi = stats.binom.interval(0.95, n, 0.05)
    m = float(z.mean())
    g = bool(abs(m) <= 0.15 and lo <= rej <= hi)
    return dict(n_sets=n, z_mean=m, z_sd=float(z.std(ddof=1)), z_se=float(z.std(ddof=1) / math.sqrt(n)),
                rej=rej, binom95=[int(lo), int(hi)], gate=g,
                status="within" if g else ("high" if (rej > hi or m > 0.15) else "low"))


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    if d.size < 2:
        return dict(d=float("nan"), se=float("nan"))
    return dict(d=float(d.mean()), se=float(d.std(ddof=1) / math.sqrt(d.size)))


def ols(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 10 or x.std() == 0:
        return dict(n=int(x.size))
    X = np.stack([np.ones_like(x), x], 1)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    s2 = float(r @ r) / (x.size - 2)
    cov = s2 * np.linalg.inv(X.T @ X)
    r2 = 1 - float(r @ r) / float(((y - y.mean()) ** 2).sum())
    return dict(n=int(x.size), slope=float(beta[1]), se=float(math.sqrt(cov[1, 1])),
                r2=float(r2), x_sd=float(x.std()))


def summarise_design(name, k, rows):
    arms = [a for a, _ in ARMS[k]] + ["proto"]
    rec = dict(design=name, k=k, label=DESIGNS[name]["label"], gated=DESIGNS[name]["gated"],
               source=DESIGNS[name]["source"], n_sets=len(rows),
               L=rows[0]["L"] if rows else None, M=rows[0]["M"] if rows else None)
    for arm in arms:
        rr = [r[arm] for r in rows]
        a = dict(found=float(np.mean([r["found"] for r in rr])),
                 found_all=float(np.mean([r["found_all"] for r in rr])),
                 zero=float(np.mean([r["zero"] for r in rr])),
                 short=float(np.mean([r["short"] for r in rr])),
                 used=float(np.mean([r["used"] for r in rr])),
                 abs_dlneff_median=float(np.nanmean([r["abs_dlneff_median"] for r in rr])))
        for pv in ALLP:
            a[pv] = gate_of([r[f"z_{pv}"] for r in rr])
        if "z_lib" in rr[0]:
            a["lib_check_max_abs_dz"] = float(np.nanmax(np.abs(
                np.array([r["z_lib"] for r in rr]) - np.array([r["z_g2"] for r in rr]))))
            a["lib_used_match"] = bool(all(r["lib_used_match"] for r in rr))
            a["g2_maxdiff"] = float(max(r["g2_maxdiff"] for r in rr))
            a["eff"] = float(np.mean([r["eff"] for r in rr]))
            a["at_tol"] = float(np.mean([r["n_widen_tol"] / max(1, r_["n_targets"])
                                         for r, r_ in zip(rr, rows)]))
        else:
            for x in ("dist_median", "cand_median", "ident_median", "maf_out_share"):
                a[x] = float(np.nanmean([r[x] for r in rr]))
        rec[arm] = a
    lo_, hi_ = LOOSE_OF[k]
    rec["loosening"] = dict(tight=lo_, loose=hi_, **{
        pv: paired([r[hi_][f"z_{pv}"] for r in rows], [r[lo_][f"z_{pv}"] for r in rows])
        for pv in ALLP})
    rec["pivot_minus_g2_defaults"] = {pv: paired([r["defaults"][f"z_{pv}"] for r in rows],
                                                 [r["defaults"]["z_g2"] for r in rows])
                                      for pv in ALLP if pv != "g2"}
    # H1
    h1 = [r["h1"] for r in rows if "h1" in r]
    if h1:
        rec["h1"] = {x: float(np.nanmean([h[x] for h in h1])) for x in h1[0] if x != "n"}
    # H2b pairs
    pr = [r["pairs"] for r in rows if "pairs" in r]
    if pr:
        h2 = {}
        for arm in pr[0]:
            cat = {x: np.concatenate([p[arm][x] for p in pr]) for x in pr[0][arm]}
            h2[arm] = dict(n_pairs=int(cat["dmaf"].size), **{
                f"{y}~{x}": ols(cat[x], cat[y]) for y in ("y_g2", "y_mid", "y_fuzzy")
                for x in ("dlneff", "dmaf")})
        rec["h2_pairs"] = h2
    rec["seconds"] = round(float(sum(r["seconds"] for r in rows)), 1)
    return rec


# =======================================================================================
# Driver
# =======================================================================================
def n_sets_for(args):
    def f(name, k):
        if args.quick:
            return args.quick_sets
        if name == "g1k_EUR_cross" and k == 4:
            return args.sets_eur4
        if DESIGNS[name]["src"] == "q1":
            return args.sets_q1
        return args.sets
    return f


QUICK_DESIGNS = ("syn_k4cross", "syn_rare_iid_L200", "g1k_EUR_cross", "msa_null_3uyi")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--md-only", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sets", type=int, default=200)
    ap.add_argument("--sets-q1", type=int, default=200)
    ap.add_argument("--sets-eur4", type=int, default=500)
    ap.add_argument("--quick-sets", type=int, default=20)
    ap.add_argument("--power-sets", type=int, default=400)
    ap.add_argument("--only", default=None, help="comma list of design names")
    ap.add_argument("--parts", default="h2,designs,power")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.workers > 6:
        raise SystemExit("at most 6 workers on this machine (shared with timing benchmarks)")
    stem = args.out or os.path.join(RESULTS, "twins_unify" + (".quick" if args.quick else ""))
    if args.md_only:
        with open(stem + ".json") as f:
            write_md(json.load(f), stem + ".md")
        return
    T0 = time.time()
    parts = args.parts.split(",")
    names = [n for n in DESIGNS if (args.only is None or n in args.only.split(","))
             and (not args.quick or n in QUICK_DESIGNS)]
    have_tools = tools_ok()
    names = [n for n in names if not DESIGNS[n].get("needs_tools") or have_tools]
    out = dict(meta=dict(script="validation/twins_unify.py", argv=sys.argv[1:] if argv is None
                         else argv, quick=args.quick, workers=args.workers, seed=SEED,
                         hgsse_version=hgsse.__version__, tools_available=have_tools,
                         proto_max_cand=PROTO_MAX_CAND, n_twins=N_TWINS))
    out["self_test"] = self_test()
    log(f"[self-test] {out['self_test']}")
    nsf = n_sets_for(args)
    h2names = [] if "h2" not in parts else (["g1k_EUR_cross", "msa_null_3uyi", "chrmt_perm_compact"]
                                             if not args.quick else ["g1k_EUR_cross"])
    load(sorted(set(names) | set(h2names)), nsf, args.quick)
    if "g1k_EUR_cross" in names or "g1k_EUR_cross" in h2names:
        import twins as tw
        D["hd"] = tw.human_data(5000)
    args.h2_data = ("iid_wide", "g1k_EUR_cross") if args.quick else H2_DATA
    t_parts = {}
    with Pool(args.workers) as pool:
        if "h2" in parts:
            t0 = time.time()
            out["h2_curves"] = h2_curves(pool, args)
            t_parts["h2"] = round(time.time() - t0, 1)
        if "designs" in parts:
            t0 = time.time()
            recs = []
            for name in names:
                ks = DESIGNS[name]["ks"]
                if args.quick:
                    ks = (ks[-1],) if name != "msa_null_3uyi" else (2,)
                for k in ks:
                    t1 = time.time()
                    jobs = [(name, k, s) for s in range(nsf(name, k))]
                    rows = pool.map(run_set, jobs, chunksize=1)
                    errs = [r["error"] for r in rows if "error" in r]
                    rows = [r for r in rows if "error" not in r]
                    if not rows:
                        log(f"[{name} k={k}] no rows: {errs[:2]}")
                        continue
                    rec = summarise_design(name, k, rows)
                    rec["n_errors"], rec["errors"] = len(errs), errs[:2]
                    recs.append(rec)
                    log_design(rec, time.time() - t1)
            out["designs"] = recs
            t_parts["designs"] = round(time.time() - t0, 1)
        if "power" in parts:
            t0 = time.time()
            ps = args.quick_sets * 2 if args.quick else args.power_sets
            pw = []
            for k in (2, 3, 4):
                rows = pool.map(power_set, [(k, s) for s in range(ps)], chunksize=1)
                rec = dict(k=k, eps=POWER[k][0], n_targets=POWER[k][1], n_sets=len(rows))
                for key in ("defaults_g2", "defaults_mid", "defaults_fuzzy", "defaults_rand",
                            "proto_fuzzy", "proto_rand", "proto_mid", "proto_g2"):
                    z = np.array([r[key] for r in rows])
                    rec[key] = dict(power=float(np.mean(z > stats.norm.isf(0.05))),
                                    z_mean=float(np.nanmean(z)))
                rec["lib_check_max_abs_dz"] = float(np.max(np.abs(
                    np.array([r["z_lib"] for r in rows]) - np.array([r["defaults_g2"] for r in rows]))))
                rec["found"] = dict(defaults=float(np.mean([r["defaults_found"] for r in rows])),
                                    proto=float(np.mean([r["proto_found"] for r in rows])))
                b = rec["defaults_g2"]["power"]
                rec["gate"] = bool(b == 0 or rec["proto_fuzzy"]["power"] >= 0.9 * b)
                pw.append(rec)
                log(f"[power] k={k}: defaults g2 {b:.3f}, defaults fuzzy "
                    f"{rec['defaults_fuzzy']['power']:.3f}, proto fuzzy "
                    f"{rec['proto_fuzzy']['power']:.3f}, proto mid {rec['proto_mid']['power']:.3f},"
                    f" proto g2 {rec['proto_g2']['power']:.3f} (found {rec['found']})")
            out["power"] = pw
            t_parts["power"] = round(time.time() - t0, 1)
    out["meta"]["seconds"] = dict(total=round(time.time() - T0, 1), **t_parts)
    out["verdicts"] = verdicts(out)
    os.makedirs(RESULTS, exist_ok=True)
    with open(stem + ".json", "w") as f:
        json.dump(cal._clean_json(out), f, indent=1)
    write_md(out, stem + ".md")
    log(f"wrote {stem}.json / .md in {out['meta']['seconds']['total']} s")


def log_design(rec, sec):
    k = rec["k"]
    parts = []
    for arm in [a for a, _ in ARMS[k]] + ["proto"]:
        a = rec[arm]
        parts.append(f"{arm}: g2 {a['g2'].get('z_mean', float('nan')):+.3f}/"
                     f"{a['g2'].get('rej')} fz {a['fuzzy'].get('z_mean', float('nan')):+.3f}/"
                     f"{a['fuzzy'].get('rej')} mid {a['mid'].get('z_mean', float('nan')):+.3f} "
                     f"f {a['found']:.2f}")
    lo = rec["loosening"]
    log(f"[{rec['design']} k={k}] n={rec['n_sets']} " + " | ".join(parts)
        + f" | dz loose g2 {lo['g2']['d']:+.3f}±{lo['g2']['se']:.3f} fuzzy "
          f"{lo['fuzzy']['d']:+.3f}±{lo['fuzzy']['se']:.3f} ({sec:.0f}s)")


# =======================================================================================
# Verdicts (read from the numbers; the md repeats them)
# =======================================================================================
def verdicts(out):
    v = {}
    recs = out.get("designs", [])
    # H1
    h1 = [(r["design"], r["k"], r["h1"]) for r in recs if "h1" in r]
    if h1:
        ratio = [h["elig"] / h["indep"] for _, _, h in h1
                 if h["indep"] > 0 and np.isfinite(h["elig"])]
        v["h1"] = dict(n=len(h1), measured_over_independence_median=float(np.median(ratio)),
                       measured_over_independence_q10_q90=[float(np.quantile(ratio, 0.1)),
                                                           float(np.quantile(ratio, 0.9))])
    # H3
    rows = []
    for r in recs:
        if not r["gated"]:
            continue
        lo = r["loosening"]
        g, m = lo["g2"], lo["fuzzy"]
        big = abs(g["d"]) > 2 * g["se"]
        rows.append(dict(design=r["design"], k=r["k"], source=r["source"], dz_g2=g["d"],
                         se_g2=g["se"], dz_fuzzy=m["d"], se_fuzzy=m["se"],
                         dz_mid=lo["mid"]["d"], se_mid=lo["mid"]["se"],
                         g2_beyond_2se=bool(big),
                         piv_within_2se=bool(abs(m["d"]) <= 2 * m["se"]),
                         piv_at_most_half=bool(abs(m["d"]) <= 0.5 * abs(g["d"]))))
    a_rows = [x for x in rows if x["source"] == "a" and x["g2_beyond_2se"]]
    b_rows = [x for x in rows if x["source"] == "b" and x["g2_beyond_2se"]]
    eur4 = next((r for r in recs if r["design"] == "g1k_EUR_cross" and r["k"] == 4), None)
    v["h3"] = dict(
        a_rows_with_g2_shift=len(a_rows),
        a_rows_removed=int(sum(x["piv_within_2se"] and x["piv_at_most_half"] for x in a_rows)),
        b_rows_with_g2_shift=len(b_rows),
        b_rows_removed=int(sum(x["piv_within_2se"] and x["piv_at_most_half"] for x in b_rows)),
        eur_k4_defaults=None if eur4 is None else dict(
            g2=eur4["defaults"]["g2"].get("z_mean"), mid=eur4["defaults"]["mid"].get("z_mean"),
            rand=eur4["defaults"]["rand"].get("z_mean"), std=eur4["defaults"]["std"].get("z_mean"),
            fuzzy=eur4["defaults"]["fuzzy"].get("z_mean"),
            fuzzy_within_005=bool(abs(eur4["defaults"]["fuzzy"].get("z_mean", 9)) <= 0.05)),
        rows=rows)
    # H4: the prototype, plus two variants read from the library arms (ranked on mid-p):
    # shift-only levels at every k, and the tolerance ladder at every k
    pw = out.get("power", [])
    v["h4"] = {}
    for var in ("proto", "shift_fuzzy", "ladder_fuzzy", "proto_rand", "shift_rand",
                "ladder_rand"):
        h4 = []
        for r in recs:
            if not r["gated"]:
                continue
            d = r["defaults"]
            arm = {"proto": "proto", "shift_fuzzy": r["loosening"]["tight"],
                   "ladder_fuzzy": r["loosening"]["loose"], "proto_rand": "proto",
                   "shift_rand": r["loosening"]["tight"],
                   "ladder_rand": r["loosening"]["loose"]}[var]
            piv = "rand" if var.endswith("_rand") else "fuzzy"
            p = r[arm]
            h4.append(dict(design=r["design"], k=r["k"], defaults_pass=d["g2"]["gate"],
                           var_pass=p[piv]["gate"],
                           found_ok=bool(p["found"] >= d["found"] - 0.5),
                           zero_ok=bool(p["zero"] <= d["zero"] + 1e-9)))
        rec = dict(
            n=len(h4),
            cal_fail_where_defaults_pass=[f"{x['design']} k={x['k']}" for x in h4
                                          if x["defaults_pass"] and not x["var_pass"]],
            cal_pass_where_defaults_fail=[f"{x['design']} k={x['k']}" for x in h4
                                          if not x["defaults_pass"] and x["var_pass"]],
            found_fail=[f"{x['design']} k={x['k']}" for x in h4 if not x["found_ok"]],
            zero_fail=[f"{x['design']} k={x['k']}" for x in h4 if not x["zero_ok"]])
        if var == "proto":
            rec["power_fail"] = [f"k={x['k']}" for x in pw if not x["gate"]]
        if var == "proto_rand":
            rec["power_fail"] = [f"k={x['k']}" for x in pw
                                 if x["proto_rand"]["power"] < 0.9 * x["defaults_g2"]["power"]]
        rec["supported"] = bool(h4 and not (rec["cal_fail_where_defaults_pass"]
                                            or rec["found_fail"] or rec["zero_fail"]
                                            or rec.get("power_fail")))
        v["h4"][var] = rec
    return v


# =======================================================================================
# Markdown
# =======================================================================================
def _f(x, nd=3, sign=True):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _g(a):
    if not a or "z_mean" not in a:
        return "n/a"
    s = f"{a['z_mean']:+.3f}, {a['rej']}/{a['n_sets']}"
    return s if a["gate"] else f"**{s} {a['status']}**"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _family(n):
    if n.startswith("syn"):
        return "synthetic (a)"
    if n.startswith(("g1k_EUR", "g1k_AFR", "coal", "hgdp")):
        return "1000G / coalescent / HGDP (a)"
    if n.startswith("msa"):
        return "phylogeny nulls (b)"
    if n.startswith("chrmt"):
        return "chrMT permuted in super-pop. (b)"
    if n.startswith("mlst"):
        return "MLST phylogeny nulls (b)"
    return "other"


def family_table(recs):
    """Gated designs per data family and k: designs passing the calibration gate, z_rank
    ranges and twins per (valid, identifiable) target, for the defaults (g2), the prototype
    (fuzzy and randomised pivot) and the library's shift-only levels at every k ranked on the
    randomised pivot."""
    S = {}
    for r in recs:
        if not r["gated"]:
            continue
        t = r[r["loosening"]["tight"]]
        s = S.setdefault((_family(r["design"]), r["k"]), {x: [] for x in (
            "def", "pf", "pr", "sr", "zd", "zp", "zs", "fd", "fp", "fs")})
        s["def"].append(r["defaults"]["g2"]["gate"])
        s["pf"].append(r["proto"]["fuzzy"]["gate"])
        s["pr"].append(r["proto"]["rand"]["gate"])
        s["sr"].append(t["rand"]["gate"])
        s["zd"].append(r["defaults"]["g2"]["z_mean"])
        s["zp"].append(r["proto"]["rand"]["z_mean"])
        s["zs"].append(t["rand"]["z_mean"])
        s["fd"].append(r["defaults"]["found"])
        s["fp"].append(r["proto"]["found"])
        s["fs"].append(t["found"])

    def rg(v, f):
        return f.format(min(v)) if min(v) == max(v) else f.format(min(v)) + " to " + f.format(max(v))
    rows = []
    for key in sorted(S, key=lambda x: (x[0].endswith("(b)"), x[0], x[1])):
        s = S[key]
        rows.append([key[0], key[1], len(s["def"]),
                     f"{sum(s['def'])} / {sum(s['pf'])} / {sum(s['pr'])} / {sum(s['sr'])}",
                     f"{rg(s['zd'], '{:+.2f}')} / {rg(s['zp'], '{:+.2f}')} / {rg(s['zs'], '{:+.2f}')}",
                     f"{rg(s['fd'], '{:.1f}')} / {rg(s['fp'], '{:.1f}')} / {rg(s['fs'], '{:.1f}')}"])
    tot = [sum(sum(S[x][y]) for x in S) for y in ("def", "pf", "pr", "sr")]
    rows.append(["all gated", "", sum(len(S[x]["def"]) for x in S), " / ".join(map(str, tot)),
                 "", ""])
    return ("By data family (gated designs): A = defaults ranked on g2, P = prototype ranked on "
            "the fuzzy / randomised pivot, S = the library's shift-only levels at every k ranked "
            "on the randomised pivot. Twins per valid, identifiable target.\n\n"
            + table(["family", "k", "designs", "pass A / P fuzzy / P rand / S rand",
                     "z_rank A / P rand / S rand", "twins / 8: A / P / S"], rows))


def write_md(out, path):
    L = []
    m = out["meta"]
    L.append("# Twins unification investigation (plan §21, owner request 2026-12-18)\n")
    L.append(f"Script `validation/twins_unify.py`{' --quick' if m.get('quick') else ''}; "
             f"{m.get('workers')} workers; {m.get('seconds', {}).get('total')} s; hgsse "
             f"{m.get('hgsse_version')}. Every number below is read from the JSON. Hypotheses, "
             "definitions and gates: the script's docstring (fixed before the runs).\n")
    st = out.get("self_test", {})
    L.append(f"Pivot self-test: windowed mid-p against the full support, max |Δ log p| "
             f"{st.get('max_abs_diff_log_mid_window_vs_full')} over {st.get('n')} random tables "
             f"(k = 2-4, M 30-1,500).\n")
    recs = out.get("designs", [])
    if recs:
        L.append("## H1: supply of twins against q^k\n")
        L.append("Joint shifts span+1 .. max(200, 2 span); per target the share of in-sequence "
                 "shifts whose k columns are valid and within 0.1 MAF (measured), the product of "
                 "the per-column pass rates (independence), mean per-column rate ^ k, and the "
                 "validity / MAF parts.\n")
        rows = []
        for r in recs:
            if "h1" not in r:
                continue
            h = r["h1"]
            rows.append([r["design"], r["k"], _f(h["elig"], 3, False), _f(h["indep"], 3, False),
                         _f(h["qmean_pow_k"], 3, False), _f(h["qmean"], 3, False),
                         _f(h["valid_all"], 3, False), _f(h["maf_all"], 3, False)])
        L.append(table(["design", "k", "eligible (measured)", "prod q_j", "mean q ^ k",
                        "mean q", "all valid", "all MAF-matched"], rows) + "\n")
    h2 = out.get("h2_curves")
    if h2:
        L.append("## H2a: null g2 against candidate sparseness scalars\n")
        L.append("Random null tuples per data and k; quantile bins of each scalar pooled over k; "
                 "collapse gap = n-weighted mean over bins (≥ 300 tuples per k) of the largest "
                 "difference between orders in the bin's mean g2 / P(g2 > 3.84) / P(mid-p < 0.05). "
                 "A scalar through which the margins act would give gaps near 0. Scalars: "
                 "lneff = log(1 / sum 1/m_c), lmmin = log smallest fitted cell, lsd = log sd of the "
                 "exact conditional null, lemin = log expected all-minor cell M prod MAF, lminmaf = "
                 "log smallest MAF.\n")
        rows = []
        for data, d in h2.items():
            for x, c in d["collapse"].items():
                rows.append([data, x, c["bins_compared"], _f(c["gap_mean_g2"], 3, False),
                             _f(c["max_gap_mean_g2"], 3, False), _f(c["gap_p05"], 4, False),
                             _f(c["gap_mid_p05"], 4, False)])
        L.append(table(["data", "scalar", "bins", "gap mean g2", "max gap mean g2",
                        "gap P(g2>3.84)", "gap P(mid-p<0.05)"], rows) + "\n")
        rows = []
        for data, d in h2.items():
            for k, o in d["overall"].items():
                rows.append([data, k, d["n"][k], _f(o["mean_g2"], 3, False),
                             _f(o["p05"], 4, False), _f(o["mid_p05"], 4, False)])
        L.append("Overall per order (unbinned):\n")
        L.append(table(["data", "k", "tuples", "mean g2", "P(g2>3.84)", "P(mid-p<0.05)"], rows)
                 + "\n")
        for data, d in h2.items():
            L.append(f"Curves, {data}, scalar lneff (bin: k: n, mean g2, P(g2>3.84)):\n")
            rows = []
            for b, row in d["curves"]["lneff"].items():
                rows.append([b] + [f"{row[k]['n']}, {row[k]['mean_g2']:.3f}, {row[k]['p05']:.3f}"
                                   if k in row else "–" for k in ("2", "3", "4")])
            L.append(table(["log n_eff bin", "k = 2", "k = 3", "k = 4"], rows) + "\n")
    if recs:
        L.append("## H2b: what predicts a twin scoring above its target\n")
        L.append("Per target-twin pair (first sets of each design; twins of the loosened arm and "
                 "of the prototype): OLS of y = 1[twin above target] (ties ½) on the signed "
                 "twin − target difference in log n_eff or in summed MAF. Slope ± SE (R² × 1000).\n")
        rows = []
        for r in recs:
            for arm, h in r.get("h2_pairs", {}).items():
                def c(key):
                    o = h[key]
                    return "n/a" if "slope" not in o else \
                        f"{o['slope']:+.3f} ± {o['se']:.3f} ({1000 * o['r2']:.1f})"
                rows.append([r["design"], r["k"], arm, h["n_pairs"], c("y_g2~dlneff"),
                             c("y_g2~dmaf"), c("y_fuzzy~dlneff"), c("y_fuzzy~dmaf")])
        L.append(table(["design", "k", "twins", "pairs", "g2 ~ Δlog n_eff", "g2 ~ ΔMAF",
                        "fuzzy ~ Δlog n_eff", "fuzzy ~ ΔMAF"], rows) + "\n")
        L.append("## H3: the same twins ranked on g2 and on the exact-conditional pivots\n")
        L.append("z_rank mean, rejections / sets (bold = outside the gate). Pivots: mid = "
                 "−log two-sided mid-p, rand = randomised p, std = |(0 − E u) / sd u|. Δz = loosened "
                 "− tight arm on the same targets (paired mean ± SE). Source a: per-tuple null "
                 "exact up to sparseness / discreteness; b: sample-side dependence present. "
                 "Exception: syn_long k = 2 targets are window pairs in LD (exchangeable with "
                 "their twins, but the tested 2-way term is the LD, not a per-tuple null).\n")
        rows = []
        for r in recs:
            d = r["defaults"]
            lo = r["loosening"]
            rows.append([r["design"], r["k"], r["source"], "yes" if r["gated"] else "no",
                         _g(d["g2"]), _g(d["fuzzy"]), _g(d["mid"]), _g(d["rand"]), _g(d["std"]),
                         f"{lo['tight']} → {lo['loose']}",
                         f"{_f(lo['g2']['d'])} ± {_f(lo['g2']['se'], 3, False)}",
                         f"{_f(lo['fuzzy']['d'])} ± {_f(lo['fuzzy']['se'], 3, False)}",
                         f"{_f(lo['mid']['d'])} ± {_f(lo['mid']['se'], 3, False)}"])
        L.append(table(["design", "k", "src", "gated", "defaults g2", "defaults fuzzy",
                        "defaults mid", "defaults rand", "defaults std", "loosening", "Δz g2",
                        "Δz fuzzy", "Δz mid"], rows) + "\n")
        rows = []
        for r in recs:
            lo = r["loosening"]
            t_, l_ = r[lo["tight"]], r[lo["loose"]]
            rows.append([r["design"], r["k"], _g(t_["g2"]), _g(l_["g2"]), _g(t_["fuzzy"]),
                         _g(l_["fuzzy"]), f"{t_['found']:.2f} / {l_['found']:.2f}",
                         f"{100 * l_.get('eff', 0):.0f} %",
                         f"{t_['abs_dlneff_median']:.2f} / {l_['abs_dlneff_median']:.2f}"])
        L.append("Tight and loosened arms:\n")
        L.append(table(["design", "k", "tight g2", "loose g2", "tight fuzzy", "loose fuzzy",
                        "twins tight / loose", "loose: targets with a twin outside 0.1",
                        "median |Δ log n_eff| tight / loose"], rows) + "\n")
        L.append("## H4: one rule (prototype) against the current defaults\n")
        L.append("Prototype = fuzzy rank on the exact p, every eligible shift 1 ≤ |s| ≤ max(200, 2 span), the "
                 "8 nearest in log n_eff, no MAF tolerance and no widening. Defaults = "
                 "`search=\"staged\"`, `widen=\"auto\"`, ranked on g2 (the library's z_rank).\n")
        rows = []
        for r in recs:
            d, p = r["defaults"], r["proto"]
            rows.append([r["design"], r["k"], "yes" if r["gated"] else "no", _g(d["g2"]),
                         _g(p["fuzzy"]), _g(p["mid"]), _g(p["g2"]),
                         f"{d['found']:.2f} / {p['found']:.2f}",
                         f"{100 * d['zero']:.1f} / {100 * p['zero']:.1f} %",
                         f"{d['abs_dlneff_median']:.2f} / {p['abs_dlneff_median']:.2f}",
                         f"{100 * p['maf_out_share']:.0f} %", _f(p["dist_median"], 0, False)])
        L.append(table(["design", "k", "gated", "defaults (g2)", "prototype (fuzzy)",
                        "prototype twins on mid-p", "prototype twins on g2", "twins / 8: defaults / proto",
                        "targets with none", "median |Δ log n_eff| def / proto",
                        "proto twins with a column outside 0.1 MAF", "proto median |shift|"],
                       rows) + "\n")
        L.append("Two variants that keep the library's twin search and only change the rank "
                 "statistic to the mid-p pivot: shift-only levels ×2..×16 at every k, and the "
                 "tolerance ladder (shift-only, then MAF tolerance ×2, ×4) at every k.\n")
        rows = []
        for r in recs:
            d = r["defaults"]
            t_, l_ = r[r["loosening"]["tight"]], r[r["loosening"]["loose"]]
            rows.append([r["design"], r["k"], "yes" if r["gated"] else "no", _g(d["g2"]),
                         f"{d['found']:.2f}, {100 * d['zero']:.1f} %", _g(t_["fuzzy"]),
                         f"{t_['found']:.2f}, {100 * t_['zero']:.1f} %", _g(l_["fuzzy"]),
                         f"{l_['found']:.2f}, {100 * l_['zero']:.1f} %"])
        L.append(table(["design", "k", "gated", "defaults (g2)", "defaults twins, none",
                        "shift-only all k (fuzzy)", "twins, none", "ladder all k (fuzzy)",
                        "twins, none"], rows) + "\n")
        w4 = [r for r in recs if r["k"] == 4 and "widen_true" in r]
        if w4:
            L.append("k = 4 with `widen=True` (the M7.10 levels):\n")
            L.append(table(["design", "widen=True g2", "widen=True fuzzy", "twins"],
                           [[r["design"], _g(r["widen_true"]["g2"]), _g(r["widen_true"]["fuzzy"]),
                             f"{r['widen_true']['found']:.2f}"] for r in w4]) + "\n")
    if recs:
        L.append(family_table(recs) + "\n")
    pw = out.get("power")
    if pw:
        L.append("Power (repro_twins_nearest gate 4 designs; share of sets with p_rank < 0.05):\n")
        rows = [[x["k"], x["eps"], x["n_targets"], x["n_sets"],
                 f"{x['defaults_g2']['power']:.3f}", f"{x['defaults_fuzzy']['power']:.3f}",
                 f"{x['defaults_rand']['power']:.3f}",
                 f"{x['defaults_mid']['power']:.3f}", f"{x['proto_fuzzy']['power']:.3f}",
                 f"{x['proto_mid']['power']:.3f}", f"{x['proto_g2']['power']:.3f}",
                 f"{x['found']['defaults']:.2f} / {x['found']['proto']:.2f}",
                 "pass" if x["gate"] else "**fail**"] for x in pw]
        L.append(table(["k", "eps", "targets", "sets", "defaults g2", "defaults fuzzy",
                        "defaults rand", "defaults mid", "proto fuzzy", "proto mid", "proto g2",
                        "twins def / proto", "gate (proto fuzzy ≥ 0.9 × defaults g2)"], rows)
                 + "\n")
    v = out.get("verdicts")
    if v:
        L.append("## Verdict numbers\n")
        L.append("```\n" + json.dumps(v, indent=1, default=str)[:6000] + "\n```\n")
    with open(path, "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
