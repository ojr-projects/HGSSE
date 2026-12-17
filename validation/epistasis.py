#!/usr/bin/env python
"""Real-data validation of HGSSE, regime 5: published higher-order epistasis as positive
controls.

Data (read-only): CH65 antibody combinatorial library (2^16 genotypes, 3 antigens, published
3rd-order biochemical models), eqFP611 (2^13 genotypes, Poelwijk et al. 2019) and the
Tetrahymena ribozyme (4^8 sequences, Soo et al. 2021, 30 and 37 °C).

What is compared: HGSSE's g2 measures the k-way log-linear interaction of the *genotype
distribution* of a selected subset (top fraction by phenotype). Published / reference
coefficients are k-th order terms of a *regression of phenotype on genotype*. Under
threshold selection these are related but not identical, so every selection is also
applied to an additive model of the phenotype (no epistasis) as a control.

Usage:  .venv/bin/python validation/epistasis.py [--device cpu|cuda] [--quick]
Writes validation/results/epistasis.json and epistasis.md (--quick: epistasis.quick.*).
"""
# ---------------------------------------------------------------------------
# Shared scan-and-measure helper (identical copy in msa.py, selex.py, epistasis.py so that
# every script is self-contained).
# ---------------------------------------------------------------------------
import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy import stats

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(REPO, "python"))
import hgsse  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402
from hgsse._native import core  # noqa: E402

RESULTS_DIR = os.path.join(REPO, "validation", "results")
CACHE_DIR = os.path.join(REPO, "validation", "cache")
ALPHAS = (0.05, 0.01, 0.001)
LOG10_005 = math.log10(0.05)


def akey(a):
    return {0.05: "5pct", 0.01: "1pct", 0.001: "0.1pct"}[a]


def hist_tail_rate(hist_ident, alpha):
    """Fraction of identifiable candidates with asymptotic chi2_1 p < alpha, from the
    signed-z histogram (|z| counts, linear interpolation inside the 0.05-wide bin)."""
    a = cal.abs_z_counts(hist_ident).astype(np.float64)
    n = a.sum()
    if n <= 0:
        return float("nan")
    zc = math.sqrt(stats.chi2.isf(alpha, 1))
    j = int(zc // 0.05)
    frac_above_in_bin = 1.0 - (zc - 0.05 * j) / 0.05
    return float((a[j + 1:].sum() + frac_above_in_bin * a[j]) / n)


def sample_window_candidates(ds, topo, n, rng, max_tries=400):
    """Uniform random sample of *evaluated* candidates of a single-block topology.

    Candidates are (anchor, pattern row, one valid channel per site). We draw anchor and
    pattern row uniformly, reject out-of-bounds tuples, accept a locus tuple with
    probability prod(n_valid_channels) / max_prod (so tuples are weighted by their number
    of valid channel combinations) and then draw one valid channel per site uniformly.
    This is uniform over the candidates the scan evaluates. Returns (loci, columns)."""
    P = np.asarray(topo.patterns[0], dtype=np.int64)
    k, L, c = topo.k, ds.L, ds.c
    valid = np.asarray(ds.col_valid, dtype=bool).reshape(L, c)
    nv = valid.sum(axis=1)
    vlist = [np.flatnonzero(valid[l]) for l in range(L)]
    vmax = int(nv.max()) if L else 0
    if vmax == 0:
        return np.zeros((0, k), np.int64), np.zeros((0, k), np.int64)
    maxprod = float(vmax) ** k
    out_l, got = [], 0
    for _ in range(max_tries):
        m = max(8 * (n - got), 4000)
        anc = rng.integers(0, L, m)
        row = rng.integers(0, P.shape[0], m)
        loci = anc[:, None] + np.concatenate([np.zeros((m, 1), np.int64), P[row]], axis=1)
        loci = loci[loci[:, -1] < L]
        w = np.prod(nv[loci].astype(np.float64), axis=1) / maxprod
        loci = loci[rng.random(loci.shape[0]) < w]
        out_l.append(loci)
        got += loci.shape[0]
        if got >= n:
            break
    if got == 0:
        return np.zeros((0, k), np.int64), np.zeros((0, k), np.int64)
    loci = np.concatenate(out_l)[:n]
    cols = np.empty_like(loci)
    u = rng.random(loci.shape)
    for j in range(k):
        for i in range(loci.shape[0]):
            vl = vlist[loci[i, j]]
            cols[i, j] = loci[i, j] * c + vl[int(u[i, j] * len(vl))]
    return loci, cols


def describe_hit(hits, i, ds, extra=None):
    d = dict(orig_pos=[int(x) for x in hits.orig_pos[i]],
             label=[str(x) for x in hits.label[i]],
             g2=float(hits.g2[i]), z=float(hits.z[i]), delta=float(hits.delta[i]),
             log10_p=float(hits.log10_p[i]), log10_p_exact=float(hits.log10_p_exact[i]),
             log10_p_bonf=float(hits.log10_p_bonf[i]),
             table=[int(x) for x in hits.table[i]])
    if "log10_p_local" in hits.column_names:
        d["log10_p_local_bonf"] = float(hits.log10_p_local_bonf[i])
        d["lambda_local"] = float(hits.lambda_local[i])
    if extra:
        d.update(extra)
    return d


def run_config(ds, topo, *, device="cpu", n_sample=20000, seed=0, retain_factor=100.0,
               top_k_cap=20000, n_top=10, base=None, hit_extra=None):
    """Scan ``ds`` with ``topo`` (g2, histogram, local null) and measure calibration.

    * lambda_gc (median) and lambda_q95 from the scan histogram (identifiable candidates);
    * asymptotic rejection rates at 5/1/0.1 % from the histogram (interpolated) and from a
      uniform random sample of ``n_sample`` evaluated candidates, which also gives exact
      and local-null rejection rates;
    * Bonferroni / BH counts among retained hits. The scan retains every candidate with
      asymptotic p <= retain_factor * 0.05 / n_candidates (up to ``top_k_cap``) so that
      hits with an exact or local p smaller than their asymptotic p are not missed.
    Returns (record dict, Hits, ScanResult, sample dict with loci / columns / g2).
    """
    t0 = time.time()
    k = topo.k
    n_cand = int(topo.count(ds.L, ds.c))
    p_ret = min(1.0, retain_factor * 0.05 / max(n_cand, 1))
    min_score = float(stats.chi2.isf(p_ret, 1))
    res = hgsse.scan(ds, topo, metric="g2", top_k=top_k_cap, min_score=min_score,
                     local_null=True, device=device, exact_p=True)
    hits = res.hits
    n_eval = int(res.n_evaluated)
    n_unid = int(res.extra.get("n_unidentifiable", 0))
    rec = dict(base or {})
    rec.setdefault("reduction", ds.reduction)
    rec.setdefault("missing", ds.missing)
    rec.update(k=k, topology=repr(topo), device=device, M=int(ds.M), L=int(ds.L), c=int(ds.c),
               n_evaluated=n_eval, n_skipped_invalid=int(res.n_skipped_invalid),
               n_unidentifiable=n_unid,
               frac_unidentifiable=(n_unid / n_eval) if n_eval else float("nan"))
    if n_eval == 0:
        rec.update(seconds=time.time() - t0, note="no valid candidates")
        return rec, hits, res, None
    hist = cal.remove_unidentifiable(res.histogram, n_unid)
    rec["lambda_gc"] = float(res.lambda_gc)
    rec["lambda_gc_saturated"] = bool(rec["lambda_gc"] >= 144.0 / cal.CHI2_1_MEDIAN - 1e-9)
    rec["lambda_q95"] = float(cal.lambda_from_histogram(hist, 0.95))
    # |z| >= 12 is the histogram's overflow bin: a quantile landing there is only known
    # to be >= 12, so lambda_q95 (and every local-null lambda) saturates at 144 / 3.841.
    rec["lambda_q95_saturated"] = bool(rec["lambda_q95"] >= 144.0 / stats.chi2.isf(0.05, 1) - 1e-9)
    rec["lambda_local_global_q95"] = float(res.local_null.lambda_global)
    for a in ALPHAS:
        rec[f"rej_asym_hist_{akey(a)}"] = hist_tail_rate(hist, a)
    # random sample of evaluated candidates
    rng = np.random.default_rng(seed)
    if n_cand <= n_sample:
        # small scans: use every evaluated candidate instead of a random sample
        _, loci, cols = topo.enumerate(ds.L, ds.c)
        ok = np.asarray(ds.col_valid, bool)[cols].all(axis=1)
        loci, cols = np.asarray(loci)[ok], np.asarray(cols)[ok]
        rec["sample_is_all_candidates"] = True
    else:
        loci, cols = sample_window_candidates(ds, topo, n_sample, rng)
        rec["sample_is_all_candidates"] = False
    sample = None
    if loci.shape[0]:
        an = core().annotate_columns(ds.bits, np.ascontiguousarray(cols), True, 0)
        ident = ~an["unidentifiable"].astype(bool)
        asg = res.local_null.assign(loci, cols)
        lp_loc = res.local_null.adjust_log10_p(an["g2"], asg["lam"])
        ni = int(ident.sum())
        rec["sample_n"] = int(loci.shape[0])
        rec["sample_n_identifiable"] = ni
        for a in ALPHAS:
            la = math.log10(a)
            if ni:
                rec[f"rej_asym_{akey(a)}"] = float(np.mean(an["log10_p"][ident] < la))
                rec[f"rej_exact_{akey(a)}"] = float(np.mean(an["log10_p_exact"][ident] < la))
                rec[f"rej_local_{akey(a)}"] = float(np.mean(lp_loc[ident] < la))
        rec["sample_mean_g2"] = float(np.mean(an["g2"][ident])) if ni else float("nan")
        if ni:
            # unsaturated lambdas from the random sample (no histogram ceiling at |z| = 12)
            g = np.asarray(an["g2"])[ident]
            rec["lambda_gc_sample"] = float(np.median(g) / cal.CHI2_1_MEDIAN)
            rec["lambda_q95_sample"] = float(np.quantile(g, 0.95) / stats.chi2.isf(0.05, 1))
        sample = dict(loci=loci, cols=cols, g2=np.asarray(an["g2"]), ident=ident,
                      log10_p=np.asarray(an["log10_p"]))
    # multiple testing over retained hits
    n_ret = len(hits)
    rec["n_retained"] = n_ret
    rec["retained_saturated"] = bool(n_ret >= top_k_cap)
    rec["retention_log10_p"] = math.log10(p_ret)
    if n_ret:
        rec["n_bonferroni_asym"] = int(np.sum(hits.log10_p_bonf < LOG10_005))
        rec["n_bonferroni_exact"] = int(np.sum(hits.log10_p_exact_bonf < LOG10_005))
        rec["n_bonferroni_local"] = int(np.sum(hits.log10_p_local_bonf < LOG10_005))
        rec["n_bh_asym"] = int(np.sum(hits.log10_q_bh <= LOG10_005))
        top = []
        for i in range(min(n_top, n_ret)):
            ex = hit_extra(hits, i) if hit_extra else None
            top.append(describe_hit(hits, i, ds, ex))
        rec["top_hits"] = top
    else:
        rec.update(n_bonferroni_asym=0, n_bonferroni_exact=0, n_bonferroni_local=0,
                   n_bh_asym=0, top_hits=[])
    rec["seconds"] = time.time() - t0
    rec["scan_seconds"] = float(res.seconds)
    return rec, hits, res, sample


def jclean(x):
    if isinstance(x, dict):
        return {str(k): jclean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jclean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jclean(x.tolist())
    return x


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(jclean(obj), f, indent=1)


def fmt(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, float):
        if not math.isfinite(x):
            return "–"
        if x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
            return f"{x:.2e}"
        return f"{x:.{nd}g}" if abs(x) < 1 else f"{x:.{nd + 1}g}"
    return str(x)

# ---------------------------------------------------------------------------
# Regime 5: published higher-order epistasis as positive controls
# ---------------------------------------------------------------------------
import csv  # noqa: E402
from itertools import combinations  # noqa: E402

EXP = "/home/oliver/data/weft_shared/exploratory_atlas"
CH65_CSV = os.path.join(EXP, "ch65", "CH65.csv")
CH65_COEF = os.path.join(EXP, "ch65", "CH65_{}_3order_biochem.txt")
EQFP_CSV = os.path.join(EXP, "eqfp611", "Poelwijk2019.csv")
TETRA_CSV = os.path.join(EXP, "tetrahymena", "Soo2021_{}.csv")
ANTIGENS = ("MA90", "SI06", "G189E")
FLOOR_NEG_LOG10KD = 6.0      # SI06 / G189E affinities are floored at log10 Kd = -6
QS = (0.5, 0.25, 0.1, 0.05)  # selected = top q fraction by phenotype


def _float(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def read_csv_cols(path):
    with open(path) as f:
        r = csv.reader(f)
        head = next(r)
        rows = list(r)
    return head, rows


def load_ch65():
    head, rows = read_csv_cols(CH65_CSV)
    h = {n: i for i, n in enumerate(head)}
    var = [r[h["variant"]] for r in rows]
    X = np.array([[int(ch) for ch in v] for v in var], dtype=np.uint8)
    y = {a: np.array([_float(r[h[f"{a}_log10Kd"]]) for r in rows]) for a in ANTIGENS}
    se = {a: np.array([_float(r[h[f"{a}_stelog10Kd"]]) for r in rows]) for a in ANTIGENS}
    return X, y, se


def load_ch65_coefs(antigen):
    """Published biochemical (0/1) model up to 3rd order: {tuple of 1-indexed sites:
    (coef, p)} for orders 1-3 (intercept dropped)."""
    out = {}
    with open(CH65_COEF.format(antigen)) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4 or parts[0] in ("Term",) or not parts[0][0].isdigit():
                continue
            t = tuple(int(x) for x in parts[0].split(","))
            out[t] = (float(parts[1]), float(parts[3]))
    return out


def ols(X, y):
    A = np.column_stack([np.ones(X.shape[0]), X.astype(np.float64)])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return beta, A @ beta


def fwht(a):
    """Unnormalised fast Walsh–Hadamard transform: out[T] = sum_g a[g] (-1)^popcount(g & T)."""
    a = np.array(a, dtype=np.float64)
    h = 1
    n = a.shape[0]
    while h < n:
        a = a.reshape(-1, 2, h)
        a = np.stack([a[:, 0] + a[:, 1], a[:, 0] - a[:, 1]], axis=1).reshape(n)
        h *= 2
    return a


def wh_coefficients(Xbits, y):
    """Background-averaged (Walsh–Hadamard, ±1) coefficients of a complete binary library:
    y = sum_T w_T prod_{j in T} e_j with e_j = 2 x_j - 1. Genotypes missing a phenotype are
    filled with the mean of the rest (documented approximation). Returns dict mask -> w_T."""
    n = Xbits.shape[1]
    g = (Xbits.astype(np.int64) << np.arange(n)).sum(axis=1)
    v = np.full(1 << n, np.nan)
    v[g] = y
    v[np.isnan(v)] = np.nanmean(v)
    w = fwht(v) / (1 << n)
    pc = np.array([bin(t).count("1") for t in range(1 << n)])
    return w * np.where(pc % 2 == 0, 1.0, -1.0)    # (-1)^x = -e: flip odd orders


def auc(score, truth):
    truth = np.asarray(truth, bool)
    if truth.all() or not truth.any():
        return None
    r = stats.rankdata(score)
    n1 = truth.sum()
    n0 = truth.size - n1
    return float((r[truth].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def tuple_scores(ds, tuples):
    """g2, z, |coinfo|, |parity|, unidentifiable for each site tuple (binary, c = 1)."""
    cols = np.ascontiguousarray(np.array(tuples, dtype=np.int64))
    a = core().annotate_columns(ds.bits, cols, False, 0)
    return dict(g2=np.asarray(a["g2"]), z=np.asarray(a["z"]),
                coinfo=np.abs(np.asarray(a["coinfo"])), parity=np.abs(np.asarray(a["parity"])),
                unidentifiable=np.asarray(a["unidentifiable"]).astype(bool))


def compare_rankers(sc, coef, pval=None, top_n=20):
    """Rank agreement between HGSSE scores and reference coefficients over all tuples."""
    coef = np.asarray(coef, float)
    acoef = np.abs(coef)
    out = dict(n_tuples=int(coef.size))
    top_ref = set(np.argsort(-acoef, kind="stable")[:top_n].tolist())
    sig = None
    if pval is not None:
        pval = np.asarray(pval, float)
        sig = pval < 0.05 / pval.size
        out["n_ref_bonferroni_sig"] = int(sig.sum())
        lp = -np.log10(np.clip(pval, 1e-300, 1))
    for name in ("g2", "coinfo", "parity"):
        s = sc[name]
        d = dict(spearman_vs_abs_coef=float(stats.spearmanr(s, acoef).statistic))
        top = np.argsort(-s, kind="stable")[:top_n]
        d[f"precision_at_{top_n}_vs_top{top_n}_abs_coef"] = float(np.mean([t in top_ref for t in top]))
        if sig is not None:
            d["spearman_vs_neglog10p"] = float(stats.spearmanr(s, lp).statistic)
            d["auc_ref_sig"] = auc(s, sig)
            nsig = int(sig.sum())
            if nsig:
                topn = np.argsort(-s, kind="stable")[:nsig]
                d["precision_at_nsig"] = float(np.mean(sig[topn]))
        out[name] = d
    out["g2"]["spearman_signed_z_vs_coef"] = float(stats.spearmanr(sc["z"], coef).statistic)
    out["frac_unidentifiable"] = float(sc["unidentifiable"].mean())
    return out


def select_top(y, q, rng):
    """Indices of the top q fraction of finite y (ties broken at random)."""
    ok = np.flatnonzero(np.isfinite(y))
    n = int(round(q * ok.size))
    key = y[ok] + 1e-12 * rng.random(ok.size)
    return np.sort(ok[np.argsort(-key, kind="stable")[:n]])


def site_participation(tuples, scores, n_sites, top=20):
    """How often each site appears in the top tuples (by score)."""
    order = np.argsort(-np.asarray(scores), kind="stable")[:top]
    cnt = np.zeros(n_sites, int)
    for i in order:
        for s_ in tuples[i]:
            cnt[s_] += 1
    return cnt.tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--quick", action="store_true",
                    help="reduced run (CH65 MA90 + eqFP611, two thresholds); writes epistasis.quick.*")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--md-only", action="store_true",
                    help="re-render the .md from the existing .json without rescanning")
    args = ap.parse_args()
    if args.md_only:
        stem = "epistasis.quick" if args.quick else "epistasis"
        with open(os.path.join(RESULTS_DIR, stem + ".json")) as f:
            out = json.load(f)
        with open(os.path.join(RESULTS_DIR, stem + ".md"), "w") as f:
            f.write(render_md(out))
        print(f"re-rendered {stem}.md")
        return
    T0 = time.time()
    quick = args.quick
    qs = (0.25, 0.05) if quick else QS
    records, extras = [], {}
    dev = args.device

    def add(rec):
        records.append(rec)
        print(json.dumps(jclean({x: rec.get(x) for x in (
            "dataset", "subset", "reduction", "k", "M", "n_evaluated", "lambda_gc_sample",
            "max_g2", "n_bonferroni_asym", "seconds")})), flush=True)

    def scan_binary(X, k, base, reduction="native", alphabet="binary", extra=None):
        ds = hgsse.Dataset.from_numpy(X, alphabet=alphabet, reduction=reduction, min_maf=0.0,
                                      compact=False)
        topo = hgsse.Topology.window(k, ds.L - 1)
        rec, hits, res, sample = run_config(ds, topo, device=dev, n_sample=20000,
                                            seed=args.seed + k, base=base)
        if sample is not None:
            rec["max_g2"] = float(np.max(sample["g2"])) if sample["g2"].size else 0.0
        if extra:
            rec.update(extra)
        return ds, rec

    # ------------------------------------------------------------------ CH65
    X, Y, SE = load_ch65()
    L = X.shape[1]
    ants = ("MA90",) if quick else ANTIGENS
    # orientation of the variant string vs the published 1-indexed sites: compare additive
    # OLS fits with the published first-order terms
    pub_ma90 = load_ch65_coefs("MA90")
    okm = np.isfinite(Y["MA90"])
    beta, _ = ols(X[okm], -Y["MA90"][okm])
    first = np.array([pub_ma90[(t,)][0] for t in range(1, L + 1)])
    r_fwd = float(np.corrcoef(beta[1:], first)[0, 1])
    r_rev = float(np.corrcoef(beta[1:][::-1], first)[0, 1])
    forward = r_fwd >= r_rev
    site_of = (lambda t: t - 1) if forward else (lambda t: L - t)
    extras["CH65"] = dict(n_genotypes=int(X.shape[0]), L=L,
                          orientation=dict(corr_forward=r_fwd, corr_reverse=r_rev,
                                           published_site_t_is_variant_char=(
                                               "t-1 (left to right)" if forward else "16-t")),
                          complete_library=bool(len({tuple(r) for r in X}) == 2 ** L),
                          missing_phenotype={a: int(np.sum(~np.isfinite(Y[a]))) for a in ANTIGENS})
    # full library checks
    for k in ((2, 3) if quick else (2, 3, 4)):
        ds, rec = scan_binary(X, k, dict(regime="epistasis", dataset="CH65", subset="full_library",
                                         missing="none"))
        add(rec)
        for a in ants:
            ok = np.isfinite(Y[a])
            ds, rec = scan_binary(X[ok], k, dict(regime="epistasis", dataset=f"CH65_{a}",
                                                 subset="library_minus_missing_phenotype",
                                                 missing="none"))
            add(rec)
    trip = list(combinations(range(L), 3))
    pair = list(combinations(range(L), 2))
    for a in ants:
        pub = load_ch65_coefs(a)
        y = -Y[a]                                           # higher = tighter binding
        ref = {}
        for order, tl in ((2, pair), (3, trip)):
            m = {tuple(sorted(site_of(t) for t in key)): v for key, v in pub.items()
                 if len(key) == order}
            have = [t in m for t in tl]
            ref[order] = dict(coef=np.array([m[t][0] if t in m else 0.0 for t in tl]),
                              p=np.array([m[t][1] if t in m else 1.0 for t in tl]),
                              n_published=int(sum(have)), have=np.array(have, bool))
        ok = np.isfinite(y)
        beta, yhat = ols(X[ok], y[ok])
        resid_sd = float(np.std(y[ok] - yhat))
        se = SE[a].copy()
        se[~np.isfinite(se)] = np.nanmedian(se)
        rng = np.random.default_rng(args.seed + 17)
        ysim = np.full_like(y, np.nan)
        ysim[ok] = yhat + rng.normal(0.0, se[ok])
        floored = a in ("SI06", "G189E")
        if floored:
            ysim[ok] = np.maximum(ysim[ok], FLOOR_NEG_LOG10KD)
        extras[f"CH65_{a}"] = dict(
            n_published_terms_order2=ref[2]["n_published"], n_published_terms_order3=ref[3]["n_published"],
            additive_r2=float(1 - np.var(y[ok] - yhat) / np.var(y[ok])), additive_resid_sd=resid_sd,
            median_measurement_se=float(np.nanmedian(SE[a])),
            frac_at_floor=float(np.mean(y[ok] <= FLOOR_NEG_LOG10KD + 1e-9)),
            sim_frac_at_floor=float(np.mean(ysim[ok] <= FLOOR_NEG_LOG10KD + 1e-9)))
        sels = [(f"top{q}", q) for q in qs]
        if floored:
            sels.append(("binders", None))
        for name, q in sels:
            for src, yy in (("observed", y), ("additive_sim_measurement_se", ysim)):
                rng_s = np.random.default_rng(args.seed + 3)
                if q is None and src == "observed":
                    idx = np.flatnonzero(np.isfinite(yy) & (yy > FLOOR_NEG_LOG10KD + 1e-9))
                elif q is None:
                    # additive control of "binders": select the same fraction as observed
                    q_obs = float(np.mean(y[np.isfinite(y)] > FLOOR_NEG_LOG10KD + 1e-9))
                    idx = select_top(yy, q_obs, rng_s)
                else:
                    idx = select_top(yy, q, rng_s)
                Xs = X[idx]
                base = dict(regime="epistasis", dataset=f"CH65_{a}", subset=f"{src}:{name}",
                            missing="none", phenotype="-log10Kd", selection=name,
                            phenotype_source=src)
                for k in (2, 3):
                    ds, rec = scan_binary(Xs, k, base)
                    tl = pair if k == 2 else trip
                    sc = tuple_scores(ds, tl)
                    hv = ref[k]["have"]          # compare over the published terms only
                    sch = {kk: vv[hv] for kk, vv in sc.items()}
                    rec["vs_published"] = compare_rankers(sch, ref[k]["coef"][hv], ref[k]["p"][hv])
                    rec["site_freq"] = [float(x) for x in Xs.mean(axis=0)]
                    if k == 3:
                        o = np.argsort(-sc["g2"], kind="stable")[:5]
                        rec["top5_triples"] = [dict(sites_1idx=[int(s_) + 1 for s_ in tl[i]] if forward
                                                    else [L - int(s_) for s_ in tl[i]],
                                                    g2=float(sc["g2"][i]),
                                                    pub_coef=float(ref[3]["coef"][i]),
                                                    pub_p=float(ref[3]["p"][i])) for i in o]
                    add(rec)
                if not quick:
                    ds, rec = scan_binary(Xs, 4, base)
                    add(rec)

    # ------------------------------------------------------------------ eqFP611
    head, rows = read_csv_cols(EQFP_CSV)
    h = {n: i for i, n in enumerate(head)}
    pcols = [c for c in head if c.startswith("pos")]
    Xe = np.array([[int(r[h[c]]) for c in pcols] for r in rows], dtype=np.uint8)
    ye = np.array([_float(r[h["fitness"]]) for r in rows])
    Le = Xe.shape[1]
    wh = wh_coefficients(Xe, ye)
    okm = np.isfinite(ye)
    beta, yhat = ols(Xe[okm], ye[okm])
    resid_sd = float(np.std(ye[okm] - yhat))
    # no per-variant SE in this file: bracket the noise between none and the full additive
    # residual SD (the latter matches the observed phenotype variance)
    rng = np.random.default_rng(args.seed + 29)
    ysims = {"additive_sim_noise0": yhat.copy(),
             "additive_sim_noise_resid": yhat + rng.normal(0.0, resid_sd, size=yhat.size)}
    order_var = {}
    pc = np.array([bin(t).count("1") for t in range(1 << Le)])
    tot = float(np.sum(wh[1:] ** 2))
    for o in range(1, Le + 1):
        order_var[o] = float(np.sum(wh[pc == o] ** 2) / tot)
    top_terms = []
    for t in np.argsort(-np.abs(wh[1:]))[:15] + 1:
        top_terms.append(dict(sites_1idx=[j + 1 for j in range(Le) if (t >> j) & 1],
                              wh=float(wh[t])))
    extras["eqFP611"] = dict(n_genotypes=int(Xe.shape[0]), L=Le,
                             complete_library=bool(len({tuple(r) for r in Xe}) == 2 ** Le),
                             missing_phenotype=int(np.sum(~okm)),
                             additive_r2=float(1 - np.var(ye[okm] - yhat) / np.var(ye[okm])),
                             additive_resid_sd=resid_sd,
                             wh_variance_fraction_by_order=order_var,
                             top15_wh_terms=top_terms)
    for k in ((2, 3) if quick else (2, 3, 4)):
        ds, rec = scan_binary(Xe, k, dict(regime="epistasis", dataset="eqFP611",
                                          subset="full_library", missing="none"))
        add(rec)
    ks_e = (2, 3) if quick else (2, 3, 4)
    for q in qs:
        for src, yy in [("observed", ye)] + list(ysims.items()):
            idx = select_top(yy, q, np.random.default_rng(args.seed + 3))
            Xs = Xe[idx]
            for k in ks_e:
                base = dict(regime="epistasis", dataset="eqFP611", subset=f"{src}:top{q}",
                            missing="none", selection=f"top{q}", phenotype_source=src)
                ds, rec = scan_binary(Xs, k, base)
                tl = list(combinations(range(Le), k))
                sc = tuple_scores(ds, tl)
                coef = np.array([wh[sum(1 << j for j in t)] for t in tl])
                rec["vs_wh"] = compare_rankers(sc, coef)
                rec["site_participation_top20_g2"] = site_participation(tl, sc["g2"], Le)
                rec["site_participation_top20_wh"] = site_participation(tl, np.abs(coef), Le)
                add(rec)

    # ------------------------------------------------------------------ Tetrahymena
    temps = ("30C",) if quick else ("30C", "37C")
    reds_t = ("R/Y", "onehot") if quick else ("R/Y", "S/W", "M/K", "major_minor", "onehot")
    for temp in temps:
        if quick:
            break
        head, rows = read_csv_cols(TETRA_CSV.format(temp))
        h = {n: i for i, n in enumerate(head)}
        seqs = [r[h["sequences"]] for r in rows]
        yt = np.array([_float(r[h["fitness"]]) for r in rows])
        A = np.frombuffer("".join(seqs).encode(), dtype="S1").reshape(len(seqs), -1)
        Lt = A.shape[1]
        okt = np.isfinite(yt)
        # additive control in one-hot coding (3 dummies per site), noise 0 or residual SD
        D = np.column_stack([(A == b.encode()).astype(np.float64)[:, j] for j in range(Lt)
                             for b in "CGT"])
        beta, yhat = ols(D[okt], yt[okt])
        rsd = float(np.std(yt[okt] - yhat))
        rng = np.random.default_rng(args.seed + 41)
        ysims = {}
        for nm, sd in (("additive_sim_noise0", 0.0), ("additive_sim_noise_resid", rsd)):
            v = np.full_like(yt, np.nan)
            v[okt] = yhat + rng.normal(0.0, 1.0, size=yhat.size) * sd
            ysims[nm] = v
        ex = dict(n_sequences=len(seqs), L=Lt, missing_phenotype=int(np.sum(~okt)),
                  complete_library=bool(len(set(seqs)) == 4 ** Lt),
                  additive_onehot_r2=float(1 - np.var(yt[okt] - yhat) / np.var(yt[okt])),
                  additive_resid_sd=rsd)
        # reduced-encoding WH references (each reduced genotype = 4^8 / 2^8 sequences)
        whr = {}
        for red in ("R/Y", "S/W", "M/K"):
            cl = CLASS1_DNA[red]
            Xb = np.isin(A, np.array([c.encode() for c in cl], dtype="S1")).astype(np.uint8)
            whr[red] = (Xb, wh_coefficients(Xb[okt], yt[okt]))
            pcb = np.array([bin(t).count("1") for t in range(1 << Lt)])
            totb = float(np.sum(whr[red][1][1:] ** 2))
            ex[f"wh_variance_fraction_by_order_{red}"] = {
                o: float(np.sum(whr[red][1][pcb == o] ** 2) / totb) for o in range(1, Lt + 1)}
        extras[f"Tetrahymena_{temp}"] = ex
        for red in reds_t:
            for k in (2, 3, 4):
                ds, rec = scan_binary(A, k, dict(regime="epistasis", dataset=f"Tetrahymena_{temp}",
                                                 subset="full_library", missing="none"),
                                      reduction=red, alphabet="DNA")
                add(rec)
                ds, rec = scan_binary(A[okt], k, dict(regime="epistasis",
                                                      dataset=f"Tetrahymena_{temp}",
                                                      subset="library_minus_missing_phenotype",
                                                      missing="none"),
                                      reduction=red, alphabet="DNA")
                add(rec)
        for q in qs:
            for src, yy in [("observed", yt)] + list(ysims.items()):
                idx = select_top(yy, q, np.random.default_rng(args.seed + 3))
                As = A[idx]
                for red in reds_t:
                    for k in (2, 3, 4):
                        base = dict(regime="epistasis", dataset=f"Tetrahymena_{temp}",
                                    subset=f"{src}:top{q}", missing="none", selection=f"top{q}",
                                    phenotype_source=src)
                        ds, rec = scan_binary(As, k, base, reduction=red, alphabet="DNA")
                        if red in whr:
                            tl = list(combinations(range(Lt), k))
                            Xb = whr[red][0][idx]
                            dsb = hgsse.Dataset.from_numpy(Xb, alphabet="binary", reduction="native",
                                                           min_maf=0.0, compact=False)
                            sc = tuple_scores(dsb, tl)
                            coef = np.array([whr[red][1][sum(1 << j for j in t)] for t in tl])
                            rec["vs_wh_reduced"] = compare_rankers(sc, coef, top_n=10)
                        add(rec)

    out = dict(regime="epistasis", quick=quick, device=dev, seed=args.seed, thresholds=list(qs),
               min_maf=0.0, compact=False, datasets=extras, records=records,
               rejection_rate_source=("these scans are small: rej_asym/exact/local_* use every "
                                      "evaluated candidate (sample_is_all_candidates=True) unless "
                                      "the scan has more than 20000 candidates"),
               note=("where selection is applied there is true signal; rejection rates and "
                     "lambdas are then effect-size summaries, not calibration measures"),
               total_seconds=time.time() - T0)
    stem = "epistasis.quick" if quick else "epistasis"
    write_json(os.path.join(RESULTS_DIR, stem + ".json"), out)
    with open(os.path.join(RESULTS_DIR, stem + ".md"), "w") as f:
        f.write(render_md(jclean(out)))
    print(f"wrote {stem}.json/.md in {time.time() - T0:.1f} s")


CLASS1_DNA = {"R/Y": "CT", "S/W": "AT", "M/K": "GT"}
def _find(recs, **kw):
    out = [r for r in recs if all(r.get(k) == v for k, v in kw.items())]
    return out


def _one(recs, **kw):
    r = _find(recs, **kw)
    return r[0] if r else {}


def _f(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            return "–"
        if x == 0:
            return "0"
        if abs(x) >= 1000:
            return f"{x:.0f}"
        if abs(x) >= 100:
            return f"{x:.0f}"
        if abs(x) >= 10:
            return f"{x:.1f}"
        if abs(x) < 0.01:
            return f"{x:.4f}"
        return f"{x:.{nd}g}"
    return str(x)


def _bonf(r, key):
    v = r.get(key)
    if v is None:
        return "–"
    # a count equal to the number of retained hits is a lower bound when the retention cap
    # was reached; otherwise every qualifying candidate was retained
    sat = r.get("retained_saturated") and v == r.get("n_retained")
    return (">=" if sat else "") + str(v)


def _table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    for row in rows:
        s += "| " + " | ".join(_f(x) if not isinstance(x, str) else x for x in row) + " |\n"
    return s


def _rng(vals, nd=3):
    v = [x for x in vals if x is not None and isinstance(x, (int, float)) and math.isfinite(x)]
    if not v:
        return "–"
    lo, hi = min(v), max(v)
    return f"{_f(lo, nd)}–{_f(hi, nd)}" if lo != hi else _f(lo, nd)




def _cmp(r, key, ranker, field):
    v = (r.get(key) or {}).get(ranker) or {}
    return v.get(field)


def render_md(out):
    R = out["records"]
    D = out["datasets"]
    q = out["quick"]
    s = ["# HGSSE real-data validation — regime 5: published epistasis as positive controls\n"]
    if q:
        s.append("**QUICK RUN** (CH65 MA90 and eqFP611 only, thresholds "
                 f"{out['thresholds']}, k = 2–3). Numbers differ from the full run.\n")
    s.append(f"Generated by `validation/epistasis.py` (device `{out['device']}`, seed "
             f"{out['seed']}, {_f(out['total_seconds'])} s). All numbers are read from "
             f"`validation/results/{'epistasis.quick' if q else 'epistasis'}.json`.\n")
    s.append("## What is being compared\n")
    s.append("HGSSE's `g2` tests the k-way log-linear interaction in the **genotype "
             "distribution** of a set of samples. Here the samples are the genotypes of a "
             "selected subset of a combinatorial library (top fraction by phenotype, or "
             "binders). The published / reference coefficients are k-th order terms of a "
             "**regression of phenotype on genotype** over the whole library. Under threshold "
             "selection the two are related but not the same: thresholding a purely additive "
             "phenotype produces log-linear interactions of every order in the selected set, "
             "and a real phenotypic interaction need not produce one. Every selection is "
             "therefore repeated on an **additive model** of the phenotype (OLS fit of the "
             "first-order model) with added noise, thresholded identically: whatever `g2` "
             "reports there is a pure selection artefact. Noise: CH65 uses each variant's "
             "reported standard error (and the published floor of log10 Kd = −6 for SI06 and "
             "G189E); eqFP611 and Tetrahymena have no per-variant errors, so two levels "
             "bracket it: no noise, and noise with the full additive-residual SD (which "
             "matches the observed phenotype variance).\n")
    s.append("Scans: `Dataset.from_numpy(..., min_maf=0.0, compact=False)` so every site "
             "and every tuple is kept; `Topology.window(k, L−1)` = all k-subsets of sites. "
             "Rejection rates and λ use every candidate (small scans). Rank metrics: Spearman "
             "ρ between a score (g2, |co-information|, |parity|) and |coefficient| over all "
             "tuples of that order; AUC for the published Bonferroni-significant terms; "
             "precision of the score's top 20 among the 20 largest |coefficients|.\n")

    # ---- data
    s.append("## Data\n")
    rows = []
    if "CH65" in D:
        c = D["CH65"]
        rows.append(["CH65 (Phillips et al.)", c["n_genotypes"], c["L"], str(c["complete_library"]),
                     ", ".join(f"{a}: {n}" for a, n in c["missing_phenotype"].items()),
                     f"published site t = variant character {c['orientation']['published_site_t_is_variant_char']} "
                     f"(corr. of additive fit with published 1st-order terms {_f(c['orientation']['corr_forward'])} "
                     f"vs reversed {_f(c['orientation']['corr_reverse'])})"])
    if "eqFP611" in D:
        e = D["eqFP611"]
        rows.append(["eqFP611 (Poelwijk et al. 2019)", e["n_genotypes"], e["L"], str(e["complete_library"]),
                     str(e["missing_phenotype"]), f"additive R² {_f(e['additive_r2'])}"])
    for t in ("Tetrahymena_30C", "Tetrahymena_37C"):
        if t in D:
            e = D[t]
            rows.append([t + " (Soo et al. 2021)", e["n_sequences"], e["L"], str(e["complete_library"]),
                         str(e["missing_phenotype"]), f"additive (one-hot) R² {_f(e['additive_onehot_r2'])}"])
    s.append(_table(["library", "genotypes", "sites", "complete", "missing phenotype", "notes"], rows))
    rows = []
    for a in ("MA90", "SI06", "G189E"):
        e = D.get(f"CH65_{a}")
        if e:
            rows.append([a, e["n_published_terms_order2"], e["n_published_terms_order3"],
                         e["additive_r2"], e["additive_resid_sd"], e["median_measurement_se"],
                         e["frac_at_floor"], e["sim_frac_at_floor"]])
    if rows:
        s.append("\nCH65 per antigen (phenotype = −log10 Kd):\n")
        s.append(_table(["antigen", "published 2nd-order terms", "published 3rd-order terms",
                         "additive R²", "additive resid. SD", "median SE", "frac. at floor",
                         "frac. at floor (additive sim.)"], rows))

    # ---- null check
    s.append("\n## 1. Complete libraries are exact nulls\n")
    rows = []
    for r in R:
        if r["subset"] in ("full_library", "library_minus_missing_phenotype"):
            rows.append([r["dataset"], r["subset"], r.get("reduction"), r["k"], r["M"],
                         r.get("n_evaluated"), r.get("max_g2"), r.get("lambda_gc_sample"),
                         _bonf(r, "n_bonferroni_asym")])
    s.append(_table(["dataset", "rows", "reduction", "k", "M", "n_evaluated", "max G²",
                     "median G²/0.455", "Bonf."], rows))

    # ---- CH65
    if any(r["dataset"].startswith("CH65_") and ":" in r["subset"] for r in R):
        s.append("\n## 2. CH65: g2 of selected genotypes vs published coefficients\n")
        s.append("`obs` = observed phenotype, `add` = additive model + measurement noise. "
                 "ρ = Spearman(score, |published coefficient|) over the published terms of that "
                 "order; AUC for the published Bonferroni-significant terms; P@20 = precision "
                 "of the top-20 by g2 among the top-20 by |coefficient|.\n")
        rows = []
        for a in ("MA90", "SI06", "G189E"):
            for sel in [f"top{x}" for x in out["thresholds"]] + ["binders"]:
                for k in (2, 3):
                    ro = _one(R, dataset=f"CH65_{a}", subset=f"observed:{sel}", k=k)
                    ra = _one(R, dataset=f"CH65_{a}", subset=f"additive_sim_measurement_se:{sel}", k=k)
                    if not ro:
                        continue
                    vp = "vs_published"
                    rows.append([a, sel, k, ro["M"], ro.get("frac_unidentifiable"),
                                 _bonf(ro, "n_bonferroni_asym"), _bonf(ra, "n_bonferroni_asym"),
                                 _cmp(ro, vp, "g2", "spearman_vs_abs_coef"),
                                 _cmp(ra, vp, "g2", "spearman_vs_abs_coef"),
                                 _cmp(ro, vp, "coinfo", "spearman_vs_abs_coef"),
                                 _cmp(ro, vp, "parity", "spearman_vs_abs_coef"),
                                 _cmp(ro, vp, "g2", "auc_ref_sig"), _cmp(ra, vp, "g2", "auc_ref_sig"),
                                 _cmp(ro, vp, "g2", "precision_at_20_vs_top20_abs_coef"),
                                 _cmp(ra, vp, "g2", "precision_at_20_vs_top20_abs_coef"),
                                 (ro.get(vp) or {}).get("n_ref_bonferroni_sig")])
        s.append(_table(["antigen", "selection", "k", "M", "frac unident.", "Bonf obs", "Bonf add",
                         "ρ g2 obs", "ρ g2 add", "ρ coinfo obs", "ρ parity obs", "AUC g2 obs",
                         "AUC g2 add", "P@20 obs", "P@20 add", "# published sig."], rows))
        tr = _one(R, dataset="CH65_MA90", subset="observed:top0.25", k=3) or \
            _one(R, dataset="CH65_MA90", subset=f"observed:top{out['thresholds'][0]}", k=3)
        if tr.get("top5_triples"):
            s.append(f"\nTop-5 triples by g2, MA90, {tr['subset']} (1-indexed published sites):\n")
            s.append(_table(["sites", "G²", "published coef.", "published p"],
                            [[",".join(str(x) for x in t["sites_1idx"]), t["g2"], t["pub_coef"],
                              t["pub_p"]] for t in tr["top5_triples"]]))

    # ---- eqFP611
    if "eqFP611" in D:
        e = D["eqFP611"]
        s.append("\n## 3. eqFP611: g2 vs Walsh–Hadamard (background-averaged) coefficients\n")
        s.append("The reference is the exact Walsh–Hadamard transform of the complete 2^13 "
                 "library (computed here; the paper's supplementary coefficient tables were not "
                 "parsed). Share of phenotypic variance by WH order: " +
                 ", ".join(f"{o}: {_f(v)}" for o, v in list(e["wh_variance_fraction_by_order"].items())[:5]) +
                 ". Largest WH terms: " +
                 "; ".join("{" + ",".join(str(x) for x in t["sites_1idx"]) + "} " + _f(t["wh"])
                           for t in e["top15_wh_terms"][:8]) + ".\n")
        rows = []
        for sel in [f"top{x}" for x in out["thresholds"]]:
            for k in sorted({r["k"] for r in R if r["dataset"] == "eqFP611"}):
                ro = _one(R, dataset="eqFP611", subset=f"observed:{sel}", k=k)
                r0 = _one(R, dataset="eqFP611", subset=f"additive_sim_noise0:{sel}", k=k)
                rn = _one(R, dataset="eqFP611", subset=f"additive_sim_noise_resid:{sel}", k=k)
                if not ro:
                    continue
                rows.append([sel, k, ro["M"], ro.get("frac_unidentifiable"),
                             _bonf(ro, "n_bonferroni_asym"), _bonf(r0, "n_bonferroni_asym"),
                             _bonf(rn, "n_bonferroni_asym"),
                             _cmp(ro, "vs_wh", "g2", "spearman_vs_abs_coef"),
                             _cmp(r0, "vs_wh", "g2", "spearman_vs_abs_coef"),
                             _cmp(rn, "vs_wh", "g2", "spearman_vs_abs_coef"),
                             _cmp(ro, "vs_wh", "coinfo", "spearman_vs_abs_coef"),
                             _cmp(ro, "vs_wh", "parity", "spearman_vs_abs_coef"),
                             _cmp(ro, "vs_wh", "g2", "precision_at_20_vs_top20_abs_coef"),
                             " ".join(str(x) for x in ro.get("site_participation_top20_g2", [])),
                             " ".join(str(x) for x in ro.get("site_participation_top20_wh", []))])
        s.append(_table(["selection", "k", "M", "frac unident.", "Bonf obs", "Bonf add(0)",
                         "Bonf add(resid)", "ρ g2 obs", "ρ g2 add(0)", "ρ g2 add(resid)",
                         "ρ coinfo obs", "ρ parity obs", "P@20 obs",
                         "site counts in top-20 g2 tuples (sites 1..13)",
                         "site counts in top-20 |WH| tuples"], rows))

    # ---- Tetrahymena
    tets = [t for t in ("Tetrahymena_30C", "Tetrahymena_37C") if t in D]
    if tets:
        s.append("\n## 4. Tetrahymena ribozyme (4-letter sites): reductions\n")
        s.append("Reference for the binary reductions: Walsh–Hadamard coefficients of mean "
                 "fitness per reduced genotype (each of the 2^8 reduced genotypes covers 256 "
                 "sequences). ρ is over all C(8, k) tuples; P@10 = top-10 precision.\n")
        for t in tets:
            e = D[t]
            s.append(f"\n{t}: WH variance share by order (R/Y): " +
                     ", ".join(f"{o}: {_f(v)}" for o, v in list(e["wh_variance_fraction_by_order_R/Y"].items())[:5]) + "\n")
        rows = []
        for t in tets:
            for sel in [f"top{x}" for x in out["thresholds"]]:
                for red in ("R/Y", "S/W", "M/K", "major_minor", "onehot"):
                    for k in (2, 3, 4):
                        ro = _one(R, dataset=t, subset=f"observed:{sel}", reduction=red, k=k)
                        r0 = _one(R, dataset=t, subset=f"additive_sim_noise0:{sel}", reduction=red, k=k)
                        rn = _one(R, dataset=t, subset=f"additive_sim_noise_resid:{sel}", reduction=red, k=k)
                        if not ro:
                            continue
                        rows.append([t.replace("Tetrahymena_", ""), sel, red, k, ro["M"],
                                     ro.get("n_evaluated"), ro.get("lambda_gc_sample"),
                                     r0.get("lambda_gc_sample"), rn.get("lambda_gc_sample"),
                                     _bonf(ro, "n_bonferroni_asym"), _bonf(r0, "n_bonferroni_asym"),
                                     _bonf(rn, "n_bonferroni_asym"),
                                     _cmp(ro, "vs_wh_reduced", "g2", "spearman_vs_abs_coef"),
                                     _cmp(r0, "vs_wh_reduced", "g2", "spearman_vs_abs_coef"),
                                     _cmp(ro, "vs_wh_reduced", "g2", "precision_at_10_vs_top10_abs_coef")])
        s.append(_table(["T", "selection", "reduction", "k", "M", "n_eval", "λ obs", "λ add(0)",
                         "λ add(resid)", "Bonf obs", "Bonf add(0)", "Bonf add(resid)",
                         "ρ g2 obs", "ρ g2 add(0)", "P@10 obs"], rows))

    s.append(EPI_FINDINGS(out))
    return "\n".join(s) + "\n"


def EPI_FINDINGS(out):
    R = out["records"]
    D = out["datasets"]
    th = [f"top{x}" for x in out["thresholds"]]
    s = ["\n## Findings\n"]
    full = [r for r in R if r["subset"] == "full_library"]
    miss = [r for r in R if r["subset"] == "library_minus_missing_phenotype"]
    s.append(f"1. **Complete libraries are exact nulls.** All {len(full)} full-library scans "
             f"give max G² = {_rng([r.get('max_g2') for r in full])} (every table is "
             "balanced, so the k-way term is exactly zero and the scan agrees). Dropping the "
             "genotypes without a phenotype breaks the balance only slightly here: max G² "
             f"{_rng([r.get('max_g2') for r in miss])}, "
             f"{sum(r.get('n_bonferroni_asym') or 0 for r in miss)} Bonferroni hits over "
             f"{len(miss)} scans. Larger or phenotype-dependent dropout would not be harmless: "
             "it is itself a selection.\n")
    # CH65 3-way
    d_rho, d_auc, obs_rho, add_rho = [], [], [], []
    for a in ("MA90", "SI06", "G189E"):
        for sel in th + ["binders"]:
            ro = _one(R, dataset=f"CH65_{a}", subset=f"observed:{sel}", k=3)
            ra = _one(R, dataset=f"CH65_{a}", subset=f"additive_sim_measurement_se:{sel}", k=3)
            x, y = _cmp(ro, "vs_published", "g2", "spearman_vs_abs_coef"), _cmp(ra, "vs_published", "g2", "spearman_vs_abs_coef")
            if x is not None and y is not None:
                obs_rho.append(x)
                add_rho.append(y)
                d_rho.append(x - y)
            x, y = _cmp(ro, "vs_published", "g2", "auc_ref_sig"), _cmp(ra, "vs_published", "g2", "auc_ref_sig")
            if x is not None and y is not None:
                d_auc.append(x - y)
    if obs_rho:
        s.append(f"2. **CH65, 3rd order: g2 of the selected genotypes tracks the published "
                 f"coefficients, but a large part of that is a selection artefact.** Over the "
                 f"antigens and selections, ρ(g2, |published 3rd-order coefficient|) is "
                 f"{_rng(obs_rho, 2)} on observed phenotypes and {_rng(add_rho, 2)} on the "
                 f"additive control; the excess (observed − additive) is {_rng(d_rho, 2)} in ρ "
                 f"and {_rng(d_auc, 2)} in AUC for the published Bonferroni-significant terms. "
                 "The additive control gives positive ρ because sites with large main effects "
                 "both dominate the threshold-induced log-linear terms and carry the larger "
                 "published interaction coefficients. Only the excess over the additive "
                 "control is evidence that g2 sees phenotypic epistasis. The sign of z "
                 "agrees with the sign of the published coefficient only weakly "
                 "(signed ρ in the JSON, `spearman_signed_z_vs_coef`).\n")
    ma = [_one(R, dataset="CH65_MA90", subset=f"observed:{sel}", k=3) for sel in th]
    s.append("3. **Threshold dependence.** For MA90 (k = 3) as the threshold tightens "
             f"({', '.join(th)}): M = {', '.join(str(r.get('M')) for r in ma)}, unidentifiable "
             f"fraction {', '.join(_f(r.get('frac_unidentifiable')) for r in ma)}, ρ(g2) "
             f"{', '.join(_f(_cmp(r, 'vs_published', 'g2', 'spearman_vs_abs_coef')) for r in ma)}, "
             f"ρ(|parity|) {', '.join(_f(_cmp(r, 'vs_published', 'parity', 'spearman_vs_abs_coef')) for r in ma)}, "
             f"ρ(|coinfo|) {', '.join(_f(_cmp(r, 'vs_published', 'coinfo', 'spearman_vs_abs_coef')) for r in ma)}. "
             "Strict thresholds leave few samples and many empty cells, so g2 degrades first "
             "(unidentifiable tables score 0). Mild thresholds (top 25–50 %, or all binders) "
             "are where g2 agrees best with the regression coefficients. Co-information and "
             "parity rank at least as well as g2 for this task, but they are equally "
             "affected by the selection artefact (see the additive rows in the JSON) and "
             "carry no calibrated p-value.\n")
    if "eqFP611" in D:
        e = D["eqFP611"]
        r2 = [_one(R, dataset="eqFP611", subset=f"observed:{sel}", k=2) for sel in th]
        r3 = [_one(R, dataset="eqFP611", subset=f"observed:{sel}", k=3) for sel in th]
        a2 = [_one(R, dataset="eqFP611", subset=f"additive_sim_noise0:{sel}", k=2) for sel in th]
        top = e["top15_wh_terms"][:3]
        s.append(f"4. **eqFP611.** The phenotype is dominated by pairwise terms (WH variance "
                 f"share: order 1 {_f(e['wh_variance_fraction_by_order']['1'])}, order 2 "
                 f"{_f(e['wh_variance_fraction_by_order']['2'])}, order 3 "
                 f"{_f(e['wh_variance_fraction_by_order']['3'])}); the largest terms are "
                 + ", ".join("{" + ",".join(str(x) for x in t["sites_1idx"]) + "}" for t in top) +
                 f". At k = 2, ρ(g2, |WH|) is {', '.join(_f(_cmp(r, 'vs_wh', 'g2', 'spearman_vs_abs_coef')) for r in r2)} "
                 f"({', '.join(th)}) against {', '.join(_f(_cmp(r, 'vs_wh', 'g2', 'spearman_vs_abs_coef')) for r in a2)} "
                 "for the noise-free additive control, and the sites that dominate the top g2 "
                 "pairs are the sites of the dominant WH terms (site-count columns of the "
                 f"table). At k = 3, ρ is {', '.join(_f(_cmp(r, 'vs_wh', 'g2', 'spearman_vs_abs_coef')) for r in r3)}: "
                 "the sparse higher-order WH terms are not recovered, and at strict thresholds "
                 "the k = 3 ranking is driven by the strong pairwise structure among the same "
                 "sites rather than by 3rd-order WH terms. With noise equal to the additive "
                 "residual SD the additive control shows essentially no structure, because "
                 "the additive model explains little of this phenotype (R² "
                 f"{_f(e['additive_r2'])}).\n")
    tets = [t for t in ("Tetrahymena_30C", "Tetrahymena_37C") if t in D]
    if tets:
        lo, la = [], []
        for t in tets:
            for sel in th:
                for red in ("R/Y", "S/W", "M/K", "onehot"):
                    ro = _one(R, dataset=t, subset=f"observed:{sel}", reduction=red, k=3)
                    ra = _one(R, dataset=t, subset=f"additive_sim_noise0:{sel}", reduction=red, k=3)
                    if ro.get("lambda_gc_sample") is not None and ra.get("lambda_gc_sample") is not None:
                        lo.append(ro["lambda_gc_sample"])
                        la.append(ra["lambda_gc_sample"])
        rr = [_cmp(_one(R, dataset=t, subset=f"observed:{sel}", reduction=red, k=3),
                   "vs_wh_reduced", "g2", "spearman_vs_abs_coef")
              for t in tets for sel in th for red in ("R/Y", "S/W", "M/K")]
        s.append(f"5. **Tetrahymena.** Selected sets carry strong k = 3 structure in every "
                 f"reduction: median G²/0.455 over all triples {_rng(lo, 2)} for observed "
                 f"phenotypes against {_rng(la, 2)} for the noise-free additive control "
                 "(same selections, reductions R/Y, S/W, M/K, onehot). So the ribozyme's "
                 "higher-order genotype structure is mostly not a thresholding artefact. Its "
                 "relation to the reduced-encoding WH coefficients is weak (ρ "
                 f"{_rng(rr, 2)} at k = 3): collapsing 4 letters to 2 classes mixes "
                 "interactions of different sign (non-collapsibility), and the reduced WH "
                 "coefficients are averages over 256 sequences each.\n")
    s.append("\n## Recommendations\n")
    s.append("- Positive-control use of combinatorial libraries is sound only with an additive "
             "(or global-epistasis) control thresholded the same way; report the excess over "
             "that control, never the raw agreement.\n"
             "- Prefer mild selections (top 25–50 %, binders) for g2: strict thresholds leave "
             "sparse tables where g2 becomes unidentifiable and loses rank information.\n"
             "- In docs: state explicitly that `g2` on a selected subset measures interaction "
             "in the *selection*, which a purely additive phenotype produces at every order; "
             "it is not an estimate of regression epistasis.\n"
             "- Complete-library balance is a useful built-in sanity check (G² = 0 exactly).\n")
    s.append("\n## What could not be determined\n")
    s.append("- How much of the observed-minus-additive excess is true epistasis versus "
             "non-additivity of the measurement scale (global epistasis, the affinity floor): "
             "a monotone-nonlinear (global-epistasis) control was not fitted.\n"
             "- eqFP611 and Tetrahymena have no per-variant measurement errors here, so the "
             "additive control's noise level is bracketed, not matched.\n"
             "- CH65 SI06's published model has fewer terms (one site absent); comparisons "
             "use the published terms only.\n"
             "- The papers' own coefficient tables for eqFP611 (xlsx) were not parsed; the WH "
             "reference here is recomputed from the library.\n")
    return "".join(s)


if __name__ == "__main__":
    main()
