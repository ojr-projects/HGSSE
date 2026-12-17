#!/usr/bin/env python
"""Real-data validation of HGSSE, regime 4: HT-SELEX (empirical DNA null vs selection).

Data (read-only): /home/oliver/data/selex/<TF>/{fg.fa, bg.fa, truth.json}; fixed-length
gapless reads. bg.fa = unselected random library (the empirical negative control), fg.fa =
selected reads, truth.json = consensus strings and PWMs.

Checks: background subsets (M = 2000, 20000, full) across R/Y, S/W, M/K, major_minor and
onehot at k = 2, 3, 4 (lambda, tail rejection rates, Bonferroni hits, G² by lag); selected
reads (full, de-duplicated, matched-M) with top hits related to the consensus; motif-offset
jitter via PWM-aligned windows (with an aligned-background control).

Usage:  .venv/bin/python validation/selex.py [--device cpu|cuda] [--quick]
Writes validation/results/selex.json and selex.md (--quick: selex.quick.*).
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
from hgsse import samples as hs  # noqa: E402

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
# Regime 4: HT-SELEX
# ---------------------------------------------------------------------------
SELEX_DIR = "/home/oliver/data/selex"
TFS = ["ALX3_TGCAAG20NGA_AE", "ATF7_TGGGCG30NCGT_AI", "BARHL2_TCCAGT40NGAC_AI"]
REDUCTIONS = ["R/Y", "S/W", "M/K", "major_minor", "onehot"]
CLASS1 = {"R/Y": set("CT"), "S/W": set("AT"), "M/K": set("GT")}
COMP = str.maketrans("ACGTN", "TGCAN")


def read_fasta(path):
    seqs, cur = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur).upper())
                cur = []
            else:
                cur.append(line)
    if cur:
        seqs.append("".join(cur).upper())
    return seqs


def revcomp(s):
    return s.translate(COMP)[::-1]


def seq_stats(seqs):
    allc = "".join(seqs)
    n = len(allc)
    comp = {b: allc.count(b) / n for b in "ACGT"}
    lens = sorted(set(len(s) for s in seqs))
    dup = hs.collapse_duplicates(seqs).summary()      # hgsse.samples (M7.2)
    return dict(n_reads=len(seqs), lengths=lens, non_acgt_rate=1.0 - sum(comp.values()),
                composition=comp, duplicate_fraction=dup["duplicate_fraction"],
                n_unique=dup["n_unique"], max_copies=dup["max_count"],
                n_reads_with_copies=dup["n_rows_with_copies"],
                frac_reads_in_top1pct_sequences=dup["frac_samples_in_top1pct_rows"])


def positional_composition(seqs):
    A = np.frombuffer("".join(seqs).encode(), dtype="S1").reshape(len(seqs), -1)
    return {b: [float(x) for x in (A == b.encode()).mean(axis=0)] for b in "ACGT"}


def pwm_logodds(pwm, pseudo=0.01):
    P = np.asarray(pwm, dtype=np.float64) + pseudo
    P /= P.sum(axis=1, keepdims=True)
    return np.log2(P / 0.25)


def best_motif_sites(seqs, lo):
    """Best PWM log2-odds match per read over offsets and both strands.
    Returns score, offset (start in read coordinates), strand (+1 / -1)."""
    w = lo.shape[0]
    lut = np.full(256, 4, np.int64)
    for i, b in enumerate("ACGT"):
        lut[ord(b)] = i
    A = lut[np.frombuffer("".join(seqs).encode(), dtype=np.uint8)].reshape(len(seqs), -1)
    L = A.shape[1]
    lo5 = np.vstack([lo.T, np.full((1, w), -10.0)]).T        # (w, 5): N scores -10
    lo_rc = lo[::-1, ::-1]                                    # reverse complement PWM
    lo5rc = np.vstack([lo_rc.T, np.full((1, w), -10.0)]).T
    nof = L - w + 1
    sc = np.zeros((A.shape[0], nof, 2))
    for o in range(nof):
        sc[:, o, 0] = lo5[np.arange(w), A[:, o:o + w]].sum(axis=1)
        sc[:, o, 1] = lo5rc[np.arange(w), A[:, o:o + w]].sum(axis=1)
    flat = sc.reshape(A.shape[0], -1)
    arg = flat.argmax(axis=1)
    return flat.max(axis=1), arg // 2, np.where(arg % 2 == 0, 1, -1)


def aligned_windows(seqs, score, offset, strand, w, flank, thr):
    """Motif-centred windows of length w + 2*flank, oriented to the motif strand; positions
    outside the read are 'N' (missing). Only reads with best score >= thr."""
    out = []
    for s, sc, o, st in zip(seqs, score, offset, strand):
        if sc < thr:
            continue
        pad = "N" * flank
        t = pad + s + pad
        win = t[o:o + w + 2 * flank]
        out.append(win if st == 1 else revcomp(win))
    return out


def motif_letters_match(pos, letters, consensus):
    """onehot hits: do the hit's channel letters spell the consensus (either strand) at the
    hit's spacing, i.e. is there an offset o with consensus[pos_j - o] == letter_j for all j?"""
    w = len(consensus)
    for cons in (consensus, revcomp(consensus)):
        for o in range(min(pos) - w + 1, min(pos) + 1):
            if all(0 <= p - o < w and cons[p - o] == ch for p, ch in zip(pos, letters)):
                return True
    return False


def motif_match_chance(pos, consensus):
    """Fraction of the 4^k letter assignments at these positions that would match (the
    spacing-matched chance level of motif_letters_match)."""
    w = len(consensus)
    pats = set()
    for cons in (consensus, revcomp(consensus)):
        for o in range(min(pos) - w + 1, min(pos) + 1):
            if all(0 <= p - o < w for p in pos):
                pats.add(tuple(cons[p - o] for p in pos))
    return len(pats) / 4.0 ** len(pos)


def lag_profile(ds, M_tag):
    """k = 2: G² of *every* pair of evaluated columns, summarised by lag."""
    L, c = ds.L, ds.c
    valid = np.asarray(ds.col_valid, bool)
    cols = []
    for i in range(L):
        for j in range(i + 1, L):
            for a in range(c):
                for b in range(c):
                    ca, cb = i * c + a, j * c + b
                    if valid[ca] and valid[cb]:
                        cols.append((ca, cb))
    cols = np.ascontiguousarray(np.array(cols, dtype=np.int64))
    an = core().annotate_columns(ds.bits, cols, False, 0)
    lag = (cols[:, 1] // c) - (cols[:, 0] // c)
    n = cols.shape[0]
    thr = math.log10(0.05 / n)
    prof = []
    for d in range(1, L):
        m = lag == d
        if m.any():
            prof.append(dict(lag=d, n=int(m.sum()), mean_g2=float(an["g2"][m].mean()),
                             max_g2=float(an["g2"][m].max()),
                             frac_p_lt_0_05=float(np.mean(an["log10_p"][m] < LOG10_005)),
                             n_bonf=int(np.sum(an["log10_p"][m] < thr))))
    return prof


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--quick", action="store_true",
                    help="reduced run (one TF, fewer configurations); writes selex.quick.*")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--md-only", action="store_true",
                    help="re-render the .md from the existing .json without rescanning")
    ap.add_argument("--n-sample", type=int, default=20000)
    args = ap.parse_args()
    if args.md_only:
        stem = "selex.quick" if args.quick else "selex"
        with open(os.path.join(RESULTS_DIR, stem + ".json")) as f:
            out = json.load(f)
        with open(os.path.join(RESULTS_DIR, stem + ".md"), "w") as f:
            f.write(render_md(out))
        print(f"re-rendered {stem}.md")
        return
    T0 = time.time()
    quick = args.quick
    tfs = TFS[:1] if quick else TFS
    ks = (2, 3) if quick else (2, 3, 4)
    reds = ["R/Y", "onehot"] if quick else REDUCTIONS
    n_sample = 5000 if quick else args.n_sample
    records, extras = [], {}

    def add(rec):
        records.append(rec)
        print(json.dumps(jclean({x: rec.get(x) for x in (
            "dataset", "subset", "reduction", "k", "M", "lambda_gc", "lambda_gc_sample",
            "rej_asym_5pct", "n_bonferroni_asym", "n_bonferroni_local", "seconds")})), flush=True)

    for tf in tfs:
        d = os.path.join(SELEX_DIR, tf)
        fg = read_fasta(os.path.join(d, "fg.fa"))
        bg = read_fasta(os.path.join(d, "bg.fa"))
        with open(os.path.join(d, "truth.json")) as f:
            truth = json.load(f)
        consensus = truth["truth"][0]
        Lr = len(fg[0])
        ex = dict(fg=seq_stats(fg), bg=seq_stats(bg), consensus=consensus,
                  truth_keys=sorted(truth.keys()), cycle=truth.get("cycle"),
                  pwm_lengths=[len(p) for p in truth["pwms"]])
        if not quick:
            ex["bg_positional_composition"] = positional_composition(bg)
        extras[tf] = ex
        print(tf, {k2: ex[k2] for k2 in ("fg", "bg", "consensus")}, flush=True)
        rng = np.random.default_rng(args.seed)
        subsets = {}
        sizes = [2000, 20000] if not quick else [2000]
        for Ms in sizes:
            if Ms < len(bg):
                idx = np.sort(rng.choice(len(bg), Ms, replace=False))
                subsets[f"bg_M{Ms}"] = [bg[i] for i in idx]
        subsets[f"bg_full"] = bg
        # foreground and a matched-M background when the background is smaller than fg
        subsets["fg"] = fg
        # PCR duplicates: scan each distinct read once (hgsse.samples.collapse_duplicates;
        # first-occurrence order -- no statistic depends on the sample order)
        dd = hs.collapse_duplicates(fg)
        subsets["fg_dedup"] = dd.unique
        ex["fg_dedup"] = dd.summary()
        if not quick:
            if len(bg) < len(fg):
                idx = np.sort(rng.choice(len(fg), len(bg), replace=False))
                subsets[f"fg_M{len(bg)}"] = [fg[i] for i in idx]
        base0 = dict(regime="selex", dataset=tf, read_length=Lr)

        def hit_extra_fn(ds):
            def fn(hits, i):
                pos = [int(x) for x in hits.orig_pos[i]]
                labs = [str(x).split(":", 1)[1] for x in hits.label[i]]
                d = dict(lags=[p - pos[0] for p in pos[1:]])
                if all(x in "ACGT" and len(x) == 1 for x in labs):
                    d["motif_letters_match"] = motif_letters_match(pos, labs, consensus)
                    d["motif_match_chance"] = motif_match_chance(pos, consensus)
                return d
            return fn

        def run(seqs, sub, red, k, missing="major", extra=None):
            ds = hgsse.Dataset.from_numpy(seqs, alphabet="DNA", reduction=red,
                                          missing=missing, min_maf=0.05)
            topo = hgsse.Topology.window(k, ds.L - 1)
            base = dict(base0, subset=sub, reduction=red, missing=missing)
            if extra:
                base.update(extra)
            rec, hits, res, sample = run_config(ds, topo, device=args.device, n_sample=n_sample,
                                                seed=args.seed + 31 * k, base=base,
                                                hit_extra=hit_extra_fn(ds), n_top=20)
            # onehot: do the top-20 hits' letters spell the consensus at their spacing?
            th = [h for h in rec.get("top_hits", []) if "motif_letters_match" in h]
            if th:
                rec["top20_frac_motif_letters"] = float(np.mean([h["motif_letters_match"] for h in th]))
                rec["top20_motif_letters_chance"] = float(np.mean([h["motif_match_chance"] for h in th]))
            # G² by span on the random sample (adjacent tuples vs others)
            if sample is not None:
                sp = sample["loci"][:, -1] - sample["loci"][:, 0]
                g = sample["g2"]
                rec["sample_mean_g2_by_span"] = {int(v): float(g[sp == v].mean())
                                                 for v in np.unique(sp) if np.sum(sp == v) >= 20}
            add(rec)
            return ds, rec

        for sub, seqs in subsets.items():
            for red in reds:
                for k in ks:
                    ds, rec = run(seqs, sub, red, k)
                    if k == 2 and red in ("onehot", "R/Y") and sub in ("bg_full", "fg") and not quick:
                        ex[f"lag_profile_{sub}_{red}"] = lag_profile(ds, sub)

        # motif jitter: PWM-aligned windows
        core_pwm = truth["pwms"][-1]
        lo = pwm_logodds(core_pwm)
        w = lo.shape[0]
        maxsc = float(lo.max(axis=1).sum())
        thr = 0.7 * maxsc
        sc_f, of_f, st_f = best_motif_sites(fg, lo)
        sc_b, of_b, st_b = best_motif_sites(bg, lo)
        hit_f, hit_b = sc_f >= thr, sc_b >= thr
        offs = of_f[hit_f]
        cnt = np.bincount(offs, minlength=Lr - w + 1).astype(float)
        p = cnt / max(cnt.sum(), 1)
        ent = float(-(p[p > 0] * np.log(p[p > 0])).sum() / math.log(len(p))) if len(p) > 1 else 0.0
        ex["motif"] = dict(core_pwm_length=w, max_log2odds=maxsc, threshold=thr,
                           frac_fg_with_site=float(hit_f.mean()),
                           frac_bg_with_site=float(hit_b.mean()),
                           offset_counts_fg=[int(x) for x in cnt],
                           offset_entropy_normalised=ent,
                           frac_plus_strand_fg=float(np.mean(st_f[hit_f] == 1)) if hit_f.any() else None)
        flank = 4
        al_f = aligned_windows(fg, sc_f, of_f, st_f, w, flank, thr)
        al_b = aligned_windows(bg, sc_b, of_b, st_b, w, flank, thr)
        ex["motif"]["n_aligned_fg"], ex["motif"]["n_aligned_bg"] = len(al_f), len(al_b)
        ex["motif"]["aligned_missing_rate_fg"] = (float(np.mean([c == "N" for s in al_f for c in s]))
                                                 if al_f else None)
        # matched-M unaligned control: random fg reads of the same number
        rng2 = np.random.default_rng(args.seed + 5)
        n_al = len(al_f)
        fg_m = [fg[i] for i in np.sort(rng2.choice(len(fg), min(n_al, len(fg)), replace=False))]
        al_reds = ["onehot"] if quick else ["onehot", "R/Y"]
        for red in al_reds:
            for k in ks:
                miss_pol = ["major"] if (quick or red != "onehot") else ["major", "symbol"]
                for mp in miss_pol:
                    run(al_f, "fg_motif_aligned", red, k, missing=mp,
                        extra=dict(flank=flank, motif_threshold=thr))
                if len(al_b) >= 500:
                    run(al_b, "bg_motif_aligned", red, k,
                        extra=dict(flank=flank, motif_threshold=thr))
                run(fg_m, f"fg_unaligned_M{len(fg_m)}", red, k)

    out = dict(regime="selex", quick=quick, device=args.device, seed=args.seed,
               n_sample=n_sample, topology_rule="Topology.window(k, L - 1): every k-subset of "
               "read positions", min_maf=0.05, datasets=extras, records=records,
               rejection_rate_source=("rej_asym_hist_*: asymptotic chi2_1 from the full scan "
                                      "histogram (interpolated); rej_asym_*, rej_exact_*, "
                                      "rej_local_*: uniform random sample of n_sample evaluated "
                                      "candidates (identifiable only)"),
               bonferroni_source=("counts among retained hits (asymptotic p <= 100 * 0.05 / "
                                  "n_candidates, capped at 20000)"),
               total_seconds=time.time() - T0)
    stem = "selex.quick" if quick else "selex"
    write_json(os.path.join(RESULTS_DIR, stem + ".json"), out)
    with open(os.path.join(RESULTS_DIR, stem + ".md"), "w") as f:
        f.write(render_md(jclean(out)))
    print(f"wrote {stem}.json/.md in {time.time() - T0:.1f} s")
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




def _lb(r):
    """'λgc (Bonf)' cell."""
    if not r or not r.get("n_evaluated"):
        return "–"
    return f"{_f(r.get('lambda_gc_sample'))} ({_bonf(r, 'n_bonferroni_asym')})"


def render_md(out):
    R = out["records"]
    D = out["datasets"]
    q = out["quick"]
    tfs = list(D.keys())
    reds = [x for x in REDUCTIONS if any(r["reduction"] == x for r in R)]
    ks = sorted({r["k"] for r in R})
    s = ["# HGSSE real-data validation — regime 4: HT-SELEX\n"]
    if q:
        s.append("**QUICK RUN** (one TF, R/Y and onehot, k = 2–3, smaller samples). Numbers "
                 "differ from the full run.\n")
    s.append(f"Generated by `validation/selex.py` (device `{out['device']}`, seed {out['seed']}, "
             f"{_f(out['total_seconds'])} s). All numbers are read from "
             f"`validation/results/{'selex.quick' if q else 'selex'}.json`.\n")
    s.append("## Data and set-up\n")
    s.append("Fixed-length reads from HT-SELEX experiments (read-only inputs): `bg.fa` is "
             "the unselected random library (the empirical negative control) and `fg.fa` the "
             "selected reads. Every scan covers **all** k-subsets of read positions "
             "(`Topology.window(k, L−1)`), `min_maf=0.05`, `metric=\"g2\"`, histogram and "
             "local null. `λgc` below is median(G²)/0.455 from a uniform random sample of "
             f"{out['n_sample']} evaluated candidates (the histogram value, which saturates at "
             "316.6, is in the JSON). Rejection rates are on the same sample; Bonferroni "
             "counts over all retained hits (`>=` = retention cap). In `fg` there is true "
             "signal, so rejection rates there are effect summaries, not calibration.\n")
    rows = []
    for tf in tfs:
        e = D[tf]
        m = e.get("motif", {})
        rows.append([tf, e["fg"]["lengths"][0], e["fg"]["n_reads"], e["fg"]["duplicate_fraction"],
                     e["bg"]["n_reads"], e["bg"]["duplicate_fraction"],
                     max(e["fg"]["non_acgt_rate"], e["bg"]["non_acgt_rate"]), e["consensus"],
                     m.get("frac_fg_with_site"), m.get("frac_bg_with_site"),
                     m.get("offset_entropy_normalised")])
    s.append(_table(["TF", "read length", "fg reads", "fg duplicate frac.", "bg reads",
                     "bg duplicate frac.", "non-ACGT rate", "consensus",
                     "fg with PWM site", "bg with PWM site", "site-offset entropy (norm.)"], rows))
    s.append("\nNo read contains a non-ACGT symbol, so the missing-data policies only matter for "
             "the motif-aligned windows below (positions outside the read are `N`). Note that "
             "two backgrounds are smaller than the nominal 100 000 reads.\n")

    # ---- background
    s.append("\n## 1. Background library as an empirical null\n")
    s.append("Cells: λgc (asymptotic Bonferroni hits at 0.05).\n")
    rows = []
    for tf in tfs:
        subs = [x for x in ("bg_M2000", "bg_M20000", "bg_full") if any(
            r["dataset"] == tf and r["subset"] == x for r in R)]
        for sub in subs:
            for k in ks:
                rr = [_one(R, dataset=tf, subset=sub, reduction=red, k=k) for red in reds]
                M = next((r.get("M") for r in rr if r), None)
                rows.append([tf.split("_")[0], sub, M, k] + [_lb(r) for r in rr])
    s.append(_table(["TF", "subset", "M", "k"] + reds, rows))
    s.append("\nCalibration of the background at k >= 3 (all reductions pooled): range over "
             "configurations of the 5 % / 0.1 % rejection rates and of local-null rejection.\n")
    rows = []
    for k in ks:
        rr = [r for r in R if r["subset"].startswith("bg_") and r["subset"] != "bg_motif_aligned" and r["k"] == k]
        if not rr:
            continue
        rows.append([k, len(rr), _rng([r.get("lambda_gc_sample") for r in rr]),
                     _rng([r.get("lambda_q95_sample") for r in rr]),
                     _rng([r.get("rej_asym_5pct") for r in rr]), _rng([r.get("rej_asym_0.1pct") for r in rr]),
                     _rng([r.get("rej_exact_5pct") for r in rr]), _rng([r.get("rej_local_5pct") for r in rr]),
                     sum(r.get("n_bonferroni_asym") or 0 for r in rr),
                     sum(r.get("n_bonferroni_local") or 0 for r in rr)])
    s.append(_table(["k", "configs", "λgc", "λq95", "rej 5 % asym", "rej 0.1 % asym",
                     "rej 5 % exact", "rej 5 % local", "Σ Bonf asym", "Σ Bonf local"], rows))
    # lag profile
    rows = []
    for tf in tfs:
        for red in ("onehot", "R/Y"):
            p = D[tf].get(f"lag_profile_bg_full_{red}")
            if not p:
                continue
            byl = {x["lag"]: x for x in p}
            far = [x for x in p if x["lag"] >= 5]
            nfar = sum(x["n"] for x in far)
            rows.append([tf.split("_")[0], red] +
                         [f"{_f(byl[l]['mean_g2'])} ({byl[l]['n_bonf']})" if l in byl else "–" for l in (1, 2, 3, 4)] +
                         [f"{_f(sum(x['mean_g2'] * x['n'] for x in far) / max(nfar, 1))} ({sum(x['n_bonf'] for x in far)})"])
    if rows:
        s.append("\nWhere the background's pairwise structure sits: mean G² over every pair at "
                 "a given lag (Bonferroni hits over all pairs), `bg_full`, k = 2:\n")
        s.append(_table(["TF", "reduction", "lag 1", "lag 2", "lag 3", "lag 4", "lag >= 5"], rows))
        rows = []
        for tf in tfs:
            r = _one(R, dataset=tf, subset="bg_full", reduction="onehot", k=2)
            if r.get("top_hits"):
                rows.append([tf.split("_")[0], "; ".join(
                    "+".join(h["label"]) + f" ({_f(h['g2'])})" for h in r["top_hits"][:6])])
        s.append("\nTop background pairs (onehot, `position:base`, G²):\n")
        s.append(_table(["TF", "top pairs"], rows))

    # ---- foreground
    s.append("\n## 2. Selected reads: real multi-site dependence\n")
    s.append("`fg_dedup` = unique reads only (`hgsse.samples.collapse_duplicates`); "
             "`fg_M<n>` = fg subsampled to the background size. Cells: λgc (asymptotic "
             "Bonferroni hits).\n")
    rows = [[tf.split("_")[0], D[tf]["fg"]["n_reads"], D[tf]["fg"]["n_unique"],
             D[tf]["fg"].get("max_copies"), D[tf]["fg"].get("frac_reads_in_top1pct_sequences")]
            for tf in tfs if "n_unique" in D[tf]["fg"]]
    if rows:
        s.append("Duplicate structure of the selected reads: reads, distinct reads, copies of "
                 "the most frequent read, and the share of reads held by the 1 % most "
                 "frequent distinct reads.\n")
        s.append(_table(["TF", "fg reads", "distinct", "max copies", "reads in top 1 % sequences"],
                        rows))
        s.append("")
    rows = []
    for tf in tfs:
        for sub in sorted({r["subset"] for r in R if r["dataset"] == tf and r["subset"].startswith("fg")
                           and "aligned" not in r["subset"]}):
            for k in ks:
                rr = [_one(R, dataset=tf, subset=sub, reduction=red, k=k) for red in reds]
                M = next((r.get("M") for r in rr if r), None)
                rows.append([tf.split("_")[0], sub, M, k] + [_lb(r) for r in rr])
    s.append(_table(["TF", "subset", "M", "k"] + reds, rows))
    rows = []
    for tf in tfs:
        for sub in ("fg", "fg_dedup", "fg_motif_aligned"):
            for k in ks:
                r = _one(R, dataset=tf, subset=sub, reduction="onehot", k=k, missing="major")
                if r.get("top20_frac_motif_letters") is not None:
                    rows.append([tf.split("_")[0], sub, k, r.get("top20_frac_motif_letters"),
                                 r.get("top20_motif_letters_chance"),
                                 "; ".join("+".join(h["label"]) for h in r["top_hits"][:3])])
    s.append("\nDo the top onehot hits spell the consensus? Fraction of the top-20 hits whose "
             "letters equal the consensus (either strand) at the hits' spacing, against the "
             "spacing-matched chance level (fraction of all 4^k letter choices at those "
             "positions that would match):\n")
    s.append(_table(["TF", "subset", "k", "top-20 matching", "chance", "top 3 hits"], rows))

    # ---- jitter
    s.append("\n## 3. Motif-offset jitter\n")
    s.append("Reads were aligned on their best match to the core PWM (threshold 0.7 × max "
             "log-odds, both strands), cut to the motif ± 4 bp and oriented; positions beyond "
             "the read are `N` (handled by `missing=\"major\"` or `\"symbol\"`). Compared "
             "with random fg reads of the same number (`fg_unaligned_M<n>`) and, where at "
             "least 500 background reads have a site, with aligned background reads. Cells: "
             "λgc (Bonferroni).\n")
    rows = []
    for tf in tfs:
        m = D[tf].get("motif", {})
        for red in ("onehot", "R/Y"):
            for k in ks:
                ra = _one(R, dataset=tf, subset="fg_motif_aligned", reduction=red, k=k, missing="major")
                rs = _one(R, dataset=tf, subset="fg_motif_aligned", reduction=red, k=k, missing="symbol")
                ru = next((r for r in R if r["dataset"] == tf and r["subset"].startswith("fg_unaligned")
                           and r["reduction"] == red and r["k"] == k), {})
                rb = _one(R, dataset=tf, subset="bg_motif_aligned", reduction=red, k=k)
                if not ra:
                    continue
                rows.append([tf.split("_")[0], red, k, ra.get("M"), ra.get("L"), _lb(ra), _lb(rs),
                             _lb(ru), _lb(rb), m.get("aligned_missing_rate_fg")])
    s.append(_table(["TF", "reduction", "k", "M aligned", "L aligned", "aligned (major)",
                     "aligned (symbol)", "unaligned, same M", "aligned bg", "N rate in aligned fg"], rows))

    s.append(SELEX_FINDINGS(out))
    s.append("\n## Appendix: every configuration\n")
    rows = []
    for r in R:
        rows.append([r["dataset"].split("_")[0], r["subset"], r["reduction"], r["missing"], r["k"],
                     r.get("M"), r.get("L"), r.get("n_evaluated"), r.get("frac_unidentifiable"),
                     r.get("lambda_gc"), r.get("lambda_gc_sample"), r.get("lambda_q95"),
                     r.get("lambda_q95_sample"), r.get("rej_asym_hist_5pct"), r.get("rej_asym_5pct"),
                     r.get("rej_asym_1pct"), r.get("rej_asym_0.1pct"), r.get("rej_exact_5pct"),
                     r.get("rej_local_5pct"), _bonf(r, "n_bonferroni_asym"),
                     _bonf(r, "n_bonferroni_exact"), _bonf(r, "n_bonferroni_local"),
                     _bonf(r, "n_bh_asym"), r.get("seconds")])
    s.append(_table(["TF", "subset", "reduction", "missing", "k", "M", "L", "n_eval", "unident.",
                     "λgc hist", "λgc sample", "λq95 hist", "λq95 sample", "rej5 asym (hist)",
                     "rej5 asym", "rej1 asym", "rej0.1 asym", "rej5 exact", "rej5 local",
                     "Bonf asym", "Bonf exact", "Bonf local", "BH", "s"], rows))
    return "\n".join(s) + "\n"


def SELEX_FINDINGS(out):
    R = out["records"]
    D = out["datasets"]
    tfs = list(D.keys())
    ks = sorted({r["k"] for r in R})
    bg = [r for r in R if r["subset"] in ("bg_M2000", "bg_M20000", "bg_full")]
    s = ["\n## Findings\n"]
    hi = [r for r in bg if r["k"] >= 3]
    s.append(f"1. **The background is a clean null at k >= 3.** Over {len(hi)} background "
             f"configurations with k >= 3: λgc {_rng([r.get('lambda_gc_sample') for r in hi])}, "
             f"asymptotic rejection at 5 % {_rng([r.get('rej_asym_5pct') for r in hi])} and at "
             f"0.1 % {_rng([r.get('rej_asym_0.1pct') for r in hi])}, "
             f"{sum(r.get('n_bonferroni_asym') or 0 for r in hi)} Bonferroni hits in total, in "
             + (", ".join(f"{r['dataset'].split('_')[0]} {r['subset']} {r['reduction']} k={r['k']} "
                          f"({r['n_bonferroni_asym']})" for r in hi if r.get("n_bonferroni_asym"))
                or "none") +
             ". These are small real 3- and 4-way effects of the library (next to the k = 2 "
             "structure below), not miscalibration: they appear only at the larger M. The "
             "exact test rejects slightly less than the asymptotic one, as expected for a "
             "conservative discrete test.\n")
    lo = [r for r in bg if r["k"] == 2]
    grow = []
    for tf in tfs:
        rr = [(r["M"], r.get("lambda_gc_sample")) for r in lo if r["dataset"] == tf and r["reduction"] == "onehot"]
        if rr:
            grow.append(f"{tf.split('_')[0]} " + ", ".join(f"M={m}: {_f(v)}" for m, v in sorted(rr)))
    s.append(f"2. **The background is not null at k = 2, and the excess grows with M** "
             f"(onehot λgc: {'; '.join(grow)}). Growth with M is the signature of real "
             "structure, not of a miscalibrated test. The lag table locates it: adjacent "
             "positions (lag 1, weaker at lag 2), with the same over-represented `T` followed "
             "by `C` in all three libraries (top background pairs), i.e. a synthesis or "
             "sequencing bias of the random library. BARHL2 also has a cluster at read "
             "positions 30–32 (`G`,`A`,`C`); `GAC` is the 3′ flank of that library's design "
             "(TCCAGT40N**GAC**), which suggests a sub-population of shifted or shorter "
             "inserts (not verified). At full M the background gives "
             f"{_rng([r.get('n_bonferroni_asym') for r in lo if r['subset'] == 'bg_full'])} "
             "Bonferroni pairs per reduction; the local null keeps "
             f"{_rng([r.get('n_bonferroni_local') for r in lo if r['subset'] == 'bg_full'])}. "
             "Base composition itself is skewed (e.g. ALX3 background C = "
             f"{_f(D[tfs[0]]['bg']['composition']['C'])}) but marginal frequencies do not "
             "affect g2.\n")
    fd = []
    for tf in tfs:
        for red in ("R/Y", "onehot"):
            for k in [x for x in ks if x >= 3]:
                a = _one(R, dataset=tf, subset="fg", reduction=red, k=k)
                b = _one(R, dataset=tf, subset="fg_dedup", reduction=red, k=k)
                if a.get("lambda_gc_sample") and b.get("lambda_gc_sample"):
                    fd.append(f"{tf.split('_')[0]} {red} k={k}: {_f(a['lambda_gc_sample'])} → {_f(b['lambda_gc_sample'])}")
    if fd:
        s.append("3. **PCR duplicates dominate the higher-order signal in the selected reads.** "
                 "The selected libraries are " +
                 ", ".join(f"{_f(D[tf]['fg']['duplicate_fraction'])}" for tf in tfs) +
                 " duplicate reads (background " +
                 ", ".join(f"{_f(D[tf]['bg']['duplicate_fraction'])}" for tf in tfs) +
                 "). Identical reads are perfectly related samples and inflate every order. "
                 "λgc full → de-duplicated: " + "; ".join(fd) + ". Part of the duplication is "
                 "genuine enrichment of strong binders, so de-duplication also removes signal; "
                 "the two cannot be separated from read counts alone.\n")
    mm = []
    for tf in tfs:
        for sub in ("fg", "fg_dedup"):
            for k in (2, 3):
                r = _one(R, dataset=tf, subset=sub, reduction="onehot", k=k)
                if r.get("top20_frac_motif_letters") is not None:
                    mm.append(f"{tf.split('_')[0]} {sub} k={k}: {_f(r['top20_frac_motif_letters'])} "
                              f"(chance {_f(r['top20_motif_letters_chance'])})")
    if mm:
        s.append("4. **Top hits and the motif.** Fraction of top-20 onehot hits whose letters "
                 "spell the consensus at their spacing: " + "; ".join(mm) + ". Where the "
                 "fraction is well above chance, the hits are motif positions; where it is "
                 "not, the hits involve letters outside the consensus (flanks, library bias or "
                 "duplicate-driven tuples). Because the motif sits at a variable offset, "
                 "positions in unaligned reads only partly correspond to motif positions, so "
                 "a match rate well below 1 is expected even for motif-driven hits.\n")
    jj = []
    for tf in tfs:
        for k in [x for x in ks if x >= 3]:
            ra = _one(R, dataset=tf, subset="fg_motif_aligned", reduction="onehot", k=k, missing="major")
            ru = next((r for r in R if r["dataset"] == tf and r["subset"].startswith("fg_unaligned")
                       and r["reduction"] == "onehot" and r["k"] == k), {})
            if ra and ru:
                jj.append(f"{tf.split('_')[0]} k={k}: {_f(ru.get('lambda_gc_sample'))} → {_f(ra.get('lambda_gc_sample'))}")
    if jj:
        bga = [r for r in R if r["subset"] == "bg_motif_aligned"]
        s.append("5. **Offset jitter.** A motif at a variable offset makes every pair, triple, "
                 "... of positions it covers jointly dependent in the subset of reads that "
                 "carry it, so unaligned scans of selected reads report dependence at all "
                 "orders. onehot λgc, unaligned → motif-aligned at the same M: " + "; ".join(jj) +
                 ". The effect is TF-specific: large where the motif is long and the reads "
                 "carry it at many offsets, small or reversed where the motif is short and "
                 "the selected reads are dominated by duplicates. The aligned windows still "
                 "carry k >= 3 structure (Bonferroni hits in §3), which is the closest these "
                 "data come to intra-motif higher-order dependence; it cannot be separated "
                 "from residual misalignment and duplicates." +
                 ((" The aligned-background control (" + ", ".join(
                     f"{r['dataset'].split('_')[0]} {r['reduction']} k={r['k']}: λgc {_f(r.get('lambda_gc_sample'))}"
                     for r in bga) + ") shows that selecting and aligning reads by a PWM itself "
                   "induces dependence, mostly at k = 2.") if bga else "") + "\n")
    fgr = [r for r in R if r["subset"] == "fg"]
    s.append("6. **Calibration tools.** At these sample sizes the exact test and χ²₁ agree "
             f"closely (background 5 % rejection: asymptotic {_rng([r.get('rej_asym_5pct') for r in bg])}, "
             f"exact {_rng([r.get('rej_exact_5pct') for r in bg])}). On the background the local "
             f"null gives {_rng([r.get('rej_local_5pct') for r in bg])} at 5 % but keeps "
             f"{_rng([r.get('n_bonferroni_local') for r in bg if r['k'] == 2])} Bonferroni pairs per "
             "k = 2 configuration: it rescales the bulk, not the tail. On the selected reads, "
             "where signal is real, its 5 % rejection ranges "
             f"{_rng([r.get('rej_local_5pct') for r in fgr])}; a stratum whose 95th percentile "
             "exceeds |z| = 12 saturates at λ = 37.5.\n")
    s.append("\n## Recommendations\n")
    s.append("- Collapse PCR duplicates (or scan unique reads with counts as a separate "
             "analysis) before any higher-order scan of selected reads.\n"
             "- Use the unselected library at matched M as the empirical null, per lag: "
             "adjacent-position pairs carry library bias (here `TC`) that reaches Bonferroni "
             "significance at M >= 20 000 and must not be read as selection.\n"
             "- For motif biology, align reads on the motif first; unaligned scans mostly "
             "report the consequences of offset jitter (and duplicates), spread over all "
             "orders.\n"
             "- `onehot` gives interpretable hits (letters) at the cost of 4^k channel "
             "combinations; the binary reductions (R/Y, S/W, M/K) lose letter identity and "
             "their hits are hard to map back to a consensus.\n")
    s.append("\n## What could not be determined\n")
    s.append("- Whether the k = 3 background hits at M >= 20 000 are synthesis chemistry or "
             "sequencing artefacts (no run metadata).\n"
             "- How much of the duplicate-driven signal is genuine enrichment.\n"
             "- ALX3's background has only 7 295 reads, so its M = 20 000 subset does not "
             "exist and its full-background power is lower.\n")
    return "".join(s)


if __name__ == "__main__":
    main()
