#!/usr/bin/env python
"""Real-data validation of HGSSE, regime 3: protein MSAs with real gaps and phylogeny.

Data (read-only): a3m alignments listed in w2_e3_dev_manifest.tsv (see MSA_DIR). Lowercase
insertion states are stripped, leaving query_len match columns; '-' is a gap, 'X' is
treated as missing like a gap.

Checks: missing-data policies (major / symbol / drop_site at several max_missing), alphabet
reductions (major_minor, physicochemical hydrophobic-vs-polar, onehot), the gap pattern
alone, two shuffled nulls (residues permuted among non-gap rows; whole columns permuted),
a sequence-redundancy ablation (greedy identity filters vs random subsets of matched M),
clade strata (identity clusters as scan(..., strata=...), the spec 15.4 MSA gate; CPU only),
and complete-case counting (missing="complete_case", M7.3 / spec 16.5; CPU only) on the raw
alignments, alone and with clade strata, against the residue-shuffle null (the 16.5 gate).
Cleaning, identity clustering and strata labels come from hgsse.samples. Section I (M7.4,
spec 16.6): the dominant-pair confirmation rate of the binary (major_minor) Bonferroni hits
with hgsse.hits.verify (--no-verify skips it).

Usage:  .venv/bin/python validation/msa.py [--device cpu|cuda] [--quick]
Writes validation/results/msa.json and msa.md (--quick: msa.quick.json / msa.quick.md).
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
from hgsse import complete_case as hcc  # noqa: E402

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
             g2=float(hits.g2[i]), z=float(hits.z[i]),
             delta=(float(hits.delta[i]) if "delta" in hits.column_names
                    else float(hits.theta[i])),     # stratified: theta (k-way log contrast)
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
               top_k_cap=20000, n_top=10, base=None, hit_extra=None, strata=None,
               min_stratum_size=None):
    """Scan ``ds`` with ``topo`` (g2, histogram, local null) and measure calibration.

    * lambda_gc (median) and lambda_q95 from the scan histogram (identifiable candidates);
    * asymptotic rejection rates at 5/1/0.1 % from the histogram (interpolated) and from a
      uniform random sample of ``n_sample`` evaluated candidates, which also gives exact
      and local-null rejection rates;
    * Bonferroni / BH counts among retained hits. The scan retains every candidate with
      asymptotic p <= retain_factor * 0.05 / n_candidates (up to ``top_k_cap``) so that
      hits with an exact or local p smaller than their asymptotic p are not missed.
    Returns (record dict, Hits, ScanResult, sample dict with loci / columns / g2).

    msa.py only: ``strata`` (sample labels) runs the stratified scan; the sampled
    statistics are then the stratified ones (g2_common, common-effect p), a candidate is
    identifiable when it has an informative stratum, and the record carries the power-cost
    indicators (strata sizes, n_informative).
    """
    t0 = time.time()
    k = topo.k
    n_cand = int(topo.count(ds.L, ds.c))
    p_ret = min(1.0, retain_factor * 0.05 / max(n_cand, 1))
    min_score = float(stats.chi2.isf(p_ret, 1))
    skw = {}
    if strata is not None:
        skw = dict(strata=strata, min_stratum_size=min_stratum_size)
    res = hgsse.scan(ds, topo, metric="g2", top_k=top_k_cap, min_score=min_score,
                     local_null=True, device=device, exact_p=True, **skw)
    hits = res.hits
    sstr = res.extra.get("sample_strata")
    n_eval = int(res.n_evaluated)
    n_unid = int(res.extra.get("n_unidentifiable", 0))
    rec = dict(base or {})
    rec.setdefault("reduction", ds.reduction)
    rec.setdefault("missing", ds.missing)
    rec.update(k=k, topology=repr(topo), device=device, M=int(ds.M), L=int(ds.L), c=int(ds.c),
               n_evaluated=n_eval, n_skipped_invalid=int(res.n_skipped_invalid),
               n_unidentifiable=n_unid,
               frac_unidentifiable=(n_unid / n_eval) if n_eval else float("nan"),
               frac_testable=(res.n_testable / n_eval) if n_eval else float("nan"),
               n_valid_loci=int(np.asarray(ds.col_valid, bool).reshape(ds.L, ds.c).any(axis=1).sum()))
    cc = hcc.is_complete_case(ds)
    if cc:
        rec["complete_case"] = True
        rec["min_complete"] = int(res.extra.get("min_complete", 1))
    if sstr is not None:
        sz = sstr.sizes
        cnt = sz >= sstr.min_stratum_size
        rec.update(strata_n=int(sstr.n_strata), strata_n_counted=int(sstr.n_counted),
                   strata_min_size=int(sstr.min_stratum_size),
                   strata_sizes_counted=sorted([int(x) for x in sz[cnt]], reverse=True),
                   strata_frac_samples_counted=float(sz[cnt].sum() / max(sz.sum(), 1)))
    if n_eval == 0:
        rec.update(seconds=time.time() - t0, note="no valid candidates")
        return rec, hits, res, None
    hist = cal.remove_unidentifiable(res.histogram, n_unid)
    rec["lambda_gc"] = float(res.lambda_gc)
    rec["lambda_q95"] = float(cal.lambda_from_histogram(hist, 0.95))
    # A quantile in the histogram's overflow bin (|z| >= 65536 since M7.1) is only a lower
    # bound: flagged by the scan (*_censored); "_saturated" keeps the old key name.
    rec["lambda_gc_saturated"] = bool(res.lambda_gc_censored)
    rec["lambda_q95_saturated"] = bool(res.lambda_q95_censored)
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
        # complete-case datasets: complete-case tables (hgsse.complete_case dispatches)
        an = hcc.annotate_columns(ds, np.ascontiguousarray(cols), exact=True,
                                  min_complete=res.extra.get("min_complete"))
        ident = ~an["unidentifiable"].astype(bool)
        if cc:
            mcs = np.asarray(an["m_complete"])
            rec["sample_m_complete_q"] = [float(np.quantile(mcs, q))
                                          for q in (0.0, 0.1, 0.5, 0.9, 1.0)]
            rec["sample_m_complete_frac"] = float(np.mean(mcs) / ds.M)
            rec["sample_frac_m_complete_lt20"] = float(np.mean(mcs < 20))
        if sstr is not None:   # stratified statistics for the sampled candidates
            sa = {key: [] for key in ("g2_common", "log10_p_common", "log10_p_exact", "n_informative")}
            for s0 in range(0, cols.shape[0], 2000):
                a_ = hcc.annotate_strata(sstr, ds, np.ascontiguousarray(cols[s0:s0 + 2000]),
                                         exact=True)
                for key in sa:
                    sa[key].append(np.asarray(a_[key]))
            sa = {key: np.concatenate(v) for key, v in sa.items()}
            an = dict(an, g2=sa["g2_common"], log10_p=sa["log10_p_common"],
                      log10_p_exact=sa["log10_p_exact"])
            ident = sa["n_informative"] > 0
            rec["sample_mean_n_informative"] = float(sa["n_informative"].mean())
            rec["sample_frac_no_informative"] = float(1 - ident.mean())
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
        if sstr is not None:
            bsel = hits.log10_p_bonf < LOG10_005
            rec["bonf_hits_mean_n_informative"] = (float(np.mean(hits.n_informative[bsel]))
                                                   if bsel.any() else None)
        if cc:
            bsel = hits.log10_p_bonf < LOG10_005
            rec["bonf_hits_median_m_complete"] = (float(np.median(hits.m_complete[bsel]))
                                                  if bsel.any() else None)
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
# Regime 3: protein MSAs
# ---------------------------------------------------------------------------
MSA_DIR = "/home/oliver/code/Atlasafari/scratch/02_sequence_anatomy/w2_foldswitch/e3_msas"
MANIFEST = os.path.join(MSA_DIR, "w2_e3_dev_manifest.tsv")
MSA_FILES = ["fs_fam_3uyi_3uyi.a3m", "fs_fam_4aal_4aan.a3m", "fs_fam_1miq_1qs8.a3m",
             "fs_fam_4cmq_4zt0.a3m"]
AA = "ACDEFGHIKLMNPQRSTVWY"
# Two-class physicochemical map used for reduction="physicochemical": class 1 = hydrophobic
# (aliphatic, aromatic, Cys, Met); class 0 = polar, charged, Gly and Pro. Gly and Pro are
# placed with the polar class (they are small / helix-breaking and mostly surface-exposed
# in loops); this is a documented convention, not a unique choice.
HYDROPHOBIC = set("ACFILMVWY")
CLEAN_COL_LADDER = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)   # column gap thresholds tried in order
CLEAN_MIN_COLS = 60                                  # ... until this many columns are kept
CLEAN_MAX_ROW_GAP = 0.1                              # rows: <= 10 % gaps over kept columns
CLADE_THRESHOLDS = (0.4, 0.5)    # identity thresholds for clade strata (clean alignments)
MIN_STRATUM = 20                 # engine default min_stratum_size
WINDOWS = {2: 30, 3: 30, 4: 12}           # binary reductions: Topology.window(k, W)
WINDOWS_ONEHOT = {2: 30, 3: 8, 4: 4}      # onehot (c = 20 or 21): candidates grow as c^k


def read_manifest():
    rows = {}
    with open(MANIFEST) as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            r = dict(zip(head, line.rstrip("\n").split("\t")))
            rows[os.path.basename(r["a3m_path"])] = r
    return rows


def load_a3m(fname, query_len):
    """Standard a3m: FASTA records; lowercase letters (and '.') are insertions relative to
    the query and are removed, leaving query_len match columns; '-' is a gap. Returns an
    (M, L) 'S1' array (row 0 = query). A parsed copy is cached under validation/cache."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"msa_{fname.replace('.a3m', '')}.npy")
    if os.path.exists(cache):
        A = np.load(cache)
        if A.shape[1] == query_len:
            return A
    seqs, cur = [], []
    with open(os.path.join(MSA_DIR, fname)) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                cur = []
            elif line:
                cur.append(line)
    if cur:
        seqs.append("".join(cur))
    drop = str.maketrans("", "", "abcdefghijklmnopqrstuvwxyz.")
    seqs = [s.translate(drop) for s in seqs]
    bad = [i for i, s in enumerate(seqs) if len(s) != query_len]
    if bad:
        raise ValueError(f"{fname}: {len(bad)} records do not have {query_len} match columns")
    A = np.frombuffer("".join(seqs).encode(), dtype="S1").reshape(len(seqs), query_len)
    np.save(cache, A)
    return A


def aa_codes(A):
    """int8 codes 0..19 for the 20 amino acids, -1 for gap / anything else."""
    lut = np.full(256, -1, np.int8)
    for i, ch in enumerate(AA):
        lut[ord(ch)] = i
    return lut[A.view(np.uint8)]


def _onehot_block(codes):
    M, L = codes.shape
    X = np.zeros((M, L * 20), np.float32)
    r, c = np.nonzero(codes >= 0)
    X[r, c * 20 + codes[r, c]] = 1.0
    return X, (codes >= 0).astype(np.float32)


def identity_to(Xa, Ga, Xb, Gb):
    """Pairwise identity = identical residues / columns where both are residues (0 when
    there is no overlap). Gaps never count as matches."""
    match = Xa @ Xb.T
    over = Ga @ Gb.T
    return np.where(over > 0, match / np.maximum(over, 1.0), 0.0)


def meff(codes, thr=0.8, block=1024):
    """Effective number of sequences: sum of 1 / #(sequences with identity >= thr)."""
    X, G = _onehot_block(codes)
    n = np.zeros(codes.shape[0])
    for s in range(0, codes.shape[0], block):
        n[s:s + block] = (identity_to(X[s:s + block], G[s:s + block], X, G) >= thr).sum(axis=1)
    return float(np.sum(1.0 / np.maximum(n, 1)))


def residue_shuffle(A, rng):
    """Null 1: within each column, permute the residues among the rows that have a residue
    (gap rows keep their gap). Keeps the exact gap pattern (block deletions, fragments) and
    per-column residue frequencies; destroys all residue-residue dependence."""
    B = A.copy()
    gap = ~np.isin(A, np.array([a.encode() for a in AA], dtype="S1"))
    for j in range(A.shape[1]):
        r = np.flatnonzero(~gap[:, j])
        B[r, j] = A[rng.permutation(r), j]
    return B


def column_shuffle(A, rng):
    """Null 2: permute each whole column independently (gaps included): no dependence of
    any kind, real marginal distributions."""
    B = A.copy()
    for j in range(A.shape[1]):
        B[:, j] = A[rng.permutation(A.shape[0]), j]
    return B


def make_ds(A, reduction, missing, max_missing=0.1):
    kw = dict(alphabet="protein", reduction=reduction, missing=missing, min_maf=0.05)
    if missing == "drop_site":
        kw["max_missing"] = max_missing
    if reduction == "physicochemical":
        kw["classes"] = HYDROPHOBIC
    return hgsse.Dataset.from_numpy(A, **kw)


def policy_name(missing, max_missing):
    return f"drop_site@{max_missing}" if missing == "drop_site" else missing


def gap_diagnostics(ds, hits, sample, gap_frac_all, n_top=100):
    """How much of the signal sits on gappy columns / gap channels."""
    out = {}
    mf = gap_frac_all[ds.orig_pos]                 # raw gap fraction per locus (pre-policy)
    out["mean_gapfrac_loci"] = float(mf.mean()) if mf.size else None
    n = min(n_top, len(hits))
    if n:
        loci = np.asarray(hits.loci)[:n]
        out["n_top_considered"] = n
        out["mean_gapfrac_top"] = float(mf[loci].mean())
        out["frac_top_with_site_gapfrac_gt_0.3"] = float(np.mean((mf[loci] > 0.3).any(axis=1)))
        labs = np.asarray(hits.label)[:n]
        out["frac_top_with_gap_channel"] = float(np.mean(
            [any(str(x).endswith(":missing") for x in row) for row in labs]))
        if ds.reduction == "major_minor" and ds.missing == "symbol":
            # bit 1 = "not major" includes gaps: share of the bit-1 samples that are gaps
            cols = np.asarray(hits.columns)[:n]
            share = gap_frac_all[ds.orig_pos[loci]] / np.maximum(np.asarray(ds.col_freq)[cols], 1e-12)
            out["mean_gap_share_of_bit1_top"] = float(np.clip(share, 0, 1).mean())
    if sample is not None and sample["g2"].size > 10:
        g = sample["g2"]
        gm = mf[sample["loci"]].mean(axis=1)
        rho = stats.spearmanr(g, gm).statistic
        out["spearman_g2_vs_tuple_gapfrac_sample"] = float(rho)
    return out


def top_tuples(hits, n=100):
    return {tuple(int(x) for x in r) for r in np.asarray(hits.orig_pos)[:min(n, len(hits))]}


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else None


KEEP_TOP = ("regime", "dataset", "subset", "M", "L", "reduction", "missing", "topology", "k")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--quick", action="store_true",
                    help="reduced run (one MSA, fewer configurations); writes msa.quick.*")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--md-only", action="store_true",
                    help="re-render the .md from the existing .json without rescanning")
    ap.add_argument("--n-sample", type=int, default=20000,
                    help="random evaluated candidates per configuration for rejection rates")
    ap.add_argument("--no-verify", action="store_true",
                    help="skip section I (hgsse.hits.verify dominant-pair confirmation)")
    args = ap.parse_args()
    if args.md_only:
        stem = "msa.quick" if args.quick else "msa"
        with open(os.path.join(RESULTS_DIR, stem + ".json")) as f:
            out = json.load(f)
        with open(os.path.join(RESULTS_DIR, stem + ".md"), "w") as f:
            f.write(render_md(out))
        print(f"re-rendered {stem}.md")
        return
    T0 = time.time()
    quick = args.quick
    man = read_manifest()
    files = MSA_FILES[:1] if quick else MSA_FILES
    n_sample = 5000 if quick else args.n_sample
    ks = (2, 3) if quick else (2, 3, 4)
    policies = ([("major", None), ("symbol", None), ("drop_site", 0.3)] if quick else
                [("major", None), ("symbol", None), ("drop_site", 0.1), ("drop_site", 0.3),
                 ("drop_site", 0.5)])
    records, extras = [], {}

    def add(rec):
        records.append(rec)
        short = {x: rec.get(x) for x in ("dataset", "subset", "reduction", "missing", "k",
                                         "n_evaluated", "lambda_gc", "n_bonferroni_asym",
                                         "n_bonferroni_local", "seconds")}
        print(json.dumps(jclean(short)), flush=True)

    for fname in files:
        mrow = man[fname]
        name = fname.replace(".a3m", "")
        qlen = int(mrow["query_len"])
        A = load_a3m(fname, qlen)
        if quick:
            A = A[:4000]
        codes = aa_codes(A)
        gap = codes < 0
        gap_frac_all = gap.mean(axis=0)
        n_x = int(np.sum(A == b"X"))
        info = dict(M=int(A.shape[0]), L_query=qlen, gap_rate=float(gap.mean()),
                    X_rate=n_x / A.size, manifest_n_homologs=int(mrow["n_homologs"]),
                    fs_start=int(mrow["fs_start"]), fs_len=int(mrow["fs_len"]),
                    frac_columns_gap_gt_01=float(np.mean(gap_frac_all > 0.1)),
                    frac_columns_gap_gt_03=float(np.mean(gap_frac_all > 0.3)),
                    frac_columns_gap_gt_05=float(np.mean(gap_frac_all > 0.5)))
        extras[name] = dict(info=info)
        print(name, info, flush=True)
        base0 = dict(regime="msa", dataset=name)

        def run(Adat, reduction, missing, mm, k, subset, windows=WINDOWS, extra_fields=None,
                gapdiag=True, seed_off=0, strata=None, min_stratum_size=None, verify=False):
            ds = make_ds(Adat, reduction, missing, mm if mm is not None else 0.1)
            topo = hgsse.Topology.window(k, windows[k])
            base = dict(base0, subset=subset, reduction=reduction,
                        missing=policy_name(missing, mm))
            if extra_fields:
                base.update(extra_fields)
            if strata is not None and args.device != "cpu":
                raise SystemExit("clade strata need --device cpu (CUDA strata not ported)")
            rec, hits, res, sample = run_config(ds, topo, device=args.device, n_sample=n_sample,
                                                seed=args.seed + 7919 * k + seed_off, base=base,
                                                strata=strata, min_stratum_size=min_stratum_size)
            if gapdiag and n_eval_ok(rec):
                gfa = (aa_codes(Adat) < 0).mean(axis=0)
                rec["gap"] = gap_diagnostics(ds, hits, sample, gfa)
            if verify and not args.no_verify and n_eval_ok(rec):
                rec["verify"] = verify_hits(hits, Adat, ds, seed=args.seed + 31 * k + seed_off)
            add(rec)
            return rec, hits

        # A. missing policies, major_minor
        top_sets = {}
        for (miss, mm) in policies:
            for k in ks:
                rec, hits = run(A, "major_minor", miss, mm, k, "all")
                top_sets[(policy_name(miss, mm), k)] = top_tuples(hits)
        jac = {}
        pols = [policy_name(m, x) for m, x in policies]
        for k in ks:
            for i, p in enumerate(pols):
                for q in pols[i + 1:]:
                    jac[f"k{k}:{p}|{q}"] = jaccard(top_sets[(p, k)], top_sets[(q, k)])
        extras[name]["top100_jaccard_major_minor"] = jac

        # B. other reductions
        red_cfg = ([("physicochemical", "major", None), ("onehot", "symbol", None)] if quick else
                   [("physicochemical", "major", None), ("physicochemical", "drop_site", 0.3),
                    ("onehot", "symbol", None), ("onehot", "major", None),
                    ("onehot", "drop_site", 0.3)])
        for red, miss, mm in red_cfg:
            for k in ks:
                run(A, red, miss, mm, k, "all",
                    windows=WINDOWS_ONEHOT if red == "onehot" else WINDOWS)

        # C. the gap pattern alone (binary: 1 = gap)
        G = gap.astype(np.uint8)
        for k in ks:
            ds = hgsse.Dataset.from_numpy(G, alphabet="binary", reduction="native", min_maf=0.05)
            topo = hgsse.Topology.window(k, WINDOWS[k])
            rec, hits, res, sample = run_config(
                ds, topo, device=args.device, n_sample=n_sample, seed=args.seed + 11 * k,
                base=dict(base0, subset="gap_indicators_only", reduction="native(gap=1)",
                          missing="none"))
            add(rec)

        # D. shuffled nulls on the full alignment
        rng = np.random.default_rng(args.seed)
        nulls = {"null_residue_shuffle": residue_shuffle(A, rng)}
        if not quick:
            nulls["null_column_shuffle"] = column_shuffle(A, rng)
        for sub, An in nulls.items():
            pol_n = policies if sub == "null_residue_shuffle" else [("major", None), ("symbol", None)]
            for (miss, mm) in pol_n:
                for k in ks:
                    run(An, "major_minor", miss, mm, k, sub)
            if sub == "null_residue_shuffle" and not quick:
                for k in ks:
                    run(An, "onehot", "symbol", None, k, sub, windows=WINDOWS_ONEHOT)

        # F. a "clean" alignment (hgsse.samples.clean_alignment): core columns (the lowest
        # column gap threshold in the ladder that keeps >= 60 columns) and the rows that are
        # nearly complete over them (<= 10 % gaps); residual gaps imputed (major).
        cl = hs.clean_alignment(codes, max_col_gap=CLEAN_COL_LADDER, min_cols=CLEAN_MIN_COLS,
                                max_row_gap=CLEAN_MAX_ROW_GAP)
        q_core = cl.col_gap_threshold
        core_rows, core_cols = cl.rows, cl.cols
        C = A[np.ix_(core_rows, core_cols)]
        ccodes = cl.matrix
        clean_info = dict(core_gap_threshold=q_core, n_core_columns=int(core_cols.size),
                          n_rows=int(core_rows.size),
                          residual_gap_rate=float((ccodes < 0).mean()),
                          report=cl.report)
        extras[name]["clean"] = clean_info
        print(name, "clean", {x: clean_info[x] for x in clean_info if x != "report"}, flush=True)
        cf = dict(core_gap_threshold=q_core)
        rng = np.random.default_rng(args.seed + 1)
        Cn = {"clean": C, "clean_null_residue_shuffle": residue_shuffle(C, rng),
              "clean_null_column_shuffle": column_shuffle(C, rng)}
        for sub, Cd in Cn.items():
            for k in ks:
                run(Cd, "major_minor", "major", None, k, sub, extra_fields=cf,
                    verify=sub == "clean")

        # E. redundancy ablation on the clean alignment: greedy identity filters
        # (hgsse.samples.identity_clusters representatives) vs random subsets of the same
        # size (the matched-M control: g2 of a real effect grows with M)
        thr_list = (0.8,) if quick else (0.9, 0.8, 0.62)
        n_rand = 1 if quick else 2
        abl = {}
        if not quick:
            t = time.time()
            abl["meff_0.8_clean"] = meff(ccodes, 0.8)
            abl["meff_seconds"] = time.time() - t
        for thr in thr_list:
            ic = hs.identity_clusters(ccodes, thr)
            keep = ic.representatives
            abl[f"filter_{thr}"] = dict(M=int(keep.size), seconds=ic.seconds)
            for k in ks:
                run(C[keep], "major_minor", "major", None, k, f"clean_filter_id{thr}",
                    extra_fields=dict(cf, identity_threshold=thr))
                for r in range(n_rand):
                    rng_s = np.random.default_rng(args.seed + int(thr * 1000) + 101 * r)
                    rnd = np.sort(rng_s.choice(C.shape[0], size=keep.size, replace=False))
                    run(C[rnd], "major_minor", "major", None, k, f"clean_random_matched_id{thr}",
                        extra_fields=dict(cf, identity_threshold=thr, random_rep=r))

        # G. clade strata (spec 15.4 MSA gate): identity clusters of the clean alignment as
        # sample strata; clusters below min_stratum_size are merged into one remainder
        # stratum. Control: the same stratum sizes with labels assigned at random.
        cs = {}
        for thr in CLADE_THRESHOLDS:
            ic = hs.identity_clusters(ccodes, thr)
            gs = hs.strata_from_groups(ic.labels, min_size=MIN_STRATUM, small="merge")
            cs[f"id{thr}"] = dict(clusters=ic.summary(), strata=gs.summary())
            print(name, f"clade strata id{thr}", gs.summary(), flush=True)
            labs = {f"clean_clade_strata_id{thr}": gs.labels}
            if thr == CLADE_THRESHOLDS[0]:
                rng_p = np.random.default_rng(args.seed + 77)
                labs[f"clean_random_strata_id{thr}"] = rng_p.permutation(gs.labels)
            for sub, lab in labs.items():
                for k in ks:
                    run(C, "major_minor", "major", None, k, sub,
                        extra_fields=dict(cf, identity_threshold=thr, strata_min_size=MIN_STRATUM,
                                          n_clusters=ic.n_clusters),
                        strata=lab, min_stratum_size=MIN_STRATUM)
        extras[name]["clade_strata"] = cs
        extras[name]["redundancy"] = abl

        # H. complete-case counting (M7.3, spec 16.5) on the RAW alignment: each candidate
        # is counted over the rows with a residue at all k of its columns; nothing is
        # imputed and rows are not removed globally. Real data and the residue-shuffle null
        # (same shuffled alignment as section D), major_minor (onehot without a gap channel
        # as well in the full run); then with clade strata from identity clusters of the
        # raw alignment (gaps ignored in the identity).
        if args.device != "cpu":
            raise SystemExit("complete-case counting needs --device cpu (CPU only, spec 16.5)")
        A_null = nulls["null_residue_shuffle"]
        for sub, Adat in (("all", A), ("null_residue_shuffle", A_null)):
            for k in ks:
                run(Adat, "major_minor", "complete_case", None, k, sub, verify=sub == "all")
            if not quick:
                for k in ks:
                    run(Adat, "onehot", "complete_case", None, k, sub, windows=WINDOWS_ONEHOT)
        t_ic = time.time()
        thr = CLADE_THRESHOLDS[0]
        ic = hs.identity_clusters(codes, thr)
        gs = hs.strata_from_groups(ic.labels, min_size=MIN_STRATUM, small="merge")
        extras[name]["cc_clade_strata"] = dict(threshold=thr, clusters=ic.summary(),
                                               strata=gs.summary(),
                                               seconds=time.time() - t_ic)
        print(name, f"raw clade strata id{thr}", gs.summary(), flush=True)
        for sub, Adat in (("all", A), ("null_residue_shuffle", A_null)):
            for k in ks:
                run(Adat, "major_minor", "complete_case", None, k, f"{sub}+clade_strata_id{thr}",
                    extra_fields=dict(identity_threshold=thr, strata_min_size=MIN_STRATUM,
                                      n_clusters=ic.n_clusters),
                    strata=gs.labels, min_stratum_size=MIN_STRATUM, verify=sub == "all")

    out = dict(regime="msa", quick=quick, device=args.device, seed=args.seed,
               n_sample=n_sample, windows=WINDOWS, windows_onehot=WINDOWS_ONEHOT,
               physicochemical_class1=sorted(HYDROPHOBIC),
               rejection_rate_source=("rej_asym_hist_*: asymptotic chi2_1, from the full scan "
                                      "histogram (interpolated in 0.05 z-bins); rej_asym_*, "
                                      "rej_exact_*, rej_local_*: on a uniform random sample "
                                      "of n_sample evaluated candidates (identifiable only)"),
               bonferroni_source=("counts among retained hits (every candidate with asymptotic "
                                  "p <= 100 * 0.05 / n_candidates, capped at 20000 hits; "
                                  "retained_saturated=True means the counts are lower bounds)"),
               datasets=extras, records=records,
               total_seconds=time.time() - T0)
    stem = "msa.quick" if quick else "msa"
    write_json(os.path.join(RESULTS_DIR, stem + ".json"), out)
    with open(os.path.join(RESULTS_DIR, stem + ".md"), "w") as f:
        f.write(render_md(jclean(out)))
    print(f"wrote {stem}.json/.md in {time.time() - T0:.1f} s")


def n_eval_ok(rec):
    return rec.get("n_evaluated", 0) > 0


VERIFY_MAX_HITS = 500        # dominant-pair test on at most this many Bonferroni hits
VERIFY_OMNIBUS_HITS = 100    # omnibus bootstrap on the strongest this many
VERIFY_N_BOOT = 100


def verify_hits(hits, seq, ds, seed=0):
    """Section I (M7.4): hgsse.hits.verify on the asymptotic Bonferroni hits (the strongest
    VERIFY_MAX_HITS): the dominant-pair sub-table (commonest residue of each class per
    column; other rows dropped) and the omnibus no-k-way G2 with a parametric bootstrap."""
    from hgsse.hits import verify as _verify
    t0 = time.time()
    bsel = np.flatnonzero(np.asarray(hits.log10_p_bonf) < LOG10_005)
    n_bonf = int(bsel.size)
    if n_bonf == 0:
        return dict(n_bonferroni=0, n_verified=0)
    rows = bsel[:VERIFY_MAX_HITS]
    sub = hgsse.hits.Hits(rank=hits.rank[rows], loci=hits.loci[rows],
                          columns=hits.columns[rows], score=hits.score[rows],
                          data={"g2": np.asarray(hits.g2)[rows]}, meta={})
    v = _verify(sub, seq, ds, n_boot=VERIFY_N_BOOT, seed=seed,
                n_omnibus=VERIFY_OMNIBUS_HITS, add_columns=False)
    dp = np.asarray(v["dp_log10_p_exact"])
    fin = np.isfinite(dp)
    om = np.asarray(v["omnibus_log10_p_boot"])
    omf = np.isfinite(om)
    g2 = np.asarray(sub.data["g2"])
    ratio = np.asarray(v["dp_g2"]) / np.where(g2 > 0, g2, np.nan)
    return dict(
        n_bonferroni=n_bonf, n_verified=int(rows.size),
        dp_confirmation_rate=float(np.mean(v["dp_confirmed"])),
        dp_nominal_rate=float(np.mean(np.where(fin, dp, 0.0) <= LOG10_005)),
        dp_defined=float(np.mean(fin)),
        median_frac_kept=float(np.nanmedian(v["dp_frac_kept"])),
        median_dp_g2_ratio=float(np.nanmedian(ratio)) if np.isfinite(ratio).any() else None,
        n_omnibus=int(omf.sum()),
        omnibus_rate=float(np.mean(om[omf] <= LOG10_005)) if omf.any() else None,
        both_null_rate=(float(np.mean((dp[omf] > LOG10_005) & (om[omf] > LOG10_005)))
                        if omf.any() else None),
        seconds=time.time() - t0)


# ---------------------------------------------------------------------------
# Markdown report (every number is read from the JSON written above)
# ---------------------------------------------------------------------------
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


def render_md(out):
    R = out["records"]
    D = out["datasets"]
    names = list(D.keys())
    ks = sorted({r["k"] for r in R})
    q = out["quick"]
    s = []
    s.append("# HGSSE real-data validation — regime 3: protein MSAs (gaps and phylogeny)\n")
    if q:
        s.append("**QUICK RUN** (reduced: first MSA only, first 4000 sequences, k = 2–3, "
                 "smaller random samples). Numbers differ from the full run (`msa.json`).\n")
    s.append(f"Generated by `validation/msa.py` (device `{out['device']}`, seed {out['seed']}, "
             f"{_f(out['total_seconds'])} s). All numbers below are read from "
             f"`validation/results/{'msa.quick' if q else 'msa'}.json`.\n")
    s.append("## Data and set-up\n")
    s.append("Four HHblits-style a3m alignments of fold-switching protein families "
             "(read-only inputs). Lowercase insertion states were stripped, leaving `query_len` "
             "match columns; `-` (and the rare `X`) is missing. Each configuration is a "
             "window scan with `metric=\"g2\"`, histogram and site-side local null "
             f"(`local_null=True`), `min_maf=0.05`, windows {out['windows']} for binary "
             f"reductions and {out['windows_onehot']} for onehot (W per k). Physicochemical "
             f"class 1 = hydrophobic {{{''.join(out['physicochemical_class1'])}}}; class 0 = "
             "polar/charged plus G and P.\n")
    s.append("Calibration measures: `lambda_gc` = median(G²)/0.455, `lambda_q95` = "
             "Q95(G²)/3.84 over identifiable candidates. Since M7.1 the scan histogram "
             "extends to |z| = 65536 and a λ whose quantile falls in its overflow bin is "
             "flagged as a lower bound (`≥`); the tables mostly report the `_sample` versions "
             f"computed from {out['n_sample']} uniformly sampled evaluated candidates (the "
             "histogram values are in the JSON and in §1b). Rejection rates (`rej_*`) are on the same random "
             "sample; Bonferroni counts are over all retained hits (`>=` = retention cap "
             "reached, count is a lower bound). In real MSAs true co-evolution exists, so a "
             "rejection rate is *not* a miscalibration measure there; the shuffled nulls "
             "below are the calibration measure.\n")
    rows = []
    for n in names:
        i = D[n]["info"]
        c = D[n].get("clean", {})
        red = D[n].get("redundancy", {})
        rows.append([n, i["M"], i["L_query"], i["gap_rate"], i["frac_columns_gap_gt_03"],
                     i["X_rate"], f"{c.get('n_core_columns', '–')} cols (gap <= "
                     f"{c.get('core_gap_threshold', '–')}) x {c.get('n_rows', '–')} rows",
                     c.get("residual_gap_rate"), red.get("meff_0.8_clean")])
    s.append(_table(["MSA", "M", "L", "gap rate", "frac. columns >30 % gaps", "X rate",
                     "clean subset", "clean residual gaps", "Meff(0.8) of clean"], rows))

    # ---- 1. gaps
    s.append("\n## 1. Do gaps fabricate k-way hits?\n")
    s.append("Two shuffled nulls separate gap effects from residue dependence. "
             "**Residue shuffle**: in each column the residues are permuted among the rows "
             "that have a residue; gap rows keep their gaps. This keeps the real gap pattern "
             "(fragments, block deletions) and destroys every residue–residue dependence. "
             "**Column shuffle**: whole columns permuted; no dependence of any kind. "
             "Table: `major_minor`, k = 3 (other k in the appendix).\n")
    rows = []
    for n in names:
        for pol in ["major", "symbol", "drop_site@0.1", "drop_site@0.3", "drop_site@0.5",
                    "complete_case"]:
            for k in [3] if 3 in ks else ks[-1:]:
                r = _one(R, dataset=n, subset="all", reduction="major_minor", missing=pol, k=k)
                if not r:
                    continue
                if not r.get("n_evaluated"):
                    rows.append([n, pol, k, r.get("L"), "no valid sites", "", "", "", "", "", ""])
                    continue
                rn = _one(R, dataset=n, subset="null_residue_shuffle", reduction="major_minor",
                          missing=pol, k=k)
                rc = _one(R, dataset=n, subset="null_column_shuffle", reduction="major_minor",
                          missing=pol, k=k)
                rows.append([n, pol, k, r.get("L"), r.get("lambda_gc_sample"),
                             rn.get("lambda_gc_sample"), rc.get("lambda_gc_sample"),
                             _bonf(r, "n_bonferroni_asym"), _bonf(rn, "n_bonferroni_asym") if rn else "–",
                             _bonf(r, "n_bonferroni_local"), _bonf(rn, "n_bonferroni_local") if rn else "–"])
    s.append(_table(["MSA", "missing", "k", "L", "λgc real", "λgc residue-shuffle",
                     "λgc column-shuffle", "Bonf. real", "Bonf. residue-shuffle",
                     "Bonf.(local) real", "Bonf.(local) residue-shuffle"], rows))

    # where are the hits
    s.append("\nWhere the top-100 hits sit (k = 3, real data). `gapfrac` = raw gap fraction "
             "of a column; `gap share of bit 1` = for `symbol`, the fraction of the "
             "minor-class samples at top-hit sites that are gaps; ρ = Spearman correlation "
             "between G² and the tuple's mean gap fraction over the random sample.\n")
    rows = []
    for n in names:
        for red, pol in [("major_minor", "major"), ("major_minor", "symbol"),
                         ("major_minor", "drop_site@0.3"), ("onehot", "symbol"),
                         ("onehot", "drop_site@0.3")]:
            k = 3 if 3 in ks else ks[-1]
            r = _one(R, dataset=n, subset="all", reduction=red, missing=pol, k=k)
            g = r.get("gap") or {}
            if not r.get("n_evaluated"):
                continue
            rows.append([n, red, pol, g.get("mean_gapfrac_loci"), g.get("mean_gapfrac_top"),
                         g.get("frac_top_with_site_gapfrac_gt_0.3"),
                         g.get("frac_top_with_gap_channel"), g.get("mean_gap_share_of_bit1_top"),
                         g.get("spearman_g2_vs_tuple_gapfrac_sample")])
    s.append(_table(["MSA", "reduction", "missing", "mean gapfrac (all loci)",
                     "mean gapfrac (top-100 sites)", "top-100 with a site >30 % gaps",
                     "top-100 containing the gap channel", "gap share of bit 1 (top)", "ρ(G², gapfrac)"],
                    rows))
    s.append("\nThe gap pattern alone (binary matrix, 1 = gap, `native`):\n")
    rows = []
    for n in names:
        for k in ks:
            r = _one(R, dataset=n, subset="gap_indicators_only", k=k)
            if r:
                rows.append([n, k, r.get("n_evaluated"), r.get("lambda_gc_sample"),
                             r.get("lambda_q95_sample"), r.get("rej_local_5pct"),
                             _bonf(r, "n_bonferroni_asym"), _bonf(r, "n_bonferroni_local")])
    s.append(_table(["MSA", "k", "n_evaluated", "λgc", "λq95", "local rej. 5 %",
                     "Bonf. asym.", "Bonf. local"], rows))
    jrows = []
    for n in names:
        J = D[n].get("top100_jaccard_major_minor", {})
        for k in ks:
            jrows.append([n, k, J.get(f"k{k}:major|symbol"), J.get(f"k{k}:major|drop_site@0.3"),
                          J.get(f"k{k}:symbol|drop_site@0.3")])
    s.append("\nOverlap of the top-100 hit sets between policies (Jaccard of site tuples, "
             "`major_minor`):\n")
    s.append(_table(["MSA", "k", "major vs symbol", "major vs drop_site@0.3",
                     "symbol vs drop_site@0.3"], jrows))

    # ---- 1b. complete-case counting
    if any(r.get("missing") == "complete_case" for r in R):
        s.append(CC_SECTION(out))

    # ---- 2. clean alignment
    s.append("\n## 2. A clean alignment: phylogeny and co-evolution without gap artefacts\n")
    s.append("Core columns (gap fraction <= the listed threshold, the smallest of 0.1/0.2/"
             "0.3/0.5/0.7 that leaves >= 60 columns) and the rows with <= 10 % gaps over "
             "them; the residual gaps are imputed (`major`). Same nulls as above.\n")
    rows = []
    for n in names:
        for k in ks:
            r = _one(R, dataset=n, subset="clean", k=k)
            rn = _one(R, dataset=n, subset="clean_null_residue_shuffle", k=k)
            rc = _one(R, dataset=n, subset="clean_null_column_shuffle", k=k)
            if not r:
                continue
            rows.append([n, k, r.get("M"), r.get("L"), r.get("lambda_gc_sample"),
                         r.get("lambda_q95_sample"), r.get("rej_asym_5pct"),
                         r.get("rej_exact_5pct"), r.get("rej_local_5pct"),
                         _bonf(r, "n_bonferroni_asym"), _bonf(r, "n_bonferroni_exact"),
                         _bonf(r, "n_bonferroni_local"), r.get("n_bh_asym"),
                         rn.get("lambda_gc_sample"), rn.get("rej_asym_5pct"),
                         rn.get("n_bonferroni_asym"), rc.get("lambda_gc_sample"),
                         rc.get("rej_asym_5pct"), rc.get("n_bonferroni_asym")])
    s.append(_table(["MSA", "k", "M", "L", "λgc", "λq95", "rej5 asym", "rej5 exact",
                     "rej5 local", "Bonf asym", "Bonf exact", "Bonf local", "BH",
                     "res-shuffle λgc", "res-shuffle rej5", "res-shuffle Bonf",
                     "col-shuffle λgc", "col-shuffle rej5", "col-shuffle Bonf"], rows))

    # ---- 3. redundancy
    s.append("\n## 3. Sequence-redundancy ablation (clean alignment)\n")
    s.append("Greedy identity filter in alignment order (`hgsse.samples.identity_clusters`, "
             "one representative per cluster; identity = identical residues / "
             "columns where both sequences have a residue) at 0.9, 0.8, 0.62, versus random "
             "subsets of the same size (mean of the random replicates). G² of a real effect "
             "grows roughly linearly with M, so only the matched-M comparison is "
             "meaningful. ratio = λgc(filtered) / λgc(random matched).\n")
    rows = []
    for n in names:
        red = D[n].get("redundancy", {})
        for key in sorted([x for x in red if x.startswith("filter_")], key=lambda x: -float(x[7:])):
            thr = float(key[7:])
            for k in ks:
                rf = _one(R, dataset=n, subset=f"clean_filter_id{thr}", k=k)
                rr = _find(R, dataset=n, subset=f"clean_random_matched_id{thr}", k=k)
                if not rf or not rr:
                    continue
                lr = [x.get("lambda_gc_sample") for x in rr if x.get("lambda_gc_sample")]
                br = [x.get("n_bonferroni_asym") for x in rr if x.get("n_bonferroni_asym") is not None]
                bl = [x.get("n_bonferroni_local") for x in rr if x.get("n_bonferroni_local") is not None]
                lrm = float(np.mean(lr)) if lr else None
                rows.append([n, thr, k, rf.get("M"), rf.get("lambda_gc_sample"), lrm,
                             (rf.get("lambda_gc_sample") / lrm) if (lrm and rf.get("lambda_gc_sample")) else None,
                             rf.get("n_bonferroni_asym"), float(np.mean(br)) if br else None,
                             rf.get("n_bonferroni_local"), float(np.mean(bl)) if bl else None])
    s.append(_table(["MSA", "identity thr.", "k", "M kept", "λgc filtered",
                     "λgc random matched", "ratio", "Bonf filtered", "Bonf random",
                     "Bonf(local) filtered", "Bonf(local) random"], rows))

    # ---- 3b. clade strata
    if any(r["subset"].startswith("clean_clade_strata") for r in R):
        s.append(CLADE_SECTION(out))

    # ---- 4. reductions
    s.append("\n## 4. Alphabet reductions (full alignment)\n")
    rows = []
    for n in names:
        for red, pol in [("major_minor", "drop_site@0.3"), ("physicochemical", "drop_site@0.3"),
                         ("physicochemical", "major"), ("onehot", "drop_site@0.3"),
                         ("onehot", "symbol")]:
            for k in ks:
                r = _one(R, dataset=n, subset="all", reduction=red, missing=pol, k=k)
                if not r or not r.get("n_evaluated"):
                    continue
                rows.append([n, red, pol, k, r.get("c"), r.get("topology", "").replace("Topology", ""),
                             r.get("n_evaluated"), r.get("n_skipped_invalid"),
                             r.get("frac_unidentifiable"), r.get("lambda_gc_sample"),
                             r.get("lambda_q95_sample"), r.get("rej_local_5pct"),
                             _bonf(r, "n_bonferroni_asym"), _bonf(r, "n_bonferroni_local")])
    s.append(_table(["MSA", "reduction", "missing", "k", "c", "topology", "n_evaluated",
                     "n_skipped_invalid", "frac unident.", "λgc", "λq95", "local rej5",
                     "Bonf asym", "Bonf local"], rows))

    # ---- I. dominant-pair confirmation (M7.4)
    if any(r.get("verify") for r in R):
        s.append(VERIFY_SECTION(out))

    s.append(MSA_FINDINGS(out))

    # ---- appendix
    s.append("\n## Appendix: every configuration\n")
    rows = []
    for r in R:
        rows.append([r["dataset"].replace("fs_fam_", ""), r["subset"], r["reduction"], r["missing"],
                     r["k"], r.get("M"), r.get("L"), r.get("n_evaluated"),
                     r.get("frac_unidentifiable"), r.get("lambda_gc"), r.get("lambda_gc_sample"),
                     r.get("lambda_q95"), r.get("lambda_q95_sample"),
                     r.get("rej_asym_hist_5pct"), r.get("rej_asym_5pct"), r.get("rej_exact_5pct"),
                     r.get("rej_local_5pct"), r.get("rej_local_0.1pct"),
                     _bonf(r, "n_bonferroni_asym"), _bonf(r, "n_bonferroni_exact"),
                     _bonf(r, "n_bonferroni_local"), _bonf(r, "n_bh_asym"), r.get("seconds")])
    s.append(_table(["MSA", "subset", "reduction", "missing", "k", "M", "L", "n_eval",
                     "unident.", "λgc hist", "λgc sample", "λq95 hist", "λq95 sample",
                     "rej5 asym (hist)", "rej5 asym", "rej5 exact", "rej5 local",
                     "rej0.1 local", "Bonf asym", "Bonf exact", "Bonf local", "BH", "s"], rows))
    return "\n".join(s) + "\n"


def VERIFY_SECTION(out):
    """Section I: dominant-pair confirmation rate per MSA, configuration and k."""
    R = out["records"]
    s = ["\n## I. Dominant-pair confirmation of binary hits (`hgsse.hits.verify`, M7.4)\n",
         "For the asymptotic Bonferroni hits of the binary `major_minor` scans (the strongest "
         f"{VERIFY_MAX_HITS}), `hgsse.hits.verify` recomputes each hit from the residues: at "
         "every column it keeps the commonest residue of the major class and of the minor "
         "class (the *dominant pair*), drops the rows carrying any other residue (or a gap) "
         "at any of the k columns, and tests the k-way term of the remaining 2^k table "
         "(1-df g2, exact conditional p). **confirmed** = exact p <= 0.05 / (hits verified); "
         "**nominal** = exact p <= 0.05; **kept** = median fraction of rows in the sub-table; "
         "**g2 ratio** = median dp g2 / binary g2. The omnibus (M17: the active residues of "
         "each column, samples carrying any other residue dropped rather than merged into an "
         "\"other\" class; no-k-way G2, parametric bootstrap with "
         f"{VERIFY_N_BOOT} replicates; `omnibus_log10_p_boot`) is computed for "
         f"the strongest {VERIFY_OMNIBUS_HITS}: **omni rej** = bootstrap p <= 0.05, **both "
         "null** = neither the sub-table nor the omnibus rejects at 0.05 (a collapse "
         "artefact). The sub-table shares rows with the binary table, so this is a "
         "specificity check, not an independent replication. Clade-strata hits are verified "
         "on pooled tables.\n"]
    rows = []
    for r in R:
        v = r.get("verify")
        if not v:
            continue
        rows.append([r["dataset"].replace("fs_fam_", ""), r["subset"], r["missing"], r["k"],
                     v.get("n_bonferroni"), v.get("n_verified"),
                     v.get("dp_confirmation_rate"), v.get("dp_nominal_rate"),
                     v.get("median_frac_kept"), v.get("median_dp_g2_ratio"),
                     v.get("n_omnibus"), v.get("omnibus_rate"), v.get("both_null_rate")])
    s.append(_table(["MSA", "subset", "missing", "k", "Bonf hits", "verified", "confirmed",
                     "nominal", "kept", "g2 ratio", "omnibus n", "omni rej", "both null"],
                    rows))
    by_k = {}
    for r in R:
        v = r.get("verify")
        if v and v.get("n_verified"):
            by_k.setdefault((r["subset"], r["k"]), []).append(v["dp_confirmation_rate"])
    if by_k:
        s.append("\nConfirmation rate by configuration and k (range over MSAs): " + "; ".join(
            f"{sub} k={k}: {_f(min(x), 2)}–{_f(max(x), 2)}" for (sub, k), x in sorted(by_k.items()))
            + ".\n")
    return "\n".join(s) + "\n"


CC_GATE = (0.9, 1.15, 5)   # spec 16.5: shuffle-null lambda_q95 in [0.9, 1.15], Bonf <= ~5


def _cc_gate(r):
    lq = r.get("lambda_q95")
    if lq is None or not r.get("n_evaluated"):
        return None
    b = r.get("n_bonferroni_asym") or 0
    return bool(CC_GATE[0] <= lq <= CC_GATE[1] and not r.get("lambda_q95_saturated")
                and b <= CC_GATE[2])


def _mq(r):
    q = r.get("sample_m_complete_q")
    return "–" if not q else f"{q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}/{q[3]:.0f}/{q[4]:.0f}"


def CC_SECTION(out):
    R = out["records"]
    D = out["datasets"]
    names = list(D)
    ks = sorted({r["k"] for r in R})
    pols = ["major", "symbol", "drop_site@0.1", "drop_site@0.3", "drop_site@0.5",
            "complete_case"]
    s = ["\n## 1b. Complete-case counting on the raw alignments (M7.3, spec §16.5)\n"]
    s.append("`Dataset.from_numpy(..., missing=\"complete_case\")`: nothing is imputed and no "
             "row is removed globally; every candidate's 2^k table counts only the rows that "
             "have a residue at all k of its columns (`m_complete` rows). Frequencies and the "
             "MAF filter use the rows present at each column. `major_minor`, same windows as "
             "above, CPU. **Gate (§16.5):** on the residue-shuffle null (residues permuted "
             "among the non-gap rows of each column, gaps kept) λ_q95 (scan histogram, "
             f"identifiable candidates) within {CC_GATE[0]}–{CC_GATE[1]} and asymptotic "
             f"Bonferroni counts of the order of the cleaned-alignment null (0–{CC_GATE[2]}).\n")
    s.append("\n**Residue-shuffle null, every policy** (λ_q95 from the scan histogram, `≥` = "
             "censored lower bound; testable = 1 − unidentifiable fraction; Bonferroni "
             "asymptotic / exact among retained hits, `>=` = retention cap reached):\n")
    rows = []
    gate_all = []
    for n in names:
        for k in ks:
            for pol in pols:
                r = _one(R, dataset=n, subset="null_residue_shuffle", reduction="major_minor",
                         missing=pol, k=k)
                if not r:
                    continue
                if not r.get("n_evaluated"):
                    rows.append([n.replace("fs_fam_", ""), k, pol, r.get("L"), 0, "–", "–", "–",
                                 "–", "–", "–", "no valid columns"])
                    continue
                g = _cc_gate(r) if pol == "complete_case" else None
                if pol == "complete_case":
                    gate_all.append(g)
                rows.append([n.replace("fs_fam_", ""), k, pol, r.get("n_valid_loci"),
                             r.get("n_evaluated"), r.get("frac_testable"),
                             _lsat(r, "lambda_q95"), r.get("lambda_q95_sample"),
                             _bonf(r, "n_bonferroni_asym"), _bonf(r, "n_bonferroni_exact"),
                             _mq(r) if pol == "complete_case" else "",
                             "" if g is None else ("pass" if g else "FAIL")])
    s.append(_table(["MSA", "k", "missing", "columns", "n_evaluated", "testable",
                     "λq95 (hist)", "λq95 sample", "Bonf asym", "Bonf exact",
                     "m_complete min/p10/med/p90/max (sample)", "gate"], rows))
    n_pass = sum(1 for g in gate_all if g)
    s.append(f"\n**Gate: {n_pass} of {len(gate_all)} complete-case configurations pass**"
             + (" — the gate is met.\n" if gate_all and n_pass == len(gate_all) else ".\n"))
    out.setdefault("cc_gate", dict(n_pass=n_pass, n_total=len(gate_all)))

    # real data: complete-case on raw vs the clean alignment
    s.append("\n**Real data: complete-case on the raw alignment vs the cleaned alignment** "
             "(clean = `hgsse.samples.clean_alignment` core columns × near-complete rows, "
             "residual gaps imputed, §2). `columns` = loci with a valid channel; "
             "λ from the random candidates (unsaturated); Bonferroni asymptotic among "
             "retained hits:\n")
    rows = []
    for n in names:
        for k in ks:
            rc = _one(R, dataset=n, subset="all", reduction="major_minor", missing="complete_case", k=k)
            rcn = _one(R, dataset=n, subset="null_residue_shuffle", reduction="major_minor",
                       missing="complete_case", k=k)
            rl = _one(R, dataset=n, subset="clean", k=k)
            rln = _one(R, dataset=n, subset="clean_null_residue_shuffle", k=k)
            if not rc:
                continue
            nt_c = (rc.get("n_evaluated") or 0) * (rc.get("frac_testable") or 0)
            nt_l = (rl.get("n_evaluated") or 0) * (rl.get("frac_testable") or 0) if rl else 0
            rows.append([n.replace("fs_fam_", ""), k, rc.get("n_valid_loci"),
                         rl.get("n_valid_loci") if rl else None, int(round(nt_c)),
                         int(round(nt_l)) if rl else None,
                         (nt_c / nt_l) if nt_l else None, _mq(rc), rl.get("M") if rl else None,
                         rc.get("lambda_gc_sample"), rl.get("lambda_gc_sample") if rl else None,
                         rc.get("lambda_q95_sample"), rl.get("lambda_q95_sample") if rl else None,
                         rcn.get("lambda_q95_sample") if rcn else None,
                         rln.get("lambda_q95_sample") if rln else None,
                         _bonf(rc, "n_bonferroni_asym"), _bonf(rl, "n_bonferroni_asym") if rl else "–",
                         rc.get("bonf_hits_median_m_complete")])
    s.append(_table(["MSA", "k", "columns CC (raw)", "columns clean", "testable CC",
                     "testable clean", "ratio", "m_complete (sample)", "M clean",
                     "λgc CC", "λgc clean", "λq95 CC", "λq95 clean", "λq95 CC null",
                     "λq95 clean null", "Bonf CC", "Bonf clean", "median m_complete (Bonf hits)"],
                    rows))

    # onehot
    oh = [r for r in R if r.get("missing") == "complete_case" and r.get("reduction") == "onehot"]
    if oh:
        s.append("\n**`onehot` (no gap channel under complete-case)** vs `onehot` + `symbol` "
                 "(gap channel), windows as §4:\n")
        rows = []
        for n in names:
            for k in ks:
                for sub in ("null_residue_shuffle", "all"):
                    for pol in ("symbol", "complete_case"):
                        r = _one(R, dataset=n, subset=sub, reduction="onehot", missing=pol, k=k)
                        if not r or not r.get("n_evaluated"):
                            continue
                        rows.append([n.replace("fs_fam_", ""), k, sub, pol, r.get("n_evaluated"),
                                     r.get("frac_testable"), _lsat(r, "lambda_q95"),
                                     r.get("lambda_q95_sample"), _bonf(r, "n_bonferroni_asym"),
                                     _bonf(r, "n_bonferroni_exact")])
        s.append(_table(["MSA", "k", "data", "missing", "n_evaluated", "testable",
                         "λq95 (hist)", "λq95 sample", "Bonf asym", "Bonf exact"], rows))

    # clade strata
    st = [r for r in R if "+clade_strata" in r.get("subset", "")]
    if st:
        s.append("\n**Complete-case with clade strata** (identity clusters of the *raw* "
                 "alignment, gaps ignored in the identity, clusters < "
                 f"{MIN_STRATUM} merged; a stratum is informative iff its complete count ≥ "
                 f"{MIN_STRATUM} and its table is identifiable):\n")
        rows = []
        for n in names:
            info = D[n].get("cc_clade_strata")
            for k in ks:
                for sub in ("null_residue_shuffle", "all"):
                    r0 = _one(R, dataset=n, subset=sub, reduction="major_minor",
                              missing="complete_case", k=k)
                    r = _find(R, dataset=n, k=k)
                    r = [x for x in r if x.get("subset", "").startswith(sub + "+clade_strata")]
                    if not r:
                        continue
                    r = r[0]
                    rows.append([n.replace("fs_fam_", ""), k, sub,
                                 info["strata"]["n_strata"] if info else None,
                                 r.get("frac_testable"), _lsat(r0, "lambda_q95"), _lsat(r, "lambda_q95"),
                                 r0.get("lambda_q95_sample"), r.get("lambda_q95_sample"),
                                 _bonf(r0, "n_bonferroni_asym"), _bonf(r, "n_bonferroni_asym"),
                                 r.get("sample_mean_n_informative")])
        s.append(_table(["MSA", "k", "data", "strata", "testable (strata)",
                         "λq95 hist CC", "λq95 hist CC+strata", "λq95 sample CC",
                         "λq95 sample CC+strata", "Bonf CC", "Bonf CC+strata",
                         "mean n_inf (sample)"], rows))
    s.append(CC_FINDINGS(out))
    return "\n".join(s) + "\n"


def CC_FINDINGS(out):
    """Plain conclusions for §1b, computed from the records."""
    R = out["records"]
    names = list(out["datasets"])
    ks = sorted({r["k"] for r in R})
    cc_null = [r for r in R if r.get("missing") == "complete_case" and r.get("reduction") ==
               "major_minor" and r.get("subset") == "null_residue_shuffle" and r.get("n_evaluated")]
    imp_null = [r for r in R if r.get("missing") in ("major", "symbol", "drop_site@0.3", "drop_site@0.5")
                and r.get("reduction") == "major_minor" and r.get("subset") == "null_residue_shuffle"
                and r.get("n_evaluated")]
    s = ["\n**Findings (§1b).** "]
    s.append(f"(1) On the residue-shuffle null complete-case gives λ_q95 "
             f"{_rng([r.get('lambda_q95') for r in cc_null])} (scan histogram) and "
             f"{_rng([r.get('n_bonferroni_asym') for r in cc_null])} asymptotic Bonferroni hits per "
             f"configuration, against λ_q95 {_rng([r.get('lambda_q95') for r in imp_null])} and "
             f"{_rng([r.get('n_bonferroni_asym') for r in imp_null])} hits (20000 = the retention "
             "cap, a lower bound) for `major`, `symbol` and `drop_site@0.3/0.5` on the same "
             "shuffled alignments. ")
    rat = []
    for n in names:
        for k in ks:
            rc = _one(R, dataset=n, subset="all", reduction="major_minor", missing="complete_case", k=k)
            rl = _one(R, dataset=n, subset="clean", k=k)
            if rc.get("n_evaluated") and rl.get("n_evaluated"):
                rat.append((rc["n_evaluated"] * rc.get("frac_testable", 1)) /
                           max(rl["n_evaluated"] * rl.get("frac_testable", 1), 1))
    s.append(f"(2) On the raw alignments complete-case tests {_rng(rat, 2)} × as many "
             "candidates as the cleaned alignments (every column passing the MAF filter stays), "
             "at the price of a per-candidate sample size (`m_complete`) that varies with the "
             "gap pattern. ")
    lc = [(_one(R, dataset=n, subset="all", reduction="major_minor", missing="complete_case", k=k).get("lambda_q95_sample"),
           _one(R, dataset=n, subset="clean", k=k).get("lambda_q95_sample")) for n in names for k in ks]
    lc = [(a, b) for a, b in lc if a and b]
    if lc:
        s.append(f"(3) The real-data inflation remains: λ_q95 (sample) complete-case "
                 f"{_rng([a for a, _ in lc])} vs cleaned {_rng([b for _, b in lc])} — "
                 "complete-case removes the gap artefact, not phylogeny or co-evolution. ")
    st_null = [r for r in R if r.get("subset", "").startswith("null_residue_shuffle+clade_strata")
               and r.get("n_evaluated")]
    st_real = [r for r in R if r.get("subset", "").startswith("all+clade_strata") and r.get("n_evaluated")]
    if st_real:
        s.append(f"(4) With clade strata (raw-alignment identity clusters) the shuffle null stays "
                 f"at λ_q95 {_rng([r.get('lambda_q95') for r in st_null])} with "
                 f"{_rng([r.get('n_bonferroni_asym') for r in st_null])} Bonferroni hits, and the "
                 f"real-data λ_q95 (sample) is {_rng([r.get('lambda_q95_sample') for r in st_real])}. "
                 "The stratified null drifts above 1.15 at k = 4, where few strata are "
                 "informative (small per-stratum complete sets give sparse tables); the gate "
                 "applies to unstratified complete-case.")
    return "".join(s) + "\n"


def _clade_rows(out):
    """(MSA, k, treatment, record) for the clean alignment without strata, with clade
    strata at each threshold, with size-matched random strata, and the residue-shuffle
    null."""
    R = out["records"]
    rows = []
    for n in out["datasets"]:
        for k in sorted({r["k"] for r in R}):
            for sub, lab in ([("clean", "none"), ("clean_null_residue_shuffle", "none (residue-shuffle null)")]
                             + [(f"clean_clade_strata_id{t}", f"clade strata id {t}") for t in CLADE_THRESHOLDS]
                             + [(f"clean_random_strata_id{t}", f"random strata (sizes of id {t})")
                                for t in CLADE_THRESHOLDS]):
                r = _one(R, dataset=n, subset=sub, k=k)
                if r:
                    rows.append((n, k, lab, sub, r))
    return rows


def CLADE_SECTION(out):
    D = out["datasets"]
    s = ["\n## 3b. Clade strata (spec §15.4 MSA gate; clean alignments, CPU)\n"]
    s.append("Identity clusters of the clean alignment (`hgsse.samples.identity_clusters`, "
             f"thresholds {', '.join(str(t) for t in CLADE_THRESHOLDS)}) used as sample strata "
             f"(`scan(..., strata=labels)`, `min_stratum_size` = {MIN_STRATUM}). Clusters "
             f"smaller than {MIN_STRATUM} are merged into one remainder stratum "
             "(`strata_from_groups(..., small=\"merge\")`), so every sample is counted. "
             "`random strata` permute the clade labels (same stratum sizes, no clade "
             "information): the cost of splitting the tables, without the structure. "
             "λ from the scan histogram (λ_gc median, λ_q95 95th percentile); λgc sample "
             "from the random candidates; Bonferroni counts among retained hits at 0.05. "
             "Power-cost indicators: counted strata, the share of samples in counted strata, "
             "mean informative strata per sampled candidate and per Bonferroni hit.\n")
    rows = []
    for n in D:
        cs = D[n].get("clade_strata", {})
        for key, v in cs.items():
            c, g = v["clusters"], v["strata"]
            rows.append([n.replace("fs_fam_", ""), key, c["n_samples"], c["n_clusters"],
                         g["n_large_groups"], g["n_samples_small"], g["n_strata"],
                         g["sizes_max"], c["seconds"]])
    s.append(_table(["MSA", "threshold", "M (clean)", "clusters", "clusters ≥ 20",
                     "samples in merged remainder", "strata", "largest stratum", "clustering s"],
                    rows))
    rows = []
    for n, k, lab, sub, r in _clade_rows(out):
        rows.append([n.replace("fs_fam_", ""), k, lab, r.get("M"), _lsat(r, "lambda_gc"),
                     _lsat(r, "lambda_q95"), r.get("lambda_gc_sample"), r.get("lambda_q95_sample"),
                     _bonf(r, "n_bonferroni_asym"), _bonf(r, "n_bonferroni_exact"),
                     _bonf(r, "n_bonferroni_local"),
                     r.get("strata_n_counted"), r.get("strata_frac_samples_counted"),
                     r.get("sample_mean_n_informative"), r.get("bonf_hits_mean_n_informative")])
    s.append(_table(["MSA", "k", "strata", "M", "λgc (hist)", "λq95 (hist)", "λgc sample",
                     "λq95 sample", "Bonf asym", "Bonf exact", "Bonf local", "strata counted",
                     "frac samples counted", "mean n_inf (sample)", "mean n_inf (Bonf hits)"],
                    rows))
    s.append("\n`≥` marks a histogram λ censored by the |z| ≥ 12 overflow bin; the summary "
             "below therefore uses the unsaturated λ_q95 of the random candidates.\n")
    summ = _clade_summary(out)
    s.append("Per treatment and k: median (min–max over MSAs) ratio of λ_q95 with strata to "
             "λ_q95 without; the share of the excess over the residue-shuffle null that the "
             "strata remove, `(λ_none − λ_strata) / (λ_none − λ_shuffle)` on λ_q95; and "
             "Bonferroni counts summed over the MSAs:\n")
    rows = []
    for sub, v in summ.items():
        for k in sorted({x["k"] for x in v}):
            vk = [x for x in v if x["k"] == k]
            rat = [x["q95_ratio"] for x in vk]
            rem = [x["excess_removed"] for x in vk if x["excess_removed"] is not None]
            rows.append([sub.replace("clean_", ""), k,
                         f"{np.median(rat):.2f} ({min(rat):.2f}–{max(rat):.2f})",
                         (f"{100 * np.median(rem):.0f} % ({100 * min(rem):.0f}–{100 * max(rem):.0f} %)"
                          if rem else "n/a"),
                         sum(x["bonf"] or 0 for x in vk), sum(x["bonf_base"] or 0 for x in vk),
                         sum(x["bonf_shuffle"] or 0 for x in vk)])
    s.append(_table(["treatment", "k", "λq95 ratio", "excess removed", "Bonf with strata",
                     "Bonf without", "Bonf shuffle null"], rows))
    s.append(CLADE_VERDICT(summ))
    return "\n".join(s) + "\n"


def _lsat(r, key):
    v = r.get(key)
    if v is None:
        return None
    return ("≥" if r.get(key + "_saturated") else "") + _f(v)


def _clade_summary(out):
    """Per (treatment, MSA, k): lambda_q95 (random-candidate, unsaturated) relative to the
    unstratified clean alignment and to its residue-shuffle null."""
    R = out["records"]
    summ = {}
    for n, k, lab, sub, r in _clade_rows(out):
        if sub in ("clean", "clean_null_residue_shuffle"):
            continue
        base = _one(R, dataset=n, subset="clean", k=k)
        shuf = _one(R, dataset=n, subset="clean_null_residue_shuffle", k=k)
        lq, lb = r.get("lambda_q95_sample"), base.get("lambda_q95_sample") if base else None
        if not lq or not lb:
            continue
        ls = shuf.get("lambda_q95_sample") if shuf else None
        rem = (lb - lq) / (lb - ls) if (ls is not None and lb - ls > 0.05) else None
        summ.setdefault(sub, []).append(dict(
            msa=n, k=k, q95_ratio=lq / lb, excess_removed=rem,
            bonf=r.get("n_bonferroni_asym"), bonf_base=base.get("n_bonferroni_asym"),
            bonf_shuffle=shuf.get("n_bonferroni_asym") if shuf else None))
    return summ


def CLADE_VERDICT(summ):
    """Plain conclusion, computed from the numbers above."""
    t0 = CLADE_THRESHOLDS[0]
    best = None
    txt = "\n**Verdict (clade strata, §15.4 MSA gate).** "
    parts = []
    for t in CLADE_THRESHOLDS:
        v = summ.get(f"clean_clade_strata_id{t}", [])
        if not v:
            continue
        rat = float(np.median([x["q95_ratio"] for x in v]))
        rem = [x["excess_removed"] for x in v if x["excess_removed"] is not None]
        mrem = float(np.median(rem)) if rem else None
        b, b0 = sum(x["bonf"] or 0 for x in v), sum(x["bonf_base"] or 0 for x in v)
        parts.append(f"at identity {t}, λ_q95 falls to a median {rat:.2f} of its unstratified "
                     "value" + (f" and {100 * mrem:.0f} % of the excess over the shuffle null "
                                "is removed" if mrem is not None else "") +
                     f"; Bonferroni hits {b0:,} → {b:,} (summed over MSAs and orders)")
        if best is None or rat < best[1]:
            best = (t, rat, mrem)
    txt += "Clade strata " + "; ".join(parts) + ". "
    rnd = summ.get(f"clean_random_strata_id{t0}", [])
    if rnd:
        rr = float(np.median([x["q95_ratio"] for x in rnd]))
        txt += (f"Random strata with the same sizes leave λ_q95 at {rr:.2f} of its value, so "
                "the reduction comes from the clade information, not from splitting the "
                "tables. ")
    if best is not None:
        t, rat, mrem = best
        if rat < 0.9:
            txt += ("**Clade strata reduce the inflation on cleaned alignments, but do not "
                    "remove it**" if (mrem is None or mrem < 0.9) else
                    "**Clade strata remove most of the inflation on cleaned alignments**")
            txt += (f" (best threshold here: {t}). The remaining excess is within-clade "
                    "shared ancestry and genuine co-evolution, which strata cannot separate "
                    "(§15.5): clade-stratified hits are still not evidence of co-evolution "
                    "without a phylogeny-aware null. ")
            meds = {}
            for t_ in CLADE_THRESHOLDS:
                rem = [x["excess_removed"] for x in summ.get(f"clean_clade_strata_id{t_}", [])
                       if x["excess_removed"] is not None]
                if rem:
                    meds[t_] = float(np.median(rem))
            if len(meds) > 1:
                lo, hi = min(meds.values()), max(meds.values())
                if hi - lo < 0.05:
                    txt += ("The two thresholds remove a similar share of the excess (median "
                            + ", ".join(f"{100 * v:.0f} % at {t_}" for t_, v in meds.items())
                            + "). Neither dominates: compare the Bonferroni counts with "
                            "the samples left in the merged remainder and the informative "
                            "strata per candidate at high k (`mean n_inf`, the power cost) in "
                            "the tables above.\n")
                else:
                    txt += ("Median share of the excess removed: "
                            + ", ".join(f"{100 * v:.0f} % at {t_}" for t_, v in meds.items())
                            + ". Finer clusters leave more samples in the merged remainder and "
                            "fewer informative strata per candidate at high k (`mean n_inf`).\n")
            else:
                txt += "\n"
        else:
            txt += "**Clade strata do not reduce the inflation materially.**\n"
    return txt


def _rng(vals, nd=3):
    v = [x for x in vals if x is not None and isinstance(x, (int, float)) and math.isfinite(x)]
    if not v:
        return "–"
    lo, hi = min(v), max(v)
    return f"{_f(lo, nd)}–{_f(hi, nd)}" if lo != hi else _f(lo, nd)


def MSA_FINDINGS(out):
    R = out["records"]
    names = list(out["datasets"].keys())
    ks = sorted({r["k"] for r in R})
    k3 = 3 if 3 in ks else ks[-1]
    s = ["\n## Findings\n"]
    col = [r for r in R if r["subset"] in ("null_column_shuffle", "clean_null_column_shuffle")
           and r.get("n_evaluated")]
    s.append(f"1. **With real marginals and no dependence, the test is calibrated.** Over all "
             f"{len(col)} column-shuffle configurations (M = {_rng([r['M'] for r in col])}, "
             f"k = {_rng([r['k'] for r in col])}): λgc {_rng([r.get('lambda_gc_sample') for r in col])}, "
             f"asymptotic rejection at 5 % {_rng([r.get('rej_asym_5pct') for r in col])}, at 0.1 % "
             f"{_rng([r.get('rej_asym_0.1pct') for r in col])}, exact-test rejection at 5 % "
             f"{_rng([r.get('rej_exact_5pct') for r in col])} (conservative, as documented), and "
             f"{sum(r.get('n_bonferroni_asym') or 0 for r in col)} asymptotic Bonferroni hits in "
             f"total. Sparse-cell anti-conservatism is not an issue at these M.\n")
    ratios, nb = [], []
    for n in names:
        for pol in ("major", "symbol", "drop_site@0.3", "drop_site@0.5"):
            r = _one(R, dataset=n, subset="all", reduction="major_minor", missing=pol, k=k3)
            rn = _one(R, dataset=n, subset="null_residue_shuffle", reduction="major_minor",
                      missing=pol, k=k3)
            if r.get("lambda_gc_sample") and rn.get("lambda_gc_sample"):
                ratios.append(rn["lambda_gc_sample"] / r["lambda_gc_sample"])
                nb.append(rn.get("n_bonferroni_asym"))
    s.append(f"2. **In the raw gappy alignments the gap pattern alone reproduces the inflation.** "
             f"With residues shuffled among non-gap rows (gaps kept), λgc at k = {k3} is "
             f"{_rng(ratios, 2)} × the real-data value across MSAs and the `major`, `symbol`, "
             f"`drop_site@0.3/0.5` policies, and the shuffled data still give "
             f"{_rng(nb)} asymptotic Bonferroni hits (lower bounds where capped). The mechanism is "
             "the mixture effect of population structure: fragments and block deletions make "
             "gaps co-occur across many columns, so the rows split into 'gapped' and "
             "'ungapped' subpopulations with different symbol frequencies. Imputing the major "
             "symbol (`major`, `drop_site`) or coding the gap as minor (`symbol`) both turn this "
             "into association at every order. The gap indicators alone give λgc "
             f"{_rng([_one(R, dataset=n, subset='gap_indicators_only', k=ks[0]).get('lambda_gc_sample') for n in names])} at k = {ks[0]} "
             f"and {_rng([_one(R, dataset=n, subset='gap_indicators_only', k=ks[-1]).get('lambda_gc_sample') for n in names])} at k = {ks[-1]}.\n")
    oh = [_one(R, dataset=n, subset="all", reduction="onehot", missing="symbol", k=ks[0]) for n in names]
    s.append(f"3. **Policies.** With `onehot` + `symbol` the gap channel "
             f"dominates: the fraction of top-100 k = {ks[0]} hits containing a gap channel is "
             f"{_rng([(r.get('gap') or {}).get('frac_top_with_gap_channel') for r in oh])} across MSAs (1 = all of them). "
             "`drop_site` only removes columns; "
             "with `max_missing` 0.3–0.5 most columns survive and nothing changes, and at 0.1 "
             "most or all columns disappear in the gappier MSAs (L = 0 for 1miq and 4cmq) while "
             "the residue-shuffle null of the surviving columns is still inflated "
             f"(3uyi, k = {k3}: λgc {_f(_one(R, dataset=names[0], subset='null_residue_shuffle', missing='drop_site@0.1', k=k3).get('lambda_gc_sample'))}). "
             "Top-100 hit sets overlap little between `major` and `symbol` (Jaccard table), "
             "i.e. the policy changes *which* tuples are reported, not just how many. The "
             "Spearman correlation between G² and the tuple's gap fraction (all k) is "
             f"{_rng([(r.get('gap') or {}).get('spearman_g2_vs_tuple_gapfrac_sample') for r in R if r['subset'] == 'all' and r['reduction'] == 'major_minor' and r['missing'] == 'major'], 2)} "
             "under `major` and "
             f"{_rng([(r.get('gap') or {}).get('spearman_g2_vs_tuple_gapfrac_sample') for r in R if r['subset'] == 'all' and r['reduction'] == 'major_minor' and r['missing'] == 'symbol'], 2)} "
             "under `symbol`: neither policy is neutral with respect to gaps. `symbol` gives "
             "lower λgc than `major` at k >= 3, but its residue-shuffle null is as inflated as "
             "the real data (table above), so the reduction is not a fix.\n")
    cl = [_one(R, dataset=n, subset="clean", k=k) for n in names for k in ks]
    cln = [_one(R, dataset=n, subset=sub, k=k) for n in names for k in ks
           for sub in ("clean_null_residue_shuffle",)]
    s.append(f"4. **Removing fragment rows fixes the gap artefact; what remains is phylogeny + "
             f"co-evolution.** On the clean alignments the residue-shuffle null gives λgc "
             f"{_rng([r.get('lambda_gc_sample') for r in cln])}, 5 % rejection "
             f"{_rng([r.get('rej_asym_5pct') for r in cln])} and "
             f"{_rng([r.get('n_bonferroni_asym') for r in cln])} Bonferroni hits per configuration "
             f"(the few hits come from the residual < 1.1 % imputed gaps). The real clean data "
             f"remain strongly inflated: λgc by k = {', '.join(str(k) for k in ks)}: " +
             "; ".join(f"{n.replace('fs_fam_', '')} " + "/".join(
                 _f(_one(R, dataset=n, subset='clean', k=k).get('lambda_gc_sample')) for k in ks)
                 for n in names) +
             ". Inflation falls steeply with k but is far above 1 at k = 4. The exact test does "
             "not change this (it is a sampling-variance correction, not a dependence one).\n")
    rat = []
    for n in names:
        rf = _one(R, dataset=n, subset="clean_filter_id0.62", k=k3)
        rr = _find(R, dataset=n, subset="clean_random_matched_id0.62", k=k3)
        if rf.get("lambda_gc_sample") and rr:
            rat.append(rf["lambda_gc_sample"] / np.mean([x["lambda_gc_sample"] for x in rr]))
    s.append(f"5. **Inflation tracks redundancy.** At matched M, a 62 %-identity greedy filter "
             f"lowers λgc at k = {k3} to {_rng(rat, 2)} of the random-subset value (table in §3); "
             "the 0.9 filter changes little. Part of the inflation is therefore clustering of "
             "near-identical sequences (phylogeny), which a redundancy filter or sequence "
             "weighting addresses; the rest persists in the most diverse subsets.\n")
    lo = [_one(R, dataset=n, subset="clean", k=k).get("rej_local_5pct") for n in names for k in ks]
    lb = [_one(R, dataset=n, subset="clean", k=k).get("n_bonferroni_local") for n in names for k in ks]
    s.append(f"6. **The site-side local null rescales the bulk but not the tail**, as documented "
             f"for population structure: on the clean data local-null rejection at 5 % is "
             f"{_rng(lo)}, but {_rng(lb)} Bonferroni hits survive per configuration. On the raw "
             "alignments the stratum lambdas hit the histogram ceiling (37.5) and the local "
             "null cannot correct at all (e.g. `onehot`/`symbol` k = 2 keeps >= 20000 local-null "
             "Bonferroni hits on the residue-shuffle null).\n")
    s.append("7. **What cannot be separated here.** Real MSAs contain genuine co-evolution "
             "(contacts), and the clean-data inflation is a mixture of that and phylogenetic "
             "structure. Without structures/contact maps (not used here) or a phylogeny-aware "
             "null, HGSSE's g2 cannot tell them apart: both are sample-side dependence. The "
             "redundancy ablation bounds the phylogenetic part only loosely. Whether k = 3–4 "
             "hits on clean data are real higher-order co-evolution is undetermined.\n")
    s.append("\n## Recommendations\n")
    s.append("- **Do not scan raw gappy MSAs with the imputing missing policies.** "
             "`major`, `symbol` and `drop_site` (0.1–0.5) all let the shared gap pattern create "
             "thousands of Bonferroni hits on data with no residue dependence. Either use "
             "`missing=\"complete_case\"` (§1b: calibrated on the residue-shuffle null of the "
             "raw alignments, keeps every column) or remove fragment rows (e.g. <= 10 % gaps "
             "over the core columns) and very gappy columns first and impute the remaining "
             "sparse gaps with `major` (clean-null λ ≈ 1; `hgsse.samples.clean_alignment`).\n"
             "- If gaps must be kept, report hits that involve gap channels or gappy "
             "columns as indel co-occurrence, not residue interaction, and run the "
             "residue-shuffle null (cheap: one permutation per column) to see how much of the "
             "signal the gap pattern alone produces.\n"
             "- Engine/docs: (a) document that `lambda_gc`, `lambda_q95` and the local-null "
             "lambdas saturate at 316.6 / 37.5 because the histogram stops at |z| = 12 (all "
             "silently); expose a flag or widen the range (done in M7.1). (b) Per-candidate "
             "complete-case counting (`missing=\"complete_case\"`, M7.3, §1b) removes the gap "
             "artefact without discarding rows or columns globally. (c) Sample-side control for phylogeny: "
             "identity clusters as clade strata (`hgsse.samples.identity_clusters` + "
             "`strata_from_groups`, section 3b) or as a redundancy filter (section 3); "
             "sequence weights are not implemented.\n"
             "- Treat MSA hits at every k as unconfirmed co-variation: compare with a "
             "clade-stratified rerun (section 3b), a redundancy-filtered rerun at matched M "
             "and with external contact maps.\n")
    s.append("\n## Limitations of this validation\n")
    s.append("- Windows are local (W = 30 for k = 2–3, 12 for k = 4; smaller for onehot), so "
             "long-range contacts are not scanned.\n"
             "- The random-sample rejection rates and sample lambdas have binomial error "
             f"(n = {out['n_sample']} candidates, ≈ ±0.3 % at 5 %).\n"
             "- Bonferroni counts marked `>=` hit the 20000-hit retention cap (lower bounds). "
             "Exact-p Bonferroni counts are taken over the retained hits only (all candidates "
             "with asymptotic p <= 100 × the Bonferroni level); the exact p is not monotone in "
             "G², so a candidate outside that set could in principle also pass.\n"
             "- The clean subset selection (core-column threshold, 10 % row threshold) is "
             "one reasonable choice, not tuned.\n")
    return "".join(s)


if __name__ == "__main__":
    main()
