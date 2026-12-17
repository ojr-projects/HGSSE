#!/usr/bin/env python
"""Real-data validation of HGSSE, regime 2: yeast BY x RM segregants (extreme recombination
LD, no population structure).

Run from the repository root:

    .venv/bin/python validation/yeast.py --device cpu           # full run -> results/yeast.{json,md}
    .venv/bin/python validation/yeast.py --device cpu --quick   # reduced run -> results/yeast.quick.*

The committed results were produced with --device cpu: the GPU returns identical hits and
counts, but its g2 histogram mis-bins some near-degenerate tables (engine bug), which biases
lambda_gc / lambda_q95 / local-null values by up to a few percent on dense LD windows.
Seeds are fixed (--seed, default 0); CPU results are deterministic.

Data (read-only, never modified): 2,110 segregants x 28,220 biallelic markers (int8 in
{-1,+1}, no missing), marker table (16 chromosomes) and a list of 435 LD-pruned markers (see
DATA_DIR). The whole genotype matrix is small (60 MB), so it is read directly; a compressed
bit-packed copy plus the marker table is cached in validation/cache/yeast_slice.npz and
rebuilt when missing (or with --rebuild-cache). Coding: bit 1 = genotype +1.

Designs:
  (a) within-chromosome windows on four marker layouts -- dense (all 28,220), every 10th,
      every 50th marker of each chromosome, and the 435 LD-pruned markers. W constant
      (invalid) padding columns are placed between chromosomes and the dataset is built with
      compact=False, so a window of span <= W never contains sites of two chromosomes.
      Windows are not nulls: k=2 is plain linkage, and k=4 terms can be genuine (crossover
      interference couples non-adjacent intervals). k=3 and k=5 terms vanish in a cross
      whose two parental alleles are exchangeable (every odd-order log-linear term changes
      sign under a global allele flip), so they are near-nulls up to segregation distortion.
      g2 rankings are contrasted with coinfo rankings.
  (b) cross-chromosome null on the LD-pruned markers: markers are interleaved round-robin
      over the 16 chromosomes (locus = 16*j + chr - 1, invalid padding where a chromosome
      has fewer markers), and explicit pattern tables keep only offset sets whose residues
      mod 16 are all distinct, i.e. tuples whose sites are all on different chromosomes.
      Unlinked loci in a cross segregate independently, so every such tuple is null for
      g2 at every k, except for genuine segregation distortion / genetic incompatibility
      (k = 2), which we report rather than assume away. A two-block version of the same
      layout is used for null="block_permute".
  Sample structure: the 2,110 segregants are not independent draws -- the pairwise identity
  -by-state distribution has a heavy low tail (sibling spores of one tetrad share ~1/3 of
  alleles) and allele frequencies are far closer to 0.5 than binomial sampling allows
  (2:2 segregation within tetrads). The script measures this with
  hgsse.samples.relatedness, scores the IBS-inferred groups against the true tetrads
  (family_id in dev_pheno.tsv), and repeats the cross-chromosome null on one sample per
  true tetrad, one per inferred group, and with the tetrads as sample strata.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))

import hgsse  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402
from hgsse._native import core  # noqa: E402
from hgsse import samples as hs  # noqa: E402
from hgsse.hits import clump as hgsse_clump  # noqa: E402

DATA_DIR = "/home/oliver/code/Multicollis-maximalis/scratch/09_scalefree_me/dev"
GENO = os.path.join(DATA_DIR, "dev_geno.bin")
MARKERS = os.path.join(DATA_DIR, "dev_markers.tsv")
PRUNED = os.path.join(DATA_DIR, "pruned_markers.tsv")
PHENO = os.path.join(DATA_DIR, "dev_pheno.tsv")      # family_id = true tetrad (registry 2.2)
SHAPE = (2110, 28220)
CACHE = os.path.join(HERE, "cache", "yeast_slice.npz")
RESULTS = os.path.join(HERE, "results")
MAF = 0.05
ALPHAS = (0.05, 0.01, 0.001)
ALPHA_KEYS = ("05", "01", "001")
CLUMP_D = 5
N_CHR = 16
SIB_IBS = 0.30          # pairs below this genome-wide IBS are treated as sibling spores

# ---------------------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------------------


def build_cache(log):
    log("building cache from the raw genotype file")
    X = (np.fromfile(GENO, dtype=np.int8).reshape(SHAPE) == 1).astype(np.uint8)
    mk = np.genfromtxt(MARKERS, delimiter="\t", names=True, dtype=None, encoding=None)
    pr = np.genfromtxt(PRUNED, delimiter="\t", names=True, dtype=None, encoding=None)
    if not np.array_equal(mk["idx"], np.arange(SHAPE[1])):
        raise RuntimeError("unexpected marker table order")
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, X_packed=np.packbits(X, axis=1), n_markers=SHAPE[1],
                        chrom=mk["chr"].astype(np.int64), pos=mk["pos"].astype(np.int64),
                        pruned=pr["raw_idx"].astype(np.int64))
    log(f"  wrote {CACHE} ({os.path.getsize(CACHE) / 1e6:.1f} MB)")


def load(rebuild, log):
    if rebuild or not os.path.exists(CACHE):
        build_cache(log)
    z = np.load(CACHE)
    X = np.unpackbits(z["X_packed"], axis=1, count=int(z["n_markers"]))
    return dict(X=X, chrom=z["chrom"], pos=z["pos"], pruned=np.sort(z["pruned"]))


# ---------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------
# Generic measurement helpers (duplicated from validation/human_ld.py on purpose: each script is
# self-contained)
# ---------------------------------------------------------------------------------------
def provenance():
    def git(*a):
        try:
            return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except Exception:  # pragma: no cover
            return None
    dirty = git("status", "--porcelain", "--", "python", "src")
    return dict(git_head=git("rev-parse", "HEAD"), engine_tree_dirty=bool(dirty),
                engine_dirty_files=dirty.splitlines() if dirty else [],
                hgsse_version=hgsse.__version__, numpy=np.__version__)


def hist_summary(res):
    """frac_unidentifiable, lambda_gc (median), lambda_q95 and asymptotic rejection rates
    over ALL identifiable candidates, from the scan's signed-z histogram (rates interpolated
    linearly inside the 0.05-wide |z| bin that holds the threshold)."""
    n_unid = int(res.extra.get("n_unidentifiable", 0))
    h = cal.remove_unidentifiable(res.histogram, n_unid)
    a = cal.abs_z_counts(h).astype(np.float64)
    n_id = a.sum()
    # The histogram's last bin is |z| >= 12: a quantile that falls there is only known to be
    # >= 12, so lambda_gc saturates at 144/0.4549 = 316.5 and lambda_q95 at 144/3.841 = 37.5.
    zmed = float(cal.hist_abs_z_quantile(h, 0.5)) if n_id else None
    z95 = float(cal.hist_abs_z_quantile(h, 0.95)) if n_id else None
    out = dict(n_unidentifiable=n_unid,
               frac_unidentifiable=n_unid / res.n_evaluated if res.n_evaluated else None,
               lambda_gc=float(res.lambda_gc) if n_id else None,
               lambda_q95=float(cal.lambda_from_histogram(h, 0.95)) if n_id else None,
               lambda_gc_censored=bool(n_id and zmed >= 12.0),
               lambda_q95_censored=bool(n_id and z95 >= 12.0),
               frac_abs_z_ge_12=float(a[-1] / n_id) if n_id else None)
    for al, key in zip(ALPHAS, ALPHA_KEYS):
        z = float(stats.norm.isf(al / 2))
        j = z / 0.05
        jf = int(np.floor(j))
        above = a[jf + 1:].sum() + a[jf] * (1.0 - (j - jf))
        out[f"rej_asym_hist_{key}"] = float(above / n_id) if n_id else None
    return out


def sample_candidates(topo, L, c, col_valid, n, rng):
    """Uniform random sample (with replacement) of n valid candidates, by rejection
    sampling of ranks (holes and candidates touching invalid columns are rejected); if the
    topology has at most n valid candidates, all of them are returned instead."""
    total = topo.count(L, c)
    if total <= n:
        _, loci, cols = topo.enumerate(L, c)
        ok = col_valid[cols].all(axis=1).astype(bool)
        return np.ascontiguousarray(loci[ok]), np.ascontiguousarray(cols[ok]), "all"
    size = topo.rank_space_size(L, c)
    loci, cols = [], []
    while len(loci) < n:
        for r in rng.integers(0, size, size=4 * n):
            d = topo.decode(int(r), L, c)
            if d is None or not all(col_valid[x] for x in d[1]):
                continue
            loci.append(d[0])
            cols.append(d[1])
            if len(loci) >= n:
                break
    return (np.asarray(loci, dtype=np.int64), np.asarray(cols, dtype=np.int64),
            "random_with_replacement")


def sample_rates(ds, res, loci, cols, how):
    """Rejection rates of asymptotic, exact and local-null p over sampled candidates
    (identifiable candidates only)."""
    a = core().annotate_columns(ds.bits, np.ascontiguousarray(cols), True, 0)
    unid = a["unidentifiable"].astype(bool)
    keep = ~unid
    lp_a = a["log10_p"][keep]
    lp_e = a["log10_p_exact"][keep]
    out = dict(n_sample=int(cols.shape[0]), sample_kind=how,
               sample_frac_unidentifiable=float(unid.mean()),
               n_sample_identifiable=int(keep.sum()))
    lp_l = None
    if res.local_null is not None:
        asg = res.local_null.assign(loci[keep], cols[keep])
        lp_l = res.local_null.adjust_log10_p(a["g2"][keep], asg["lam"])
    for al, key in zip(ALPHAS, ALPHA_KEYS):
        t = np.log10(al)
        out[f"rej_asym_{key}"] = float(np.mean(lp_a <= t)) if keep.any() else None
        out[f"rej_exact_{key}"] = float(np.mean(lp_e <= t)) if keep.any() else None
        out[f"rej_local_{key}"] = (float(np.mean(lp_l <= t))
                                   if lp_l is not None and keep.any() else None)
    out["sample_mean_g2"] = float(np.mean(a["g2"][keep])) if keep.any() else None
    if keep.sum() >= 50:   # unsaturated lambdas from the random sample (identifiable only)
        out["sample_lambda_gc"] = float(np.median(a["g2"][keep]) / float(stats.chi2.ppf(0.5, 1)))
        out["sample_lambda_q95"] = float(np.quantile(a["g2"][keep], 0.95) / float(stats.chi2.ppf(0.95, 1)))
    # sparse-cell diagnostic: split identifiable candidates by their smallest observed cell
    if keep.any():
        g2 = a["g2"][keep]
        minc = a["table"][keep].min(axis=1)
        med = float(stats.chi2.ppf(0.5, 1))
        q95 = float(stats.chi2.ppf(0.95, 1))
        for name, m in (("mincell_lt5", minc < 5), ("mincell_ge5", minc >= 5)):
            out[f"sample_frac_{name}"] = float(m.mean())
            if m.sum() >= 200:
                out[f"sample_lambda_gc_{name}"] = float(np.median(g2[m]) / med)
                out[f"sample_lambda_q95_{name}"] = float(np.quantile(g2[m], 0.95) / q95)
                out[f"rej_asym_05_{name}"] = float(np.mean(lp_a[m] <= np.log10(0.05)))
                out[f"rej_exact_05_{name}"] = float(np.mean(lp_e[m] <= np.log10(0.05)))
            else:
                for p in ("sample_lambda_gc_", "sample_lambda_q95_", "rej_asym_05_", "rej_exact_05_"):
                    out[p + name] = None
    return out


def clump(loci, d=CLUMP_D):
    """Greedy LD-echo clumping (hgsse.hits.clump) of hits already sorted by decreasing score:
    a hit is an echo if every one of its sites is within d loci of the corresponding site of
    a stronger index hit. Returns (n_index, n_echo, index_positions)."""
    c = hgsse_clump(np.asarray(loci, dtype=np.int64), d)
    return c.n_index, c.n_echo, c.index_positions.tolist()


def hit_counts(res, top_k):
    """Bonferroni / BH counts at 0.05 from the retained top-K hits, with censoring flags."""
    h = res.hits
    n = len(h)
    t = np.log10(0.05)
    g2_bonf = float(stats.chi2.isf(0.05 / res.n_evaluated, 1)) if res.n_evaluated else None
    out = dict(n_retained=n, g2_bonferroni_threshold=g2_bonf)
    if n == 0:
        out.update(n_bonferroni_asym=0, n_bonferroni_exact=0, n_bonferroni_local=0,
                   n_bh_hits=0, hits_censored=False)
        return out, np.zeros(0, dtype=bool)
    sel = h["log10_p_bonf"] <= t
    out["n_bonferroni_asym"] = int(sel.sum())
    out["n_bonferroni_exact"] = int((h["log10_p_exact_bonf"] <= t).sum())
    out["n_bonferroni_local"] = (int((h["log10_p_local_bonf"] <= t).sum())
                                 if "log10_p_local_bonf" in h.column_names else None)
    out["n_bh_hits"] = int((h["log10_q_bh"] <= t).sum())
    # all asymptotic Bonferroni hits retained iff the list is not full or its last score is
    # below the threshold; same for BH (last retained q above 0.05)
    full = n >= top_k
    out["hits_censored"] = bool(full and float(h["g2"][-1]) >= g2_bonf)
    out["bh_censored"] = bool(full and float(h["log10_q_bh"][-1]) <= t)
    return out, sel




# ---------------------------------------------------------------------------------------
# Regime-specific layouts and designs
# ---------------------------------------------------------------------------------------
def load_families():
    """True tetrad IDs (registry §2.2): column family_id of dev_pheno.tsv, rows aligned 1:1
    with dev_geno.bin. Returns an int64 label per segregant (0.. in order of appearance) and
    the raw IDs."""
    ids = []
    with open(PHENO) as f:
        head = f.readline().rstrip("\n").split("\t")
        j = head.index("family_id")
        for line in f:
            ids.append(line.rstrip("\n").split("\t")[j])
    if len(ids) != SHAPE[0]:
        raise RuntimeError(f"{PHENO}: {len(ids)} rows, expected {SHAPE[0]}")
    _, first, inv = np.unique(np.asarray(ids), return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    return rank[inv].astype(np.int64), ids


def _pair_mask(groups, iu):
    return groups[iu[0]] == groups[iu[1]]


def sample_diagnostics(data, family, log):
    """Relatedness / tetrad diagnostics through hgsse.samples.relatedness (IBS on every 10th
    marker; allele-frequency dispersion on all markers), inferred sibling groups (connected
    components of pairs with IBS < SIB_IBS) and their agreement with the true tetrads."""
    X = data["X"]
    M = X.shape[0]
    rel = hs.relatedness(X, low=SIB_IBS, high=1 - SIB_IBS, ibs_markers=10, group="low",
                         expected_freq=0.5)
    lab = rel.groups
    rd = rel.to_dict()
    P = X[:, ::10].astype(np.float32) * 2 - 1
    G = P @ P.T / P.shape[1]
    iu = np.triu_indices(M, 1)
    ibs = (G[iu] + 1) / 2
    fam_pair = _pair_mask(family, iu)
    low = ibs < SIB_IBS
    chrom = data["chrom"]
    same = chrom[1:] == chrom[:-1]
    match = (X[:, 1:] == X[:, :-1]).mean(0)[same]
    fsz = np.bincount(family)
    d = dict(M=int(M), n_markers=int(X.shape[1]),
             freq_sd_observed=rd["freq_sd_observed"], freq_sd_binomial=rd["freq_sd_binomial"],
             freq_min=float(X.mean(0).min()), freq_max=float(X.mean(0).max()),
             ibs_mean=rd["ibs_mean"], ibs_sd=rd["ibs_sd"],
             n_pairs_ibs_lt_030=rd["n_pairs_low"], n_pairs_ibs_gt_070=rd["n_pairs_high"],
             n_pairs_ibs_lt_030_normal_expected=rd["n_pairs_low_expected"],
             n_pairs_ibs_gt_070_normal_expected=rd["n_pairs_high_expected"],
             expected_ibs_sd_independent=rd["expected_ibs_sd"],
             sib_groups=int(rd["n_groups"]), sib_group_size_counts=rd["group_size_counts"],
             relatedness_seconds=rd["seconds"],
             adjacent_marker_match_median=float(np.median(match)),
             adjacent_marker_match_q01=float(np.quantile(match, 0.01)),
             adjacent_marker_match_mean=float(match.mean()))
    # ground truth: true tetrads (registry §2.2)
    tq = np.quantile(ibs[fam_pair], [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    d["truth"] = dict(
        n_families=int(fsz.size),
        family_size_counts={int(s): int(c) for s, c in enumerate(np.bincount(fsz)) if c and s},
        n_true_sib_pairs=int(fam_pair.sum()),
        true_sib_pair_ibs_quantiles=dict(zip(["q01", "q05", "q25", "q50", "q75", "q95", "q99"],
                                             [float(x) for x in tq])),
        true_sib_pair_ibs_mean=float(ibs[fam_pair].mean()),
        nonsib_pair_ibs_mean=float(ibs[~fam_pair].mean()),
        nonsib_pair_ibs_sd=float(ibs[~fam_pair].std()),
        frac_true_sib_pairs_ibs_lt_030=float(np.mean(low[fam_pair])),
        n_low_pairs_that_are_true_sibs=int(np.sum(low & fam_pair)),
        n_low_pairs_not_sibs=int(np.sum(low & ~fam_pair)),
        n_high_pairs_that_are_true_sibs=int(np.sum((ibs > 1 - SIB_IBS) & fam_pair)),
        inferred_vs_true=hs.compare_groups(lab, family))
    # best achievable pair threshold: sweep
    sweep = {}
    for t in (0.25, 0.30, 0.35, 0.40, 0.42, 0.45):
        sel = ibs < t
        sweep[f"{t:.2f}"] = dict(n_pairs=int(sel.sum()),
                                 pair_precision=float(np.mean(fam_pair[sel])) if sel.any() else None,
                                 pair_recall=float(np.mean(sel[fam_pair])))
    d["truth"]["ibs_threshold_sweep"] = sweep
    masks = {"ibs_low_pairs": low, "true_sib_pairs": fam_pair}
    d["relatedness_decomposition"] = relatedness_decomposition(X, data["pruned"], chrom, iu, masks)
    t = d["truth"]
    iv = t["inferred_vs_true"]
    log(f"samples: freq sd {d['freq_sd_observed']:.4f} vs binomial {d['freq_sd_binomial']:.4f}; "
        f"IBS<{SIB_IBS}: {d['n_pairs_ibs_lt_030']} pairs (mirror >{1 - SIB_IBS}: "
        f"{d['n_pairs_ibs_gt_070']}); {d['sib_groups']} inferred groups vs {t['n_families']} "
        f"tetrads: pair precision {iv['pair_precision']:.3f} recall {iv['pair_recall']:.3f} "
        f"ARI {iv['adjusted_rand']:.3f}; true sib IBS median {t['true_sib_pair_ibs_quantiles']['q50']:.3f}")
    return d, lab


def relatedness_decomposition(X, pruned, chrom, iu, masks, kmax=5):
    """In-sample identity for the cross-chromosome design. With standardised markers e
    (pruned set), the mean over all tuples with one marker on each of k distinct
    chromosomes of the squared standardised k-way score (sum_i prod_j e_ij)^2 / M equals
    1 + (2/M) sum_{i<i'} c_k(i, i'), where c_k is the tuple-averaged product of the
    per-chromosome sample-pair cross-products (elementary symmetric polynomials over
    chromosomes). It splits that excess into the part from each pair set in `masks` (over
    the upper-triangle pairs iu) and the rest. g2 is close to this squared score for
    frequencies near 0.5, so this predicts the mean g2 / lambda of the cross-chromosome
    scans from sample relatedness alone (the 'rest' also contains any genuine
    between-chromosome association)."""
    M = X.shape[0]
    E = [np.ones((M, M))] + [np.zeros((M, M)) for _ in range(kmax)]
    en = [1.0] + [0.0] * kmax
    for c in range(1, N_CHR + 1):
        idx = pruned[chrom[pruned] == c]
        P = X[:, idx].astype(np.float64) * 2 - 1
        P -= P.mean(0)
        P /= P.std(0)
        S = P @ P.T
        for j in range(kmax, 0, -1):
            E[j] += E[j - 1] * S
            en[j] += en[j - 1] * idx.shape[0]
    out = {}
    for k in range(2, kmax + 1):
        v = E[k][iu] / en[k]
        d = dict(predicted_mean_score_sq=float(1 + 2 / M * v.sum()))
        for name, m in masks.items():
            d[f"{name}_part"] = float(2 / M * v[m].sum())
            d[f"not_{name}_part"] = float(2 / M * v[~m].sum())
        # backwards-compatible keys (IBS-inferred sibling pairs)
        d["sib_pair_part"] = d.get("ibs_low_pairs_part")
        d["other_pairs_part"] = d.get("not_ibs_low_pairs_part")
        out[str(k)] = d
    return out


def layout_within(data, idx, pad):
    """Markers idx (genome order) with `pad` constant columns between chromosomes."""
    X, chrom = data["X"], data["chrom"]
    parts, mol = [], []
    zero = np.zeros((X.shape[0], pad), dtype=np.uint8)
    for c in range(1, N_CHR + 1):
        ic = idx[chrom[idx] == c]
        if parts:
            parts.append(zero)
            mol.append(np.full(pad, -1))
        parts.append(X[:, ic])
        mol.append(ic)
    return np.concatenate(parts, axis=1), np.concatenate(mol)


def layout_interleaved(data, idx):
    """Round-robin interleave: locus 16*j + (chr-1) holds the j-th marker of chr; padding
    columns (constant, invalid) where a chromosome has fewer markers."""
    X, chrom = data["X"], data["chrom"]
    per = [idx[chrom[idx] == c] for c in range(1, N_CHR + 1)]
    nmax = max(len(p) for p in per)
    Lp = N_CHR * nmax
    Xl = np.zeros((X.shape[0], Lp), dtype=np.uint8)
    mol = np.full(Lp, -1)
    for c, p in enumerate(per):
        loc = np.arange(len(p)) * N_CHR + c
        Xl[:, loc] = X[:, p]
        mol[loc] = p
    return Xl, mol


def residue_rows(k, W, n=N_CHR):
    """Offset rows (o_1 < ... < o_{k-1} <= W) such that {0, o_1, ...} has distinct
    residues mod n."""
    combos = np.array(list(itertools.combinations(range(1, W + 1), k - 1)), dtype=np.int64)
    res = np.sort(np.concatenate([np.zeros((combos.shape[0], 1), np.int64), combos], 1) % n, axis=1)
    ok = (np.diff(res, axis=1) != 0).all(axis=1)
    return combos[ok]


def cross_topology(k, W):
    rows = residue_rows(k, W)
    return hgsse.Topology.from_patterns([[tuple(r) for r in rows.tolist()]], max_rows=10_000_000)


def cross_bp_topology(k):
    """Two-block cross-chromosome topology with total span <= 15 (all residues distinct)."""
    F = hgsse.Topology.from_patterns
    if k == 2:
        return F([[()], [()]], [(1, 15)])
    if k == 3:
        return F([[()], [(o,) for o in range(1, 8)]], [(1, 8)])
    if k == 4:
        return F([[(o,) for o in range(1, 5)], [(o,) for o in range(1, 5)]], [(1, 7)])
    raise ValueError(k)


def describe_hit(h, i, data, mol, extra_cols=True):
    loci = [int(x) for x in h.loci[i]]
    mk = [int(mol[x]) for x in loci]
    d = dict(loci=loci, markers=mk,
             sites=[f"chr{int(data['chrom'][m])}:{int(data['pos'][m])}" for m in mk],
             g2=float(h["g2"][i]), delta=float(h["delta"][i]), log10_p=float(h["log10_p"][i]),
             log10_p_bonf=float(h["log10_p_bonf"][i]),
             log10_p_exact=float(h["log10_p_exact"][i]) if np.isfinite(h["log10_p_exact"][i]) else None,
             coinfo_bits=float(h["coinfo"][i]), table=[int(x) for x in h["table"][i]],
             unidentifiable=bool(h["unidentifiable"][i]),
             freq_all_samples=[round(float(data["X"][:, m].mean()), 4) for m in mk])
    if "log10_p_local" in h.column_names:
        d["lambda_local"] = float(h["lambda_local"][i])
        d["log10_p_local"] = float(h["log10_p_local"][i])
    return d


def halves_by_group(lab, rng):
    """Split samples into two halves, keeping groups (true tetrads) together."""
    groups = np.unique(lab)
    ga = rng.permutation(groups)[: groups.shape[0] // 2]
    return np.isin(lab, ga)


def one_per_group_mask(lab, seed):
    """One random segregant per group (hgsse.samples.one_per_group) as a boolean mask."""
    keep = np.zeros(lab.shape[0], dtype=bool)
    keep[hs.one_per_group(lab, seed=seed)] = True
    return keep


def strata_sample_record(Xl, family, k, tdesc, topo, args, rng, mss):
    """True tetrads as sample strata (scan(..., strata=family) statistics) on a random sample
    of cross-chromosome candidates. Full stratified scans with ~560 strata are too slow at
    k >= 3, so lambda here comes from n_sample random candidates (median and 95th
    percentile of g2_common over candidates with >= 1 informative stratum), next to the
    unstratified g2 of the same candidates."""
    from hgsse.strata import SampleStrata

    ds = hgsse.Dataset.from_numpy(Xl, alphabet="binary", reduction="native", min_maf=MAF,
                                  compact=False)
    gs = hs.strata_from_groups(family, min_size=mss, small="keep")
    rec = dict(regime="yeast_BYxRM", dataset="BYxRM_dev_2110x28220",
               subset=f"family_strata_mss{mss}", M=int(ds.M), L=int(ds.L),
               design="cross_chr", layout="pruned_interleaved", topology=tdesc, k=int(k),
               device="cpu", analysis="strata_sampled", min_stratum_size=int(mss),
               strata_summary=gs.summary())
    t0 = time.time()
    ss = SampleStrata.from_labels(gs.labels, ds.bits, min_stratum_size=mss)
    rec["n_strata"] = int(ss.n_strata)
    rec["n_strata_counted"] = int(ss.n_counted)
    loci, cols, how = sample_candidates(topo, ds.L, ds.c, ds.col_valid, args.n_sample, rng)
    g2c, ninf, lp = [], [], []
    for s0 in range(0, cols.shape[0], 1000):
        a = ss.annotate(cols[s0:s0 + 1000], exact=False)
        g2c.append(a["g2_common"])
        ninf.append(a["n_informative"])
        lp.append(a["log10_p_common"])
    g2c, ninf, lp = np.concatenate(g2c), np.concatenate(ninf), np.concatenate(lp)
    pooled = core().annotate_columns(ds.bits, np.ascontiguousarray(cols), False, 0)
    ok = ninf > 0
    med = float(stats.chi2.ppf(0.5, 1))
    q95 = float(stats.chi2.ppf(0.95, 1))
    rec.update(n_sample=int(cols.shape[0]), sample_kind=how,
               frac_no_informative_stratum=float(1 - ok.mean()),
               mean_n_informative=float(ninf.mean()),
               median_n_informative=float(np.median(ninf)),
               sample_lambda_gc=float(np.median(g2c[ok]) / med) if ok.sum() >= 50 else None,
               sample_lambda_q95=float(np.quantile(g2c[ok], 0.95) / q95) if ok.sum() >= 50 else None,
               rej_common_05=float(np.mean(lp[ok] <= np.log10(0.05))) if ok.any() else None,
               pooled_sample_lambda_gc=float(np.median(pooled["g2"]) / med),
               pooled_sample_lambda_q95=float(np.quantile(pooled["g2"], 0.95) / q95))
    rec["seconds"] = round(time.time() - t0, 3)
    return rec


def scan_record(Xl, mol, data, design, layout, k, tdesc, topo, args, rng, subset="all",
                rep_masks=None, coinfo=False):
    ds = hgsse.Dataset.from_numpy(Xl, alphabet="binary", reduction="native", min_maf=MAF,
                                  compact=False)
    rec = dict(regime="yeast_BYxRM", dataset="BYxRM_dev_2110x28220", subset=subset,
               M=int(ds.M), L=int(ds.L), n_markers_in_layout=int((mol >= 0).sum()),
               reduction="native (bit 1 = genotype +1)", missing="none",
               design=design, layout=layout, topology=tdesc, k=int(k), device=args.device)
    t0 = time.time()
    res = hgsse.scan(ds, topo, top_k=args.top_k, device=args.device, local_null=True)
    rec["seconds"] = round(time.time() - t0, 3)
    rec.update(n_evaluated=int(res.n_evaluated), n_skipped_invalid=int(res.n_skipped_invalid))
    rec.update(hist_summary(res))
    loci, cols, how = sample_candidates(topo, ds.L, ds.c, ds.col_valid, args.n_sample, rng)
    rec.update(sample_rates(ds, res, loci, cols, how))
    cnt, bsel = hit_counts(res, args.top_k)
    rec.update(cnt)
    h = res.hits
    if bsel.any():
        n_idx, n_echo, _ = clump(h.loci[bsel])
        loc_sel = h["log10_p_local_bonf"][bsel] <= np.log10(0.05)
        n_idx_l, n_echo_l, _ = clump(h.loci[bsel][loc_sel]) if loc_sel.any() else (0, 0, [])
    else:
        n_idx = n_echo = n_idx_l = n_echo_l = 0
    rec.update(clump_distance_loci=CLUMP_D, n_bonferroni_index=n_idx, n_bonferroni_echo=n_echo,
               n_local_bonferroni_index=n_idx_l, n_local_bonferroni_echo=n_echo_l)
    ln = res.local_null
    rec["local_null_lambda_global_q95"] = float(ln.lambda_global)
    st = ln.stratum_table()
    lam_s = st["lambda"][np.isfinite(st["lambda"])]
    rec["local_null_n_strata_capped"] = int((lam_s >= 144.0 / float(stats.chi2.ppf(0.95, 1)) - 1e-9).sum())
    if len(h):
        rec["top_hit"] = describe_hit(h, 0, data, mol)
        nb = min(int(bsel.sum()), 10)
        if nb and design == "cross_chr":
            rec["bonferroni_hits"] = [describe_hit(h, i, data, mol) for i in range(nb)]
    if coinfo:
        rec.update(coinfo_contrast(ds, res, topo, args, loci, cols))
    if rep_masks and bsel.any():
        rec.update(replicate_hits(Xl, h, bsel, rep_masks))
    return rec


def coinfo_contrast(ds, res_g2, topo, args, loci, cols):
    """Rank agreement between g2 and |coinfo|: overlap of the top-100 lists, g2 of the
    coinfo top hits, and the Spearman correlation over the random sample."""
    rc = hgsse.scan(ds, topo, metric="coinfo", top_k=100, device=args.device, exact_p=False)
    hg = res_g2.hits
    top_g = set(map(int, hg.rank[:100]))
    top_c = list(map(int, rc.hits.rank[:100]))
    a = core().annotate_columns(ds.bits, np.ascontiguousarray(cols), False, 0)
    ok = ~a["unidentifiable"].astype(bool)
    rho = (float(stats.spearmanr(np.abs(a["coinfo"][ok]), a["g2"][ok]).statistic)
           if ok.sum() >= 50 and np.ptp(a["g2"][ok]) > 0 else None)
    hc = rc.hits
    return dict(coinfo_top100_overlap_with_g2_top100=len(top_g.intersection(top_c)),
                coinfo_top100_frac_unidentifiable=float(np.mean(hc["unidentifiable"])),
                coinfo_top100_median_g2=float(np.median(hc["g2"])),
                coinfo_top100_frac_bonferroni_g2=float(np.mean(hc["log10_p_bonf"] <= np.log10(0.05))),
                coinfo_top1=dict(coinfo_bits=float(hc["coinfo"][0]), g2=float(hc["g2"][0]),
                                 table=[int(x) for x in hc["table"][0]],
                                 unidentifiable=bool(hc["unidentifiable"][0])),
                g2_top100_median_abs_coinfo=float(np.median(np.abs(hg["coinfo"][:100]))),
                spearman_abs_coinfo_vs_g2_sample_identifiable=rho)


def replicate_hits(Xl, h, bsel, masks, n_max=50):
    """Re-test the (up to n_max strongest) asymptotic-Bonferroni hits in other sample sets.
    For hits found in the full data and re-tested in its halves this is only a consistency
    check (selection on the full data inflates both halves); for hits found in half A and
    re-tested in the disjoint half B it is a discovery / replication test. Reports the
    fraction with the same sign of delta and p < 0.05, and with p < 0.05 / n_tested."""
    idx = np.flatnonzero(bsel)[:n_max]
    cols = np.ascontiguousarray(h.columns[idx])
    out = {"rep_n_tested": int(idx.shape[0])}
    nt = max(1, idx.shape[0])
    for name, m in masks.items():
        dsh = hgsse.Dataset.from_numpy(Xl[m], min_maf=0.0, compact=False)
        b = core().annotate_columns(dsh.bits, cols, False, 0)
        same = np.sign(b["delta"]) == np.sign(h["delta"][idx])
        out[f"rep_{name}_frac_same_sign_p05"] = float(np.mean(same & (b["log10_p"] <= np.log10(0.05))))
        out[f"rep_{name}_frac_same_sign_bonf"] = float(np.mean(same & (b["log10_p"] <= np.log10(0.05 / nt))))
        out[f"rep_{name}_log10_p"] = [round(float(x), 2) for x in b["log10_p"]]
    return out


def _rep_from_record(Xl, m, rec, reps, args, k, topo):
    """Recompute the scan's Bonferroni hits (deterministic) and re-test them in `reps`."""
    ds = hgsse.Dataset.from_numpy(Xl[m], alphabet="binary", reduction="native", min_maf=MAF,
                                  compact=False)
    res = hgsse.scan(ds, topo, top_k=200, device=args.device, exact_p=False)
    h = res.hits
    bsel = h["log10_p_bonf"] <= np.log10(0.05)
    if not bsel.any():
        return {"rep_n_tested": 0}
    return replicate_hits(Xl, h, bsel, reps)


def bp_record(Xl, mol, data, k, tdesc, topo, args, subset="all"):
    ds = hgsse.Dataset.from_numpy(Xl, alphabet="binary", reduction="native", min_maf=MAF,
                                  compact=False)
    rec = dict(regime="yeast_BYxRM", dataset="BYxRM_dev_2110x28220", subset=subset,
               M=int(ds.M), L=int(ds.L), reduction="native (bit 1 = genotype +1)", missing="none",
               design="cross_chr_split", layout="pruned_interleaved", topology=tdesc, k=int(k),
               device=args.device, analysis="block_permute")
    t0 = time.time()
    res = hgsse.scan(ds, topo, top_k=args.bp_top_k, device=args.device, null="block_permute",
                     n_permutations=args.bp_reps, null_seed=args.seed, local_null=True)
    rec["seconds"] = round(time.time() - t0, 3)
    rec.update(n_evaluated=int(res.n_evaluated), n_skipped_invalid=int(res.n_skipped_invalid))
    rec.update(hist_summary(res))
    pn = res.permutation_null
    h = res.hits
    g2b = float(stats.chi2.isf(0.05 / res.n_evaluated, 1))
    null_b, cens_b = pn.null_counts(np.array([g2b]))
    efdr = h["efdr"]
    # null-replicate inflation: lambda of each permuted replicate is not returned by scan(),
    # so compare the observed tail with the replicates' tails at a few fixed g2 levels.
    levels = [float(stats.chi2.isf(a, 1)) for a in (1e-2, 1e-3, 1e-4)]
    obs_lv = [int((h.score >= lv).sum()) for lv in levels]
    nul_lv, cens_lv = pn.null_counts(np.array(levels))
    rec.update(bp_n_permutations=int(args.bp_reps), bp_top_k=int(args.bp_top_k),
               bp_segment_length=int(pn.segment_length), bp_frac_decoupled=float(pn.frac_decoupled),
               g2_bonferroni_threshold=g2b, bp_observed_ge_bonf=int((h.score >= g2b).sum()),
               bp_null_mean_ge_bonf=float(null_b[0]), bp_null_censored_at_bonf=bool(cens_b[0]),
               bp_levels_p=[1e-2, 1e-3, 1e-4], bp_observed_ge_level=obs_lv,
               bp_null_mean_ge_level=[float(x) for x in nul_lv],
               bp_null_censored_at_level=[bool(x) for x in cens_lv],
               bp_n_efdr_le_05=int((efdr <= 0.05).sum()),
               bp_top_g2=float(h.score[0]), bp_top_efdr=float(efdr[0]),
               bp_null_max_g2=[float(t[0]) if t.shape[0] else None for t in pn.tails],
               top_hit=describe_hit(h, 0, data, mol))
    return rec


def thin_idx(data, step):
    chrom = data["chrom"]
    return np.concatenate([np.flatnonzero(chrom == c)[::step] for c in range(1, N_CHR + 1)])


def within_plan(quick):
    """(layout name, marker selector, [(k, W)])."""
    if quick:
        return [("dense", lambda d: np.arange(d["X"].shape[1]), [(3, 8), (4, 6)]),
                ("thin50", lambda d: thin_idx(d, 50), [(3, 10), (4, 10)]),
                ("pruned", lambda d: d["pruned"], [(2, 10), (4, 10)])]
    ks = [(2, 10), (3, 10), (4, 10), (5, 8)]
    return [("dense", lambda d: np.arange(d["X"].shape[1]), ks),
            ("thin10", lambda d: thin_idx(d, 10), ks),
            ("thin50", lambda d: thin_idx(d, 50), ks),
            ("pruned", lambda d: d["pruned"], ks)]


def cross_plan(quick):
    """(k, W_far) for the interleaved cross-chromosome design (W_far = Lpad - 1 means every
    cross-chromosome tuple of that order)."""
    if quick:
        return [(2, None), (3, 127), (4, 47)]
    return [(2, None), (3, None), (4, 191), (5, 47)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                    help="cpu (default; exact histograms) or cuda")
    ap.add_argument("--quick", action="store_true", help="reduced run (< 1 min with the cache)")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--n-sample", type=int, default=None)
    ap.add_argument("--bp-reps", type=int, default=None)
    ap.add_argument("--bp-top-k", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--out", default=None, help="output stem (default results/yeast[.quick])")
    args = ap.parse_args(argv)
    q = args.quick
    args.top_k = args.top_k or (2000 if q else 20000)
    args.n_sample = args.n_sample or (20000 if q else 100000)
    args.bp_reps = args.bp_reps or (3 if q else 20)
    stem = args.out or os.path.join(RESULTS, "yeast" + (".quick" if q else ""))
    os.makedirs(os.path.dirname(stem), exist_ok=True)

    def log(msg):
        print(msg, flush=True)

    T0 = time.time()
    data = load(args.rebuild_cache, log)
    family, _ = load_families()
    diag, lab = sample_diagnostics(data, family, log)
    rng0 = np.random.default_rng([args.seed, 999])
    halves = halves_by_group(family, rng0)
    one_tet = one_per_group_mask(family, args.seed + 1)
    one_inf = one_per_group_mask(lab, args.seed + 2)
    diag["half_A_size"] = int(halves.sum())
    diag["one_per_tetrad_size"] = int(one_tet.sum())
    diag["one_per_group_size"] = int(one_inf.sum())
    diag["one_per_inferred_group_tetrads_represented"] = int(np.unique(family[one_inf]).size)
    diag["one_per_inferred_group_max_per_tetrad"] = int(np.bincount(family[one_inf]).max())
    records = []

    def show(r):
        def g(key, nd=3):
            v = r.get(key)
            return "n/a" if v is None else f"{v:.{nd}f}"
        log(f"{r['subset']:9s} {r['design'][:10]:10s} {r.get('layout', ''):18s} {r['topology']:32s} "
            f"L={r['L']:>6} n={r['n_evaluated']:>11,} unid={g('frac_unidentifiable')} "
            f"lgc={g('lambda_gc')} l95={g('lambda_q95')} rej5%: a={g('rej_asym_05', 4)} "
            f"e={g('rej_exact_05', 4)} l={g('rej_local_05', 4)} "
            f"bonf a/e/l={r['n_bonferroni_asym']}/{r['n_bonferroni_exact']}/{r['n_bonferroni_local']}"
            f"{'+' if r['hits_censored'] else ''} bh={r['n_bh_hits']} {r['seconds']:.1f}s")

    # (a) within-chromosome windows
    for li, (layout, selector, ks) in enumerate(within_plan(q)):
        idx = selector(data)
        pad = max(W for _, W in ks)
        Xl, mol = layout_within(data, idx, pad)
        for ci, (k, W) in enumerate(ks):
            rng = np.random.default_rng([args.seed, 1, li, ci])
            r = scan_record(Xl, mol, data, "within_chr_window", layout, k, f"window(k={k},W={W})",
                            hgsse.Topology.window(k, W), args, rng, coinfo=(k >= 3))
            records.append(r)
            show(r)

    # (b) cross-chromosome null on the pruned markers
    Xl, mol = layout_interleaved(data, data["pruned"])
    Lp = Xl.shape[1]
    subsets = [("all", np.ones(Xl.shape[0], dtype=bool)), ("half_A", halves), ("half_B", ~halves),
               ("one_per_tetrad", one_tet), ("one_per_inferred_group", one_inf)]
    for ci, (k, Wf) in enumerate(cross_plan(q)):
        Wf = Lp - 1 if Wf is None else Wf
        topo = cross_topology(k, Wf)
        tdesc = f"cross_chr_interleaved(k={k},W_far={Wf})"
        for si, (sub, m) in enumerate(subsets):
            rng = np.random.default_rng([args.seed, 2, ci, si])
            reps = ({"half_A": halves, "half_B": ~halves} if sub == "all" else
                    {"in_half_B": ~halves} if sub == "half_A" else None)
            # replicate_hits indexes rows of the matrix it is given: always the full matrix
            r = scan_record(Xl[m], mol, data, "cross_chr", "pruned_interleaved", k, tdesc, topo,
                            args, rng, subset=sub, coinfo=False,
                            rep_masks=None)
            if reps:
                r.update(_rep_from_record(Xl, m, r, reps, args, k, topo))
            records.append(r)
            show(r)
        # true tetrads as sample strata: default min_stratum_size (20) and the smallest
        # size that lets tetrads count at all (2)
        for mss in (20, 2):
            rng = np.random.default_rng([args.seed, 3, ci, mss])
            r = strata_sample_record(Xl, family, k, tdesc, topo, args, rng, mss)
            records.append(r)
            log(f"[strata] {r['subset']:22s} k={k} counted strata {r['n_strata_counted']}/"
                f"{r['n_strata']} no-informative {r['frac_no_informative_stratum']:.3f} "
                f"mean n_inf {r['mean_n_informative']:.1f} lgc(sample)={r['sample_lambda_gc']} "
                f"l95={r['sample_lambda_q95']} pooled lgc={r['pooled_sample_lambda_gc']:.3f} "
                f"{r['seconds']:.1f}s")

    # block-permutation null on two-block cross-chromosome topologies
    for k in ((2,) if q else (2, 3, 4)):
        topo = cross_bp_topology(k)
        tdesc = {2: "cross_chr_split(1+1,gap 1..15)", 3: "cross_chr_split(1+2,inner_w=7,gap 1..8)",
                 4: "cross_chr_split(2+2,inner_w=4,gap 1..7)"}[k]
        r = bp_record(Xl, mol, data, k, tdesc, topo, args)
        records.append(r)
        log(f"[bp] {tdesc:40s} n={r['n_evaluated']:,} lgc={r['lambda_gc']:.3f} "
            f"obs>=bonf={r['bp_observed_ge_bonf']} null>=bonf={r['bp_null_mean_ge_bonf']:.2f} "
            f"obs/null >= p1e-2,1e-3,1e-4: {r['bp_observed_ge_level']} / "
            f"{[round(x, 1) for x in r['bp_null_mean_ge_level']]} efdr<=.05: {r['bp_n_efdr_le_05']} "
            f"{r['seconds']:.1f}s")

    meta = dict(regime="yeast_BYxRM", script="validation/yeast.py", argv=sys.argv[1:], quick=q,
                device=args.device, seed=args.seed, top_k=args.top_k, n_sample=args.n_sample,
                bp_reps=args.bp_reps, bp_top_k=args.bp_top_k, min_maf=MAF,
                sib_ibs_threshold=SIB_IBS, sample_diagnostics=diag,
                n_pruned=int(data["pruned"].shape[0]),
                pruned_per_chr=[int((data["chrom"][data["pruned"]] == c).sum()) for c in range(1, N_CHR + 1)],
                interleaved_L=int(Lp), clump_distance_loci=CLUMP_D, alphas=list(ALPHAS),
                provenance=provenance(), total_seconds=round(time.time() - T0, 1),
                notes=[
                    "rej_asym_hist_*: asymptotic rejection rate over ALL identifiable candidates "
                    "from the scan histogram; rej_{asym,exact,local}_*: over n_sample uniformly "
                    "drawn candidates (identifiable only).",
                    "n_bonferroni_*: counted among the top_k retained hits; hits_censored=True "
                    "means the asymptotic count is a lower bound.",
                    "Within-chromosome windows are not nulls (linkage at k=2; crossover "
                    "interference can create genuine k=4 terms).",
                    "Cross-chromosome tuples are null except for genuine segregation "
                    "distortion / incompatibility; samples include sibling spores (not independent).",
                ])
    out = dict(meta=meta, records=records)
    with open(stem + ".json", "w") as f:
        json.dump(out, f, indent=1)
    write_md(out, stem + ".md")
    log(f"wrote {stem}.json and {stem}.md in {time.time() - T0:.1f} s")


def _f(x, nd=3):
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
    return ("≥" if r.get(key + "_censored") else "") + _f(v, 2)


def _cnt(r, key):
    v = r.get(key)
    if v is None:
        return "n/a"
    cens = r.get("bh_censored") if key == "n_bh_hits" else r.get("hits_censored")
    return ("≥" if cens and v >= r.get("n_retained", 0) else "") + f"{v:,}"


def write_md(out, path):
    meta, recs = out["meta"], out["records"]
    diag = meta["sample_diagnostics"]
    within = [r for r in recs if r["design"] == "within_chr_window"]
    cross = [r for r in recs if r["design"] == "cross_chr" and r.get("analysis") is None]
    strat = [r for r in recs if r.get("analysis") == "strata_sampled"]
    bps = [r for r in recs if r.get("analysis") == "block_permute"]
    L = []
    w = L.append

    def C(sub, k):
        for r in cross:
            if r["subset"] == sub and r["k"] == k:
                return r
        return None

    def Wr(layout, k):
        for r in within:
            if r["layout"] == layout and r["k"] == k:
                return r
        return None

    w("# Real-data validation: yeast BY×RM segregants (recombination LD, no population structure)\n")
    w(f"Generated by `validation/yeast.py` ({'quick' if meta['quick'] else 'full'} run, device "
      f"`{meta['device']}`, seed {meta['seed']}, {meta['total_seconds']:.0f} s). Every number "
      f"below is read from `{os.path.basename(path)[:-3]}.json`.\n")
    if meta["device"] == "cuda":
        w("> **Caution, device = cuda.** The GPU g2 histogram mis-bins some near-degenerate "
          "tables (a zero cell with small opposite-sign cells): their z lands far from the exact "
          "value, sometimes in the |z| ≥ 12 overflow bin. This biases λ_gc, λ_q95, the "
          "histogram rejection rates and the local null (by up to 6 % on dense human k = 3 "
          "windows; not measurably on the cross-chromosome designs). Hits, counts and exact "
          "values are unaffected, because they are rescored on the CPU. Run with `--device cpu` "
          "for exact histograms.\n")
    else:
        w("Histograms come from the CPU engine and are exact per candidate. GPU runs "
          "(`--device cuda`) give identical hits but mis-bin some near-degenerate tables in the "
          "histogram (an engine bug, documented in the validation report).\n")
    w("## Data\n")
    w(f"- {diag['M']:,} segregants × {diag['n_markers']:,} biallelic markers on 16 chromosomes, "
      "no missing calls (bit 1 = genotype +1). Allele frequencies range "
      f"{diag['freq_min']:.3f}–{diag['freq_max']:.3f}.")
    w(f"- Adjacent markers on one chromosome agree in a median {100 * diag['adjacent_marker_match_median']:.2f} % "
      f"of segregants (1st percentile {100 * diag['adjacent_marker_match_q01']:.1f} %).")
    w(f"- {meta['n_pruned']} LD-pruned markers, per chromosome: {meta['pruned_per_chr']}.")
    w("- **The segregants are not independent samples.** The SD of allele frequencies across "
      f"markers is {diag['freq_sd_observed']:.4f}, against {diag['freq_sd_binomial']:.4f} for "
      "independent binomial sampling. That is the signature of 2:2 segregation within tetrads, "
      f"which pins each tetrad at 0.5. There are {diag['n_pairs_ibs_lt_030']:,} sample pairs "
      f"with genome-wide IBS < {meta['sib_ibs_threshold']}, against "
      f"{diag['n_pairs_ibs_gt_070']:,} at the mirror-image level > {1 - meta['sib_ibs_threshold']:.1f}. "
      "Spores of one tetrad share about 1/3 of alleles (at each marker a tetrad is 2:2, so "
      "a sibling carries the same allele with probability 1/3), so siblings sit in the low "
      "tail. The relatedness diagnostic (`hgsse.samples.relatedness`, IBS on every 10th "
      "marker) puts "
      f"{_f(diag.get('n_pairs_ibs_lt_030_normal_expected'), 0)} and "
      f"{_f(diag.get('n_pairs_ibs_gt_070_normal_expected'), 0)} pairs in these tails under a "
      "normal fit to the bulk.\n")
    t = diag.get("truth")
    if t:
        iv = t["inferred_vs_true"]
        q = t["true_sib_pair_ibs_quantiles"]
        w("**True tetrads (registry §2.2, `dev_pheno.tsv` column `family_id`).** "
          f"{t['n_families']:,} tetrads (size: count {t['family_size_counts']}), "
          f"{t['n_true_sib_pairs']:,} true sibling pairs. Their IBS has median {q['q50']:.3f} "
          f"(5–95 %: {q['q05']:.3f}–{q['q95']:.3f}; mean {t['true_sib_pair_ibs_mean']:.3f}), "
          f"against {t['nonsib_pair_ibs_mean']:.3f} ± {t['nonsib_pair_ibs_sd']:.3f} for "
          "other pairs. Only "
          f"{_pct(t['frac_true_sib_pairs_ibs_lt_030'])} of true sibling pairs fall below "
          f"IBS {meta['sib_ibs_threshold']}; of the {diag['n_pairs_ibs_lt_030']:,} low pairs, "
          f"{t['n_low_pairs_that_are_true_sibs']:,} are true siblings and "
          f"{t['n_low_pairs_not_sibs']:,} are not.\n")
        w(f"**Inferred groups vs truth.** Connected components of the low-IBS pairs give "
          f"{diag['sib_groups']:,} groups (size: count {diag['sib_group_size_counts']}) for "
          f"{t['n_families']:,} tetrads: pair precision {_f(iv['pair_precision'])}, pair "
          f"recall {_f(iv['pair_recall'])}, adjusted Rand {_f(iv['adjusted_rand'])}; "
          f"{_pct(iv['frac_true_groups_exact'])} of tetrads are recovered exactly and "
          f"{_pct(iv['frac_inferred_pure'])} of inferred groups lie inside one tetrad. The "
          "inferred grouping is precise but finds only the complementary-looking pairs; a "
          "threshold cannot separate siblings from unrelated spores, because the two IBS "
          "distributions overlap:\n")
        w("| IBS threshold | pairs below | pair precision | pair recall |")
        w("|---|---|---|---|")
        for thr, v in t["ibs_threshold_sweep"].items():
            w(f"| < {thr} | {v['n_pairs']:,} | {_f(v['pair_precision'])} | {_f(v['pair_recall'])} |")
        w("")
    w(f"Subsets of the cross-chromosome design: `half_A` / `half_B` split the true tetrads "
      f"at random ({diag['half_A_size']:,} / {diag['M'] - diag['half_A_size']:,} segregants); "
      f"`one_per_tetrad` keeps one random segregant per true tetrad "
      f"({diag.get('one_per_tetrad_size', 0):,}); `one_per_inferred_group` keeps one per "
      f"IBS-inferred group ({diag['one_per_group_size']:,}; it still holds up to "
      f"{diag.get('one_per_inferred_group_max_per_tetrad', 'n/a')} spores of one tetrad). "
      "`family_strata_mss20` / `_mss2` use the true tetrads as sample strata "
      "(`strata=family_id`) with the default and with the smallest useful "
      "`min_stratum_size`.\n")
    w("## Designs\n")
    w("- **(a) within-chromosome windows** on four layouts (dense, every 10th, every 50th "
      "marker, LD-pruned). Constant padding columns between chromosomes keep every window on "
      "one chromosome. These are not nulls. k = 2 is linkage. k = 4 can carry genuine "
      "crossover-interference terms: a dependence between crossovers in two non-adjacent "
      "intervals is the product of four allele indicators. Odd orders (k = 3, 5) vanish in "
      "a cross whose parental alleles are exchangeable, because every odd-order log-linear "
      "term flips sign under a global allele swap. They are near-nulls up to segregation "
      "distortion and genotyping error.")
    w("- **(b) cross-chromosome null.** The pruned markers are interleaved round-robin over "
      "the chromosomes, and explicit pattern tables keep only tuples whose sites are on k "
      "different chromosomes. For k = 2 and 3 this is every such tuple. For k = 4 and 5 it "
      "is every such tuple within a locus span W_far. Unlinked loci segregate independently, "
      "so these tuples are null except for genuine segregation distortion or "
      "incompatibility (pairs) and sample relatedness.")
    w("- Rejection rates: `asym(hist)` is over all identifiable candidates, from the "
      f"histogram. `asym`, `exact` and `local` are over {meta['n_sample']:,} random candidates "
      "(identifiable ones only; for small families, every candidate). Bonferroni and BH "
      f"counts are at 0.05 among the top {meta['top_k']:,} retained hits, with `≥` where "
      "that cap binds. `≥37.49` and `≥316.5` are λ values saturated by the histogram's "
      "|z| ≥ 12 overflow bin.\n")

    def row(r, extra=""):
        return (f"| {r['k']} | {r['topology']} | {r['n_evaluated']:,} | {_pct(r['frac_unidentifiable'])} "
                f"| {_lam(r, 'lambda_gc')} | {_lam(r, 'lambda_q95')} | {_pct(r['rej_asym_hist_05'], 2)} "
                f"| {_pct(r['rej_asym_05'], 2)} | {_pct(r['rej_exact_05'], 2)} | {_pct(r['rej_local_05'], 2)} "
                f"| {_pct(r['rej_asym_001'], 3)} / {_pct(r['rej_exact_001'], 3)} / {_pct(r['rej_local_001'], 3)} "
                f"| {_cnt(r, 'n_bonferroni_asym')} / {_cnt(r, 'n_bonferroni_exact')} / {_cnt(r, 'n_bonferroni_local')} "
                f"| {_cnt(r, 'n_bh_hits')} |{extra}")

    hdr = ("| k | topology | n_evaluated | unident. | λ_gc | λ_q95 | rej 5% asym(hist) | asym | exact "
           "| local | rej 0.1% asym / exact / local | Bonf asym / exact / local | BH |")
    w("## (a) Within-chromosome windows\n")
    layouts = []
    for r in within:
        if r["layout"] not in layouts:
            layouts.append(r["layout"])
    for lay in layouts:
        rs = [r for r in within if r["layout"] == lay]
        w(f"**{lay}** ({rs[0]['n_markers_in_layout']:,} markers, padded L = {rs[0]['L']:,})\n")
        w(hdr + " index / echo |")
        w("|" + "---|" * 14)
        for r in rs:
            w(row(r, f" {r['n_bonferroni_index']:,} / {r['n_bonferroni_echo']:,} |"))
        w("")
    w("**g2 vs coinfo rankings** (k ≥ 3). `overlap` is the number of shared candidates "
      "between the two top-100 lists. ρ is the Spearman correlation of |coinfo| and g2 over "
      "the random sample's identifiable candidates.\n")
    w("| layout | k | overlap | coinfo top-100: unidentifiable / median g2 / g2-Bonferroni | "
      "g2 top-100 median |coinfo| (bits) | coinfo #1: |coinfo| bits, g2, table | ρ |")
    w("|---|---|---|---|---|---|---|")
    for r in within:
        if "coinfo_top100_overlap_with_g2_top100" not in r:
            continue
        c1 = r["coinfo_top1"]
        w(f"| {r['layout']} | {r['k']} | {r['coinfo_top100_overlap_with_g2_top100']} "
          f"| {_pct(r['coinfo_top100_frac_unidentifiable'], 0)} / {_f(r['coinfo_top100_median_g2'], 2)} / "
          f"{_pct(r['coinfo_top100_frac_bonferroni_g2'], 0)} | {_f(r['g2_top100_median_abs_coinfo'], 4)} "
          f"| {abs(c1['coinfo_bits']):.3f}, {c1['g2']:.2f}, {c1['table']} "
          f"| {_f(r.get('spearman_abs_coinfo_vs_g2_sample_identifiable'), 2)} |")
    w("")

    w("## (b) Cross-chromosome null (pruned markers, all sites on different chromosomes)\n")
    w("| subset | M | " + hdr[2:] + " sample mean g2 | predicted mean score² (true sibling / other pairs) |")
    w("|" + "---|" * 17)
    rd = diag.get("relatedness_decomposition", {})
    for r in cross:
        pr = rd.get(str(r["k"]))
        pred = ("–" if (pr is None or r["subset"] != "all") else
                f"{pr['predicted_mean_score_sq']:.3f} ({pr.get('true_sib_pairs_part', pr['sib_pair_part']):+.3f} / "
                f"{pr.get('not_true_sib_pairs_part', pr['other_pairs_part']):+.3f})")
        w(f"| {r['subset']} | {r['M']:,} |" + row(r)[1:] + f" {_f(r.get('sample_mean_g2'), 3)} | {pred} |")
    w("")
    w("`predicted mean score²` applies an exact in-sample identity to the full sample. Over "
      "all one-marker-per-chromosome tuples, the mean squared standardised k-way score is "
      "1 plus (2/M) × the sum over sample pairs of their tuple-averaged genotype "
      "cross-products. The table splits that excess into true sibling pairs (same tetrad) "
      "and all other pairs. The 'other' part also contains any genuine between-chromosome "
      "association. For the IBS-inferred sibling pairs the split is "
      + "; ".join(f"k={k}: {v['ibs_low_pairs_part']:+.3f} / {v['not_ibs_low_pairs_part']:+.3f}"
                  for k, v in rd.items() if 'ibs_low_pairs_part' in v) + ".\n")
    # ---- relatedness treatments by order
    ks_t = sorted({r["k"] for r in cross})
    subs = [("all", "all samples"), ("one_per_tetrad", "one per true tetrad"),
            ("one_per_inferred_group", "one per IBS-inferred group")]
    if ks_t:
        w("### Relatedness treatments by order (cross-chromosome null)\n")
        w("λ_gc and λ_q95 from the scan histogram (all candidates); `sample λ` from "
          f"{meta['n_sample']:,} random candidates (median / 95th percentile of g2). "
          "Family strata cannot be scanned exhaustively at k ≥ 3 with ~560 strata in "
          "reasonable time, so their λ comes from the same kind of random sample "
          "(g2_common over candidates with at least one informative stratum).\n")
        w("| treatment | M | " + " | ".join(f"k={k} λ_gc / λ_q95 (sample λ_gc) · Bonf" for k in ks_t) + " |")
        w("|---|---|" + "---|" * len(ks_t))
        for sub, nm in subs:
            cells = []
            for k in ks_t:
                r = C(sub, k)
                cells.append("–" if r is None else
                             f"{_lam(r, 'lambda_gc')} / {_lam(r, 'lambda_q95')} "
                             f"({_f(r.get('sample_lambda_gc'), 3)}) · {_cnt(r, 'n_bonferroni_asym')}")
            r0 = C(sub, ks_t[0])
            w(f"| {nm} (`{sub}`) | {r0['M'] if r0 else 0:,} | " + " | ".join(cells) + " |")
        for mss in (20, 2):
            rs = {r["k"]: r for r in strat if r.get("min_stratum_size") == mss}
            if not rs:
                continue
            cells = []
            for k in ks_t:
                r = rs.get(k)
                if r is None:
                    cells.append("–")
                elif r.get("sample_lambda_gc") is None:
                    cells.append(f"no informative stratum ({_pct(r['frac_no_informative_stratum'], 0)} "
                                 "of candidates)")
                else:
                    cells.append(f"sample λ_gc {_f(r['sample_lambda_gc'], 3)} / λ_q95 "
                                 f"{_f(r['sample_lambda_q95'], 3)} (pooled {_f(r['pooled_sample_lambda_gc'], 3)}); "
                                 f"mean informative strata {_f(r['mean_n_informative'], 1)}")
            r0 = next(iter(rs.values()))
            w(f"| true tetrads as strata, min_stratum_size = {mss} (`family_strata_mss{mss}`; "
              f"{r0['n_strata_counted']} of {r0['n_strata']} strata counted) | {r0['M']:,} | "
              + " | ".join(cells) + " |")
        w("")
    hits_rows = [(r, h) for r in cross if r["subset"] == "all" for h in r.get("bonferroni_hits", [])]
    if hits_rows:
        w("**Bonferroni-significant cross-chromosome tuples (full sample; up to 10 per k)** "
          "and their re-test in the two tetrad-disjoint halves. The halves are not "
          "independent of the selection, so this is a consistency check. The proper "
          "replication is half A → half B below.\n")
        w("| k | sites | g2 | δ | log10 p (Bonf) | log10 p exact | table | log10 p half A / half B |")
        w("|---|---|---|---|---|---|---|---|")
        for r, h in hits_rows:
            i = r.get("bonferroni_hits", []).index(h)
            pa = r.get("rep_half_A_log10_p", [])
            pb = r.get("rep_half_B_log10_p", [])
            reps = f"{pa[i]} / {pb[i]}" if i < len(pa) and i < len(pb) else "n/a"
            w(f"| {r['k']} | {', '.join(h['sites'])} | {h['g2']:.1f} | {h['delta']:+.1f} "
              f"| {h['log10_p_bonf']:.2f} | {_f(h['log10_p_exact'], 2)} | {h['table']} | {reps} |")
        w("")
    w("Discovery in half A, replication in half B (same sign and p < 0.05, or p < 0.05/n): ")
    for r in cross:
        if r["subset"] == "half_A":
            if r.get("rep_n_tested"):
                w(f"- k = {r['k']}: {r['rep_n_tested']} half-A Bonferroni hits tested; "
                  f"{_pct(r['rep_in_half_B_frac_same_sign_p05'], 0)} replicate at p < 0.05 and "
                  f"{_pct(r['rep_in_half_B_frac_same_sign_bonf'], 0)} at p < 0.05/n "
                  f"(half-B log10 p: {r['rep_in_half_B_log10_p']}).")
            else:
                w(f"- k = {r['k']}: no half-A Bonferroni hits.")
    w("")
    if bps:
        w("## Block-permutation null (two-block cross-chromosome topologies)\n")
        w(f"{meta['bp_reps']} permutation replicates (run on the CPU), top {meta['bp_top_k']:,} "
          "retained. The engine's default segment length applies. `frac decoupled` is the "
          "engine's estimate of the share of candidates whose blocks fall in different "
          "segments.\n")
        w("| k | topology | n_evaluated | λ_gc | segment length | frac decoupled | observed / null "
          "mean ≥ p 1e-2, 1e-3, 1e-4 | observed / null mean ≥ Bonf | eFDR ≤ 0.05 | top g2 "
          "(eFDR) | top hit |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in bps:
            lv = ", ".join(f"{o} / {n:.1f}" for o, n in zip(r["bp_observed_ge_level"], r["bp_null_mean_ge_level"]))
            w(f"| {r['k']} | {r['topology']} | {r['n_evaluated']:,} | {_lam(r, 'lambda_gc')} "
              f"| {r['bp_segment_length']} | {_f(r['bp_frac_decoupled'], 2)} | {lv} "
              f"| {r['bp_observed_ge_bonf']} / {r['bp_null_mean_ge_bonf']:.2f} | {r['bp_n_efdr_le_05']} "
              f"| {r['bp_top_g2']:.1f} ({r['bp_top_efdr']:.2f}) | {', '.join(r['top_hit']['sites'])} |")
        w("")

    # ---------------- answers ----------------
    w("## Answers\n")
    ks_c = sorted({r["k"] for r in cross})
    allc = {k: C("all", k) for k in ks_c}
    opt = {k: C("one_per_tetrad", k) for k in ks_c}
    opg = {k: C("one_per_inferred_group", k) for k in ks_c}
    s20 = {r["k"]: r for r in strat if r.get("min_stratum_size") == 20}
    s2 = {r["k"]: r for r in strat if r.get("min_stratum_size") == 2}
    w("**Cross-chromosome calibration.** The bulk of g2 is miscalibrated by sample "
      "relatedness, with a sign that alternates with the order. On the full sample, λ_gc is "
      + ", ".join(f"{_lam(allc[k], 'lambda_gc')} (k={k})" for k in ks_c if allc[k]) +
      ". With one segregant per true tetrad it is "
      + ", ".join(f"{_lam(opt[k], 'lambda_gc')} (k={k})" for k in ks_c if opt[k]) +
      ", and with one segregant per IBS-inferred group "
      + ", ".join(f"{_lam(opg[k], 'lambda_gc')} (k={k})" for k in ks_c if opg[k]) +
      ". The in-sample identity in the table predicts this pattern from the sample-pair "
      "cross-products, and the true sibling pairs supply essentially all of the excess. "
      "Two spores of one tetrad are 2:2 at every locus, so they disagree more often than "
      "unrelated spores and contribute the same sign to an even-order score and opposite "
      "signs to an odd-order one. Even orders are therefore inflated and odd orders deflated. "
      "Relatedness of this kind is invisible to the per-site and per-region checks the "
      "engine makes. The local null rescales the inflated (even) orders in the bulk. It "
      "leaves the deflated odd orders alone, because stratum λ is clamped at ≥ 1. Local 5 % "
      "rates on the full sample are "
      + ", ".join(f"{_pct(allc[k]['rej_local_05'], 1)} (k={k})" for k in ks_c if allc[k]) +
      ". FWER: the full sample has "
      + ", ".join(f"{allc[k]['n_bonferroni_asym']} (k={k})" for k in ks_c if allc[k]) +
      " asymptotic Bonferroni hits and "
      + ", ".join(f"{_cnt(allc[k], 'n_bh_hits')}" for k in ks_c if allc[k]) +
      " BH hits. With one segregant per true tetrad these fall to "
      + ", ".join(f"{opt[k]['n_bonferroni_asym']}" for k in ks_c if opt[k]) +
      " and "
      + ", ".join(f"{_cnt(opt[k], 'n_bh_hits')}" for k in ks_c if opt[k]) +
      ". There is a single realisation per sample set, so this is not an estimate of FWER.\n")
    if s20 or s2:
        w("**Can sample strata express tetrads? No.** Tetrads have at most 4 spores, far "
          "below any sensible `min_stratum_size`. With the default (20) "
          + (f"{next(iter(s20.values()))['n_strata_counted']} of {next(iter(s20.values()))['n_strata']} "
             "strata are counted, " if s20 else "") +
          "so every candidate has no informative stratum and the stratified scan tests nothing. "
          "Lowering `min_stratum_size` to 2 lets tetrads count, and it is worse than doing "
          "nothing: sample λ_gc "
          + ", ".join((f"{_f(s2[k]['sample_lambda_gc'], 2)} (k={k}; pooled "
                       f"{_f(s2[k]['pooled_sample_lambda_gc'], 2)})")
                      if s2[k].get('sample_lambda_gc') is not None else
                      f"no informative stratum at k={k}" for k in sorted(s2)) +
          ". Four samples cannot identify a 2^k table for k ≥ 4, and at k = 2–3 the "
          "common-effect MLE over hundreds of 2–4-sample strata is the Neyman–Scott case the "
          "default minimum exists to prevent. Merging all small strata into one "
          "(`strata_from_groups(..., small=\"merge\")`) is just the pooled analysis. "
          "Relatedness needs de-duplication (one sample per family), not strata.\n")
    k2 = allc.get(2)
    if k2 and k2.get("bonferroni_hits"):
        def pairs_of(r):
            out = {}
            for h in ([] if r is None else r.get("bonferroni_hits", [])):
                key = tuple(sorted(x.split(":")[0] for x in h["sites"]))
                if key not in out or h["g2"] > out[key]["g2"]:
                    out[key] = h
            return out
        p_all = {}
        for h in k2["bonferroni_hits"]:
            key = tuple(sorted(x.split(":")[0] for x in h["sites"]))
            p_all.setdefault(key, []).append(h)
        others = {nm: pairs_of(C(nm, 2)) for nm in ("half_A", "half_B", "one_per_tetrad")}
        w("**Possible genuine signals (k = 2).** Full-sample Bonferroni hits (up to 10 "
          "listed) grouped by chromosome pair, and whether the same chromosome pair also has "
          "a Bonferroni hit when each half and the one-per-tetrad subset are scanned "
          "on their own:\n")
        w("| chromosome pair | hits | strongest: sites, g2, δ, table, alt freq | half A | half B | one per tetrad |")
        w("|---|---|---|---|---|---|")
        for key, hl in p_all.items():
            h0 = max(hl, key=lambda h: h["g2"])
            w(f"| {'–'.join(key)} | {len(hl)} | {', '.join(h0['sites'])}; {h0['g2']:.1f}; {h0['delta']:+.1f}; "
              f"{h0['table']}; {h0.get('freq_all_samples')} | "
              + " | ".join(("yes (g2 " + f"{others[nm][key]['g2']:.1f})") if key in others[nm] else "no"
                           for nm in ("half_A", "half_B", "one_per_tetrad")) + " |")
        w("")
        chrs = list(p_all)
        w("The k = 2 Bonferroni hits on the full sample "
          f"involve the chromosome pairs {', '.join('–'.join(c) for c in chrs)}. Pairwise "
          "association between unlinked loci in segregants is what an incompatibility or "
          "viability or growth selection during spore germination would produce, so these are "
          "candidates for genuine segregation distortion, not engine errors. Evidence for "
          "them: the half-A → half-B replication above, whether they survive in "
          f"`one_per_tetrad` ({opt[2]['n_bonferroni_asym'] if opt.get(2) else 'n/a'} "
          "Bonferroni hits there, with no siblings left and λ_gc "
          f"{_lam(opt[2], 'lambda_gc') if opt.get(2) else 'n/a'}), and whether the hits cluster "
          "in a few loci rather than scattering. One segregant per tetrad keeps only "
          f"{opt[2]['M'] if opt.get(2) else 'n/a'} samples, so power is lower there.\n")
    dense = {k: Wr("dense", k) for k in (2, 3, 4, 5)}
    w("**Within-chromosome windows: degeneracy.** On dense markers the tables are almost "
      "entirely degenerate. The unidentifiable fraction is "
      + ", ".join(f"{_pct(dense[k]['frac_unidentifiable'])} (k={k})" for k in (2, 3, 4, 5) if dense.get(k)) +
      ". The few identifiable dense tables have an inflated median (λ_gc "
      + ", ".join(f"{_lam(dense[k], 'lambda_gc')} (k={k})" for k in (3, 4, 5) if dense.get(k)) +
      ") but not an inflated 95th percentile (λ_q95 "
      + ", ".join(f"{_lam(dense[k], 'lambda_q95')} (k={k})" for k in (3, 4, 5) if dense.get(k)) +
      "). The exact test is very conservative there: 5 % rates "
      + ", ".join(f"{_pct(dense[k]['rej_exact_05'], 2)} (k={k})" for k in (3, 4, 5) if dense.get(k)) +
      ". So nothing at k ≥ 3 is testable on dense markers. This is a property of the data, "
      "not a failure: adjacent markers carry almost no recombinants. Thinning restores "
      "identifiability; see the thin10, thin50 and pruned tables.\n")
    w("**Odd vs even orders within chromosomes.** Under allele exchangeability, k = 3 and 5 "
      "windows should be near-null and k = 4 may carry crossover interference. Bonferroni "
      "hits per layout:\n")
    w("| layout | " + " | ".join(f"k={k} Bonf asym / local (λ_q95)" for k in (2, 3, 4, 5)) + " |")
    w("|---|---|---|---|---|")
    for lay in layouts:
        cells = []
        for k in (2, 3, 4, 5):
            r = Wr(lay, k)
            cells.append("–" if r is None else
                         f"{_cnt(r, 'n_bonferroni_asym')} / {_cnt(r, 'n_bonferroni_local')} ({_lam(r, 'lambda_q95')})")
        w(f"| {lay} | " + " | ".join(cells) + " |")
    w("")
    odd = [r for r in within if r["k"] in (3, 5) and r["n_bonferroni_asym"] > 0]
    if odd:
        w("Odd-order within-chromosome Bonferroni hits exist, so exchangeability is broken "
          "somewhere. Their top hits: "
          + "; ".join(f"{r['layout']} k={r['k']}: {', '.join(r['top_hit']['sites'])} (g2 "
                      f"{r['top_hit']['g2']:.1f}, alt freq {r['top_hit'].get('freq_all_samples')}, "
                      f"{r['n_bonferroni_index']} clump(s))" for r in odd) +
          f". The most distorted marker in the data has alt frequency {diag['freq_max']:.3f}. "
          "Odd-order terms are expected near a viability or segregation distorter, because "
          "selection on one allele breaks the allele-swap symmetry. They are reported here as a "
          "biological signal, not as miscalibration.\n")
    w("Even-order (k = 4) windows on the thinned layouts show bulk inflation (λ_q95 in the "
      "table) without Bonferroni hits. That is compatible with weak, widespread crossover "
      "interference terms, but these scans do not establish it.\n")
    w("**g2 vs coinfo.** Wherever LD is strong, |coinfo| ranks LD cliques. Its top-100 lists "
      "share almost no candidates with g2's (table above), and its top candidates are "
      "frequently unidentifiable or null for g2. This confirms on real data that coinfo is "
      "not an interaction score.\n")
    if bps:
        w("**block_permute.** On these cross-chromosome two-block topologies the observed tail "
          "against the permuted tails, at p ≤ 1e-2, 1e-3 and 1e-4, is "
          + "; ".join(f"k={r['k']}: " + ", ".join(f"{o} vs {n:.1f}" for o, n in
                                                  zip(r['bp_observed_ge_level'], r['bp_null_mean_ge_level']))
                      for r in bps) +
          ". Permuting segregants within segments destroys sibling relatedness along with "
          "any genuine association, so even-order excess from relatedness counts as signal "
          "under this null. eFDR ≤ 0.05: "
          + ", ".join(f"{r['bp_n_efdr_le_05']} (k={r['k']})" for r in bps) + ".\n")
    w("## Differences from the synthetic picture, and recommendations\n")
    w("- **Relatedness is a first-order effect on a nominally structure-free sample, and its "
      "sign alternates with k.** The docs say only that samples are assumed independent. "
      "They should state that sibling or complementary samples inflate even orders and "
      "deflate odd ones. Within-family designs should de-duplicate first (one sample per "
      "family, `hgsse.samples.one_per_group`); family strata cannot express groups this "
      "small.")
    w("- Dense recombination LD makes nearly every k ≥ 3 table unidentifiable. That is "
      "correct behaviour: g2 = 0 and the candidate is not a test. But the candidates still "
      "count in `n_evaluated`, which makes Bonferroni very conservative. Recommend thinning "
      "or pruning markers to roughly one per few recombinants before scanning, and report "
      "`frac_unidentifiable` prominently.")
    w("- The median λ_gc is not a usable inflation summary for sparse or degenerate tables. "
      "Use λ_q95.")
    w("- coinfo must not be used for ranking. Confirmed here.")
    w("- block_permute eFDR treats sample relatedness as signal.\n")
    w("## What could not be determined\n")
    w("- Whether the k = 2 cross-chromosome Bonferroni hits are genuine incompatibilities. "
      "The true tetrads remove the relatedness confound (see `one_per_tetrad`), but one "
      "segregant per tetrad halves the sample; a within-tetrad (pedigree-aware) test would "
      "use all of them.")
    w("- Whether the k = 4 window inflation is crossover interference. That needs a model "
      "of interference-driven 4-way terms.")
    w("- FWER, which would need many independent null samples. There is one cross.\n")
    p = meta["provenance"]
    w(f"_Provenance: git {p.get('git_head')}, engine tree dirty: {p.get('engine_tree_dirty')} "
      f"({', '.join(p.get('engine_dirty_files') or []) or '-'}); hgsse {p.get('hgsse_version')}._\n")
    with open(path, "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
