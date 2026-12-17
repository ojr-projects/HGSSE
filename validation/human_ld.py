#!/usr/bin/env python
"""Real-data validation of HGSSE, regime 1: 1000 Genomes 30x phased haplotypes (human LD with
and without continental population structure).

Run from the repository root:

    .venv/bin/python validation/human_ld.py --device cpu           # full run -> results/human_ld.{json,md}
    .venv/bin/python validation/human_ld.py --device cpu --quick   # reduced run -> results/human_ld.quick.*

The committed results were produced with --device cpu: the GPU returns identical hits and
counts, but its g2 histogram mis-bins some near-degenerate tables (engine bug), which biases
lambda_gc / lambda_q95 / local-null values by up to a few percent on dense LD windows.
Seeds are fixed (--seed, default 0); CPU results are deterministic.

Data (read-only, never modified): the phased chr21/chr22 VCFs of the 3,202 1kG 30x
individuals and the MAGE super-population labels (see DATA_DIR below). The VCFs have no
index, so the loader streams each file from the start, skips records before a fixed start
position and stops as soon as it has the requested number of SNPs; it never parses the whole
file. The extracted haplotype slice is cached in validation/cache/human_ld_slice.npz (about
8 MB) and rebuilt from the VCFs only when that file is missing (or with --rebuild-cache).

Design (identical SNP set in every subset):
  * SNPs: biallelic PASS SNVs, one record per position, starting at chr21:15.0 Mb and
    chr22:17.0 Mb; a SNP is kept only if its alt-allele frequency is in [0.05, 0.95] in
    *every* sample subset below, so the engine's own MAF filter (min_maf=0.05) drops nothing
    and all subsets are scanned on exactly the same loci (L = 2 * n_per_chr).
  * Subsets of haplotypes (each person contributes its two haplotypes as two samples; these
    are not independent under inbreeding/structure -- noted, not corrected):
      EUR, AFR, AFR_noadmix (AFR without ACB/ASW), EUR+AFR, POOLED (all 1,372 labelled
      individuals), ALL (all 3,202 individuals, 837 of them unlabelled).
  * Topologies:
      window k = 2..5 (within-chromosome LD regime; NOT a null: real haplotype structure
      can create genuine k-way terms, so rejection rates are upper bounds on
      miscalibration);
      cross-chromosome splits (1+1, 1+2, 2+2) with outer gap >= n_per_chr, which forces
      the first block on chr21 and the second on chr22. Within one homogeneous population
      the blocks are independent, so "no k-way interaction" holds exactly: a real null
      whose only violation is population structure (and relatedness).
"""

from __future__ import annotations

import argparse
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

DATA_DIR = "/home/oliver/code/Multicollis-maximalis/scratch/cld823_comp_susie_panel/data/mage"
VCFS = {"chr21": os.path.join(DATA_DIR, "chr21.phased.vcf.gz"),
        "chr22": os.path.join(DATA_DIR, "chr22.phased.vcf.gz")}
START = {"chr21": 15_000_000, "chr22": 17_000_000}
PCS = os.path.join(DATA_DIR, "MAGE_Geuvadis_GTEx_AFGR.top_PCs.txt.gz")
CACHE = os.path.join(HERE, "cache", "human_ld_slice.npz")
RESULTS = os.path.join(HERE, "results")
N_PER_CHR_CACHE = 5000          # SNPs per chromosome stored in the cache
MAF = 0.05
ALPHAS = (0.05, 0.01, 0.001)
ALPHA_KEYS = ("05", "01", "001")
CLUMP_D = 5                     # LD-echo clumping distance, in loci

# ---------------------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------------------


def read_labels():
    """sample id -> (continentalGroup, population) for samples with a label."""
    import gzip
    out = {}
    with gzip.open(PCS, "rt") as f:
        head = f.readline().rstrip("\n").split("\t")
        i_s, i_c, i_p = head.index("sampleID"), head.index("continentalGroup"), head.index("population")
        for line in f:
            p = line.rstrip("\n").split("\t")
            if p[i_c] != "NA":
                out[p[i_s]] = (p[i_c], p[i_p])
    return out


def subset_masks(hap_super, hap_pop):
    sup = np.asarray(hap_super)
    pop = np.asarray(hap_pop)
    lab = sup != "NA"
    return {
        "EUR": sup == "EUR",
        "AFR": sup == "AFR",
        "AFR_noadmix": (sup == "AFR") & ~np.isin(pop, ["ACB", "ASW"]),
        "EUR+AFR": (sup == "EUR") | (sup == "AFR"),
        "POOLED": lab,
        "ALL": np.ones(sup.shape[0], dtype=bool),
    }


def _stream_chrom(chrom, n_keep, masks, log):
    """Stream one VCF from the start; return (pos, haps (n_hap, n_keep) uint8) for the first
    n_keep qualifying SNPs at or after START[chrom]."""
    proc = subprocess.Popen(["gzip", "-dc", VCFS[chrom]], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, bufsize=1 << 22)
    n_samp = None
    kept_pos, kept_h = [], []
    prev = None                 # (pos, hap or None) of the previous record, for duplicate check
    dup_pos = set()
    n_lines = 0
    t0 = time.time()
    mask_list = list(masks.values())
    msize = [int(m.sum()) for m in mask_list]

    def accept(rec):
        if rec is None or rec[1] is None or rec[0] in dup_pos:
            return
        kept_pos.append(rec[0])
        kept_h.append(rec[1])

    try:
        for line in proc.stdout:
            if line[:1] == b"#":
                if line.startswith(b"#CHROM"):
                    n_samp = len(line.rstrip(b"\n").split(b"\t")) - 9
                continue
            n_lines += 1
            parts = line.split(b"\t", 9)
            pos = int(parts[1])
            if pos < START[chrom]:
                continue
            if prev is not None and pos == prev[0]:
                dup_pos.add(pos)        # multi-record site: drop all records at this position
                continue
            accept(prev)
            if len(kept_pos) >= n_keep:
                prev = None
                break
            rec_h = None
            ref, alt, filt, info, fmt = parts[3], parts[4], parts[6], parts[7], parts[8]
            if (len(ref) == 1 and len(alt) == 1 and ref in b"ACGT" and alt in b"ACGT"
                    and filt == b"PASS" and fmt == b"GT"):
                # cheap pre-filter on the INFO frequencies (full 1kG super-populations)
                af = {}
                for kv in info.split(b";"):
                    if kv[:3] == b"AF=" or kv[:7] in (b"AF_EUR=", b"AF_AFR="):
                        key, val = kv.split(b"=")
                        af[key] = float(val)
                if af and min(min(v, 1 - v) for v in af.values()) >= 0.02:
                    g = np.frombuffer(parts[9], dtype=np.uint8)
                    if g.shape[0] >= 4 * n_samp - 1:
                        g = g[:4 * n_samp - 1]
                        a, sep, b = g[0::4], g[1::4], g[2::4]
                        if (np.all(sep == ord("|")) and np.all((a == 48) | (a == 49))
                                and np.all((b == 48) | (b == 49))):
                            h = np.empty(2 * n_samp, dtype=np.uint8)
                            h[0::2] = a - 48
                            h[1::2] = b - 48
                            ok = True
                            for m, ms in zip(mask_list, msize):
                                f = h[m].sum() / ms
                                if not (MAF <= f <= 1 - MAF):
                                    ok = False
                                    break
                            if ok:
                                rec_h = h
            prev = (pos, rec_h)
        else:
            accept(prev)
    finally:
        proc.kill()
        proc.wait()
    log(f"  {chrom}: kept {len(kept_pos)} SNPs from {START[chrom]:,} to {kept_pos[-1]:,} "
        f"after {n_lines:,} records ({time.time() - t0:.0f} s)")
    if len(kept_pos) < n_keep:
        raise RuntimeError(f"{chrom}: only {len(kept_pos)} SNPs found")
    return np.asarray(kept_pos[:n_keep], dtype=np.int64), np.stack(kept_h[:n_keep], axis=1)


def build_cache(log):
    import gzip
    log("building cache from the VCFs (streams ~170k records per chromosome, ~1-2 min)")
    labels = read_labels()
    with gzip.open(VCFS["chr21"], "rb") as f:
        for line in f:
            if line.startswith(b"#CHROM"):
                samples = [s.decode() for s in line.rstrip(b"\n").split(b"\t")[9:]]
                break
    hap_super = np.repeat([labels.get(s, ("NA", "NA"))[0] for s in samples], 2)
    hap_pop = np.repeat([labels.get(s, ("NA", "NA"))[1] for s in samples], 2)
    masks = subset_masks(hap_super, hap_pop)
    out_pos, out_h, out_chr = [], [], []
    for chrom in ("chr21", "chr22"):
        with gzip.open(VCFS[chrom], "rb") as f:     # same sample order in both files
            for line in f:
                if line.startswith(b"#CHROM"):
                    s2 = [s.decode() for s in line.rstrip(b"\n").split(b"\t")[9:]]
                    break
        if s2 != samples:
            raise RuntimeError("sample order differs between chr21 and chr22")
        pos, h = _stream_chrom(chrom, N_PER_CHR_CACHE, masks, log)
        out_pos.append(pos)
        out_h.append(h)
        out_chr.append(np.full(pos.shape[0], chrom))
    H = np.concatenate(out_h, axis=1)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, haps_packed=np.packbits(H, axis=1), n_snps=H.shape[1],
                        pos=np.concatenate(out_pos), chrom=np.concatenate(out_chr),
                        samples=np.asarray(samples), hap_super=hap_super, hap_pop=hap_pop,
                        start21=START["chr21"], start22=START["chr22"], maf=MAF)
    log(f"  wrote {CACHE} ({os.path.getsize(CACHE) / 1e6:.1f} MB)")


def load_slice(n_per_chr, rebuild, log):
    if rebuild or not os.path.exists(CACHE):
        build_cache(log)
    z = np.load(CACHE, allow_pickle=False)
    H = np.unpackbits(z["haps_packed"], axis=1, count=int(z["n_snps"]))
    chrom = z["chrom"].astype(str)
    sel = np.concatenate([np.flatnonzero(chrom == c)[:n_per_chr] for c in ("chr21", "chr22")])
    return dict(H=H[:, sel], pos=z["pos"][sel], chrom=chrom[sel], hap_super=z["hap_super"].astype(str),
                hap_pop=z["hap_pop"].astype(str), samples=z["samples"].astype(str))


# ---------------------------------------------------------------------------------------
# Generic measurement helpers (duplicated in validation/yeast.py on purpose: each script is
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
    """Greedy LD-echo clumping of hits already sorted by decreasing score: a hit is an echo
    if every one of its sites (in locus order) is within d loci of the corresponding site
    of an earlier index hit; otherwise it becomes a new index hit. Returns (n_index,
    n_echo, index_positions)."""
    loci = np.asarray(loci, dtype=np.int64)
    idx = []
    for i in range(loci.shape[0]):
        if idx:
            D = np.abs(loci[idx] - loci[i]).max(axis=1)
            if (D <= d).any():
                continue
        idx.append(i)
    return len(idx), int(loci.shape[0] - len(idx)), idx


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
# Regime-specific scan configurations
# ---------------------------------------------------------------------------------------
def configs(n_per_chr, quick):
    """(design, k, topology description, builder, thin) list. ``thin`` = keep every thin-th
    SNP of each chromosome (1 = dense). Cross-chromosome splits use outer gap >= n_per_chr:
    with L = 2 n_per_chr loci (chr21 then chr22) this forces block 1 onto chr21 and block 2
    onto chr22."""
    g = n_per_chr
    W = hgsse.Topology.window
    S = hgsse.Topology.split
    if quick:
        return [("window", 3, "window(k=3,W=20)", lambda: W(3, 20), 1),
                ("window", 4, "window(k=4,W=12)", lambda: W(4, 12), 1),
                ("window_thin10", 3, "window(k=3,W=10)", lambda: W(3, 10), 10),
                ("cross_chr", 2, f"split(1+1,gap>={g})", lambda: S((1, 1), inner_w=1, gap_min=g), 1),
                ("cross_chr", 3, f"split(1+2,inner_w=5,gap>={g})",
                 lambda: S((1, 2), inner_w=5, gap_min=g), 1),
                ("cross_chr", 4, f"split(2+2,inner_w=4,gap>={g})",
                 lambda: S((2, 2), inner_w=4, gap_min=g), 1)]
    return [("window", 2, "window(k=2,W=50)", lambda: W(2, 50), 1),
            ("window", 3, "window(k=3,W=30)", lambda: W(3, 30), 1),
            ("window", 4, "window(k=4,W=20)", lambda: W(4, 20), 1),
            ("window", 5, "window(k=5,W=12)", lambda: W(5, 12), 1),
            ("window_thin5", 2, "window(k=2,W=20)", lambda: W(2, 20), 5),
            ("window_thin5", 3, "window(k=3,W=15)", lambda: W(3, 15), 5),
            ("window_thin5", 4, "window(k=4,W=10)", lambda: W(4, 10), 5),
            ("window_thin20", 2, "window(k=2,W=20)", lambda: W(2, 20), 20),
            ("window_thin20", 3, "window(k=3,W=10)", lambda: W(3, 10), 20),
            ("window_thin20", 4, "window(k=4,W=8)", lambda: W(4, 8), 20),
            ("cross_chr", 2, f"split(1+1,gap>={g})", lambda: S((1, 1), inner_w=1, gap_min=g), 1),
            ("cross_chr", 3, f"split(1+2,inner_w=10,gap>={g})",
             lambda: S((1, 2), inner_w=10, gap_min=g), 1),
            ("cross_chr", 4, f"split(2+2,inner_w=10,gap>={g})",
             lambda: S((2, 2), inner_w=10, gap_min=g), 1),
            ("cross_chr", 5, f"split(2+3,inner_w=5,gap>={g})",
             lambda: S((2, 3), inner_w=5, gap_min=g), 1)]


def bp_configs(n_per_chr, quick):
    """Smaller cross-chromosome splits for the block-permutation null (its replicates run
    on the CPU whatever the device)."""
    g = n_per_chr
    S = hgsse.Topology.split
    if quick:
        return [("cross_chr", 2, f"split(1+1,gap>={g})", lambda: S((1, 1), inner_w=1, gap_min=g), 1)]
    return [("cross_chr", 2, f"split(1+1,gap>={g})", lambda: S((1, 1), inner_w=1, gap_min=g), 1),
            ("cross_chr", 3, f"split(1+2,inner_w=4,gap>={g})",
             lambda: S((1, 2), inner_w=4, gap_min=g), 1),
            ("cross_chr", 4, f"split(2+2,inner_w=3,gap>={g})",
             lambda: S((2, 2), inner_w=3, gap_min=g), 1)]


def thin_index(chrom, thin):
    """Column indices keeping every thin-th SNP within each chromosome."""
    return np.concatenate([np.flatnonzero(chrom == c)[::thin] for c in ("chr21", "chr22")])


def split_half_replication(data, mask, sel, topo, args, rng, n_max=200):
    """Discovery in one random half of the individuals (both haplotypes of a person stay
    together), replication in the other: scan half A, clump its asymptotic-Bonferroni hits,
    and test up to n_max index hits in half B."""
    haps = np.flatnonzero(mask)
    persons = np.unique(haps // 2)
    pa = rng.permutation(persons)[: persons.shape[0] // 2]
    in_a = np.isin(haps // 2, pa)
    XA = data["H"][haps[in_a]][:, sel]
    XB = data["H"][haps[~in_a]][:, sel]
    dsA = hgsse.Dataset.from_numpy(XA, min_maf=0.0, compact=False)
    dsB = hgsse.Dataset.from_numpy(XB, min_maf=0.0, compact=False)
    res = hgsse.scan(dsA, topo, top_k=2000, device=args.device, exact_p=False)
    h = res.hits
    out = dict(rep_M_A=int(dsA.M), rep_M_B=int(dsB.M))
    if len(h) == 0:
        out.update(rep_n_bonf_A=0, rep_n_tested=0)
        return out
    selA = h["log10_p_bonf"] <= np.log10(0.05)
    out["rep_n_bonf_A"] = int(selA.sum())
    out["rep_bonf_A_censored"] = bool(len(h) >= 2000 and selA.all())
    if not selA.any():
        out["rep_n_tested"] = 0
        return out
    _, _, idx = clump(h.loci[selA])
    idx = idx[:n_max]
    cols = np.ascontiguousarray(h.columns[selA][idx])
    dA = h["delta"][selA][idx]
    b = core().annotate_columns(dsB.bits, cols, False, 0)
    same = np.sign(b["delta"]) == np.sign(dA)
    nt = cols.shape[0]
    out.update(rep_n_tested=int(nt),
               rep_frac_p05_same_sign=float(np.mean(same & (b["log10_p"] <= np.log10(0.05)))),
               rep_frac_bonf_same_sign=float(np.mean(same & (b["log10_p"] <= np.log10(0.05 / nt)))),
               rep_null_expectation_p05_same_sign=0.025)
    return out


def describe_hit(hits, i, data, sub_mask, masks, sel):
    loci = [int(sel[x]) for x in hits.loci[i]]     # indices into the cached slice
    H = data["H"]
    d = dict(loci=loci,
             sites=[f"{data['chrom'][l]}:{int(data['pos'][l])}" for l in loci],
             g2=float(hits["g2"][i]), delta=float(hits["delta"][i]),
             log10_p=float(hits["log10_p"][i]), log10_p_bonf=float(hits["log10_p_bonf"][i]),
             log10_p_exact=float(hits["log10_p_exact"][i]),
             coinfo_bits=float(hits["coinfo"][i]),
             table=[int(x) for x in hits["table"][i]],
             alt_freq_in_subset=[round(float(H[sub_mask, l].mean()), 4) for l in loci],
             alt_freq_EUR=[round(float(H[masks["EUR"], l].mean()), 4) for l in loci],
             alt_freq_AFR=[round(float(H[masks["AFR"], l].mean()), 4) for l in loci])
    if "log10_p_local" in hits.column_names:
        d["lambda_local"] = float(hits["lambda_local"][i])
        d["log10_p_local"] = float(hits["log10_p_local"][i])
    return d


SUBSTRUCTURE = {"EUR": ("FIN", "non-FIN EUR"), "AFR": ("ACB+ASW", "other AFR"),
                "AFR_noadmix": ("LWK", "West AFR (ESN,GWD,MSL,YRI)")}


def substructure_dfreq(data, masks, subset, sel, loci, base_loci):
    """Within-subset differentiation of the sites of selected hits: mean over hits of the
    largest |allele-frequency difference| between two sub-groups of the subset among the
    hit's sites, versus the same statistic over random candidates of the same topology
    (base_loci) -- a crude check for residual within-continent structure."""
    if subset not in SUBSTRUCTURE:
        return {}
    pop = data["hap_pop"]
    m = masks[subset]
    g1 = {"EUR": ["FIN"], "AFR": ["ACB", "ASW"], "AFR_noadmix": ["LWK"]}[subset]
    a = m & np.isin(pop, g1)
    b = m & ~np.isin(pop, g1)
    H = data["H"][:, sel]
    df = np.abs(H[a].mean(0) - H[b].mean(0))
    return dict(substructure_groups=list(SUBSTRUCTURE[subset]),
                substructure_hits_mean_max_abs_dfreq=float(df[np.asarray(loci)].max(axis=1).mean()),
                substructure_random_tuples_mean_max_abs_dfreq=float(df[np.asarray(base_loci)].max(axis=1).mean()),
                substructure_n_hits=int(len(loci)), substructure_n_random=int(len(base_loci)))


def run_one(data, masks, subset, design, k, tdesc, topo, args, rng, log, bp=False, thin=1):
    mask = masks[subset]
    sel = thin_index(data["chrom"], thin)
    X = data["H"][mask][:, sel]
    ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=MAF)
    if ds.L != X.shape[1]:
        raise RuntimeError(f"{subset}: engine MAF filter dropped loci ({ds.L} != {X.shape[1]})")
    rec = dict(regime="human_ld", dataset="1kG30x_phased_chr21+chr22", subset=subset,
               M=int(ds.M), L=int(ds.L), reduction="native (bit 1 = ALT allele)",
               missing="none (phased calls, no missing GT)", design=design,
               topology=tdesc, k=int(k), device=args.device, thin=int(thin))
    t0 = time.time()
    if bp:
        R = args.bp_reps
        res = hgsse.scan(ds, topo, top_k=args.bp_top_k, device=args.device,
                         null="block_permute", n_permutations=R, null_seed=args.seed,
                         exact_p=False)
        rec["seconds"] = round(time.time() - t0, 3)
        rec.update(n_evaluated=int(res.n_evaluated), n_skipped_invalid=int(res.n_skipped_invalid))
        pn = res.permutation_null
        h = res.hits
        g2b = float(stats.chi2.isf(0.05 / res.n_evaluated, 1))
        obs_b = int((h.score >= g2b).sum())
        null_b, cens_b = pn.null_counts(np.array([g2b]))
        efdr = h["efdr"]
        rec.update(analysis="block_permute", bp_n_permutations=int(R),
                   bp_top_k=int(args.bp_top_k), bp_segment_length=int(pn.segment_length),
                   bp_frac_decoupled=float(pn.frac_decoupled),
                   g2_bonferroni_threshold=g2b, bp_observed_ge_bonf=obs_b,
                   bp_null_mean_ge_bonf=float(null_b[0]), bp_null_censored_at_bonf=bool(cens_b[0]),
                   bp_n_efdr_le_05=int((efdr <= 0.05).sum()),
                   bp_n_efdr_le_05_uncensored=int(((efdr <= 0.05) & ~h["efdr_censored"]).sum()),
                   bp_top_g2=float(h.score[0]), bp_top_efdr=float(efdr[0]),
                   bp_null_max_g2=[float(t[0]) if t.shape[0] else None for t in pn.tails],
                   bp_observed_kth_g2=float(h.score[-1]),
                   bp_null_mean_ge_observed_kth=float(pn.null_counts(h.score[-1:])[0][0]))
        levels = [float(stats.chi2.isf(a, 1)) for a in (1e-4, 1e-5, 1e-6)]
        nul_lv, cens_lv = pn.null_counts(np.array(levels))
        rec.update(bp_levels_p=[1e-4, 1e-5, 1e-6],
                   bp_observed_ge_level=[int((h.score >= lv).sum()) for lv in levels],
                   bp_null_mean_ge_level=[float(x) for x in nul_lv],
                   bp_null_censored_at_level=[bool(x) for x in cens_lv])
        sel_e = efdr <= 0.05
        if sel_e.any():
            bl, _, _ = sample_candidates(topo, ds.L, ds.c, ds.col_valid, 20000,
                                         np.random.default_rng([args.seed, 7]))
            rec.update(substructure_dfreq(data, masks, subset, sel, h.loci[sel_e], bl))
            # eFDR counts hits, and LD makes hits come in clusters: how many distinct
            # locus pairs (greedy clumps at 100 loci) do the eFDR <= 0.05 hits form?
            rec["bp_efdr05_clumps_D100"] = clump(h.loci[sel_e], 100)[0]
        return rec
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
        n_idx, n_echo, idx = clump(h.loci[bsel])
        rec.update(clump_distance_loci=CLUMP_D, n_bonferroni_index=n_idx, n_bonferroni_echo=n_echo)
        loc_sel = h["log10_p_local_bonf"][bsel] <= np.log10(0.05)
        n_idx_l, n_echo_l, _ = clump(h.loci[bsel][loc_sel]) if loc_sel.any() else (0, 0, [])
        rec.update(n_local_bonferroni_index=n_idx_l, n_local_bonferroni_echo=n_echo_l)
    else:
        rec.update(clump_distance_loci=CLUMP_D, n_bonferroni_index=0, n_bonferroni_echo=0,
                   n_local_bonferroni_index=0, n_local_bonferroni_echo=0)
    if len(h):
        rec["top_hit"] = describe_hit(h, 0, data, mask, masks, sel)
        if design == "cross_chr":
            t6 = h["log10_p"] <= -6.0
            rec["tail_p1e6_n"] = int(t6.sum())
            rec["tail_p1e6_expected_independent"] = float(res.n_evaluated * 1e-6)
            rec["tail_p1e6_clumps_D100"] = clump(h.loci[t6], 100)[0] if t6.any() else 0
            rec["tail_p1e6_censored"] = bool(len(h) >= args.top_k and t6.all())
        if design == "cross_chr" and subset in SUBSTRUCTURE:
            rec["top50"] = substructure_dfreq(data, masks, subset, sel, h.loci[:50], loci)
        if design == "cross_chr" and bsel.any():
            # structure diagnostic: EUR-AFR allele-frequency difference of Bonferroni hits
            H = data["H"]
            dfreq = np.abs(H[masks["EUR"]].mean(0) - H[masks["AFR"]].mean(0))
            rec["bonf_hits_mean_max_abs_dfreq_EUR_AFR"] = float(dfreq[sel][h.loci[bsel]].max(axis=1).mean())
            rec["all_loci_mean_abs_dfreq_EUR_AFR"] = float(dfreq.mean())
    rec.update(split_half_replication(data, mask, sel, topo, args, rng))
    ln = res.local_null
    rec["local_null_lambda_global_q95"] = float(ln.lambda_global)
    rec["local_null_lambda_by_maf"] = [None if not np.isfinite(x) else float(x) for x in ln.lambda_by_maf()]
    st = ln.stratum_table()
    lam_s = st["lambda"][np.isfinite(st["lambda"])]
    rec["local_null_n_strata_capped"] = int((lam_s >= 144.0 / float(stats.chi2.ppf(0.95, 1)) - 1e-9).sum())
    return rec


SUBSETS_FULL = ("EUR", "AFR", "AFR_noadmix", "EUR+AFR", "POOLED", "ALL")
SUBSETS_QUICK = ("EUR", "AFR", "POOLED")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                    help="cpu (default; exact histograms) or cuda")
    ap.add_argument("--quick", action="store_true", help="reduced run (< 1 min with the cache)")
    ap.add_argument("--n-per-chr", type=int, default=None, help="SNPs per chromosome (<= 5000)")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--n-sample", type=int, default=None, help="random candidates per scan")
    ap.add_argument("--bp-reps", type=int, default=None, help="block_permute replicates")
    ap.add_argument("--bp-top-k", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--out", default=None, help="output stem (default results/human_ld[.quick])")
    args = ap.parse_args(argv)
    q = args.quick
    args.n_per_chr = args.n_per_chr or (1500 if q else 5000)
    args.top_k = args.top_k or (3000 if q else 20000)
    args.n_sample = args.n_sample or (20000 if q else 100000)
    args.bp_reps = args.bp_reps or (2 if q else 10)
    stem = args.out or os.path.join(RESULTS, "human_ld" + (".quick" if q else ""))
    os.makedirs(os.path.dirname(stem), exist_ok=True)

    def log(msg):
        print(msg, flush=True)

    T0 = time.time()
    data = load_slice(args.n_per_chr, args.rebuild_cache, log)
    masks = subset_masks(data["hap_super"], data["hap_pop"])
    subsets = SUBSETS_QUICK if q else SUBSETS_FULL
    log(f"slice: {data['H'].shape[0]} haplotypes x {data['H'].shape[1]} SNPs; "
        + ", ".join(f"{s}={int(masks[s].sum())}" for s in subsets))
    records = []
    for si, sub in enumerate(subsets):
        for ci, (design, k, tdesc, mk, thin) in enumerate(configs(args.n_per_chr, q)):
            rng = np.random.default_rng([args.seed, si, ci])
            rec = run_one(data, masks, sub, design, k, tdesc, mk(), args, rng, log, thin=thin)
            records.append(rec)
            log(f"{sub:12s} {design[:13]:13s} {tdesc:30s} n={rec['n_evaluated']:>11,} unid={rec['frac_unidentifiable']:.3f} "
                f"lgc={rec['lambda_gc']:.3f} l95={rec['lambda_q95']:.3f} "
                f"rej5%: a={rec['rej_asym_05']:.4f} e={rec['rej_exact_05']:.4f} l={rec['rej_local_05']:.4f} "
                f"bonf a/e/l={rec['n_bonferroni_asym']}/{rec['n_bonferroni_exact']}/{rec['n_bonferroni_local']}"
                f"{'+' if rec['hits_censored'] else ''} bh={rec['n_bh_hits']} "
                f"rep={rec.get('rep_n_tested')}:{rec.get('rep_frac_p05_same_sign')} {rec['seconds']:.1f}s")
    bp_subsets = ("EUR", "AFR", "POOLED") if q else ("EUR", "AFR", "EUR+AFR", "POOLED", "ALL")
    for si, sub in enumerate(bp_subsets):
        for ci, (design, k, tdesc, mk, _thin) in enumerate(bp_configs(args.n_per_chr, q)):
            rec = run_one(data, masks, sub, design, k, tdesc, mk(), args, None, log, bp=True)
            records.append(rec)
            log(f"[bp] {sub:12s} {tdesc:30s} n={rec['n_evaluated']:>11,} obs>=bonf={rec['bp_observed_ge_bonf']} "
                f"null_mean>=bonf={rec['bp_null_mean_ge_bonf']:.2f} efdr<=.05: {rec['bp_n_efdr_le_05']} "
                f"{rec['seconds']:.1f}s")
    meta = dict(
        regime="human_ld", script="validation/human_ld.py", argv=sys.argv[1:],
        quick=q, device=args.device, seed=args.seed, n_per_chr=args.n_per_chr,
        top_k=args.top_k, n_sample=args.n_sample, bp_reps=args.bp_reps, bp_top_k=args.bp_top_k,
        maf_rule=f"alt freq in [{MAF}, {1 - MAF}] in every subset of {list(SUBSETS_FULL)}",
        start_positions=START, snp_range={c: [int(data['pos'][data['chrom'] == c].min()),
                                              int(data['pos'][data['chrom'] == c].max())]
                                          for c in ("chr21", "chr22")},
        subset_sizes_haplotypes={s: int(masks[s].sum()) for s in SUBSETS_FULL},
        clump_distance_loci=CLUMP_D, alphas=list(ALPHAS),
        provenance=provenance(), total_seconds=round(time.time() - T0, 1),
        notes=[
            "rej_asym_hist_*: asymptotic rejection rate over ALL identifiable candidates, "
            "from the scan histogram (GPU histograms bin a float32 z).",
            "rej_{asym,exact,local}_*: rates over n_sample uniformly drawn candidates "
            "(identifiable ones only); local uses the scan's stratified local null (q=0.95).",
            "n_bonferroni_*: counted among the top_k retained hits; hits_censored=True means "
            "the asymptotic count is a lower bound. Exact-p Bonferroni hits are counted among "
            "retained hits only (exact p is not monotone in g2).",
            "window designs are not nulls (real haplotype structure can create genuine k-way "
            "terms); their rejection rates are upper bounds on miscalibration.",
            "cross_chr designs are exact nulls within one homogeneous population; the two "
            "haplotypes of one person are not independent samples (not corrected).",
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
    cens = r.get(key + "_censored")
    return ("≥" if cens else "") + _f(v, 2)


def _cnt(r, key):
    v = r.get(key)
    if v is None:
        return "n/a"
    plus = r.get("hits_censored") and key != "n_bh_hits" or (key == "n_bh_hits" and r.get("bh_censored"))
    return ("≥" if plus and v >= r.get("n_retained", 0) else "") + f"{v:,}"


def write_md(out, path):
    meta, recs = out["meta"], out["records"]
    scans = [r for r in recs if r.get("analysis") != "block_permute"]
    bps = [r for r in recs if r.get("analysis") == "block_permute"]

    def R(sub, design, k):
        for r in scans:
            if r["subset"] == sub and r["design"] == design and r["k"] == k:
                return r
        return None

    subsets = [s for s in ("EUR", "AFR", "AFR_noadmix", "EUR+AFR", "POOLED", "ALL")
               if any(r["subset"] == s for r in scans)]
    designs = []
    for r in scans:
        if r["design"] not in designs:
            designs.append(r["design"])
    ks = sorted({r["k"] for r in scans})
    L = []
    w = L.append
    sz = meta["subset_sizes_haplotypes"]
    rng = meta["snp_range"]
    w(f"# Real-data validation: human LD and population structure (1000 Genomes 30x)\n")
    w(f"Generated by `validation/human_ld.py` ({'quick' if meta['quick'] else 'full'} run, "
      f"device `{meta['device']}`, seed {meta['seed']}, {meta['total_seconds']:.0f} s). "
      f"Every number below is read from `{os.path.basename(path)[:-3]}.json`.\n")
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
    w("## Data slice\n")
    w(f"- 3,202 phased individuals = 6,404 haplotypes (each haplotype is one binary sample; "
      f"bit 1 = ALT allele). Super-population labels for {sz['POOLED'] // 2:,} individuals "
      f"(MAGE PC file).")
    w(f"- {meta['n_per_chr']:,} SNPs per chromosome, L = {2 * meta['n_per_chr']:,}: the first "
      f"biallelic PASS SNVs (one record per position) from chr21:{rng['chr21'][0]:,} to "
      f"{rng['chr21'][1]:,} and chr22:{rng['chr22'][0]:,} to {rng['chr22'][1]:,} whose ALT "
      f"frequency is in [0.05, 0.95] **in every subset**, so all subsets are scanned on exactly "
      f"the same loci and the engine's own MAF filter (min_maf = 0.05) drops nothing.")
    w("- Subsets (haplotypes): " + ", ".join(f"{s} {sz[s]:,}" for s in sz) +
      ". AFR_noadmix = AFR without the admixed ACB/ASW; POOLED = all labelled individuals "
      "(AFR, EUR, EAS, SAS, AMR); ALL includes 837 unlabelled individuals.")
    w("- The two haplotypes of a person are treated as independent samples. Under inbreeding "
      "or fine structure they are not; this is noted, not corrected.\n")
    w("## Designs\n")
    w("- **cross_chr** (split topologies, block 1 on chr21, block 2 on chr22; outer gap ≥ "
      f"{meta['n_per_chr']:,} loci): within one homogeneous population the blocks are "
      "independent, so *no k-way interaction* holds exactly. This is a real null whose only "
      "violations are population structure and relatedness.")
    w("- **window** (dense), **window_thin5**, **window_thin20** (every 5th / 20th SNP of each "
      "chromosome): within-chromosome LD. These are *not* nulls. Rejection rates there are "
      "upper bounds on miscalibration, because real haplotype structure creates genuine k-way "
      "log-linear terms. Split-half replication (discovery in one half of the individuals, "
      "test of up to 200 clumped Bonferroni hits in the other half) separates reproducible "
      "population features from noise. It cannot separate them from structure.")
    w("- Rejection rates: `asym(hist)` is the exact fraction of all identifiable candidates "
      "with asymptotic p below α, read from the scan histogram. `asym`, `exact` and `local` "
      f"are rates over {meta['n_sample']:,} uniformly drawn candidates (identifiable ones "
      "only). `local` is the stratified local null with q = 0.95. Bonferroni and BH counts "
      f"are at 0.05 over `n_evaluated`, counted among the top {meta['top_k']:,} retained "
      "hits; `≥` marks a count limited by that cap. `λ_gc` = median(G²)/0.455 and `λ_q95` = "
      "Q95(G²)/3.84, both over identifiable candidates. `≥37.49` / `≥316.5` mark values "
      "saturated by the histogram's |z| ≥ 12 overflow bin.\n")

    def table(design, cols):
        rows = [r for s in subsets for k in ks for r in [R(s, design, k)] if r]
        if not rows:
            return
        w("| subset | M | k | topology | n_evaluated | unident. | λ_gc | λ_q95 | rej 5% asym(hist) "
          "| asym | exact | local | rej 0.1% asym / exact / local | Bonf asym / exact / local "
          "| BH | " + " | ".join(c[0] for c in cols) + " |")
        w("|" + "---|" * (15 + len(cols)))
        for r in rows:
            w(f"| {r['subset']} | {r['M']:,} | {r['k']} | {r['topology']} | {r['n_evaluated']:,} "
              f"| {_pct(r['frac_unidentifiable'])} | {_lam(r, 'lambda_gc')} | {_lam(r, 'lambda_q95')} "
              f"| {_pct(r['rej_asym_hist_05'], 2)} | {_pct(r['rej_asym_05'], 2)} "
              f"| {_pct(r['rej_exact_05'], 2)} | {_pct(r['rej_local_05'], 2)} "
              f"| {_pct(r['rej_asym_001'], 3)} / {_pct(r['rej_exact_001'], 3)} / {_pct(r['rej_local_001'], 3)} "
              f"| {_cnt(r, 'n_bonferroni_asym')} / {_cnt(r, 'n_bonferroni_exact')} / "
              f"{_cnt(r, 'n_bonferroni_local')} | {_cnt(r, 'n_bh_hits')} | "
              + " | ".join(c[1](r) for c in cols) + " |")
        w("")

    w("## Results\n")
    w("### Cross-chromosome tuples (a real null within one ancestry)\n")
    table("cross_chr", [("index / echo (Bonf)", lambda r: f"{r['n_bonferroni_index']:,} / {r['n_bonferroni_echo']:,}"),
                        ("split-half rep.", lambda r: "–" if not r.get("rep_n_tested") else
                         f"{_pct(r['rep_frac_p05_same_sign'], 0)} of {r['rep_n_tested']}")])
    for design in [d for d in designs if d.startswith("window")]:
        w(f"### Within-chromosome windows: `{design}`\n")
        table(design, [("index / echo (Bonf)", lambda r: f"{r['n_bonferroni_index']:,} / {r['n_bonferroni_echo']:,}"),
                       ("split-half rep.", lambda r: "–" if not r.get("rep_n_tested") else
                        f"{_pct(r['rep_frac_p05_same_sign'], 0)} of {r['rep_n_tested']}")])
    w("`split-half rep.` is the fraction of half-A Bonferroni index hits (up to 200) that have "
      "the same sign and p < 0.05 in the disjoint half B. The null expectation is 2.5 %.\n")

    w("### Sparse cells: identifiable candidates split by their smallest observed cell "
      "(random sample)\n")
    w("| subset | design | k | unident. | share of identifiable with min cell < 5 | λ_gc (min<5 / ≥5) "
      "| λ_q95 (min<5 / ≥5) | rej 5% asym (min<5 / ≥5) | rej 5% exact (min<5 / ≥5) |")
    w("|---|---|---|---|---|---|---|---|---|")
    for r in scans:
        if r["subset"] not in ("EUR", "AFR", "POOLED") or r["design"] not in ("cross_chr", "window"):
            continue
        w(f"| {r['subset']} | {r['design']} | {r['k']} | {_pct(r['frac_unidentifiable'])} "
          f"| {_pct(r.get('sample_frac_mincell_lt5'))} "
          f"| {_f(r.get('sample_lambda_gc_mincell_lt5'), 2)} / {_f(r.get('sample_lambda_gc_mincell_ge5'), 2)} "
          f"| {_f(r.get('sample_lambda_q95_mincell_lt5'), 2)} / {_f(r.get('sample_lambda_q95_mincell_ge5'), 2)} "
          f"| {_pct(r.get('rej_asym_05_mincell_lt5'), 1)} / {_pct(r.get('rej_asym_05_mincell_ge5'), 1)} "
          f"| {_pct(r.get('rej_exact_05_mincell_lt5'), 1)} / {_pct(r.get('rej_exact_05_mincell_ge5'), 1)} |")
    w("")

    if bps:
        w("### Block-permutation null (`null=\"block_permute\"`, cross-chromosome splits)\n")
        w(f"{meta['bp_reps']} permutation replicates (they run on the CPU), top "
          f"{meta['bp_top_k']:,} retained per scan. Segment length = outer gap_min, so every "
          "candidate's blocks are decoupled (`frac_decoupled`). The tested null is that the "
          "blocks are independent.\n")
        w("| subset | k | topology | n_evaluated | frac decoupled | observed / null mean ≥ "
          "p 1e-4, 1e-5, 1e-6 | observed ≥ Bonf | null mean ≥ Bonf | hits with eFDR ≤ 0.05 "
          "| top g2 (eFDR) | max g2 per null replicate |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in bps:
            lv = r.get("bp_observed_ge_level")
            nl = r.get("bp_null_mean_ge_level")
            lvs = ("n/a" if lv is None else ", ".join(
                f"{('≥' if o >= r['bp_top_k'] else '')}{o} / {n:.1f}" for o, n in zip(lv, nl)))
            obs_b = r["bp_observed_ge_bonf"]
            w(f"| {r['subset']} | {r['k']} | {r['topology']} | {r['n_evaluated']:,} "
              f"| {_f(r['bp_frac_decoupled'], 2)} | {lvs} "
              f"| {('≥' if obs_b >= r['bp_top_k'] else '')}{obs_b:,} | {_f(r['bp_null_mean_ge_bonf'], 2)} "
              f"| {('≥' if r['bp_n_efdr_le_05'] >= r['bp_top_k'] else '')}{r['bp_n_efdr_le_05']:,} "
              f"| {_f(r['bp_top_g2'], 1)} ({_f(r['bp_top_efdr'], 2)}) "
              f"| {', '.join(_f(x, 1) for x in r['bp_null_max_g2'])} |")
        w("")

    # ---------------- answers ----------------
    w("## Answers\n")
    eur = {k: R("EUR", "cross_chr", k) for k in ks}
    afr = {k: R("AFR", "cross_chr", k) for k in ks}
    pol = {k: R("POOLED", "cross_chr", k) for k in ks}
    ea = {k: R("EUR+AFR", "cross_chr", k) for k in ks}
    alln = {k: R("ALL", "cross_chr", k) for k in ks}
    ck = [k for k in ks if eur.get(k)]

    def lamline(dct, key="lambda_q95"):
        return ", ".join(f"k={k}: {_lam(dct[k], key)}" for k in ck if dct.get(k))

    single = [r for r in scans if r["design"] == "cross_chr" and r["subset"] in ("EUR", "AFR", "AFR_noadmix")]
    s_bonf = sum(r["n_bonferroni_asym"] for r in single)
    s_bh = sum(r["n_bh_hits"] for r in single)

    def rng_of(key, kk):
        v = [r[key] for r in single if r["k"] in kk and r.get(key) is not None]
        return "n/a" if not v else f"{min(v):.2f}–{max(v):.2f}"

    def rngp(key, kk):
        v = [r[key] for r in single if r["k"] in kk and r.get(key) is not None]
        return "n/a" if not v else f"{100 * min(v):.1f}–{100 * max(v):.1f} %"

    w("**1. Does g2's λ stay near 1 under real LD within one ancestry?** On the real null "
      "(cross-chromosome tuples whose blocks are SNP pairs or triples in strong LD; EUR, AFR, "
      "AFR_noadmix), it depends on the order and on which λ you read. λ_q95 is "
      f"{rng_of('lambda_q95', (2, 3))} at k = 2–3, {rng_of('lambda_q95', (4,))} at k = 4 "
      f"and {rng_of('lambda_q95', (5,))} at k = 5. The asymptotic 5 % rejection rate over "
      f"all identifiable candidates is {rngp('rej_asym_hist_05', (2, 3))} at k = 2–3, "
      f"{rngp('rej_asym_hist_05', (4,))} at k = 4 and {rngp('rej_asym_hist_05', (5,))} at "
      f"k = 5. Summed over these single-ancestry null scans there are {s_bonf} asymptotic "
      f"Bonferroni hits and {s_bh} BH hits. So the bulk tail is calibrated at k = 2–3, "
      "slightly anti-conservative at k = 4 and clearly anti-conservative at k = 5, where "
      "nearly every table is sparse. The **median** λ_gc is "
      f"not near 1 for k ≥ 3: {rng_of('lambda_gc', (3,))} at k = 3, {rng_of('lambda_gc', (4,))} "
      f"at k = 4 and {rng_of('lambda_gc', (5,))} at k = 5, against {rng_of('lambda_gc', (2,))} "
      "at k = 2. This is the sparse-cell effect (answer 4), not LD. Within-chromosome windows "
      "are a different matter. There, λ is far above 1 at every k even within one ancestry, "
      "and Bonferroni hits found in one half of the individuals replicate in the other half "
      "(tables above). Real haplotype blocks carry genuine higher-order log-linear terms. "
      "The synthetic Markov-chain LD backgrounds of the test suite have none, so they "
      "overstate how null-like real LD is.\n")
    if all(pol.get(k) for k in ck):
        w("**2. How much does pooling ancestries inflate λ on the same SNPs?** Cross-chromosome "
          "tuples, single ancestry vs pools:\n")
        w("| k | EUR λ_gc / λ_q95 | AFR | EUR+AFR | POOLED | ALL |")
        w("|---|---|---|---|---|---|")
        for k in ck:
            cells = []
            for dct in (eur, afr, ea, pol, alln):
                r = dct.get(k)
                cells.append("n/a" if r is None else f"{_lam(r, 'lambda_gc')} / {_lam(r, 'lambda_q95')}")
            w(f"| {k} | " + " | ".join(cells) + " |")
        w("")
        w("As in the synthetic mixtures, inflation is largest at k = 2. Unlike them, it is "
          "**not mild at k = 3–4**. In the POOLED sample, λ_q95 at k = 3 and 4 is "
          + " and ".join(_lam(pol[k], 'lambda_q95') for k in (3, 4) if pol.get(k)) +
          ", and asymptotic Bonferroni hits reach the retention cap. The synthetic Balding–Nichols "
          "mixtures had no LD inside a block. Here each block is a pair or triple of SNPs in "
          "strong LD whose haplotype frequencies differ between continents, and a mixture "
          "of such blocks has genuine between-block higher-order terms. Medians understate "
          "this at k ≥ 3, because the median is dominated by the sparse-cell inflation that "
          "is present without structure too.\n")
    if all(pol.get(k) for k in ck):
        w("**3. Does the local null bring back the bulk and the Bonferroni tail?** It restores "
          "the bulk. The local-null 5 % rejection rate on pooled cross-chromosome tuples is "
          + ", ".join(f"{_pct(pol[k]['rej_local_05'], 1)} (k={k})" for k in ck) +
          ". It does **not** restore the tail. Local-null Bonferroni hits on the same null "
          "tuples number "
          + ", ".join(f"{_cnt(pol[k], 'n_bonferroni_local')} (k={k})" for k in ck) +
          " in POOLED and "
          + ", ".join(f"{_cnt(ea[k], 'n_bonferroni_local')} (k={k})" for k in ck if ea.get(k)) +
          " in EUR+AFR. At k = 2 the stratum λ is large enough to absorb most of the tail. "
          "At k = 3–4 it is not, because structure inflates the extreme tail more than the "
          "95th percentile. Within windows, where many hits are real haplotype features, the "
          "local null also leaves Bonferroni hits (tables above). There it cannot tell real "
          "haplotype structure from inflation.\n")
    w("**4. How large is the unidentifiable fraction under real LD, and does it bias λ?** "
      "It is large. On cross-chromosome tuples it is "
      + ", ".join(f"{_pct(eur[k]['frac_unidentifiable'])} (EUR k={k})" for k in ck) +
      ". A pair of SNPs in complete LD (only 3 of 4 haplotypes present) makes every tuple "
      "that contains it unidentifiable. In dense windows it reaches "
      + ", ".join(f"{_pct(R('EUR', 'window', k)['frac_unidentifiable'])} (k={k})" for k in ks
                  if R("EUR", "window", k)) +
      " in EUR, so at k ≥ 4 most candidates are not tests at all. Pooling lowers it: "
      "POOLED has more haplotypes and more distinct combinations. Among identifiable candidates, "
      "the median inflation sits entirely in candidates with a small cell. In EUR "
      "cross-chromosome tuples the median λ for min cell < 5 vs ≥ 5 is "
      + ", ".join(f"{_f(eur[k].get('sample_lambda_gc_mincell_lt5'), 2)} vs "
                  f"{_f(eur[k].get('sample_lambda_gc_mincell_ge5'), 2)} (k={k})" for k in ck if k >= 3) +
      ", while λ_q95 is "
      + ", ".join(f"{_f(eur[k].get('sample_lambda_q95_mincell_lt5'), 2)} vs "
                  f"{_f(eur[k].get('sample_lambda_q95_mincell_ge5'), 2)} (k={k})" for k in ck if k >= 3) +
      ". In dense windows the opposite holds: candidates with all cells ≥ 5 are *more* "
      "inflated than sparse ones (see the table), as expected if the excess is real signal "
      "rather than a sparse-cell artefact. Excluding unidentifiable tables therefore does "
      "not bias the tail. It leaves a sparse-cell population whose median G² is inflated "
      "and whose tail is close to χ²₁. λ_gc (the median) is the wrong summary for k ≥ 3 on "
      "real LD data. Use λ_q95.\n")
    w("**5. Do exact p-values control the sparse-cell tail?** Yes, and conservatively. On "
      "EUR cross-chromosome tuples the exact 5 % rate is "
      + ", ".join(f"{_pct(eur[k]['rej_exact_05'], 1)} (k={k})" for k in ck) +
      ", against "
      + ", ".join(f"{_pct(eur[k]['rej_asym_05'], 1)}" for k in ck) +
      " for asymptotic p. With min cell < 5 the exact rate drops well below nominal. Exact p "
      "does nothing against structure: POOLED cross-chromosome exact Bonferroni hits are "
      + ", ".join(f"{_cnt(pol[k], 'n_bonferroni_exact')} (k={k})" for k in ck if pol.get(k)) + ".\n")
    if bps:
        b_eur = [r for r in bps if r["subset"] == "EUR"]
        b_pol = [r for r in bps if r["subset"] == "POOLED"]
        def lvl(r):
            if r.get("bp_observed_ge_level") is None:
                return "n/a"
            return ", ".join(f"{o} vs {n:.1f}" for o, n in zip(r["bp_observed_ge_level"], r["bp_null_mean_ge_level"]))
        w("**6. What does block_permute report for split topologies?** Within one ancestry "
          "there is no excess at the Bonferroni level. In EUR the observed / null-mean counts "
          "at the Bonferroni threshold are "
          + ", ".join(f"{r['bp_observed_ge_bonf']} / {r['bp_null_mean_ge_bonf']:.2f} (k={r['k']})" for r in b_eur) +
          ". Its eFDR nevertheless marks some hits ≤ 0.05: "
          + ", ".join(f"{r['bp_n_efdr_le_05']} at k={r['k']}" for r in b_eur) +
          " in EUR. Observed vs null-mean counts at p ≤ 1e-4, 1e-5 and 1e-6 in EUR are "
          + "; ".join(f"k={r['k']}: {lvl(r)}" for r in b_eur) +
          ". The eFDR ≤ 0.05 hits form "
          + ", ".join(f"{r.get('bp_efdr05_clumps_D100', 0)} distinct locus pair(s) (k={r['k']}, clumped at 100 loci)"
                      for r in b_eur if r['bp_n_efdr_le_05']) +
          ". In the full EUR scan the hits at p ≤ 1e-6 number "
          + ", ".join(f"{eur[k].get('tail_p1e6_n')} (k={k}; {eur[k].get('tail_p1e6_clumps_D100')} clump(s), "
                      f"{eur[k].get('tail_p1e6_expected_independent'):.0f} expected from n_evaluated independent χ²₁ tests)"
                      for k in ck if eur.get(k) and eur[k].get('tail_p1e6_n') is not None) +
          ". Tail counts of LD-correlated tests come in clusters, so one chance cluster of "
          "correlated pairs (two LD blocks, one on each chromosome) moves the observed count far "
          "from the replicate mean. eFDR treats those counts as if they were independent. "
          "eFDR ≤ 0.05 without any Bonferroni-level excess means the top of the observed "
          "list sits above all R null maxima (or nearly so). That happens by chance with "
          "probability about 1/(R+1), and more often if the data carry any between-chromosome "
          "dependence that permutation destroys: fine substructure, or the pairing of a "
          "person's two haplotypes. "
          + (f"For the EUR k=2 hits with eFDR ≤ 0.05, the mean of the largest per-site "
             f"|freq(FIN) − freq(other EUR)| is {b_eur[0]['substructure_hits_mean_max_abs_dfreq']:.3f}, "
             f"against {b_eur[0]['substructure_random_tuples_mean_max_abs_dfreq']:.3f} for random "
             "candidates of the same topology (a crude substructure check). "
             if b_eur and b_eur[0].get("substructure_hits_mean_max_abs_dfreq") is not None else "") +
          "On pooled samples every retained hit gets eFDR ≤ 0.05 ("
          + ", ".join(f"{r['bp_n_efdr_le_05']:,} of {r['bp_top_k']:,} at k={r['k']}" for r in b_pol) +
          "). This is as documented: block_permute tests block independence, and population "
          "structure violates it. **block_permute is not a control for population structure.**\n")
    wr = [R(s, "window", 3) for s in subsets if R(s, "window", 3)]
    if wr:
        w("**7. LD echoes.** Greedy clumping (an echo is a Bonferroni hit whose sites are each "
          f"within {meta['clump_distance_loci']} loci of a stronger index hit) leaves "
          + ", ".join(f"{r['n_bonferroni_index']:,} index hits of {_cnt(r, 'n_bonferroni_asym')} "
                      f"({r['subset']}, window k=3)" for r in wr[:3]) +
          ". Most window hits are echoes of a smaller number of loci, and even the index "
          "hits overlap heavily.\n")
    w("## Differences from the synthetic picture\n")
    w("- Real haplotype LD carries genuine k-way terms among nearby SNPs at k = 3, 4 and 5. "
      "These are reproducible features of the population, not artefacts: they replicate in "
      "independent halves. Window scans of dense human haplotypes therefore return thousands "
      "of Bonferroni hits within a single ancestry. Neither the exact p-value nor the local "
      "null removes them, because they are real log-linear terms. They are not evidence of "
      "epistasis or of any biological interaction.")
    sub_rows = [r for r in single if r.get("top50")]
    if sub_rows:
        w("- Fine structure below the Bonferroni level, within one continental group. For the "
          "50 strongest cross-chromosome tuples (hit / random tuples of the same topology), the "
          "mean over tuples of the largest per-site allele-frequency difference between "
          "sub-groups (FIN vs other EUR; ACB+ASW vs other AFR; LWK vs West AFR) is "
          + ", ".join(f"{r['top50']['substructure_hits_mean_max_abs_dfreq']:.3f} / "
                      f"{r['top50']['substructure_random_tuples_mean_max_abs_dfreq']:.3f} "
                      f"({r['subset']} k={r['k']})" for r in sub_rows) +
          ". Where the hit value clearly exceeds the random value, the extreme tail is enriched "
          "for sub-continentally differentiated SNPs, even though λ and the Bonferroni count "
          "look clean.")
    w("- Structure-induced inflation does not fade at k ≥ 3 when the blocks are in LD (see "
      "the pooling table). The synthetic 'mild at k = 3–4' result comes from mixtures "
      "without within-block LD.")
    w(f"- The median λ_gc on the single-ancestry real null is {rng_of('lambda_gc', (3, 4, 5))} "
      f"at k = 3–5, with M = {min(r['M'] for r in single):,}–{max(r['M'] for r in single):,} "
      f"and MAF ≥ 0.05, while λ_q95 at k = 3–4 is {rng_of('lambda_q95', (3, 4))}. "
      "λ_gc alone would wrongly suggest inflation.")
    w("- λ_gc and the local-null λ saturate when the median (or 95th percentile) |z| exceeds "
      "12, the histogram's last bin: λ_gc ≤ 316.5 and λ_q95 ≤ 37.5. This happens on k = 2 "
      "windows, where LD itself is the signal. The reported values are then lower bounds, "
      "and the engine does not flag this.\n")
    w("## Recommendations\n")
    w("- Report λ_q95 alongside λ_gc and read the tail from λ_q95 for k ≥ 3. Flag λ values "
      "taken from the overflow bin.")
    w("- For real haplotype or genotype data, do not run dense within-chromosome window scans "
      "expecting a null background. Rank and interpret window hits only together with a "
      "haplotype-aware null, or restrict the search to tuples whose blocks are separated "
      "beyond LD (split topologies with a large gap_min).")
    w("- Never pool continental ancestries. No combination of λ_gc, the local null, exact p "
      "or block_permute removes structure in the Bonferroni tail at k = 2–4. Scan within "
      "ancestry and combine afterwards; until sample-side stratification exists, say so in "
      "the docs at every order, not only at k = 2.")
    w("- Prefer exact p (or the local null) for k ≥ 3 on real LD. Both are near or below "
      "nominal on the cross-chromosome null within one ancestry.")
    w("- Document that block_permute's eFDR treats any between-block dependence as signal, "
      "including subtle substructure and relatedness. Its top-of-list eFDR of 0 is unreliable "
      "with few replicates.\n")
    w("## What could not be determined\n")
    w("- Whether the within-window k-way terms are anything other than haplotype structure. "
      "Without a haplotype-aware null (e.g. a coalescent simulation matched to these "
      "populations), window rejection rates are only upper bounds on miscalibration.")
    w("- FWER over many independent null datasets. There is one slice per subset; the "
      "cross-chromosome Bonferroni counts are a single realisation each.")
    w("- The effect of treating two haplotypes per person as independent. It is not corrected; "
      "the within-ancestry cross-chromosome tails look calibrated, so the effect is small at "
      "this scale.")
    w("- Sample-side stratification (per-ancestry no-interaction fits). The engine does not "
      "implement it, so it could not be tested.\n")
    p = meta["provenance"]
    w(f"_Provenance: git {p.get('git_head')}, engine tree dirty: {p.get('engine_tree_dirty')} "
      f"({', '.join(p.get('engine_dirty_files') or []) or '-'}); hgsse {p.get('hgsse_version')}._\n")
    with open(path, "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
