#!/usr/bin/env python
"""M16: pilot of an exhaustive three-way (SNP x SNP x SNP x trait) search on the yeast BY x RM
cross.

Run from the repository root:

    .venv/bin/python validation/yeast_k3.py            # full  -> results/yeast_k3.{json,md}
    .venv/bin/python validation/yeast_k3.py --quick    # quick -> results/yeast_k3.quick.*

Question. Does an exhaustive search over ALL marker triples find a three-way interaction
with a trait beyond the published pairwise list (Bloom et al. 2015)? A clean null is a
valid outcome; then the report says which effect sizes it rules out. This is a pilot:
three traits, not twenty.

PROTOCOL (fixed before any real-trait scan was run; do not edit after the fact)
================================================================================

Data.
  * Discovery panel: the 2,110-segregant development split (registry 2.1 / 2.2;
    28,220 haploid markers, bit 1 = RM allele, no missing genotypes; true tetrad IDs).
  * Full panel (4,390 segregants) is reconstructed from the downloaded .RData files
    (PUB/yeast_byxrm_bloom2015/{genotypes,cross,phenotypes,pheno_raw}.RData, tetrad.chart):
    the files are copied into validation/cache/yeast_full/rdata, an R script written by
    this file is run with ``Rscript --vanilla`` from a different directory with explicit
    paths; it only load()s the objects and writes plain matrices / tables. Nothing from the
    archives is sourced. The 2,110 development segregants must be an exact subset (same
    names, same genotypes, same trait values, whole tetrads); the remaining segregants are
    the REPLICATION half. If any check fails the replication half is not used.
  * Published pair list ``bloom2015_int.txt`` as in validation/head_to_head.py.

Traits (rule fixed in advance). Ethanol (the trait with the single Bonferroni-significant
published pair in M14) plus the two other traits with the most published pairs in
bloom2015_int.txt (ties: larger summed LOD): ManganeseSulfate (29 pairs) and CopperSulfate
(25 pairs). Quick mode: Ethanol only.

Trait -> groups. Primary: TOP VERSUS BOTTOM THIRD ("tertile"): segregants with a trait value
above the 2/3 quantile (high) against those at or below the 1/3 quantile (low); the middle
third and missing values are dropped. Secondary: the M14 median split (above the median =
high; missing dropped). Power trade-off, for a small effect on a normal trait: the
non-centrality of a 1-df two-group test is proportional to n1 n2 / (n1 + n2) times the
squared difference of the group means of the liability: median split 0.637 n, extreme
thirds 0.794 n (continuous trait = n). The thirds use 2/3 of the segregants but separate
them more, so they carry ~25 % more information per experiment on a small pure effect; the
cost is sparser 2^3 x 2 tables (about 700 segregants per group, ~88 per cell) and a stronger
selection on the trait, which amplifies scale artefacts of strong additive QTL (below).

Search. All C(L, 3) marker triples (L = markers passing min_maf 0.05 in the analysed
samples) with ``contrast=`` groups: per triple the LRT that the three-way log-linear term
differs between high and low, with every lower-order term free per group (= the 4-way
SNP x SNP x SNP x trait term = a logistic model of the group on the three markers with all
main and pairwise terms, testing the three-way product). ``device="auto"`` (recorded; it
must resolve to the GPU). top_k = 100,000 hits by g2_contrast, annotated with the exact
conditional p. If a full scan of the 28,220 markers takes longer than 2 h per trait the
search falls back to an LD-thinned marker set (not expected: a 5,000-marker probe ran at
2.7-3.0e9 triples/s, i.e. ~21 min for 3.7e12 triples).
Amendment (after the first full run was killed by the OOM killer during its first,
PERMUTED scan; no real-trait scan had run): the triples are enumerated with the existing
split topology, blocks (1, 2), unbounded gap (one anchor site, then any pair to its right),
instead of window(3, L-1), whose pattern table is O(L^2) and does not fit in host memory at
L = 28,220; both cover every triple exactly once with identical statistics (checked at
2,000 markers). top_k was lowered from 200,000 to 100,000 to bound the host-side survivor
buffer.

Multiple testing (primary). Exact-Bonferroni over the engine's testable count:
log10_p_exact_testable_bonf <= log10(0.05). (tarone="full" is CPU-only and unavailable with
contrast=; not used.)

Null. Three phenotype permutations per trait for the primary design, one per trait for
the secondary design, each through the identical pipeline. Permutation is WITHIN TETRADS:
the trait values of a tetrad are shuffled among its members (missing values stay missing,
in place). Reason: siblings share half their genome by descent and a tetrad is exactly 2:2
at every marker, so the group composition of a tetrad is a cluster; within-tetrad shuffling
keeps the number of high / low segregants per tetrad (the clustering of the groups) and
removes only the genotype-trait association. Singleton tetrads keep their value (10 of
2,110 segregants). This is the global null (no QTL at all); it does not test the
"pure three-way" null in the presence of strong additive and pairwise QTL, which is what the
per-hit refits below are for. Reported: significant hits / clumps per permutation, the
j-th largest statistic (j = 1, 10, 100, 1,000, 10,000, 100,000) of the real scan against the
permutations, and the tail ratio observed / expected count of triples with asymptotic
p <= 1e-9, 1e-10, 1e-11 (expected = n_testable x p).
Post-hoc addition (after the first null scans): at full marker density neighbouring markers
are nearly identical, so the count of triples beyond a deep threshold is extremely
overdispersed (its mean is n_testable x p, its typical value far lower); the tail ratio of
one scan is then not a calibration measure. A supplementary diagnostic scans, for every
permuted (and the real) grouping, the 2,000 evenly spaced markers of quick mode completely
down to G2 = 18 and reports observed / expected counts at chi2_1 p = 1e-6, 1e-7, 1e-8 overall
and for three-chromosome triples (the GPU result equals the CPU result: checked at 700
markers on a real trait, identical ranks and scores).

Chromosome classes. Every hit is classed by the number of distinct chromosomes among its
three markers (3, 2, 1). In a recombinant cross, markers on different chromosomes are
independent (a near-exact null for marker-marker association). The contrast, however, tests
a DIFFERENCE between trait groups of the three-way term, with all marker-marker terms free
per group: LD by itself is shared by both groups and cannot make a contrast hit; LD matters
only together with trait association - (a) selection on a trait that depends on linked QTL
changes their joint distribution differently in the two groups (a group-specific LD
pattern), and (b) a triple of markers in LD with one or two strong QTL inherits their
signal, so linked markers form echo clouds. Thresholding a continuous additive trait is
itself non-linear on the logit scale, so three strong additive QTL can give a small
three-way logit term (scale artefact) on any chromosome configuration.

Hits. Significant hits are clumped greedily in score order: a hit is an echo of a stronger
index hit when each of its three (sorted) markers lies within 50 kb of the corresponding
marker of the index hit (M14 rule extended to triples). For every significant clump (or the
top 5 clumps of a trait when none is significant) the lead triple is refitted: the
2x2x2x2 table; grouped logistic fits of the group on the markers (main effects; + pairwise
terms; + three-way term), with the LRT of every pairwise term and of the three-way term
(the latter must equal g2_contrast); the per-marker main-effect tests; the sub-pairs'
contrast statistics and published-pair matches (50 kb) and the published additive QTL
markers nearby; and a CONTINUOUS-trait check: OLS of the trait (all non-missing segregants)
on the full factorial in +-1 coding, t-test of the three-way coefficient and its share of
variance - a three-way term that is a thresholding artefact of additive QTL vanishes here.
Comparison with k = 2: the k = 2 contrast scan of the same trait and design (all pairs):
significant pairs, and whether a sub-pair of each triple is a significant pair.

Planted-effect power. A pure three-way effect is planted into a within-tetrad permuted,
standardised trait: t' = t_perm + delta * s, s = (2g1-1)(2g2-1)(2g3-1) for three random
markers on three different chromosomes (balanced, so s is orthogonal to every main and
pairwise term: the planted effect explains delta^2 / (1 + delta^2) of the variance and is
purely three-way). The trait is then grouped by each design, the planted triple is scored
with the exact contrast p and called detected when its exact p times the real scan's
n_testable is <= 0.05. Power at a grid of delta (40 replicates per point per design; random
triple and permutation per replicate), also on the full 4,390 panel (n_testable taken from
the discovery scan; the family size is the same). One full scan with a plant at the
detectable size checks that the plant is found by the whole pipeline (top-k, clumping).

Replication (pre-specified). Candidates: the lead triples of all significant discovery
clumps of the primary design, plus the top 10 clumps per trait of the primary design
whether significant or not. Each is tested in the replication half (the 2,280 segregants
not in the development split; groups formed by the same rule inside that half) with the
exact contrast p. Replicated: same sign of theta_diff and p x (number of candidates) <=
0.05. Positive control: the published Ethanol pair (chrXII 19025 x chrXIV 23472) at k = 2
in the same half.

Gates.
  G1 feasibility: a full 28,220-marker scan of one trait <= 2 h on the GPU.
  G2 calibration (primary, within-tetrad permutations): at most 1 of the 9 permutation scans
     with any exact-Bonferroni significant hit (Binomial(9, 0.05): P(>= 2) = 0.07), and the
     pooled tail ratio (sum observed / sum expected over the permutation scans) at
     asymptotic p <= 1e-10 within [0.5, 2] (evaluated only when the pooled expected count
     is >= 20; not evaluable in quick mode).
  G3 a discovery hit is called a candidate three-way interaction only if it is significant,
     its continuous-trait three-way t-test is nominally significant (p < 0.05) with the same
     sign, and it replicates (rule above). Otherwise it is reported as not established.

Determinism: fixed seeds; everything except timings and machine load is deterministic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
import warnings
from itertools import combinations
from math import comb

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, HERE)

import hgsse  # noqa: E402
import head_to_head as h2h  # noqa: E402  (yeast loader, published list, helpers)

RESULTS_DIR = os.path.join(HERE, "results")
CACHE = os.path.join(HERE, "cache")
FULL_DIR = os.path.join(CACHE, "yeast_full")
RDATA_DIR = os.path.join(FULL_DIR, "rdata")
RSCRIPT_DIR = os.path.join(FULL_DIR, "rscript")
EXPORT_DIR = os.path.join(FULL_DIR, "export")
RUNS = os.path.join(CACHE, "yeast_k3")

PUB_YEAST = h2h.YEAST_PUB
RDATA_FILES = ["genotypes.RData", "cross.RData", "phenotypes.RData", "pheno_raw.RData",
               "tetrad.chart"]
RSCRIPT = os.path.expanduser("~/.local/opt/micromamba/root/envs/hgsse-r/bin/Rscript")

TRAITS = ["Ethanol", "ManganeseSulfate", "CopperSulfate"]
PRIMARY, SECONDARY = "tertile", "median"
MIN_MAF = 0.05
ALPHA = 0.05
LOG_ALPHA = float(np.log10(ALPHA))
TOP_K = 100_000
CLUMP_BP = 50_000
MATCH_BP = 50_000
N_CLUMP_LIST = 20_000          # strongest hits clumped (all significant hits are clumped)
N_TOP_CLUMPS_REPORT = 5
N_REPL_TOP = 10
MAX_CLUMPS_REFIT = 300
THREADS = 6
MAX_SCAN_SECONDS = 2 * 3600
RANKS = (1, 10, 100, 1000, 10000, 100000)
TAIL_P = (-9.0, -10.0, -11.0)
POWER_DELTAS = (0.10, 0.14, 0.18, 0.22, 0.26, 0.30, 0.35)
POWER_REPS = 40
SEED = 16


# --------------------------------------------------------------------------- utilities

def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quiet():
    return h2h.quiet()


# --------------------------------------------------------------------------- full panel

R_EXPORT = r"""
args <- commandArgs(trailingOnly = TRUE)
rd <- args[1]; out <- args[2]
# genotypes: only load() and write plain data
e <- new.env(); nm <- load(file.path(rd, "genotypes.RData"), envir = e)
stopifnot(identical(nm, "gdata"))
g <- e$gdata
stopifnot(is.matrix(g))
con <- file(file.path(out, "geno.bin"), "wb")
step <- 250
for (s in seq(1, nrow(g), by = step)) {
  r <- s:min(nrow(g), s + step - 1)
  v <- t(g[r, , drop = FALSE])
  b <- ifelse(is.na(v), 9L, ifelse(v == 1, 1L, ifelse(v == -1, 0L, 8L)))
  writeBin(as.raw(as.vector(b)), con)
}
close(con)
writeLines(rownames(g), file.path(out, "segregants.txt"))
writeLines(colnames(g), file.path(out, "markers.txt"))
writeLines(c(paste("nrow", nrow(g)), paste("ncol", ncol(g)), paste("na", sum(is.na(g))),
             paste("plus1", sum(g == 1, na.rm = TRUE)), paste("minus1", sum(g == -1, na.rm = TRUE))),
           file.path(out, "geno_summary.txt"))
rm(g, e); invisible(gc())
# cross object: phenotype table (per-segregant trait values) and marker map
e <- new.env(); nm <- load(file.path(rd, "cross.RData"), envir = e)
stopifnot(identical(nm, "cross"))
cr <- e$cross
p <- cr$pheno
write.table(data.frame(seg = rownames(p), p, check.names = FALSE),
            file.path(out, "pheno_cross.tsv"), sep = "\t", quote = FALSE, row.names = FALSE,
            na = "NA")
mk <- do.call(rbind, lapply(names(cr$geno), function(ch) {
  data.frame(chr = ch, name = colnames(cr$geno[[ch]]$data), stringsAsFactors = FALSE)
}))
write.table(mk, file.path(out, "cross_markers.tsv"), sep = "\t", quote = FALSE,
            row.names = FALSE)
writeLines(paste("cross_geno_na", sum(sapply(cr$geno, function(x) sum(is.na(x$data))))),
           file.path(out, "cross_summary.txt"))
rm(cr, e); invisible(gc())
# replicate measurements
for (f in c("phenotypes.RData", "pheno_raw.RData")) {
  e <- new.env(); nm <- load(file.path(rd, f), envir = e)
  stopifnot(identical(nm, "pheno_raw"))
  pr <- e$pheno_raw
  rows <- list()
  for (tr in names(pr)) {
    x <- pr[[tr]]
    len <- sapply(x, length)
    r1 <- sapply(x, function(v) if (length(v) >= 1) v[1] else NA)
    r2 <- sapply(x, function(v) if (length(v) >= 2) v[2] else NA)
    nobs <- sapply(x, function(v) sum(!is.na(v)))
    mn <- sapply(x, function(v) if (all(is.na(v))) NA else mean(v, na.rm = TRUE))
    rows[[tr]] <- data.frame(trait = tr, seg = names(x), n = len, nobs = nobs, r1 = r1, r2 = r2,
                             mean = mn)
  }
  write.table(do.call(rbind, rows), file.path(out, paste0("reps_", sub(".RData", "", f), ".tsv")),
              sep = "\t", quote = FALSE, row.names = FALSE, na = "NA")
}
# tetrad membership (indicator matrix, rows in the genotype order)
e <- new.env(); nm <- load(file.path(rd, "tetrad.chart"), envir = e)
stopifnot(identical(nm, "tetrad.chart"))
tc <- e$tetrad.chart
writeLines(as.character(apply(tc, 1, function(r) paste(which(r == 1), collapse = ","))),
           file.path(out, "tetrad.txt"))
writeLines(c(paste("nrow", nrow(tc)), paste("ncol", ncol(tc)),
             paste("rownames", !is.null(rownames(tc)))), file.path(out, "tetrad_summary.txt"))
"""


def export_full_panel():
    """Copy the .RData files to a fresh scratch directory and export plain tables with R."""
    rec = dict(source_dir=PUB_YEAST, files={})
    os.makedirs(RDATA_DIR, exist_ok=True)
    for f in RDATA_FILES:
        src = os.path.join(PUB_YEAST, f)
        dst = os.path.join(RDATA_DIR, f)
        s = sha256(src)
        if not os.path.exists(dst) or sha256(dst) != s:
            shutil.copyfile(src, dst)
        rec["files"][f] = dict(sha256=s, bytes=os.path.getsize(src))
    done = os.path.join(EXPORT_DIR, "DONE")
    if not os.path.exists(done):
        if not os.path.exists(RSCRIPT):
            raise RuntimeError(f"Rscript not found at {RSCRIPT}")
        os.makedirs(RSCRIPT_DIR, exist_ok=True)
        if os.path.exists(EXPORT_DIR):
            shutil.rmtree(EXPORT_DIR)
        os.makedirs(EXPORT_DIR)
        rs = os.path.join(RSCRIPT_DIR, "export.R")
        with open(rs, "w") as f:
            f.write(R_EXPORT)
        t0 = time.perf_counter()
        p = subprocess.run([RSCRIPT, "--vanilla", rs, RDATA_DIR, EXPORT_DIR], cwd=RSCRIPT_DIR,
                           capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError("R export failed:\n" + p.stdout[-2000:] + p.stderr[-2000:])
        rec["r_seconds"] = round(time.perf_counter() - t0, 1)
        with open(done, "w") as f:
            f.write("ok\n")
    rec["rscript"] = RSCRIPT
    rec["r_version"] = subprocess.run([RSCRIPT, "--version"], capture_output=True,
                                      text=True).stdout.splitlines()[0] if os.path.exists(
        RSCRIPT) else None
    return rec


def _kv(path):
    out = {}
    for ln in open(path):
        k, v = ln.split()
        out[k] = v
    return out


def load_full_panel(Y, dev_ids, dev_fam):
    """Reconstruct the 4,390-segregant panel and check it against the development split."""
    rec = export_full_panel()
    segs = [ln.rstrip("\n") for ln in open(os.path.join(EXPORT_DIR, "segregants.txt"))]
    markers = [ln.rstrip("\n") for ln in open(os.path.join(EXPORT_DIR, "markers.txt"))]
    gs = _kv(os.path.join(EXPORT_DIR, "geno_summary.txt"))
    M, L = len(segs), len(markers)
    raw = np.fromfile(os.path.join(EXPORT_DIR, "geno.bin"), dtype=np.uint8)
    if raw.size != M * L:
        raise RuntimeError("geno.bin size mismatch")
    G = raw.reshape(M, L)
    codes = {int(c): int(n) for c, n in zip(*np.unique(G, return_counts=True))}
    rec.update(shape=[M, L], geno_codes=codes, geno_summary=gs)
    checks = {}
    dev_markers = [ln.rstrip("\n").split("\t")[1] for ln in open(h2h.YEAST_MARKERS)][1:]
    checks["markers_identical_to_dev_panel"] = markers == dev_markers
    checks["no_missing_genotypes"] = set(codes) <= {0, 1}
    pos = {s: i for i, s in enumerate(segs)}
    checks["dev_segregants_all_present"] = all(s in pos for s in dev_ids)
    rows = np.array([pos.get(s, -1) for s in dev_ids])
    checks["dev_genotypes_identical"] = bool(
        checks["dev_segregants_all_present"] and np.array_equal(G[rows], Y["X"]))
    # traits
    ph = [ln.rstrip("\n").split("\t") for ln in open(os.path.join(EXPORT_DIR, "pheno_cross.tsv"))]
    hdr = ph[0]
    if [r[0] for r in ph[1:]] != segs:
        raise RuntimeError("phenotype rows not in genotype order")
    traits = {}
    for j, hname in enumerate(hdr[1:], start=1):
        # R made the names syntactic: "1_E6-Berbamine_1" -> "X1_E6.Berbamine_1"
        m = re.fullmatch(r"X?1_(.+)_1", hname)
        name = m.group(1).replace("E6.Berbamine", "E6-Berbamine") if m else hname
        rec.setdefault("trait_name_map", {})[hname] = name
        traits[name] = np.array([float(r[j]) if r[j] != "NA" else np.nan for r in ph[1:]])
    tr_ok = {}
    for tr, v in Y["traits"].items():
        if tr not in traits:
            tr_ok[tr] = "absent"
            continue
        a, b = traits[tr][rows], v
        same_nan = np.array_equal(np.isnan(a), np.isnan(b))
        diff = float(np.nanmax(np.abs(a - b))) if same_nan else None
        tr_ok[tr] = dict(same_missing=bool(same_nan), max_abs_diff=diff)
    checks["dev_traits"] = tr_ok
    checks["dev_traits_identical"] = all(isinstance(d, dict) and d["same_missing"]
                                         and d["max_abs_diff"] < 1e-6 for d in tr_ok.values())
    # replicates: how the per-segregant value relates to the replicate measurements
    reps = {}
    for ln in list(open(os.path.join(EXPORT_DIR, "reps_phenotypes.tsv")))[1:]:
        t, s, n, nobs, r1, r2, mn = ln.rstrip("\n").split("\t")
        reps.setdefault(t, {})[s] = (int(n), int(nobs), np.nan if mn == "NA" else float(mn))
    rep_summary = {}
    for t, d in reps.items():
        name = t[2:-2]
        vals = np.array([d[s][2] for s in segs])
        tv = traits.get(name)
        nobs = np.array([d[s][1] for s in segs])
        rep_summary[name] = dict(n_obs_counts={int(k): int(v) for k, v in zip(
            *np.unique(nobs, return_counts=True))},
                                 max_slots=int(max(d[s][0] for s in segs)),
                                 n_missing=int(np.isnan(vals).sum()),
                                 value_is_mean_of_reps=bool(
                                     tv is not None and np.array_equal(np.isnan(vals), np.isnan(tv))
                                     and np.nanmax(np.abs(vals - tv)) < 1e-6))
    rec["replicates"] = rep_summary
    with open(os.path.join(EXPORT_DIR, "cross_summary.txt")) as f:
        rec["cross_geno_na"] = int(f.read().split()[1])
    # tetrads
    tet = [ln.strip() for ln in open(os.path.join(EXPORT_DIR, "tetrad.txt"))]
    checks["one_tetrad_per_segregant"] = all(t and "," not in t for t in tet)
    tet = np.array([int(t) for t in tet])
    sizes = np.bincount(np.bincount(tet)[1:]) if len(tet) else []
    rec["tetrads"] = dict(n=int(len(np.unique(tet))),
                          size_counts={int(k): int(v) for k, v in enumerate(sizes) if v and k})
    # dev families must be whole tetrads of the chart (same partition on the dev rows)
    dev_tet = tet[rows]
    part_ok = True
    for f in np.unique(dev_fam):
        if len(np.unique(dev_tet[dev_fam == f])) != 1:
            part_ok = False
            break
    for t in np.unique(dev_tet):
        if len(np.unique(dev_fam[dev_tet == t])) != 1:
            part_ok = False
            break
    checks["dev_families_equal_tetrad_chart"] = part_ok
    in_dev = np.zeros(M, bool)
    in_dev[rows] = True
    split_tet = [t for t in np.unique(tet) if 0 < in_dev[tet == t].sum() < (tet == t).sum()]
    checks["no_tetrad_split_between_halves"] = len(split_tet) == 0
    rec["n_tetrads_split_between_halves"] = len(split_tet)
    rec["checks"] = checks
    ok = all(v for k, v in checks.items() if isinstance(v, bool))
    rec["usable"] = bool(ok)
    rep = ~in_dev
    rec["n_replication"] = int(rep.sum())
    rec["n_dev"] = int(in_dev.sum())
    return rec, dict(G=G, traits=traits, tetrad=tet, in_dev=in_dev, rep_rows=np.flatnonzero(rep),
                     dev_rows=rows, segs=segs)


# --------------------------------------------------------------------------- designs

def make_groups(t, design):
    """Return (sel, y): boolean mask of the samples used and their 0/1 group (1 = high)."""
    keep = ~np.isnan(t)
    if design == "median":
        med = np.median(t[keep])
        sel = keep
        y = (t[sel] > med).astype(np.int64)
        return sel, y, dict(median=float(med))
    if design == "tertile":
        lo, hi = np.quantile(t[keep], [1 / 3, 2 / 3])
        sel = keep & ((t <= lo) | (t > hi))
        y = (t[sel] > hi).astype(np.int64)
        return sel, y, dict(q_low=float(lo), q_high=float(hi))
    raise ValueError(design)


def permute_within(t, fam, rng):
    """Shuffle non-missing trait values among the non-missing members of each family."""
    out = t.copy()
    order = np.argsort(fam, kind="stable")
    fs = fam[order]
    bounds = np.flatnonzero(np.diff(fs)) + 1
    for grp in np.split(order, bounds):
        g = grp[~np.isnan(t[grp])]
        if len(g) > 1:
            out[g] = t[rng.permutation(g)]
    return out


# --------------------------------------------------------------------------- scanning

def dataset(X):
    with quiet():
        return hgsse.Dataset.from_numpy(np.ascontiguousarray(X, dtype=np.uint8), min_maf=MIN_MAF,
                                        compact=False)


def chrom_classes(loci, chrom):
    c = chrom[np.asarray(loci)]
    s = np.sort(c, axis=1)
    return 1 + (s[:, 1] != s[:, 0]).astype(int) + (s[:, 2] != s[:, 1]).astype(int)


def family_class_counts(valid_chrom):
    n = np.bincount(valid_chrom)
    n = n[n > 0].astype(object)
    total = comb(int(sum(n)), 3)
    one = sum(comb(int(x), 3) for x in n)
    e1, e2, e3 = 0, 0, 0
    for x in n:          # elementary symmetric polynomials
        e3 += e2 * x
        e2 += e1 * x
        e1 += x
    three = int(e3)
    return {"3": three, "2": total - one - three, "1": one, "total": total}


def topology(k, L):
    """All k-subsets of L loci. k = 2: window(2, L-1) (L pattern rows). k = 3: split blocks
    (1, 2) with unbounded gap: a single anchor site followed by any pair to its right
    (pattern table of L-1 rows). The window(3, L-1) form covers the same triples but its
    pattern table has C(L-1, 2) rows (3.98e8 x 2 int64 = 6.4 GB at L = 28,220) and the scan
    ran out of host memory (15 GB) - see the M16 log. Same candidates, same statistics; only
    the rank order of candidates differs."""
    if k == 2:
        t = h2h.topo_all(2, L)
    elif k == 3:
        t = hgsse.Topology.split(blocks=(1, 2), inner_w=L - 1, gap_min=1, gap_max=None,
                                 max_rows=10**9)
    else:
        raise ValueError(k)
    if t.count(L, 1) != comb(L, k):
        raise RuntimeError("topology does not cover every k-subset exactly once")
    return t


def run_scan(tag, X, y, k, *, mode, top_k=TOP_K, force=False):
    """Scan (cached by tag). Returns a dict of arrays + metadata."""
    os.makedirs(os.path.join(RUNS, mode), exist_ok=True)
    path = os.path.join(RUNS, mode, tag + ".npz")
    meta_path = os.path.join(RUNS, mode, tag + ".json")
    if os.path.exists(path) and os.path.exists(meta_path) and not force:
        z = np.load(path, allow_pickle=False)
        d = {kk: z[kk] for kk in z.files}
        d["meta"] = json.load(open(meta_path))
        return d
    ds = dataset(X)
    topo = topology(k, ds.L)
    state = h2h.load_state()
    t0 = time.perf_counter()
    with quiet():
        r = hgsse.scan(ds, topo, contrast=np.asarray(y), top_k=int(top_k), device="auto",
                       n_threads=THREADS, annotate=False)
    wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    with quiet():
        h = hgsse.hits.annotate(r, ds, n_threads=THREADS)
    t_ann = time.perf_counter() - t1
    state_after = h2h.load_state()
    n_cand = int(topo.count(ds.L, 1))
    d = dict(
        loci=np.asarray(h.loci, np.int32),
        score=np.asarray(h.score, np.float64),
        log10_p=np.asarray(h.log10_p, np.float64),
        log10_p_exact=np.asarray(h.log10_p_exact, np.float64),
        lpb=np.asarray(h.log10_p_exact_testable_bonf, np.float64),
        theta_diff=np.asarray(h.theta_diff, np.float64),
        group_table=np.asarray(h.group_table, np.int32)[: min(len(h), 5000)],
    )
    cb = np.asarray(h.carried_by).astype(str)
    d["carried_code"] = np.select([cb == "0", cb == "1", cb == "reversed"], [0, 1, 2], 3)
    valid = np.asarray(ds.col_valid, bool)
    meta = dict(tag=tag, k=k, M=int(X.shape[0]), L_input=int(X.shape[1]),
                L_valid=int(valid.sum()), n_candidates=n_cand,
                n_evaluated=int(r.n_evaluated), n_testable=int(r.n_testable),
                n_unidentifiable=int(r.n_unidentifiable), truncated=bool(r.truncated),
                device=r.device, device_requested=r.device_requested,
                device_reason=r.device_reason, engine_seconds=float(r.seconds),
                wall_seconds=float(wall), annotate_seconds=float(t_ann),
                rate_per_s=float(n_cand / wall), n_hits=int(len(h)),
                n_sig=int(np.sum(d["lpb"] <= LOG_ALPHA)),
                last_hit_significant=bool(d["lpb"][-1] <= LOG_ALPHA) if len(h) else False,
                n_exact_nan=int(np.isnan(d["log10_p_exact"]).sum()),
                cuda_stats={kk: v for kk, v in (r.extra.get("cuda_stats") or {}).items()
                            if isinstance(v, (int, float, str))},
                load_before=state, load_after=state_after,
                n_group=[int((np.asarray(y) == 0).sum()), int((np.asarray(y) == 1).sum())],
                topology=("split(blocks=(1, 2), inner_w=L-1, gap unbounded)" if k == 3
                          else "window(2, L-1)"),
                max_rss_gb_process=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    d["valid"] = valid
    np.savez_compressed(path, **d)
    with open(meta_path, "w") as f:
        json.dump(h2h.jclean(meta), f, indent=1)
    d["meta"] = meta
    return d


def valid_mask(X):
    p = X.mean(axis=0)
    maf = np.minimum(p, 1 - p)
    return maf >= MIN_MAF


# --------------------------------------------------------------------------- clumping

def clump_triples(loci, chrom, pos, window=CLUMP_BP):
    """Greedy, in the given (strength) order; sorted loci compared position by position."""
    loci = np.sort(np.asarray(loci, np.int64), axis=1)
    n = len(loci)
    is_index = np.zeros(n, bool)
    clump = np.full(n, -1, np.int64)
    C = chrom[loci]
    P = pos[loci]
    IC = np.empty((n, 3), np.int64)
    IP = np.empty((n, 3), np.int64)
    m = 0
    for i in range(n):
        if m:
            hit = np.flatnonzero(np.all(IC[:m] == C[i], axis=1)
                                 & np.all(np.abs(IP[:m] - P[i]) <= window, axis=1))
            if len(hit):
                clump[i] = int(hit[0])
                continue
        is_index[i] = True
        clump[i] = m
        IC[m], IP[m] = C[i], P[i]
        m += 1
    return is_index, clump


def published_overlap(tri, chrom, pos, pubs, window=MATCH_BP):
    out = []
    for a, b in combinations(sorted(int(x) for x in tri), 2):
        for q in pubs:
            ok1 = (chrom[a] == q["chr1"] and abs(pos[a] - q["pos1"]) <= window
                   and chrom[b] == q["chr2"] and abs(pos[b] - q["pos2"]) <= window)
            ok2 = (chrom[a] == q["chr2"] and abs(pos[a] - q["pos2"]) <= window
                   and chrom[b] == q["chr1"] and abs(pos[b] - q["pos1"]) <= window)
            if ok1 or ok2:
                out.append(dict(pair=[a, b], q1=q["q1"], q2=q["q2"], lod=q["lod"]))
    return out


# --------------------------------------------------------------------------- refits

def _logistic_grouped(D, n, k, iters=100):
    """Grouped-binomial logistic IRLS. D (cells, p), n trials, k successes. Returns
    (beta, se, deviance-like loglik, converged)."""
    beta = np.zeros(D.shape[1])
    ll_old = -np.inf
    conv = False
    for _ in range(iters):
        eta = D @ beta
        mu = 1 / (1 + np.exp(-eta))
        W = n * mu * (1 - mu) + 1e-12
        z = eta + (k - n * mu) / W
        A = D.T @ (W[:, None] * D)
        try:
            beta_new = np.linalg.solve(A + 1e-10 * np.eye(len(beta)), D.T @ (W * z))
        except np.linalg.LinAlgError:
            break
        beta = beta_new
        eta = np.clip(D @ beta, -40, 40)
        mu = 1 / (1 + np.exp(-eta))
        ll = float(np.sum(k * np.log(mu + 1e-300) + (n - k) * np.log(1 - mu + 1e-300)))
        if abs(ll - ll_old) < 1e-11:
            conv = True
            break
        ll_old = ll
    eta = np.clip(D @ beta, -40, 40)
    mu = 1 / (1 + np.exp(-eta))
    W = n * mu * (1 - mu)
    try:
        cov = np.linalg.inv(D.T @ (W[:, None] * D))
        se = np.sqrt(np.maximum(np.diag(cov), 0))
    except np.linalg.LinAlgError:
        se = np.full(len(beta), np.nan)
    ll = float(np.sum(np.where(k > 0, k * np.log(mu + 1e-300), 0)
                      + np.where(n - k > 0, (n - k) * np.log(1 - mu + 1e-300), 0)))
    return beta, se, ll, conv


CARRIED = ["low", "high", "reversed", "neither"]
CELL_S = np.array([[(1 if (c >> (2 - j)) & 1 else -1) for j in range(3)] for c in range(8)])


def _design(terms):
    s = CELL_S
    cols = [np.ones(8)]
    names = ["intercept"]
    for t in terms:
        cols.append(np.prod(s[:, list(t)], axis=1))
        names.append("x".join(f"m{j + 1}" for j in t))
    return np.column_stack(cols).astype(float), names


MAIN = [(0,), (1,), (2,)]
PAIRS = [(0, 1), (0, 2), (1, 2)]
THREE = [(0, 1, 2)]


def refit_triple(Xs, y, t_cont, X_cont):
    """Xs (n, 3) 0/1 markers of the grouped samples, y 0/1 group; t_cont the continuous trait of
    all non-missing samples with their markers X_cont (m, 3)."""
    cell = Xs[:, 0] * 4 + Xs[:, 1] * 2 + Xs[:, 2]
    n = np.bincount(cell, minlength=8).astype(float)
    kk = np.bincount(cell, weights=y, minlength=8).astype(float)
    table = np.stack([n - kk, kk])          # (group, cell) cell index = m1 m2 m3 bits
    fits = {}
    for name, terms in (("main", MAIN), ("pairs", MAIN + PAIRS), ("full", MAIN + PAIRS + THREE)):
        D, nm = _design(terms)
        b, se, ll, conv = _logistic_grouped(D, n, kk)
        fits[name] = dict(names=nm, beta=b, se=se, loglik=ll, converged=conv)
    out = dict(table_low=table[0].astype(int), table_high=table[1].astype(int),
               cell_order="m1 m2 m3 (0 = BY, 1 = RM), index = 4 m1 + 2 m2 + m3")
    out["lrt_three_way"] = 2 * (fits["full"]["loglik"] - fits["pairs"]["loglik"])
    out["lrt_pairs_joint"] = 2 * (fits["pairs"]["loglik"] - fits["main"]["loglik"])
    pair_lrt = {}
    for drop in PAIRS:
        terms = MAIN + [p for p in PAIRS if p != drop]
        D, _ = _design(terms)
        _, _, ll, _ = _logistic_grouped(D, n, kk)
        pair_lrt["x".join(f"m{j + 1}" for j in drop)] = 2 * (fits["pairs"]["loglik"] - ll)
    out["lrt_each_pair_given_others"] = pair_lrt
    out["coef_pairs_model"] = {nm: [float(b), float(s)] for nm, b, s in zip(
        fits["pairs"]["names"], fits["pairs"]["beta"], fits["pairs"]["se"])}
    out["coef_full_model"] = {nm: [float(b), float(s)] for nm, b, s in zip(
        fits["full"]["names"], fits["full"]["beta"], fits["full"]["se"])}
    out["converged"] = {kk2: v["converged"] for kk2, v in fits.items()}
    # main effects (2x2 marker x group G-test) and continuous main-effect t-tests
    mains = []
    for j in range(3):
        tab = np.array([[np.sum((Xs[:, j] == a) & (y == b)) for b in (0, 1)] for a in (0, 1)])
        g2, p, _, _ = stats.chi2_contingency(tab, correction=False, lambda_="log-likelihood")
        tt = stats.ttest_ind(t_cont[X_cont[:, j] == 1], t_cont[X_cont[:, j] == 0])
        mains.append(dict(g2_group=float(g2), log10_p_group=float(np.log10(max(p, 1e-300))),
                          cont_diff_rm_minus_by=float(t_cont[X_cont[:, j] == 1].mean()
                                                      - t_cont[X_cont[:, j] == 0].mean()),
                          log10_p_cont=float(np.log10(max(tt.pvalue, 1e-300)))))
    out["main_effects"] = mains
    # continuous: OLS on the full factorial in +-1 coding (all non-missing samples)
    S = 2 * X_cont.astype(float) - 1
    cols = [np.ones(len(S)), S[:, 0], S[:, 1], S[:, 2], S[:, 0] * S[:, 1], S[:, 0] * S[:, 2],
            S[:, 1] * S[:, 2], S[:, 0] * S[:, 1] * S[:, 2]]
    A = np.column_stack(cols)
    ts = (t_cont - t_cont.mean()) / t_cont.std()
    beta, res, rk, _ = np.linalg.lstsq(A, ts, rcond=None)
    resid = ts - A @ beta
    dof = len(ts) - A.shape[1]
    s2 = float(resid @ resid / dof)
    cov = s2 * np.linalg.inv(A.T @ A)
    se = np.sqrt(np.diag(cov))
    tval = beta[-1] / se[-1]
    p3 = 2 * stats.t.sf(abs(tval), dof)
    A0 = A[:, :-1]
    b0 = np.linalg.lstsq(A0, ts, rcond=None)[0]
    rss0 = float(np.sum((ts - A0 @ b0) ** 2))
    rss1 = float(resid @ resid)
    out["continuous"] = dict(n=int(len(ts)), coef_three_way_sd=float(beta[-1]),
                             se=float(se[-1]), t=float(tval),
                             log10_p=float(np.log10(max(p3, 1e-300))),
                             partial_r2_three_way=float((rss0 - rss1) / rss0),
                             r2_full_factorial=float(1 - rss1 / np.sum(ts ** 2)),
                             coef_names=["1", "m1", "m2", "m3", "m1m2", "m1m3", "m2m3", "m1m2m3"],
                             coef=[float(b) for b in beta])
    return out


def triple_exact(Xs, y):
    """Engine contrast statistic and exact p of one triple (3 columns)."""
    with quiet():
        ds = hgsse.Dataset.from_numpy(np.ascontiguousarray(Xs, dtype=np.uint8), min_maf=0.0,
                                      compact=False)
        r = hgsse.scan(ds, hgsse.Topology.window(3, 2, max_rows=10), contrast=np.asarray(y),
                       top_k=1, device="cpu", n_threads=1)
    h = r.hits
    if len(h) == 0 or r.n_testable == 0:
        return dict(g2=0.0, log10_p_exact=0.0, theta_diff=float("nan"), testable=False)
    return dict(g2=float(h.score[0]), log10_p_exact=float(h.log10_p_exact[0]),
                theta_diff=float(h.theta_diff[0]), testable=True)


def pair_contrast(Xs, y):
    with quiet():
        ds = hgsse.Dataset.from_numpy(np.ascontiguousarray(Xs, dtype=np.uint8), min_maf=0.0,
                                      compact=False)
        r = hgsse.scan(ds, hgsse.Topology.window(2, 1, max_rows=10), contrast=np.asarray(y),
                       top_k=1, device="cpu", n_threads=1)
    h = r.hits
    if len(h) == 0:
        return dict(g2=0.0, log10_p_exact=0.0)
    return dict(g2=float(h.score[0]), log10_p_exact=float(h.log10_p_exact[0]),
                theta_diff=float(h.theta_diff[0]))


# --------------------------------------------------------------------------- summaries

def scan_summary(d, chrom, pos, pubs, fam_counts):
    meta = d["meta"]
    lpb = d["lpb"]
    sig = lpb <= LOG_ALPHA
    loci = d["loci"]
    ncl = max(int(sig.sum()), min(N_CLUMP_LIST, len(loci)))
    is_index, clump = clump_triples(loci[:ncl], chrom, pos)
    cls = chrom_classes(loci, chrom)
    out = dict(meta=meta)
    out["n_sig_hits"] = int(sig.sum())
    out["n_sig_clumps"] = int(np.sum(is_index & sig[:ncl]))
    out["sig_by_chrom_class"] = {str(c): int(np.sum(sig & (cls == c))) for c in (3, 2, 1)}
    out["sig_clumps_by_chrom_class"] = {str(c): int(np.sum(is_index & sig[:ncl] & (cls[:ncl] == c)))
                                        for c in (3, 2, 1)}
    top = min(1000, len(loci))
    out["top1000_by_chrom_class"] = {str(c): int(np.sum(cls[:top] == c)) for c in (3, 2, 1)}
    tot = fam_counts["total"]
    out["family_fraction_by_chrom_class"] = {c: fam_counts[c] / tot for c in ("3", "2", "1")}
    sc = d["score"]
    out["score_at_rank"] = {str(j): float(sc[j - 1]) if len(sc) >= j else None for j in RANKS}
    out["best_log10_p_exact"] = float(np.nanmin(d["log10_p_exact"])) if len(sc) else None
    out["best_log10_p_exact_bonf"] = float(np.nanmin(lpb)) if len(sc) else None
    # tail counts by asymptotic p (monotone in score); complete only if the list reaches there
    last_lp = float(d["log10_p"][-1]) if len(sc) else 0.0
    tails = {}
    for t in TAIL_P:
        complete = (last_lp > t) or (not meta["truncated"])
        obs = int(np.sum(d["log10_p"] <= t))
        exp = meta["n_testable"] * 10 ** t
        tails[str(t)] = dict(observed=obs if complete else None, expected=exp,
                             ratio=(obs / exp) if complete else None, complete=bool(complete))
        # per chromosome class
        for c in ("3", "2", "1"):
            e_c = exp * fam_counts[c] / tot
            o_c = int(np.sum((d["log10_p"] <= t) & (cls == int(c))))
            tails[str(t)]["class" + c] = dict(observed=o_c if complete else None, expected=e_c)
    out["tails"] = tails
    # top clumps
    idx = np.flatnonzero(is_index)
    rank_of = {int(i): r + 1 for r, i in enumerate(idx)}
    show = sorted(set(idx[:N_TOP_CLUMPS_REPORT].tolist())
                  | set(np.flatnonzero(is_index & sig[:ncl])[:MAX_CLUMPS_REFIT].tolist()))
    out["n_sig_clumps_refit_cap"] = MAX_CLUMPS_REFIT
    clumps = []
    for i in show:
        rnk = rank_of[int(i)] - 1
        tri = [int(x) for x in np.sort(loci[i])]
        clumps.append(dict(rank=rnk + 1, row=int(i), loci=tri,
                           chrom=[int(chrom[x]) for x in tri], pos=[int(pos[x]) for x in tri],
                           chrom_class=int(cls[i]), score=float(sc[i]),
                           log10_p_exact=float(d["log10_p_exact"][i]),
                           log10_p_exact_bonf=float(lpb[i]), significant=bool(sig[i]),
                           theta_diff=float(d["theta_diff"][i]),
                           carried_by=CARRIED[int(d["carried_code"][i])],
                           clump_size=int(np.sum(clump == clump[i])),
                           published_pairs=published_overlap(tri, chrom, pos, pubs)))
    out["top_clumps"] = clumps
    out["n_index_in_clumped"] = int(is_index.sum())
    out["n_clumped"] = int(ncl)
    return out


THIN_MARKERS = 2000
THIN_MIN_SCORE = 18.0
THIN_G2 = {"1e-6": 23.9284, "1e-7": 28.3740, "1e-8": 32.8413}


def thinned_tail(X, y, chrom):
    """Complete tail (G2 >= 18) of the k = 3 contrast scan on 2,000 evenly spaced markers."""
    sub = h2h.thin(X.shape[1], min(THIN_MARKERS, X.shape[1]))
    ds = dataset(X[:, sub])
    topo = topology(3, ds.L)
    with quiet():
        r = hgsse.scan(ds, topo, contrast=np.asarray(y), top_k=5_000_000,
                       min_score=THIN_MIN_SCORE, device="auto", n_threads=THREADS,
                       annotate=False)
    sc = np.asarray(r.hits.score)
    cls = chrom_classes(np.asarray(r.hits.loci), chrom[sub]) if len(sc) else np.zeros(0, int)
    vm = valid_mask(X[:, sub])
    fc = family_class_counts(chrom[sub][vm])
    n = int(r.n_testable)
    out = dict(n_markers=int(len(sub)), n_testable=n, truncated=bool(r.truncated))
    for name, g in THIN_G2.items():
        p = float(stats.chi2.sf(g, 1))
        o, o3 = int(np.sum(sc >= g)), int(np.sum((sc >= g) & (cls == 3)))
        e, e3 = n * p, n * p * fc["3"] / fc["total"]
        out[name] = dict(observed=o, expected=e, ratio=o / e, observed_3chr=o3, expected_3chr=e3,
                         ratio_3chr=o3 / e3 if e3 else None,
                         observed_1chr=int(np.sum((sc >= g) & (cls == 1))),
                         observed_2chr=int(np.sum((sc >= g) & (cls == 2))))
    return out


def k2_summary(d, chrom, pos, pubs):
    lpb = d["lpb"]
    sig = lpb <= LOG_ALPHA
    loci = np.sort(d["loci"], axis=1)
    a, b = loci[:, 0], loci[:, 1]
    is_index, _ = h2h.clump_pairs(a, b, chrom, pos, CLUMP_BP)
    pairs = []
    for i in np.flatnonzero(is_index & sig):
        q = published_overlap([a[i], b[i]], chrom, pos, pubs)
        pairs.append(dict(loci=[int(a[i]), int(b[i])], chrom=[int(chrom[a[i]]), int(chrom[b[i]])],
                          pos=[int(pos[a[i]]), int(pos[b[i]])], score=float(d["score"][i]),
                          log10_p_exact_bonf=float(lpb[i]), published=bool(q)))
    return dict(meta=d["meta"], n_sig_pairs=int(sig.sum()), n_sig_clumps=len(pairs),
                sig_clumps=pairs, best_log10_p_exact_bonf=float(np.nanmin(lpb)) if len(lpb) else None)


def subpair_in_k2(tri, k2, chrom, pos):
    out = []
    for a, b in combinations(sorted(tri), 2):
        for p in k2["sig_clumps"]:
            pa, pb = p["loci"]
            if (chrom[a] == chrom[pa] and chrom[b] == chrom[pb]
                    and abs(pos[a] - pos[pa]) <= CLUMP_BP and abs(pos[b] - pos[pb]) <= CLUMP_BP):
                out.append(dict(pair=[a, b], k2_clump=p["loci"]))
    return out


# --------------------------------------------------------------------------- power

def power_check(panel_X, t, fam, chrom, designs, n_testable, rng, deltas, reps):
    """Plant t' = t_perm + delta * s into a within-family permuted standardised trait."""
    keep = ~np.isnan(t)
    ts = t.copy()
    ts[keep] = (t[keep] - t[keep].mean()) / t[keep].std()
    L = panel_X.shape[1]
    vm = valid_mask(panel_X)
    cand = np.flatnonzero(vm)
    res = {des: {} for des in designs}
    for dl in deltas:
        det = {des: 0 for des in designs}
        lps = {des: [] for des in designs}
        for _ in range(reps):
            while True:
                tri = np.sort(rng.choice(cand, 3, replace=False))
                if len(set(chrom[tri])) == 3:
                    break
            tp = permute_within(ts, fam, rng)
            s = np.prod(2 * panel_X[:, tri].astype(float) - 1, axis=1)
            tn = tp + dl * s
            for des in designs:
                sel, y, _ = make_groups(tn, des)
                e = triple_exact(panel_X[sel][:, tri], y)
                lp = e["log10_p_exact"] + np.log10(n_testable[des])
                lps[des].append(lp)
                det[des] += int(lp <= LOG_ALPHA)
        for des in designs:
            res[des][f"{dl:.2f}"] = dict(delta_sd=dl, pve=dl * dl / (1 + dl * dl),
                                         power=det[des] / reps,
                                         median_log10_p_bonf=float(np.median(lps[des])))
    _ = L
    return res


def detectable(curve, level):
    """Smallest grid delta with power >= level (linear interpolation between grid points)."""
    pts = sorted((v["delta_sd"], v["power"]) for v in curve.values())
    prev = None
    for dl, pw in pts:
        if pw >= level:
            if prev is None or prev[1] >= level:
                return dl
            (d0, p0) = prev
            return d0 + (level - p0) * (dl - d0) / (pw - p0)
        prev = (dl, pw)
    return None


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--rerun", action="store_true", help="ignore cached scans")
    args = ap.parse_args()
    quick = args.quick
    mode = "quick" if quick else "full"
    t_start = time.perf_counter()

    out = dict(milestone="M16", mode=mode, seed=args.seed, environment=h2h.environment(),
               settings=dict(traits=TRAITS if not quick else ["Ethanol"], primary=PRIMARY,
                             secondary=SECONDARY, min_maf=MIN_MAF, alpha=ALPHA, top_k=TOP_K,
                             clump_bp=CLUMP_BP, match_bp=MATCH_BP, threads=THREADS,
                             power_deltas=POWER_DELTAS, power_reps=POWER_REPS))
    log("loading development panel")
    Y = h2h.load_yeast()
    chrom_all, pos_all = Y["chrom"], Y["pos"]
    prow = [ln.rstrip("\n").split("\t") for ln in open(h2h.YEAST_PHENO)]
    dev_ids = [r[0] for r in prow[1:]]
    jf = prow[0].index("family_id")
    _, dev_fam = np.unique([r[jf] for r in prow[1:]], return_inverse=True)
    dev_fam = dev_fam.astype(np.int64)

    # trait rule
    npub = {tr: (len(v), sum(q["lod"] for q in v)) for tr, v in Y["published"].items()}
    others = sorted((tr for tr in npub if tr != "Ethanol"), key=lambda tr: (-npub[tr][0],
                                                                           -npub[tr][1], tr))
    rule_traits = ["Ethanol"] + others[:2]
    if rule_traits != TRAITS:
        raise RuntimeError(f"trait rule gives {rule_traits}, header says {TRAITS}")
    out["trait_rule"] = dict(rule="Ethanol + the two other traits with the most published pairs "
                                  "(ties: summed LOD)",
                             published_pairs={tr: npub[tr][0] for tr in TRAITS},
                             next=[(tr, npub[tr][0]) for tr in others[2:5]])
    traits = TRAITS if not quick else ["Ethanol"]

    # full panel
    log("reconstructing the full panel with R")
    full = None
    try:
        frec, full = load_full_panel(Y, dev_ids, dev_fam)
        out["full_panel"] = frec
        if not frec["usable"]:
            full = None
    except Exception as e:  # pragma: no cover - reported, not hidden
        out["full_panel"] = dict(usable=False, error=repr(e))
        full = None
    log(f"full panel usable: {out['full_panel'].get('usable')}")

    if quick:
        idx = h2h.thin(h2h.YEAST_SHAPE[1], 2000)
    else:
        idx = np.arange(h2h.YEAST_SHAPE[1])
    chrom, pos = chrom_all[idx], pos_all[idx]
    Xdev = Y["X"][:, idx]
    n_perm_primary = 1 if quick else 3
    n_perm_secondary = 1
    out["panel"] = dict(n_markers=int(len(idx)), marker_rule="all 28,220" if not quick
                        else "2,000 evenly spaced", n_segregants=int(Xdev.shape[0]))
    rng_master = np.random.default_rng(args.seed)
    perm_seeds = {tr: [int(s) for s in rng_master.integers(0, 2**31, 8)] for tr in TRAITS}

    out["traits"] = {}
    timing_rows = []
    gate_fail_time = False
    for tr in traits:
        log(f"=== trait {tr}")
        t = Y["traits"][tr]
        pubs = [dict(q, q1=q["q1"], q2=q["q2"]) for q in Y["published"][tr]]
        # map published marker indices into the scanned index space (positions are used
        # for matching, so this is only needed for exact refits)
        rec = dict(n_published=len(pubs), designs={})
        for des in (PRIMARY, SECONDARY):
            sel, y, thr = make_groups(t, des)
            Xs = Xdev[sel]
            vm = valid_mask(Xs)
            fam_counts = family_class_counts(chrom[vm])
            drec = dict(n_samples=int(sel.sum()), n_high=int(y.sum()), thresholds=thr,
                        n_valid_markers=int(vm.sum()), family_triples_by_chrom_class=fam_counts)
            n_perm = n_perm_primary if des == PRIMARY else n_perm_secondary
            perms = []
            for i in range(n_perm):
                tag = f"{tr}_{des}_perm{i}"
                log(f"scan {tag}")
                tp = permute_within(t, dev_fam, np.random.default_rng(perm_seeds[tr][i + (4 if des == SECONDARY else 0)]))
                sp, yp, _ = make_groups(tp, des)
                d = run_scan(tag, Xdev[sp], yp, 3, mode=mode, force=args.rerun)
                timing_rows.append(d["meta"])
                if d["meta"]["wall_seconds"] > MAX_SCAN_SECONDS:
                    gate_fail_time = True
                perms.append(scan_summary(d, chrom, pos, pubs, fam_counts))
                perms[-1]["thinned_tail"] = thinned_tail(Xdev[sp], yp, chrom)
            tag = f"{tr}_{des}_real"
            log(f"scan {tag}")
            d = run_scan(tag, Xs, y, 3, mode=mode, force=args.rerun)
            timing_rows.append(d["meta"])
            real = scan_summary(d, chrom, pos, pubs, fam_counts)
            real["thinned_tail"] = thinned_tail(Xs, y, chrom)
            # k = 2 comparison
            d2 = run_scan(f"{tr}_{des}_k2", Xs, y, 2, mode=mode, top_k=50_000, force=args.rerun)
            k2 = k2_summary(d2, chrom, pos, pubs)
            # inflation of top statistics vs permutations
            infl = {}
            for j in RANKS:
                rv = real["score_at_rank"][str(j)]
                nv = [p["score_at_rank"][str(j)] for p in perms if p["score_at_rank"][str(j)]]
                infl[str(j)] = dict(real=rv, null_mean=float(np.mean(nv)) if nv else None,
                                    null_max=float(np.max(nv)) if nv else None,
                                    ratio=(rv / np.mean(nv)) if (rv and nv) else None)
            # refits of the lead triples
            tcont_all = t
            keepc = ~np.isnan(tcont_all)
            for c in real["top_clumps"]:
                tri = c["loci"]
                c["refit"] = refit_triple(Xs[:, tri], y, tcont_all[keepc], Xdev[keepc][:, tri])
                c["subpairs"] = []
                for a, b in combinations(tri, 2):
                    pc = pair_contrast(Xs[:, [a, b]], y)
                    pc["pair"] = [a, b]
                    c["subpairs"].append(pc)
                c["subpair_is_sig_k2_clump"] = subpair_in_k2(tri, k2, chrom, pos)
                c["g2_refit_minus_engine"] = c["refit"]["lrt_three_way"] - c["score"]
                c["published_additive_qtl_near"] = sorted({
                    int(x) for q in Y["published"][tr] for x in (q["q1"], q["q2"])
                    if any(chrom_all[x] == chrom[m] and abs(pos_all[x] - pos[m]) <= MATCH_BP
                           for m in tri)})
            drec.update(real=real, permutations=perms, inflation=infl, k2=k2)
            rec["designs"][des] = drec
        out["traits"][tr] = rec

    # ------------------------------------------------------------------ null summary / G2
    prim_perms = [p for tr in traits for p in out["traits"][tr]["designs"][PRIMARY]["permutations"]]
    n_with_hit = sum(1 for p in prim_perms if p["n_sig_hits"] > 0)
    ratios = [p["tails"]["-10.0"]["ratio"] for p in prim_perms if p["tails"]["-10.0"]["ratio"]
              is not None]
    pooled_obs = sum(p["tails"]["-10.0"]["observed"] or 0 for p in prim_perms)
    pooled_exp = sum(p["tails"]["-10.0"]["expected"] for p in prim_perms)
    pooled_ratio = pooled_obs / pooled_exp if pooled_exp >= 20 else None
    out["null_summary"] = dict(n_permutation_scans=len(prim_perms),
                               n_with_any_significant_hit=n_with_hit,
                               total_sig_hits=sum(p["n_sig_hits"] for p in prim_perms),
                               mean_tail_ratio_1e10=float(np.mean(ratios)) if ratios else None,
                               tail_ratios_1e10=ratios, pooled_observed_1e10=pooled_obs,
                               pooled_expected_1e10=pooled_exp,
                               pooled_tail_ratio_1e10=pooled_ratio)
    thin_pool = {}
    for name in THIN_G2:
        o = sum(p["thinned_tail"][name]["observed"] for p in prim_perms)
        e = sum(p["thinned_tail"][name]["expected"] for p in prim_perms)
        o3 = sum(p["thinned_tail"][name]["observed_3chr"] for p in prim_perms)
        e3 = sum(p["thinned_tail"][name]["expected_3chr"] for p in prim_perms)
        thin_pool[name] = dict(observed=o, expected=e, ratio=o / e if e else None,
                               observed_3chr=o3, expected_3chr=e3,
                               ratio_3chr=o3 / e3 if e3 else None)
    out["null_summary"]["thinned_pooled"] = thin_pool
    # ------------------------------------------------------------------ timing / G1
    rates = [m["rate_per_s"] for m in timing_rows if m["k"] == 3]
    walls = [m["wall_seconds"] for m in timing_rows if m["k"] == 3]
    out["timing"] = dict(rows=[{k: m[k] for k in ("tag", "M", "L_valid", "n_candidates",
                                                  "wall_seconds", "engine_seconds",
                                                  "annotate_seconds", "rate_per_s", "device",
                                                  "device_reason", "load_before", "load_after",
                                                  "truncated", "last_hit_significant",
                                                  "n_sig", "n_exact_nan")}
                               for m in timing_rows],
                         median_rate_k3=float(np.median(rates)) if rates else None,
                         median_wall_k3=float(np.median(walls)) if walls else None,
                         max_wall_k3=float(np.max(walls)) if walls else None)
    # ------------------------------------------------------------------ power
    log("power check")
    rngp = np.random.default_rng(args.seed + 1)
    deltas = POWER_DELTAS if not quick else (0.18, 0.26, 0.35)
    reps = POWER_REPS if not quick else 8
    power = {}
    for tr in traits:
        nt = {des: out["traits"][tr]["designs"][des]["real"]["meta"]["n_testable"]
              for des in (PRIMARY, SECONDARY)}
        pw = dict(n_testable=nt)
        pw["dev"] = power_check(Xdev, Y["traits"][tr], dev_fam, chrom, (PRIMARY, SECONDARY), nt,
                                rngp, deltas, reps)
        if full is not None:
            Gf = full["G"][:, idx]
            pw["full"] = power_check(Gf, full["traits"][tr], full["tetrad"], chrom,
                                     (PRIMARY, SECONDARY), nt, rngp, deltas, reps)
        pw["detectable"] = {panel: {des: dict(power50=detectable(pw[panel][des], 0.5),
                                              power80=detectable(pw[panel][des], 0.8))
                                    for des in (PRIMARY, SECONDARY)}
                            for panel in ("dev", "full") if panel in pw}
        power[tr] = pw
    out["power"] = power
    # full-pipeline plant check (one scan): Ethanol, primary, delta at ~80 % power (grid point)
    tr0 = traits[0]
    curve = power[tr0]["dev"][PRIMARY]
    dl80 = next((v["delta_sd"] for v in sorted(curve.values(), key=lambda v: v["delta_sd"])
                 if v["power"] >= 0.8), max(deltas))
    rngq = np.random.default_rng(args.seed + 2)
    t0 = Y["traits"][tr0]
    keep = ~np.isnan(t0)
    ts = t0.copy()
    ts[keep] = (t0[keep] - t0[keep].mean()) / t0[keep].std()
    vm = np.flatnonzero(valid_mask(Xdev))
    while True:
        tri = np.sort(rngq.choice(vm, 3, replace=False))
        if len(set(chrom[tri])) == 3:
            break
    tp = permute_within(ts, dev_fam, rngq)
    tn = tp + dl80 * np.prod(2 * Xdev[:, tri].astype(float) - 1, axis=1)
    sp, yp, _ = make_groups(tn, PRIMARY)
    log(f"scan plant check {tr0} delta {dl80}")
    d = run_scan(f"{tr0}_{PRIMARY}_plant_d{dl80:.2f}", Xdev[sp], yp, 3, mode=mode, force=args.rerun)
    fam_counts = family_class_counts(chrom[valid_mask(Xdev[sp])])
    ps = scan_summary(d, chrom, pos, [], fam_counts)
    hit_rows = np.flatnonzero(np.all(np.sort(d["loci"], axis=1) == tri, axis=1))
    planted_clump = None
    for c in ps["top_clumps"]:
        if c["chrom"] == [int(x) for x in chrom[tri]] and all(
                abs(p - q) <= CLUMP_BP for p, q in zip(c["pos"], pos[tri])):
            planted_clump = c["rank"]
            break
    out["plant_check"] = dict(trait=tr0, design=PRIMARY, delta_sd=dl80,
                              pve=dl80 ** 2 / (1 + dl80 ** 2), loci=[int(x) for x in tri],
                              chrom=[int(x) for x in chrom[tri]],
                              planted_row=int(hit_rows[0]) if len(hit_rows) else None,
                              planted_log10_p_exact_bonf=float(d["lpb"][hit_rows[0]])
                              if len(hit_rows) else None,
                              planted_significant=bool(len(hit_rows) and d["lpb"][hit_rows[0]]
                                                       <= LOG_ALPHA),
                              planted_clump_rank=planted_clump, n_sig_clumps=ps["n_sig_clumps"],
                              other_sig_clumps=ps["n_sig_clumps"] - (1 if planted_clump and
                                                                     planted_clump <= ps["n_sig_clumps"] else 0),
                              meta=d["meta"])

    # ------------------------------------------------------------------ replication
    log("replication")
    repl = dict(available=full is not None)
    if full is not None:
        Gf = full["G"][:, idx]
        rr = full["rep_rows"]
        def candidates(des, with_sig):
            cands = []
            for tr in traits:
                real = out["traits"][tr]["designs"][des]["real"]
                sigc = [c for c in real["top_clumps"] if c["significant"]] if with_sig else []
                top = sorted(real["top_clumps"], key=lambda c: c["rank"])[:N_REPL_TOP]
                seen = set()
                for c in sigc + top:
                    key = tuple(c["loci"])
                    if key in seen:
                        continue
                    seen.add(key)
                    cands.append((tr, c))
            return cands

        def replicate(des, cands):
            n_c = len(cands)
            rows = []
            for tr, c in cands:
                tfull = full["traits"][tr]
                trep = tfull[rr]
                sel, y, _ = make_groups(trep, des)
                Xr = Gf[rr][sel][:, c["loci"]]
                e = triple_exact(Xr, y)
                keepr = ~np.isnan(trep)
                cont = refit_triple(Xr, y, trep[keepr], Gf[rr][keepr][:, c["loci"]])["continuous"]
                selA, yA, _ = make_groups(tfull, des)
                eA = triple_exact(Gf[selA][:, c["loci"]], yA)
                same = bool(np.sign(e["theta_diff"]) == np.sign(c["theta_diff"])) \
                    if e["testable"] else False
                rows.append(dict(trait=tr, design=des, loci=c["loci"], chrom=c["chrom"],
                                 pos=c["pos"], discovery_rank=c["rank"],
                                 discovery_significant=c["significant"],
                                 discovery_log10_p_exact=c["log10_p_exact"],
                                 discovery_theta_diff=c["theta_diff"],
                                 rep_n=int(sel.sum()), rep_g2=e["g2"],
                                 rep_log10_p_exact=e["log10_p_exact"],
                                 rep_theta_diff=e["theta_diff"], same_sign=same,
                                 rep_log10_p_bonf=min(0.0, e["log10_p_exact"] + np.log10(n_c)),
                                 replicated=bool(same and e["log10_p_exact"] + np.log10(n_c)
                                                 <= LOG_ALPHA),
                                 rep_continuous_log10_p=cont["log10_p"],
                                 rep_continuous_coef=cont["coef_three_way_sd"],
                                 full_panel_log10_p_exact=eA["log10_p_exact"]))
            return dict(n_candidates=n_c, rows=rows,
                        n_replicated=sum(r["replicated"] for r in rows),
                        n_same_sign=sum(r["same_sign"] for r in rows),
                        n_rep_nominal=sum(r["rep_log10_p_exact"] <= LOG_ALPHA for r in rows))

        repl.update(replicate(PRIMARY, candidates(PRIMARY, True)))
        sec = replicate(SECONDARY, candidates(SECONDARY, False))
        sec["note"] = ("post hoc (not pre-specified): the top 10 clumps per trait of the "
                       "secondary (median) design, tested in the held-out half with the median "
                       "split formed inside that half")
        repl["secondary"] = sec
        # post hoc: does the genome-wide tail (2,000 evenly spaced markers) of the real
        # grouping replicate in the held-out half? Real vs one within-tetrad permutation.
        tails = {}
        rng_t = np.random.default_rng(args.seed + 3)
        for tr in traits:
            trep = full["traits"][tr][rr]
            fam_r = full["tetrad"][rr]
            for des in (PRIMARY, SECONDARY):
                sel, y, _ = make_groups(trep, des)
                tp = permute_within(trep, fam_r, rng_t)
                sp, yp, _ = make_groups(tp, des)
                tails[f"{tr}_{des}"] = dict(real=thinned_tail(Gf[rr][sel], y, chrom),
                                            perm=thinned_tail(Gf[rr][sp], yp, chrom))
        repl["held_out_thinned_tails"] = tails
        # positive control: published Ethanol pair at k = 2 (median and tertile) in the half
        pc = {}
        q = max(Y["published"]["Ethanol"], key=lambda q: q["lod"])
        for des in (PRIMARY, SECONDARY):
            trep = full["traits"]["Ethanol"][rr]
            sel, y, _ = make_groups(trep, des)
            Xr = full["G"][rr][sel][:, [q["q1"], q["q2"]]]
            pc[des] = pair_contrast(Xr, y)
            pc[des]["n"] = int(sel.sum())
        repl["positive_control_pair"] = dict(q1=q["q1"], q2=q["q2"], lod=q["lod"],
                                             chr1=q["chr1"], pos1=q["pos1"], chr2=q["chr2"],
                                             pos2=q["pos2"], results=pc)
    out["replication"] = repl

    # ------------------------------------------------------------------ gates
    g1 = (not gate_fail_time) and (out["timing"]["max_wall_k3"] or 0) <= MAX_SCAN_SECONDS
    mr = out["null_summary"]["pooled_tail_ratio_1e10"]
    g2 = (n_with_hit <= 1) and (mr is None or 0.5 <= mr <= 2.0)
    cands_g3 = []
    for tr in traits:
        for c in out["traits"][tr]["designs"][PRIMARY]["real"]["top_clumps"]:
            if not c["significant"]:
                continue
            cont = c["refit"]["continuous"]
            cont_ok = cont["log10_p"] < np.log10(0.05) and np.sign(cont["coef_three_way_sd"]) \
                == np.sign(c["refit"]["coef_full_model"]["m1xm2xm3"][0])
            rep = next((r for r in repl.get("rows", []) if r["trait"] == tr
                        and r["loci"] == c["loci"]), None)
            cands_g3.append(dict(trait=tr, loci=c["loci"], continuous_ok=bool(cont_ok),
                                 replicated=bool(rep and rep["replicated"]),
                                 candidate=bool(cont_ok and rep and rep["replicated"])))
    out["gates"] = dict(G1_feasible=bool(g1), G2_calibrated=bool(g2),
                        G2_detail=dict(n_perm_scans_with_hit=n_with_hit, mean_tail_ratio=mr),
                        G3_candidates=cands_g3,
                        n_candidates_established=sum(c["candidate"] for c in cands_g3))
    # projected cost of all 20 traits
    mw = out["timing"]["median_wall_k3"]
    out["projection"] = dict(
        per_trait_scan_s=mw,
        all20_real_only_h=(20 * mw / 3600) if mw else None,
        all20_with_3_perms_h=(20 * 4 * mw / 3600) if mw else None,
        note="median wall time of the k = 3 scans of this run (primary and secondary designs, "
             "real and permuted) on the shared RTX 4070; quick mode uses 2,000 markers")
    out["total_seconds"] = round(time.perf_counter() - t_start, 1)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stem = "yeast_k3" + (".quick" if quick else "")
    with open(os.path.join(RESULTS_DIR, stem + ".json"), "w") as f:
        json.dump(h2h.jclean(out), f, indent=1)
    with open(os.path.join(RESULTS_DIR, stem + ".md"), "w") as f:
        f.write(render_md(out))
    log(f"done in {out['total_seconds']} s")


# --------------------------------------------------------------------------- report

def _f(v, nd=2):
    if v is None:
        return "–"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    v = float(v)
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e6):
        return f"{v:.{nd}e}"
    return f"{v:.{nd}f}"


CHR = "I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI".split()


def _tri(c):
    return " × ".join(f"chr{CHR[ch - 1]}:{p:,}" for ch, p in zip(c["chrom"], c["pos"]))


def render_md(o):
    L = []
    w = L.append
    q = o["mode"] == "quick"
    w(f"# M16 — exhaustive three-way search on the yeast BY×RM cross (pilot){' — QUICK' if q else ''}\n")
    w("Generated by `validation/yeast_k3.py`; protocol and gates are in the script header "
      "(fixed before the real-trait scans). Statistic: `contrast=` with trait groups = the "
      "SNP×SNP×SNP×trait term (three-way term of the markers differs between high and low "
      "segregants, all lower-order terms free per group); exact conditional p; exact-Bonferroni "
      "over `n_testable`, α = 0.05.\n")
    P = o["panel"]
    w(f"**Panel.** Discovery: {P['n_segregants']:,} development segregants × "
      f"{P['n_markers']:,} markers ({P['marker_rule']}). Traits: "
      f"{', '.join(o['traits'])} (rule: {o['trait_rule']['rule']}; published pairs "
      f"{o['trait_rule']['published_pairs']}). Primary grouping `{o['settings']['primary']}` "
      f"(top vs bottom third), secondary `{o['settings']['secondary']}`.\n")
    # gates
    g = o["gates"]
    w("## Gates\n")
    w(f"- G1 feasibility (full scan ≤ 2 h per trait): **{'pass' if g['G1_feasible'] else 'FAIL'}**")
    w(f"- G2 calibration (≤ 1 of the permutation scans with a significant hit; tail ratio at "
      f"p ≤ 1e-10 in [0.5, 2]): **{'pass' if g['G2_calibrated'] else 'FAIL'}** "
      f"({g['G2_detail']['n_perm_scans_with_hit']} scans with a hit; pooled tail ratio "
      f"{_f(g['G2_detail']['mean_tail_ratio'])})")
    w(f"- G3 candidate three-way interactions (significant, continuous check, replicated): "
      f"**{g['n_candidates_established']}** of {len(g['G3_candidates'])} significant clumps\n")
    # timing
    T = o["timing"]
    w("## Scan rate and cost\n")
    w("| scan | M | markers | triples / pairs | wall s | engine s | annotate s | rate /s | device | load1 before→after | GPU util before | truncated |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in T["rows"]:
        gpu = (r["load_before"] or {}).get("gpu") or {}
        w(f"| {r['tag']} | {r['M']:,} | {r['L_valid']:,} | {r['n_candidates']:.3e} | "
          f"{r['wall_seconds']:.1f} | {r['engine_seconds']:.1f} | {r['annotate_seconds']:.1f} | "
          f"{r['rate_per_s']:.3g} | {r['device']} | {r['load_before']['load1']}→"
          f"{r['load_after']['load1']} | {gpu.get('util_pct', '–')} % | "
          f"{_f(r['truncated'])}{' (last retained significant!)' if r['last_hit_significant'] else ''} |")
    pr = o["projection"]
    w(f"\nMedian k = 3 rate {_f(T['median_rate_k3'], 3)} triples/s; median wall "
      f"{_f(T['median_wall_k3'], 0)} s per scan (max {_f(T['max_wall_k3'], 0)} s). "
      f"Device under `device=\"auto\"`: {T['rows'][0]['device']} ({T['rows'][0]['device_reason']}). "
      f"Projected for all 20 traits on this panel: {_f(pr['all20_real_only_h'], 1)} h (real "
      f"scans only), {_f(pr['all20_with_3_perms_h'], 1)} h with 3 permutations each.\n")
    # per trait
    w("## Results per trait\n")
    for tr, rec in o["traits"].items():
        w(f"### {tr} ({rec['n_published']} published pairs)\n")
        for des, d in rec["designs"].items():
            R = d["real"]
            w(f"**{des}** — {d['n_samples']:,} segregants ({d['n_high']:,} high), "
              f"{d['n_valid_markers']:,} markers, n_testable {R['meta']['n_testable']:.4e}; "
              f"family by chromosome class (3 / 2 / 1 chromosomes): "
              f"{_f(R['family_fraction_by_chrom_class']['3'], 3)} / "
              f"{_f(R['family_fraction_by_chrom_class']['2'], 3)} / "
              f"{_f(R['family_fraction_by_chrom_class']['1'], 3)}.\n")
            w("| scan | sig hits | sig clumps | sig by class 3/2/1 | best log10 p_exact×n | top-1000 class 3/2/1 | tail obs/exp p≤1e-9 | p≤1e-10 | p≤1e-11 |")
            w("|---|---|---|---|---|---|---|---|---|")
            for name, S in [("real", R)] + [(f"perm{i}", p) for i, p in enumerate(d["permutations"])]:
                tl = S["tails"]
                w(f"| {name} | {S['n_sig_hits']:,} | {S['n_sig_clumps']} | "
                  f"{S['sig_by_chrom_class']['3']}/{S['sig_by_chrom_class']['2']}/{S['sig_by_chrom_class']['1']} | "
                  f"{_f(S['best_log10_p_exact_bonf'])} | "
                  f"{S['top1000_by_chrom_class']['3']}/{S['top1000_by_chrom_class']['2']}/{S['top1000_by_chrom_class']['1']} | "
                  + " | ".join(f"{_f(tl[t]['observed'])}/{_f(tl[t]['expected'], 1)}" for t in ("-9.0", "-10.0", "-11.0")) + " |")
            w("")
            w("Supplementary complete tail on 2,000 evenly spaced markers (obs/exp; "
              "three-chromosome triples in brackets): " + "; ".join(
                  f"{name}: " + ", ".join(
                      f"{nm2} {S['thinned_tail'][name]['observed']}/{_f(S['thinned_tail'][name]['expected'], 1)} "
                      f"[{S['thinned_tail'][name]['observed_3chr']}/{_f(S['thinned_tail'][name]['expected_3chr'], 1)}]"
                      for nm2, S in [("real", R)] + [(f"perm{i}", p) for i, p in enumerate(d["permutations"])])
                  for name in THIN_G2) + "\n")
            w("Top statistic (g2_contrast) at rank j, real vs permutations: " + "; ".join(
                f"j={j}: {_f(v['real'], 1)} vs {_f(v['null_mean'], 1)} (max {_f(v['null_max'], 1)})"
                for j, v in d["inflation"].items()) + "\n")
            k2 = d["k2"]
            w(f"k = 2 scan (same grouping, all pairs): {k2['n_sig_pairs']:,} significant pairs in "
              f"{k2['n_sig_clumps']} clumps (" + ", ".join(
                  f"chr{CHR[p['chrom'][0] - 1]}:{p['pos'][0]:,}×chr{CHR[p['chrom'][1] - 1]}:{p['pos'][1]:,}"
                  f"{' (published)' if p['published'] else ''} {_f(p['log10_p_exact_bonf'], 1)}"
                  for p in k2["sig_clumps"][:8]) + ").\n")
            w("Lead triples (significant clumps, else the top 5):\n")
            w("| # | triple | class | log10 p_exact | ×n_testable | sig | θ_diff | carried by | clump size | LRT refit − engine | pairs LRT (m1m2, m1m3, m2m3) | cont. 3-way coef (SD) | cont. log10 p | sub-pair sig at k=2 | published pair / additive QTL |")
            w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            for c in R["top_clumps"]:
                rf = c["refit"]
                pl = rf["lrt_each_pair_given_others"]
                w(f"| {c['rank']} | {_tri(c)} | {c['chrom_class']} | {_f(c['log10_p_exact'])} | "
                  f"{_f(c['log10_p_exact_bonf'])} | {_f(c['significant'])} | {_f(c['theta_diff'])} | "
                  f"{c['carried_by']} | {c['clump_size']} | {_f(c['g2_refit_minus_engine'], 2)} | "
                  f"{', '.join(_f(v, 1) for v in pl.values())} | "
                  f"{_f(rf['continuous']['coef_three_way_sd'], 3)} | {_f(rf['continuous']['log10_p'])} | "
                  f"{len(c['subpair_is_sig_k2_clump'])} | {len(c['published_pairs'])} / "
                  f"{len(c['published_additive_qtl_near'])} |")
            w("")
            for c in R["top_clumps"][:3 if not any(x["significant"] for x in R["top_clumps"]) else 99]:
                if not (c["significant"] or c["rank"] == 1):
                    continue
                rf = c["refit"]
                w(f"Table of lead triple #{c['rank']} ({_tri(c)}), cells m1m2m3 = 000…111 "
                  f"(0 = BY, 1 = RM): low {[int(x) for x in rf['table_low']]}, high "
                  f"{[int(x) for x in rf['table_high']]}. "
                  f"Main effects (group G², log10 p): " + ", ".join(
                      f"m{j + 1} {_f(m['g2_group'], 1)} ({_f(m['log10_p_group'], 1)})"
                      for j, m in enumerate(rf["main_effects"])) + ". Logistic coefficients with "
                  "pairs (±1 coding): " + ", ".join(
                      f"{k} {_f(v[0], 3)}" for k, v in rf["coef_pairs_model"].items()) + ".\n")
    # null summary
    N = o["null_summary"]
    w("## Null (within-tetrad permutations, primary design)\n")
    w(f"{N['n_permutation_scans']} permutation scans; {N['n_with_any_significant_hit']} with any "
      f"exact-Bonferroni hit ({N['total_sig_hits']} hits in total); tail ratio at p ≤ 1e-10 per "
      f"scan: {', '.join(_f(r) for r in N['tail_ratios_1e10'])} (pooled "
      f"{N['pooled_observed_1e10']:,} / {_f(N['pooled_expected_1e10'], 1)} = "
      f"{_f(N['pooled_tail_ratio_1e10'])}).\n")
    w("Supplementary (post hoc) complete tail on 2,000 evenly spaced markers, pooled over the "
      "permutation scans: " + "; ".join(
          f"p ≤ {name}: {v['observed']:,} / {_f(v['expected'], 1)} = {_f(v['ratio'])} "
          f"(three chromosomes {v['observed_3chr']:,} / {_f(v['expected_3chr'], 1)} = "
          f"{_f(v['ratio_3chr'])})" for name, v in N["thinned_pooled"].items()) + ".\n")
    # power
    w("## Planted pure three-way effect: power\n")
    w("t' = t_perm + δ·s, s = product of the three ±1 markers (three chromosomes), trait "
      "standardised and permuted within tetrads; PVE = δ²/(1+δ²). Detected = exact p × "
      "n_testable of the real scan ≤ 0.05.\n")
    for tr, pw in o["power"].items():
        for panel in ("dev", "full"):
            if panel not in pw:
                continue
            w(f"**{tr}, {panel} panel** (power per δ, {'primary' } {PRIMARY} / {SECONDARY}):\n")
            w("| δ (SD) | PVE | " + " | ".join(f"{des} power | {des} median log10 p×n"
                                             for des in pw[panel]) + " |")
            w("|---|---|" + "---|---|" * len(pw[panel]))
            keys = list(next(iter(pw[panel].values())).keys())
            for kk in keys:
                v0 = next(iter(pw[panel].values()))[kk]
                w(f"| {kk} | {_f(100 * v0['pve'], 1)} % | " + " | ".join(
                    f"{_f(pw[panel][des][kk]['power'])} | {_f(pw[panel][des][kk]['median_log10_p_bonf'], 1)}"
                    for des in pw[panel]) + " |")
            dd = pw["detectable"][panel]
            w("\nδ at 50 % / 80 % power: " + "; ".join(
                f"{des} {_f(v['power50'], 3)} / {_f(v['power80'], 3)}" for des, v in dd.items()) + "\n")
    pc = o["plant_check"]
    w(f"**Full-pipeline plant check** ({pc['trait']}, {pc['design']}, δ = {pc['delta_sd']}, PVE "
      f"{_f(100 * pc['pve'], 1)} %, triple {pc['chrom']}): planted triple significant "
      f"{_f(pc['planted_significant'])} (log10 p×n {_f(pc['planted_log10_p_exact_bonf'])}), clump "
      f"rank {pc['planted_clump_rank']}, other significant clumps {pc['other_sig_clumps']}.\n")
    # replication
    R = o["replication"]
    w("## Replication in the held-out half\n")
    if not R["available"]:
        w("Full panel not usable; no replication.\n")
    else:
        w(f"{R['n_candidates']} pre-specified candidates (all significant clumps + top "
          f"{N_REPL_TOP} per trait, primary design); replicated (same sign, p × "
          f"{R['n_candidates']} ≤ 0.05): **{R['n_replicated']}**; same sign "
          f"{R['n_same_sign']}; nominal p ≤ 0.05: {R['n_rep_nominal']}.\n")
        w("| trait | triple | disc. rank | disc. sig | disc. log10 p | rep n | rep log10 p | same sign | rep cont. log10 p | full panel (incl. discovery) log10 p |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for r in R["rows"]:
            w(f"| {r['trait']} | {_tri(r)} | {r['discovery_rank']} | {_f(r['discovery_significant'])} | "
              f"{_f(r['discovery_log10_p_exact'])} | {r['rep_n']:,} | {_f(r['rep_log10_p_exact'])} | "
              f"{_f(r['same_sign'])} | {_f(r['rep_continuous_log10_p'])} | {_f(r['full_panel_log10_p_exact'])} |")
        S2 = R.get("secondary")
        if S2:
            w(f"\n**Secondary design, post hoc** ({S2['note']}): {S2['n_candidates']} candidates; "
              f"replicated (same sign, p × {S2['n_candidates']} ≤ 0.05): **{S2['n_replicated']}**; "
              f"same sign {S2['n_same_sign']}; nominal p ≤ 0.05: {S2['n_rep_nominal']}.\n")
            w("| trait | triple | disc. rank | disc. log10 p | rep n | rep log10 p | same sign | rep cont. log10 p |")
            w("|---|---|---|---|---|---|---|---|")
            for r in S2["rows"]:
                w(f"| {r['trait']} | {_tri(r)} | {r['discovery_rank']} | {_f(r['discovery_log10_p_exact'])} | "
                  f"{r['rep_n']:,} | {_f(r['rep_log10_p_exact'])} | {_f(r['same_sign'])} | "
                  f"{_f(r['rep_continuous_log10_p'])} |")
        HT = R.get("held_out_thinned_tails")
        if HT:
            w("\n**Genome-wide tail in the held-out half (post hoc)**: complete k = 3 contrast tail "
              "on the 2,000 evenly spaced markers, real grouping vs one within-tetrad permutation "
              "(observed / expected; three-chromosome triples in brackets):\n")
            w("| trait, design | real p≤1e-6 | real p≤1e-7 | real p≤1e-8 | perm p≤1e-6 | perm p≤1e-7 | perm p≤1e-8 |")
            w("|---|---|---|---|---|---|---|")
            for key, v in HT.items():
                cells = []
                for part in ("real", "perm"):
                    for name in THIN_G2:
                        x = v[part][name]
                        cells.append(f"{x['observed']}/{_f(x['expected'], 0)} "
                                     f"[{x['observed_3chr']}/{_f(x['expected_3chr'], 0)}]")
                w(f"| {key} | " + " | ".join(cells) + " |")
        pc = R["positive_control_pair"]
        w(f"\nPositive control, published Ethanol pair (LOD {pc['lod']:.1f}) at k = 2 in the "
          f"held-out half: " + "; ".join(f"{des}: n {v['n']:,}, G² {_f(v['g2'], 1)}, log10 p "
                                         f"{_f(v['log10_p_exact'], 1)}"
                                         for des, v in pc["results"].items()) + ".\n")
    F = o.get("full_panel", {})
    w("## Full panel reconstruction\n")
    if F.get("usable") is None and "error" in F:
        w(f"Failed: {F['error']}\n")
    else:
        w(f"Usable: {_f(F.get('usable'))}. Shape {F.get('shape')}; genotype codes "
          f"{F.get('geno_codes')}; checks {json.dumps(F.get('checks', {}).get('dev_traits_identical'))} "
          f"(traits), " + ", ".join(f"{k}: {_f(v)}" for k, v in F.get("checks", {}).items()
                                    if isinstance(v, bool)) +
          f". Tetrads {F.get('tetrads')}; replication half {F.get('n_replication')} segregants.\n")
    w(f"Total run time {o['total_seconds']:,} s.\n")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
