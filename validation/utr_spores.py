#!/usr/bin/env python
"""Random 5' UTR library (Sample et al. 2019) k = 3 / k = 4 contrast scans, with a
positive control (upstream ATG), plus a cheap secondary arm on yeast BY x RM spores
(cross-chromosome genotype combinations depleted among surviving segregants).

Run from the repository root:

    .venv/bin/python validation/utr_spores.py --quick   # -> results/utr_spores_quick.{json,md}
    .venv/bin/python validation/utr_spores.py           # -> results/utr_spores.{json,md}
    .venv/bin/python validation/utr_spores.py --md-only [--quick]
    .venv/bin/python validation/utr_spores.py --compare-g5 A.json B.json --target T.json

PROTOCOL (written before any result of this script was read; see "Disclosure" at the end)
========================================================================================

ARM 1 (primary): random 5' UTR library, Sample et al. 2019, GEO GSM3130435 / GSM3130436.

Data layout (inspected before the protocol was fixed; the report repeats it):
  * egfp_unmod_1 (GSM3130435): 326,033 rows; columns: row id, ``utr`` (50 random nt,
    A/C/G/T only, no duplicates), ``0``..``13`` (14 polysome fractions, normalised read
    shares, not counts), ``total_reads`` (raw reads, 5..12,126), ``total``, ``r0``..``r13``
    (per-construct fraction distribution, rows sum to 1), ``rl`` (mean ribosome load).
  * egfp_unmod_2 (GSM3130436): 351,575 rows; ``utr`` is 59 nt = the 50 random nt followed
    by the fixed ``ATGGGCGAA`` (the reporter start codon); ``00``..``011`` (12 fractions,
    raw read COUNTS), ``total`` (raw reads, 2..2,802), ``r_00``..``r_011``, ``rl``.
  * 323,231 of library 1's 326,033 random 50-mers also occur in library 2: the two files
    are the SAME plasmid library measured twice (a technical replicate), not independent
    constructs. Therefore (as the brief requires) the independent replicate is a random
    half of the constructs: library 1 is split 50/50 at random (seeded) into DISCOVERY (A)
    and REPLICATE (B). Library 2 is used only descriptively (rl correlation with library 1
    on shared constructs, and the sign / p of the final hits in library 2's measurement of
    the B constructs, labelled "technical, not independent").

Rows and groups (fixed): one row per construct, no read weighting. Read-depth filter on
total reads only: library 1 ``total_reads >= 200`` (library 2 descriptive use: ``total >=
50``). Groups from mean ribosome load ``rl``: tertile thresholds q1/3, q2/3 computed once over
all library-1 constructs passing the filter; LOW (reference, label 0) = rl <= q1/3, HIGH
(label 1) = rl > q2/3, middle third dropped. The same thresholds apply in A and B.
theta_diff = theta_high - theta_low; an ATG (cell 111 of A,T,G indicators) depleted among
high-load constructs gives z_contrast < 0.

Encoding: one-hot (4 channels per position; min_maf 0.05; compact=False so locus = position
0..49, position 50 being the A of the reporter ATG). Reading frame of an upstream start whose
A is at position p: d = 50 - p; frame = d mod 3 (0 = in frame with the reporter start).

Scans (exact conditional contrast p, Bonferroni over n_testable of each scan, alpha 0.05):
  P3  k = 3, Topology.window(3, 49): every position triple of the UTR.
  P4  k = 4, Topology.window(4, 8): every 4-site set spanning <= 9 nt (covers the -3 / +4
      context of a start codon: span 5 / 3).
  Exploratory (labelled exploratory, no gate claims, no "finding" possible):
  X4  paired stem positions: k = 4 one-hot, Topology.split(blocks=(2, 2), inner_w=1,
      gap_min=3, gap_max=None) (two adjacent dinucleotides >= 3 nt apart).
  X6  k = 6, purine/pyrimidine (R/Y) coding, Topology.window(6, W): W the largest of
      (5, 8, 12, 16, 24, 49) whose estimated contrast scan time from
      hgsse.tuner.throughput (CPU, x3 for the contrast) is <= 120 s and whose tuner power
      check passes; skipped if none.
  top_k 50,000 with retention log10 p_bonf <= log10(0.5) (asymptotic).

Gates (P3 and P4; thresholds fixed here):
  G1 null calibration: discovery labels permuted once (seeded); pass iff <= 1 exact-
     Bonferroni call and the asymptotic 5 % rejection rate (histogram) is in [0.04, 0.06].
  G2 planted recovery: logistic labels from the G3 null model plus a planted k-way term on a
     random candidate (8 plants per order and multiple; 4 in --quick), calibrated to 0.5x,
     1x, 2x the predicted detectable contrast theta_80 = (z_N + z_0.80) sqrt(V), V the
     contrast Woolf variance from expected cells, z_N the Bonferroni z at the tuner's
     n_testable. Recovered = the planted columns are an exact-Bonferroni call with the
     planted sign. Pass iff >= 70 % at 1x and >= 95 % at 2x.
  G3 lower-order null: a logistic model with every single-position and every pairwise term
     (all 1,225 position pairs, 16 letter-pair parameters each; the scanned span of P3 is
     the whole UTR and P4's pairs are a subset) fitted (binding_k34._fit_logistic_lo, ridge
     1e-3) to the real discovery labels; labels simulated from it (20 sims, 5 in --quick);
     pass iff the mean number of exact-Bonferroni calls per simulated scan is <= 1.
     z99 = 99th percentile of the per-scan max |z_contrast|.
  G5 determinism: --quick at OMP_NUM_THREADS=3 and 6 gives identical JSON apart from
     timing fields (keys containing "seconds", "timing", "wall") and the thread count.

Hit rule (all four): (1) exact-Bonferroni call in discovery A; (2) passes hgsse.hits.verify
on the sequences of the group that carries it (the group with the larger within-group g2):
dominant-pair confirmed AND omnibus p <= 0.05 (bootstrap p where the chi-square is flagged
doubtful); (3) same sign and Bonferroni-significant over the number of discovery calls tested
in replicate B (exact contrast p); (4) |z_disc| > G3 z99. Also reported: Westfall-Young
permutation p (fwer="permutation", n_perm=1000 (100 quick), perm_seed=20261220, wy_depth =
smallest multiple of 50 above the largest rank of a Bonferroni call), and the number of
calls failing the omnibus check (one-hot merge artefact guard, docs/STATISTICS.md).

Grouping: a call "is ATG" if its sites are adjacent positions reading A,T,G. A call
"overlaps an ATG or stop" if >= 2 of its (position, letter) sites coincide with one placement
of ATG, TAA, TAG or TGA. The report says "ATG at N of 48 adjacent triples", groups calls by
position set and by letter pattern (relative offsets), and lists every call left after
removing all ATG/stop overlaps.

ARM 2 (secondary): yeast BY x RM spores, no phenotype.
  Data: full 4,390-segregant panel exported by validation/yeast_k3.py (cache
  yeast_full/export: geno.bin, markers.txt, segregants.txt, tetrad.txt), read-only; the
  worktree's own cache is used if present, else the main checkout's.
  Clones: identity >= 0.98 on 2,000 evenly spaced markers (hgsse.samples.identity_clusters,
  greedy); one representative per cluster kept.
  LD thinning: per chromosome, greedy in position order, keep a marker if r^2 with the last
  kept marker < 0.5 (quick: < 0.3); markers must pass min_maf 0.05.
  Scans: plain (no contrast) g2, k = 2 window(2, L-1) and k = 3 window(3, L-1); only tuples
  with all markers on different chromosomes count; Bonferroni over the number of such
  tuples: log10 p_exact + log10(n_cross) <= log10 0.05.
  Inflation check first: lambda (median g2 / 0.4549) and 5 % rejection rate over ALL
  cross-chromosome pairs (computed directly), real vs block-permuted, plus a one-spore-per-
  tetrad sensitivity. Pre-fixed: if the real k = 2 cross-chromosome lambda > 1.10 the arm's
  calls are reported as structure-confounded, not as findings.
  G1 null: each chromosome's genotype block permuted independently across segregants
  (5 reps; 2 quick); pass iff <= 1 cross-chromosome Bonferroni call per order summed over
  reps and the 5 % rate on 5,000 sampled cross-chromosome tuples is in [0.04, 0.06].
  G2 planted recovery: on real genotypes, segregants carrying the all-RM (bit 1) combination
  of a random cross-chromosome tuple are removed with probability s = 1 - exp(-m theta_80),
  theta_80 = (z_N + z_0.80) sqrt(sum 1/n_x); 8 plants (4 quick) per order and m in
  (0.5, 1, 2); recovered = the tuple is a cross-chromosome Bonferroni call with z < 0.
  Thresholds as arm 1. Flags (by position, not removed): any marker within 50 kb of an
  approximate known selection / auxotrophy / mating locus (KNOWN_LOCI below, S288C R64
  coordinates from memory, unverified) or with allele frequency outside [0.4, 0.6]
  (segregation distortion).

Amendments (POST HOC, added after results were seen; labelled in the output):
  * Spore arm: the same k = 2 / k = 3 scans on one spore per tetrad (after the quick run
    showed the k = 2 cross-chromosome lambda 1.35, 1.00 with one spore per tetrad).
  * Arm 1: a second library-2 technical check using library 2's own rl tertiles (after the
    full run showed library-1 thresholds leave few library-2 constructs in the high group).
  Neither changes any gate, threshold or hit rule.

Disclosure: before this header was written, one timing run (different split seed, same
design) printed the top 5 hits of a P3 and a P4 discovery scan (upstream ATG triples at
k = 3; a T at -3 with ATG at k = 4). No design choice above was changed after that; the
report states this.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import glob
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import warnings
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
MAIN_CHECKOUT = "/home/oliver/code/HGSSE"
_PY = os.path.join(REPO, "python")
if not glob.glob(os.path.join(_PY, "hgsse", "_core*.so")):
    # A git worktree has the sources but not the built extension; the main checkout's
    # python/ tree has identical sources plus the built _core (checked in the report).
    _PY = os.environ.get("HGSSE_PYTHON", os.path.join(MAIN_CHECKOUT, "python"))
sys.path.insert(0, _PY)
sys.path.insert(1, HERE)

import hgsse  # noqa: E402
from hgsse import contrast as hcon  # noqa: E402
from hgsse import hits as hhits  # noqa: E402
from hgsse import samples as hs  # noqa: E402
from hgsse import tuner as htuner  # noqa: E402
from hgsse.scan import select_device  # noqa: E402

sys.path.insert(0, _PY)  # binding_k34 inserts REPO/python; hgsse is already imported
import binding_k34 as bk  # noqa: E402

ALPHA = 0.05
LOG05 = math.log10(ALPHA)
Z_80 = float(stats.norm.ppf(0.80))
RESULTS_DIR = os.path.join(HERE, "results")
GPU_LOCK_PATH = "/tmp/claude-1000/s/340738835001/scratchpad/gpu.lock"
MAX_THREADS = 6
TOP_K = 50000
RETAIN = math.log10(0.5)
MIN_MAF = 0.05
PUB = "/home/oliver/data/hgsse_pub_data/random_library_mpra"
LIB1 = os.path.join(PUB, "GSM3130435_egfp_unmod_1.csv.gz")
LIB2 = os.path.join(PUB, "GSM3130436_egfp_unmod_2.csv.gz")
L_UTR = 50
MIN_READS_1 = 200
MIN_READS_2 = 50
SUFFIX2 = "ATGGGCGAA"
CODONS = {"ATG": "start", "TAA": "stop", "TAG": "stop", "TGA": "stop"}
LETTERS = "ACGT"
WY_SEED = 20261220
X6_WS = (5, 8, 12, 16, 24, 49)
X6_MAX_SECONDS = 120.0

YEAST_EXPORT_CANDIDATES = [
    os.path.join(HERE, "cache", "yeast_full", "export"),
    os.path.join(MAIN_CHECKOUT, "validation", "cache", "yeast_full", "export"),
]
ROMAN = {r: i + 1 for i, r in enumerate("I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI".split())}
# Approximate S288C R64 coordinates (from memory; unverified): loci whose genotype is
# selected or engineered in the BY x RM cross, where depletion would be expected.
KNOWN_LOCI = [
    ("MAT", 3, 200000), ("LEU2", 3, 92000), ("HML", 3, 13000), ("HMR", 3, 293000),
    ("CAN1", 5, 32000), ("URA3", 5, 116000), ("LYS2", 2, 470000), ("HO", 4, 47000),
    ("HIS3", 15, 722000), ("LYP1", 14, 102000), ("MKT1", 14, 467000),
]
KNOWN_WINDOW = 50000


# ---------------------------------------------------------------------------- utilities
def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def det_seed(*parts) -> int:
    s = "|".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.sha256(s).digest()[:8], "little") % (2**63 - 1)


jclean = bk.jclean


def r4(x, nd=4):
    if x is None:
        return None
    v = float(x)
    return round(v, nd) if math.isfinite(v) else None


@contextlib.contextmanager
def gpu_lock(use):
    if not use:
        yield 0.0
        return
    os.makedirs(os.path.dirname(GPU_LOCK_PATH), exist_ok=True)
    t0 = time.perf_counter()
    with open(GPU_LOCK_PATH, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        w = time.perf_counter() - t0
        try:
            yield w
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


class Runner:
    def __init__(self, device, n_threads):
        self.device = device
        self.n_threads = n_threads
        self.n_scans = 0
        self.n_cuda = 0
        self.n_cuda_perm = 0
        self.seconds = 0.0
        self.lock_wait = 0.0
        self.reasons = Counter()

    def scan(self, ds, topo, *, contrast=None, histogram=False, top_k=TOP_K,
             max_log10_p_bonf=RETAIN, min_score=None, fwer=None, n_perm=None, wy_depth=None):
        dev, reason = select_device(self.device, topology=topo, L=int(ds.L), c=int(ds.c),
                                    M=int(ds.M), metric="g2", histogram=histogram,
                                    n_threads=self.n_threads, contrast=contrast is not None,
                                    warn=False)
        kw = dict(metric="g2", top_k=top_k, histogram=histogram, device=dev,
                  n_threads=self.n_threads, exact_p=True)
        if min_score is not None:
            kw["min_score"] = min_score
        else:
            kw["max_log10_p_bonf"] = max_log10_p_bonf
        if contrast is not None:
            kw["contrast"] = np.asarray(contrast, dtype=np.int64)
            kw["reference"] = 0
        if fwer:
            kw.update(fwer="permutation", n_perm=n_perm, perm_seed=WY_SEED, wy_depth=wy_depth)
        t0 = time.perf_counter()
        with gpu_lock(dev == "cuda") as w:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = hgsse.scan(ds, topo, **kw)
        self.seconds += time.perf_counter() - t0
        self.lock_wait += w
        self.n_scans += 1
        self.reasons[f"{res.device}: {reason}"] += 1
        res.auto_reason = reason
        if res.device == "cuda":
            self.n_cuda += 1
        if fwer and res.wy is not None and res.wy.device == "cuda":
            self.n_cuda_perm += int(n_perm)
        return res


def hist_rate(res):
    return bk.hist_rej_5pct(res.histogram, res.n_unidentifiable)["rej_5pct_asym"]


# ============================================================================ ARM 1: data
def read_lib(path, which):
    with gzip.open(path, "rt") as f:
        rd = csv.reader(f)
        hdr = next(rd)
        rows = list(rd)
    iu = hdr.index("utr")
    it = hdr.index("total_reads") if which == 1 else hdr.index("total")
    irl = hdr.index("rl")
    utr = [r[iu] for r in rows]
    tot = np.array([float(r[it]) for r in rows])
    rl = np.array([float(r[irl]) for r in rows])
    frac_cols = [c for c in hdr if c.isdigit()]
    return dict(header=hdr, utr=utr, total=tot, rl=rl, n=len(rows), frac_cols=frac_cols)


def describe_layout(d1, d2):
    def q(x):
        return [r4(v, 3) for v in np.quantile(x, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])]
    out = {}
    for name, d, which in (("lib1_GSM3130435", d1, 1), ("lib2_GSM3130436", d2, 2)):
        lens = Counter(map(len, d["utr"]))
        out[name] = dict(
            n_rows=d["n"], header=d["header"], n_fraction_columns=len(d["frac_cols"]),
            utr_lengths={int(k): int(v) for k, v in lens.items()},
            non_acgt=sum(1 for s in d["utr"] if set(s) - set("ACGT")),
            duplicated_utr=d["n"] - len(set(d["utr"])),
            read_column="total_reads" if which == 1 else "total",
            reads_quantiles_0_10_25_50_75_90_100=q(d["total"]),
            rl_quantiles_0_10_25_50_75_90_100=q(d["rl"]),
        )
    suf = Counter(s[L_UTR:] for s in d2["utr"])
    out["lib2_suffixes"] = dict(suf.most_common(3))
    idx2 = {s[:L_UTR]: i for i, s in enumerate(d2["utr"])}
    shared = [(i, idx2[s]) for i, s in enumerate(d1["utr"]) if s in idx2]
    out["n_shared_constructs"] = len(shared)
    a = np.array([p[0] for p in shared])
    b = np.array([p[1] for p in shared])
    m = (d1["total"][a] >= MIN_READS_1) & (d2["total"][b] >= MIN_READS_2)
    out["rl_pearson_shared_filtered"] = r4(np.corrcoef(d1["rl"][a][m], d2["rl"][b][m])[0, 1])
    out["rl_spearman_shared_filtered"] = r4(stats.spearmanr(d1["rl"][a][m], d2["rl"][b][m])[0])
    out["n_shared_filtered"] = int(m.sum())
    out["interpretation"] = ("same plasmid library measured twice (technical replicate); the "
                             "independent replicate is a random half of library-1 constructs")
    return out, idx2


def to_char(seqs):
    return np.frombuffer("".join(seqs).encode(), dtype="S1").reshape(len(seqs), -1)


def to_codes(seqs):
    return bk.encode_dna_codes(seqs)


def onehot_ds(char):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return hgsse.Dataset.from_numpy(char, alphabet="DNA", reduction="onehot",
                                        missing="error", min_maf=MIN_MAF, compact=False)


def ry_ds(char):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return hgsse.Dataset.from_numpy(char, alphabet="DNA", reduction="R/Y",
                                        missing="error", min_maf=MIN_MAF, compact=False)


# ============================================================================ ARM 1: hit logic
def sites(loci, cols, c=4):
    return [(int(p), LETTERS[int(cc) % c]) for p, cc in zip(loci, cols)]


def is_atg(st):
    if len(st) != 3:
        return False
    p = [s[0] for s in st]
    return p[1] == p[0] + 1 and p[2] == p[0] + 2 and "".join(s[1] for s in st) == "ATG"


def codon_overlaps(st):
    """Codons (ATG / stops) with >= 2 of the hit's sites at one placement."""
    found = set()
    ss = set(st)
    lo = min(s[0] for s in st) - 2
    hi = max(s[0] for s in st)
    for cod in CODONS:
        for q in range(lo, hi + 1):
            n = sum((q + i, cod[i]) in ss for i in range(3))
            if n >= 2:
                found.add((cod, q))
    return sorted(found)


def pattern_of(st):
    p0 = st[0][0]
    return " ".join(f"{s[0] - p0}{s[1]}" for s in st)


def frame_of(p):
    return (L_UTR - p) % 3


def verify_calls(h, idx, char_by_group, ds_by_group, n_boot, seed):
    """verify each call on the group (0 low / 1 high) with the larger within-group g2."""
    g2g = np.asarray(h["g2_group"], dtype=float)
    out = {}
    # ties go to high
    grp = {i: (1 if np.nan_to_num(g2g[i, 1], nan=-1) >= np.nan_to_num(g2g[i, 0], nan=-1) else 0) for i in idx}
    for g in (0, 1):
        sel = np.array([i for i in idx if grp[i] == g], dtype=np.int64)
        if sel.size == 0:
            continue
        sub = hhits.Hits(rank=np.asarray(h.rank)[sel], loci=np.asarray(h.loci)[sel],
                         columns=np.asarray(h.columns)[sel], score=np.asarray(h.score)[sel],
                         data={"g2": np.asarray(h.g2)[sel]}, meta={})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = hhits.verify(sub, char_by_group[g], ds_by_group[g], n_boot=n_boot,
                             seed=det_seed(seed, g), add_columns=False)
        dp = np.asarray(v["dp_confirmed"], dtype=bool)
        st = np.asarray(v["omnibus_status"]).astype(str)
        ok = st == "ok"
        doubt = np.asarray(v["omnibus_chi2_doubtful"], dtype=bool) & ok
        chi = np.asarray(v["omnibus_log10_p"], dtype=float)
        bt = np.asarray(v["omnibus_log10_p_boot"], dtype=float)
        om_p = np.where(doubt & np.isfinite(bt), bt, chi)
        om_pass = ok & np.isfinite(om_p) & (om_p <= LOG05)
        for j, i in enumerate(sel):
            out[int(i)] = dict(group=g, dp_confirmed=bool(dp[j]),
                               dp_log10_p_exact=r4(v["dp_log10_p_exact"][j]),
                               omnibus_status=str(st[j]), omnibus_log10_p=r4(om_p[j]),
                               omnibus_doubtful=bool(doubt[j]), omnibus_pass=bool(om_pass[j]),
                               verify_pass=bool(dp[j] and om_pass[j]))
    return out


def replicate_test(cols, ds_b, y_b, n_threads):
    cs = hcon.build_contrast(np.asarray(y_b, np.int64), ds_b.bits, reference=0,
                             n_threads=n_threads)
    an = cs.annotate(np.ascontiguousarray(np.asarray(cols, np.int64)), exact=True,
                     n_threads=n_threads)
    return dict(theta_diff=np.asarray(an["theta_diff"], float),
                z=np.asarray(an["z_contrast"], float),
                log10_p_exact=np.asarray(an["log10_p_exact"], float),
                n_inf=np.asarray(an["n_informative_groups"]))


# ============================================================================ ARM 1: gates
def planted_pool(codes, p_null, topo, ds, k, n_plants, seed):
    rng = np.random.default_rng(det_seed(seed, "G2pool", k))
    loci_pool, cols_pool = bk.sr.sample_window_candidates(ds, topo, 4000, rng)
    out, seen = [], set()
    for li, ci in zip(loci_pool, cols_pool):
        key = tuple(int(x) for x in ci)
        if key in seen:
            continue
        chs = ci % 4
        idx = np.zeros(codes.shape[0], np.int64)
        for j in range(k):
            idx += (codes[:, li[j]] == chs[j]).astype(np.int64) << j
        m1 = np.bincount(idx, weights=p_null, minlength=1 << k)
        m0 = np.bincount(idx, weights=1 - p_null, minlength=1 << k)
        if min(m1.min(), m0.min()) < 15:
            continue
        seen.add(key)
        out.append((li, ci, float(np.sum(1 / m1) + np.sum(1 / m0)), idx))
        if len(out) >= n_plants:
            break
    return out


def run_gates(R, name, k, topo, ds, codes, y, p_null, n_test_est, n_g3, n_plants, mults, seed):
    g = {}
    # G1
    rng = np.random.default_rng(det_seed(seed, name, "G1"))
    y_perm = rng.permutation(y)
    r1 = R.scan(ds, topo, contrast=y_perm, histogram=True)
    h1 = r1.hits
    n1 = int((np.asarray(h1["log10_p_exact_testable_bonf"]) <= LOG05).sum()) if len(h1) else 0
    rate = hist_rate(r1)
    g["G1"] = dict(n_calls=n1, rej_5pct=r4(rate, 5), n_testable=int(r1.n_testable),
                   passed=bool(n1 <= 1 and rate is not None and 0.04 <= rate <= 0.06))
    log(f"  [{name}] G1: calls={n1} rate={rate:.4f}")
    # G3
    calls, maxz = [], []
    for i in range(n_g3):
        rr = np.random.default_rng(det_seed(seed, name, "G3", i))
        ys = (rr.random(len(y)) < p_null).astype(np.int64)
        res = R.scan(ds, topo, contrast=ys)
        hh = res.hits
        if len(hh):
            calls.append(int((np.asarray(hh["log10_p_exact_testable_bonf"]) <= LOG05).sum()))
            az = np.abs(np.asarray(hh["z_contrast"], float))
            az = az[np.isfinite(az)]
            maxz.append(float(az.max()) if az.size else 0.0)
        else:
            calls.append(0)
            maxz.append(0.0)
    z99 = float(np.quantile(maxz, 0.99))
    g["G3"] = dict(n_sims=n_g3, calls=calls, mean_calls=r4(np.mean(calls)),
                   max_z_note="0 = no hit retained (asymptotic p_bonf <= 0.5) in that simulated scan",
                   max_z=[r4(z) for z in maxz], z99=r4(z99),
                   passed=bool(np.mean(calls) <= 1.0))
    log(f"  [{name}] G3: mean calls={np.mean(calls):.3f} z99={z99:.3f}")
    # G2
    signs = np.array([1.0 if bin(x).count("1") % 2 == k % 2 else -1.0 for x in range(1 << k)])
    plants = planted_pool(codes, p_null, topo, ds, k, n_plants, seed)
    zN = htuner.z_threshold(max(int(n_test_est), 1), ALPHA)
    eta0 = np.log(p_null / (1 - p_null))
    rows = []
    for mult in mults:
        rec = 0
        detail = []
        for pi, (li, ci, V, idx) in enumerate(plants):
            sgn = 1.0 if pi % 2 == 0 else -1.0
            th80 = (zN + Z_80) * math.sqrt(V)
            target = mult * sgn * th80
            cval = bk._calibrate_planted_c(idx, signs, eta0, target, k)
            rr = np.random.default_rng(det_seed(seed, name, "G2", mult, pi))
            yp = (rr.random(len(y)) < bk._sigmoid(eta0 + cval * signs[idx])).astype(np.int64)
            res = R.scan(ds, topo, contrast=yp)
            hp = res.hits
            found = False
            if len(hp):
                sig = np.asarray(hp["log10_p_exact_testable_bonf"]) <= LOG05
                for cr, zv in zip(np.asarray(hp.columns)[sig], np.asarray(hp["z_contrast"], float)[sig]):
                    if np.array_equal(cr, ci) and zv * sgn > 0:
                        found = True
                        break
            rec += int(found)
            detail.append(dict(loci=[int(x) for x in li], letters="".join(LETTERS[int(c) % 4] for c in ci),
                               theta_80=r4(th80), target=r4(target), found=found))
        rows.append(dict(mult=mult, n_planted=len(plants), n_recovered=rec,
                         rate=r4(rec / len(plants)) if plants else None, plants=detail))
        log(f"  [{name}] G2 {mult}x: {rec}/{len(plants)}")
    by = {r["mult"]: r["rate"] for r in rows}
    g["G2"] = dict(rows=rows, z_N=r4(zN), n_test_est=int(n_test_est),
                   passed=bool(by.get(1.0) is not None and by[1.0] >= 0.70 and by.get(2.0, 0) >= 0.95))
    return g


# ============================================================================ ARM 1: main
def arm_utr(args, R, quick):
    t_arm = time.perf_counter()
    seed = args.seed
    out = {}
    log("ARM 1: loading libraries")
    d1 = read_lib(LIB1, 1)
    d2 = read_lib(LIB2, 2)
    layout, idx2 = describe_layout(d1, d2)
    out["layout"] = layout

    keep = d1["total"] >= MIN_READS_1
    q1, q2 = np.quantile(d1["rl"][keep], [1 / 3, 2 / 3])
    rng = np.random.default_rng(det_seed(seed, "utr_split"))
    half_a = rng.random(d1["n"]) < 0.5
    sets = {}
    for nm, hm in (("A", half_a), ("B", ~half_a)):
        sel = keep & hm
        if quick:
            ids = np.flatnonzero(sel)
            sub = np.sort(np.random.default_rng(det_seed(seed, "quick", nm)).choice(ids, 45000, replace=False))
            sel = np.zeros_like(sel)
            sel[sub] = True
        grp = sel & ((d1["rl"] <= q1) | (d1["rl"] > q2))
        idx = np.flatnonzero(grp)
        seqs = [d1["utr"][i] for i in idx]
        y = (d1["rl"][idx] > q2).astype(np.int64)
        sets[nm] = dict(idx=idx, seqs=seqs, y=y, char=to_char(seqs), codes=to_codes(seqs),
                        n_filtered=int(sel.sum()))
    out["design"] = dict(min_reads_lib1=MIN_READS_1, rl_q1=r4(q1), rl_q2=r4(q2),
                         n_lib1_filtered=int(keep.sum()),
                         A=dict(n_filtered=sets["A"]["n_filtered"], M=len(sets["A"]["y"]),
                                n_high=int(sets["A"]["y"].sum())),
                         B=dict(n_filtered=sets["B"]["n_filtered"], M=len(sets["B"]["y"]),
                                n_high=int(sets["B"]["y"].sum())))
    log(f"  A: M={len(sets['A']['y'])}  B: M={len(sets['B']['y'])}  q1={q1:.3f} q2={q2:.3f}")
    A, B = sets["A"], sets["B"]
    dsA, dsB = onehot_ds(A["char"]), onehot_ds(B["char"])
    char_g = {g: A["char"][A["y"] == g] for g in (0, 1)}
    ds_g = {g: onehot_ds(char_g[g]) for g in (0, 1)}

    # library-2 technical measurement of B constructs (descriptive)
    b2_rows = np.array([idx2.get(s, -1) for s in B["seqs"]])
    okb2 = b2_rows >= 0
    okb2[okb2] = d2["total"][b2_rows[okb2]] >= MIN_READS_2
    rl2 = np.where(okb2, d2["rl"][np.maximum(b2_rows, 0)], np.nan)
    m2 = okb2 & ((rl2 <= q1) | (rl2 > q2))
    tech = dict(rows=np.flatnonzero(m2), y=(rl2[m2] > q2).astype(np.int64))
    ds_tech = onehot_ds(B["char"][tech["rows"]])
    out["design"]["B_lib2_technical_M"] = int(m2.sum())
    out["design"]["B_lib2_technical_n_high"] = int(tech["y"].sum())
    # POST HOC (added after the full run): library 2's rl scale differs (median 6.07 vs 7.09),
    # so library-1 thresholds leave few library-2 "high" constructs. Second technical check
    # with library 2's own tertiles (over all library-2 constructs with total >= 50).
    k2 = d2["total"] >= MIN_READS_2
    p1, p2 = np.quantile(d2["rl"][k2], [1 / 3, 2 / 3])
    m3 = okb2 & ((rl2 <= p1) | (rl2 > p2))
    tech_own = dict(rows=np.flatnonzero(m3), y=(rl2[m3] > p2).astype(np.int64))
    ds_tech_own = onehot_ds(B["char"][tech_own["rows"]])
    out["design"]["post_hoc_B_lib2_own_tertiles"] = dict(q1=r4(p1), q2=r4(p2), M=int(m3.sum()),
                                                         n_high=int(tech_own["y"].sum()))

    # ------------------------------------------------------------------ planning (tuner)
    configs = {
        "P3": dict(k=3, topo=hgsse.Topology.window(3, L_UTR - 1), desc="window(3, 49)", primary=True),
        "P4": dict(k=4, topo=hgsse.Topology.window(4, 8), desc="window(4, 8)", primary=True),
        "X4": dict(k=4, topo=hgsse.Topology.split(blocks=(2, 2), inner_w=1, gap_min=3, gap_max=None),
                   desc="split((2,2), inner_w=1, gap_min=3, gap_max=None)", primary=False),
    }
    planning = {}
    mafs = np.minimum(dsA.col_freq, 1 - dsA.col_freq)[dsA.col_valid.astype(bool)]
    for nm, cf in configs.items():
        tf = htuner.testable_fraction(dsA, cf["topo"], n_samples=2000, seed=det_seed(seed, "plan", nm),
                                      n_threads=R.n_threads)
        pw = htuner.power(dsA.M, mafs, cf["k"], max(int(round(tf.n_testable)), 1), alpha=ALPHA)
        planning[nm] = dict(topology=cf["desc"], k=cf["k"], candidates=int(cf["topo"].count(dsA.L, dsA.c)),
                            testable_fraction=r4(tf.fraction), n_testable_est=int(round(tf.n_testable)),
                            z_threshold=r4(pw["z_threshold"]), eps_detectable=r4(pw["eps_detectable"], 5),
                            underpowered=bool(pw["underpowered"]))
        cf["n_test_est"] = int(round(tf.n_testable))
    # X6: R/Y k = 6, affordability from the tuner
    dsA_ry = ry_ds(A["char"])
    thr6 = htuner.throughput(6, M=int(dsA_ry.M), device="cpu", n_threads=R.n_threads, histogram=False)
    mafs_ry = np.minimum(dsA_ry.col_freq, 1 - dsA_ry.col_freq)[dsA_ry.col_valid.astype(bool)]
    x6 = None
    x6_tab = []
    for W in X6_WS:
        t6 = hgsse.Topology.window(6, W)
        cnt = int(t6.count(dsA_ry.L, dsA_ry.c))
        est = 3.0 * cnt / thr6
        pw = htuner.power(dsA_ry.M, mafs_ry, 6, max(cnt, 1), alpha=ALPHA)
        ok = est <= X6_MAX_SECONDS and not pw["underpowered"]
        x6_tab.append(dict(W=W, candidates=cnt, est_seconds=r4(est, 1), underpowered=bool(pw["underpowered"]),
                           affordable=bool(ok)))
        if ok:
            x6 = W
    planning["X6_choice"] = dict(evals_per_seconds_cpu_k6=r4(thr6, 0), table=x6_tab, W=x6,
                                 rule="largest W with 3 x count / throughput <= 120 s and power check passed")
    if x6 is not None:
        configs["X6"] = dict(k=6, topo=hgsse.Topology.window(6, x6), desc=f"window(6, {x6}) R/Y", primary=False,
                             ry=True)
    out["planning"] = planning

    # ------------------------------------------------------------------ lower-order model
    t_fit = time.perf_counter()
    lo = bk._fit_logistic_lo(A["codes"], A["y"], mode="all_pairs", reg=1e-3, maxiter=200)
    eta = bk._eval_logistic_eta(lo, A["codes"])
    p_null = np.clip(bk._sigmoid(eta), 1e-4, 1 - 1e-4)
    out["g3_model"] = dict(converged=lo["converged"], n_iter=lo["n_iter"], train_logloss=r4(lo["train_logloss"]),
                           p_mean=r4(p_null.mean()), p_q01=r4(np.quantile(p_null, 0.01)),
                           p_q99=r4(np.quantile(p_null, 0.99)),
                           fit_seconds=r4(time.perf_counter() - t_fit, 1))
    log(f"  all-pairs logistic: conv={lo['converged']} it={lo['n_iter']} p range "
        f"{np.quantile(p_null, 0.01):.3f}-{np.quantile(p_null, 0.99):.3f}")

    n_g3 = 5 if quick else 20
    n_plants = 4 if quick else 8
    n_perm = 100 if quick else 1000
    n_boot = 100 if quick else 200
    mults = (0.5, 1.0, 2.0)

    scans = {}
    for nm, cf in configs.items():
        k, topo = cf["k"], cf["topo"]
        ry = cf.get("ry", False)
        dsa = dsA_ry if ry else dsA
        c = 1 if ry else 4
        log(f"== {nm}: k={k} {cf['desc']}")
        rec = dict(k=k, topology=cf["desc"], primary=cf["primary"])
        if cf["primary"]:
            rec["gates"] = run_gates(R, nm, k, topo, dsa, A["codes"], A["y"], p_null, cf["n_test_est"],
                                     n_g3, n_plants, mults, seed)
            z99 = rec["gates"]["G3"]["z99"]
        else:
            rng = np.random.default_rng(det_seed(seed, nm, "G1"))
            r1 = R.scan(dsa, topo, contrast=rng.permutation(A["y"]), histogram=True)
            h1 = r1.hits
            n1 = int((np.asarray(h1["log10_p_exact_testable_bonf"]) <= LOG05).sum()) if len(h1) else 0
            rec["perm_check"] = dict(n_calls=n1, rej_5pct=r4(hist_rate(r1), 5))
            z99 = None
        # real discovery scan
        res = R.scan(dsa, topo, contrast=A["y"], histogram=True)
        h = res.hits
        lp = np.asarray(h["log10_p_exact_testable_bonf"]) if len(h) else np.zeros(0)
        calls = np.flatnonzero(lp <= LOG05)
        rec.update(n_evaluated=int(res.n_evaluated), n_testable=int(res.n_testable), truncated=bool(res.truncated),
                   n_retained=len(h), n_calls=int(calls.size), lambda_gc=r4(res.lambda_gc),
                   rej_5pct_real=r4(hist_rate(res), 5), device=res.device, device_reason=res.auto_reason)
        log(f"  real: calls={calls.size} retained={len(h)} trunc={res.truncated}")
        # WY permutation threshold
        wy = None
        if calls.size and cf["primary"]:
            depth = int(50 * math.ceil((int(calls.max()) + 1) / 50.0))
            t_wy = time.perf_counter()
            rw = R.scan(dsa, topo, contrast=A["y"], fwer=True, n_perm=n_perm, wy_depth=depth)
            hw = rw.hits
            same = np.array_equal(np.asarray(hw.columns)[: len(h)], np.asarray(h.columns)) and len(hw) == len(h)
            lwy = np.asarray(hw["log10_p_wy"], float)
            thr = rw.wy_threshold(ALPHA)
            wy = dict(n_perm=n_perm, depth=depth, threshold_log10=r4(thr), same_hit_list=bool(same),
                      n_calls_wy=int(np.sum(np.isfinite(lwy) & (lwy <= LOG05))),
                      fold_vs_bonferroni=r4(rw.wy.fold_vs_bonferroni(ALPHA)),
                      device=rw.wy.device, seconds=r4(time.perf_counter() - t_wy, 1),
                      boundary_flagged=bool(rw.wy.boundary.get("flagged", False)) if isinstance(rw.wy.boundary, dict) else None)
            log(f"  WY: depth={depth} calls_wy={wy['n_calls_wy']} fold={wy['fold_vs_bonferroni']}")
        else:
            lwy = np.full(len(h), np.nan)
        rec["wy"] = wy
        # verify, replicate, technical
        ver = verify_calls(h, list(calls), char_g if not ry else {g: A["char"][A["y"] == g] for g in (0, 1)},
                           ds_g if not ry else {g: ry_ds(A["char"][A["y"] == g]) for g in (0, 1)},
                           n_boot, det_seed(seed, nm, "verify")) if calls.size else {}
        dsb = ry_ds(B["char"]) if ry else dsB
        dst = ry_ds(B["char"][tech["rows"]]) if ry else ds_tech
        cols = np.asarray(h.columns)[calls] if calls.size else np.zeros((0, k), np.int64)
        rep = replicate_test(cols, dsb, B["y"], R.n_threads) if calls.size else None
        tec = replicate_test(cols, dst, tech["y"], R.n_threads) if calls.size else None
        dso = ry_ds(B["char"][tech_own["rows"]]) if ry else ds_tech_own
        teo = replicate_test(cols, dso, tech_own["y"], R.n_threads) if calls.size else None
        n_rep_tests = int(calls.size)
        rep_thr = LOG05 - math.log10(max(n_rep_tests, 1))
        z = np.asarray(h["z_contrast"], float) if len(h) else np.zeros(0)
        hits_out = []
        for j, i in enumerate(calls):
            st = sites(h.loci[i], h.columns[i], c)
            if ry:
                st = [(int(p), "Y") for p in h.loci[i]]
            v = ver.get(int(i), {})
            rep_ok = bool(np.sign(rep["theta_diff"][j]) == np.sign(z[i]) and rep["log10_p_exact"][j] <= rep_thr)
            beyond = (z99 is not None) and abs(z[i]) > z99
            full = bool(v.get("verify_pass", False) and rep_ok and beyond)
            cod = codon_overlaps(st) if not ry else []
            hits_out.append(dict(
                loci=[int(x) for x in h.loci[i]], letters="".join(s[1] for s in st),
                sites=[f"{p}{a}" for p, a in st], pattern=pattern_of(st),
                is_atg=bool(is_atg(st)) if not ry else False,
                atg_or_stop_overlap=[f"{a}@{q}" for a, q in cod],
                overlaps_atg=any(a == "ATG" for a, _ in cod), overlaps_stop=any(a != "ATG" for a, _ in cod),
                z=r4(z[i]), theta_diff=r4(h["theta_diff"][i]), theta_low=r4(h["theta_group"][i][0]),
                theta_high=r4(h["theta_group"][i][1]), carried_by=str(h["carried_by"][i]),
                log10_p_bonf=r4(lp[i]), log10_p_wy=r4(lwy[i]) if i < len(lwy) else None,
                verify=v, rep_z=r4(rep["z"][j]), rep_log10_p=r4(rep["log10_p_exact"][j]), rep_pass=rep_ok,
                tech_z=r4(tec["z"][j]), tech_log10_p=r4(tec["log10_p_exact"][j]),
                post_hoc_tech_own_z=r4(teo["z"][j]), post_hoc_tech_own_log10_p=r4(teo["log10_p_exact"][j]),
                beyond_g3=bool(beyond), full_rule=full,
            ))
        rec["rep_threshold_log10"] = r4(rep_thr)
        rec["hits"] = hits_out
        rec["n_verify_fail_omnibus"] = sum(1 for x in hits_out if x["verify"] and not x["verify"]["omnibus_pass"])
        rec["n_verify_fail_dp"] = sum(1 for x in hits_out if x["verify"] and not x["verify"]["dp_confirmed"])
        rec["n_verify_pass"] = sum(1 for x in hits_out if x["verify"].get("verify_pass"))
        rec["n_rep_pass"] = sum(1 for x in hits_out if x["rep_pass"])
        rec["n_beyond_g3"] = sum(1 for x in hits_out if x["beyond_g3"])
        rec["n_full_rule"] = sum(1 for x in hits_out if x["full_rule"])
        scans[nm] = rec
        log(f"  {nm}: calls={calls.size} verify={rec['n_verify_pass']} rep={rec['n_rep_pass']} "
            f"beyondG3={rec['n_beyond_g3']} full={rec['n_full_rule']}")
    out["scans"] = scans
    out["summary"] = summarise_utr(scans, A, q1, q2, d1)
    out["seconds"] = r4(time.perf_counter() - t_arm, 1)
    return out


def summarise_utr(scans, A, q1, q2, d1):
    s = {}
    p3 = scans["P3"]
    hits = p3["hits"]
    # ATG by adjacent triple
    atg = {}
    for x in hits:
        if x["is_atg"]:
            atg[x["loci"][0]] = x
    rows = []
    codes = A["codes"]
    rl = d1["rl"][A["idx"]]
    for p in range(L_UTR - 2):
        has = (codes[:, p] == 0) & (codes[:, p + 1] == 3) & (codes[:, p + 2] == 2)
        x = atg.get(p)
        rows.append(dict(p=p, frame=frame_of(p), dist_to_cds=L_UTR - p, called=x is not None,
                         full_rule=bool(x and x["full_rule"]), z=x["z"] if x else None,
                         theta_diff=x["theta_diff"] if x else None, rep_z=x["rep_z"] if x else None,
                         rep_pass=x["rep_pass"] if x else None, log10_p_wy=x["log10_p_wy"] if x else None,
                         verify_pass=x["verify"].get("verify_pass") if x else None,
                         tech_own_z=x.get("post_hoc_tech_own_z") if x else None,
                         frac_high_with=r4(np.mean(A["y"][has])) if has.any() else None,
                         frac_high_without=r4(np.mean(A["y"][~has])),
                         n_with=int(has.sum())))
    s["atg_by_position"] = rows
    s["atg_called"] = sum(r["called"] for r in rows)
    s["atg_full_rule"] = sum(r["full_rule"] for r in rows)
    s["atg_by_frame"] = {f: dict(n_triples=sum(r["frame"] == f for r in rows),
                                 called=sum(r["called"] for r in rows if r["frame"] == f),
                                 full_rule=sum(r["full_rule"] for r in rows if r["frame"] == f),
                                 median_theta_diff=r4(np.median([r["theta_diff"] for r in rows if r["frame"] == f and r["called"]]))
                                 if any(r["called"] for r in rows if r["frame"] == f) else None)
                         for f in (0, 1, 2)}
    for nm, rec in scans.items():
        hs_ = rec["hits"]
        by_pos = Counter(tuple(x["loci"]) for x in hs_)
        by_pat = Counter(x["pattern"] for x in hs_)
        full = [x for x in hs_ if x["full_rule"]]
        s[nm] = dict(
            n_calls=len(hs_), n_position_sets=len(by_pos), n_full_rule=len(full),
            top_patterns=by_pat.most_common(15),
            top_patterns_full_rule=Counter(x["pattern"] for x in full).most_common(15),
            n_atg=sum(x["is_atg"] for x in hs_),
            n_overlap_atg=sum(x["overlaps_atg"] for x in hs_),
            n_overlap_stop_only=sum(x["overlaps_stop"] and not x["overlaps_atg"] for x in hs_),
            n_full_rule_non_atg=sum(1 for x in full if not x["overlaps_atg"]),
            residual_after_atg_stop=[x for x in hs_ if not x["atg_or_stop_overlap"]],
            full_rule_non_atg=[x for x in full if not x["overlaps_atg"]],
        )
    # k = 4 named terms: start-codon context (-3 and +4)
    ctx = []
    for x in scans["P4"]["hits"]:
        st = [(int(a[:-1]), a[-1]) for a in x["sites"]]
        ss = set(st)
        for q in range(L_UTR - 2):
            if {(q, "A"), (q + 1, "T"), (q + 2, "G")} <= ss:
                other = [t for t in st if t not in {(q, "A"), (q + 1, "T"), (q + 2, "G")}]
                if other:
                    rel = other[0][0] - q
                    ctx.append(dict(atg_at=q, frame=frame_of(q), other=f"{'+' if rel > 0 else ''}{rel if rel < 0 else rel + 1}{other[0][1]}",
                                    rel_offset=rel, z=x["z"], full_rule=x["full_rule"], rep_pass=x["rep_pass"],
                                    verify_pass=x["verify"].get("verify_pass")))
    s["P4_atg_context"] = ctx
    s["P4_atg_context_counts"] = Counter(c_["other"] for c_ in ctx).most_common()
    s["P4_atg_context_full_counts"] = Counter(c_["other"] for c_ in ctx if c_["full_rule"]).most_common()
    return s


# ============================================================================ ARM 2: spores
def g2_2x2(Xa, Xb):
    """G^2 (1 df) of independence for every column pair (Xa[:, i], Xb[:, i])."""
    n = Xa.shape[0]
    a = (Xa & Xb).sum(0).astype(float)
    b = (Xa & (1 - Xb)).sum(0).astype(float)
    c = ((1 - Xa) & Xb).sum(0).astype(float)
    d = n - a - b - c
    r1, r0, c1, c0 = a + b, c + d, a + c, b + d
    tot = 0.0
    for o, e in ((a, r1 * c1 / n), (b, r1 * c0 / n), (c, r0 * c1 / n), (d, r0 * c0 / n)):
        with np.errstate(divide="ignore", invalid="ignore"):
            tot = tot + np.where(o > 0, o * np.log(o / e), 0.0)
    g2 = 2 * tot
    sgn = np.sign(a * d - b * c)
    return g2, sgn


def cross_pair_stats(X, chrom):
    L = X.shape[1]
    ia, ib = np.triu_indices(L, 1)
    m = chrom[ia] != chrom[ib]
    ia, ib = ia[m], ib[m]
    g2s = []
    for s in range(0, len(ia), 20000):
        g, _ = g2_2x2(X[:, ia[s:s + 20000]], X[:, ib[s:s + 20000]])
        g2s.append(g)
    g2 = np.concatenate(g2s)
    return dict(n=int(len(g2)), lambda_median=r4(np.median(g2) / 0.4549), rej_5pct=r4(np.mean(g2 > 3.841459), 5),
                lambda_q95=r4(np.quantile(g2, 0.95) / 3.841459))


def k3_rate_sample(X, chrom, n, seed):
    rng = np.random.default_rng(seed)
    L = X.shape[1]
    rej = 0
    got = 0
    while got < n:
        t = np.sort(rng.choice(L, 3, replace=False))
        if len(set(chrom[t])) < 3:
            continue
        idx = X[:, t[0]] + 2 * X[:, t[1]] + 4 * X[:, t[2]]
        tab = np.bincount(idx, minlength=8).reshape(2, 2, 2, order="F").astype(float)
        g2, _ = hhits.loglinear_no_kway_g2(tab, n_boot=0)
        rej += g2 > 3.841459
        got += 1
    return rej / n


def n_cross_tuples(chrom_valid, k):
    cnt = np.bincount(chrom_valid)
    cnt = cnt[cnt > 0].astype(float)
    if k == 2:
        return int((cnt.sum() ** 2 - (cnt ** 2).sum()) / 2)
    # elementary symmetric polynomial e3
    e1 = cnt.sum()
    p2 = (cnt ** 2).sum()
    p3 = (cnt ** 3).sum()
    return int(round((e1 ** 3 - 3 * e1 * p2 + 2 * p3) / 6))


def spore_scan(R, X, chrom, k, n_cross):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = hgsse.Dataset.from_numpy(np.ascontiguousarray(X, np.uint8), min_maf=MIN_MAF, compact=False)
    topo = hgsse.Topology.window(k, X.shape[1] - 1)
    min_score = float(stats.chi2.isf(0.5 / n_cross, 1))
    res = R.scan(ds, topo, top_k=200000, min_score=min_score)
    h = res.hits
    out = []
    if len(h):
        loci = np.asarray(h.loci)
        cr = np.array([len(set(chrom[l])) == k for l in loci])
        lpb = np.asarray(h["log10_p_exact"], float) + math.log10(n_cross)
        zz = np.asarray(h["z"], float)
        for i in np.flatnonzero(cr & (lpb <= LOG05)):
            out.append(dict(loci=[int(v) for v in loci[i]], z=float(zz[i]), log10_p_bonf=float(lpb[i]),
                            table=[int(v) for v in h["table"][i]]))
    return out, res


def arm_spores(args, R, quick):
    t_arm = time.perf_counter()
    seed = args.seed
    exp = next((d for d in YEAST_EXPORT_CANDIDATES if os.path.exists(os.path.join(d, "DONE"))), None)
    if exp is None:
        return dict(status="skipped: no yeast export cache found", candidates=YEAST_EXPORT_CANDIDATES)
    segs = [ln.strip() for ln in open(os.path.join(exp, "segregants.txt"))]
    markers = [ln.strip() for ln in open(os.path.join(exp, "markers.txt"))]
    M, L = len(segs), len(markers)
    G = np.fromfile(os.path.join(exp, "geno.bin"), dtype=np.uint8).reshape(M, L)
    chrom = np.array([ROMAN[m.split("_")[1].replace("chr", "")] for m in markers])
    pos = np.array([int(m.split("_")[2]) for m in markers])
    tet = np.array([int(ln) for ln in open(os.path.join(exp, "tetrad.txt"))])
    plate = np.array([s.split("_")[0] for s in segs])
    out = dict(source=exp, M=M, L=L, codes={int(a): int(b) for a, b in zip(*np.unique(G, return_counts=True))},
               n_tetrads=int(len(np.unique(tet))),
               tetrad_size_counts={int(a): int(b) for a, b in enumerate(np.bincount(np.bincount(tet)[1:])) if b and a},
               n_plates=int(len(np.unique(plate))))
    log(f"ARM 2: {M} segregants x {L} markers from {exp}")
    # clones
    sub = np.unique(np.round(np.linspace(0, L - 1, 2000)).astype(int))
    cl = hs.identity_clusters(G[:, sub], 0.98)
    rep = np.sort(np.asarray(cl.representatives))
    out["clones"] = dict(threshold=0.98, n_markers=int(len(sub)), n_clusters=int(cl.n_clusters),
                         n_removed=int(M - len(rep)), max_cluster=int(np.max(cl.sizes)))
    Gd = G[rep]
    tet_d = tet[rep]
    # LD thinning
    r2max = 0.3 if quick else 0.5
    freq = Gd.mean(0)
    keep = []
    for c in range(1, 17):
        idx = np.flatnonzero((chrom == c) & (np.minimum(freq, 1 - freq) >= MIN_MAF))
        idx = idx[np.argsort(pos[idx], kind="stable")]
        last = None
        for j in idx:
            if last is None:
                keep.append(j)
                last = j
                continue
            r = np.corrcoef(Gd[:, last], Gd[:, j])[0, 1]
            if r * r < r2max:
                keep.append(j)
                last = j
    keep = np.array(keep)
    X = Gd[:, keep].astype(np.uint8)
    ch, ps, fq = chrom[keep], pos[keep], freq[keep]
    Lk = len(keep)
    out["thinning"] = dict(r2_max=r2max, n_markers=Lk, per_chrom={int(c): int((ch == c).sum()) for c in range(1, 17)})
    log(f"  clones removed={M - len(rep)}; thinned L={Lk}")
    n2 = n_cross_tuples(ch, 2)
    n3 = n_cross_tuples(ch, 3)
    out["n_cross"] = {"2": n2, "3": n3}
    # flags
    def flag(li):
        f = []
        for j in li:
            for nm, c, p in KNOWN_LOCI:
                if ch[j] == c and abs(ps[j] - p) <= KNOWN_WINDOW:
                    f.append(f"{nm}")
            if not (0.4 <= fq[j] <= 0.6):
                f.append(f"distorted(f={fq[j]:.2f})")
        return sorted(set(f))
    out["distorted_markers"] = [dict(chrom=int(ch[j]), pos=int(ps[j]), freq=r4(fq[j], 3), known=flag([j]))
                                for j in range(Lk) if not (0.4 <= fq[j] <= 0.6)]
    # inflation check (k = 2 cross-chromosome)
    infl = dict(real=cross_pair_stats(X, ch))
    rngp = np.random.default_rng(det_seed(seed, "spore_tet"))
    one = hs.one_per_group(tet_d, seed=det_seed(seed, "one_per_tetrad"))
    infl["one_per_tetrad"] = dict(M=int(len(one)), **cross_pair_stats(X[one], ch))
    def block_perm(rng):
        Xp = X.copy()
        for c in range(1, 17):
            cols = np.flatnonzero(ch == c)
            if cols.size:
                Xp[:, cols] = X[rng.permutation(X.shape[0])][:, cols]
        return Xp
    infl["block_permuted_rep0"] = cross_pair_stats(block_perm(np.random.default_rng(det_seed(seed, "spG1", 0))), ch)
    infl["confounded_rule"] = "real lambda_median > 1.10"
    infl["confounded"] = bool(infl["real"]["lambda_median"] > 1.10)
    out["inflation_k2"] = infl
    log(f"  k=2 cross lambda real={infl['real']['lambda_median']} perm={infl['block_permuted_rep0']['lambda_median']} "
        f"one/tetrad={infl['one_per_tetrad']['lambda_median']}")
    # G1
    n_null = 2 if quick else 5
    g1 = {"2": dict(calls=[], rate=[]), "3": dict(calls=[], rate=[])}
    for r_i in range(n_null):
        Xp = block_perm(np.random.default_rng(det_seed(seed, "spG1", r_i)))
        for k, nc in ((2, n2), (3, n3)):
            calls, _ = spore_scan(R, Xp, ch, k, nc)
            g1[str(k)]["calls"].append(len(calls))
            if k == 2:
                g1["2"]["rate"].append(cross_pair_stats(Xp, ch)["rej_5pct"])
            else:
                g1["3"]["rate"].append(r4(k3_rate_sample(Xp, ch, 2000 if quick else 5000, det_seed(seed, "spk3r", r_i)), 5))
    for k in ("2", "3"):
        g1[k]["passed"] = bool(sum(g1[k]["calls"]) <= 1 and 0.04 <= float(np.mean(g1[k]["rate"])) <= 0.06)
    out["G1"] = g1
    log(f"  G1 {g1}")
    # real scans
    real = {}
    for k, nc in ((2, n2), (3, n3)):
        calls, res = spore_scan(R, X, ch, k, nc)
        for x in calls:
            x["chrom"] = [int(ch[j]) for j in x["loci"]]
            x["pos"] = [int(ps[j]) for j in x["loci"]]
            x["freq"] = [r4(fq[j], 3) for j in x["loci"]]
            x["flags"] = flag(x["loci"])
            x["depleted"] = x["z"] < 0
        real[str(k)] = dict(n_calls=len(calls), n_unflagged=sum(1 for x in calls if not x["flags"]),
                            truncated=bool(res.truncated), device=res.device, calls=calls[:200])
        log(f"  real k={k}: cross calls={len(calls)} unflagged={real[str(k)]['n_unflagged']}")
    if True:
        real["3"]["rate_5pct_sample"] = r4(k3_rate_sample(X, ch, 2000 if quick else 5000, det_seed(seed, "spk3real")), 5)
    out["real"] = real
    # POST HOC (added after the quick run showed real k = 2 lambda 1.35 vs 1.00 with one spore
    # per tetrad): the same scans on one spore per tetrad; not part of the pre-fixed protocol.
    one_rows = np.asarray(one)
    ph = dict(label="POST HOC: one spore per tetrad (added after seeing the k = 2 inflation)", M=int(len(one_rows)))
    for k, nc in ((2, n2), (3, n3)):
        calls, res = spore_scan(R, X[one_rows], ch, k, nc)
        for x in calls:
            x["chrom"] = [int(ch[j]) for j in x["loci"]]
            x["pos"] = [int(ps[j]) for j in x["loci"]]
            x["flags"] = flag(x["loci"])
        ph[str(k)] = dict(n_calls=len(calls), n_unflagged=sum(1 for x in calls if not x["flags"]),
                          n_depleted=sum(1 for x in calls if x["z"] < 0), calls=calls[:100])
        log(f"  post hoc one/tetrad k={k}: calls={len(calls)}")
    out["post_hoc_one_per_tetrad"] = ph
    # G2 planted depletion
    n_pl = 4 if quick else 8
    g2rows = []
    for k, nc in ((2, n2), (3, n3)):
        zN = htuner.z_threshold(nc, ALPHA)
        rngc = np.random.default_rng(det_seed(seed, "spG2pool", k))
        ok_markers = np.array([not flag([j]) for j in range(Lk)])
        plants = []
        while len(plants) < n_pl:
            t = np.sort(rngc.choice(Lk, k, replace=False))
            if len(set(ch[t])) < k or not ok_markers[t].all():
                continue
            cell = np.zeros(X.shape[0], np.int64)
            for j in range(k):
                cell += X[:, t[j]].astype(np.int64) << j
            nx = np.bincount(cell, minlength=1 << k).astype(float)
            if nx.min() < 20:
                continue
            plants.append((t, cell, float(np.sum(1 / nx))))
        for mult in (0.5, 1.0, 2.0):
            rec = 0
            det = []
            for pi, (t, cell, V) in enumerate(plants):
                th = (zN + Z_80) * math.sqrt(V)
                s_ = 1 - math.exp(-mult * th)
                rr = np.random.default_rng(det_seed(seed, "spG2", k, mult, pi))
                drop = (cell == (1 << k) - 1) & (rr.random(X.shape[0]) < s_)
                calls, _ = spore_scan(R, X[~drop], ch, k, nc)
                found = any(sorted(x["loci"]) == sorted(int(v) for v in t) and x["z"] < 0 for x in calls)
                rec += int(found)
                det.append(dict(loci=[int(v) for v in t], theta_80=r4(th), s=r4(s_), n_dropped=int(drop.sum()), found=found))
            g2rows.append(dict(k=k, mult=mult, n_planted=len(plants), n_recovered=rec, rate=r4(rec / len(plants)),
                               theta_80_median=r4(np.median([d["theta_80"] for d in det])), plants=det))
            log(f"  G2 k={k} {mult}x: {rec}/{len(plants)}")
    g2 = {}
    for k in (2, 3):
        by = {r["mult"]: r["rate"] for r in g2rows if r["k"] == k}
        g2[str(k)] = dict(passed=bool(by[1.0] >= 0.70 and by[2.0] >= 0.95))
    out["G2"] = dict(rows=g2rows, by_order=g2)
    out["seconds"] = r4(time.perf_counter() - t_arm, 1)
    return out


# ============================================================================ report
def strip_timing(o):
    if isinstance(o, dict):
        return {k: strip_timing(v) for k, v in o.items()
                if not any(t in k for t in ("seconds", "timing", "wall")) and k != "threads"}
    if isinstance(o, list):
        return [strip_timing(v) for v in o]
    return o


def headline(o):
    u = o["utr"]
    s = u["summary"]
    p3 = u["scans"]["P3"]
    g = p3["gates"]
    failed = [f"{x} at {n}" for n in ("P3", "P4") for x in ("G1", "G2", "G3") if not u["scans"][n]["gates"][x]["passed"]]
    if o.get("G5") is not None and not o["G5"]["passed"]:
        failed.append("G5 (" + "; ".join(o["G5"].get("differences", [])) + ")")
    allg = not failed
    sp = o["spores"]
    sp_txt = "spore arm skipped"
    if "real" in sp:
        conf = " (structure-confounded by the pre-fixed lambda rule, not findings)" if sp["inflation_k2"]["confounded"] else ""
        sp_txt = (f"spore arm{conf}: {sp['real']['2']['n_calls']} cross-chromosome k = 2 and "
                  f"{sp['real']['3']['n_calls']} k = 3 Bonferroni calls "
                  f"({sp['real']['2']['n_unflagged']} / {sp['real']['3']['n_unflagged']} not near a flagged locus)")
    n_non = s["P3"]["n_full_rule_non_atg"] + s["P4"]["n_full_rule_non_atg"]
    ctx = Counter(c_["other"] for c_ in s["P4_atg_context"] if c_["full_rule"])
    ctx_txt = ", ".join(f"{v} x {k_} with ATG" for k_, v in ctx.most_common()) or "none"
    if "G2" in sp and "by_order" in sp["G2"]:
        spf = [f"spore G2 k = {k_}" for k_ in ("2", "3") if not sp["G2"]["by_order"][k_]["passed"]]
        spf += [f"spore G1 k = {k_}" for k_ in ("2", "3") if not sp["G1"][k_]["passed"]]
        if spf:
            sp_txt += "; spore gates failed: " + ", ".join(spf)
    return (f"ATG positive control: recovered at {s['atg_full_rule']} of 48 adjacent position triples under the "
            f"full hit rule ({s['atg_called']} of 48 called in discovery); non-ATG hits passing the full rule: "
            f"{s['P3']['n_full_rule_non_atg']} at k = 3, {s['P4']['n_full_rule_non_atg']} at k = 4 "
            f"(total {n_non}); k = 4 start-codon context passing the full rule: {ctx_txt} (these contain an ATG, "
            f"so they are not counted as non-ATG); arm-1 gates {'all pass' if allg else 'failed: ' + ', '.join(failed)}; {sp_txt}.")


def render_md(o):
    L_ = []
    a = L_.append
    a(f"# utr_spores{' (quick)' if o['quick'] else ''}\n")
    a("**" + headline(o) + "**\n")
    u = o["utr"]
    a("## Arm 1: data layout\n")
    ly = u["layout"]
    for nm in ("lib1_GSM3130435", "lib2_GSM3130436"):
        d = ly[nm]
        a(f"- {nm}: {d['n_rows']} rows, UTR lengths {d['utr_lengths']}, {d['n_fraction_columns']} fraction columns, "
          f"read column `{d['read_column']}` quantiles {d['reads_quantiles_0_10_25_50_75_90_100']}, rl quantiles "
          f"{d['rl_quantiles_0_10_25_50_75_90_100']}; header `{', '.join(d['header'])}`")
    a(f"- library 2 suffix: {ly['lib2_suffixes']}; constructs shared: {ly['n_shared_constructs']}; "
      f"rl Pearson {ly['rl_pearson_shared_filtered']}, Spearman {ly['rl_spearman_shared_filtered']} on "
      f"{ly['n_shared_filtered']} shared filtered constructs: {ly['interpretation']}.\n")
    d = u["design"]
    a(f"Design: library 1 total_reads >= {d['min_reads_lib1']} ({d['n_lib1_filtered']} constructs); "
      f"low = rl <= {d['rl_q1']}, high = rl > {d['rl_q2']}; discovery A M = {d['A']['M']} "
      f"(high {d['A']['n_high']}), replicate B M = {d['B']['M']} (high {d['B']['n_high']}); "
      f"library-2 technical measurement of B: M = {d['B_lib2_technical_M']} (high {d.get('B_lib2_technical_n_high')}); "
      f"post hoc with library 2's own tertiles: {d.get('post_hoc_B_lib2_own_tertiles')}.\n")
    a("## Planning (tuner)\n")
    a("| scan | topology | candidates | testable frac | n_testable est | z thr | eps detectable |")
    a("|---|---|---|---|---|---|---|")
    for nm, p in u["planning"].items():
        if nm == "X6_choice":
            continue
        a(f"| {nm} | {p['topology']} | {p['candidates']} | {p['testable_fraction']} | {p['n_testable_est']} | "
          f"{p['z_threshold']} | {p['eps_detectable']} |")
    x6 = u["planning"]["X6_choice"]
    a(f"\nX6 (R/Y, k = 6) choice: W = {x6['W']} ({x6['rule']}); table {x6['table']}\n")
    a(f"G3 model: {u['g3_model']}\n")
    a("## Gates\n")
    a("| scan | G1 calls | G1 5% rate | G1 | G2 0.5x | G2 1x | G2 2x | G2 | G3 mean calls | G3 z99 | G3 |")
    a("|---|---|---|---|---|---|---|---|---|---|---|")
    for nm in ("P3", "P4"):
        g = u["scans"][nm]["gates"]
        rr = {r["mult"]: f"{r['n_recovered']}/{r['n_planted']}" for r in g["G2"]["rows"]}
        a(f"| {nm} | {g['G1']['n_calls']} | {g['G1']['rej_5pct']} | {'pass' if g['G1']['passed'] else 'FAIL'} | "
          f"{rr.get(0.5)} | {rr.get(1.0)} | {rr.get(2.0)} | {'pass' if g['G2']['passed'] else 'FAIL'} | "
          f"{g['G3']['mean_calls']} | {g['G3']['z99']} | {'pass' if g['G3']['passed'] else 'FAIL'} |")
    a(f"\nG5 determinism: {o.get('G5', 'not recorded in this file (see the full-run JSON)')}\n")
    a("## Scans\n")
    a("| scan | k | topology | n_testable | calls | verify pass | omnibus fail | dp fail | replicate pass | beyond G3 | full rule | WY calls | WY fold | device |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for nm, r in u["scans"].items():
        wy = r.get("wy") or {}
        a(f"| {nm} | {r['k']} | {r['topology']} | {r['n_testable']} | {r['n_calls']} | {r['n_verify_pass']} | "
          f"{r['n_verify_fail_omnibus']} | {r['n_verify_fail_dp']} | {r['n_rep_pass']} | {r['n_beyond_g3']} | "
          f"{r['n_full_rule']} | {wy.get('n_calls_wy')} | {wy.get('fold_vs_bonferroni')} | {r['device']} |")
    s = u["summary"]
    a("\n## ATG positive control (P3)\n")
    a(f"ATG called at {s['atg_called']} of 48 adjacent triples; full rule at {s['atg_full_rule']} of 48.\n")
    a("| frame (0 = in frame) | triples | called | full rule | median theta_diff |")
    a("|---|---|---|---|---|")
    for f, v in s["atg_by_frame"].items():
        a(f"| {f} | {v['n_triples']} | {v['called']} | {v['full_rule']} | {v['median_theta_diff']} |")
    a("\n| p | frame | called | full | z | theta_diff | rep z | rep | WY log10 p | verify | P(high) with ATG | without | n with | lib2 z (post hoc own tertiles) |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in s["atg_by_position"]:
        a(f"| {r['p']} | {r['frame']} | {r['called']} | {r['full_rule']} | {r['z']} | {r['theta_diff']} | {r['rep_z']} | "
          f"{r['rep_pass']} | {r['log10_p_wy']} | {r['verify_pass']} | {r['frac_high_with']} | {r['frac_high_without']} | {r['n_with']} | {r.get('tech_own_z')} |")
    for nm in u["scans"]:
        ss = s[nm]
        a(f"\n## {nm} grouping{' (EXPLORATORY)' if not u['scans'][nm]['primary'] else ''}\n")
        a(f"calls {ss['n_calls']} at {ss['n_position_sets']} position sets; ATG calls {ss['n_atg']}; overlapping ATG "
          f"{ss['n_overlap_atg']}; overlapping a stop only {ss['n_overlap_stop_only']}; full rule {ss['n_full_rule']}; "
          f"full rule and not overlapping ATG: {ss['n_full_rule_non_atg']}.\n")
        a(f"Top letter patterns (all calls): {ss['top_patterns']}\n")
        a(f"Top letter patterns (full rule): {ss['top_patterns_full_rule']}\n")
        a(f"Full-rule hits not overlapping an ATG ({len(ss['full_rule_non_atg'])}):\n")
        if nm == "P4":
            a("P4 calls with replicate and library-2 technical z (lib1 thresholds; post hoc lib2 own tertiles):\n")
            for x in u["scans"]["P4"]["hits"]:
                a(f"- {x['sites']} z {x['z']} theta_diff {x['theta_diff']} carried_by {x['carried_by']} rep z {x['rep_z']} "
                  f"(pass {x['rep_pass']}) verify {x['verify'].get('verify_pass')} beyondG3 {x['beyond_g3']} "
                  f"full {x['full_rule']} WY {x['log10_p_wy']} lib2 z {x['tech_z']} / post hoc {x.get('post_hoc_tech_own_z')}")
            a("")
        for x in ss["full_rule_non_atg"]:
            a(f"- {x['sites']} z {x['z']} rep z {x['rep_z']} carried by {x['carried_by']} overlaps {x['atg_or_stop_overlap']} WY {x['log10_p_wy']}")
        a(f"\nResidual calls after removing every ATG/stop overlap ({len(ss['residual_after_atg_stop'])}):\n")
        for x in ss["residual_after_atg_stop"][:60]:
            a(f"- {x['sites']} z {x['z']} verify {x['verify'].get('verify_pass')} (omnibus {x['verify'].get('omnibus_pass')}) "
              f"rep {x['rep_pass']} (z {x['rep_z']}) beyondG3 {x['beyond_g3']} full {x['full_rule']}")
    a("\n## k = 4: start-codon context (P4)\n")
    a(f"ATG + one other site among P4 calls: {s['P4_atg_context_counts']}\n")
    a(f"... passing the full rule: {s['P4_atg_context_full_counts']}\n")
    a("Notation: -3T = T three nt upstream of the A; +4G = G immediately after the G.\n")
    sp = o["spores"]
    a("## Arm 2: yeast spores\n")
    if "real" not in sp:
        a(f"{sp.get('status')}\n")
    else:
        a(f"{sp['M']} segregants x {sp['L']} markers ({sp['source']}); tetrads {sp['n_tetrads']} sizes "
          f"{sp['tetrad_size_counts']}; plates {sp['n_plates']}; clones {sp['clones']}; thinning {sp['thinning']['r2_max']} -> "
          f"{sp['thinning']['n_markers']} markers; cross tuples {sp['n_cross']}.\n")
        a(f"k = 2 cross-chromosome inflation: {sp['inflation_k2']}\n")
        a("| order | G1 calls (per rep) | G1 5% rate (per rep) | G1 | G2 0.5x | 1x | 2x | G2 | real calls | unflagged |")
        a("|---|---|---|---|---|---|---|---|---|---|")
        for k in ("2", "3"):
            rr = {r["mult"]: f"{r['n_recovered']}/{r['n_planted']}" for r in sp["G2"]["rows"] if str(r["k"]) == k}
            a(f"| {k} | {sp['G1'][k]['calls']} | {sp['G1'][k]['rate']} | {'pass' if sp['G1'][k]['passed'] else 'FAIL'} | "
              f"{rr[0.5]} | {rr[1.0]} | {rr[2.0]} | {'pass' if sp['G2']['by_order'][k]['passed'] else 'FAIL'} | "
              f"{sp['real'][k]['n_calls']} | {sp['real'][k]['n_unflagged']} |")
        a(f"\ntheta_80 medians: {[(r['k'], r['mult'], r['theta_80_median']) for r in sp['G2']['rows'] if r['mult'] == 1.0]}; "
          f"real k = 3 cross-chromosome 5% rate (sample): {sp['real']['3'].get('rate_5pct_sample')}\n")
        for k in ("2", "3"):
            a(f"k = {k} calls (first 40):\n")
            for x in sp["real"][k]["calls"][:40]:
                a(f"- chr {x['chrom']} pos {x['pos']} freq {x['freq']} z {r4(x['z'], 2)} log10 p_bonf "
                  f"{r4(x['log10_p_bonf'], 2)} flags {x['flags']}")
        ph = sp.get("post_hoc_one_per_tetrad")
        if ph:
            a(f"\n{ph['label']}: M = {ph['M']}; k = 2 calls {ph['2']['n_calls']} (depleted {ph['2']['n_depleted']}, "
              f"unflagged {ph['2']['n_unflagged']}); k = 3 calls {ph['3']['n_calls']} (depleted {ph['3']['n_depleted']}, "
              f"unflagged {ph['3']['n_unflagged']})\n")
            for k in ("2", "3"):
                for x in ph[k]["calls"][:20]:
                    a(f"- k = {k}: chr {x['chrom']} pos {x['pos']} z {r4(x['z'], 2)} log10 p_bonf {r4(x['log10_p_bonf'], 2)} flags {x['flags']}")
        a(f"\nDistorted markers (freq outside [0.4, 0.6]): {len(sp['distorted_markers'])}: {sp['distorted_markers'][:30]}\n")
    a("## Run\n")
    a(f"{o['run']}\n")
    a("## Notes (written after the results)\n")
    for t in NOTES_AFTER[1:]:
        a(f"- {t}")
    a("")
    a("## What was not checked\n")
    for t in o["not_checked"]:
        a(f"- {t}")
    a("")
    return "\n".join(L_)


NOT_CHECKED = [
    "Library 2 is the same constructs re-measured; its use is descriptive (technical), not an independent replicate.",
    "No model of uORF length or downstream in-frame stop codons (k > 4) was tested; ATG effects are pooled over stop context.",
    "Near-cognate starts (CTG, GTG, ACG, ...) were not singled out; they remain in the residual list.",
    "The G3 null includes only pairwise terms; residual k = 4 calls can come from real k = 3 effects combined non-linearly (e.g. ATG strength x context), which G3 does not model.",
    "verify reuses the discovery samples (not held out); replicate B is the held-out check.",
    "Exploratory scans (X4 stem, X6 R/Y) have no G2/G3 gates; their calls are not findings.",
    "Spore arm: coordinates of selection / mating loci are approximate and from memory; no replication half was used; tetrad (sibling) structure is kept in the primary scan (one-per-tetrad only for the k = 2 inflation check).",
    "Spore arm: within-chromosome tuples (linkage, crossover interference) were excluded, not analysed.",
]


NOTES_AFTER = [
    "Written after the full results were read (interpretation, not protocol).",
    "G3 fails at P3: labels simulated from the all-pairs logistic model give ~30 exact-Bonferroni k = 3 calls per scan. "
    "Likely cause (not tested): the fitted pair terms absorb the ATG effect (AT, TG) and the logistic link is not "
    "collapsible, so the marginal 3-site tables of the simulated labels carry 3-way contrast terms. The z99 cut "
    "(rule 4) is therefore the binding filter at k = 3; the non-ATG residual calls all fall below it.",
    "ATG by frame: out-of-frame upstream ATGs (frames 1, 2) are called at every position with theta_diff about -4; "
    "in-frame ATGs (frame 0) are called only at p <= 29 with smaller effects and not within ~20 nt of the reporter start, "
    "consistent with in-frame starts near the CDS giving an N-terminal extension rather than a uORF.",
    "k = 4: the only full-rule terms are a T at -3 relative to an upstream ATG (positive z: the ATG penalty is weaker "
    "with T at -3, i.e. a poor Kozak context); one -3A term has the opposite sign but fails verify. They reproduce in "
    "replicate B and in library 2 with its own tertiles (post hoc).",
    "Spore arm: cross-chromosome k = 2 lambda 1.35 is explained by tetrad (sibling) structure (1.00 with one spore per "
    "tetrad). The strongest k = 2 calls are a POSITIVE association of chr VI ~17 kb with chr X 26-180 kb that persists "
    "with one spore per tetrad; a positive cross-chromosome association looks like a marker placement or "
    "rearrangement issue rather than lethality (not checked). No depleted combination survives one spore per tetrad.",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--outdir", default=RESULTS_DIR)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--md-only", action="store_true")
    ap.add_argument("--skip-spores", action="store_true")
    ap.add_argument("--compare-g5", nargs=2, metavar=("JSON_T3", "JSON_T6"))
    ap.add_argument("--target", default=None)
    args = ap.parse_args()

    if args.compare_g5:
        a_, b_ = (json.load(open(p)) for p in args.compare_g5)
        a_.pop("G5", None)
        b_.pop("G5", None)
        diffs = []

        def _diff(x, y, path=""):
            if type(x) is not type(y):
                diffs.append(f"{path}: type")
            elif isinstance(x, dict):
                for kk in sorted(set(x) | set(y)):
                    if kk not in x or kk not in y:
                        diffs.append(f"{path}/{kk}: missing")
                    else:
                        _diff(x[kk], y[kk], f"{path}/{kk}")
            elif isinstance(x, list):
                if len(x) != len(y):
                    diffs.append(f"{path}: length {len(x)} vs {len(y)}")
                else:
                    for ii, (p_, q_) in enumerate(zip(x, y)):
                        _diff(p_, q_, f"{path}[{ii}]")
            elif x != y:
                diffs.append(f"{path}: {x} vs {y}")
        _diff(strip_timing(a_), strip_timing(b_))
        same = not diffs
        rec = dict(identical_excluding_timing=bool(same), files=[os.path.basename(os.path.dirname(p)) + "/" + os.path.basename(p) for p in args.compare_g5],
                   threads=[a_["run"]["threads"], b_["run"]["threads"]], differences=diffs[:20],
                   n_differences=len(diffs), passed=bool(same))
        print(json.dumps(rec))
        if args.target:
            t = json.load(open(args.target))
            t["G5"] = rec
            t["headline"] = headline(t)
            with open(args.target, "w") as f:
                json.dump(jclean(t), f, indent=1)
            with open(args.target[:-5] + ".md", "w") as f:
                f.write(render_md(t))
        return

    stem = "utr_spores_quick" if args.quick else "utr_spores"
    jpath = os.path.join(args.outdir, stem + ".json")
    mpath = os.path.join(args.outdir, stem + ".md")
    if args.md_only:
        o = json.load(open(jpath))
        with open(mpath, "w") as f:
            f.write(render_md(o))
        print("re-rendered", mpath)
        return
    omp = os.environ.get("OMP_NUM_THREADS")
    if args.threads is not None:
        nt = max(1, min(args.threads, MAX_THREADS))
    elif omp and omp.isdigit():
        nt = max(1, min(int(omp), MAX_THREADS))
    else:
        nt = MAX_THREADS
    R = Runner(args.device, nt)
    T0 = time.perf_counter()
    o = dict(quick=bool(args.quick), seed=args.seed)
    o["utr"] = arm_utr(args, R, args.quick)
    o["spores"] = arm_spores(args, R, args.quick) if not args.skip_spores else dict(status="skipped (--skip-spores)")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO).decode().strip()
    except Exception:
        commit = "unknown"
    o["run"] = dict(threads=nt, device_requested=args.device, n_scans=R.n_scans, n_cuda_scans=R.n_cuda,
                    n_cuda_permutation_scans=R.n_cuda_perm, device_reasons=dict(R.reasons),
                    hgsse_file=hgsse.__file__, hgsse_version=hgsse.__version__, commit=commit,
                    scan_seconds=r4(R.seconds, 1), gpu_lock_wait_seconds=r4(R.lock_wait, 1),
                    total_seconds=r4(time.perf_counter() - T0, 1))
    o["not_checked"] = NOT_CHECKED
    o["headline"] = headline(o)
    os.makedirs(args.outdir, exist_ok=True)
    with open(jpath, "w") as f:
        json.dump(jclean(o), f, indent=1)
    with open(mpath, "w") as f:
        f.write(render_md(jclean(o)))
    log(o["headline"])
    log(f"wrote {jpath}")


if __name__ == "__main__":
    main()
