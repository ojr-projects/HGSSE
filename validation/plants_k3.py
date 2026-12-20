#!/usr/bin/env python
"""M20: stratified three-way interaction scan on two plant diversity panels (Arabidopsis
thaliana, Atwell et al. 2010; Oryza sativa, Zhao et al. 2011).

Run from the repository root:

    .venv/bin/python validation/plants_k3.py            # full  -> results/plants_k3.{json,md}
    .venv/bin/python validation/plants_k3.py --quick    # quick -> results/plants_k3.quick.*
    .venv/bin/python validation/plants_k3.py --assemble-only

PRE-SPECIFIED PROTOCOL (fixed before any full scan was run; do not edit after the fact)
======================================================================================

Question.
  On two structured inbred plant diversity panels (199 Arabidopsis accessions; 413 rice
  lines), after stratifying on population structure and pruning within-strata LD, does
  HGSSE detect (Arm A) phenotype-free three-way marker interactions with full Tarone
  correction, or (Arm B) trait-associated pairwise (k=2) or three-way (k=3) interactions
  via stratified group contrast with a within-strata Westfall-Young permutation threshold?
  A clean null is an acceptable outcome; report it with the detectable effect size.

Data (strictly read-only; no downloads, no web).
  * Arabidopsis: /home/oliver/data/hgsse_pub_data/arabidopsis_atwell2010/
    - phenotype_published_raw.tsv (latin-1): 199 accessions x 107 traits.
    - call_method_75.tar.gz (streamed in Python, never unpacked into data/):
      call_method_75/call_method_75_TAIR9.csv (214,051 SNPs across chr 1-5; 0% missing,
      0% heterozygotes, 0 multiallelic SNPs on the 199 phenotyped accessions) and
      call_method_75/call_method_75_info.tsv (country/region metadata for reporting).
    - QC & encoding: keep biallelic SNPs with MAF >= 0.05 (204,599 SNPs). Binary uint8
      matrix (bit 1 = minor allele, alphabetical tie-break) plus stored (a0, a1) allele
      characters for hgsse.hits.verify. Missing policy: missing="error".
    - Strata: derived from genotypes on 10,000 evenly spaced MAF >= 0.05 SNPs using
      hgsse.strata.strata_from_pcs(ds_pca, n_pcs=2, method="bins", n_bins=2, min_size=15,
      seed=0), yielding 4 balanced PC1 x PC2 strata (sizes ~45-55).
  * Rice: /home/oliver/data/hgsse_pub_data/rice_44k_zhao2011/
    - RiceDiversity.44K.germplasm.csv (latin-1; title on line 0, header on line 1):
      413 lines, NSFTV.ID -> Sub-population (TRJ 97, TEJ 96, IND 87, ADMIX 62, AUS 57,
      AROMATIC 14).
    - RiceDiversity_44K_Phenotypes_34traits_PLINK.txt (latin-1): 413 lines (1:1 match).
    - RiceDiversity.44K.MSU6.Genotypes.csv.gz: 36,901 SNPs x 413 lines (chr 1-12),
      cross-checked against sativas413.{fam,map} in RiceDiversity.44K.MSU6.Genotypes_PLINK.zip
      (ignoring __MACOSX/ entries).
    - Missing & heterozygote handling: 0 SNPs have >2 homozygous alleles; overall missing
      ('0', 'N') = 4.34%, heterozygotes ('A/G', etc.) = 0.039%. All heterozygotes and
      '0'/'N' calls are coded as missing (-1). Keep biallelic SNPs with missing_rate <= 0.05,
      het_rate <= 0.05, and MAF >= 0.05 (25,060 SNPs). Stored as int8 in {0, 1, -1} (bit 1 =
      minor allele) plus (a0, a1) allele characters.
    - Arm A (CPU only) uses missing="complete_case" (no imputation; exact complete-case
      tables per stratum; min_stratum_size=20 drops AROMATIC n=14).
    - Arm B (GPU-accelerated WY permutations) uses missing="major" (missingness <= 5%
      after QC; complete_case is CPU-only); every called hit and top lead hit is re-scored
      on CPU with missing="complete_case" in G4.
    - Strata: published Sub-population labels from germplasm.csv.

Within-strata LD pruning (deterministic, BLAS-free).
  * Per chromosome, standardize columns within each stratum having n >= 20 (for Rice,
    impute stratum mean solely for the pruning r^2 computation).
  * Greedy left-to-right keep: drop candidate i if the size-weighted mean within-strata
    r^2 against any of the last window=200 kept markers on the same chromosome exceeds 0.2.
    Reductions use vectorized float64 np.sum (no BLAS GEMM; OPENBLAS_NUM_THREADS=1).
  * Marker sets:
    - Full mode:
        Arm A (k=3, tarone="full"): all Rice pruned markers (L ~ 1,322); Arabidopsis
          pruned set evenly thinned to L = 1,500.
        Arm B k=2: same as Arm A (Rice all pruned; Arabidopsis L = 1,500).
        Arm B k=3 (n_perm=1000): each pruned set evenly thinned to L = 1,000.
    - Quick mode (--quick):
        L_ARM_A = 400, L_ARM_B_K2 = 400, L_ARM_B_K3 = 250, n_perm = 100, wy_depth = 50,
        n_null = 10, power_reps = 20, 2 traits per panel.

Topologies.
  * k = 2: Topology.window(2, L - 1, max_rows=10**9) (assert count == C(L, 2)).
  * k = 3: Topology.split(blocks=(1, 2), inner_w=L - 1, gap_min=1, gap_max=None,
           max_rows=10**9) (assert count == C(L, 3); window(3, L-1) OOMs at large L).

Arm A (no phenotype, CPU only).
  * Stratified g2 at k = 3 with tarone="full", tarone_alpha=0.05, min_stratum_size=20,
    top_k=1000, device="cpu", n_threads=6, prune=True.
  * Calls: log10_p_exact_tarone_bonf <= log10(0.05) (also report testable Bonferroni).

Arm B (trait as contrast= with strata=, k = 2 and k = 3; binary traits preferred).
  * Arabidopsis (4 binary traits; quick = first 2):
      1. 168_Chlorosis 16     (binary, n=176, min_stratum_size=10)
      2. 176_Leaf roll 10     (binary, n=177, min_stratum_size=10)
      3. 32_<i>avrPphB</i>    (binary disease resistance, n=90, min_stratum_size=5)
      4. 35_<i>avrB</i>       (binary disease resistance, n=87, min_stratum_size=5)
  * Rice (2 binary + 1 ordinal disease resistance + 1 continuous FT; quick = #1 and #4):
      1. Awn presence               (binary, n=369, min_stratum_size=10)
      2. Leaf pubescence            (binary, n=288, min_stratum_size=8)
      3. Blast resistance           (ordinal 0-9, > median, n=385, min_stratum_size=10)
      4. Flowering time at Arkansas (continuous, > median, n=374, min_stratum_size=10)
    (Excluded binary traits: Seed color has only 8 ones; Pericarp color has only 1 stratum
    with >= 10 in both groups.)
  * Settings: fwer="permutation", n_perm=1000 (quick 100), perm_seed=2026, wy_depth=200
    (quick 50), top_k=500 (quick 100), device="auto" inside flock-wrapped subprocess.
    If boundary["flagged"] is True on a full run, re-run with wy_depth=1000, top_k=1000.
  * Primary call: log10_p_wy <= log10(0.05). Secondary (comparison only): exact Bonferroni
    log10_p_exact_testable_bonf <= log10(0.05) (known anti-conservative at k=2 for contrast
    within strata when strata differ in LD).

Gates (fixed thresholds; literal PASS/FAIL, no softening).
  G1 Null calibration: within-strata label permutations preserving stratum group counts.
     Traits: Arabidopsis 168_Chlorosis 16, Rice Awn presence, Rice Flowering time at
     Arkansas (quick: first two). N_NULL = 20 (quick 10) per trait at k=2 and k=3.
     PASS: separately for k=2 and k=3, pooled WY null rejections <= binom.ppf(0.95,
     N_NULL_TOTAL, 0.05). Exact-Bonferroni null rejections reported for comparison only.
  G2 Planted recovery: spike a pure three-way term beta_3 * s_i (s_i in {-1,+1},
     theta_diff = 8 * beta_3) into random 3-chromosome triples (within-stratum MAF >= 0.15)
     on real genotypes, solving per-stratum intercepts alpha_h by bisection to match exact
     observed stratum case counts n_{h,1}. Grid: beta_3 in (0.0, 0.4, 0.6, 0.8, 1.0, 1.2,
     1.5, 2.0, 2.5); R = 40 (quick 20) replicates/point. Also run one end-to-end full k=3
     GPU scan per design spiked at the first grid point reaching >= 80% power (else 2.0).
     PASS: power(beta_3=0) <= 0.15 AND max power >= 0.80 (finite 80%-power detectable
     effect) on every tested design, AND every end-to-end plant scan recovers the planted
     triple (WY-called at real scan threshold, correct sign).
  G3 Pruning (prune=True vs prune=False): both panels x Arm A (tarone="full", k=3) and
     Arm B (contrast+strata, k=3, L=1000 full / 250 quick), CPU 6 threads. Report timings,
     throughput, n_pruned (not reproducible run to run), pruned share, and speedup.
     PASS: bit-identical outputs (n_evaluated, n_testable, n_unidentifiable,
     n_testable_tarone [Arm A], truncated, rank, loci, score, log10_p_exact,
     log10_p_exact_tarone_bonf [Arm A]) on all 4 designs.
  G4 Robustness of hits: leave-one-stratum-out (LOSO) and hgsse.hits.verify (n_boot=200)
     on every called hit (Arm A Tarone-sig clumps; Arm B WY-sig clumps at k=2,3); when 0
     hits are called, exercise on top 3 lead clumps diagnostically. Also re-score Rice
     Arm B hits with missing="complete_case" on CPU, and fit BLAS-free within-stratum
     continuous OLS for Rice median-split traits.
     PASS: every called hit keeps the same sign in all LOSO folds and passes verify
     (omni_status == "ok"; for Arm A dp_confirmed; for Arm B dp_frac_kept == 1.0).
     With 0 called hits, marked "PASS (0 called hits; exercised on top lead hits)".
  G5 Determinism: OMP_NUM_THREADS=3 vs 6 (OPENBLAS_NUM_THREADS=1), ignoring only timings,
     n_pruned, and n_threads, covering Arabidopsis PCA strata + LD pruning, Arm A (Rice
     complete_case, L=200), and Arm B (k=2 and k=3, L=200, n_perm=30, wy_depth=50, both
     panels). PASS: 0 differences across all checks.

Resources: <= 6 CPU threads; <= 15 GB RAM; every GPU scan wrapped in
  flock /tmp/claude-1000/s/340738835001/scratchpad/gpu.lock
held per scan subprocess.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "6")
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tarfile  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
import zipfile  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from math import comb  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))

import hgsse  # noqa: E402

RESULTS_DIR = os.path.join(HERE, "results")
CACHE_DIR = os.path.join(HERE, "cache", "plants_k3")
PREP_DIR = os.path.join(CACHE_DIR, "prep")
SCRATCH = "/tmp/claude-1000/s/340738835001/scratchpad"
GPU_LOCK = os.path.join(SCRATCH, "gpu.lock")

ARAB_DIR = "/home/oliver/data/hgsse_pub_data/arabidopsis_atwell2010"
RICE_DIR = "/home/oliver/data/hgsse_pub_data/rice_44k_zhao2011"

ALPHA = 0.05
LOG_ALPHA = math.log10(ALPHA)
MIN_MAF = 0.05
LD_R2_THR = 0.2
LD_WINDOW = 200
CLUMP_BP = 100_000
PERM_SEED = 2026
NULL_SEED = 2020
POWER_SEED = 2021
MAX_THREADS = 6
MAX_CLUMPS_JSON = 20
TOP_LEAD_DIAG = 3
QUANTILES = [0.0, 0.01, 0.05, 0.1, 0.5, 1.0]
POWER_BETAS = (0.0, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5)
ARM_A_MIN_STRATUM = 20
RERUN_DEPTH = 1000

ARAB_TRAITS = [
    dict(key="chl16", col="168_Chlorosis 16", kind="binary", min_stratum=10),
    dict(key="leafroll10", col="176_Leaf roll 10", kind="binary", min_stratum=10),
    dict(key="avrpphb", col="32_<i>avrPphB</i>", kind="binary", min_stratum=5),
    dict(key="avrb", col="35_<i>avrB</i>", kind="binary", min_stratum=5),
]
RICE_TRAITS = [
    dict(key="awn", col="Awn presence", kind="binary", min_stratum=10),
    dict(key="leafpub", col="Leaf pubescence", kind="binary", min_stratum=8),
    dict(key="blast", col="Blast resistance", kind="ordinal_median", min_stratum=10),
    dict(key="ft_ark", col="Flowering time at Arkansas", kind="continuous_median", min_stratum=10),
]

G1_TRAITS = [("arab", "chl16"), ("rice", "awn"), ("rice", "ft_ark")]
G2_TRAITS = [("arab", "chl16"), ("rice", "awn"), ("rice", "ft_ark")]

FULL_CFG = dict(
    L_arm_a=1500,        # Rice uses all pruned (~1,322) when pruned < 1,500
    L_arm_b_k2=1500,     # Rice uses all pruned (~1,322)
    L_arm_b_k3=1000,
    n_perm=1000,
    wy_depth=200,
    top_k=500,
    arm_a_top_k=1000,
    n_null=20,
    power_reps=40,
    arab_traits=["chl16", "leafroll10", "avrpphb", "avrb"],
    rice_traits=["awn", "leafpub", "blast", "ft_ark"],
    g1_traits=[("arab", "chl16"), ("rice", "awn"), ("rice", "ft_ark")],
    g2_traits=[("arab", "chl16"), ("rice", "awn"), ("rice", "ft_ark")],
    n_boot_verify=200,
)
QUICK_CFG = dict(
    L_arm_a=400,
    L_arm_b_k2=400,
    L_arm_b_k3=250,
    n_perm=100,
    wy_depth=50,
    top_k=100,
    arm_a_top_k=200,
    n_null=10,
    power_reps=20,
    arab_traits=["chl16", "leafroll10"],
    rice_traits=["awn", "ft_ark"],
    g1_traits=[("arab", "chl16"), ("rice", "awn")],
    g2_traits=[("arab", "chl16"), ("rice", "awn")],
    n_boot_verify=100,
)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def jclean(x):
    if isinstance(x, dict):
        return {str(k): jclean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jclean(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jclean(x.tolist())
    return x


def _fl(x):
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _quiet():
    cm = warnings.catch_warnings()
    return cm


def _cholesky_solve_spd(M: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fixed-order Cholesky solve for small SPD systems without calling BLAS/LAPACK."""
    p = M.shape[0]
    L = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        for j in range(i):
            L[i, j] = (M[i, j] - float(np.sum(L[i, :j] * L[j, :j]))) / L[j, j]
        diag = M[i, i] - float(np.sum(L[i, :i] * L[i, :i]))
        if diag <= 0.0:
            raise np.linalg.LinAlgError("matrix not SPD")
        L[i, i] = math.sqrt(diag)
    y = np.zeros(p, dtype=np.float64)
    for i in range(p):
        y[i] = (b[i] - float(np.sum(L[i, :i] * y[:i]))) / L[i, i]
    x = np.zeros(p, dtype=np.float64)
    for i in range(p - 1, -1, -1):
        x[i] = (y[i] - float(np.sum(L[i + 1:, i] * x[i + 1:]))) / L[i, i]
    return x


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =======================================================================================
# LD pruning (deterministic, BLAS-free, circular-buffer vectorized)
# =======================================================================================

def ld_prune_within_strata(
    G: np.ndarray,
    chrom: np.ndarray,
    strata: np.ndarray,
    r2_thr: float = LD_R2_THR,
    window: int = LD_WINDOW,
    min_stratum_size: int = 20,
) -> np.ndarray:
    """Greedy left-to-right within-chromosome, within-strata LD pruning.

    Uses fixed-order float64 np.sum over a circular buffer of the last `window` kept
    markers per stratum (zero BLAS GEMM calls, bit-identical at any thread count).
    For Rice missing entries (G < 0), imputes stratum mean solely for r^2 pruning.
    """
    u_st = [s for s in np.unique(strata) if int(np.sum(strata == s)) >= min_stratum_size]
    st_masks = [strata == s for s in u_st]
    weights = np.array([float(m.sum()) for m in st_masks], dtype=np.float64)
    kept_global = []

    for ch in np.unique(chrom):
        cidx = np.flatnonzero(chrom == ch)
        n_c = len(cidx)
        if n_c == 0:
            continue
        Gc = G[:, cidx]
        # Precompute per-stratum circular buffers and raw standardized columns
        bufs = []
        poly_bufs = []
        sub_list = []
        poly_list = []
        n_s_list = []
        for m in st_masks:
            sub = Gc[m].astype(np.float64, copy=True)
            n_s = sub.shape[0]
            miss = sub < 0
            if miss.any():
                obs = ~miss
                cnt = obs.sum(axis=0)
                svals = np.where(obs, sub, 0.0).sum(axis=0)
                mu = np.where(cnt > 0, svals / np.maximum(cnt, 1), 0.0)
                sub = np.where(miss, mu[None, :], sub)
            mu2 = sub.mean(axis=0)
            sub -= mu2[None, :]
            sd = np.sqrt(np.mean(sub * sub, axis=0))
            poly = sd > 1e-12
            inv_sd = np.where(poly, 1.0 / np.where(poly, sd, 1.0), 0.0)
            sub *= inv_sd[None, :]
            sub_list.append(sub)
            poly_list.append(poly)
            bufs.append(np.zeros((n_s, window), dtype=np.float64))
            poly_bufs.append(np.zeros(window, dtype=bool))
            n_s_list.append(float(n_s))

        n_kept = 0
        ch_kept = []
        n_st = len(st_masks)
        for i in range(n_c):
            if n_kept > 0:
                wlen = min(n_kept, window)
                num = np.zeros(wlen, dtype=np.float64)
                den = np.zeros(wlen, dtype=np.float64)
                for si in range(n_st):
                    if not poly_list[si][i]:
                        continue
                    pb = poly_bufs[si][:wlen]
                    if not pb.any():
                        continue
                    col_i = sub_list[si][:, i]
                    # Fixed-order sum over samples (no BLAS GEMM)
                    r = np.sum(bufs[si][:, :wlen] * col_i[:, None], axis=0) / n_s_list[si]
                    w = weights[si]
                    num += np.where(pb, w * (r * r), 0.0)
                    den += np.where(pb, w, 0.0)
                ok_den = den > 0.0
                if ok_den.any():
                    r2 = np.where(ok_den, num / np.where(ok_den, den, 1.0), 0.0)
                    if float(r2.max()) > r2_thr:
                        continue
            slot = n_kept % window
            for si in range(n_st):
                bufs[si][:, slot] = sub_list[si][:, i]
                poly_bufs[si][slot] = poly_list[si][i]
            ch_kept.append(i)
            n_kept += 1
        kept_global.extend(cidx[ch_kept].tolist())
    return np.array(kept_global, dtype=np.int64)


# =======================================================================================
# Data preparation & caching
# =======================================================================================

def _encode_trait_list(ids, pheno_rows, pheno_hdr, id_col, trait_defs, strata):
    id_to_row = {r[id_col].strip(): r for r in pheno_rows}
    out = {}
    for td in trait_defs:
        j = pheno_hdr.index(td["col"])
        vals = np.full(len(ids), np.nan, dtype=np.float64)
        for i, sid in enumerate(ids):
            r = id_to_row[sid]
            s = r[j].strip() if j < len(r) else ""
            if s not in ("", "NA", "NaN", "nan", "-9"):
                vals[i] = float(s)
        valid = np.isfinite(vals)
        if td["kind"] == "binary":
            y_all = np.where(valid, (vals > 0.5).astype(np.int64), -1)
            cut = 0.5
        else:
            cut = float(np.median(vals[valid]))
            y_all = np.where(valid, (vals > cut).astype(np.int64), -1)
        by_s = {}
        for s in np.unique(strata):
            ms = valid & (strata == s)
            by_s[str(int(s))] = [int(np.sum(y_all[ms] == 0)), int(np.sum(y_all[ms] == 1))]
        out[td["key"]] = dict(
            meta=dict(
                key=td["key"],
                col=td["col"],
                kind=td["kind"],
                min_stratum=td["min_stratum"],
                n_valid=int(valid.sum()),
                n_zero=int(np.sum(y_all[valid] == 0)),
                n_one=int(np.sum(y_all[valid] == 1)),
                cutoff=cut,
                by_stratum_0_1=by_s,
            ),
            raw=vals,
            y=y_all,
            valid=valid,
        )
    return out


def prepare_arabidopsis(force: bool = False):
    os.makedirs(PREP_DIR, exist_ok=True)
    npz_path = os.path.join(PREP_DIR, "arabidopsis.npz")
    meta_path = os.path.join(PREP_DIR, "arabidopsis.json")
    if os.path.exists(npz_path) and os.path.exists(meta_path) and not force:
        z = np.load(npz_path, allow_pickle=False)
        return dict(z), json.load(open(meta_path))

    t0 = time.perf_counter()
    with open(os.path.join(ARAB_DIR, "phenotype_published_raw.tsv"), encoding="latin-1") as f:
        prows = [ln.rstrip("\n").split("\t") for ln in f if ln.strip()]
    phdr, pdata = prows[0], prows[1:]
    eco_ids = [r[0].strip() for r in pdata]
    M = len(eco_ids)

    tar_path = os.path.join(ARAB_DIR, "call_method_75.tar.gz")
    n_snps_raw = 0
    n_multi = 0
    n_miss_cells = 0
    n_het_cells = 0
    ch_list, pos_list, a0_list, a1_list, cols = [], [], [], [], []
    eco_country = {}
    with tarfile.open(tar_path, "r:gz") as tf:
        info_f = tf.extractfile("call_method_75/call_method_75_info.tsv")
        ilines = info_f.read().decode("latin-1").splitlines()
        ih = ilines[0].split("\t")
        ie, ic = ih.index("ecotype_id"), ih.index("country")
        for ln in ilines[1:]:
            p = ln.split("\t")
            if len(p) > max(ie, ic):
                eco_country[p[ie].strip()] = p[ic].strip()
        gf = tf.extractfile("call_method_75/call_method_75_TAIR9.csv")
        _ = gf.readline()
        l1 = gf.readline().decode("latin-1").rstrip("\n").split(",")
        geno_eco = l1[2:]
        col_map = [geno_eco.index(e) + 2 for e in eco_ids]
        valid_bases = {"A", "C", "G", "T"}
        for raw_ln in gf:
            n_snps_raw += 1
            p = raw_ln.decode("latin-1").rstrip("\n").split(",")
            vals = [p[c] for c in col_map]
            u = sorted(set(vals))
            if any(v not in valid_bases for v in u):
                for v in vals:
                    if v not in valid_bases:
                        if "/" in v:
                            n_het_cells += 1
                        else:
                            n_miss_cells += 1
                bases = sorted(v for v in u if v in valid_bases)
                if len(bases) > 2:
                    n_multi += 1
                continue
            if len(u) > 2:
                n_multi += 1
                continue
            if len(u) < 2:
                continue
            # Ensure bit 1 = minor allele (alphabetical tie-break: u[0] major, u[1] minor)
            c0 = vals.count(u[0])
            c1 = M - c0
            if c1 > c0:
                maj, mn = u[1], u[0]
                cnt_min = c0
            else:
                maj, mn = u[0], u[1]
                cnt_min = c1
            if cnt_min / M < MIN_MAF:
                continue
            arr = np.fromiter((1 if v == mn else 0 for v in vals), dtype=np.uint8, count=M)
            ch_list.append(int(p[0]))
            pos_list.append(int(p[1]))
            a0_list.append(ord(maj))
            a1_list.append(ord(mn))
            cols.append(arr)

    G = np.ascontiguousarray(np.column_stack(cols), dtype=np.uint8)
    chrom = np.array(ch_list, dtype=np.int64)
    pos = np.array(pos_list, dtype=np.int64)
    a0 = np.array(a0_list, dtype=np.uint8)
    a1 = np.array(a1_list, dtype=np.uint8)

    # PCA strata on 10,000 evenly spaced MAF >= 0.05 SNPs
    pca_idx = np.linspace(0, G.shape[1] - 1, min(10_000, G.shape[1]), dtype=int)
    with _quiet():
        warnings.simplefilter("ignore")
        ds_pca = hgsse.Dataset.from_numpy(
            np.ascontiguousarray(G[:, pca_idx]), alphabet="binary", missing="error",
            min_maf=MIN_MAF, compact=False
        )
        pc_st = hgsse.strata.strata_from_pcs(
            ds_pca, n_pcs=2, method="bins", n_bins=2, min_size=15, seed=0
        )
    strata = np.asarray(pc_st.labels, dtype=np.int64)
    strata_names = [str(x) for x in pc_st.names]
    strata_desc = {}
    for k_id in sorted(np.unique(strata).tolist()):
        cs = Counter(eco_country.get(eco_ids[i], "?") for i in range(M) if strata[i] == k_id)
        strata_desc[str(k_id)] = dict(
            name=strata_names[k_id] if k_id < len(strata_names) else str(k_id),
            n=int(np.sum(strata == k_id)),
            top_countries=cs.most_common(4),
        )

    # Within-strata LD pruning (r^2 <= 0.2, window=200)
    t_ld = time.perf_counter()
    pruned_idx = ld_prune_within_strata(G, chrom, strata, r2_thr=LD_R2_THR, window=LD_WINDOW)
    ld_sec = time.perf_counter() - t_ld

    # Diagnostic k=2 lambda_q95 unstratified vs stratified on 1,000 pruned SNPs
    ev_idx = pruned_idx[np.linspace(0, len(pruned_idx) - 1, min(1000, len(pruned_idx)), dtype=int)]
    with _quiet():
        warnings.simplefilter("ignore")
        ds_ev = hgsse.Dataset.from_numpy(
            np.ascontiguousarray(G[:, ev_idx]), alphabet="binary", missing="error",
            min_maf=MIN_MAF, compact=False
        )
        topo2 = hgsse.Topology.window(2, ds_ev.L - 1)
        r_un = hgsse.scan(ds_ev, topo2, histogram=True, top_k=5, device="cpu", n_threads=MAX_THREADS)
        r_st = hgsse.scan(ds_ev, topo2, strata=strata, min_stratum_size=20, histogram=True,
                          top_k=5, device="cpu", n_threads=MAX_THREADS)

    traits_enc = _encode_trait_list(eco_ids, pdata, phdr, 0, ARAB_TRAITS, strata)

    save_dict = dict(
        G=G[:, pruned_idx].astype(np.int8),
        chrom=chrom[pruned_idx],
        pos=pos[pruned_idx],
        a0=a0[pruned_idx],
        a1=a1[pruned_idx],
        strata=strata,
        pca_sample=G[:, pca_idx].astype(np.uint8),
        eco_ids=np.array(eco_ids),
    )
    for k, v in traits_enc.items():
        save_dict[f"tr_raw_{k}"] = v["raw"]
        save_dict[f"tr_y_{k}"] = v["y"]
    np.savez_compressed(npz_path, **save_dict)

    meta = dict(
        panel="arab",
        name="Arabidopsis thaliana (Atwell et al. 2010)",
        M=M,
        L_raw=n_snps_raw,
        L_qc=int(G.shape[1]),
        L_pruned=int(len(pruned_idx)),
        n_multiallelic=n_multi,
        n_miss_cells=n_miss_cells,
        n_het_cells=n_het_cells,
        missing_rate=float(n_miss_cells / max(n_snps_raw * M, 1)),
        het_rate=float(n_het_cells / max(n_snps_raw * M, 1)),
        chrom_counts_pruned={str(int(c)): int(n) for c, n in zip(*np.unique(chrom[pruned_idx], return_counts=True))},
        strata_method="hgsse.strata.strata_from_pcs(n_pcs=2, method='bins', n_bins=2, min_size=15, seed=0) on 10,000 evenly spaced MAF>=0.05 SNPs",
        strata_desc=strata_desc,
        k2_diag_L=int(len(ev_idx)),
        k2_lq95_unstratified=_fl(r_un.lambda_q95),
        k2_lq95_stratified=_fl(r_st.lambda_q95),
        ld_prune_rule=f"within-strata size-weighted r^2 <= {LD_R2_THR}, window={LD_WINDOW}, per chromosome",
        ld_prune_seconds=round(ld_sec, 2),
        traits={k: v["meta"] for k, v in traits_enc.items()},
        prep_seconds=round(time.perf_counter() - t0, 2),
    )
    with open(meta_path, "w") as f:
        json.dump(jclean(meta), f, indent=1)
    log(f"Prepared Arabidopsis: M={M}, L_raw={n_snps_raw}, L_qc={G.shape[1]}, L_pruned={len(pruned_idx)}, "
        f"k2 lq95 {r_un.lambda_q95:.2f}->{r_st.lambda_q95:.2f} ({meta['prep_seconds']}s)")
    return save_dict, meta


def prepare_rice(force: bool = False):
    os.makedirs(PREP_DIR, exist_ok=True)
    npz_path = os.path.join(PREP_DIR, "rice.npz")
    meta_path = os.path.join(PREP_DIR, "rice.json")
    if os.path.exists(npz_path) and os.path.exists(meta_path) and not force:
        z = np.load(npz_path, allow_pickle=False)
        return dict(z), json.load(open(meta_path))

    t0 = time.perf_counter()
    with open(os.path.join(RICE_DIR, "RiceDiversity.44K.germplasm.csv"), encoding="latin-1") as f:
        gr = list(csv.reader(f))
    g_rows = [r for r in gr[2:] if len(r) >= 8 and r[2].strip()]
    nsftv_to_sp = {r[2].strip(): r[7].strip() for r in g_rows}

    with open(os.path.join(RICE_DIR, "RiceDiversity_44K_Phenotypes_34traits_PLINK.txt"), encoding="latin-1") as f:
        pr = [ln.rstrip("\n").split("\t") for ln in f if ln.strip()]
    phdr, pdata = pr[0], pr[1:]

    # Cross-check PLINK zip (ignore __MACOSX/ entries)
    plink_check = {}
    with zipfile.ZipFile(os.path.join(RICE_DIR, "RiceDiversity.44K.MSU6.Genotypes_PLINK.zip")) as zf:
        for zi in zf.infolist():
            if zi.filename.startswith("__MACOSX/") or os.path.basename(zi.filename).startswith("._"):
                continue
            if zi.filename.endswith(".fam"):
                fam_ids = [ln.split()[1] for ln in zf.read(zi).decode("latin-1").splitlines() if ln.strip()]
                plink_check["fam_n"] = len(fam_ids)
                plink_check["fam_ids"] = set(fam_ids)
            elif zi.filename.endswith(".map"):
                map_lines = [ln.split() for ln in zf.read(zi).decode("latin-1").splitlines() if ln.strip()]
                plink_check["map_n"] = len(map_lines)

    snps_raw_cnt = 0
    n_multi = 0
    n_miss_cells = 0
    n_het_cells = 0
    ch_list, pos_list, a0_list, a1_list, cols = [], [], [], [], []
    base_set = {"A", "C", "G", "T"}
    with gzip.open(os.path.join(RICE_DIR, "RiceDiversity.44K.MSU6.Genotypes.csv.gz"), "rt") as f:
        gh = f.readline().rstrip("\n").split(",")
        ids = [s.replace("NSFTV_", "").strip() for s in gh[3:]]
        M = len(ids)
        for ln in f:
            snps_raw_cnt += 1
            p = ln.rstrip("\n").split(",")
            vals = p[3:]
            c = Counter(vals)
            n_m = c.get("0", 0) + c.get("N", 0) + c.get("NA", 0) + c.get("", 0)
            n_h = sum(v for k, v in c.items() if "/" in k or (len(k) == 1 and k not in "ACGTN0"))
            n_miss_cells += n_m
            n_het_cells += n_h
            alleles = sorted(k for k in c if k in base_set)
            if len(alleles) > 2:
                n_multi += 1
                continue
            if len(alleles) < 2:
                continue
            if (n_m + n_h) / M > 0.05 or n_h / M > 0.05:
                continue
            c0, c1 = c[alleles[0]], c[alleles[1]]
            obs = c0 + c1
            if obs == 0:
                continue
            if c1 > c0:
                maj, mn = alleles[1], alleles[0]
                cnt_min = c0
            else:
                maj, mn = alleles[0], alleles[1]
                cnt_min = c1
            if cnt_min / obs < MIN_MAF:
                continue
            arr = np.full(M, -1, dtype=np.int8)
            for i, v in enumerate(vals):
                if v == maj:
                    arr[i] = 0
                elif v == mn:
                    arr[i] = 1
            ch_list.append(int(p[1]))
            pos_list.append(int(p[2]))
            a0_list.append(ord(maj))
            a1_list.append(ord(mn))
            cols.append(arr)

    G = np.ascontiguousarray(np.column_stack(cols), dtype=np.int8)
    chrom = np.array(ch_list, dtype=np.int64)
    pos = np.array(pos_list, dtype=np.int64)
    a0 = np.array(a0_list, dtype=np.uint8)
    a1 = np.array(a1_list, dtype=np.uint8)

    sp_labels = [nsftv_to_sp[x] for x in ids]
    sp_names = sorted(set(sp_labels))
    sp_map = {nm: i for i, nm in enumerate(sp_names)}
    strata = np.array([sp_map[x] for x in sp_labels], dtype=np.int64)
    strata_desc = {
        str(i): dict(name=nm, n=int(np.sum(strata == i))) for i, nm in enumerate(sp_names)
    }

    plink_ok = dict(
        fam_n=plink_check.get("fam_n"),
        map_n=plink_check.get("map_n"),
        ids_match_fam=bool(set(ids) == plink_check.get("fam_ids", set())),
        snps_match_map=bool(snps_raw_cnt == plink_check.get("map_n")),
    )

    t_ld = time.perf_counter()
    pruned_idx = ld_prune_within_strata(G, chrom, strata, r2_thr=LD_R2_THR, window=LD_WINDOW)
    ld_sec = time.perf_counter() - t_ld

    ev_idx = pruned_idx
    with _quiet():
        warnings.simplefilter("ignore")
        ds_ev = hgsse.Dataset.from_numpy(
            np.ascontiguousarray(G[:, ev_idx]), alphabet="binary", missing="complete_case",
            min_maf=MIN_MAF, compact=False
        )
        topo2 = hgsse.Topology.window(2, ds_ev.L - 1)
        r_un = hgsse.scan(ds_ev, topo2, histogram=True, top_k=5, device="cpu", n_threads=MAX_THREADS)
        r_st = hgsse.scan(ds_ev, topo2, strata=strata, min_stratum_size=20, histogram=True,
                          top_k=5, device="cpu", n_threads=MAX_THREADS)

    traits_enc = _encode_trait_list(ids, pdata, phdr, 1, RICE_TRAITS, strata)

    # Document excluded binary traits
    excluded_binary = {}
    for nm in ("Seed color ", "Pericarp color"):
        j = phdr.index(nm)
        id_to_row = {r[1].strip(): r for r in pdata}
        by_s = defaultdict(Counter)
        tot = Counter()
        for i, sid in enumerate(ids):
            s = id_to_row[sid][j].strip()
            if s not in ("", "NA", "-9"):
                by_s[sp_labels[i]][s] += 1
                tot[s] += 1
        excluded_binary[nm.strip()] = dict(total=dict(tot), by_subpop={k: dict(v) for k, v in sorted(by_s.items())})

    save_dict = dict(
        G=G[:, pruned_idx],
        chrom=chrom[pruned_idx],
        pos=pos[pruned_idx],
        a0=a0[pruned_idx],
        a1=a1[pruned_idx],
        strata=strata,
        strata_names=np.array(sp_names),
        line_ids=np.array(ids),
    )
    for k, v in traits_enc.items():
        save_dict[f"tr_raw_{k}"] = v["raw"]
        save_dict[f"tr_y_{k}"] = v["y"]
    np.savez_compressed(npz_path, **save_dict)

    meta = dict(
        panel="rice",
        name="Oryza sativa 44K (Zhao et al. 2011)",
        M=M,
        L_raw=snps_raw_cnt,
        L_qc=int(G.shape[1]),
        L_pruned=int(len(pruned_idx)),
        n_multiallelic=n_multi,
        n_miss_cells=n_miss_cells,
        n_het_cells=n_het_cells,
        missing_rate=float(n_miss_cells / max(snps_raw_cnt * M, 1)),
        het_rate=float(n_het_cells / max(snps_raw_cnt * M, 1)),
        chrom_counts_pruned={str(int(c)): int(n) for c, n in zip(*np.unique(chrom[pruned_idx], return_counts=True))},
        plink_crosscheck=plink_ok,
        strata_method="Published Sub-population labels from RiceDiversity.44K.germplasm.csv",
        strata_desc=strata_desc,
        k2_diag_L=int(len(ev_idx)),
        k2_lq95_unstratified=_fl(r_un.lambda_q95),
        k2_lq95_stratified=_fl(r_st.lambda_q95),
        ld_prune_rule=f"within-strata size-weighted r^2 <= {LD_R2_THR}, window={LD_WINDOW}, per chromosome (stratum-mean imputed for r^2 only)",
        ld_prune_seconds=round(ld_sec, 2),
        traits={k: v["meta"] for k, v in traits_enc.items()},
        excluded_binary_traits=excluded_binary,
        prep_seconds=round(time.perf_counter() - t0, 2),
    )
    with open(meta_path, "w") as f:
        json.dump(jclean(meta), f, indent=1)
    log(f"Prepared Rice: M={M}, L_raw={snps_raw_cnt}, L_qc={G.shape[1]}, L_pruned={len(pruned_idx)}, "
        f"k2 lq95 {r_un.lambda_q95:.2f}->{r_st.lambda_q95:.2f} ({meta['prep_seconds']}s)")
    return save_dict, meta


def load_panel(panel: str):
    if panel == "arab":
        return prepare_arabidopsis(force=False)
    if panel == "rice":
        return prepare_rice(force=False)
    raise ValueError(panel)


# =======================================================================================
# Topology, clumping, datasets
# =======================================================================================

def make_topology(k: int, L: int):
    if k == 2:
        t = hgsse.Topology.window(2, L - 1, max_rows=10**9)
    elif k == 3:
        t = hgsse.Topology.split(blocks=(1, 2), inner_w=L - 1, gap_min=1, gap_max=None, max_rows=10**9)
    else:
        raise ValueError(k)
    if t.count(L, 1) != comb(L, k):
        raise RuntimeError(f"topology count mismatch at k={k}, L={L}")
    return t


def marker_subset(L_pruned: int, target_L: int) -> np.ndarray:
    if L_pruned <= target_L:
        return np.arange(L_pruned, dtype=np.int64)
    return np.linspace(0, L_pruned - 1, target_L, dtype=np.int64)


def make_ds(G: np.ndarray, missing: str, min_maf: float = MIN_MAF):
    with _quiet():
        warnings.simplefilter("ignore")
        return hgsse.Dataset.from_numpy(
            np.ascontiguousarray(G), alphabet="binary", reduction="native",
            missing=missing, min_maf=min_maf, compact=False
        )


def tuple_chrom_class(loci: np.ndarray, chrom: np.ndarray) -> np.ndarray:
    if len(loci) == 0:
        return np.zeros(0, dtype=np.int64)
    c = chrom[np.asarray(loci, dtype=np.int64)]
    s = np.sort(c, axis=1)
    k = s.shape[1]
    cls = np.ones(len(s), dtype=np.int64)
    for j in range(1, k):
        cls += (s[:, j] != s[:, j - 1]).astype(np.int64)
    return cls


def clump_tuples(loci: np.ndarray, chrom: np.ndarray, pos: np.ndarray, window: int = CLUMP_BP):
    loci = np.sort(np.asarray(loci, dtype=np.int64), axis=1)
    n, k = loci.shape
    is_index = np.zeros(n, dtype=bool)
    clump_id = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return is_index, clump_id
    C = chrom[loci]
    P = pos[loci]
    IC = np.empty((n, k), dtype=np.int64)
    IP = np.empty((n, k), dtype=np.int64)
    m = 0
    for i in range(n):
        if m:
            hit = np.flatnonzero(
                np.all(IC[:m] == C[i], axis=1) & np.all(np.abs(IP[:m] - P[i]) <= window, axis=1)
            )
            if len(hit):
                clump_id[i] = int(hit[0])
                continue
        is_index[i] = True
        clump_id[i] = m
        IC[m], IP[m] = C[i], P[i]
        m += 1
    return is_index, clump_id


def permute_within_strata(y: np.ndarray, strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = y.copy()
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        out[idx] = y[rng.permutation(idx)]
    return out


def _screened_stat_from_hits(h, depth: int) -> float:
    le = np.asarray(h.log10_p_exact, dtype=np.float64)[:depth]
    la = np.asarray(h.log10_p_contrast, dtype=np.float64)[:depth]
    st = np.where(np.isfinite(le), le, la)
    return float(min(np.min(st), 0.0)) if st.size else 0.0


def _quantiles(arr: np.ndarray, qs=QUANTILES):
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return {}
    vals = np.quantile(a, qs)
    return {f"{q:g}": _fl(v) for q, v in zip(qs, vals)}


def _unit_dir(mode: str) -> str:
    d = os.path.join(CACHE_DIR, mode)
    os.makedirs(d, exist_ok=True)
    return d


def _run_gpu_worker(args_list: list[str]) -> None:
    cmd = ["flock", GPU_LOCK, sys.executable, os.path.abspath(__file__), "--worker"] + args_list
    env = dict(os.environ, OMP_NUM_THREADS=str(MAX_THREADS), OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    subprocess.run(cmd, check=True, cwd=REPO, env=env)


# =======================================================================================
# Arm A (phenotype-free, CPU only, tarone="full")
# =======================================================================================

def run_arm_a(panel: str, mode: str, cfg: dict, threads: int):
    ud = _unit_dir(mode)
    jpath = os.path.join(ud, f"arm_a_{panel}.json")
    npath = os.path.join(ud, f"arm_a_{panel}.npz")
    if os.path.exists(jpath) and os.path.exists(npath):
        return json.load(open(jpath)), dict(np.load(npath, allow_pickle=False))

    data, pmeta = load_panel(panel)
    idx = marker_subset(data["G"].shape[1], cfg["L_arm_a"])
    G = np.ascontiguousarray(data["G"][:, idx])
    chrom = data["chrom"][idx]
    pos = data["pos"][idx]
    strata = data["strata"]
    mpol = "complete_case" if panel == "rice" else "error"
    ds = make_ds(G, missing=mpol)
    topo = make_topology(3, ds.L)

    t0 = time.perf_counter()
    with _quiet():
        warnings.simplefilter("ignore")
        res = hgsse.scan(
            ds, topo, strata=strata, min_stratum_size=ARM_A_MIN_STRATUM,
            tarone="full", tarone_alpha=ALPHA, top_k=cfg["arm_a_top_k"],
            device="cpu", n_threads=threads, prune=True,
        )
    wall = time.perf_counter() - t0
    h = res.hits
    loci = np.asarray(h.loci, dtype=np.int64)
    score = np.asarray(h.score, dtype=np.float64)
    lpe = np.asarray(h.log10_p_exact, dtype=np.float64)
    lpt = np.asarray(h.log10_p_exact_tarone_bonf, dtype=np.float64)
    lpb = np.asarray(h.log10_p_exact_testable_bonf, dtype=np.float64)
    theta = np.asarray(h.theta, dtype=np.float64)
    mfc = np.asarray(h.mfc, dtype=np.float64) if "mfc" in h.column_names else np.full(len(h), np.nan)
    sp_flag = np.asarray(h.sparse_strata, dtype=bool) if "sparse_strata" in h.column_names else np.zeros(len(h), bool)

    sig_t = lpt <= LOG_ALPHA
    sig_b = lpb <= LOG_ALPHA
    is_idx, cid = clump_tuples(loci, chrom, pos)
    cls = tuple_chrom_class(loci, chrom)

    n_pruned = int(res.extra.get("n_pruned", 0))
    n_eval = int(res.n_evaluated)
    n_test = int(res.n_testable)
    n_tar = int(res.n_testable_tarone)

    ss = res.extra["sample_strata"]
    n_strata_used = int(np.sum(np.asarray(ss.stratum_used, bool))) if hasattr(ss, "stratum_used") else int(len(np.unique(strata)))

    sig_idx_pos = np.flatnonzero(is_idx & sig_t)
    lead_pos = sig_idx_pos[:MAX_CLUMPS_JSON] if len(sig_idx_pos) else np.flatnonzero(is_idx)[:10]
    leads = []
    for i in lead_pos:
        loc_i = np.sort(loci[i])
        leads.append(dict(
            rank_in_hits=int(i),
            loci=[int(idx[x]) for x in loc_i],
            coords=[f"chr{int(chrom[x])}:{int(pos[x])}" for x in loc_i],
            chrom_class=int(cls[i]),
            g2_common=_fl(score[i]),
            theta=_fl(theta[i]),
            log10_p_exact=_fl(lpe[i]),
            log10_p_tarone_bonf=_fl(lpt[i]),
            log10_p_testable_bonf=_fl(lpb[i]),
            sig_tarone=bool(sig_t[i]),
            sig_testable_bonf=bool(sig_b[i]),
            mfc=_fl(mfc[i]),
            sparse_strata=bool(sp_flag[i]),
            clump_size=int(np.sum(cid == cid[i])),
        ))

    rec = dict(
        panel=panel,
        arm="A",
        k=3,
        M=int(ds.M),
        L=int(ds.L),
        missing=mpol,
        n_strata_total=int(len(np.unique(strata))),
        n_strata_used=n_strata_used,
        min_stratum_size=ARM_A_MIN_STRATUM,
        n_candidates=int(topo.count(ds.L, 1)),
        n_evaluated=n_eval,
        n_testable=n_test,
        n_unidentifiable=int(res.n_unidentifiable),
        n_testable_tarone=n_tar,
        tarone_reduction=(float(n_test / n_tar) if n_tar > 0 else None),
        n_pruned=n_pruned,
        pruned_share=(float(n_pruned / n_eval) if n_eval > 0 else 0.0),
        truncated=bool(res.truncated),
        n_retained=int(len(h)),
        n_sig_tarone=int(sig_t.sum()),
        n_clumps_tarone=int(np.sum(is_idx & sig_t)),
        n_sig_testable_bonf=int(sig_b.sum()),
        n_clumps_testable_bonf=int(np.sum(is_idx & sig_b)),
        sig_tarone_by_chrom_class={str(c): int(np.sum(sig_t & (cls == c))) for c in (3, 2, 1)},
        clumps_tarone_by_chrom_class={str(c): int(np.sum(is_idx & sig_t & (cls == c))) for c in (3, 2, 1)},
        n_sparse_retained=int(sp_flag.sum()),
        best_log10_p_exact=_fl(np.min(lpe)) if len(lpe) else None,
        best_log10_p_tarone_bonf=_fl(np.min(lpt)) if len(lpt) else None,
        device=res.device,
        wall_seconds=round(wall, 3),
        engine_seconds=round(float(res.seconds), 3),
        rate_per_s=round(float(topo.count(ds.L, 1) / max(wall, 1e-6)), 1),
        leads=leads,
    )
    np.savez_compressed(
        npath, idx=idx, loci=loci, score=score, lpe=lpe, lpt=lpt, lpb=lpb,
        theta=theta, is_index=is_idx, sig_t=sig_t,
    )
    with open(jpath, "w") as f:
        json.dump(jclean(rec), f, indent=1)
    log(f"Arm A {panel} (L={ds.L}, {mpol}): test={n_test:,}, tarone={n_tar:,}, "
        f"sig_tarone={rec['n_sig_tarone']} ({rec['n_clumps_tarone']} clumps), "
        f"pruned={rec['pruned_share']:.1%}, {wall:.1f}s")
    return rec, dict(np.load(npath, allow_pickle=False))


# =======================================================================================
# Arm B (trait as contrast= with strata=, fwer="permutation")
# =======================================================================================

def _trait_def(panel: str, trait_key: str) -> dict:
    tlist = ARAB_TRAITS if panel == "arab" else RICE_TRAITS
    for td in tlist:
        if td["key"] == trait_key:
            return td
    raise KeyError((panel, trait_key))


def worker_arm_b(mode: str, panel: str, trait_key: str, k: int, depth: int, top_k: int, tag_suffix: str = ""):
    cfg = QUICK_CFG if mode == "quick" else FULL_CFG
    ud = _unit_dir(mode)
    sfx_clean = "" if tag_suffix == "base" else tag_suffix
    tag = f"arm_b_{panel}_{trait_key}_k{k}{sfx_clean}"
    jpath = os.path.join(ud, tag + ".json")
    npath = os.path.join(ud, tag + ".npz")

    data, pmeta = load_panel(panel)
    td = _trait_def(panel, trait_key)
    target_L = cfg["L_arm_b_k2"] if k == 2 else cfg["L_arm_b_k3"]
    idx = marker_subset(data["G"].shape[1], target_L)
    y_all = data[f"tr_y_{trait_key}"]
    keep = y_all >= 0
    G = np.ascontiguousarray(data["G"][keep][:, idx])
    y = np.ascontiguousarray(y_all[keep], dtype=np.int64)
    st = np.ascontiguousarray(data["strata"][keep], dtype=np.int64)
    chrom = data["chrom"][idx]
    pos = data["pos"][idx]
    mpol = "major" if panel == "rice" else "error"
    ds = make_ds(G, missing=mpol)
    topo = make_topology(k, ds.L)

    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        res = hgsse.scan(
            ds, topo, contrast=y, strata=st, min_stratum_size=td["min_stratum"],
            fwer="permutation", n_perm=cfg["n_perm"], perm_seed=PERM_SEED,
            wy_depth=depth, top_k=top_k, device="auto", n_threads=MAX_THREADS,
        )
    wall = time.perf_counter() - t0
    h = res.hits
    w = res.wy
    loci = np.asarray(h.loci, dtype=np.int64)
    score = np.asarray(h.score, dtype=np.float64)
    lpe = np.asarray(h.log10_p_exact, dtype=np.float64)
    lpa = np.asarray(h.log10_p_contrast, dtype=np.float64)
    lpb = np.asarray(h.log10_p_exact_testable_bonf, dtype=np.float64)
    lwy = np.asarray(h.log10_p_wy, dtype=np.float64)
    theta_diff = np.asarray(h.theta_diff, dtype=np.float64)
    cb = np.asarray(h.carried_by).astype(str) if len(h) else np.zeros(0, dtype="U16")

    sig_wy = np.isfinite(lwy) & (lwy <= LOG_ALPHA)
    sig_bonf = np.isfinite(lpb) & (lpb <= LOG_ALPHA)
    is_idx, cid = clump_tuples(loci, chrom, pos)
    cls = tuple_chrom_class(loci, chrom)

    thr = float(w.threshold(ALPHA))
    ci_lo, ci_hi = w.threshold_ci(ALPHA)
    fold = float(w.fold_vs_bonferroni(ALPHA))

    cs = res.extra["sample_strata"]
    used = np.asarray(cs.stratum_used, bool)
    n_strata_used = int(used.sum())
    n_samples_used = int(np.isin(st, np.flatnonzero(used)).sum()) if hasattr(cs, "stratum_used") else int(len(y))
    # Count cases per used stratum
    strata_used_codes = np.flatnonzero(used).tolist()
    st_counts = {str(s): [int(np.sum((st == s) & (y == 0))), int(np.sum((st == s) & (y == 1)))] for s in strata_used_codes}

    sig_idx_pos = np.flatnonzero(is_idx & sig_wy)
    lead_pos = sig_idx_pos[:MAX_CLUMPS_JSON] if len(sig_idx_pos) else np.flatnonzero(is_idx)[:5]
    leads = []
    for i in lead_pos:
        loc_i = np.sort(loci[i])
        leads.append(dict(
            rank_in_hits=int(i),
            loci=[int(idx[x]) for x in loc_i],
            coords=[f"chr{int(chrom[x])}:{int(pos[x])}" for x in loc_i],
            chrom_class=int(cls[i]),
            g2_contrast=_fl(score[i]),
            theta_diff=_fl(theta_diff[i]),
            log10_p_exact=_fl(lpe[i]),
            log10_p_contrast=_fl(lpa[i]),
            log10_p_wy=_fl(lwy[i]),
            log10_p_exact_bonf=_fl(lpb[i]),
            carried_by=str(cb[i]),
            sig_wy=bool(sig_wy[i]),
            sig_exact_bonf=bool(sig_bonf[i]),
            clump_size=int(np.sum(cid == cid[i])),
        ))

    rec = dict(
        panel=panel,
        trait=trait_key,
        trait_col=td["col"],
        trait_kind=td["kind"],
        k=int(k),
        L=int(ds.L),
        missing=mpol,
        n_samples_input=int(len(y)),
        n_samples_used=n_samples_used,
        n_zero=int(np.sum(y == 0)),
        n_one=int(np.sum(y == 1)),
        min_stratum_size=int(td["min_stratum"]),
        n_strata_total=int(len(used)),
        n_strata_used=n_strata_used,
        strata_counts_used=st_counts,
        n_candidates=int(topo.count(ds.L, 1)),
        n_evaluated=int(res.n_evaluated),
        n_testable=int(res.n_testable),
        n_unidentifiable=int(res.n_unidentifiable),
        n_perm=int(w.n_perm),
        wy_depth=int(w.depth),
        top_k=int(top_k),
        wy_threshold_log10=_fl(thr),
        wy_threshold_ci_log10=[_fl(ci_lo), _fl(ci_hi)],
        fold_vs_bonferroni=_fl(fold),
        minima_quantiles=_quantiles(w.min_log10_p),
        boundary=dict(
            zone_start=int(w.boundary["zone_start"]),
            max_rank=int(w.boundary["max_rank"]),
            n_near=int(w.boundary["n_near"]),
            n_low=int(w.boundary["n_low"]),
            n_near_low=int(w.boundary["n_near_low"]),
            flagged=bool(w.boundary["flagged"]),
        ),
        n_exhausted=int(np.sum(w.exhausted)),
        n_sig_wy=int(sig_wy.sum()),
        n_clumps_wy=int(np.sum(is_idx & sig_wy)),
        n_sig_exact_bonf=int(sig_bonf.sum()),
        n_clumps_exact_bonf=int(np.sum(is_idx & sig_bonf)),
        carried_by_wy=dict(Counter(cb[sig_wy].tolist())) if sig_wy.any() else {},
        carried_by_bonf=dict(Counter(cb[sig_bonf].tolist())) if sig_bonf.any() else {},
        sig_wy_by_chrom_class={str(c): int(np.sum(sig_wy & (cls == c))) for c in range(k, 0, -1)},
        sig_bonf_by_chrom_class={str(c): int(np.sum(sig_bonf & (cls == c))) for c in range(k, 0, -1)},
        truncated=bool(res.truncated),
        device=str(w.device),
        device_obs=str(res.device),
        wall_seconds=round(wall, 3),
        seconds_perm=round(float(w.seconds), 3),
        seconds_per_perm_median=round(float(w.seconds_per_perm_median), 4),
        warnings=sorted({f"{x.category.__name__}: {str(x.message)[:160]}" for x in wl}),
        leads=leads,
    )
    np.savez_compressed(
        npath, idx=idx, loci=loci, score=score, lpe=lpe, lpa=lpa, lpb=lpb, lwy=lwy,
        theta_diff=theta_diff, is_index=is_idx, sig_wy=sig_wy, sig_bonf=sig_bonf,
        minima=w.min_log10_p,
    )
    with open(jpath, "w") as f:
        json.dump(jclean(rec), f, indent=1)
    log(f"Arm B {tag} (L={ds.L}, dev={w.device}): test={rec['n_testable']:,}, "
        f"wy_thr={thr:.3f} (fold {fold:.2f}x), sig_wy={rec['n_sig_wy']} ({rec['n_clumps_wy']} clumps), "
        f"sig_bonf={rec['n_sig_exact_bonf']}, flagged={rec['boundary']['flagged']}, {wall:.1f}s")


def run_arm_b(panel: str, trait_key: str, k: int, mode: str, cfg: dict):
    ud = _unit_dir(mode)
    tag = f"arm_b_{panel}_{trait_key}_k{k}"
    jpath = os.path.join(ud, tag + ".json")
    npath = os.path.join(ud, tag + ".npz")
    if not (os.path.exists(jpath) and os.path.exists(npath)):
        _run_gpu_worker(["arm_b", mode, panel, trait_key, str(k), str(cfg["wy_depth"]), str(cfg["top_k"]), "base"])
    rec = json.load(open(jpath))
    arrs = dict(np.load(npath, allow_pickle=False))

    # Re-run once with wy_depth=1000 if boundary flagged in full mode
    if mode == "full" and rec["boundary"]["flagged"]:
        tag2 = f"arm_b_{panel}_{trait_key}_k{k}_d{RERUN_DEPTH}"
        j2, n2 = os.path.join(ud, tag2 + ".json"), os.path.join(ud, tag2 + ".npz")
        if not (os.path.exists(j2) and os.path.exists(n2)):
            log(f"Boundary flagged for {tag}; re-running at wy_depth={RERUN_DEPTH}")
            _run_gpu_worker(["arm_b", mode, panel, trait_key, str(k), str(RERUN_DEPTH), str(RERUN_DEPTH), f"_d{RERUN_DEPTH}"])
        rec["rerun_d1000"] = json.load(open(j2))
    return rec, arrs


# =======================================================================================
# G1 Null calibration (within-strata label permutations)
# =======================================================================================

def worker_g1(mode: str, panel: str, trait_key: str, k: int):
    cfg = QUICK_CFG if mode == "quick" else FULL_CFG
    ud = _unit_dir(mode)
    tag = f"g1_{panel}_{trait_key}_k{k}"
    jpath = os.path.join(ud, tag + ".json")

    real_rec = json.load(open(os.path.join(ud, f"arm_b_{panel}_{trait_key}_k{k}.json")))
    wy_thr = float(real_rec["wy_threshold_log10"])
    depth = int(real_rec["wy_depth"])

    data, _ = load_panel(panel)
    td = _trait_def(panel, trait_key)
    target_L = cfg["L_arm_b_k2"] if k == 2 else cfg["L_arm_b_k3"]
    idx = marker_subset(data["G"].shape[1], target_L)
    y_all = data[f"tr_y_{trait_key}"]
    keep = y_all >= 0
    G = np.ascontiguousarray(data["G"][keep][:, idx])
    y = np.ascontiguousarray(y_all[keep], dtype=np.int64)
    st = np.ascontiguousarray(data["strata"][keep], dtype=np.int64)
    mpol = "major" if panel == "rice" else "error"
    ds = make_ds(G, missing=mpol)
    topo = make_topology(k, ds.L)

    ti = G1_TRAITS.index((panel, trait_key))
    rng = np.random.default_rng([NULL_SEED, ti, k])
    min_stats = []
    min_bonf = []
    n_wy_rej = 0
    n_bonf_rej = 0
    t0 = time.perf_counter()
    with _quiet():
        warnings.simplefilter("ignore")
        for _ in range(cfg["n_null"]):
            yp = permute_within_strata(y, st, rng)
            r = hgsse.scan(
                ds, topo, contrast=yp, strata=st, min_stratum_size=td["min_stratum"],
                top_k=depth, device="auto", n_threads=MAX_THREADS,
            )
            ms = _screened_stat_from_hits(r.hits, depth)
            min_stats.append(ms)
            if ms <= wy_thr:
                n_wy_rej += 1
            lpb = np.asarray(r.hits.log10_p_exact_testable_bonf, dtype=np.float64)[:depth]
            mb = float(np.nanmin(lpb)) if lpb.size else 0.0
            min_bonf.append(mb)
            if mb <= LOG_ALPHA:
                n_bonf_rej += 1
    wall = time.perf_counter() - t0
    rec = dict(
        panel=panel, trait=trait_key, k=int(k), n_null=cfg["n_null"], L=int(ds.L),
        wy_depth=depth, wy_threshold_log10=wy_thr,
        n_wy_rej=int(n_wy_rej), n_bonf_rej=int(n_bonf_rej),
        min_stat_quantiles=_quantiles(min_stats),
        min_bonf_quantiles=_quantiles(min_bonf),
        wall_seconds=round(wall, 3),
    )
    with open(jpath, "w") as f:
        json.dump(jclean(rec), f, indent=1)
    log(f"G1 {tag}: {n_wy_rej}/{cfg['n_null']} WY rej, {n_bonf_rej}/{cfg['n_null']} Bonf rej ({wall:.1f}s)")


def run_g1(mode: str, cfg: dict):
    ud = _unit_dir(mode)
    rows = []
    for panel, tk in cfg["g1_traits"]:
        for k in (2, 3):
            jpath = os.path.join(ud, f"g1_{panel}_{tk}_k{k}.json")
            if not os.path.exists(jpath):
                _run_gpu_worker(["g1", mode, panel, tk, str(k)])
            rows.append(json.load(open(jpath)))
    by_k = {}
    all_pass = True
    for k in (2, 3):
        kr = [r for r in rows if r["k"] == k]
        tot = sum(r["n_null"] for r in kr)
        wy_r = sum(r["n_wy_rej"] for r in kr)
        bn_r = sum(r["n_bonf_rej"] for r in kr)
        limit = int(stats.binom.ppf(0.95, tot, ALPHA))
        ok = (wy_r <= limit)
        all_pass = all_pass and ok
        by_k[str(k)] = dict(
            n_scans=tot, wy_rejections=wy_r, exact_bonf_rejections=bn_r,
            binom_95_upper_limit=limit, passed=bool(ok),
        )
    return dict(rows=rows, by_k=by_k, passed=bool(all_pass))


# =======================================================================================
# G2 Planted recovery (3-way effect spiked within strata)
# =======================================================================================

def _solve_stratum_intercept(s_h: np.ndarray, n_one: int, beta3: float) -> float:
    lo, hi = -25.0, 25.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        eta = np.clip(mid + beta3 * s_h, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        if float(p.sum()) < n_one:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _sample_planted_labels(G3: np.ndarray, st: np.ndarray, y_obs: np.ndarray,
                           used_codes: np.ndarray, min_st: int, beta3: float,
                           rng: np.random.Generator) -> np.ndarray:
    """Spike beta_3 * s_i into real genotypes within strata, matching observed case counts."""
    valid_g = np.all(G3 >= 0, axis=1)
    s = np.where(valid_g, (2.0 * G3[:, 0] - 1.0) * (2.0 * G3[:, 1] - 1.0) * (2.0 * G3[:, 2] - 1.0), 0.0)
    y = y_obs.copy()
    for code in used_codes:
        m = (st == code)
        idx = np.flatnonzero(m)
        n_one = int(np.sum(y_obs[idx] == 1))
        n_tot = len(idx)
        alpha_h = _solve_stratum_intercept(s[idx], n_one, beta3)
        eta = np.clip(alpha_h + beta3 * s[idx], -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        # Draw until both classes >= min_st (fallback to exact count shuffle if degenerate)
        drawn = None
        for _ in range(40):
            cand = (rng.random(n_tot) < p).astype(np.int64)
            c1 = int(cand.sum())
            if c1 >= min_st and (n_tot - c1) >= min_st:
                drawn = cand
                break
        if drawn is None:
            drawn = y_obs[idx][rng.permutation(n_tot)]
        y[idx] = drawn
    return y


def _pick_three_chrom_triple(G: np.ndarray, chrom: np.ndarray, st: np.ndarray,
                             used_codes: np.ndarray, rng: np.random.Generator,
                             min_maf_st: float = 0.15) -> np.ndarray:
    L = G.shape[1]
    ok = np.ones(L, dtype=bool)
    for code in used_codes:
        sub = G[st == code]
        obs = sub >= 0
        cnt = obs.sum(axis=0)
        p1 = np.where(cnt > 0, (sub == 1).sum(axis=0) / np.maximum(cnt, 1), 0.0)
        maf = np.minimum(p1, 1.0 - p1)
        ok &= (cnt >= 10) & (maf >= min_maf_st)
    # Relax slightly if too few markers satisfy in every stratum
    if len(np.unique(chrom[ok])) < 3:
        ok = np.ones(L, dtype=bool)
        for code in used_codes:
            sub = G[st == code]
            obs = sub >= 0
            cnt = obs.sum(axis=0)
            p1 = np.where(cnt > 0, (sub == 1).sum(axis=0) / np.maximum(cnt, 1), 0.0)
            maf = np.minimum(p1, 1.0 - p1)
            ok &= (cnt >= 8) & (maf >= 0.08)
    u_ch = np.unique(chrom[ok])
    chosen_ch = rng.choice(u_ch, size=3, replace=False)
    tri = [int(rng.choice(np.flatnonzero(ok & (chrom == c)))) for c in chosen_ch]
    return np.array(sorted(tri), dtype=np.int64)


def _score_single_triple(G3: np.ndarray, y: np.ndarray, st: np.ndarray, min_st: int, missing: str):
    ds = make_ds(G3, missing=missing, min_maf=0.0)
    topo = hgsse.Topology.window(3, 2, max_rows=10)
    with _quiet():
        warnings.simplefilter("ignore")
        r = hgsse.scan(ds, topo, contrast=y, strata=st, min_stratum_size=min_st,
                       top_k=1, device="cpu", n_threads=1)
    h = r.hits
    if len(h) == 0 or r.n_testable == 0:
        return dict(testable=False, g2=0.0, log10_p_exact=0.0, theta_diff=float("nan"),
                    log10_p_exact_bonf=0.0)
    return dict(
        testable=True,
        g2=float(h.score[0]),
        log10_p_exact=float(h.log10_p_exact[0]),
        theta_diff=float(h.theta_diff[0]),
        log10_p_exact_bonf=float(h.log10_p_exact_testable_bonf[0]),
    )


def _interp_threshold(xs, ys, target: float):
    for i in range(len(xs)):
        if ys[i] >= target:
            if i == 0:
                return float(xs[0])
            x0, x1 = xs[i - 1], xs[i]
            y0, y1 = ys[i - 1], ys[i]
            if y1 == y0:
                return float(x1)
            return float(x0 + (target - y0) * (x1 - x0) / (y1 - y0))
    return None


def worker_g2_fullscan(mode: str, panel: str, trait_key: str, beta3: float, t0: int, t1: int, t2: int):
    cfg = QUICK_CFG if mode == "quick" else FULL_CFG
    ud = _unit_dir(mode)
    jpath = os.path.join(ud, f"g2_full_{panel}_{trait_key}.json")

    real_rec = json.load(open(os.path.join(ud, f"arm_b_{panel}_{trait_key}_k3.json")))
    wy_thr = float(real_rec["wy_threshold_log10"])
    depth = int(real_rec["wy_depth"])
    top_k = int(real_rec["top_k"])

    data, _ = load_panel(panel)
    td = _trait_def(panel, trait_key)
    idx = marker_subset(data["G"].shape[1], cfg["L_arm_b_k3"])
    y_all = data[f"tr_y_{trait_key}"]
    keep = y_all >= 0
    G = np.ascontiguousarray(data["G"][keep][:, idx])
    y_obs = np.ascontiguousarray(y_all[keep], dtype=np.int64)
    st = np.ascontiguousarray(data["strata"][keep], dtype=np.int64)
    mpol = "major" if panel == "rice" else "error"
    used_codes = np.array([int(k) for k in sorted(real_rec["strata_counts_used"].keys())], dtype=np.int64)

    ti = G2_TRAITS.index((panel, trait_key))
    rng = np.random.default_rng([POWER_SEED, 999, ti])
    tri = np.array([t0, t1, t2], dtype=np.int64)
    yp = _sample_planted_labels(G[:, tri], st, y_obs, used_codes, td["min_stratum"], beta3, rng)

    ds = make_ds(G, missing=mpol)
    topo = make_topology(3, ds.L)
    t_s = time.perf_counter()
    with _quiet():
        warnings.simplefilter("ignore")
        r = hgsse.scan(ds, topo, contrast=yp, strata=st, min_stratum_size=td["min_stratum"],
                       top_k=top_k, device="auto", n_threads=MAX_THREADS)
    wall = time.perf_counter() - t_s
    h = r.hits
    loci = np.sort(np.asarray(h.loci, dtype=np.int64), axis=1)
    lpe = np.asarray(h.log10_p_exact, dtype=np.float64)
    th = np.asarray(h.theta_diff, dtype=np.float64)
    target = np.sort(tri)
    matches = np.flatnonzero(np.all(loci == target[None, :], axis=1))
    if len(matches):
        rank_pos = int(matches[0])
        found_lp = float(lpe[rank_pos])
        found_th = float(th[rank_pos])
        called = bool(rank_pos < depth and np.isfinite(found_lp) and found_lp <= wy_thr and not np.isnan(found_th) and found_th > 0)
    else:
        rank_pos = None
        found_lp = None
        found_th = None
        called = False
    rec = dict(
        panel=panel, trait=trait_key, beta3=float(beta3), theta_diff_planted=float(8.0 * beta3),
        triple_local=target.tolist(), wy_threshold_log10=wy_thr,
        rank_in_hits=rank_pos, log10_p_exact=_fl(found_lp), theta_diff=_fl(found_th),
        called_wy_right_sign=called, wall_seconds=round(wall, 3),
        device=str(r.device),
    )
    with open(jpath, "w") as f:
        json.dump(jclean(rec), f, indent=1)
    log(f"G2 fullscan {panel}/{trait_key} beta3={beta3}: rank={rank_pos}, lp={found_lp}, called={called} ({wall:.1f}s)")


def run_g2(mode: str, cfg: dict):
    ud = _unit_dir(mode)
    designs = []
    all_pass = True
    for ti, (panel, tk) in enumerate(cfg["g2_traits"]):
        jpath = os.path.join(ud, f"g2_grid_{panel}_{tk}.json")
        real_rec = json.load(open(os.path.join(ud, f"arm_b_{panel}_{tk}_k3.json")))
        wy_thr = float(real_rec["wy_threshold_log10"])
        n_test_real = int(real_rec["n_testable"])
        bonf_thr = LOG_ALPHA - math.log10(max(n_test_real, 1))
        used_codes = np.array([int(k) for k in sorted(real_rec["strata_counts_used"].keys())], dtype=np.int64)

        data, _ = load_panel(panel)
        td = _trait_def(panel, tk)
        idx = marker_subset(data["G"].shape[1], cfg["L_arm_b_k3"])
        y_all = data[f"tr_y_{tk}"]
        keep = y_all >= 0
        G = np.ascontiguousarray(data["G"][keep][:, idx])
        y_obs = np.ascontiguousarray(y_all[keep], dtype=np.int64)
        st = np.ascontiguousarray(data["strata"][keep], dtype=np.int64)
        chrom = data["chrom"][idx]
        mpol = "major" if panel == "rice" else "error"

        if os.path.exists(jpath):
            drec = json.load(open(jpath))
        else:
            t0 = time.perf_counter()
            rng = np.random.default_rng([POWER_SEED, ti])
            grid_rows = []
            for b3 in POWER_BETAS:
                wy_hits = 0
                bn_hits = 0
                lps = []
                for _ in range(cfg["power_reps"]):
                    tri = _pick_three_chrom_triple(G, chrom, st, used_codes, rng)
                    yp = _sample_planted_labels(G[:, tri], st, y_obs, used_codes, td["min_stratum"], b3, rng)
                    sc = _score_single_triple(G[:, tri], yp, st, td["min_stratum"], mpol)
                    lp = sc["log10_p_exact"] if sc["testable"] else 0.0
                    lps.append(lp)
                    if sc["testable"] and not np.isnan(sc["theta_diff"]) and sc["theta_diff"] > 0:
                        if lp <= wy_thr:
                            wy_hits += 1
                        if lp <= bonf_thr:
                            bn_hits += 1
                grid_rows.append(dict(
                    beta3=float(b3),
                    theta_diff=float(8.0 * b3),
                    power_wy=float(wy_hits / cfg["power_reps"]),
                    power_bonf=float(bn_hits / cfg["power_reps"]),
                    median_log10_p=_fl(np.median(lps)),
                ))
            bs = [r["beta3"] for r in grid_rows]
            pw = [r["power_wy"] for r in grid_rows]
            pb = [r["power_bonf"] for r in grid_rows]
            b50 = _interp_threshold(bs, pw, 0.50)
            b80 = _interp_threshold(bs, pw, 0.80)
            b80_bonf = _interp_threshold(bs, pb, 0.80)
            # Pick a fixed triple for the end-to-end full-pipeline check
            tri_full = _pick_three_chrom_triple(G, chrom, st, used_codes, np.random.default_rng([POWER_SEED, 777, ti]))
            spike_b3 = next((r["beta3"] for r in grid_rows if r["power_wy"] >= 0.80), 2.0)
            drec = dict(
                panel=panel, trait=tk, L=int(G.shape[1]), n_samples=int(len(y_obs)),
                n_strata_used=int(len(used_codes)), reps=cfg["power_reps"],
                wy_threshold_log10=wy_thr, bonf_threshold_log10=bonf_thr,
                grid=grid_rows,
                beta3_50_wy=b50, beta3_80_wy=b80,
                theta_diff_80_wy=(8.0 * b80 if b80 is not None else None),
                beta3_80_bonf=b80_bonf,
                spike_beta3=float(spike_b3),
                spike_triple_local=tri_full.tolist(),
                seconds=round(time.perf_counter() - t0, 2),
            )
            with open(jpath, "w") as f:
                json.dump(jclean(drec), f, indent=1)
            log(f"G2 grid {panel}/{tk}: p(0)={grid_rows[0]['power_wy']:.2f}, "
                f"beta3_80={b80} (theta_diff={drec['theta_diff_80_wy']}), ({drec['seconds']}s)")

        # End-to-end full-pipeline plant scan
        fj = os.path.join(ud, f"g2_full_{panel}_{tk}.json")
        if not os.path.exists(fj):
            t0, t1, t2 = drec["spike_triple_local"]
            _run_gpu_worker(["g2_full", mode, panel, tk, str(drec["spike_beta3"]), str(t0), str(t1), str(t2)])
        frec = json.load(open(fj))
        drec["full_pipeline"] = frec

        p0 = drec["grid"][0]["power_wy"]
        pmax = max(r["power_wy"] for r in drec["grid"])
        d_ok = (p0 <= 0.15) and (pmax >= 0.80) and bool(frec["called_wy_right_sign"])
        drec["passed"] = bool(d_ok)
        all_pass = all_pass and d_ok
        designs.append(drec)

    return dict(designs=designs, passed=bool(all_pass))


# =======================================================================================
# G3 Pruning (prune=True vs prune=False, CPU 6 threads)
# =======================================================================================

def _compare_scan_results(ra, rb, arm: str):
    checks = dict(
        n_evaluated=(int(ra.n_evaluated) == int(rb.n_evaluated)),
        n_testable=(int(ra.n_testable) == int(rb.n_testable)),
        n_unidentifiable=(int(ra.n_unidentifiable) == int(rb.n_unidentifiable)),
        truncated=(bool(ra.truncated) == bool(rb.truncated)),
        rank=bool(np.array_equal(np.asarray(ra.hits.rank), np.asarray(rb.hits.rank))),
        loci=bool(np.array_equal(np.asarray(ra.hits.loci), np.asarray(rb.hits.loci))),
        score=bool(np.array_equal(np.asarray(ra.hits.score), np.asarray(rb.hits.score))),
        log10_p_exact=bool(np.array_equal(
            np.asarray(ra.hits.log10_p_exact, float), np.asarray(rb.hits.log10_p_exact, float), equal_nan=True
        )),
    )
    if arm == "A":
        checks["n_testable_tarone"] = (int(ra.n_testable_tarone) == int(rb.n_testable_tarone))
        checks["log10_p_exact_tarone_bonf"] = bool(np.array_equal(
            np.asarray(ra.hits.log10_p_exact_tarone_bonf, float),
            np.asarray(rb.hits.log10_p_exact_tarone_bonf, float),
            equal_nan=True,
        ))
    return checks


def run_g3(mode: str, cfg: dict, threads: int):
    ud = _unit_dir(mode)
    jpath = os.path.join(ud, "g3_pruning.json")
    if os.path.exists(jpath):
        return json.load(open(jpath))

    specs = [
        ("arab", "A", None, cfg["L_arm_a"]),
        ("rice", "A", None, cfg["L_arm_a"]),
        ("arab", "B", "chl16", cfg["L_arm_b_k3"]),
        ("rice", "B", "awn", cfg["L_arm_b_k3"]),
    ]
    rows = []
    all_pass = True
    for panel, arm, tk, target_L in specs:
        data, _ = load_panel(panel)
        idx = marker_subset(data["G"].shape[1], target_L)
        if arm == "A":
            G = np.ascontiguousarray(data["G"][:, idx])
            st = np.ascontiguousarray(data["strata"], dtype=np.int64)
            mpol = "complete_case" if panel == "rice" else "error"
            ds = make_ds(G, missing=mpol)
            topo = make_topology(3, ds.L)
            kw = dict(strata=st, min_stratum_size=ARM_A_MIN_STRATUM, tarone="full",
                      tarone_alpha=ALPHA, top_k=100, device="cpu", n_threads=threads)
        else:
            td = _trait_def(panel, tk)
            y_all = data[f"tr_y_{tk}"]
            keep = y_all >= 0
            G = np.ascontiguousarray(data["G"][keep][:, idx])
            y = np.ascontiguousarray(y_all[keep], dtype=np.int64)
            st = np.ascontiguousarray(data["strata"][keep], dtype=np.int64)
            mpol = "major" if panel == "rice" else "error"
            ds = make_ds(G, missing=mpol)
            topo = make_topology(3, ds.L)
            kw = dict(contrast=y, strata=st, min_stratum_size=td["min_stratum"],
                      top_k=100, device="cpu", n_threads=threads)

        with _quiet():
            warnings.simplefilter("ignore")
            t0 = time.perf_counter()
            rt = hgsse.scan(ds, topo, prune=True, **kw)
            dt_t = time.perf_counter() - t0
            t0 = time.perf_counter()
            rf = hgsse.scan(ds, topo, prune=False, **kw)
            dt_f = time.perf_counter() - t0

        checks = _compare_scan_results(rt, rf, arm)
        ok = all(checks.values())
        all_pass = all_pass and ok
        n_pruned = int(rt.extra.get("n_pruned", 0))
        n_eval = int(rt.n_evaluated)
        n_cand = int(topo.count(ds.L, 1))
        rows.append(dict(
            panel=panel, arm=arm, trait=tk, L=int(ds.L), missing=mpol,
            n_candidates=n_cand, n_evaluated=n_eval, n_testable=int(rt.n_testable),
            n_pruned=n_pruned,
            pruned_share=(float(n_pruned / n_eval) if n_eval > 0 else 0.0),
            wall_prune_true=round(dt_t, 3),
            wall_prune_false=round(dt_f, 3),
            engine_prune_true=round(float(rt.seconds), 3),
            engine_prune_false=round(float(rf.seconds), 3),
            rate_prune_true=round(float(n_cand / max(dt_t, 1e-6)), 1),
            rate_prune_false=round(float(n_cand / max(dt_f, 1e-6)), 1),
            speedup=(round(float(dt_f / max(dt_t, 1e-6)), 3)),
            identity_checks=checks,
            passed=bool(ok),
        ))
        log(f"G3 {panel} Arm {arm}: pruned={n_pruned:,}/{n_eval:,} ({rows[-1]['pruned_share']:.1%}), "
            f"T={dt_t:.2f}s F={dt_f:.2f}s ({rows[-1]['speedup']:.2f}x), identical={ok}")

    out = dict(rows=rows, passed=bool(all_pass))
    with open(jpath, "w") as f:
        json.dump(jclean(out), f, indent=1)
    return out


# =======================================================================================
# G4 Robustness (LOSO + hgsse.hits.verify + Rice complete_case + continuous OLS)
# =======================================================================================

def _verify_hit_dna(Gk: np.ndarray, a0k: np.ndarray, a1k: np.ndarray, n_boot: int):
    """Reconstruct raw DNA characters for one k-site tuple and run hgsse.hits.verify."""
    M, k = Gk.shape
    seq = np.empty((M, k), dtype="U1")
    has_miss = False
    for j in range(k):
        c0 = chr(int(a0k[j]))
        c1 = chr(int(a1k[j]))
        col = Gk[:, j]
        arr = np.full(M, "N", dtype="U1")
        arr[col == 0] = c0
        arr[col == 1] = c1
        if (col < 0).any():
            has_miss = True
        seq[:, j] = arr
    mpol = "complete_case" if has_miss else "error"
    with _quiet():
        warnings.simplefilter("ignore")
        ds_dna = hgsse.Dataset.from_numpy(seq, alphabet="DNA", reduction="major_minor",
                                          missing=mpol, min_maf=0.0, compact=False)
        topo = hgsse.Topology.window(k, k - 1, max_rows=10)
        res = hgsse.scan(ds_dna, topo, top_k=1, device="cpu", n_threads=1)
        if len(res.hits) == 0:
            return dict(status="no_hit", dp_confirmed=None, dp_frac_kept=None, omni_status="no_hit",
                        omni_log10_p_boot=None, dp_log10_p_exact=None)
        v = hgsse.hits.verify(res.hits, seq, ds_dna, n_boot=n_boot, seed=0, min_freq=0.05)
    return dict(
        status="ok",
        dp_log10_p_exact=_fl(v["dp_log10_p_exact"][0]),
        dp_confirmed=bool(v["dp_confirmed"][0]),
        dp_frac_kept=_fl(v["dp_frac_kept"][0]),
        omni_status=str(v["omnibus_status"][0]),
        omni_log10_p_boot=_fl(v["omnibus_log10_p_boot"][0]),
        missing_policy=mpol,
    )


def _continuous_within_strata_ols(Gk: np.ndarray, t_cont: np.ndarray, st: np.ndarray):
    """BLAS-free within-stratum full-factorial OLS (fixed-order Cholesky) for k-way term."""
    ok = np.isfinite(t_cont) & np.all(Gk >= 0, axis=1)
    if ok.sum() < 20:
        return dict(n=int(ok.sum()), status="too_few")
    S = 2.0 * Gk[ok].astype(np.float64) - 1.0
    y = t_cont[ok].astype(np.float64)
    y = (y - y.mean()) / max(y.std(), 1e-12)
    st_ok = st[ok]
    u_st = np.unique(st_ok)
    cols = [np.ones(len(y))]
    for s in u_st[1:]:
        cols.append((st_ok == s).astype(np.float64))
    k = S.shape[1]
    if k == 2:
        cols.extend([S[:, 0], S[:, 1], S[:, 0] * S[:, 1]])
    elif k == 3:
        cols.extend([S[:, 0], S[:, 1], S[:, 2],
                     S[:, 0] * S[:, 1], S[:, 0] * S[:, 2], S[:, 1] * S[:, 2],
                     S[:, 0] * S[:, 1] * S[:, 2]])
    A = np.column_stack(cols)
    p = A.shape[1]
    # Fixed-order normal equations (no BLAS GEMM)
    AtA = np.zeros((p, p), dtype=np.float64)
    Atb = np.zeros(p, dtype=np.float64)
    for i in range(p):
        Atb[i] = float(np.sum(A[:, i] * y))
        for j in range(i, p):
            val = float(np.sum(A[:, i] * A[:, j]))
            AtA[i, j] = val
            AtA[j, i] = val
    AtA_r = AtA + 1e-10 * np.eye(p)
    try:
        beta = _cholesky_solve_spd(AtA_r, Atb)
        resid = y - np.sum(A * beta[None, :], axis=1)
        dof = len(y) - p
        if dof <= 0:
            return dict(n=int(len(y)), status="no_dof")
        s2 = float(np.sum(resid * resid)) / dof
        e_last = np.zeros(p, dtype=np.float64)
        e_last[-1] = 1.0
        v_last = _cholesky_solve_spd(AtA_r, e_last)
        se_last = math.sqrt(max(s2 * float(v_last[-1]), 1e-30))
        t_val = float(beta[-1]) / se_last
        p_val = float(2.0 * stats.t.sf(abs(t_val), dof))
        return dict(
            n=int(len(y)), dof=int(dof), status="ok",
            coef_sd=_fl(beta[-1]), se=_fl(se_last), t=_fl(t_val),
            log10_p=_fl(math.log10(max(p_val, 1e-300))),
        )
    except np.linalg.LinAlgError:
        return dict(n=int(len(y)), status="singular")


def _loso_arm_a(G3: np.ndarray, st: np.ndarray, mpol: str):
    u_st = [int(s) for s in np.unique(st) if int(np.sum(st == s)) >= ARM_A_MIN_STRATUM]
    full_ds = make_ds(G3, missing=mpol, min_maf=0.0)
    topo = hgsse.Topology.window(3, 2, max_rows=10)
    with _quiet():
        warnings.simplefilter("ignore")
        rf = hgsse.scan(full_ds, topo, strata=st, min_stratum_size=ARM_A_MIN_STRATUM,
                        top_k=1, device="cpu", n_threads=1)
    ref_sign = float(np.sign(rf.hits.theta[0])) if len(rf.hits) and not np.isnan(rf.hits.theta[0]) else 0.0
    folds = []
    for drop_s in u_st:
        m = st != drop_s
        ds = make_ds(G3[m], missing=mpol, min_maf=0.0)
        with _quiet():
            warnings.simplefilter("ignore")
            r = hgsse.scan(ds, topo, strata=st[m], min_stratum_size=ARM_A_MIN_STRATUM,
                           top_k=1, device="cpu", n_threads=1)
        if len(r.hits) and r.n_testable > 0:
            th = float(r.hits.theta[0])
            lp = float(r.hits.log10_p_exact[0])
            folds.append(dict(dropped=drop_s, theta=_fl(th), theta_sign=(int(np.sign(th)) if not np.isnan(th) else None),
                              log10_p_exact=_fl(lp),
                              same_sign=bool(np.sign(th) == ref_sign if (not np.isnan(th) and ref_sign != 0) else False)))
        else:
            folds.append(dict(dropped=drop_s, theta=None, theta_sign=None, log10_p_exact=None, same_sign=False))
    lps = [f["log10_p_exact"] for f in folds if f["log10_p_exact"] is not None]
    return dict(
        folds=folds,
        all_same_sign=bool(all(f["same_sign"] for f in folds)) if folds else False,
        all_nominal_p05=bool(all(lp <= LOG_ALPHA for lp in lps)) if len(lps) == len(folds) else False,
        min_log10_p=min(lps) if lps else None,
        max_log10_p=max(lps) if lps else None,
    )


def _loso_arm_b(Gk: np.ndarray, y: np.ndarray, st: np.ndarray, min_st: int, mpol: str, k: int,
                used_codes: list[int]):
    topo = hgsse.Topology.window(k, k - 1, max_rows=10)
    ds_f = make_ds(Gk, missing=mpol, min_maf=0.0)
    with _quiet():
        warnings.simplefilter("ignore")
        rf = hgsse.scan(ds_f, topo, contrast=y, strata=st, min_stratum_size=min_st,
                        top_k=1, device="cpu", n_threads=1)
    ref_sign = float(np.sign(rf.hits.theta_diff[0])) if len(rf.hits) and not np.isnan(rf.hits.theta_diff[0]) else 0.0
    folds = []
    for drop_s in used_codes:
        m = st != drop_s
        n0_m = int(np.sum(y[m] == 0))
        n1_m = int(np.sum(y[m] == 1))
        if n0_m < min_st or n1_m < min_st:
            folds.append(dict(dropped=drop_s, theta_diff=None, theta_sign=None, log10_p_exact=None,
                              same_sign=False, skipped=f"group_below_min_{min_st}({n0_m},{n1_m})"))
            continue
        ds = make_ds(Gk[m], missing=mpol, min_maf=0.0)
        with _quiet():
            warnings.simplefilter("ignore")
            r = hgsse.scan(ds, topo, contrast=y[m], strata=st[m], min_stratum_size=min_st,
                           min_group_size=min_st, top_k=1, device="cpu", n_threads=1)
        if len(r.hits) and r.n_testable > 0:
            th = float(r.hits.theta_diff[0])
            lp = float(r.hits.log10_p_exact[0])
            folds.append(dict(dropped=drop_s, theta_diff=_fl(th), theta_sign=(int(np.sign(th)) if not np.isnan(th) else None),
                              log10_p_exact=_fl(lp),
                              same_sign=bool(np.sign(th) == ref_sign if (not np.isnan(th) and ref_sign != 0) else False)))
        else:
            folds.append(dict(dropped=drop_s, theta_diff=None, theta_sign=None, log10_p_exact=None, same_sign=False))
    lps = [f["log10_p_exact"] for f in folds if f["log10_p_exact"] is not None]
    return dict(
        folds=folds,
        all_same_sign=bool(all(f["same_sign"] for f in folds)) if folds else False,
        all_nominal_p05=bool(all(lp <= LOG_ALPHA for lp in lps)) if len(lps) == len(folds) else False,
        min_log10_p=min(lps) if lps else None,
        max_log10_p=max(lps) if lps else None,
    )


def run_g4(arm_a_recs: dict, arm_b_recs: list[dict], cfg: dict):
    entries = []
    n_called_checked = 0
    n_called_passed = 0

    # Arm A
    for panel, rec in arm_a_recs.items():
        data, _ = load_panel(panel)
        mpol = "complete_case" if panel == "rice" else "error"
        called = [ld for ld in rec["leads"] if ld["sig_tarone"]]
        targets = called if called else rec["leads"][:TOP_LEAD_DIAG]
        for ld in targets:
            loc = np.array(ld["loci"], dtype=np.int64)
            Gk = np.ascontiguousarray(data["G"][:, loc])
            loso = _loso_arm_a(Gk, data["strata"], mpol)
            ver = _verify_hit_dna(Gk, data["a0"][loc], data["a1"][loc], cfg["n_boot_verify"])
            ok = bool(loso["all_same_sign"] and ver["omni_status"] == "ok" and (ver["dp_confirmed"] is True))
            if ld["sig_tarone"]:
                n_called_checked += 1
                if ok:
                    n_called_passed += 1
            entries.append(dict(
                arm="A", panel=panel, trait=None, k=3, coords=ld["coords"],
                called=bool(ld["sig_tarone"]), primary_log10_p=ld["log10_p_exact"],
                loso=loso, verify=ver, cc_rescore=None, continuous_ols=None,
                robust_pass=ok,
            ))

    # Arm B
    for rec in arm_b_recs:
        panel, tk, k = rec["panel"], rec["trait"], rec["k"]
        data, _ = load_panel(panel)
        td = _trait_def(panel, tk)
        y_all = data[f"tr_y_{tk}"]
        t_raw = data[f"tr_raw_{tk}"]
        keep = y_all >= 0
        y = y_all[keep]
        st = data["strata"][keep]
        t_c = t_raw[keep]
        used_codes = [int(s) for s in sorted(rec["strata_counts_used"].keys())]
        mpol = "major" if panel == "rice" else "error"

        called = [ld for ld in rec["leads"] if ld["sig_wy"]]
        targets = called if called else rec["leads"][:TOP_LEAD_DIAG]
        for ld in targets:
            loc = np.array(ld["loci"], dtype=np.int64)
            Gk = np.ascontiguousarray(data["G"][keep][:, loc])
            loso = _loso_arm_b(Gk, y, st, td["min_stratum"], mpol, k, used_codes)
            ver = _verify_hit_dna(Gk, data["a0"][loc], data["a1"][loc], cfg["n_boot_verify"])
            cc_res = None
            if panel == "rice":
                ds_cc = make_ds(Gk, missing="complete_case", min_maf=0.0)
                topo = hgsse.Topology.window(k, k - 1, max_rows=10)
                with _quiet():
                    warnings.simplefilter("ignore")
                    rcc = hgsse.scan(ds_cc, topo, contrast=y, strata=st,
                                     min_stratum_size=td["min_stratum"], top_k=1,
                                     device="cpu", n_threads=1)
                if len(rcc.hits) and rcc.n_testable > 0:
                    th_cc = float(rcc.hits.theta_diff[0])
                    ref_th = ld["theta_diff"]
                    cc_res = dict(
                        log10_p_exact=_fl(rcc.hits.log10_p_exact[0]),
                        theta_diff=_fl(th_cc),
                        same_sign=bool(ref_th is None or not np.isfinite(th_cc) or np.sign(th_cc) == np.sign(ref_th)),
                    )
                else:
                    cc_res = dict(log10_p_exact=None, theta_diff=None, same_sign=False)
            cont_ols = None
            if td["kind"] in ("ordinal_median", "continuous_median"):
                cont_ols = _continuous_within_strata_ols(Gk, t_c, st)
            ok = bool(
                loso["all_same_sign"]
                and ver["omni_status"] == "ok"
                and (ver["dp_frac_kept"] is not None and ver["dp_frac_kept"] >= 0.999)
                and (cc_res is None or cc_res["same_sign"])
            )
            if ld["sig_wy"]:
                n_called_checked += 1
                if ok:
                    n_called_passed += 1
            entries.append(dict(
                arm="B", panel=panel, trait=tk, k=int(k), coords=ld["coords"],
                called=bool(ld["sig_wy"]), primary_log10_p=ld["log10_p_wy"],
                loso=loso, verify=ver, cc_rescore=cc_res, continuous_ols=cont_ols,
                robust_pass=ok,
            ))

    passed = (n_called_passed == n_called_checked)
    note = (
        f"{n_called_passed}/{n_called_checked} called hits passed"
        if n_called_checked > 0
        else f"PASS (0 called hits; exercised diagnostically on {len(entries)} top lead clumps)"
    )
    return dict(entries=entries, n_called_checked=n_called_checked,
                n_called_passed=n_called_passed, note=note, passed=bool(passed))


# =======================================================================================
# G5 Determinism (OMP_NUM_THREADS=3 vs 6, ignoring timings, n_pruned, n_threads)
# =======================================================================================

def det_worker(out_path: str):
    arab, _ = load_panel("arab")
    rice, _ = load_panel("rice")
    out = {}

    # 1. Arabidopsis PCA strata + LD pruning on small slice
    with _quiet():
        warnings.simplefilter("ignore")
        ds_p = hgsse.Dataset.from_numpy(arab["pca_sample"], alphabet="binary", missing="error",
                                        min_maf=MIN_MAF, compact=False)
        pc = hgsse.strata.strata_from_pcs(ds_p, n_pcs=2, method="bins", n_bins=2, min_size=15, seed=0)
    out["arab_pca_labels"] = np.asarray(pc.labels, dtype=np.int64)
    sub_idx = np.arange(min(300, arab["G"].shape[1]))
    out["arab_ld_pruned"] = ld_prune_within_strata(
        arab["G"][:, sub_idx], arab["chrom"][sub_idx], arab["strata"], r2_thr=LD_R2_THR, window=LD_WINDOW
    )

    # 2. Arm A Rice complete_case L=200
    idx200 = marker_subset(rice["G"].shape[1], 200)
    ds_ra = make_ds(rice["G"][:, idx200], missing="complete_case")
    topo3 = make_topology(3, ds_ra.L)
    with _quiet():
        warnings.simplefilter("ignore")
        ra = hgsse.scan(ds_ra, topo3, strata=rice["strata"], min_stratum_size=ARM_A_MIN_STRATUM,
                        tarone="full", tarone_alpha=ALPHA, top_k=50, device="cpu", prune=True)
    out["armA_rice_meta"] = np.array([ra.n_evaluated, ra.n_testable, ra.n_testable_tarone, ra.n_unidentifiable])
    out["armA_rice_rank"] = np.asarray(ra.hits.rank, dtype=np.int64)
    out["armA_rice_score"] = np.asarray(ra.hits.score, dtype=np.float64)
    out["armA_rice_lpt"] = np.asarray(ra.hits.log10_p_exact_tarone_bonf, dtype=np.float64)
    out["armA_n_threads"] = np.array([ra.n_threads])

    # 3. Arm B both panels k=2 and k=3, L=200, n_perm=30, wy_depth=50, prune=True
    for panel, data, tk in (("arab", arab, "chl16"), ("rice", rice, "awn")):
        td = _trait_def(panel, tk)
        idx = marker_subset(data["G"].shape[1], 200)
        y_all = data[f"tr_y_{tk}"]
        keep = y_all >= 0
        mpol = "major" if panel == "rice" else "error"
        ds = make_ds(data["G"][keep][:, idx], missing=mpol)
        y = np.ascontiguousarray(y_all[keep], dtype=np.int64)
        st = np.ascontiguousarray(data["strata"][keep], dtype=np.int64)
        for k in (2, 3):
            topo = make_topology(k, ds.L)
            with _quiet():
                warnings.simplefilter("ignore")
                rb = hgsse.scan(ds, topo, contrast=y, strata=st, min_stratum_size=td["min_stratum"],
                                fwer="permutation", n_perm=30, perm_seed=7, wy_depth=50,
                                top_k=50, device="cpu", prune=True)
            pfx = f"armB_{panel}_k{k}"
            out[f"{pfx}_meta"] = np.array([rb.n_evaluated, rb.n_testable, rb.n_unidentifiable])
            out[f"{pfx}_rank"] = np.asarray(rb.hits.rank, dtype=np.int64)
            out[f"{pfx}_score"] = np.asarray(rb.hits.score, dtype=np.float64)
            out[f"{pfx}_wy"] = np.asarray(rb.hits.log10_p_wy, dtype=np.float64)
            out[f"{pfx}_minima"] = np.asarray(rb.wy.min_log10_p, dtype=np.float64)
            out[f"{pfx}_ranks_min"] = np.asarray(rb.wy.minimiser_rank, dtype=np.int64)

    np.savez(out_path, **out)


def run_g5():
    os.makedirs(SCRATCH, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as td:
        outs = {}
        for nt in (3, 6):
            p = os.path.join(td, f"det_{nt}.npz")
            env = dict(os.environ, OMP_NUM_THREADS=str(nt), OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
            subprocess.run([sys.executable, os.path.abspath(__file__), "--det-worker", p],
                           check=True, env=env, cwd=REPO)
            outs[nt] = dict(np.load(p, allow_pickle=False))
    a, b = outs[3], outs[6]
    keys = sorted(k for k in a if not k.endswith("_n_threads"))
    checks = {}
    for k in keys:
        checks[k] = bool(np.array_equal(a[k], b[k], equal_nan=True))
    n_diff = sum(1 for v in checks.values() if not v)
    passed = (n_diff == 0)
    log(f"G5 determinism (OMP 3 vs 6): {len(keys) - n_diff}/{len(keys)} arrays identical, passed={passed}")
    return dict(
        threads_tested=[3, 6],
        ignored=["timings", "n_pruned", "n_threads"],
        checks=checks,
        n_diff=n_diff,
        passed=bool(passed),
    )


# =======================================================================================
# Markdown renderer (every number read from JSON)
# =======================================================================================

def _fmt(x, nd=3) -> str:
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, float):
        if not math.isfinite(x):
            return "–"
        if x == 0.0:
            return "0"
        if abs(x) >= 1e5 or (0 < abs(x) < 1e-3):
            return f"{x:.2e}"
        if abs(x) >= 100:
            return f"{x:,.1f}"
        return f"{x:.{nd}g}"
    return str(x)


def render_md(out: dict) -> str:
    q = out["quick"]
    stem = "plants_k3.quick" if q else "plants_k3"
    lines = ["# M20 — Stratified k = 3 interaction scan on Arabidopsis and rice\n"]
    if q:
        lines.append("**QUICK RUN** (`--quick`). Reduced marker sets, permutations, and traits; see full run.\n")
    lines.append(
        f"Generated by `validation/plants_k3.py` (commit `{out['git_commit']}`, hgsse `{out['hgsse_version']}`, "
        f"{out['threads']} threads, unit scan wall {out['unit_wall_seconds']:.1f} s, "
        f"assembly wall {out['wall_seconds']:.1f} s). Every number below is read from "
        f"`validation/results/{stem}.json`.\n"
    )

    # Headline summary
    arm_a_tot = sum(r["n_clumps_tarone"] for r in out["arm_a"].values())
    arm_b_k2 = sum(r["n_clumps_wy"] for r in out["arm_b"] if r["k"] == 2)
    arm_b_k3 = sum(r["n_clumps_wy"] for r in out["arm_b"] if r["k"] == 3)
    lines.append(
        f"**Headline:** Arm A (phenotype-free, Tarone k=3): **{arm_a_tot}** Tarone-significant clumps; "
        f"Arm B (trait contrast, WY k=2 / k=3): **{arm_b_k2}** / **{arm_b_k3}** WY-significant clumps.\n"
    )

    lines.append("## 1. Gates\n")
    g = out["gates"]
    lines.append("| Gate | Criterion | Result | Status |")
    lines.append("|---|---|---|---|")
    g1 = g["G1"]
    lines.append(
        f"| G1 Null calibration | Pooled WY null rej ≤ Binom 95% upper limit (k=2, k=3) | "
        f"k=2: {g1['by_k']['2']['wy_rejections']}/{g1['by_k']['2']['n_scans']} (≤ {g1['by_k']['2']['binom_95_upper_limit']}, Bonf {g1['by_k']['2']['exact_bonf_rejections']}); "
        f"k=3: {g1['by_k']['3']['wy_rejections']}/{g1['by_k']['3']['n_scans']} (≤ {g1['by_k']['3']['binom_95_upper_limit']}, Bonf {g1['by_k']['3']['exact_bonf_rejections']}) | "
        f"**{'PASS' if g1['passed'] else 'FAIL'}** |"
    )
    g2 = g["G2"]
    g2_txt = "; ".join(
        f"{d['panel']}/{d['trait']}: p(0)={d['grid'][0]['power_wy']:.2f}, β₃(80%)={_fmt(d['beta3_80_wy'])}, "
        f"full-scan={'hit' if d['full_pipeline']['called_wy_right_sign'] else 'miss'}"
        for d in g2["designs"]
    )
    lines.append(f"| G2 Planted recovery | p(0) ≤ 0.15, finite 80%-power β₃, full-scan recovery | {g2_txt} | **{'PASS' if g2['passed'] else 'FAIL'}** |")
    g3 = g["G3"]
    g3_ok = sum(1 for r in g3["rows"] if r["passed"])
    lines.append(f"| G3 Pruning identity | `prune=True` == `prune=False` (all 4 k=3 designs) | {g3_ok}/{len(g3['rows'])} bit-identical | **{'PASS' if g3['passed'] else 'FAIL'}** |")
    g4 = g["G4"]
    lines.append(f"| G4 Robustness | LOSO sign + `hits.verify` (+ Rice complete-case) | {g4['note']} | **{'PASS' if g4['passed'] else 'FAIL'}** |")
    g5 = g["G5"]
    lines.append(f"| G5 Determinism | OMP_NUM_THREADS=3 vs 6 (excl. timing, `n_pruned`) | {len(g5['checks']) - g5['n_diff']}/{len(g5['checks'])} identical | **{'PASS' if g5['passed'] else 'FAIL'}** |")
    lines.append("")

    lines.append("## 2. Panels, QC, strata, and LD pruning\n")
    lines.append("| Panel | M | L raw | L QC | L pruned (r²≤0.2) | miss rate | het rate | multiallelic | k=2 λq95 unstrat→strat | LD prune s |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for pk in ("arab", "rice"):
        pm = out["panels"][pk]
        lines.append(
            f"| {pm['name']} | {pm['M']:,} | {pm['L_raw']:,} | {pm['L_qc']:,} | {pm['L_pruned']:,} | "
            f"{pm['missing_rate']:.4f} | {pm['het_rate']:.4f} | {pm['n_multiallelic']} | "
            f"{_fmt(pm['k2_lq95_unstratified'])} → {_fmt(pm['k2_lq95_stratified'])} | {pm['ld_prune_seconds']:.1f} |"
        )
    lines.append("")
    for pk in ("arab", "rice"):
        pm = out["panels"][pk]
        lines.append(f"- **{pk} strata** ({pm['strata_method']}): " +
                     ", ".join(f"{v['name']}={v['n']}" for v in pm["strata_desc"].values()) + ".")
    if "excluded_binary_traits" in out["panels"]["rice"]:
        lines.append("- **Rice binary traits excluded** (too sparse across strata): " +
                     "; ".join(f"{k} ({v['total']})" for k, v in out["panels"]["rice"]["excluded_binary_traits"].items()) + ".")
    lines.append("")

    lines.append("## 3. Arm A — phenotype-free stratified k = 3 (`tarone=\"full\"`, CPU)\n")
    lines.append("| Panel | M | L | missing | strata used | n_eval | n_testable | n_tarone (fold) | pruned | sig Tarone (clumps) | sig Bonf (clumps) | class 3/2/1 | wall s |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---|---:|")
    for pk in ("arab", "rice"):
        r = out["arm_a"][pk]
        cc = r["clumps_tarone_by_chrom_class"]
        lines.append(
            f"| {pk} | {r['M']} | {r['L']} | `{r['missing']}` | {r['n_strata_used']}/{r['n_strata_total']} | "
            f"{r['n_evaluated']:,} | {r['n_testable']:,} | {r['n_testable_tarone']:,} ({_fmt(r['tarone_reduction'])}×) | "
            f"{r['pruned_share']:.1%} | {r['n_sig_tarone']} ({r['n_clumps_tarone']}) | "
            f"{r['n_sig_testable_bonf']} ({r['n_clumps_testable_bonf']}) | {cc['3']}/{cc['2']}/{cc['1']} | {r['wall_seconds']:.1f} |"
        )
    lines.append("")
    for pk in ("arab", "rice"):
        r = out["arm_a"][pk]
        if r["leads"]:
            lines.append(f"**Arm A {pk} top clumps** (significant if any, else top 5):\n")
            lines.append("| # | coords | class | g2_common | θ | log10 p_exact | ×n_tarone | sig | mfc | clump |")
            lines.append("|---:|---|---:|---:|---:|---:|---:|---|---:|---:|")
            for idx_l, ld in enumerate(r["leads"][:5], 1):
                lines.append(
                    f"| {idx_l} | {' × '.join(ld['coords'])} | {ld['chrom_class']} | {_fmt(ld['g2_common'])} | "
                    f"{_fmt(ld['theta'])} | {_fmt(ld['log10_p_exact'])} | {_fmt(ld['log10_p_tarone_bonf'])} | "
                    f"{'yes' if ld['sig_tarone'] else 'no'} | {_fmt(ld['mfc'])} | {ld['clump_size']} |"
                )
            lines.append("")

    lines.append("## 4. Arm B — trait contrast within strata (`fwer=\"permutation\"`)\n")
    lines.append("Primary call: WY `log10_p_wy <= log10(0.05)`. Exact Bonferroni shown for comparison only (known anti-conservative at k=2 when strata differ in LD).\n")
    lines.append("| Panel | Trait | k | L | M used (0/1) | strata | n_testable | WY thr (CI) | fold vs Bonf | max rank (flag) | sig WY (clumps) | sig Bonf (clumps) | dev | wall s |")
    lines.append("|---|---|---:|---:|---|---:|---:|---|---:|---|---:|---:|---|---:|")
    for r in out["arm_b"]:
        ci = r["wy_threshold_ci_log10"]
        lines.append(
            f"| {r['panel']} | {r['trait']} | {r['k']} | {r['L']} | {r['n_samples_used']} ({r['n_zero']}/{r['n_one']}) | "
            f"{r['n_strata_used']}/{r['n_strata_total']} | {r['n_testable']:,} | "
            f"{_fmt(r['wy_threshold_log10'])} [{_fmt(ci[0])}, {_fmt(ci[1])}] | {_fmt(r['fold_vs_bonferroni'])}× | "
            f"{r['boundary']['max_rank']}/{r['wy_depth']} ({'YES' if r['boundary']['flagged'] else 'no'}) | "
            f"{r['n_sig_wy']} ({r['n_clumps_wy']}) | {r['n_sig_exact_bonf']} ({r['n_clumps_exact_bonf']}) | "
            f"{r['device']} | {r['wall_seconds']:.1f} |"
        )
    lines.append("")
    for r in out["arm_b"]:
        if r["n_sig_wy"] > 0:
            lines.append(f"**WY-called clumps — {r['panel']}/{r['trait']} k={r['k']}:**\n")
            lines.append("| # | coords | class | g2 | θ_diff | log10 p_exact | log10 p_wy | carried_by | clump |")
            lines.append("|---:|---|---:|---:|---:|---:|---:|---|---:|")
            for idx_l, ld in enumerate(r["leads"][:10], 1):
                lines.append(
                    f"| {idx_l} | {' × '.join(ld['coords'])} | {ld['chrom_class']} | {_fmt(ld['g2_contrast'])} | "
                    f"{_fmt(ld['theta_diff'])} | {_fmt(ld['log10_p_exact'])} | {_fmt(ld['log10_p_wy'])} | "
                    f"{ld['carried_by']} | {ld['clump_size']} |"
                )
            lines.append("")
        if "rerun_d1000" in r:
            rr = r["rerun_d1000"]
            lines.append(f"- Re-run at `wy_depth={RERUN_DEPTH}` for {r['panel']}/{r['trait']} k={r['k']}: "
                         f"max_rank={rr['boundary']['max_rank']}, flagged={rr['boundary']['flagged']}, "
                         f"sig_wy={rr['n_sig_wy']} ({rr['n_clumps_wy']} clumps).\n")

    lines.append("## 5. G1 — Null calibration (within-strata label permutations)\n")
    lines.append("| Panel | Trait | k | L | n_null | WY rej | Exact Bonf rej | min stat median | wall s |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in g1["rows"]:
        lines.append(
            f"| {r['panel']} | {r['trait']} | {r['k']} | {r['L']} | {r['n_null']} | "
            f"{r['n_wy_rej']} | {r['n_bonf_rej']} | {_fmt(r['min_stat_quantiles'].get('0.5'))} | {r['wall_seconds']:.1f} |"
        )
    lines.append("")

    lines.append("## 6. G2 — Planted pure three-way recovery\n")
    lines.append("Model: `logit P(Y=1) = α_h + β₃ · s_i`, `s_i ∈ {-1,+1}`, `θ_diff = 8 β₃`, intercepts solved per stratum to match observed case counts.\n")
    for d in g2["designs"]:
        fp = d["full_pipeline"]
        lines.append(
            f"### {d['panel']} / {d['trait']} (L={d['L']}, M={d['n_samples']}, {d['n_strata_used']} strata, {d['reps']} reps/pt)\n"
        )
        lines.append("| β₃ | θ_diff = 8β₃ | power (WY) | power (exact Bonf) | median log10 p_exact |")
        lines.append("|---:|---:|---:|---:|---:|")
        for gr in d["grid"]:
            lines.append(f"| {gr['beta3']:.1f} | {gr['theta_diff']:.1f} | {gr['power_wy']:.2f} | {gr['power_bonf']:.2f} | {_fmt(gr['median_log10_p'])} |")
        lines.append(
            f"\nDetectable 50% / 80% power (WY): β₃ = {_fmt(d['beta3_50_wy'])} / {_fmt(d['beta3_80_wy'])} "
            f"(θ_diff = {_fmt(d['theta_diff_80_wy'])}); 80% power (exact Bonf): β₃ = {_fmt(d['beta3_80_bonf'])}. "
            f"Full-pipeline check (β₃ = {fp['beta3']:.1f}, triple {fp['triple_local']}): "
            f"rank={fp['rank_in_hits']}, log10 p={_fmt(fp['log10_p_exact'])}, θ_diff={_fmt(fp['theta_diff'])}, "
            f"called=**{'yes' if fp['called_wy_right_sign'] else 'no'}** ({fp['wall_seconds']:.1f} s).\n"
        )

    lines.append("## 7. G3 — CPU enumeration pruning (`prune=True` vs `prune=False`)\n")
    lines.append("| Panel | Arm | Trait | L | missing | n_eval | n_pruned (share) | T s (rate/s) | F s (rate/s) | speedup | identical |")
    lines.append("|---|---|---|---:|---|---:|---|---|---|---:|---|")
    for r in g3["rows"]:
        lines.append(
            f"| {r['panel']} | {r['arm']} | {r['trait'] or '–'} | {r['L']} | `{r['missing']}` | {r['n_evaluated']:,} | "
            f"{r['n_pruned']:,} ({r['pruned_share']:.1%}) | {r['wall_prune_true']:.2f} ({_fmt(r['rate_prune_true'])}) | "
            f"{r['wall_prune_false']:.2f} ({_fmt(r['rate_prune_false'])}) | {r['speedup']:.2f}× | {'yes' if r['passed'] else 'NO'} |"
        )
    lines.append("")

    lines.append("## 8. G4 — Robustness (LOSO, `hits.verify`, Rice complete-case, continuous OLS)\n")
    lines.append("| Arm | Panel | Trait | k | coords | called | primary log10 p | LOSO same sign (min..max p) | verify dp / omni (kept) | cc rescore | cont OLS p |")
    lines.append("|---|---|---|---:|---|---|---:|---|---|---|---|")
    ordered_g4 = [e for e in g4["entries"] if e["called"]] + [e for e in g4["entries"] if not e["called"]]
    for e in ordered_g4:
        lo = e["loso"]
        v = e["verify"]
        cc = e["cc_rescore"]
        co = e["continuous_ols"]
        cc_str = f"{_fmt(cc['log10_p_exact'])} ({'same' if cc['same_sign'] else 'FLIP'})" if cc else "–"
        co_str = _fmt(co["log10_p"]) if co and co.get("status") == "ok" else "–"
        lines.append(
            f"| {e['arm']} | {e['panel']} | {e['trait'] or '–'} | {e['k']} | {' × '.join(e['coords'])} | "
            f"{'yes' if e['called'] else 'no'} | {_fmt(e['primary_log10_p'])} | "
            f"{'yes' if lo['all_same_sign'] else 'no'} ({_fmt(lo['min_log10_p'])}..{_fmt(lo['max_log10_p'])}) | "
            f"{_fmt(v['dp_log10_p_exact'])} / {_fmt(v['omni_log10_p_boot'])} ({_fmt(v['dp_frac_kept'])}) | "
            f"{cc_str} | {co_str} |"
        )
    lines.append("")

    lines.append("## 9. G5 — Determinism (`OMP_NUM_THREADS=3` vs `6`)\n")
    lines.append(f"Checked {len(g5['checks'])} arrays (ignoring timings, `n_pruned`, `n_threads`); differences: **{g5['n_diff']}**.\n")
    return "\n".join(lines) + "\n"


# =======================================================================================
# Driver
# =======================================================================================

def assemble_and_write(mode: str, cfg: dict, threads: int, t0: float):
    ud = _unit_dir(mode)
    panels_meta = {}
    arm_a = {}
    for pk in ("arab", "rice"):
        _, pm = load_panel(pk)
        panels_meta[pk] = pm
        arm_a[pk] = json.load(open(os.path.join(ud, f"arm_a_{pk}.json")))
    arm_b = []
    for pk, tkeys in (("arab", cfg["arab_traits"]), ("rice", cfg["rice_traits"])):
        for tk in tkeys:
            for k in (2, 3):
                arm_b.append(json.load(open(os.path.join(ud, f"arm_b_{pk}_{tk}_k{k}.json"))))
    g1_rows = [json.load(open(os.path.join(ud, f"g1_{pk}_{tk}_k{k}.json")))
               for pk, tk in cfg["g1_traits"] for k in (2, 3)]
    by_k = {}
    g1_ok = True
    for k in (2, 3):
        kr = [r for r in g1_rows if r["k"] == k]
        tot = sum(r["n_null"] for r in kr)
        wr = sum(r["n_wy_rej"] for r in kr)
        br = sum(r["n_bonf_rej"] for r in kr)
        lim = int(stats.binom.ppf(0.95, tot, ALPHA))
        ok = wr <= lim
        g1_ok = g1_ok and ok
        by_k[str(k)] = dict(n_scans=tot, wy_rejections=wr, exact_bonf_rejections=br,
                            binom_95_upper_limit=lim, passed=bool(ok))
    g1 = dict(rows=g1_rows, by_k=by_k, passed=bool(g1_ok))

    g2_designs = []
    g2_ok = True
    for pk, tk in cfg["g2_traits"]:
        d = json.load(open(os.path.join(ud, f"g2_grid_{pk}_{tk}.json")))
        d["full_pipeline"] = json.load(open(os.path.join(ud, f"g2_full_{pk}_{tk}.json")))
        p0 = d["grid"][0]["power_wy"]
        pmx = max(r["power_wy"] for r in d["grid"])
        d["passed"] = bool(p0 <= 0.15 and pmx >= 0.80 and d["full_pipeline"]["called_wy_right_sign"])
        g2_ok = g2_ok and d["passed"]
        g2_designs.append(d)
    g2 = dict(designs=g2_designs, passed=bool(g2_ok))

    g3 = json.load(open(os.path.join(ud, "g3_pruning.json")))
    g4 = json.load(open(os.path.join(ud, "g4_robustness.json")))
    g5 = json.load(open(os.path.join(ud, "g5_determinism.json")))

    unit_wall_s = (
        sum(r.get("wall_seconds", 0.0) for r in arm_a.values())
        + sum(r.get("wall_seconds", 0.0) for r in arm_b)
        + sum(r.get("wall_seconds", 0.0) for r in g1_rows)
        + sum(r.get("seconds", 0.0) + (r.get("full_pipeline") or {}).get("wall_seconds", 0.0) for r in g2_designs)
        + sum(r.get("wall_prune_true", 0.0) + r.get("wall_prune_false", 0.0) for r in g3["rows"])
    )

    out = dict(
        regime="plants_k3",
        script="validation/plants_k3.py",
        quick=(mode == "quick"),
        git_commit=_git_commit(),
        hgsse_version=hgsse.__version__,
        threads=threads,
        config=cfg,
        panels=panels_meta,
        arm_a=arm_a,
        arm_b=arm_b,
        gates=dict(G1=g1, G2=g2, G3=g3, G4=g4, G5=g5),
        unit_wall_seconds=round(unit_wall_s, 2),
        wall_seconds=round(time.perf_counter() - t0, 2),
    )
    os.makedirs(RESULTS_DIR, exist_ok=True)
    stem = "plants_k3.quick" if mode == "quick" else "plants_k3"
    jp = os.path.join(RESULTS_DIR, stem + ".json")
    mp = os.path.join(RESULTS_DIR, stem + ".md")
    with open(jp, "w") as f:
        json.dump(jclean(out), f, indent=1)
    with open(mp, "w") as f:
        f.write(render_md(jclean(out)))
    log(f"Wrote {jp} ({os.path.getsize(jp):,} B) and {mp} ({os.path.getsize(mp):,} B) in {out['wall_seconds']:.1f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--threads", type=int, default=MAX_THREADS)
    ap.add_argument("--worker", nargs="+", default=None)
    ap.add_argument("--det-worker", default=None)
    args = ap.parse_args()

    if args.det_worker:
        det_worker(args.det_worker)
        return

    if args.worker:
        kind = args.worker[0]
        if kind == "arm_b":
            _, mode, pk, tk, k, depth, top_k, sfx = args.worker
            worker_arm_b(mode, pk, tk, int(k), int(depth), int(top_k), sfx)
        elif kind == "g1":
            _, mode, pk, tk, k = args.worker
            worker_g1(mode, pk, tk, int(k))
        elif kind == "g2_full":
            _, mode, pk, tk, b3, t0, t1, t2 = args.worker
            worker_g2_fullscan(mode, pk, tk, float(b3), int(t0), int(t1), int(t2))
        else:
            raise ValueError(f"unknown worker kind: {kind}")
        return

    threads = min(max(int(args.threads), 1), MAX_THREADS)
    mode = "quick" if args.quick else "full"
    cfg = QUICK_CFG if args.quick else FULL_CFG
    t0 = time.perf_counter()

    if args.assemble_only:
        assemble_and_write(mode, cfg, threads, t0)
        return

    log(f"Starting plants_k3 ({mode} mode, threads={threads})")
    # Prep panels (cached)
    prepare_arabidopsis()
    prepare_rice()

    # Arm A (CPU, tarone="full")
    arm_a_recs = {}
    for pk in ("arab", "rice"):
        rec, _ = run_arm_a(pk, mode, cfg, threads)
        arm_a_recs[pk] = rec

    # Arm B (GPU-locked subprocesses, fwer="permutation")
    arm_b_recs = []
    for pk, tkeys in (("arab", cfg["arab_traits"]), ("rice", cfg["rice_traits"])):
        for tk in tkeys:
            for k in (2, 3):
                rec, _ = run_arm_b(pk, tk, k, mode, cfg)
                arm_b_recs.append(rec)

    # Gates
    ud = _unit_dir(mode)
    run_g1(mode, cfg)
    run_g2(mode, cfg)
    run_g3(mode, cfg, threads)
    g4 = run_g4(arm_a_recs, arm_b_recs, cfg)
    with open(os.path.join(ud, "g4_robustness.json"), "w") as f:
        json.dump(jclean(g4), f, indent=1)
    log(f"G4 robustness: {g4['note']}, passed={g4['passed']}")

    g5_path = os.path.join(ud, "g5_determinism.json")
    g5 = run_g5()
    with open(g5_path, "w") as f:
        json.dump(jclean(g5), f, indent=1)

    assemble_and_write(mode, cfg, threads, t0)


if __name__ == "__main__":
    main()
