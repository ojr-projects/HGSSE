#!/usr/bin/env python
"""Validation script: k = 3 and k = 4 binding-site dependencies in bound vs input reads.

Asks a single question: in binding-site read data (bound reads versus input reads), does
HGSSE find k = 3 and k = 4 dependencies that:
  (a) survive a null built from lower-order structure (Gate G3) and the unmerged
      verification checks of hgsse.hits.verify (dominant-pair + M17 omnibus),
  (b) replicate in an independent library (Gate G4), and
  (c) are not already captured by a dependency model (Slim; plus Python Markov &
      all-pairwise controls, Gate G5)?

A clean "no" is an acceptable result. Nothing is tuned to produce hits.

Datasets (in order):
  a. Top 8 HT-SELEX factors with independent replicate libraries (/home/oliver/data/selex),
     selected by a fixed rule (top 3 in --quick).
  b. CTCF (cycle 3 vs ZeroCycle; cycle 1 consistency only) and MAX (cycle 4 vs ZeroCycle;
     cycle 3 consistency only) from selex_ctcf_max_jolma2013 (MAX only in --quick).
  c. RBFOX2 bound vs matched input from rbns_encode_rbfox2 (concentration verified against
     ENCFF002DF{E,F}.tsv: 14 nM, non-saturating).
  d. Exd-Hox oligomer tables (selex_exdhox_slattery2011): programmatically inspected and
     skipped because normalized relKa/norm tables cannot be turned into read rows honestly.

Gates (literal PASS/FAIL):
  G1 Null calibration: 50/50 split of each input library. Pass: <= 1 exact-Bonferroni call
     at 0.05 across all datasets per order, and 5% rejection rate in [0.040, 0.060] for
     every dataset.
  G2 Planted recovery in real backgrounds: logistic 1-way + all-pairs model fit to real
     bound vs input plus ONE pure k-way term at 0.5x, 1x, 2x the 80%-power effect size
     (docs/STATISTICS.md). Pass: >= 70% at 1x and >= 95% at 2x at k = 3 and k = 4.
  G3 Lower-order null: 20 simulated label sets per dataset (6 in --quick) with no planted
     term. Pass: mean exact-Bonferroni calls <= 1.0 per simulated scan at each order.
     Also reports saturating-link null (informational) and simulated verify reference rates.
     Real hits count as "beyond lower order" only if |z| > q99(max |z| over unsaturated G3).
  G4 Replication: test exact tuple, channel, and sign of beyond-lower-order discovery hits
     in the independent replicate library at p_exact < 0.05 / n_carried_forward.
     (CTCF/MAX other cycles are NOT independent: consistency check only.)
  G5 Comparator: Slim (LearnDependencyModelWeb.jar in validation/cache/tools/slim/) plus
     Python first-order Markov (adjacent-pair) and all-pairwise logistic simulation checks.
  G6 Determinism: quick JSON identical (excluding timing fields) at OMP_NUM_THREADS=3 and 6.

Run from repository root:
    .venv/bin/python validation/binding_k34.py --quick
    .venv/bin/python validation/binding_k34.py
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import warnings
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import numpy as np
from scipy import optimize, stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, HERE)

import hgsse  # noqa: E402
from hgsse import complete_case as hcc  # noqa: E402
from hgsse import contrast as hcon  # noqa: E402
from hgsse import hits as hhits  # noqa: E402
from hgsse import samples as hs  # noqa: E402
from hgsse import tuner as htuner  # noqa: E402
from hgsse.scan import select_device  # noqa: E402
import selex_replicates as sr  # noqa: E402

SELEX_DIR = "/home/oliver/data/selex"
PUB_DIR = "/home/oliver/data/hgsse_pub_data"
CTCF_MAX_DIR = os.path.join(PUB_DIR, "selex_ctcf_max_jolma2013")
EXDHOX_DIR = os.path.join(PUB_DIR, "selex_exdhox_slattery2011")
RBFOX2_DIR = os.path.join(PUB_DIR, "rbns_encode_rbfox2")
TOOL_SLIM_DIR = os.path.join(PUB_DIR, "tool_slim")

CACHE_DIR = os.path.join(HERE, "cache", "binding_k34")
SLIM_SCRATCH_DIR = os.path.join(HERE, "cache", "tools", "slim")
RESULTS_DIR = os.path.join(HERE, "results")
GPU_LOCK_PATH = "/tmp/claude-1000/s/340738835001/scratchpad/gpu.lock"
JAVA_BIN = "/usr/bin/java"

ALPHA = 0.05
LOG05 = math.log10(ALPHA)
Z_80 = float(stats.norm.ppf(0.80))  # 0.8416212335729143
Z_975 = float(stats.norm.isf(0.025))  # 1.959963984540054
MIN_MAF = 0.05
FLANK = 2
TOP_K_CAP = 50000
MAX_LOG10_P_BONF_RETAIN = math.log10(0.5)
VERIFY_CAP = 2000
MAX_THREADS = 6
BASE_ALPH = "ACGT"
BASE_LUT = np.full(256, -1, dtype=np.int8)
for _i, _ch in enumerate(BASE_ALPH):
    BASE_LUT[ord(_ch)] = _i
    BASE_LUT[ord(_ch.lower())] = _i
COMP = str.maketrans("ACGTN", "TGCAN")


# ---------------------------------------------------------------------------
# Helpers: JSON cleaning, deterministic seeding, GPU lock, FASTQ/FASTA I/O
# ---------------------------------------------------------------------------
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


def det_seed(*parts) -> int:
    s = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(s).digest()[:8], "little") % (2**63 - 1)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


@contextlib.contextmanager
def gpu_lock_if_cuda(use_cuda: bool):
    if not use_cuda:
        yield 0.0
        return
    os.makedirs(os.path.dirname(GPU_LOCK_PATH), exist_ok=True)
    t_wait = time.perf_counter()
    with open(GPU_LOCK_PATH, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        waited = time.perf_counter() - t_wait
        try:
            yield waited
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def run_scan_locked(ds, topo, *, device_req: str, n_threads: int, histogram: bool = False,
                    contrast=None, reference=None, top_k: int = TOP_K_CAP,
                    max_log10_p_bonf=None, exact_p: bool = True, timing_sink=None):
    """Run hgsse.scan, acquiring gpu.lock strictly per GPU scan call."""
    dev_used, dev_reason = select_device(
        device_req, topology=topo, L=int(ds.L), c=int(ds.c), M=int(ds.M),
        metric="g2", histogram=histogram, n_threads=n_threads,
        contrast=(contrast is not None), complete_case=False, warn=False,
    )
    use_cuda = (dev_used == "cuda")
    t0 = time.perf_counter()
    with gpu_lock_if_cuda(use_cuda) as lock_wait:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kw = dict(
                metric="g2",
                top_k=top_k,
                histogram=histogram,
                device=dev_used,
                n_threads=n_threads,
                exact_p=exact_p,
                max_log10_p_bonf=max_log10_p_bonf,
            )
            if contrast is not None:
                kw["contrast"] = contrast
                if reference is not None:
                    kw["reference"] = reference
            res = hgsse.scan(ds, topo, **kw)
    elapsed = time.perf_counter() - t0
    if timing_sink is not None:
        timing_sink["n_scans"] = timing_sink.get("n_scans", 0) + 1
        timing_sink["scan_seconds"] = timing_sink.get("scan_seconds", 0.0) + elapsed
        timing_sink["gpu_lock_wait_seconds"] = timing_sink.get("gpu_lock_wait_seconds", 0.0) + lock_wait
        if use_cuda:
            timing_sink["n_cuda_scans"] = timing_sink.get("n_cuda_scans", 0) + 1
    return res, dev_used, dev_reason, elapsed, lock_wait


def read_fastq_seqs(path: str, *, max_reads: int | None = None, trim_len: int | None = None) -> list[str]:
    seqs = []
    with gzip.open(path, "rt") as f:
        i = 0
        for line in f:
            if (i & 3) == 1:
                s = line.strip().upper()
                if trim_len is not None:
                    s = s[:trim_len]
                seqs.append(s)
                if max_reads is not None and len(seqs) >= max_reads:
                    break
            i += 1
    return seqs


def filter_acgt(seqs: list[str]) -> list[str]:
    valid = set("ACGT")
    return [s for s in seqs if s and set(s) <= valid]


def encode_dna_codes(seqs: list[str]) -> np.ndarray:
    """Convert equal-length ACGT strings to uint8 (M, L) in {0,1,2,3}."""
    m = len(seqs)
    if m == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    L = len(seqs[0])
    buf = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(m, L)
    codes = BASE_LUT[buf]
    if np.any(codes < 0):
        raise ValueError("Non-ACGT symbol encountered in encode_dna_codes")
    return codes.astype(np.uint8)


def best_motif_sites_strand(seqs: list[str], lo: np.ndarray, both_strands: bool = True):
    if not both_strands:
        w = lo.shape[0]
        A = encode_dna_codes(seqs).astype(np.int64)
        nof = A.shape[1] - w + 1
        sc = np.zeros((A.shape[0], nof), dtype=np.float64)
        arange_w = np.arange(w)
        for o in range(nof):
            sc[:, o] = lo[arange_w, A[:, o:o + w]].sum(axis=1)
        arg = sc.argmax(axis=1)
        return sc.max(axis=1), arg, np.ones(A.shape[0], dtype=np.int64)
    return sr.best_motif_sites(seqs, lo)


def anchor_reads(raw_seqs: list[str], lo: np.ndarray, *, flank: int = FLANK,
                 both_strands: bool = True, max_unique: int | None = None,
                 return_ge05_mask: bool = False):
    """Filter ACGT, collapse exact duplicates, anchor on best core PWM match, drop out-of-bounds."""
    n_raw = len(raw_seqs)
    acgt = filter_acgt(raw_seqs)
    n_non_acgt = n_raw - len(acgt)
    dd = hs.collapse_duplicates(acgt)
    uniq = dd.unique
    n_unique = len(uniq)
    n_dups = len(acgt) - n_unique
    if max_unique is not None and len(uniq) > max_unique:
        uniq = uniq[:max_unique]
        n_truncated_unique = n_unique - max_unique
    else:
        n_truncated_unique = 0
    if not uniq:
        empty_stats = dict(
            n_raw=n_raw, n_non_acgt=n_non_acgt, n_dups_collapsed=n_dups,
            n_unique=n_unique, n_truncated_unique=n_truncated_unique,
            n_out_of_bounds=0, n_anchored=0, max_copies=0, dup_fraction=0.0,
            n_score_ge_05=0, n_score_ge_06=0,
        )
        if return_ge05_mask:
            return [], empty_stats, np.zeros(0, dtype=bool)
        return [], empty_stats
    w = lo.shape[0]
    maxsc = float(lo.max(axis=1).sum())
    sc, off, st = best_motif_sites_strand(uniq, lo, both_strands=both_strands)
    out = []
    ge05_list = []
    n_oob = 0
    n_ge05 = 0
    n_ge06 = 0
    for s, v, o, strand in zip(uniq, sc, off, st):
        o = int(o)
        if o < flank or o + w + flank > len(s):
            n_oob += 1
            continue
        sub = s[o - flank:o + w + flank]
        if both_strands and strand == -1:
            sub = sub.translate(COMP)[::-1]
        out.append(sub)
        is_ge05 = bool(v >= 0.5 * maxsc)
        ge05_list.append(is_ge05)
        if is_ge05:
            n_ge05 += 1
        if v >= 0.6 * maxsc:
            n_ge06 += 1
    dsum = dd.summary()
    stats_d = dict(
        n_raw=n_raw,
        n_non_acgt=n_non_acgt,
        n_dups_collapsed=n_dups,
        dup_fraction=round(float(dsum["duplicate_fraction"]), 6),
        max_copies=int(dsum["max_count"]),
        n_unique=n_unique,
        n_truncated_unique=n_truncated_unique,
        n_out_of_bounds=n_oob,
        n_anchored=len(out),
        n_score_ge_05=n_ge05,
        n_score_ge_06=n_ge06,
    )
    if return_ge05_mask:
        return out, stats_d, np.asarray(ge05_list, dtype=bool)
    return out, stats_d


def seed_pwm(consensus: str, match_p: float = 0.85) -> np.ndarray:
    other_p = (1.0 - match_p) / 3.0
    pwm = np.full((len(consensus), 4), other_p, dtype=np.float64)
    for i, ch in enumerate(consensus.upper()):
        pwm[i, BASE_LUT[ord(ch)]] = match_p
    return pwm


def refine_pwm_one_round(uniq_seqs: list[str], seed_lo: np.ndarray, *,
                         score_frac: float = 0.6, pseudo: float = 0.01) -> tuple[np.ndarray, int]:
    w = seed_lo.shape[0]
    maxsc = float(seed_lo.max(axis=1).sum())
    sc, off, st = best_motif_sites_strand(uniq_seqs, seed_lo, both_strands=True)
    counts = np.zeros((w, 4), dtype=np.float64)
    used = 0
    thr = score_frac * maxsc
    for s, v, o, strand in zip(uniq_seqs, sc, off, st):
        if v < thr:
            continue
        o = int(o)
        sub = s[o:o + w]
        if strand == -1:
            sub = sub.translate(COMP)[::-1]
        for j, ch in enumerate(sub):
            counts[j, BASE_LUT[ord(ch)]] += 1.0
        used += 1
    if used == 0:
        return seed_lo, 0
    pwm = counts + pseudo
    pwm /= pwm.sum(axis=1, keepdims=True)
    return sr.pwm_logodds(pwm, pseudo=0.0), used


def hist_rej_5pct(histogram: np.ndarray, n_unid: int) -> dict:
    """Compute asymptotic 5% rejection rate (|z| >= 1.959964) from HGSSE's 582-bin histogram."""
    from hgsse.scan import HIST_EDGES
    h = np.asarray(histogram, dtype=np.int64)
    n_tot = int(h.sum())
    n_ident = max(n_tot - int(n_unid), 0)
    if n_ident == 0:
        return dict(rej_5pct_asym=None, n_ident=0)
    # Central bins 51..530 span [-12, 12) with width 0.05
    # HIST_EDGES has length 581; bin b covers [edges[b-1], edges[b])
    edges = np.asarray(HIST_EDGES, dtype=np.float64)
    thr = Z_975

    def count_ge(t: float) -> float:
        # positive side: bins where upper edge > t
        cnt = 0.0
        for b in range(530, 582):
            cnt += float(h[b])
        for b in range(51, 530):
            lo_e, hi_e = float(edges[b - 1]), float(edges[b])
            if lo_e >= t:
                cnt += float(h[b])
            elif hi_e > t:
                cnt += float(h[b]) * (hi_e - t) / (hi_e - lo_e)
        return cnt

    def count_le(t: float) -> float:
        cnt = float(h[0])
        for b in range(1, 51):
            cnt += float(h[b])
        for b in range(51, 530):
            lo_e, hi_e = float(edges[b - 1]), float(edges[b])
            if hi_e <= t:
                cnt += float(h[b])
            elif lo_e < t:
                cnt += float(h[b]) * (t - lo_e) / (hi_e - lo_e)
        return cnt

    n_tail = count_ge(thr) + count_le(-thr)
    return dict(rej_5pct_asym=float(n_tail / n_ident), n_ident=n_ident)


# ---------------------------------------------------------------------------
# Deterministic lower-order logistic fitter (ZERO BLAS/LAPACK calls!)
# ---------------------------------------------------------------------------
def _fit_logistic_lo(X_codes: np.ndarray, y: np.ndarray, *, mode: str = "all_pairs",
                     reg: float = 1e-3, maxiter: int = 200) -> dict:
    """Fit P(Y=1 | x) = sigmoid(b0 + sum_i h[i, x_i] + sum_{(i,j)} J[e, x_i, x_j]).

    mode: "markov1" (adjacent pairs only) or "all_pairs" (every pair i < j).
    Uses purely elementwise ops + np.bincount + 1D np.sum (zero BLAS/LAPACK).
    """
    m, L = X_codes.shape
    X = np.asarray(X_codes, dtype=np.int64)
    yv = np.asarray(y, dtype=np.float64)
    if mode == "markov1":
        pairs = [(i, i + 1) for i in range(L - 1)]
    elif mode == "all_pairs":
        pairs = [(i, j) for i in range(L) for j in range(i + 1, L)]
    else:
        raise ValueError(f"Unknown mode: {mode}")
    n_pairs = len(pairs)
    # Precompute pair index arrays 0..15
    pair_codes = [X[:, i] * 4 + X[:, j] for i, j in pairs]
    # Parameter layout: b0 (1), h (L, 4), J (n_pairs, 16)
    n_h = L * 4
    n_j = n_pairs * 16
    n_par = 1 + n_h + n_j
    p0 = float(np.clip(yv.mean(), 1e-4, 1.0 - 1e-4))
    th0 = np.zeros(n_par, dtype=np.float64)
    th0[0] = math.log(p0 / (1.0 - p0))
    inv_m = 1.0 / max(m, 1)
    # Scale ridge per sample
    lam = float(reg)

    def eval_eta(th):
        b0 = th[0]
        h = th[1:1 + n_h].reshape(L, 4)
        J = th[1 + n_h:].reshape(n_pairs, 16) if n_pairs else None
        eta = np.full(m, b0, dtype=np.float64)
        for i in range(L):
            eta += h[i, X[:, i]]
        for e in range(n_pairs):
            eta += J[e, pair_codes[e]]
        return eta

    def loss_and_grad(th):
        eta = eval_eta(th)
        # stable binary cross-entropy: log(1+exp(eta)) - y*eta
        bce = np.where(eta > 0.0, eta + np.log1p(np.exp(-eta)), np.log1p(np.exp(eta))) - yv * eta
        p = np.where(eta >= 0.0, 1.0 / (1.0 + np.exp(-eta)), np.exp(eta) / (1.0 + np.exp(eta)))
        diff = (p - yv) * inv_m
        g = np.zeros(n_par, dtype=np.float64)
        g[0] = float(np.sum(diff))
        for i in range(L):
            g[1 + 4 * i:1 + 4 * (i + 1)] = np.bincount(X[:, i], weights=diff, minlength=4)
        for e in range(n_pairs):
            off = 1 + n_h + 16 * e
            g[off:off + 16] = np.bincount(pair_codes[e], weights=diff, minlength=16)
        # L2 ridge on h and J (not intercept)
        pen = 0.5 * lam * float(np.sum(th[1:] * th[1:]))
        g[1:] += lam * th[1:]
        loss = float(np.sum(bce)) * inv_m + pen
        return loss, g

    opt = optimize.minimize(
        loss_and_grad, th0, jac=True, method="L-BFGS-B",
        options=dict(maxiter=maxiter, ftol=1e-11, gtol=1e-7),
    )
    th = opt.x
    # Calibrate summary AUC/logloss on training data
    eta = eval_eta(th)
    bce_raw = np.where(eta > 0.0, eta + np.log1p(np.exp(-eta)), np.log1p(np.exp(eta))) - yv * eta
    return dict(
        mode=mode, L=L, pairs=pairs, theta=th,
        converged=bool(opt.success), n_iter=int(opt.nit),
        train_logloss=float(np.mean(bce_raw)),
    )


def _eval_logistic_eta(model: dict, X_codes: np.ndarray, *, include_intercept: bool = True) -> np.ndarray:
    m, L = X_codes.shape
    X = np.asarray(X_codes, dtype=np.int64)
    th = model["theta"]
    n_h = L * 4
    pairs = model["pairs"]
    n_pairs = len(pairs)
    b0 = th[0] if include_intercept else 0.0
    h = th[1:1 + n_h].reshape(L, 4)
    J = th[1 + n_h:].reshape(n_pairs, 16) if n_pairs else None
    eta = np.full(m, b0, dtype=np.float64)
    for i in range(L):
        eta += h[i, X[:, i]]
    for e, (i, j) in enumerate(pairs):
        eta += J[e, X[:, i] * 4 + X[:, j]]
    return eta


def _sigmoid(eta: np.ndarray) -> np.ndarray:
    e = np.clip(eta, -40.0, 40.0)
    return np.where(e >= 0.0, 1.0 / (1.0 + np.exp(-e)), np.exp(e) / (1.0 + np.exp(e)))


def _calibrate_intercept(eta_no_b0: np.ndarray, target_mean_p: float) -> float:
    lo, hi = -20.0, 20.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(np.mean(_sigmoid(mid + eta_no_b0))) < target_mean_p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _calibrate_saturating_intercept(eta_no_b0: np.ndarray, *, q: float = 0.95, p_cap: float = 0.98) -> float:
    """Choose b_sat so the q-th quantile of eta reaches p_cap (saturating top sites near 1)."""
    eta_q = float(np.quantile(eta_no_b0, q))
    logit_cap = math.log(p_cap / (1.0 - p_cap))
    return logit_cap - eta_q


def _calibrate_planted_c(idx_cell: np.ndarray, signs: np.ndarray, b0_plus_eta: np.ndarray,
                         target_delta: float, k: int) -> float:
    """Solve for scalar c in logit(p) = b0_plus_eta + c * s_x such that the expected
    marginal contrast k-way parameter theta_marg(c) - theta_marg(0) == target_delta.

    Uses 50-step bisection with pure NumPy bincount (zero BLAS, fully deterministic).
    """
    nc = 1 << k
    sx_obs = signs[idx_cell]
    p0 = _sigmoid(b0_plus_eta)
    m1_0 = np.bincount(idx_cell, weights=p0, minlength=nc)
    m0_0 = np.bincount(idx_cell, weights=1.0 - p0, minlength=nc)
    th0 = float(np.sum(signs * (np.log(np.maximum(m1_0, 1e-12)) - np.log(np.maximum(m0_0, 1e-12)))))

    def f(c: float) -> float:
        pc = _sigmoid(b0_plus_eta + c * sx_obs)
        m1 = np.bincount(idx_cell, weights=pc, minlength=nc)
        m0 = np.bincount(idx_cell, weights=1.0 - pc, minlength=nc)
        return float(np.sum(signs * (np.log(np.maximum(m1, 1e-12)) - np.log(np.maximum(m0, 1e-12))))) - th0

    step = max(abs(target_delta) / float(nc), 0.25)
    if target_delta >= 0.0:
        lo_c, hi_c = 0.0, max(step * 4.0, 0.5)
        while f(hi_c) < target_delta and hi_c < 30.0:
            hi_c *= 2.0
    else:
        lo_c, hi_c = min(-step * 4.0, -0.5), 0.0
        while f(lo_c) > target_delta and lo_c > -30.0:
            lo_c *= 2.0
    for _ in range(50):
        mid = 0.5 * (lo_c + hi_c)
        if f(mid) < target_delta:
            lo_c = mid
        else:
            hi_c = mid
    return 0.5 * (lo_c + hi_c)


def _fit_additive_mixture_em(fg_codes: np.ndarray, bg_codes: np.ndarray, init_pi: float,
                             n_iter: int = 15) -> tuple[float, np.ndarray]:
    """Fit a 2-component mixture to fg: w_pi * independent_PWM + (1 - w_pi) * bg_marginals.

    Zero k >= 2 interactions. Pure NumPy bincount (zero BLAS, fully deterministic).
    """
    L = fg_codes.shape[1]
    fg_i = np.asarray(fg_codes, dtype=np.int64)
    bg_i = np.asarray(bg_codes, dtype=np.int64)
    p_bg_m = np.array([np.bincount(bg_i[:, i], minlength=4) / max(len(bg_i), 1) for i in range(L)], dtype=np.float64)
    p_bg_m = np.clip(p_bg_m, 1e-4, 1.0)
    p_bg_m /= p_bg_m.sum(axis=1, keepdims=True)
    p_mot = np.array([np.bincount(fg_i[:, i], minlength=4) / max(len(fg_i), 1) for i in range(L)], dtype=np.float64)
    p_mot = np.clip(p_mot, 1e-4, 1.0)
    p_mot /= p_mot.sum(axis=1, keepdims=True)
    w_pi = float(np.clip(init_pi, 0.05, 0.95))
    pos_idx = np.arange(L)[None, :]
    log_p_bg = np.sum(np.log(p_bg_m[pos_idx, fg_i]), axis=1)
    for _ in range(n_iter):
        ll1 = np.sum(np.log(p_mot[pos_idx, fg_i]), axis=1) + math.log(w_pi)
        ll0 = log_p_bg + math.log(1.0 - w_pi)
        r1 = 1.0 / (1.0 + np.exp(np.clip(ll0 - ll1, -40.0, 40.0)))
        w_pi = float(np.clip(np.mean(r1), 0.05, 0.98))
        for i in range(L):
            cnt = np.bincount(fg_i[:, i], weights=r1, minlength=4) + 1.0
            p_mot[i] = cnt / float(np.sum(cnt))
    return w_pi, p_mot


# ---------------------------------------------------------------------------
# Dataset loaders (a: SELEX, b: CTCF/MAX, c: RBFOX2, d: Exd-Hox inspection)
# ---------------------------------------------------------------------------
def select_selex_datasets(n_tfs: int) -> tuple[list[dict], dict]:
    """Fixed rule: multi-library TFs sharing same truth.json PWM (w<=12),
    libs with >=1000 dedup in-bounds fg reads scoring >=0.5*max, >=2x enrichment over bg,
    and >=5000 dedup in-bounds bg reads. Rank by min(fg_A, fg_B, bg_A, bg_B) descending."""
    by_tf = defaultdict(list)
    for d in sorted(os.listdir(SELEX_DIR)):
        p = os.path.join(SELEX_DIR, d)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "truth.json")):
            by_tf[d.split("_")[0]].append(d)

    cands = []
    n_multi = 0
    for tf, dirs in sorted(by_tf.items()):
        if len(dirs) < 2:
            continue
        n_multi += 1
        with open(os.path.join(SELEX_DIR, dirs[0], "truth.json")) as f:
            tr0 = json.load(f)
        pwm0 = np.asarray(tr0["pwms"][-1], dtype=np.float64)
        w = pwm0.shape[0]
        if w > 12:
            continue
        lo = sr.pwm_logodds(pwm0)
        maxsc = float(lo.max(axis=1).sum())
        lib_infos = []
        for d in dirs:
            with open(os.path.join(SELEX_DIR, d, "truth.json")) as f:
                tr = json.load(f)
            if len(tr["pwms"][-1]) != w:
                continue
            fg_raw = sr.read_fasta(os.path.join(SELEX_DIR, d, "fg.fa"))
            bg_raw = sr.read_fasta(os.path.join(SELEX_DIR, d, "bg.fa"))
            L = len(fg_raw[0])
            if L < w + 2 * FLANK:
                continue
            fg_win, fg_st, fg_ge05_mask = anchor_reads(fg_raw, lo, flank=FLANK, both_strands=True, return_ge05_mask=True)
            bg_win, bg_st = anchor_reads(bg_raw, lo, flank=FLANK, both_strands=True)
            fg_rate = fg_st["n_score_ge_05"] / max(fg_st["n_anchored"], 1)
            bg_rate = bg_st["n_score_ge_05"] / max(bg_st["n_anchored"], 1)
            enr = fg_rate / max(bg_rate, 1e-6)
            if fg_st["n_score_ge_05"] >= 1000 and enr >= 2.0 and bg_st["n_anchored"] >= 5000:
                lib_infos.append(dict(
                    dir=d, cycle=tr.get("cycle"), read_length=L, w=w,
                    consensus=tr["truth"][0], enrichment_ge05=round(float(enr), 3),
                    fg_stats=fg_st, bg_stats=bg_st, fg_win=fg_win, bg_win=bg_win,
                    fg_ge05_mask=fg_ge05_mask,
                    pwm_match_ref=bool(np.allclose(np.asarray(tr["pwms"][-1], float), pwm0, atol=1e-6)),
                ))
        if len(lib_infos) >= 2:
            lib_infos.sort(key=lambda x: min(x["fg_stats"]["n_anchored"], x["bg_stats"]["n_anchored"]), reverse=True)
            a, b = lib_infos[0], lib_infos[1]
            score = min(a["fg_stats"]["n_anchored"], b["fg_stats"]["n_anchored"],
                        a["bg_stats"]["n_anchored"], b["bg_stats"]["n_anchored"])
            cands.append((score, tf, a, b, lo))

    cands.sort(key=lambda x: (-x[0], x[1]))
    chosen = []
    for score, tf, a, b, lo in cands[:n_tfs]:
        chosen.append(dict(
            name=f"SELEX_{tf}",
            tf=tf,
            source="ht_selex",
            independent_replicate=True,
            motif_w=a["w"],
            window_L=a["w"] + 2 * FLANK,
            consensus=a["consensus"],
            strand_rule="both",
            pwm_rule=f"truth.json last PWM ({a['dir']}), log-odds pseudo=0.01",
            disc_lib=a["dir"],
            rep_lib=b["dir"],
            fg_disc=a["fg_win"], bg_disc=a["bg_win"],
            fg_disc_ge05_mask=a["fg_ge05_mask"],
            fg_rep=b["fg_win"], bg_rep=b["bg_win"],
            fg_disc_stats=a["fg_stats"], bg_disc_stats=a["bg_stats"],
            fg_rep_stats=b["fg_stats"], bg_rep_stats=b["bg_stats"],
            disc_enrichment_ge05=a["enrichment_ge05"],
            rep_enrichment_ge05=b["enrichment_ge05"],
            disc_cycle=a["cycle"], rep_cycle=b["cycle"],
        ))
    sel_meta = dict(
        rule=(
            f"Multi-library TFs in {SELEX_DIR} with >=2 libraries sharing the same truth.json PWM length "
            f"(w <= 12), each library having >=1,000 dedup in-bounds fg reads with score >= 0.5*max, "
            f">=2.0x motif enrichment over bg, and >=5,000 dedup in-bounds bg reads; ranked by "
            f"min(M_fg_A, M_fg_B, M_bg_A, M_bg_B) descending, top {n_tfs} selected."
        ),
        n_total_tfs_with_multi_lib=n_multi,
        n_qualifying_tfs=len(cands),
        qualifying_order=[f"{tf}({sc})" for sc, tf, *_ in cands],
        selected=[c["name"] for c in chosen],
    )
    return chosen, sel_meta


def load_ctcf_max(quick: bool) -> list[dict]:
    specs = [
        dict(
            name="CTCF_jolma2013", tf="CTCF",
            fg_disc_fn="CTCF_full_AJ_TAGCGA20NGCT_3_ERR173156.fastq.gz", disc_label="cycle3",
            fg_rep_fn="CTCF_full_AJ_TAGCGA20NGCT_1_ERR173154.fastq.gz", rep_label="cycle1_non_indep",
            bg_fn="ZeroCycle_TAGCGA20NGCT_0_0_ERR195859.fastq.gz",
            seed_motif="CCACTAGGGGGC",
        ),
        dict(
            name="MAX_jolma2013", tf="MAX",
            fg_disc_fn="MAX_TGACCT20NGA_Y_4_ERR195308.fastq.gz", disc_label="cycle4",
            fg_rep_fn="MAX_TGACCT20NGA_Y_3_ERR195307.fastq.gz", rep_label="cycle3_non_indep",
            bg_fn="ZeroCycle_TGACCT20NGA_0_0_ERR196017.fastq.gz",
            seed_motif="ACCACGTGGT",
        ),
    ]
    if quick:
        specs = [s for s in specs if s["tf"] == "MAX"]
    out = []
    for sp in specs:
        fg_d_raw = read_fastq_seqs(os.path.join(CTCF_MAX_DIR, sp["fg_disc_fn"]))
        fg_r_raw = read_fastq_seqs(os.path.join(CTCF_MAX_DIR, sp["fg_rep_fn"]))
        bg_raw = read_fastq_seqs(os.path.join(CTCF_MAX_DIR, sp["bg_fn"]))
        seed_lo = sr.pwm_logodds(seed_pwm(sp["seed_motif"], 0.85), pseudo=0.0)
        fg_d_u = hs.collapse_duplicates(filter_acgt(fg_d_raw)).unique
        lo, n_ref = refine_pwm_one_round(fg_d_u, seed_lo, score_frac=0.6, pseudo=0.01)
        fg_d_w, fg_d_st, fg_d_ge05 = anchor_reads(fg_d_raw, lo, flank=FLANK, both_strands=True, return_ge05_mask=True)
        fg_r_w, fg_r_st = anchor_reads(fg_r_raw, lo, flank=FLANK, both_strands=True)
        bg_w, bg_st = anchor_reads(bg_raw, lo, flank=FLANK, both_strands=True)
        w = len(sp["seed_motif"])
        out.append(dict(
            name=sp["name"], tf=sp["tf"], source="selex_ctcf_max_jolma2013",
            independent_replicate=False,
            non_independent_note="Earlier cycle from the same SELEX selection; consistency check only.",
            motif_w=w, window_L=w + 2 * FLANK, consensus=sp["seed_motif"], strand_rule="both",
            pwm_rule=f"Canonical seed {sp['seed_motif']} (0.85/0.05) refined 1 round on {sp['disc_label']} reads >=0.6*max (n={n_ref})",
            disc_lib=sp["fg_disc_fn"], rep_lib=sp["fg_rep_fn"],
            fg_disc=fg_d_w, bg_disc=bg_w, fg_rep=fg_r_w, bg_rep=bg_w,
            fg_disc_ge05_mask=fg_d_ge05,
            fg_disc_stats=fg_d_st, bg_disc_stats=bg_st, fg_rep_stats=fg_r_st, bg_rep_stats=bg_st,
            disc_cycle=sp["disc_label"], rep_cycle=sp["rep_label"],
        ))
    return out


def _kmer_freq_dict(seqs: list[str], k: int) -> dict[str, float]:
    c = Counter()
    tot = 0
    for s in seqs:
        n = len(s)
        for j in range(n - k + 1):
            c[s[j:j + k]] += 1
        tot += (n - k + 1)
    return {km: cnt / max(tot, 1) for km, cnt in c.items()}


def _match_rbfox2_tsv(tsv_path: str, fb: dict[str, float], fi: dict[str, float]) -> dict:
    with open(tsv_path) as f:
        concs = f.readline().strip().split("\t")[1:]
        rows = {}
        for line in f:
            parts = line.strip().split("\t")
            rows[parts[0]] = [float(x) for x in parts[1:]]
    kms = sorted(rows.keys())
    emp = np.array([fb.get(km, 0.0) / max(fi.get(km, 1e-12), 1e-12) for km in kms])
    by_conc = {}
    best_c, best_corr = None, -1.0
    for ci, cname in enumerate(concs):
        tv = np.array([rows[km][ci] for km in kms])
        corr = float(np.corrcoef(emp, tv)[0, 1])
        mae = float(np.mean(np.abs(emp - tv)))
        by_conc[cname] = dict(corr=round(corr, 5), mae=round(mae, 5), top_kmer_tsv=round(float(rows[kms[0]][ci]), 4))
        if corr > best_corr:
            best_corr, best_c = corr, cname
    top_km = max(rows.keys(), key=lambda km: max(rows[km]))
    return dict(
        tsv=os.path.basename(tsv_path),
        top_kmer=top_km,
        top_kmer_emp_R=round(float(fb.get(top_km, 0.0) / max(fi.get(top_km, 1e-12), 1e-12)), 4),
        top_kmer_tsv_by_conc={c: round(float(rows[top_km][i]), 4) for i, c in enumerate(concs)},
        best_matching_conc_nM=int(best_c) if best_c is not None else None,
        best_corr=round(best_corr, 5),
        peak_conc_nM=int(concs[int(np.argmax(rows[top_km]))]),
        by_conc=by_conc,
    )


def load_rbfox2(quick: bool) -> dict:
    os.makedirs(CACHE_DIR, exist_ok=True)
    max_stream = 100000 if quick else 500000
    max_unique = 40000 if quick else 150000
    cache_tag = f"rbfox2_s{max_stream}_u{max_unique}_f{FLANK}"
    cache_meta = os.path.join(CACHE_DIR, cache_tag + ".json")
    cache_fg = os.path.join(CACHE_DIR, cache_tag + ".fg.txt")
    cache_bg = os.path.join(CACHE_DIR, cache_tag + ".bg.txt")
    if os.path.exists(cache_meta) and os.path.exists(cache_fg) and os.path.exists(cache_bg):
        with open(cache_meta) as f:
            meta = json.load(f)
        fg_w = [l.strip() for l in open(cache_fg) if l.strip()]
        bg_w = [l.strip() for l in open(cache_bg) if l.strip()]
        lo = sr.pwm_logodds(seed_pwm("TGCATG", 0.85), pseudo=0.0)
        maxsc = float(lo.max(axis=1).sum())
        fg_c = encode_dna_codes(fg_w).astype(np.int64)
        sc_core = lo[np.arange(6), fg_c[:, FLANK:FLANK + 6]].sum(axis=1)
        meta["fg_disc"] = fg_w
        meta["bg_disc"] = bg_w
        meta["fg_disc_ge05_mask"] = (sc_core >= 0.5 * maxsc)
        return meta

    fg_raw = read_fastq_seqs(os.path.join(RBFOX2_DIR, "ENCFF002DHC_RBFOX2_bound.fastq.gz"),
                             max_reads=max_stream, trim_len=40)
    bg_raw = read_fastq_seqs(os.path.join(RBFOX2_DIR, "ENCFF002DHJ_ENCSR564NVP_input.fastq.gz"),
                             max_reads=max_stream, trim_len=40)
    fg_acgt = filter_acgt(fg_raw)
    bg_acgt = filter_acgt(bg_raw)
    m5 = _match_rbfox2_tsv(os.path.join(RBFOX2_DIR, "ENCFF002DFE.tsv"),
                           _kmer_freq_dict(fg_acgt, 5), _kmer_freq_dict(bg_acgt, 5))
    m6 = _match_rbfox2_tsv(os.path.join(RBFOX2_DIR, "ENCFF002DFF.tsv"),
                           _kmer_freq_dict(fg_acgt, 6), _kmer_freq_dict(bg_acgt, 6))
    lo = sr.pwm_logodds(seed_pwm("TGCATG", 0.85), pseudo=0.0)
    fg_w, fg_st, fg_ge05 = anchor_reads(fg_raw, lo, flank=FLANK, both_strands=False,
                                        max_unique=max_unique, return_ge05_mask=True)
    bg_w, bg_st = anchor_reads(bg_raw, lo, flank=FLANK, both_strands=False, max_unique=max_unique)

    meta = dict(
        name="RBFOX2_rbns", tf="RBFOX2", source="rbns_encode_rbfox2",
        independent_replicate=False,
        no_replicate_reason="Single bound FASTQ (ENCFF002DHC) and matched input (ENCFF002DHJ) in archive.",
        motif_w=6, window_L=6 + 2 * FLANK, consensus="TGCATG", strand_rule="forward_only (ssRNA)",
        pwm_rule="Canonical 6-nt RBFOX2 motif TGCATG (0.85/0.05), forward strand only, 3' adapter trimmed (read[:40])",
        disc_lib="ENCFF002DHC_RBFOX2_bound.fastq.gz", rep_lib=None,
        fg_disc_stats=fg_st, bg_disc_stats=bg_st,
        concentration_check=dict(
            kmer5=m5, kmer6=m6,
            is_saturating=False,
            note=(
                f"ENCFF002DHC matches ~{m5['best_matching_conc_nM']} nM on 5-mers (r={m5['best_corr']}, "
                f"GCATG R={m5['top_kmer_emp_R']} vs peak {m5['peak_conc_nM']} nM R={m5['top_kmer_tsv_by_conc'][str(m5['peak_conc_nM'])]}). "
                "This is a deeply sub-binding concentration, NOT a saturating concentration; saturation alone "
                "should not manufacture negative interaction terms here, though binding enrichment is also very weak."
            ),
        ),
        stream_limit_per_file=max_stream,
        max_unique_per_group=max_unique,
    )
    with open(cache_meta, "w") as f:
        json.dump(jclean(meta), f, indent=1)
    with open(cache_fg, "w") as f:
        f.write("\n".join(fg_w) + "\n")
    with open(cache_bg, "w") as f:
        f.write("\n".join(bg_w) + "\n")
    meta["fg_disc"] = fg_w
    meta["bg_disc"] = bg_w
    meta["fg_disc_ge05_mask"] = fg_ge05
    return meta


def inspect_exdhox() -> dict:
    tar_p = os.path.join(EXDHOX_DIR, "GSE65073_RAW.tar")
    hdrs = Counter()
    examples = {}
    n_files = 0
    with tarfile.open(tar_p, "r") as tf:
        names = sorted(tf.getnames())
        n_files = len(names)
        for nm in names:
            fh = tf.extractfile(nm)
            if fh is None:
                continue
            with gzip.open(fh, "rt") as gz:
                h = gz.readline().strip()
                if h.startswith("Kmer\t"):
                    hdrs[h] += 1
                else:
                    hdrs["<headerless>"] += 1
                if nm in ("GSM1586782_ScrWT_Exd_12mer.txt.gz", "GSM1586799_UbxIa2_Exd_14mer.txt.gz"):
                    vals = []
                    lines = []
                    n_rows = 0
                    n_int = 0
                    rc_sym_hits = 0
                    row_map = {}
                    for line in gz:
                        parts = line.strip().split("\t")
                        if len(parts) < 2:
                            continue
                        km, val = parts[0], float(parts[1])
                        n_rows += 1
                        if len(lines) < 3:
                            lines.append(f"{km}\t{parts[1]}")
                        if val == int(val):
                            n_int += 1
                        vals.append(val)
                        if len(row_map) < 2000:
                            row_map[km] = val
                    for km, val in list(row_map.items())[:200]:
                        rc = km.translate(COMP)[::-1]
                        if rc in row_map and abs(row_map[rc] - val) < 1e-6:
                            rc_sym_hits += 1
                    examples[nm] = dict(
                        header=h, n_rows=n_rows, min_val=round(min(vals), 6),
                        max_val=round(max(vals), 6), n_integer_vals=n_int,
                        rc_symmetric_of_first_200=rc_sym_hits, sample_rows=lines,
                    )
    return dict(
        name="ExdHox_slattery2011",
        status="SKIPPED",
        n_files_in_tar=n_files,
        headers=dict(hdrs),
        examples=examples,
        reason=(
            "GSE65073_RAW.tar contains normalized, truncated relative-affinity tables (51 'Kmer\\trelKa', "
            "3 'Kmer\\tnorm', 1 headerless relKa) with float values in (0, 1] scaled to max=1, no raw "
            "integer read counts, no library depth, variable truncation thresholds, and reverse-complement "
            "duplicated rows. These cannot be converted into independent read rows without fabricating "
            "sample size M (which determines all test statistics and p-values). Skipped honestly per brief."
        ),
    )


# ---------------------------------------------------------------------------
# Verification helper (Addendum item 2: dominant pair + M17 unmerged omnibus)
# ---------------------------------------------------------------------------
def verify_hit_subset(hits, mask, seq_fg_arr, ds_fg, *, n_boot: int, seed: int,
                      cap: int = VERIFY_CAP, priority_mask=None) -> dict:
    """Run hgsse.hits.verify on the bound group (ds_fg) for the masked hits.

    If n_calls > cap and priority_mask is provided, indices in (mask & priority_mask)
    are verified first so beyond-lower-order hits are never dropped by the cap.
    """
    idx = np.flatnonzero(mask)
    n_total = int(idx.size)
    if n_total == 0:
        return dict(
            n_calls=0, n_verified=0, capped=False,
            n_dp_pass=0, n_dp_nominal=0,
            n_omnibus_ok=0, n_omnibus_pass_05=0, n_omnibus_pass_bonf=0,
            n_omnibus_doubtful=0, n_omnibus_unavailable=0, n_omnibus_too_large=0,
            n_omnibus_boot_nan=0, n_both_pass_05=0,
            dp_pass_rate=None, omnibus_pass_rate_05=None, both_pass_rate_05=None,
            both_pass_orig_idx=[], dp_pass_orig_idx=[], om_pass_orig_idx=[],
        )
    capped = n_total > cap
    if capped and priority_mask is not None:
        pm = np.asarray(priority_mask, dtype=bool)
        pri = np.flatnonzero(mask & pm)
        rest = np.flatnonzero(mask & ~pm)
        sel = np.concatenate([pri, rest])[:cap]
    elif capped:
        sel = idx[:cap]
    else:
        sel = idx
    sub = hhits.Hits(
        rank=np.asarray(hits.rank)[sel],
        loci=np.asarray(hits.loci)[sel],
        columns=np.asarray(hits.columns)[sel],
        score=np.asarray(hits.score)[sel],
        data={"g2": np.asarray(hits.g2)[sel]},
        meta={},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        v = hhits.verify(sub, seq_fg_arr, ds_fg, n_boot=n_boot, seed=seed, add_columns=False)
    n_ver = len(sub)
    dp_c = np.asarray(v["dp_confirmed"], dtype=bool)
    dp_lp = np.asarray(v["dp_log10_p_exact"], dtype=float)
    dp_nom = np.isfinite(dp_lp) & (dp_lp <= LOG05)
    st = np.asarray(v["omnibus_status"]).astype(str)
    ok = (st == "ok")
    unavail = (st == "unavailable")
    too_large = (st == "too_large")
    doubt = np.asarray(v["omnibus_chi2_doubtful"], dtype=bool) & ok
    chi_lp = np.asarray(v["omnibus_log10_p"], dtype=float)
    bt_lp = np.asarray(v["omnibus_log10_p_boot"], dtype=float)
    bt_fin = np.isfinite(bt_lp) & ok
    # Use bootstrap p where chi2 is doubtful and boot is finite, else chi2 p
    om_p = np.where(doubt & bt_fin, bt_lp, chi_lp)
    om_pass_05 = ok & np.isfinite(om_p) & (om_p <= LOG05)
    bonf_thr = math.log10(ALPHA / max(n_ver, 1))
    om_pass_bonf = ok & np.isfinite(om_p) & (om_p <= bonf_thr)
    both_05 = dp_c & om_pass_05
    # Map verified pass mask back to original hit indices
    both_pass_orig = [int(sel[i]) for i in np.flatnonzero(both_05)]
    dp_pass_orig = [int(sel[i]) for i in np.flatnonzero(dp_c)]
    om_pass_orig = [int(sel[i]) for i in np.flatnonzero(om_pass_05)]
    return dict(
        n_calls=n_total,
        n_verified=n_ver,
        capped=capped,
        n_dp_pass=int(dp_c.sum()),
        n_dp_nominal=int(dp_nom.sum()),
        n_omnibus_ok=int(ok.sum()),
        n_omnibus_pass_05=int(om_pass_05.sum()),
        n_omnibus_pass_bonf=int(om_pass_bonf.sum()),
        n_omnibus_doubtful=int(doubt.sum()),
        n_omnibus_unavailable=int(unavail.sum()),
        n_omnibus_too_large=int(too_large.sum()),
        n_omnibus_boot_nan=int((ok & ~bt_fin).sum()),
        n_both_pass_05=int(both_05.sum()),
        dp_pass_rate=round(float(dp_c.mean()), 4),
        omnibus_pass_rate_05=round(float(om_pass_05[ok].mean()), 4) if ok.any() else None,
        both_pass_rate_05=round(float(both_05.mean()), 4),
        both_pass_orig_idx=both_pass_orig,
        dp_pass_orig_idx=dp_pass_orig,
        om_pass_orig_idx=om_pass_orig,
    )


# ---------------------------------------------------------------------------
# Gate G5: Slim (LearnDependencyModelWeb.jar) + Python Markov/All-pairs
# ---------------------------------------------------------------------------
def _ensure_slim_jar() -> str | None:
    src = os.path.join(TOOL_SLIM_DIR, "LearnDependencyModelWeb.jar")
    if not os.path.exists(src):
        return None
    os.makedirs(SLIM_SCRATCH_DIR, exist_ok=True)
    dst = os.path.join(SLIM_SCRATCH_DIR, "LearnDependencyModelWeb.jar")
    if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
        shutil.copy2(src, dst)
    return dst


def run_slim_on_dataset(name: str, fg_seqs: list[str], bg_seqs: list[str], *,
                        hit_loci_list: list[list[int]], max_seqs: int = 8000,
                        seed: int = 0) -> dict:
    jar = _ensure_slim_jar()
    if jar is None:
        return dict(ran=False, reason="LearnDependencyModelWeb.jar not found")
    if not os.path.exists(JAVA_BIN):
        return dict(ran=False, reason=f"{JAVA_BIN} not found")
    work = os.path.join(SLIM_SCRATCH_DIR, f"run_{name}")
    if os.path.exists(work):
        shutil.rmtree(work)
    extra = os.path.join(work, "extra")
    newf = os.path.join(work, "newf")
    os.makedirs(extra, exist_ok=True)
    os.makedirs(newf, exist_ok=True)
    rng = np.random.default_rng(det_seed(seed, name, "slim"))
    n_fg = min(len(fg_seqs), max_seqs // 2)
    n_bg = min(len(bg_seqs), max_seqs // 2)
    fg_idx = rng.choice(len(fg_seqs), size=n_fg, replace=False) if len(fg_seqs) > n_fg else np.arange(len(fg_seqs))
    bg_idx = rng.choice(len(bg_seqs), size=n_bg, replace=False) if len(bg_seqs) > n_bg else np.arange(len(bg_seqs))
    fa_path = os.path.join(work, "train.fa")
    with open(fa_path, "w") as f:
        for idx in fg_idx:
            f.write(f"> signal: 10.0\n{fg_seqs[int(idx)]}\n")
        for idx in bg_idx:
            f.write(f"> signal: 1.0\n{bg_seqs[int(idx)]}\n")
    cfg_path = os.path.join(work, "script.xml")
    with open(cfg_path, "w") as f:
        f.write(
            "<LearnDependencyModel_ps_Input_data>\nAnnotated FastA</LearnDependencyModel_ps_Input_data>\n"
            "<LearnDependencyModel_ps_Input_data_opt0_ps_Input_sequences>\n<value>\n"
            f"{fa_path}</value>\n<extension>\nfasta</extension>\n"
            "</LearnDependencyModel_ps_Input_data_opt0_ps_Input_sequences>\n"
            "<LearnDependencyModel_ps_Model_type>\nSlim</LearnDependencyModel_ps_Model_type>\n"
            "<LearnDependencyModel_ps_Background_order>\n-1</LearnDependencyModel_ps_Background_order>\n"
            "<LearnDependencyModel_ps_Equivalent_sample_size>\n4.0</LearnDependencyModel_ps_Equivalent_sample_size>\n"
        )
    summary_path = os.path.join(work, "summary.html")
    cmd = [JAVA_BIN, "-Xms128M", "-Xmx2G", "-jar", jar, "--run", cfg_path, summary_path, "1", newf, extra]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=180)
    except Exception as exc:
        return dict(ran=False, reason=f"Slim subprocess error: {exc}", command=" ".join(cmd))
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        return dict(
            ran=False, returncode=proc.returncode, command=" ".join(cmd),
            stderr=proc.stderr[:500], stdout=proc.stdout[:500], seconds=round(dt, 2),
        )
    xml_files = [os.path.join(newf, fn) for fn in os.listdir(newf) if fn.endswith("_xml")]
    if not xml_files:
        return dict(ran=False, returncode=0, reason="No classifier XML output found", seconds=round(dt, 2))
    slim_el = ET.parse(xml_files[0]).getroot().find(".//SLIM")
    if slim_el is None:
        return dict(ran=False, returncode=0, reason="No <SLIM> element in output XML", seconds=round(dt, 2))

    def parse_arr(el):
        pe = [c for c in el if c.tag == "pos"]
        return [parse_arr(x) for x in pe] if pe else float(el.text)

    comp = parse_arr(slim_el.find("componentMixtureParameters"))
    anc = parse_arr(slim_el.find("ancestorMixtureParameters"))
    L = len(comp)
    edges = {}
    for pos in range(L):
        cw = np.array(comp[pos], dtype=np.float64)
        cw = np.exp(cw - cw.max())
        cw /= cw.sum()
        p_dep = float(cw[1]) if len(cw) > 1 else 0.0
        if p_dep > 0 and len(anc[pos]) > 1:
            aw = np.array(anc[pos][1], dtype=np.float64)
            aw = np.exp(aw - aw.max())
            aw /= aw.sum()
            for j, w in enumerate(aw):
                parent = pos - 1 - j  # verified: Jstacs stores ancestors by distance j+1
                eff_w = p_dep * float(w)
                edges[f"{parent}->{pos}"] = round(eff_w, 4)
    top_edges = sorted(edges.items(), key=lambda kv: -kv[1])[:12]
    hit_reports = []
    for loci in hit_loci_list:
        loci_s = sorted(int(x) for x in loci)
        pair_w = {}
        for a_i in range(len(loci_s)):
            for b_i in range(a_i + 1, len(loci_s)):
                u, v = loci_s[a_i], loci_s[b_i]
                pair_w[f"{u}->{v}"] = edges.get(f"{u}->{v}", 0.0)
        max_w = max(pair_w.values()) if pair_w else 0.0
        hit_reports.append(dict(
            loci=loci_s, pair_weights=pair_w, max_pair_weight=round(max_w, 4),
            has_strong_dep_gt_010=bool(max_w > 0.10),
        ))
    return dict(
        ran=True, n_train_fg=int(len(fg_idx)), n_train_bg=int(len(bg_idx)),
        L=L, top_edges=[dict(edge=k, weight=v) for k, v in top_edges],
        hit_reports=hit_reports[:50],
        n_hit_reports_total=len(hit_reports),
        n_hits_strong_dep_gt_010=sum(1 for hr in hit_reports if hr["has_strong_dep_gt_010"]),
        held_out_likelihood_available=False,
        held_out_likelihood_note=(
            "LearnDependencyModelWeb.jar exposes only model training (--run) and no CLI command "
            "for scoring held-out sequences; complemented by the Python Markov-1 & all-pairs G5 checks."
        ),
        note="Slim models single-parent (order <= 1) inhomogeneous dependencies; ancestor index j maps to parent = pos - 1 - j.",
        slim_seconds=round(dt, 2),
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="Run a small, fast subset exercising every gate")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (capped at 6)")
    ap.add_argument("--outdir", default=RESULTS_DIR)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--md-only", action="store_true", help="Re-render Markdown from JSON without scanning")
    ap.add_argument("--record-g6", nargs=2, metavar=("JSON_T3", "JSON_T6"),
                    help="Verify G6 determinism between two quick JSONs (excluding timings) and record into --target")
    ap.add_argument("--target", default=None, help="Target JSON path to update for --record-g6")
    args = ap.parse_args()

    if args.record_g6:
        j3_path, j6_path = args.record_g6
        t_path = args.target
        if not t_path:
            raise SystemExit("--record-g6 requires --target <target_json>")
        record_g6_and_render(j3_path, j6_path, t_path)
        return

    omp_env = os.environ.get("OMP_NUM_THREADS")
    if args.threads is not None:
        n_threads = max(1, min(int(args.threads), MAX_THREADS))
    elif omp_env is not None and omp_env.isdigit():
        n_threads = max(1, min(int(omp_env), MAX_THREADS))
    else:
        n_threads = MAX_THREADS

    stem = "binding_k34.quick" if args.quick else "binding_k34"
    jpath = os.path.join(args.outdir, stem + ".json")
    mpath = os.path.join(args.outdir, stem + ".md")

    if args.md_only:
        with open(jpath) as f:
            out = json.load(f)
        with open(mpath, "w") as f:
            f.write(render_md(out))
        print(f"re-rendered {mpath}", flush=True)
        return

    T0 = time.perf_counter()
    timing_acc = dict(
        omp_num_threads=omp_env,
        threads_used=n_threads,
        n_scans=0,
        n_cuda_scans=0,
        scan_seconds=0.0,
        gpu_lock_wait_seconds=0.0,
        load_seconds=0.0,
        fit_seconds=0.0,
        verify_seconds=0.0,
        slim_seconds=0.0,
        load_affected_note="Shared machine with gpu.lock contention; timings are load-affected.",
    )
    log = lambda s: print(s, flush=True)  # noqa: E731

    n_selex = 3 if args.quick else 8
    n_g3_sims = 6 if args.quick else 20
    n_g2_plants_per_ds = 4 if args.quick else 8
    n_mix_sims = 4 if args.quick else 10
    n_verify_boot = 100 if args.quick else 200
    ks = (3, 4)
    g2_mults = (0.5, 1.0, 2.0)

    # ---- Step 1: Load datasets (in required order: SELEX, CTCF/MAX, RBFOX2, Exd-Hox) ----
    t_load = time.perf_counter()
    log(f"Loading HT-SELEX top-{n_selex} multi-library TFs...")
    selex_ds, selex_sel_meta = select_selex_datasets(n_selex)
    log(f"  selected: {[d['name'] for d in selex_ds]}")

    log("Loading CTCF / MAX (Jolma 2013)...")
    cm_ds = load_ctcf_max(args.quick)
    log(f"  loaded: {[d['name'] for d in cm_ds]}")

    log("Loading RBFOX2 (ENCODE RBNS)...")
    rb_ds = load_rbfox2(args.quick)
    log(f"  RBFOX2 anchored: fg={len(rb_ds['fg_disc'])}, bg={len(rb_ds['bg_disc'])}, "
        f"matched_conc={rb_ds['concentration_check']['kmer5']['best_matching_conc_nM']} nM")

    log("Inspecting Exd-Hox (Slattery 2011)...")
    exdhox_info = inspect_exdhox()
    log(f"  Exd-Hox status: {exdhox_info['status']}")
    timing_acc["load_seconds"] = time.perf_counter() - t_load

    datasets = selex_ds + cm_ds + [rb_ds]
    g2_ds_names = {d["name"] for d in selex_ds[:3]}

    # ---- Step 2: Pre-scan planning via hgsse.tuner (BEFORE looking at any real hit list) ----
    planning = []
    ds_summaries = []
    for d in datasets:
        name = d["name"]
        L = d["window_L"]
        fg_arr = np.array([list(s) for s in d["fg_disc"]], dtype="S1")
        bg_arr = np.array([list(s) for s in d["bg_disc"]], dtype="S1")
        ds_bg = hgsse.Dataset.from_numpy(bg_arr, alphabet="DNA", reduction="onehot",
                                         missing="error", min_maf=MIN_MAF, compact=False)
        ds_fg = hgsse.Dataset.from_numpy(fg_arr, alphabet="DNA", reduction="onehot",
                                         missing="error", min_maf=MIN_MAF, compact=False)
        mafs = np.minimum(ds_bg.col_freq, 1.0 - ds_bg.col_freq)[ds_bg.col_valid.astype(bool)]
        plan_k = {}
        for k in ks:
            topo = hgsse.Topology.window(k, L - 1)
            tf_est = htuner.testable_fraction(
                ds_bg, topo, n_samples=2000, seed=det_seed(args.seed, name, "plan", k),
                n_threads=n_threads,
            )
            pw = htuner.power(ds_bg.M, mafs, k, max(int(round(tf_est.n_testable)), 1), alpha=ALPHA)
            plan_k[str(k)] = dict(
                topology=f"window(k={k},W={L - 1})",
                candidates=int(topo.count(ds_bg.L, ds_bg.c)),
                testable_fraction=round(float(tf_est.fraction), 4),
                n_testable_est=int(round(tf_est.n_testable)),
                min_cell_median=round(float(tf_est.min_cell_median), 2),
                var_theta_median=_fl(tf_est.var_theta_median),
                z_threshold=round(float(pw["z_threshold"]), 4),
                eps_detectable=round(float(pw["eps_detectable"]), 5),
                underpowered=bool(pw["underpowered"]),
            )
        planning.append(dict(
            dataset=name, L=L, c=int(ds_bg.c), n_valid_bg=int(ds_bg.n_valid_cols),
            n_complement_dropped_bg=int(ds_bg.n_complement_dropped),
            orders=plan_k,
        ))
        ds_summaries.append(dict(
            name=name, tf=d["tf"], source=d["source"],
            independent_replicate=bool(d["independent_replicate"]),
            disc_lib=d["disc_lib"], rep_lib=d.get("rep_lib"),
            disc_cycle=d.get("disc_cycle"), rep_cycle=d.get("rep_cycle"),
            motif_w=d["motif_w"], window_L=L, consensus=d["consensus"],
            strand_rule=d["strand_rule"], pwm_rule=d["pwm_rule"],
            fg_disc_stats=d["fg_disc_stats"], bg_disc_stats=d["bg_disc_stats"],
            fg_rep_stats=d.get("fg_rep_stats"), bg_rep_stats=d.get("bg_rep_stats"),
            n_valid_cols_fg=int(ds_fg.n_valid_cols), n_valid_cols_bg=int(ds_bg.n_valid_cols),
            concentration_check=d.get("concentration_check"),
        ))

    planning_reason = (
        "Chosen once before viewing any hit list using hgsse.tuner.testable_fraction and power: "
        "every dataset is anchored to a compact fixed window around its core motif (L = 10..16 sites, "
        "FLANK = 2 bp each side, zero missing bases), so Topology.window(k, L - 1) exhaustively covers "
        "every k = 3 and k = 4 site tuple with no gap restriction, high testable fractions, and "
        "well-powered cells. reduction='onehot', min_maf=0.05, compact=False keeps locus indices "
        "aligned 1:1 across discovery, replicate, and input."
    )

    # ---- Step 3: Run G1, G2, G3, Real Scans + Verify, G4 ----
    g1_rows = []
    g2_rows = []
    g3_rows = []
    g3_sat_rows = []
    real_rows = []
    g4_rows = []
    g5_py_rows = []
    g5_slim_rows = []
    g3_cal_rows = []
    mixture_diag_rows = []

    for d in datasets:
        name = d["name"]
        L = d["window_L"]
        log(f"\n=== Dataset {name} (L={L}, fg={len(d['fg_disc'])}, bg={len(d['bg_disc'])}) ===")
        fg_seqs = d["fg_disc"]
        bg_seqs = d["bg_disc"]
        fg_codes = encode_dna_codes(fg_seqs)
        bg_codes = encode_dna_codes(bg_seqs)
        con_codes = np.vstack([bg_codes, fg_codes])
        fg_char = np.array([list(s) for s in fg_seqs], dtype="S1")
        bg_char = np.array([list(s) for s in bg_seqs], dtype="S1")
        con_char = np.vstack([bg_char, fg_char])
        labels_real = np.concatenate([np.zeros(len(bg_seqs), dtype=np.int64),
                                      np.ones(len(fg_seqs), dtype=np.int64)])

        ds_fg = hgsse.Dataset.from_numpy(fg_char, alphabet="DNA", reduction="onehot",
                                         missing="error", min_maf=MIN_MAF, compact=False)
        ds_bg = hgsse.Dataset.from_numpy(bg_char, alphabet="DNA", reduction="onehot",
                                         missing="error", min_maf=MIN_MAF, compact=False)
        ds_con = hgsse.Dataset.from_numpy(con_char, alphabet="DNA", reduction="onehot",
                                          missing="error", min_maf=MIN_MAF, compact=False)

        # Fit deterministic lower-order all-pairs logistic model to real fg vs bg
        t_fit = time.perf_counter()
        lo_model = _fit_logistic_lo(con_codes, labels_real, mode="all_pairs", reg=1e-3, maxiter=200)
        b0_fit = float(lo_model["theta"][0])
        eta_bg_no_b0 = _eval_logistic_eta(lo_model, bg_codes, include_intercept=False)
        target_p = float(np.clip(len(fg_seqs) / (len(fg_seqs) + len(bg_seqs)), 0.15, 0.35))
        b0_tp = _calibrate_intercept(eta_bg_no_b0, target_p)
        # Keep unsaturated G3 genuinely unsaturated: cap b0 so q99(p) <= 0.80
        b0_cap = math.log(0.80 / 0.20) - float(np.quantile(eta_bg_no_b0, 0.99))
        b0_star = min(b0_tp, b0_cap)
        p_bg_null = _sigmoid(b0_star + eta_bg_no_b0)
        # Saturating link on the full bg pool (q95 reaches 0.98)
        b_sat = _calibrate_saturating_intercept(eta_bg_no_b0, q=0.95, p_cap=0.98)
        p_bg_sat = _sigmoid(b_sat + eta_bg_no_b0)
        timing_acc["fit_seconds"] += time.perf_counter() - t_fit
        g3_cal_rows.append(dict(
            dataset=name,
            b0_fit=round(b0_fit, 4),
            b0_unsat=round(float(b0_star), 4),
            b0_cap_applied=bool(b0_cap < b0_tp),
            b_sat=round(float(b_sat), 4),
            target_p=round(target_p, 4),
            p_bg_null_mean=round(float(np.mean(p_bg_null)), 4),
            p_bg_null_q95=round(float(np.quantile(p_bg_null, 0.95)), 4),
            p_bg_null_q99=round(float(np.quantile(p_bg_null, 0.99)), 4),
            p_bg_sat_mean=round(float(np.mean(p_bg_sat)), 4),
        ))
        log(f"  all-pairs fit: conv={lo_model['converged']}, b0_fit={b0_fit:.3f}, b0_unsat={b0_star:.3f} "
            f"(mean_p={p_bg_null.mean():.3f}, q99={np.quantile(p_bg_null, 0.99):.3f}), "
            f"b_sat={b_sat:.3f} (mean_sat={p_bg_sat.mean():.3f})")

        # Prepare replicate contrast dataset if available
        has_rep = d.get("rep_lib") is not None and len(d.get("fg_rep", [])) >= 20 and len(d.get("bg_rep", [])) >= 20
        cs_rep = {}
        if has_rep:
            fg_r_char = np.array([list(s) for s in d["fg_rep"]], dtype="S1")
            bg_r_char = np.array([list(s) for s in d["bg_rep"]], dtype="S1")
            con_r_char = np.vstack([bg_r_char, fg_r_char])
            labels_rep = np.concatenate([np.zeros(len(d["bg_rep"]), dtype=np.int64),
                                         np.ones(len(d["fg_rep"]), dtype=np.int64)])
            ds_con_rep = hgsse.Dataset.from_numpy(con_r_char, alphabet="DNA", reduction="onehot",
                                                  missing="error", min_maf=MIN_MAF, compact=False)
            for k in ks:
                cs_rep[k] = hcon.build_contrast(labels_rep, ds_con_rep.bits, reference=0, n_threads=n_threads)

        # ---- G1: Null calibration (50/50 random split of bg) ----
        rng_g1 = np.random.default_rng(det_seed(args.seed, name, "G1_split"))
        perm_bg = rng_g1.permutation(len(bg_seqs))
        labels_g1 = np.zeros(len(bg_seqs), dtype=np.int64)
        labels_g1[perm_bg[len(bg_seqs) // 2:]] = 1

        for k in ks:
            topo = hgsse.Topology.window(k, L - 1)
            res_g1, dev_u, _, _, _ = run_scan_locked(
                ds_bg, topo, device_req=args.device, n_threads=n_threads,
                histogram=True, contrast=labels_g1, reference=0,
                max_log10_p_bonf=MAX_LOG10_P_BONF_RETAIN, timing_sink=timing_acc,
            )
            h_g1 = res_g1.hits
            n_calls_g1 = int((np.asarray(h_g1["log10_p_exact_bonf"]) <= LOG05).sum()) if len(h_g1) else 0
            hr = hist_rej_5pct(res_g1.histogram, res_g1.n_unidentifiable)
            # Also sample exact 5% rejection rate on up to 2,000 valid tuples
            rng_s = np.random.default_rng(det_seed(args.seed, name, "G1_exact_sample", k))
            _, cols_s = sr.sample_window_candidates(ds_bg, topo, 2000, rng_s)
            rej5_ex = None
            if cols_s.shape[0]:
                cs_g1 = res_g1.extra["sample_strata"]
                an_g1 = cs_g1.annotate(np.ascontiguousarray(cols_s), exact=True, n_threads=n_threads)
                ok_g1 = np.asarray(an_g1["n_informative_groups"]) >= 2
                if ok_g1.any():
                    rej5_ex = float(np.mean(np.asarray(an_g1["log10_p_exact"])[ok_g1] <= LOG05))
            g1_rows.append(dict(
                dataset=name, k=k, M_bg=len(bg_seqs),
                n_evaluated=int(res_g1.n_evaluated), n_testable=int(res_g1.n_testable),
                n_calls_exact_bonf=n_calls_g1,
                rej_5pct_asym=round(hr["rej_5pct_asym"], 5) if hr["rej_5pct_asym"] is not None else None,
                rej_5pct_exact_sample=round(rej5_ex, 5) if rej5_ex is not None else None,
                rej_5pct_in_band=(
                    hr["rej_5pct_asym"] is not None and 0.040 <= hr["rej_5pct_asym"] <= 0.060
                ),
                device=dev_u,
            ))
            log(f"  G1 k={k}: calls={n_calls_g1}, rej5_asym={hr['rej_5pct_asym']:.4f}, "
                f"rej5_exact={rej5_ex if rej5_ex is not None else -1:.4f}, dev={dev_u}")

        # ---- G3: Lower-order null (no planted term) + saturating link ----
        z_thr_99 = {}
        for k in ks:
            topo = hgsse.Topology.window(k, L - 1)
            sim_calls = []
            sim_max_z = []
            sim_ver_dp = 0
            sim_ver_om = 0
            sim_ver_both = 0
            sim_ver_n = 0
            sim_ver_ok_om = 0
            sim_ver_doubt = 0
            sim_ver_unavail = 0
            for r_i in range(n_g3_sims):
                rng_r = np.random.default_rng(det_seed(args.seed, name, "G3_unsat", k, r_i))
                y_sim = (rng_r.random(len(bg_seqs)) < p_bg_null).astype(np.int64)
                res_s, _, _, _, _ = run_scan_locked(
                    ds_bg, topo, device_req=args.device, n_threads=n_threads,
                    histogram=False, contrast=y_sim, reference=0,
                    max_log10_p_bonf=MAX_LOG10_P_BONF_RETAIN, timing_sink=timing_acc,
                )
                hs_i = res_s.hits
                if len(hs_i):
                    m_sig = np.asarray(hs_i["log10_p_exact_bonf"]) <= LOG05
                    nc = int(m_sig.sum())
                    az = np.abs(np.asarray(hs_i["z_contrast"], dtype=float))
                    az = az[np.isfinite(az)]
                    mz = float(az.max()) if az.size else 0.0
                    if nc > 0:
                        t_v = time.perf_counter()
                        fg_mask = (y_sim == 1)
                        seq_s_fg = bg_char[fg_mask]
                        ds_s_fg = hgsse.Dataset.from_numpy(
                            seq_s_fg, alphabet="DNA", reduction="onehot",
                            missing="error", min_maf=MIN_MAF, compact=False,
                        )
                        vs = verify_hit_subset(
                            hs_i, m_sig, seq_s_fg, ds_s_fg,
                            n_boot=n_verify_boot, seed=det_seed(args.seed, name, "G3_ver", k, r_i),
                        )
                        timing_acc["verify_seconds"] += time.perf_counter() - t_v
                        sim_ver_n += vs["n_verified"]
                        sim_ver_dp += vs["n_dp_pass"]
                        sim_ver_om += vs["n_omnibus_pass_05"]
                        sim_ver_both += vs["n_both_pass_05"]
                        sim_ver_ok_om += vs["n_omnibus_ok"]
                        sim_ver_doubt += vs["n_omnibus_doubtful"]
                        sim_ver_unavail += vs["n_omnibus_unavailable"]
                else:
                    nc = 0
                    mz = 0.0
                sim_calls.append(nc)
                sim_max_z.append(mz)

            z99 = float(np.quantile(sim_max_z, 0.99)) if sim_max_z else 0.0
            z_thr_99[k] = z99
            g3_rows.append(dict(
                dataset=name, k=k, n_sims=n_g3_sims,
                mean_calls_exact_bonf=round(float(np.mean(sim_calls)), 4),
                max_calls_exact_bonf=int(np.max(sim_calls)),
                total_calls_exact_bonf=int(np.sum(sim_calls)),
                z_max_median=round(float(np.median(sim_max_z)), 4),
                z_max_q99=round(z99, 4),
                z_max_max=round(float(np.max(sim_max_z)), 4),
                sim_verify_n=sim_ver_n,
                sim_verify_dp_pass=sim_ver_dp,
                sim_verify_om_ok=sim_ver_ok_om,
                sim_verify_om_pass_05=sim_ver_om,
                sim_verify_both_pass_05=sim_ver_both,
                sim_verify_om_doubtful=sim_ver_doubt,
                sim_verify_om_unavailable=sim_ver_unavail,
                sim_verify_dp_rate=round(sim_ver_dp / sim_ver_n, 4) if sim_ver_n else None,
                sim_verify_om_rate=round(sim_ver_om / sim_ver_ok_om, 4) if sim_ver_ok_om else None,
                sim_verify_both_rate=round(sim_ver_both / sim_ver_n, 4) if sim_ver_n else None,
            ))

            # Saturating link null (informational) on full bg pool (same design as unsaturated G3)
            sat_calls = []
            for r_i in range(n_g3_sims):
                rng_sat = np.random.default_rng(det_seed(args.seed, name, "G3_sat", k, r_i))
                y_sat = (rng_sat.random(len(bg_seqs)) < p_bg_sat).astype(np.int64)
                n_pos_sat = int(np.sum(y_sat))
                if n_pos_sat < 20 or (len(bg_seqs) - n_pos_sat) < 20:
                    sat_calls.append(0)
                    continue
                res_sat, _, _, _, _ = run_scan_locked(
                    ds_bg, topo, device_req=args.device, n_threads=n_threads,
                    histogram=False, contrast=y_sat, reference=0,
                    max_log10_p_bonf=MAX_LOG10_P_BONF_RETAIN, timing_sink=timing_acc,
                )
                hsat = res_sat.hits
                nc_sat = int((np.asarray(hsat["log10_p_exact_bonf"]) <= LOG05).sum()) if len(hsat) else 0
                sat_calls.append(nc_sat)
            g3_sat_rows.append(dict(
                dataset=name, k=k, n_sims=n_g3_sims,
                mean_calls_exact_bonf=round(float(np.mean(sat_calls)), 4),
                max_calls_exact_bonf=int(np.max(sat_calls)),
                total_calls_exact_bonf=int(np.sum(sat_calls)),
                b_sat=round(float(b_sat), 4),
                p_bg_sat_mean=round(float(np.mean(p_bg_sat)), 4),
            ))
            log(f"  G3 k={k}: mean_calls={np.mean(sim_calls):.3f}, z99={z99:.3f}, "
                f"sat_mean_calls={np.mean(sat_calls):.3f}")

        # ---- G2: Planted recovery in real backgrounds (top 3 datasets) ----
        if name in g2_ds_names:
            for k in ks:
                topo = hgsse.Topology.window(k, L - 1)
                signs = np.array([1.0 if (bin(x).count("1") % 2 == k % 2) else -1.0 for x in range(1 << k)],
                                 dtype=np.float64)
                # Candidate pool for planting: tiered min expected cell count (15 -> 10 -> 5)
                rng_cand = np.random.default_rng(det_seed(args.seed, name, "G2_pool", k))
                loci_pool, cols_pool = sr.sample_window_candidates(ds_bg, topo, 4000, rng_cand)
                cand_eval = []
                for li, ci in zip(loci_pool, cols_pool):
                    chs = ci % 4
                    idx_cell = np.zeros(len(bg_seqs), dtype=np.int64)
                    for j in range(k):
                        idx_cell += ((bg_codes[:, li[j]] == chs[j]).astype(np.int64) << j)
                    m1 = np.bincount(idx_cell, weights=p_bg_null, minlength=1 << k)
                    m0 = np.bincount(idx_cell, weights=1.0 - p_bg_null, minlength=1 << k)
                    mc = float(min(m1.min(), m0.min()))
                    if mc >= 5.0:
                        V_con = float(np.sum(1.0 / m1) + np.sum(1.0 / m0))
                        cand_eval.append((mc, li, chs, ci, V_con, idx_cell))
                valid_plants = []
                seen_ci = set()
                for thr_mc in (15.0, 10.0, 5.0):
                    for mc, li, chs, ci, V_con, idx_cell in cand_eval:
                        if mc >= thr_mc:
                            key_ci = tuple(int(x) for x in ci)
                            if key_ci in seen_ci:
                                continue
                            seen_ci.add(key_ci)
                            valid_plants.append((li, chs, ci, V_con, idx_cell))
                            if len(valid_plants) >= n_g2_plants_per_ds:
                                break
                    if len(valid_plants) >= n_g2_plants_per_ds:
                        break
                n_test_est = int(next(p for p in planning if p["dataset"] == name)["orders"][str(k)]["n_testable_est"])
                z_N = htuner.z_threshold(max(n_test_est, 1), ALPHA)
                b0_plus_eta = b0_star + eta_bg_no_b0
                for mult in g2_mults:
                    n_rec = 0
                    n_pl = 0
                    for p_i, (li, chs, ci, V_con, idx_cell) in enumerate(valid_plants):
                        rng_p = np.random.default_rng(det_seed(args.seed, name, "G2_plant", k, mult, p_i))
                        sgn = 1.0 if (p_i % 2 == 0) else -1.0
                        theta_80 = (z_N + Z_80) * math.sqrt(V_con)
                        target_delta = mult * sgn * theta_80
                        # Calibrate scalar c on s_x so marginal contrast delta == target_delta
                        c_val = _calibrate_planted_c(idx_cell, signs, b0_plus_eta, target_delta, k)
                        logit_p = b0_plus_eta + c_val * signs[idx_cell]
                        y_p = (rng_p.random(len(bg_seqs)) < _sigmoid(logit_p)).astype(np.int64)
                        res_p, _, _, _, _ = run_scan_locked(
                            ds_bg, topo, device_req=args.device, n_threads=n_threads,
                            histogram=False, contrast=y_p, reference=0,
                            max_log10_p_bonf=MAX_LOG10_P_BONF_RETAIN, timing_sink=timing_acc,
                        )
                        hp = res_p.hits
                        found = False
                        if len(hp):
                            sig = np.asarray(hp["log10_p_exact_bonf"]) <= LOG05
                            if sig.any():
                                cols_h = np.asarray(hp.columns)[sig]
                                zs_h = np.asarray(hp["z_contrast"], dtype=float)[sig]
                                for row_c, zv in zip(cols_h, zs_h):
                                    if np.array_equal(row_c, ci) and (zv * sgn > 0):
                                        found = True
                                        break
                        n_rec += int(found)
                        n_pl += 1
                    g2_rows.append(dict(
                        dataset=name, k=k, mult=mult, n_planted=n_pl, n_recovered=n_rec,
                        recovery=round(n_rec / n_pl, 4) if n_pl else None,
                    ))
                    log(f"  G2 k={k} mult={mult}x: {n_rec}/{n_pl}")

        # ---- Real-data contrast scan + verify + G4 replication + mixture controls ----
        # Fit 2-component pure-additive mixture model on fg once per dataset
        init_pi = d["fg_disc_stats"]["n_score_ge_05"] / max(d["fg_disc_stats"]["n_anchored"], 1)
        em_pi, em_p_mot = _fit_additive_mixture_em(fg_codes, bg_codes, init_pi=init_pi, n_iter=15)
        fg_ge05_mask = np.asarray(d.get("fg_disc_ge05_mask", np.ones(len(fg_seqs), dtype=bool)), dtype=bool)
        n_fg_ge05 = int(np.sum(fg_ge05_mask))
        ds_fg_motif = None
        fg_motif_char = None
        if n_fg_ge05 >= 100:
            fg_motif_char = fg_char[fg_ge05_mask]
            ds_fg_motif = hgsse.Dataset.from_numpy(fg_motif_char, alphabet="DNA", reduction="onehot",
                                                   missing="error", min_maf=MIN_MAF, compact=False)

        rep_loci_for_slim = []
        for k in ks:
            topo = hgsse.Topology.window(k, L - 1)
            res_r, dev_u, _, _, _ = run_scan_locked(
                ds_con, topo, device_req=args.device, n_threads=n_threads,
                histogram=True, contrast=labels_real, reference=0,
                max_log10_p_bonf=MAX_LOG10_P_BONF_RETAIN, timing_sink=timing_acc,
            )
            hr_real = res_r.hits
            if len(hr_real):
                m_call = np.asarray(hr_real["log10_p_exact_bonf"]) <= LOG05
                m_call_test = np.asarray(hr_real["log10_p_exact_testable_bonf"]) <= LOG05
                n_calls = int(m_call.sum())
                n_calls_test = int(m_call_test.sum())
                cb = np.asarray(hr_real["carried_by"]).astype(str)
                # Note: reference=0 -> group names are "0" (bg) and "1" (fg)
                n_fg_car = int((m_call & (cb == "1")).sum())
                n_bg_car = int((m_call & (cb == "0")).sum())
                n_rev = int((m_call & (cb == "reversed")).sum())
                n_nei = int((m_call & (cb == "neither")).sum())
                zc_all = np.asarray(hr_real["z_contrast"], dtype=float)
                m_beyond = m_call & np.isfinite(zc_all) & (np.abs(zc_all) > z_thr_99[k])
                n_beyond = int(m_beyond.sum())
            else:
                m_call = np.zeros(0, dtype=bool)
                m_beyond = np.zeros(0, dtype=bool)
                n_calls = n_calls_test = n_fg_car = n_bg_car = n_rev = n_nei = n_beyond = 0

            # Addendum item 2: verify exact-Bonferroni calls on bound group (ds_fg), prioritizing beyond_lo
            t_v = time.perf_counter()
            ver = verify_hit_subset(
                hr_real, m_call, fg_char, ds_fg,
                n_boot=n_verify_boot, seed=det_seed(args.seed, name, "real_ver", k),
                priority_mask=m_beyond,
            )
            timing_acc["verify_seconds"] += time.perf_counter() - t_v
            both_set = set(ver["both_pass_orig_idx"])
            beyond_idx = [int(i) for i in np.flatnonzero(m_beyond)]
            beyond_ver_idx = [i for i in beyond_idx if i in both_set]

            real_rows.append(dict(
                dataset=name, k=k, M_fg=len(fg_seqs), M_bg=len(bg_seqs), L=L,
                n_evaluated=int(res_r.n_evaluated), n_testable=int(res_r.n_testable),
                n_unidentifiable=int(res_r.n_unidentifiable),
                lambda_gc=_fl(res_r.lambda_gc), lambda_q95=_fl(res_r.lambda_q95),
                truncated=bool(res_r.truncated),
                n_calls_exact_bonf=n_calls,
                n_calls_exact_testable_bonf=n_calls_test,
                carried_by=dict(fg=n_fg_car, bg=n_bg_car, reversed=n_rev, neither=n_nei),
                z_max_real=round(float(np.max(np.abs(np.asarray(hr_real["z_contrast"], float)[m_call]))), 4) if n_calls else None,
                z_thr_g3_q99=round(z_thr_99[k], 4),
                n_beyond_lower_order=n_beyond,
                n_beyond_lo_verified=len(beyond_ver_idx),
                verify=dict(
                    n_calls=ver["n_calls"], n_verified=ver["n_verified"], capped=ver["capped"],
                    n_dp_pass=ver["n_dp_pass"], n_dp_nominal=ver["n_dp_nominal"],
                    n_omnibus_ok=ver["n_omnibus_ok"], n_omnibus_pass_05=ver["n_omnibus_pass_05"],
                    n_omnibus_pass_bonf=ver["n_omnibus_pass_bonf"],
                    n_omnibus_doubtful=ver["n_omnibus_doubtful"],
                    n_omnibus_unavailable=ver["n_omnibus_unavailable"],
                    n_omnibus_too_large=ver["n_omnibus_too_large"],
                    n_omnibus_boot_nan=ver["n_omnibus_boot_nan"],
                    n_both_pass_05=ver["n_both_pass_05"],
                    dp_pass_rate=ver["dp_pass_rate"],
                    omnibus_pass_rate_05=ver["omnibus_pass_rate_05"],
                    both_pass_rate_05=ver["both_pass_rate_05"],
                ),
                device=dev_u,
            ))
            log(f"  REAL k={k}: calls={n_calls} (dp={ver['n_dp_pass']}, om05={ver['n_omnibus_pass_05']}, "
                f"both={ver['n_both_pass_05']}), beyond_lo={n_beyond} (ver={len(beyond_ver_idx)}), "
                f"l_q95={res_r.lambda_q95:.3f}")

            # ---- G4: Replication / consistency check for beyond-lower-order hits ----
            all_rep_records = []
            if beyond_idx and has_rep:
                cols_b = np.ascontiguousarray(np.asarray(hr_real.columns)[beyond_idx], dtype=np.int64)
                loci_b = np.asarray(hr_real.loci)[beyond_idx]
                lbls_b = np.asarray(hr_real.label)[beyond_idx]
                zs_disc = np.asarray(hr_real["z_contrast"], dtype=float)[beyond_idx]
                an_rep = cs_rep[k].annotate(cols_b, exact=True, n_threads=n_threads)
                z_rep = np.asarray(an_rep["z_contrast"], dtype=float)
                lp_rep = np.asarray(an_rep["log10_p_exact"], dtype=float)
                thr_rep_all = math.log10(ALPHA / len(beyond_idx))
                thr_rep_ver = math.log10(ALPHA / len(beyond_ver_idx)) if beyond_ver_idx else None
                hit_details = []
                n_rep_all = 0
                n_rep_ver = 0
                for j_h, orig_i in enumerate(beyond_idx):
                    is_v = orig_i in both_set
                    same_sgn = bool(np.isfinite(z_rep[j_h]) and (z_rep[j_h] * zs_disc[j_h] > 0))
                    reped_all = bool(same_sgn and np.isfinite(lp_rep[j_h]) and lp_rep[j_h] < thr_rep_all)
                    reped_ver = bool(is_v and thr_rep_ver is not None and same_sgn
                                     and np.isfinite(lp_rep[j_h]) and lp_rep[j_h] < thr_rep_ver)
                    n_rep_all += int(reped_all)
                    n_rep_ver += int(reped_ver)
                    if reped_all:
                        rep_loci_for_slim.append([int(x) for x in loci_b[j_h]])
                        all_rep_records.append(dict(
                            loci=[int(x) for x in loci_b[j_h]],
                            cols=[int(x) for x in cols_b[j_h]],
                            z_disc=float(zs_disc[j_h]),
                            verified_both=is_v,
                            replicated_verified=reped_ver,
                        ))
                    if len(hit_details) < 50:
                        hit_details.append(dict(
                            loci=[int(x) for x in loci_b[j_h]],
                            labels=[str(x) for x in lbls_b[j_h]],
                            cols=[int(x) for x in cols_b[j_h]],
                            z_disc=round(float(zs_disc[j_h]), 4),
                            z_rep=_fl(z_rep[j_h]),
                            log10_p_exact_rep=_fl(lp_rep[j_h]),
                            verified_both=is_v,
                            replicated=reped_all,
                            replicated_verified=reped_ver,
                        ))
                g4_rows.append(dict(
                    dataset=name, k=k,
                    independent=bool(d["independent_replicate"]),
                    check_type=("replication" if d["independent_replicate"] else "consistency_non_independent"),
                    n_carried_forward=len(beyond_idx),
                    n_carried_forward_verified=len(beyond_ver_idx),
                    n_replicated=n_rep_all,
                    n_replicated_verified=n_rep_ver,
                    rep_bonf_thr_log10=round(thr_rep_all, 4),
                    rep_bonf_thr_verified_log10=round(thr_rep_ver, 4) if thr_rep_ver is not None else None,
                    hits=hit_details,
                ))
                log(f"  G4 k={k} ({'INDEP' if d['independent_replicate'] else 'CONSIST'}): "
                    f"replicated={n_rep_all}/{len(beyond_idx)} (ver={n_rep_ver}/{len(beyond_ver_idx)})")

                # ---- G5 Python fallback (Markov-1 & all-pairs) over ALL replicated hits ----
                if all_rep_records:
                    mk_model = _fit_logistic_lo(con_codes, labels_real, mode="markov1", reg=1e-3, maxiter=200)
                    eta_mk = _eval_logistic_eta(mk_model, bg_codes, include_intercept=False)
                    b0_mk = _calibrate_intercept(eta_mk, target_p)
                    b0_mk_cap = math.log(0.80 / 0.20) - float(np.quantile(eta_mk, 0.99))
                    p_mk = _sigmoid(min(b0_mk, b0_mk_cap) + eta_mk)
                    rep_cols = np.ascontiguousarray(
                        np.array([rec["cols"] for rec in all_rep_records], dtype=np.int64)
                    )
                    rep_z_disc = np.array([rec["z_disc"] for rec in all_rep_records], dtype=float)
                    mk_z_abs = np.zeros((n_g3_sims, len(rep_cols)), dtype=float)
                    for r_i in range(n_g3_sims):
                        rng_m = np.random.default_rng(det_seed(args.seed, name, "G5_mk", k, r_i))
                        y_m = (rng_m.random(len(bg_seqs)) < p_mk).astype(np.int64)
                        cs_m = hcon.build_contrast(y_m, ds_bg.bits, reference=0, n_threads=n_threads)
                        an_m = cs_m.annotate(rep_cols, exact=False, n_threads=n_threads)
                        mk_z_abs[r_i] = np.abs(np.asarray(an_m["z_contrast"], dtype=float))
                    mk_q99 = np.quantile(mk_z_abs, 0.99, axis=0)
                    g5_py_rows.append(dict(
                        dataset=name, k=k, n_replicated=len(rep_cols), n_sims=n_g3_sims,
                        n_survive_markov1=int(np.sum(np.abs(rep_z_disc) > mk_q99)),
                        n_survive_all_pairs=int(np.sum(np.abs(rep_z_disc) > z_thr_99[k])),
                        hits=[
                            dict(
                                cols=[int(x) for x in rep_cols[i]],
                                z_disc=round(float(rep_z_disc[i]), 4),
                                markov1_z_q99=round(float(mk_q99[i]), 4),
                                all_pairs_max_z_q99=round(float(z_thr_99[k]), 4),
                                survives_markov1=bool(abs(rep_z_disc[i]) > mk_q99[i]),
                                survives_all_pairs=bool(abs(rep_z_disc[i]) > z_thr_99[k]),
                            )
                            for i in range(min(len(rep_cols), 50))
                        ],
                    ))
            else:
                g4_rows.append(dict(
                    dataset=name, k=k,
                    independent=bool(d["independent_replicate"]),
                    check_type=("no_replicate" if not has_rep else ("replication" if d["independent_replicate"] else "consistency_non_independent")),
                    n_carried_forward=len(beyond_idx),
                    n_carried_forward_verified=len(beyond_ver_idx),
                    n_replicated=0,
                    n_replicated_verified=0,
                    hits=[],
                ))

            # ---- Zero-tuning mixture-artefact controls (additive PWM+bg null & motif-only fg) ----
            mix_calls = []
            mix_max_z = []
            bases_arr = np.array(list(BASE_ALPH), dtype="S1")
            for r_i in range(n_mix_sims):
                rng_mx = np.random.default_rng(det_seed(args.seed, name, "MIX_null", k, r_i))
                n_fg_sim = len(fg_seqs)
                is_m = rng_mx.random(n_fg_sim) < em_pi
                n_m = int(np.sum(is_m))
                sim_fg_c = np.empty((n_fg_sim, L), dtype=np.int64)
                for pos_i in range(L):
                    sim_fg_c[is_m, pos_i] = rng_mx.choice(4, size=n_m, p=em_p_mot[pos_i])
                if n_fg_sim - n_m > 0:
                    bg_pick = rng_mx.integers(0, len(bg_seqs), size=n_fg_sim - n_m)
                    sim_fg_c[~is_m] = bg_codes[bg_pick]
                con_mx_char = np.vstack([bg_char, bases_arr[sim_fg_c]])
                ds_mx = hgsse.Dataset.from_numpy(con_mx_char, alphabet="DNA", reduction="onehot",
                                                 missing="error", min_maf=MIN_MAF, compact=False)
                res_mx, _, _, _, _ = run_scan_locked(
                    ds_mx, topo, device_req=args.device, n_threads=n_threads,
                    histogram=False, contrast=labels_real, reference=0,
                    max_log10_p_bonf=MAX_LOG10_P_BONF_RETAIN, timing_sink=timing_acc,
                )
                hmx = res_mx.hits
                if len(hmx):
                    nc_mx = int((np.asarray(hmx["log10_p_exact_bonf"]) <= LOG05).sum())
                    az_mx = np.abs(np.asarray(hmx["z_contrast"], dtype=float))
                    az_mx = az_mx[np.isfinite(az_mx)]
                    mz_mx = float(az_mx.max()) if az_mx.size else 0.0
                else:
                    nc_mx, mz_mx = 0, 0.0
                mix_calls.append(nc_mx)
                mix_max_z.append(mz_mx)
            mix_z_q99 = float(np.quantile(mix_max_z, 0.99)) if mix_max_z else 0.0
            rep_ver_recs = [rec for rec in all_rep_records if rec["replicated_verified"]]
            n_rep_gt_mix = sum(1 for rec in all_rep_records if abs(rec["z_disc"]) > mix_z_q99)
            n_rep_ver_gt_mix = sum(1 for rec in rep_ver_recs if abs(rec["z_disc"]) > mix_z_q99)

            # Check replicated verified hits inside motif-only fg (score >= 0.5 * max_score)
            n_mo_tested = len(rep_ver_recs)
            n_mo_sig = 0
            n_mo_ver_both = 0
            if n_mo_tested > 0 and ds_fg_motif is not None:
                cols_mo = np.ascontiguousarray(np.array([rec["cols"] for rec in rep_ver_recs], dtype=np.int64))
                loci_mo = np.ascontiguousarray(np.array([rec["loci"] for rec in rep_ver_recs], dtype=np.int64))
                zs_disc_mo = np.array([rec["z_disc"] for rec in rep_ver_recs], dtype=float)
                an_mo = hcc.annotate_columns(ds_fg_motif, cols_mo, exact=True, n_threads=n_threads)
                lp_mo = np.asarray(an_mo["log10_p_exact"], dtype=float)
                z_mo = np.asarray(an_mo["z"], dtype=float)
                g2_mo = np.asarray(an_mo["g2"], dtype=float)
                valid_cols_mo = np.asarray(ds_fg_motif.col_valid, dtype=bool)[cols_mo].all(axis=1)
                thr_mo = math.log10(ALPHA / max(int(res_r.n_evaluated), 1))
                m_mo_sig = valid_cols_mo & np.isfinite(lp_mo) & (lp_mo <= thr_mo) & np.isfinite(z_mo) & (z_mo * zs_disc_mo > 0)
                n_mo_sig = int(m_mo_sig.sum())
                if n_mo_sig > 0:
                    t_v = time.perf_counter()
                    h_mo = hhits.Hits(
                        rank=np.arange(len(cols_mo), dtype=np.int64),
                        loci=loci_mo,
                        columns=cols_mo,
                        score=g2_mo,
                        data={"g2": g2_mo},
                        meta={},
                    )
                    v_mo = verify_hit_subset(
                        h_mo, m_mo_sig, fg_motif_char, ds_fg_motif,
                        n_boot=n_verify_boot, seed=det_seed(args.seed, name, "MO_ver", k),
                    )
                    timing_acc["verify_seconds"] += time.perf_counter() - t_v
                    n_mo_ver_both = int(v_mo["n_both_pass_05"])

            mixture_diag_rows.append(dict(
                dataset=name, k=k,
                em_motif_frac=round(em_pi, 4),
                n_fg_ge05=n_fg_ge05,
                fg_ge05_frac=round(n_fg_ge05 / max(len(fg_seqs), 1), 4),
                n_mix_sims=n_mix_sims,
                mix_mean_calls=round(float(np.mean(mix_calls)), 3),
                mix_z_max_q99=round(mix_z_q99, 4),
                n_rep=len(all_rep_records),
                n_rep_ver=len(rep_ver_recs),
                n_rep_gt_mix_q99=n_rep_gt_mix,
                n_rep_ver_gt_mix_q99=n_rep_ver_gt_mix,
                motif_only_tested=n_mo_tested,
                motif_only_sig_same_sign=n_mo_sig,
                motif_only_verified_both=n_mo_ver_both,
            ))
            log(f"  MIX k={k}: em_pi={em_pi:.2f}, mix_calls={np.mean(mix_calls):.1f}, mix_z99={mix_z_q99:.2f}, "
                f"rep_ver>mix={n_rep_ver_gt_mix}/{len(rep_ver_recs)}, motif_only_ver={n_mo_ver_both}/{n_mo_tested}")

        # ---- G5 Slim: run on any dataset with replicated hits, plus first dataset as smoke check ----
        if rep_loci_for_slim or name == datasets[0]["name"]:
            t_sl = time.perf_counter()
            sl = run_slim_on_dataset(
                name, fg_seqs, bg_seqs, hit_loci_list=rep_loci_for_slim,
                max_seqs=2000, seed=args.seed,
            )
            dt_sl = time.perf_counter() - t_sl
            timing_acc["slim_seconds"] += dt_sl
            # Strip timing inside slim dict before storing in deterministic body
            sl_det = {k_s: v_s for k_s, v_s in sl.items() if k_s != "slim_seconds"}
            g5_slim_rows.append(dict(dataset=name, **sl_det))
            log(f"  G5 Slim: ran={sl.get('ran')}, strong_dep={sl.get('n_hits_strong_dep_gt_010')}/{sl.get('n_hit_reports_total')}, "
                f"top_edge={sl.get('top_edges', [{}])[0] if sl.get('top_edges') else None}")

    # ---- Step 4: Gate verdicts (literal reading) ----
    def _eval_g1():
        by_k = {}
        ok_all = True
        for k in ks:
            rows_k = [r for r in g1_rows if r["k"] == k]
            tot_calls = sum(r["n_calls_exact_bonf"] for r in rows_k)
            all_in = all(r["rej_5pct_in_band"] for r in rows_k)
            ok_k = (tot_calls <= 1) and all_in
            by_k[str(k)] = dict(
                total_calls_exact_bonf=tot_calls,
                rej5_min=min((r["rej_5pct_asym"] for r in rows_k if r["rej_5pct_asym"] is not None), default=None),
                rej5_max=max((r["rej_5pct_asym"] for r in rows_k if r["rej_5pct_asym"] is not None), default=None),
                all_in_4_to_6_pct=all_in,
                passed=ok_k,
            )
            ok_all = ok_all and ok_k
        return dict(
            name="G1_null_calibration",
            threshold="<= 1 exact-Bonferroni call across all datasets per order AND 5% rej rate in [4.0%, 6.0%] for every dataset",
            verdict="PASS" if ok_all else "FAIL",
            by_k=by_k,
        )

    def _eval_g2():
        by_k = {}
        ok_all = True
        for k in ks:
            by_m = {}
            for mult in g2_mults:
                rs = [r for r in g2_rows if r["k"] == k and r["mult"] == mult]
                np_tot = sum(r["n_planted"] for r in rs)
                nr_tot = sum(r["n_recovered"] for r in rs)
                by_m[f"{mult}x"] = dict(n_planted=np_tot, n_recovered=nr_tot,
                                        recovery=round(nr_tot / np_tot, 4) if np_tot else None)
            r1 = by_m["1.0x"]["recovery"] or 0.0
            r2 = by_m["2.0x"]["recovery"] or 0.0
            ok_k = (r1 >= 0.70) and (r2 >= 0.95)
            by_k[str(k)] = dict(**by_m, passed=ok_k)
            ok_all = ok_all and ok_k
        return dict(
            name="G2_planted_recovery",
            threshold=">= 70% recovery at 1x and >= 95% at 2x (correct tuple, exact Bonf, correct sign), separately for k=3 and k=4",
            verdict="PASS" if ok_all else "FAIL",
            by_k=by_k,
        )

    def _eval_g3():
        by_k = {}
        ok_all = True
        for k in ks:
            rs = [r for r in g3_rows if r["k"] == k]
            rs_sat = [r for r in g3_sat_rows if r["k"] == k]
            tot_c = sum(r["total_calls_exact_bonf"] for r in rs)
            tot_s = sum(r["n_sims"] for r in rs)
            grand_mean = tot_c / tot_s if tot_s else 0.0
            max_ds_mean = max((r["mean_calls_exact_bonf"] for r in rs), default=0.0)
            sat_mean = sum(r["total_calls_exact_bonf"] for r in rs_sat) / max(sum(r["n_sims"] for r in rs_sat), 1)
            ok_k = (grand_mean <= 1.0) and (max_ds_mean <= 1.0)
            by_k[str(k)] = dict(
                grand_mean_calls=round(grand_mean, 4),
                max_dataset_mean_calls=round(max_ds_mean, 4),
                saturating_grand_mean_calls=round(sat_mean, 4),
                passed=ok_k,
            )
            ok_all = ok_all and ok_k
        return dict(
            name="G3_lower_order_null",
            threshold="<= 1.0 exact-Bonferroni call per simulated scan on average at k=3 and k=4 (unsaturated)",
            verdict="PASS" if ok_all else "FAIL",
            by_k=by_k,
        )

    g4_indep = [r for r in g4_rows if r["independent"]]
    g4_consist = [r for r in g4_rows if r["check_type"] == "consistency_non_independent"]
    gates = dict(
        G1=_eval_g1(),
        G2=_eval_g2(),
        G3=_eval_g3(),
        G4=dict(
            name="G4_replication",
            threshold="Informational (no pass threshold)",
            verdict="INFO",
            total_calls_exact_bonf=sum(r["n_calls_exact_bonf"] for r in real_rows),
            total_beyond_lower_order=sum(r["n_beyond_lower_order"] for r in real_rows),
            total_beyond_lo_verified=sum(r["n_beyond_lo_verified"] for r in real_rows),
            independent_replicated=sum(r["n_replicated"] for r in g4_indep),
            independent_replicated_verified=sum(r["n_replicated_verified"] for r in g4_indep),
            non_indep_consistent=sum(r["n_replicated"] for r in g4_consist),
            non_indep_consistent_verified=sum(r["n_replicated_verified"] for r in g4_consist),
        ),
        G5=dict(
            name="G5_comparator",
            threshold="Informational (no pass threshold)",
            verdict="INFO",
            slim_ran_any=any(r.get("ran") for r in g5_slim_rows),
            n_slim_runs=len(g5_slim_rows),
            n_python_fallback_rows=len(g5_py_rows),
        ),
        G6=dict(
            name="G6_determinism",
            threshold="Quick JSON identical (apart from timing fields) at OMP_NUM_THREADS=3 and OMP_NUM_THREADS=6",
            verdict="CHECK_EXTERNALLY",
        ),
    )

    timing_acc["wall_seconds"] = time.perf_counter() - T0
    timing_acc = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in timing_acc.items()}

    out = dict(
        regime="binding_k34",
        script="validation/binding_k34.py",
        quick=bool(args.quick),
        git_commit=_git_commit(),
        hgsse_version=hgsse.__version__,
        seed=int(args.seed),
        device_requested=args.device,
        settings=dict(
            flank=FLANK, min_maf=MIN_MAF, alpha=ALPHA,
            top_k_cap=TOP_K_CAP, max_log10_p_bonf_retain=round(MAX_LOG10_P_BONF_RETAIN, 6),
            n_g3_sims=n_g3_sims, n_g2_plants_per_ds=n_g2_plants_per_ds,
            n_verify_boot=n_verify_boot, verify_cap=VERIFY_CAP,
            calling_rule="exact conditional p Bonferroni over n_evaluated <= 0.05",
            beyond_lo_rule="|z_contrast| > q99(max |z_contrast| over unsaturated G3 simulations)",
            verify_rule="hgsse.hits.verify on bound group (ds_fg): dominant-pair exact Bonf <= 0.05 AND omnibus p <= 0.05 (boot if chi2_doubtful)",
        ),
        selex_selection=selex_sel_meta,
        exdhox_inspection=exdhox_info,
        planning_reason=planning_reason,
        planning=planning,
        datasets=ds_summaries,
        gates=gates,
        g1_rows=g1_rows,
        g2_rows=g2_rows,
        g3_calibration=g3_cal_rows,
        g3_rows=g3_rows,
        g3_saturating_rows=g3_sat_rows,
        real_rows=real_rows,
        g4_rows=g4_rows,
        mixture_diagnostics=mixture_diag_rows,
        g5_slim_rows=g5_slim_rows,
        g5_python_rows=g5_py_rows,
        timings=timing_acc,
    )

    os.makedirs(args.outdir, exist_ok=True)
    with open(jpath, "w") as f:
        json.dump(jclean(out), f, indent=1)
    with open(mpath, "w") as f:
        f.write(render_md(jclean(out)))
    log(f"\nwrote {jpath} and {mpath} in {timing_acc['wall_seconds']} s (load-affected)")


def record_g6_and_render(j3_path: str, j6_path: str, target_path: str) -> None:
    """Compare two quick JSONs (excluding timings and gates.G6) and record G6 verdict into target."""
    def strip_nondet(obj: dict) -> str:
        copy = {k: v for k, v in obj.items() if k != "timings"}
        if "gates" in copy and isinstance(copy["gates"], dict):
            copy["gates"] = {gk: gv for gk, gv in copy["gates"].items() if gk != "G6"}
        return json.dumps(copy, sort_keys=True, separators=(",", ":"))

    with open(j3_path) as f:
        d3 = json.load(f)
    with open(j6_path) as f:
        d6 = json.load(f)
    s3 = strip_nondet(d3)
    s6 = strip_nondet(d6)
    h3 = hashlib.sha256(s3.encode("utf-8")).hexdigest()
    h6 = hashlib.sha256(s6.encode("utf-8")).hexdigest()
    identical = (s3 == s6)
    g6_obj = dict(
        name="G6_determinism",
        threshold="Quick JSON identical (apart from timing fields) at OMP_NUM_THREADS=3 and OMP_NUM_THREADS=6",
        verdict="PASS" if identical else "FAIL",
        identical=identical,
        sha256_threads_3=h3,
        sha256_threads_6=h6,
        omp_threads_a=d3.get("timings", {}).get("omp_num_threads"),
        omp_threads_b=d6.get("timings", {}).get("omp_num_threads"),
        threads_used_a=d3.get("timings", {}).get("threads_used"),
        threads_used_b=d6.get("timings", {}).get("threads_used"),
        wall_seconds_a=d3.get("timings", {}).get("wall_seconds"),
        wall_seconds_b=d6.get("timings", {}).get("wall_seconds"),
    )
    with open(target_path) as f:
        tgt = json.load(f)
    tgt["gates"]["G6"] = g6_obj
    with open(target_path, "w") as f:
        json.dump(jclean(tgt), f, indent=1)
    md_path = os.path.splitext(target_path)[0] + ".md"
    with open(md_path, "w") as f:
        f.write(render_md(jclean(tgt)))
    print(f"G6={g6_obj['verdict']} (sha3={h3[:12]}, sha6={h6[:12]}) -> updated {target_path} and {md_path}", flush=True)


def _f(x, nd=4):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, float):
        if not math.isfinite(x):
            return "–"
        if x == 0:
            return "0"
        return f"{x:.{nd}g}"
    return str(x)


def render_md(out: dict) -> str:
    g = out["gates"]
    ind_rep = g["G4"]["independent_replicated"]
    ind_rep_v = g["G4"]["independent_replicated_verified"]
    indep_names = {d["name"] for d in out["datasets"] if d.get("independent_replicate")}
    mix_rows = out.get("mixture_diagnostics", [])
    ind_mix_gt = sum(r["n_rep_ver_gt_mix_q99"] for r in mix_rows if r["dataset"] in indep_names)
    ind_mo_ver = sum(r["motif_only_verified_both"] for r in mix_rows if r["dataset"] in indep_names)
    s = []
    if ind_rep_v == 0 and ind_rep == 0:
        s.append("> **Bottom line:** Nothing replicates beyond lower order in an independent library.\n")
    elif ind_rep_v == 0:
        s.append(f"> **Bottom line:** {ind_rep} beyond-lower-order hit(s) replicate in an independent library, "
                 "but 0 pass both `hgsse.hits.verify` checks (dominant-pair and unmerged omnibus).\n")
    elif ind_mix_gt == 0 and ind_mo_ver == 0:
        s.append(f"> **Bottom line:** {ind_rep_v} beyond-lower-order hit(s) pass `hgsse.hits.verify` and "
                 "replicate in an independent library, **but 0 survive the pure-additive motif+background mixture "
                 "control and 0 verify inside motif-bearing bound reads** (see Section 8).\n")
    else:
        s.append(f"> **Bottom line:** {ind_rep_v} beyond-lower-order hit(s) pass `hgsse.hits.verify` and "
                 f"replicate in an independent library ({ind_mix_gt} exceed the pure-additive mixture null q99; "
                 f"{ind_mo_ver} also verify inside motif-bearing bound reads; see Section 8).\n")

    s.append("# HGSSE Validation — k = 3 and k = 4 Binding-Site Dependencies\n")
    if out["quick"]:
        s.append("**QUICK RUN** (`--quick`). Subset of datasets and replicates.\n")
    tm = out["timings"]
    s.append(f"Generated by `{out['script']}` (commit `{out['git_commit']}`, hgsse `{out['hgsse_version']}`, "
             f"seed `{out['seed']}`, wall time **{tm['wall_seconds']} s**, load-affected; "
             f"scans={tm['n_scans']}, cuda_scans={tm['n_cuda_scans']}, "
             f"gpu_lock_wait={tm['gpu_lock_wait_seconds']} s).\n")

    s.append("## 1. Gate Verdicts\n")
    s.append("| Gate | Verdict | Summary | Threshold |")
    s.append("|---|---|---|---|")
    for gid in ("G1", "G2", "G3", "G4", "G5", "G6"):
        gi = g[gid]
        if gid == "G1":
            summ = "; ".join(f"k={k}: calls={v['total_calls_exact_bonf']}, rej5={v['rej5_min']:.4f}–{v['rej5_max']:.4f}"
                             for k, v in gi["by_k"].items())
        elif gid == "G2":
            summ = "; ".join(f"k={k}: 0.5x={v['0.5x']['recovery']}, 1x={v['1.0x']['recovery']}, 2x={v['2.0x']['recovery']}"
                             for k, v in gi["by_k"].items())
        elif gid == "G3":
            summ = "; ".join(f"k={k}: mean={v['grand_mean_calls']} (max_ds={v['max_dataset_mean_calls']}, sat={v['saturating_grand_mean_calls']})"
                             for k, v in gi["by_k"].items())
        elif gid == "G4":
            summ = (f"calls={gi['total_calls_exact_bonf']}, beyond_lo={gi['total_beyond_lower_order']} "
                    f"(ver={gi['total_beyond_lo_verified']}), indep_rep={gi['independent_replicated']} "
                    f"(ver={gi['independent_replicated_verified']}), non_indep_consist={gi['non_indep_consistent']}")
        elif gid == "G5":
            summ = f"Slim ran={gi['slim_ran_any']} ({gi['n_slim_runs']} run(s)), Python fallback rows={gi['n_python_fallback_rows']}"
        elif gid == "G6":
            if "sha256_threads_3" in gi:
                summ = f"identical={gi['identical']} (sha3=`{gi['sha256_threads_3'][:12]}`, sha6=`{gi['sha256_threads_6'][:12]}`)"
            else:
                summ = "Run `--quick` at OMP_NUM_THREADS=3 vs 6 and diff JSON excluding timings"
        s.append(f"| {gid} | **{gi['verdict']}** | {summ} | {gi['threshold']} |")
    s.append("")

    s.append("## 2. Pre-Scan Planning (`hgsse.tuner`)\n")
    s.append(out["planning_reason"] + "\n")
    s.append("| Dataset | L | valid cols (bg) | k=3 cand / test_est / frac / min_cell | k=4 cand / test_est / frac / min_cell |")
    s.append("|---|---:|---:|---|---|")
    for p in out["planning"]:
        o3, o4 = p["orders"]["3"], p["orders"]["4"]
        s.append(f"| {p['dataset']} | {p['L']} | {p['n_valid_bg']} | "
                 f"{o3['candidates']:,} / {o3['n_testable_est']:,} / {o3['testable_fraction']} / {o3['min_cell_median']} | "
                 f"{o4['candidates']:,} / {o4['n_testable_est']:,} / {o4['testable_fraction']} / {o4['min_cell_median']} |")
    s.append("")

    s.append("## 3. Datasets After Collapsing and Anchoring\n")
    s.append("| Dataset | Source | Strand | w → L | fg disc (raw→uniq→anc) | bg disc (raw→uniq→anc) | fg rep (raw→uniq→anc) | Replicate type |")
    s.append("|---|---|---|---|---|---|---|---|")
    for d in out["datasets"]:
        fgs, bgs = d["fg_disc_stats"], d["bg_disc_stats"]
        rgs = d.get("fg_rep_stats")
        r_str = f"{rgs['n_raw']:,}→{rgs['n_unique']:,}→{rgs['n_anchored']:,}" if rgs else "–"
        rt = "independent" if d["independent_replicate"] else ("consistency only" if d.get("rep_lib") else "none")
        s.append(f"| {d['name']} | {d['source']} | {d['strand_rule']} | {d['motif_w']}→{d['window_L']} | "
                 f"{fgs['n_raw']:,}→{fgs['n_unique']:,}→{fgs['n_anchored']:,} | "
                 f"{bgs['n_raw']:,}→{bgs['n_unique']:,}→{bgs['n_anchored']:,} | {r_str} | {rt} |")
    s.append("")
    ex = out["exdhox_inspection"]
    s.append(f"- **Exd-Hox (`selex_exdhox_slattery2011`):** `{ex['status']}` — {ex['reason']}\n")
    for d in out["datasets"]:
        cc = d.get("concentration_check")
        if cc:
            s.append(f"- **RBFOX2 concentration:** {cc['note']}\n")

    s.append("## 4. Real-Data Hits, Verify Checks, Lower-Order Filter, and Replication\n")
    s.append("| Dataset | k | calls (ex. Bonf) | dp pass | om pass (0.05) | om doubt | om unavail | both pass | beyond LO | beyond LO+ver | G4 rep (ver) | Type |")
    s.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for r in out["real_rows"]:
        v = r["verify"]
        g4 = next((x for x in out["g4_rows"] if x["dataset"] == r["dataset"] and x["k"] == r["k"]), {})
        s.append(f"| {r['dataset']} | {r['k']} | {r['n_calls_exact_bonf']} | "
                 f"{v['n_dp_pass']} | {v['n_omnibus_pass_05']} | {v['n_omnibus_doubtful']} | "
                 f"{v['n_omnibus_unavailable']} | {v['n_both_pass_05']} | "
                 f"{r['n_beyond_lower_order']} | {r['n_beyond_lo_verified']} | "
                 f"{g4.get('n_replicated', 0)} ({g4.get('n_replicated_verified', 0)}) | {g4.get('check_type', '–')} |")
    s.append("")

    s.append("## 5. G1 Null Calibration\n")
    s.append("| Dataset | k | M_bg | n_eval | n_test | calls (ex. Bonf) | rej 5% asym | rej 5% exact (sample) | in [4, 6]% |")
    s.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in out["g1_rows"]:
        s.append(f"| {r['dataset']} | {r['k']} | {r['M_bg']:,} | {r['n_evaluated']:,} | {r['n_testable']:,} | "
                 f"{r['n_calls_exact_bonf']} | {_f(r['rej_5pct_asym'])} | {_f(r['rej_5pct_exact_sample'])} | "
                 f"{'yes' if r['rej_5pct_in_band'] else 'NO'} |")
    s.append("")

    s.append("## 6. G2 Planted Recovery\n")
    s.append("| Dataset | k | mult | planted | recovered | rate |")
    s.append("|---|---:|---:|---:|---:|---:|")
    for r in out["g2_rows"]:
        s.append(f"| {r['dataset']} | {r['k']} | {r['mult']}x | {r['n_planted']} | {r['n_recovered']} | {_f(r['recovery'])} |")
    s.append("")

    s.append("## 7. G3 Lower-Order Null (and Simulated Verify Reference Rates)\n")
    s.append("| Dataset | k | n_sims | mean calls | max calls | z_max q99 | sat mean calls | sim ver (n / dp / om / both) |")
    s.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for r in out["g3_rows"]:
        rs = next((x for x in out["g3_saturating_rows"] if x["dataset"] == r["dataset"] and x["k"] == r["k"]), {})
        sv = (f"{r['sim_verify_n']} / {_f(r['sim_verify_dp_rate'])} / {_f(r['sim_verify_om_rate'])} / {_f(r['sim_verify_both_rate'])}"
              if r["sim_verify_n"] else "0 calls")
        s.append(f"| {r['dataset']} | {r['k']} | {r['n_sims']} | {r['mean_calls_exact_bonf']} | "
                 f"{r['max_calls_exact_bonf']} | {r['z_max_q99']} | {rs.get('mean_calls_exact_bonf', '–')} | {sv} |")
    s.append("")
    if out.get("g3_calibration"):
        s.append("G3 logistic calibration (`b0_unsat = min(b0_tp, logit(0.80) - q99(eta_bg))`; saturating link sets `q95(p) = 0.98` on full `bg`):\n")
        s.append("| Dataset | b0_fit | b0_unsat | capped | mean(p_unsat) | q99(p_unsat) | b_sat | mean(p_sat) |")
        s.append("|---|---:|---:|---|---:|---:|---:|---:|")
        for c in out["g3_calibration"]:
            s.append(f"| {c['dataset']} | {c['b0_fit']} | {c['b0_unsat']} | {'yes' if c['b0_cap_applied'] else 'no'} | "
                     f"{c['p_bg_null_mean']} | {c['p_bg_null_q99']} | {c['b_sat']} | {c['p_bg_sat_mean']} |")
        s.append("")

    s.append("## 8. Mixture-Artefact Controls (Pure-Additive PWM+bg Null & Motif-Only `fg`)\n")
    s.append("Under unthresholded best-match anchoring, `fg` is a mixture of motif-bearing and background reads, "
             "which can manufacture higher-order interactions even from a purely 1-way additive PWM. "
             "This table tests every replicated verified hit against (a) a 2-component EM pure-additive mixture null "
             "and (b) within `fg` restricted to motif-bearing reads (`score >= 0.5 * max`).\n")
    s.append("| Dataset | k | EM motif frac | fg >=0.5*max | mix mean calls | mix z_q99 | rep (ver) | rep_ver > mix_q99 | motif-only sig / ver |")
    s.append("|---|---:|---:|---:|---:|---:|---|---:|---|")
    for mr in out.get("mixture_diagnostics", []):
        s.append(f"| {mr['dataset']} | {mr['k']} | {mr['em_motif_frac']} | "
                 f"{mr['n_fg_ge05']:,} ({mr['fg_ge05_frac']:.1%}) | {mr['mix_mean_calls']} | "
                 f"{mr['mix_z_max_q99']} | {mr['n_rep']} ({mr['n_rep_ver']}) | "
                 f"{mr['n_rep_ver_gt_mix_q99']} | {mr['motif_only_sig_same_sign']} / {mr['motif_only_verified_both']} (of {mr['motif_only_tested']}) |")
    s.append("")

    s.append("## 9. G5 Comparator (Slim + Python Markov/All-Pairs)\n")
    for sr_row in out["g5_slim_rows"]:
        if sr_row.get("ran"):
            te = ", ".join(f"{e['edge']} ({e['weight']})" for e in sr_row.get("top_edges", [])[:6])
            s.append(f"- **Slim `{sr_row['dataset']}`:** ran on {sr_row['n_train_fg']} fg + {sr_row['n_train_bg']} bg reads; "
                     f"strong pairwise edge (>0.10) among hit positions: {sr_row.get('n_hits_strong_dep_gt_010', 0)}/{sr_row.get('n_hit_reports_total', 0)}; "
                     f"top learned edges: {te}. Held-out likelihood via Slim CLI: unavailable.\n")
        else:
            s.append(f"- **Slim `{sr_row['dataset']}`:** failed ({sr_row.get('reason') or sr_row.get('stderr')}).\n")
    for pr in out["g5_python_rows"]:
        s.append(f"- **Python G5 `{pr['dataset']}` k={pr['k']}:** {pr['n_survive_markov1']}/{pr['n_replicated']} "
                 f"survive first-order Markov, {pr['n_survive_all_pairs']}/{pr['n_replicated']} survive all-pairs.\n")
    s.append("")

    s.append("## 10. Timings (load-affected)\n")
    for k_t, v_t in tm.items():
        s.append(f"- `{k_t}`: `{v_t}`")
    s.append("")
    return "\n".join(s) + "\n"


if __name__ == "__main__":
    main()
