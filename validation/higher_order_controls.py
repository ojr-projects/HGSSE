#!/usr/bin/env python
"""Milestone M13 — Higher-order (k >= 3) positive controls for HGSSE.

Tests whether HGSSE recovers KNOWN published higher-order (order d = 3, 4, 5) epistatic
effects from combinatorially complete (or near-complete) landscapes, compared against
matched lower-order-only controls passed through the identical pipeline.

PRE-REGISTERED GATES (fixed BEFORE inspecting recovery numbers)
----------------------------------------------------------------
- M13-G1 (Order d = 3 on large published-truth landscapes: CH65_MA90, CH65_G189E,
  CH65_SI06, CR9114_H1, CR9114_H3, Omicron_ACE2; quick: CH65_MA90, CR9114_H1):
  A mode passes a landscape iff:
    (1) spearman(|z|, |coef|)(obs) >= 0.30, exceeds ctrl_ord1 and ctrl_ord12 by >= +0.15,
        and exceeds ctrl_ord1_ge by >= +0.10;
    (2) recall(obs) >= 0.15 and precision(obs) >= 0.50;
    (3) recall(obs) - max(recall(ctrl_ord1), recall(ctrl_ord12)) >= 0.10;
    (4) sign_agree_sig_tp >= 0.90 (when tp >= 5).
  Overall M13-G1 passes iff at least one mode passes >= 5/6 landscapes (quick: 2/2).

- M13-G2 (Order d = 4 on large published-truth landscapes: CR9114_H1, CR9114_H3,
  Omicron_ACE2; quick: CR9114_H1):
  A mode passes a landscape iff:
    (1) spearman(|z|, |coef|)(obs) >= 0.20 and exceeds ctrl_ord1, ctrl_ord12, and
        ctrl_ord123 by >= +0.10;
    (2) recall(obs) >= 0.05, precision(obs) >= 0.50, and
        recall(obs) > max(recall(ctrl_ord1), recall(ctrl_ord12));
    (3) sign_agree_sig_tp >= 0.90 (when tp >= 3).
  Overall M13-G2 passes iff at least one mode passes >= 2/3 landscapes (quick: 1/1).

- M13-G3 (Order d = 5 on CR9114_H1, Omicron_ACE2; full only):
  A mode passes a landscape iff:
    (1) spearman(|z|, |coef|)(obs) >= 0.10 and exceeds ctrl_ord1, ctrl_ord12, and
        ctrl_ord123 by >= +0.05;
    (2) recall(obs) > max(recall(ctrl_ord1), recall(ctrl_ord12));
    (3) precision(obs) >= 0.50 (when n_hgsse_sig > 0).
  Overall M13-G3 passes iff at least one mode passes >= 1/2 landscapes.

- M13-G4 (Control specificity / thresholding trap check):
  On ctrl_ord1, weighted_exp exact-Bonferroni false-positive fraction <= 0.01 across all
  gated (landscape, order) cells. False-positive counts for ctrl_ord1 and ctrl_ord12 are
  reported side by side across weighted_exp, contrast_q50, and contrast_q25.

- M13-G5 (Mode (a) vs Mode (b) exact equivalence):
  On CH65_MA90, CR9114_H1, and Omicron_ACE2, max |z_phenocol - z_contrast| <= 1e-6 and
  max |log10_p_exact_phenocol - log10_p_exact_contrast| <= 1e-6 at every tested order.

PARAMETRISATION
---------------
Primary truth uses the background-averaged / statistical (+/-1, e_j = 2*x_j - 1) basis,
which matches HGSSE's saturated log-linear model (STATISTICS.md: ln m_x = sum_T lambda_T
prod_{j in T} e_j(x)) and makes orthogonal contrasts independent of lower-order terms.
CH65 stores only 3rd-order biochemical (0/1) files; because order 3 is the top order of a
3rd-order model, biochem_3 == 8 * stat_3 on a complete binary grid (verified r = 0.9981 to
0.999995), so rank correlation, sign agreement, and Bonferroni significance match the
statistical basis. For CR9114_H1 and Omicron_ACE2, secondary comparisons against the
published biochemical (0/1) tables are also reported to illustrate the divergence below the
highest order.

CONVENTIONS
-----------
- Public HGSSE API only (import hgsse; no underscore imports).
- Exact conditional p (log10_p_exact_bonf <= log10(0.05)) is the reported significance test.
- Exponential weighting (weighted_exp) resamples M_draw = M_observed rows with replacement;
  HGSSE counts rows, so effective sample size equals M_draw, not the unique genotype count.
- All OLS fits use exact/fixed-order normal equations with _cholesky_solve_spd (no BLAS /
  LAPACK calls) and exact FWHT, guaranteeing bit-identical results across thread counts.

Run from repository root:
    .venv/bin/python validation/higher_order_controls.py --device cpu --threads 6 --quick
    .venv/bin/python validation/higher_order_controls.py --device cpu --threads 6
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import subprocess
import sys
import tarfile
import time
import warnings

import numpy as np
from scipy import optimize, stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))

import hgsse  # noqa: E402

RESULTS_DIR = os.path.join(HERE, "results")
ATLAS = "/home/oliver/data/weft_shared/exploratory_atlas"
PUB = "/home/oliver/data/hgsse_pub_data"
LOG05 = math.log10(0.05)

# Pre-registered gate definitions (frozen before running)
G1_LANDSCAPES_FULL = ("CH65_MA90", "CH65_G189E", "CH65_SI06", "CR9114_H1", "CR9114_H3", "Omicron_ACE2")
G1_LANDSCAPES_QUICK = ("CH65_MA90", "CR9114_H1")
G2_LANDSCAPES_FULL = ("CR9114_H1", "CR9114_H3", "Omicron_ACE2")
G2_LANDSCAPES_QUICK = ("CR9114_H1",)
G3_LANDSCAPES_FULL = ("CR9114_H1", "Omicron_ACE2")
G5_LANDSCAPES_FULL = ("CH65_MA90", "CR9114_H1", "Omicron_ACE2")
G5_LANDSCAPES_QUICK = ("CH65_MA90", "CR9114_H1")

GATE_SPEC = dict(
    M13_G1="d=3: rho>=0.30, rho-ord1>=0.15, rho-ord12>=0.15, rho-ord1_ge>=0.10, rec>=0.15, prec>=0.50, rec-max(c1,c12)>=0.10, sign_tp>=0.90 (tp>=5); >=1 mode passes >=5/6 (quick 2/2)",
    M13_G2="d=4: rho>=0.20, rho-max(c1,c12,c123)>=0.10, rec>=0.05, prec>=0.50, rec>max(c1,c12), sign_tp>=0.90 (tp>=3); >=1 mode passes >=2/3 (quick 1/1)",
    M13_G3="d=5: rho>=0.10, rho-max(c1,c12,c123)>=0.05, rec>max(c1,c12), prec>=0.50 (n_sig>0); >=1 mode passes >=1/2 (full only)",
    M13_G4="ctrl_ord1 weighted_exp exact-Bonf FP fraction <= 0.01 across all gated (landscape, order) cells",
    M13_G5="phenocol_q25 vs contrast_q25: max|z_diff|<=1e-6 and max|log10_p_exact_diff|<=1e-6",
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _fl(x):
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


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


def _f(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "PASS" if x else "FAIL"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    v = float(x)
    if not math.isfinite(v):
        return "–"
    if v == 0:
        return "0"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if abs(v) < 0.001:
        return f"{v:.2e}"
    return f"{v:.{nd}f}"


def _p_str(x):
    return "–" if x is None else f"{100.0 * float(x):.1f}%"


def _parse_float(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


# ---------------------------------------------------------------------------
# BLAS-free deterministic linear algebra & FWHT
# ---------------------------------------------------------------------------
def _cholesky_solve_spd(M, b):
    """Fixed-order Cholesky solve for small SPD systems without calling BLAS/LAPACK."""
    p = M.shape[0]
    L = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        for j in range(i):
            L[i, j] = (M[i, j] - float(np.sum(L[i, :j] * L[j, :j]))) / L[j, j]
        diag = M[i, i] - float(np.sum(L[i, :i] * L[i, :i]))
        L[i, i] = math.sqrt(max(diag, 1e-18))
    y = np.zeros(p, dtype=np.float64)
    for i in range(p):
        y[i] = (b[i] - float(np.sum(L[i, :i] * y[:i]))) / L[i, i]
    x = np.zeros(p, dtype=np.float64)
    for i in range(p - 1, -1, -1):
        x[i] = (y[i] - float(np.sum(L[i + 1:, i] * x[i + 1:]))) / L[i, i]
    return x


def _chol_invert_diag(M):
    """Fixed-order Cholesky inverse diagonal of an SPD matrix (no BLAS/LAPACK)."""
    p = M.shape[0]
    L = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        for j in range(i):
            L[i, j] = (M[i, j] - float(np.sum(L[i, :j] * L[j, :j]))) / L[j, j]
        diag = M[i, i] - float(np.sum(L[i, :i] * L[i, :i]))
        L[i, i] = math.sqrt(max(diag, 1e-18))
    Linv = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        Linv[i, i] = 1.0 / L[i, i]
        for j in range(i):
            Linv[i, j] = -float(np.sum(L[i, j:i] * Linv[j:i, j])) / L[i, i]
    return np.sum(Linv * Linv, axis=0)


def fwht(a):
    """Unnormalised fast Walsh-Hadamard transform: out[T] = sum_g a[g] (-1)^popcount(g & T)."""
    a = np.array(a, dtype=np.float64)
    h = 1
    n = a.shape[0]
    while h < n:
        a = a.reshape(-1, 2, h)
        a = np.stack([a[:, 0] + a[:, 1], a[:, 0] - a[:, 1]], axis=1).reshape(n)
        h *= 2
    return a


def wh_stat_coeffs(X, y):
    """Statistical (+/-1, e_j = 2*x_j - 1) Walsh-Hadamard coefficients for a binary grid.
    Returns (w, n_present, is_complete). Missing cells filled with mean of present cells."""
    L = X.shape[1]
    n_grid = 1 << L
    g = (X.astype(np.int64) << np.arange(L, dtype=np.int64)).sum(axis=1)
    v = np.full(n_grid, np.nan, dtype=np.float64)
    v[g] = y
    ok = np.isfinite(v)
    n_present = int(ok.sum())
    if n_present < n_grid:
        v[~ok] = float(np.mean(v[ok]))
    w = fwht(v) / n_grid
    pc = np.array([bin(t).count("1") for t in range(n_grid)], dtype=np.int64)
    w = w * np.where(pc % 2 == 0, 1.0, -1.0)
    return w, n_present, (n_present == n_grid)


def build_stat_design_columns(X, max_order):
    """Build list of (term_tuple, +/-1 column vector) up to max_order (incl. intercept)."""
    E = 2.0 * X.astype(np.float64) - 1.0
    L = X.shape[1]
    n = X.shape[0]
    terms = [()]
    cols = [np.ones(n, dtype=np.float64)]
    for o in range(1, max_order + 1):
        for comb in itertools.combinations(range(L), o):
            col = E[:, comb[0]].copy()
            for j in comb[1:]:
                col *= E[:, j]
            terms.append(comb)
            cols.append(col)
    return terms, cols


def fixed_order_ols_stat(X, y, max_order, ridge=1e-10):
    """BLAS-free OLS on +/-1 terms up to max_order. Works for complete and incomplete grids."""
    terms, cols = build_stat_design_columns(X, max_order)
    p = len(terms)
    n = X.shape[0]
    # Exact fixed-order normal matrix G_ij = sum_r cols[i][r] * cols[j][r] (all entries +/-1!)
    # Use int64 bit-packed representation: e = +1 -> bit 0, e = -1 -> bit 1? Simpler: float64 1D sum
    # Wait: for fast exact integer counts without BLAS, pack each column into uint64 words!
    # E_ij in {-1, +1}: sum_r e_i e_j = n - 2 * popcount(xor_i_j)!
    n_words = (n + 63) // 64
    padded = np.zeros(n_words * 64, dtype=np.uint8)
    packed = np.empty((p, n_words), dtype=np.uint64)
    for i, col in enumerate(cols):
        padded[:n] = (col > 0.0)
        padded[n:] = 0
        bits = padded.reshape(n_words, 8, 8)
        # Convert 8 bits -> uint8 -> uint64
        packed_u8 = np.packbits(padded, bitorder="little")
        packed[i] = packed_u8.view(np.uint64)

    # Precompute popcount LUT for 16-bit chunks (pure integer, exact, ultra-fast)
    _pc16 = np.array([bin(v).count("1") for v in range(65536)], dtype=np.int64)
    G = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        G[i, i] = float(n)
        pi = packed[i]
        for j in range(i + 1, p):
            xr = (pi ^ packed[j]).view(np.uint16)
            diff_cnt = int(_pc16[xr].sum())
            val = float(n - 2 * diff_cnt)
            G[i, j] = val
            G[j, i] = val
    for i in range(p):
        G[i, i] += ridge

    rhs = np.array([float(np.sum(cols[i] * y)) for i in range(p)], dtype=np.float64)
    beta = _cholesky_solve_spd(G, rhs)
    yhat = np.zeros(n, dtype=np.float64)
    for i in range(p):
        yhat += beta[i] * cols[i]
    resid = y - yhat
    return dict(terms=terms, beta=beta, yhat=yhat, resid=resid, G=G,
                r2=float(1.0 - np.var(resid) / np.var(y)) if np.var(y) > 0 else 0.0,
                resid_sd=float(np.std(resid)))


def fit_global_epistasis_1d(phi, y):
    """BLAS-free 1D monotone global-epistasis curve on scalar latent variable phi."""
    phi_sd = float(np.std(phi))
    phi_mu = float(np.mean(phi))
    z = (phi - phi_mu) / (phi_sd if phi_sd > 1e-12 else 1.0)
    y_mu = float(np.mean(y))
    y_sd = float(np.std(y))
    if y_sd < 1e-12:
        return y.copy(), dict(converged=True, r2=0.0, resid_sd=0.0)
    yn = (y - y_mu) / y_sd
    n = yn.size
    # th = [c0, log_a_sp, log_a_sg, log_s, b]
    th0 = np.array([0.0, math.log(0.5), math.log(0.5), math.log(1.0), 0.0], dtype=np.float64)

    def loss_grad(th):
        c0 = th[0]
        a_sp = math.exp(float(np.clip(th[1], -10.0, 6.0)))
        a_sg = math.exp(float(np.clip(th[2], -10.0, 6.0)))
        sc = math.exp(float(np.clip(th[3], -6.0, 4.0)))
        b = th[4]
        u = sc * z + b
        uc_sp = np.clip(u, -40.0, 20.0)
        sp = np.where(u > 20.0, u, np.log1p(np.exp(uc_sp)))
        sig = 1.0 / (1.0 + np.exp(-np.clip(u, -40.0, 40.0)))
        pred = c0 + a_sp * sp + a_sg * sig
        err = pred - yn
        loss = 0.5 * float(np.mean(err * err)) + 1e-6 * float(np.sum(th * th))
        dlp = err / n
        dpred_du = a_sp * sig + a_sg * sig * (1.0 - sig)
        dlu = dlp * dpred_du
        g0 = float(np.sum(dlp))
        g1 = float(np.sum(dlp * sp)) * a_sp
        g2 = float(np.sum(dlp * sig)) * a_sg
        g3 = float(np.sum(dlu * z)) * sc
        g4 = float(np.sum(dlu))
        g = np.array([g0, g1, g2, g3, g4], dtype=np.float64) + 2e-6 * th
        return loss, g

    opt = optimize.minimize(loss_grad, th0, jac=True, method="L-BFGS-B",
                            options=dict(maxiter=200, ftol=1e-11))
    th = opt.x
    c0 = th[0]
    a_sp = math.exp(float(np.clip(th[1], -10.0, 6.0)))
    a_sg = math.exp(float(np.clip(th[2], -10.0, 6.0)))
    sc = math.exp(float(np.clip(th[3], -6.0, 4.0)))
    b = th[4]
    u = sc * z + b
    sp = np.where(u > 20.0, u, np.log1p(np.exp(np.clip(u, -40.0, 20.0))))
    sig = 1.0 / (1.0 + np.exp(-np.clip(u, -40.0, 40.0)))
    yhat = y_mu + y_sd * (c0 + a_sp * sp + a_sg * sig)
    resid = y - yhat
    return yhat, dict(
        converged=bool(opt.success),
        r2=float(1.0 - np.var(resid) / np.var(y)),
        resid_sd=float(np.std(resid)),
        params=[float(x) for x in th],
    )


def parse_coef_txt(lines):
    """Parse Phillips/Moulana tab-delimited coefficient tables."""
    intercept = None
    terms = {}
    for ln in lines:
        parts = ln.rstrip("\r\n").split("\t")
        if len(parts) >= 2 and parts[0] == "Intercept":
            intercept = float(parts[1])
        elif len(parts) >= 4 and parts[0] and parts[0][0].isdigit():
            t = tuple(int(x) for x in parts[0].split(","))
            terms[t] = (float(parts[1]), float(parts[2]), float(parts[3]))
    return intercept, terms


def eval_stat_model(X, intercept, coef_terms, max_order):
    """Evaluate a statistical (+/-1) coefficient dictionary up to max_order (no BLAS)."""
    E = 2.0 * X.astype(np.float64) - 1.0
    yhat = np.full(X.shape[0], float(intercept), dtype=np.float64)
    for t, (c, _se, _p) in coef_terms.items():
        if len(t) <= max_order:
            prod = E[:, t[0] - 1].copy()
            for s_idx in t[1:]:
                prod *= E[:, s_idx - 1]
            yhat += c * prod
    return yhat


def compute_ry_cell_wh_truth(seqs, y, var_positions, se=None):
    """Collapse DNA sequences at var_positions using HGSSE R/Y (C/T/U -> 1, A/G -> 0),
    compute exact Walsh-Hadamard (+/-1) coefficients on cell means, and propagate cell-mean
    variance for z-scores and two-sided normal p-values."""
    L = len(var_positions)
    n_grid = 1 << L
    pyrm = set("CTU")
    # Encode binary index g for each sequence
    g_arr = np.zeros(len(seqs), dtype=np.int64)
    for j, pos in enumerate(var_positions):
        col_bit = np.fromiter((1 if s[pos] in pyrm else 0 for s in seqs), dtype=np.int64, count=len(seqs))
        g_arr |= (col_bit << j)
    X_bin = np.empty((len(seqs), L), dtype=np.uint8)
    for j in range(L):
        X_bin[:, j] = (g_arr >> j) & 1

    cell_mean = np.full(n_grid, np.nan, dtype=np.float64)
    cell_var = np.full(n_grid, np.nan, dtype=np.float64)
    cell_n = np.zeros(n_grid, dtype=np.int64)
    for g in range(n_grid):
        m = (g_arr == g) & np.isfinite(y)
        cnt = int(m.sum())
        cell_n[g] = cnt
        if cnt > 0:
            vals = y[m]
            cell_mean[g] = float(np.mean(vals))
            if cnt >= 2:
                v_emp = float(np.var(vals, ddof=1) / cnt)
            else:
                v_emp = 0.0
            if se is not None:
                se_m = se[m]
                fin_se = np.isfinite(se_m)
                v_meas = float(np.sum(se_m[fin_se] ** 2) / (cnt * cnt)) if fin_se.any() else 0.0
                cell_var[g] = max(v_emp, v_meas)
            else:
                cell_var[g] = v_emp

    ok_c = np.isfinite(cell_mean)
    if not ok_c.all():
        fill_m = float(np.mean(cell_mean[ok_c]))
        fill_v = float(np.median(cell_var[ok_c])) if ok_c.any() else 0.0
        cell_mean[~ok_c] = fill_m
        cell_var[~ok_c] = fill_v

    w = fwht(cell_mean) / n_grid
    pc = np.array([bin(t).count("1") for t in range(n_grid)], dtype=np.int64)
    w = w * np.where(pc % 2 == 0, 1.0, -1.0)
    # Variance of every WH coefficient is identical under independent cells:
    var_w = float(np.sum(cell_var)) / float(n_grid * n_grid)
    se_w = math.sqrt(max(var_w, 0.0))

    truth_by_order = {}
    for o in (3, 4):
        if o > L:
            continue
        tlist = list(itertools.combinations(range(L), o))
        coef = np.array([w[sum(1 << j for j in t)] for t in tlist], dtype=np.float64)
        se_arr = np.full(len(tlist), se_w, dtype=np.float64)
        if se_w > 0:
            z_t = np.abs(coef) / se_w
            p_arr = 2.0 * stats.norm.sf(z_t)
        else:
            p_arr = np.where(np.abs(coef) > 0, 0.0, 1.0)
        truth_by_order[o] = dict(tuples=tlist, coef=coef, se=se_arr, p=p_arr)

    return X_bin, truth_by_order, dict(
        n_cells=n_grid,
        n_cells_present=int(ok_c.sum()),
        mean_seqs_per_cell=float(np.mean(cell_n[ok_c])),
        min_seqs_per_cell=int(np.min(cell_n)),
        wh_coeff_se=se_w,
        wh_var_frac={o: float(np.sum(w[pc == o] ** 2) / np.sum(w[1:] ** 2)) for o in range(1, min(L, 5) + 1)},
    )


def compute_replicated_binary_wh_truth(X_bin, y):
    """Exact WH truth for complete binary grids with multiple replicates per genotype."""
    L = X_bin.shape[1]
    n_grid = 1 << L
    g_arr = (X_bin.astype(np.int64) << np.arange(L, dtype=np.int64)).sum(axis=1)
    cell_mean = np.zeros(n_grid, dtype=np.float64)
    cell_var = np.zeros(n_grid, dtype=np.float64)
    cell_n = np.zeros(n_grid, dtype=np.int64)
    for g in range(n_grid):
        vals = y[g_arr == g]
        cell_n[g] = vals.size
        cell_mean[g] = float(np.mean(vals))
        cell_var[g] = float(np.var(vals, ddof=1) / vals.size) if vals.size >= 2 else 0.0
    w = fwht(cell_mean) / n_grid
    pc = np.array([bin(t).count("1") for t in range(n_grid)], dtype=np.int64)
    w = w * np.where(pc % 2 == 0, 1.0, -1.0)
    se_w = math.sqrt(max(float(np.sum(cell_var)) / float(n_grid * n_grid), 0.0))
    truth = {}
    for o in (3, 4):
        if o > L:
            continue
        tlist = list(itertools.combinations(range(L), o))
        coef = np.array([w[sum(1 << j for j in t)] for t in tlist], dtype=np.float64)
        p_arr = (2.0 * stats.norm.sf(np.abs(coef) / se_w)) if se_w > 0 else np.where(np.abs(coef) > 0, 0.0, 1.0)
        truth[o] = dict(tuples=tlist, coef=coef, se=np.full(len(tlist), se_w), p=p_arr)
    return truth, dict(
        n_cells=n_grid,
        min_reps=int(cell_n.min()),
        max_reps=int(cell_n.max()),
        wh_coeff_se=se_w,
        wh_var_frac={o: float(np.sum(w[pc == o] ** 2) / np.sum(w[1:] ** 2)) for o in range(1, min(L, 5) + 1)},
    )


def _truth_from_coef_dict(L, coef_dict, orders):
    """Build aligned truth arrays for all d-tuples (0-indexed) from 1-indexed coef dict."""
    out = {}
    for d in orders:
        tlist = list(itertools.combinations(range(L), d))
        coef = np.zeros(len(tlist), dtype=np.float64)
        se = np.zeros(len(tlist), dtype=np.float64)
        p = np.ones(len(tlist), dtype=np.float64)
        have = np.zeros(len(tlist), dtype=bool)
        for i, t in enumerate(tlist):
            key = tuple(j + 1 for j in t)
            if key in coef_dict:
                coef[i], se[i], p[i] = coef_dict[key]
                have[i] = True
        out[d] = dict(tuples=tlist, coef=coef, se=se, p=p, have=have)
    return out


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------
def load_ch65(antigen):
    rows = list(csv.DictReader(open(os.path.join(ATLAS, "ch65", "CH65.csv"))))
    X_all = np.array([[int(c) for c in r["variant"]] for r in rows], dtype=np.uint8)
    y_all = np.array([-_parse_float(r[f"{antigen}_log10Kd"]) for r in rows], dtype=np.float64)
    inter, cdict = parse_coef_txt(open(os.path.join(ATLAS, "ch65", f"CH65_{antigen}_3order_biochem.txt")))
    if antigen == "SI06":
        # Verified: CH65_SI06_3order_biochem.txt was fit on N176H (0-idx site 10, 1-idx 11) == 1
        m_sub = (X_all[:, 10] == 1)
        X_sub = np.delete(X_all[m_sub], 10, axis=1)
        y_sub = y_all[m_sub]
        note = "Sliced to N176H (site 11, 0-idx 10) == 1 sub-library (15 sites, r=0.9984 vs 8*WH3); biochem_3 == 8*stat_3 on top order."
    else:
        X_sub, y_sub = X_all, y_all
        note = "Complete 2^16 library, left-to-right sites; only *_3order_biochem.txt published (top order biochem_3 == 8*stat_3)."
    ok = np.isfinite(y_sub)
    X, y = X_sub[ok], y_sub[ok]
    L = X.shape[1]
    return dict(
        name=f"CH65_{antigen}",
        family="CH65",
        source=f"ATLAS/ch65/CH65.csv + CH65_{antigen}_3order_biochem.txt",
        X=X, y=y, L=L, n_total=int(X_sub.shape[0]),
        complete=(X.shape[0] == (1 << L)),
        orders=(3,),
        truth_source="published_3order_biochem (top order == 8 * stat)",
        parametrisation="biochem_3 (proportional to stat_3 at top order)",
        truth=_truth_from_coef_dict(L, cdict, (3,)),
        secondary_truth=None,
        pub_stat_model=None,
        note=note,
        gated_g1=True, gated_g2=False, gated_g3=False,
        gated_g5=(antigen == "MA90"),
    )


def load_cr9114(antigen):
    cr = os.path.join(PUB, "cr9114_cr6261_phillips2021", "bnab-landscapes", "CR9114")
    rows = list(csv.DictReader(open(os.path.join(cr, "Kd_meanbin/kd_processed/20210427_HA_unadj_fil_merg.csv"))))
    X_all = np.array([[int(c) for c in r["variant"]] for r in rows], dtype=np.uint8)
    if antigen == "H1":
        y_all = np.array([_parse_float(r["h1_mean"]) for r in rows], dtype=np.float64)
        inter_s, c_stat = parse_coef_txt(open(os.path.join(cr, "Epistasis_linear_models/model_coefs/H1_5order_stat.txt")))
        _, c_bio = parse_coef_txt(open(os.path.join(cr, "Epistasis_linear_models/model_coefs/H1_5order_biochem.txt")))
        X_sub, y_sub = X_all, y_all
        orders = (3, 4, 5)
        note = "2^16 library, left-to-right sites; published 5th-order statistical (+/-1) truth (secondary biochem also reported)."
    elif antigen == "H3":
        y_all = np.array([_parse_float(r["h3_mean"]) for r in rows], dtype=np.float64)
        inter_s, c_stat_raw = parse_coef_txt(open(os.path.join(cr, "Epistasis_linear_models/model_coefs/H3_4order_stat.txt")))
        _, c_bio_raw = parse_coef_txt(open(os.path.join(cr, "Epistasis_linear_models/model_coefs/H3_4order_biochem.txt")))
        # Verified exact match (r=1.000000, max diff 2.7e-15): sites 4, 9, 10 (0-idx 3, 8, 9) == 1
        keep_sites = [j for j in range(16) if j not in (3, 8, 9)]
        site_remap = {j + 1: i + 1 for i, j in enumerate(keep_sites)}
        c_stat = {tuple(site_remap[s] for s in t): v for t, v in c_stat_raw.items()}
        c_bio = {tuple(site_remap[s] for s in t): v for t, v in c_bio_raw.items()}
        m_sub = (X_all[:, 3] == 1) & (X_all[:, 8] == 1) & (X_all[:, 9] == 1)
        X_sub = X_all[m_sub][:, keep_sites]
        y_sub = y_all[m_sub]
        orders = (3, 4)
        note = "Sliced to exact 2^13 sub-library where sites 4, 9, 10 (0-idx 3, 8, 9) == 1 (13 sites, r=1.000000 vs H3_4order_stat.txt)."
    else:
        raise ValueError(antigen)
    ok = np.isfinite(y_sub)
    X, y = X_sub[ok], y_sub[ok]
    L = X.shape[1]
    return dict(
        name=f"CR9114_{antigen}",
        family="CR9114",
        source=f"cr9114_cr6261_phillips2021/bnab-landscapes/CR9114 ({antigen})",
        X=X, y=y, L=L, n_total=int(X_sub.shape[0]),
        complete=(X.shape[0] == (1 << L)),
        orders=orders,
        truth_source=f"published_{max(orders)}order_stat",
        parametrisation="statistical (+/-1)",
        truth=_truth_from_coef_dict(L, c_stat, orders),
        secondary_truth=dict(label="biochem (0/1)", data=_truth_from_coef_dict(L, c_bio, orders)),
        pub_stat_model=(inter_s, c_stat),
        note=note,
        gated_g1=True, gated_g2=True, gated_g3=(antigen == "H1"),
        gated_g5=(antigen == "H1"),
    )


def load_cr6261(antigen):
    cr6 = os.path.join(PUB, "cr9114_cr6261_phillips2021", "bnab-landscapes", "CR6261")
    rows = list(csv.DictReader(open(os.path.join(cr6, "Kd_meanbin/kd_processed/20210323_6261_HA_unadj_fil_merg.csv"))))
    X_all = np.array([[int(c) for c in r["variant"]] for r in rows], dtype=np.uint8)
    col = "h1_mean" if antigen == "H1" else "h9_mean"
    y_all = np.array([_parse_float(r[col]) for r in rows], dtype=np.float64)
    inter_s, c_stat = parse_coef_txt(open(os.path.join(cr6, f"Epistasis_linear_models/model_coefs/{antigen}_4order_stat.txt")))
    ok = np.isfinite(y_all)
    X, y = X_all[ok], y_all[ok]
    L = X.shape[1]
    return dict(
        name=f"CR6261_{antigen}",
        family="CR6261",
        source=f"cr9114_cr6261_phillips2021/bnab-landscapes/CR6261 ({antigen})",
        X=X, y=y, L=L, n_total=2048,
        complete=False,
        orders=(3, 4),
        truth_source="published_4order_stat",
        parametrisation="statistical (+/-1)",
        truth=_truth_from_coef_dict(L, c_stat, (3, 4)),
        secondary_truth=None,
        pub_stat_model=(inter_s, c_stat),
        note=f"Incomplete 2^11 library ({X.shape[0]}/2,048 finite), left-to-right sites (OLS corr > 0.9988 vs published 1st-order stat).",
        gated_g1=False, gated_g2=False, gated_g3=False, gated_g5=False,
    )


def load_omicron_ace2():
    tp = os.path.join(PUB, "omicron_rbd_moulana2022", "compensatory_epistasis_omicron-main.tar.gz")
    with tarfile.open(tp) as tf:
        kd_lines = tf.extractfile("compensatory_epistasis_omicron-main/Final_Figures/data/cleaned_Kds_RBD_ACE2.tsv").read().decode().splitlines()
        stat_lines = tf.extractfile("compensatory_epistasis_omicron-main/Final_Figures/data/ACE2_5order_stat.txt").read().decode().splitlines()
        bio_lines = tf.extractfile("compensatory_epistasis_omicron-main/Final_Figures/data/ACE2_5order_biochem.txt").read().decode().splitlines()
    rows = list(csv.DictReader(kd_lines, delimiter="\t"))
    X = np.array([[int(c) for c in r["geno"]] for r in rows], dtype=np.uint8)
    y = np.array([_parse_float(r["log10Kd"]) for r in rows], dtype=np.float64)
    inter_s, c_stat = parse_coef_txt(stat_lines)
    _, c_bio = parse_coef_txt(bio_lines)
    ok = np.isfinite(y)
    X, y = X[ok], y[ok]
    L = X.shape[1]
    return dict(
        name="Omicron_ACE2",
        family="Omicron_RBD",
        source="omicron_rbd_moulana2022/compensatory_epistasis_omicron-main.tar.gz (ACE2)",
        X=X, y=y, L=L, n_total=32768,
        complete=(X.shape[0] == 32768),
        orders=(3, 4, 5),
        truth_source="published_5order_stat",
        parametrisation="statistical (+/-1)",
        truth=_truth_from_coef_dict(L, c_stat, (3, 4, 5)),
        secondary_truth=dict(label="biochem (0/1)", data=_truth_from_coef_dict(L, c_bio, (3, 4, 5))),
        pub_stat_model=(inter_s, c_stat),
        note="Complete 2^15 library (32,768/32,768), left-to-right sites; published 5th-order statistical (+/-1) truth (secondary biochem also reported).",
        gated_g1=True, gated_g2=True, gated_g3=True, gated_g5=True,
    )


def load_trna():
    """Compute fitness from tRNA_Phylo_varcounts.tab following R script 001 (since .RData
    cannot be read without Rscript/rdata/pyreadr) and take the most complete 2^10 biallelic
    sub-library."""
    tp = os.path.join(PUB, "trna_domingo2018", "Higher-order_epistasis_tRNA-master.tar.gz")
    with tarfile.open(tp) as tf:
        lines = tf.extractfile("Higher-order_epistasis_tRNA-master/001-Data/tRNA_Phylo_varcounts.tab").read().decode().splitlines()
    rows = [l.split("\t") for l in lines[1:]]
    wt_row = [r for r in rows if int(r[2]) == 0][0]
    wt_seq = wt_row[0]
    # Filter per R script 001: WT or (P_IN_1 > 8 & P_IN_2 > 8 & all P_OUT > 0)
    kept = []
    for r in rows:
        in1, in2 = int(r[6]), int(r[7])
        outs = [int(x) for x in r[8:14]]
        if int(r[2]) == 0 or (in1 > 8 and in2 > 8 and all(o > 0 for o in outs)):
            kept.append(r)

    tot_out = np.sum([[int(x) for x in r[8:14]] for r in kept], axis=0).astype(np.float64)
    tot_in = np.sum([[int(r[6]), int(r[7])] for r in kept], axis=0).astype(np.float64)
    OD_out = np.array([1.39, 1.21, 1.30, 1.17, 1.23, 1.14], dtype=np.float64)
    OD_in = 0.015
    fit_vals = np.zeros(len(kept), dtype=np.float64)
    se_vals = np.zeros(len(kept), dtype=np.float64)
    wt_idx = None
    for i, r in enumerate(kept):
        if int(r[2]) == 0:
            wt_idx = i
        outs = np.array([int(x) for x in r[8:14]], dtype=np.float64)
        ins = np.array([int(r[6]), int(r[7])], dtype=np.float64)
        out_f = (outs / tot_out) * OD_out
        out_se = np.sqrt(1.0 / outs + 1.0 / tot_out)
        w1 = 1.0 / (out_se[:3] ** 2)
        w2 = 1.0 / (out_se[3:] ** 2)
        f_out1 = float(np.sum(out_f[:3] * w1) / np.sum(w1))
        f_out2 = float(np.sum(out_f[3:] * w2) / np.sum(w2))
        se_out1 = math.sqrt(1.0 / float(np.sum(w1)))
        se_out2 = math.sqrt(1.0 / float(np.sum(w2)))
        in_f = (ins / tot_in) * OD_in
        in_se = np.sqrt(1.0 / ins + 1.0 / tot_in)
        p1 = math.log2(f_out1 / in_f[0])
        p2 = math.log2(f_out2 / in_f[1])
        s1 = (1.0 / math.log(2.0)) * math.sqrt(se_out1 ** 2 + in_se[0] ** 2)
        s2 = (1.0 / math.log(2.0)) * math.sqrt(se_out2 ** 2 + in_se[1] ** 2)
        wp = np.array([1.0 / (s1 ** 2), 1.0 / (s2 ** 2)])
        fvar = float((p1 * wp[0] + p2 * wp[1]) / np.sum(wp))
        svar = math.sqrt(1.0 / float(np.sum(wp)))
        fit_vals[i] = fvar
        se_vals[i] = svar
    wt_f, wt_s = fit_vals[wt_idx], se_vals[wt_idx]
    # Note: R script takes log(fvar / wt_f); clamp tiny/negative ratio safely if present
    valid_ratio = (fit_vals > 0.0) & (wt_f > 0.0)
    fit_rel = np.full(len(kept), np.nan, dtype=np.float64)
    se_rel = np.full(len(kept), np.nan, dtype=np.float64)
    fit_rel[valid_ratio] = np.log(fit_vals[valid_ratio] / wt_f)
    se_rel[valid_ratio] = np.sqrt((se_vals[valid_ratio] / fit_vals[valid_ratio]) ** 2 + (wt_s / wt_f) ** 2)

    # Extract most complete biallelic 2^10 sub-library over targeted positions
    pos10 = [0, 1, 5, 26, 42, 45, 65, 68, 69, 70]  # 0-idx of [1,2,6,27,43,46,66,69,70,71]
    alt10 = ("A", "G", "T", "T", "C", "T", "T", "G", "T", "T")
    wt10 = tuple(wt_seq[p] for p in pos10)
    X_list, y_list, s_list = [], [], []
    other_pos = [j for j in range(len(wt_seq)) if j not in pos10]
    for i, r in enumerate(kept):
        if not valid_ratio[i]:
            continue
        seq = r[0]
        if not all(seq[j] == wt_seq[j] for j in other_pos):
            continue
        bits = []
        ok_b = True
        for p, w_b, a_b in zip(pos10, wt10, alt10):
            ch = seq[p]
            if ch == w_b:
                bits.append(0)
            elif ch == a_b:
                bits.append(1)
            else:
                ok_b = False
                break
        if ok_b:
            X_list.append(bits)
            y_list.append(fit_rel[i])
            s_list.append(se_rel[i])
    X = np.array(X_list, dtype=np.uint8)
    y = np.array(y_list, dtype=np.float64)
    se_arr = np.array(s_list, dtype=np.float64)
    L = 10

    # Compute exact statistical (+/-1) coefficients up to order 4 via BLAS-free Cholesky OLS
    ols4 = fixed_order_ols_stat(X, y, 4, ridge=1e-8)
    # Propagate measurement error variance per coefficient: Var(beta) = G^-1 (E^T diag(se^2) E) G^-1
    # Simplified conservative diagonal approximation using mean se^2 * (G^-1)_ii (exact under homoscedastic SE)
    mean_se2 = float(np.mean(se_arr ** 2))
    resid_var = float(np.var(ols4["resid"], ddof=min(len(ols4["terms"]), max(X.shape[0] - 1, 1))))
    # Use max(mean_se2, resid_var) for honest SEs of computed truth
    eff_var = max(mean_se2, resid_var)
    inv_diag = _chol_invert_diag(ols4["G"])
    coef_se = np.sqrt(np.maximum(eff_var * inv_diag, 1e-18))
    coef_map = {t: (float(b), float(s), float(2.0 * stats.norm.sf(abs(b) / s)))
                for t, b, s in zip(ols4["terms"], ols4["beta"], coef_se) if len(t) >= 1}
    cdict = {tuple(j + 1 for j in t): v for t, v in coef_map.items()}
    return dict(
        name="tRNA_2to10",
        family="tRNA",
        source="trna_domingo2018/Higher-order_epistasis_tRNA-master.tar.gz (tRNA_Phylo_varcounts.tab)",
        X=X, y=y, L=L, n_total=1024,
        complete=(X.shape[0] == 1024),
        orders=(3, 4),
        truth_source="computed_OLS_stat_from_varcounts (.RData unreadable: no Rscript/rdata/pyreadr)",
        parametrisation="statistical (+/-1)",
        truth=_truth_from_coef_dict(L, cdict, (3, 4)),
        secondary_truth=None,
        pub_stat_model=None,
        note=(f".RData truth files unreadable (no Rscript/rdata/pyreadr installed). Fitness recomputed from "
              f"tRNA_Phylo_varcounts.tab per R script 001; extracted most complete 2^10 biallelic cube "
              f"({X.shape[0]}/1,024 variants) and fit order<=4 statistical OLS (eff_var={eff_var:.4f})."),
        gated_g1=False, gated_g2=False, gated_g3=False, gated_g5=False,
    )


def load_splice5(context):
    p = os.path.join(PUB, "splice5_wong2018", "psi_9nt.txt")
    rows = list(csv.DictReader(open(p), delimiter="\t"))
    seqs = [r["ss"] for r in rows]
    col = f"{context}_9nt"
    se_col = f"{context}_9nt_stderr"
    y = np.array([_parse_float(r[col]) for r in rows], dtype=np.float64)
    se = np.array([_parse_float(r[se_col]) for r in rows], dtype=np.float64)
    # 8 variable positions (pos 3 fixed 'G'); collapse with HGSSE R/Y (C/T/U -> 1, A/G -> 0)
    var_pos = [0, 1, 2, 4, 5, 6, 7, 8]
    X_bin, truth, meta = compute_ry_cell_wh_truth(seqs, y, var_pos, se=se)
    ok = np.isfinite(y)
    return dict(
        name=f"splice5_{context}",
        family="splice5",
        source=f"splice5_wong2018/psi_9nt.txt ({col})",
        X=X_bin[ok], y=y[ok], L=len(var_pos), n_total=len(seqs),
        complete=False,  # 4-base DNA collapsed to R/Y binary (8 sites -> 2^8 cells)
        orders=(3, 4),
        truth_source="computed_WH_stat_on_RY_cell_means",
        parametrisation="statistical (+/-1) over R/Y-collapsed 8-site grid",
        truth=truth,
        secondary_truth=None,
        pub_stat_model=None,
        extra_meta=meta,
        note=(f"Complete 9-nt 5'SS library (pos 4 fixed G, 8 variable nt collapsed to binary R/Y: C/U=1, A/G=0). "
              f"Exact WH (+/-1) truth computed on 2^8={meta['n_cells']} cell means ({meta['mean_seqs_per_cell']:.1f} seqs/cell)."),
        gated_g1=False, gated_g2=False, gated_g3=False, gated_g5=False,
    )


def load_fas_exon6():
    p = os.path.join(PUB, "fas_exon6_baeza2019", "Centurion2019.csv")
    rows = list(csv.DictReader(open(p)))
    seqs = [r["sequences"] for r in rows]
    y = np.array([_parse_float(r["fitness"]) for r in rows], dtype=np.float64)
    # Pos 1 is triallelic {C, G, T}; pos 2..11 are biallelic (10 sites, 3 exact replicates per 2^10 genotype)
    al10 = [sorted(set(s[j] for s in seqs)) for j in range(1, 11)]
    X_bin = np.array([[1 if s[j + 1] == al10[j][1] else 0 for j in range(10)] for s in seqs], dtype=np.uint8)
    truth, meta = compute_replicated_binary_wh_truth(X_bin, y)
    return dict(
        name="fas_exon6",
        family="fas_exon6",
        source="fas_exon6_baeza2019/Centurion2019.csv",
        X=X_bin, y=y, L=10, n_total=len(seqs),
        complete=True,
        orders=(3, 4),
        truth_source="computed_WH_stat_on_10site_cell_means (3 pos1 replicates)",
        parametrisation="statistical (+/-1)",
        truth=truth,
        secondary_truth=None,
        pub_stat_model=None,
        extra_meta=meta,
        note="3,072 = 3 x 2^10 library: 10 biallelic sites with pos-1 {C,G,T} treated as 3 replicates per genotype for exact WH truth & empirical SE.",
        gated_g1=False, gated_g2=False, gated_g3=False, gated_g5=False,
    )


def load_fola_dhfr():
    p = os.path.join(PUB, "fola_dhfr_papkou2023", "fitness_data_science_papkou2023.tsv")
    seqs, y_l, s_l = [], [], []
    with open(p) as f:
        r = csv.reader(f, delimiter="\t")
        next(r)
        for row in r:
            seqs.append(row[1])
            y_l.append(_parse_float(row[3]))
            s_l.append(_parse_float(row[4]))
    y = np.array(y_l, dtype=np.float64)
    se = np.array(s_l, dtype=np.float64)
    var_pos = list(range(9))
    X_bin, truth, meta = compute_ry_cell_wh_truth(seqs, y, var_pos, se=se)
    ok = np.isfinite(y)
    return dict(
        name="folA_DHFR",
        family="folA_DHFR",
        source="fola_dhfr_papkou2023/fitness_data_science_papkou2023.tsv",
        X=X_bin[ok], y=y[ok], L=9, n_total=len(seqs),
        complete=False,
        orders=(3, 4),
        truth_source="computed_WH_stat_on_RY_cell_means (no published coef table)",
        parametrisation="statistical (+/-1) over R/Y-collapsed 9-site grid",
        truth=truth,
        secondary_truth=None,
        pub_stat_model=None,
        extra_meta=meta,
        note=(f"261,332 of 4^9=262,144 DNA variants collapsed to binary R/Y (C/T=1, A/G=0) across 9 nt sites. "
              f"Exact WH (+/-1) truth computed on 2^9={meta['n_cells']} cell means ({meta['mean_seqs_per_cell']:.1f} seqs/cell)."),
        gated_g1=False, gated_g2=False, gated_g3=False, gated_g5=False,
    )


def load_tem1():
    p = os.path.join(PUB, "tem1_weinreich2006", "Weinreich2006Tan2011_Weinreich2006.csv")
    rows = list(csv.DictReader(open(p)))
    X = np.array([[int(c) for c in r["sequences"]] for r in rows], dtype=np.uint8)
    y = np.array([_parse_float(r["fitness"]) for r in rows], dtype=np.float64)
    w, _, _ = wh_stat_coeffs(X, y)
    truth = {}
    for o in (3, 4):
        tlist = list(itertools.combinations(range(5), o))
        coef = np.array([w[sum(1 << j for j in t)] for t in tlist], dtype=np.float64)
        truth[o] = dict(tuples=tlist, coef=coef, se=np.zeros(len(tlist)), p=np.where(np.abs(coef) > 0, 0.0, 1.0))
    return dict(
        name="TEM1_Weinreich2006",
        family="TEM1",
        source="tem1_weinreich2006/Weinreich2006Tan2011_Weinreich2006.csv",
        X=X, y=y, L=5, n_total=32,
        complete=True,
        orders=(3, 4),
        truth_source="computed_WH_stat (no per-variant SE)",
        parametrisation="statistical (+/-1)",
        truth=truth,
        secondary_truth=None,
        pub_stat_model=None,
        note="Small complete 2^5 = 32 landscape: tests HGSSE's min_group_size=20 floor (contrast impossible) and zero-power small-M regime.",
        gated_g1=False, gated_g2=False, gated_g3=False, gated_g5=False,
    )


# ---------------------------------------------------------------------------
# Controls, selection, scanning & metrics
# ---------------------------------------------------------------------------
def build_controls(D, seed):
    """Build matched lower-order-only phenotypes with matched residual Gaussian noise."""
    X, y, L = D["X"], D["y"], D["L"]
    rng = np.random.default_rng(seed)
    n = y.size

    # Use exact FWHT on complete binary grids (zero BLAS, instant); else BLAS-free Cholesky OLS
    if D["complete"] and X.shape[0] == (1 << L):
        w, _, _ = wh_stat_coeffs(X, y)
        E = 2.0 * X.astype(np.float64) - 1.0
        y1 = np.full(n, w[0], dtype=np.float64)
        for j in range(L):
            y1 += w[1 << j] * E[:, j]
        y12 = y1.copy()
        for j, k in itertools.combinations(range(L), 2):
            y12 += w[(1 << j) | (1 << k)] * E[:, j] * E[:, k]
        fit_info = dict(method="exact_fwht",
                        ord1_r2=float(1.0 - np.var(y - y1) / np.var(y)),
                        ord12_r2=float(1.0 - np.var(y - y12) / np.var(y)))
    else:
        ols1 = fixed_order_ols_stat(X, y, 1)
        ols12 = fixed_order_ols_stat(X, y, 2)
        y1, y12 = ols1["yhat"], ols12["yhat"]
        fit_info = dict(method="fixed_order_cholesky_ols",
                        ord1_r2=ols1["r2"], ord12_r2=ols12["r2"])

    sd1 = float(np.std(y - y1))
    sd12 = float(np.std(y - y12))
    y1_ge, ge_info = fit_global_epistasis_1d(y1, y)
    sd1_ge = float(np.std(y - y1_ge))

    ctrls = dict(
        observed=y,
        ctrl_ord1=y1 + rng.normal(0.0, sd1, size=n),
        ctrl_ord12=y12 + rng.normal(0.0, sd12, size=n),
        ctrl_ord1_ge=y1_ge + rng.normal(0.0, sd1_ge, size=n),
    )
    fit_info.update(ord1_resid_sd=sd1, ord12_resid_sd=sd12, ord1_ge=ge_info)

    if D["pub_stat_model"] is not None and max(D["orders"]) >= 4:
        inter_s, c_stat = D["pub_stat_model"]
        y123 = eval_stat_model(X, inter_s, c_stat, 3)
        sd123 = float(np.std(y - y123))
        ctrls["ctrl_ord123"] = y123 + rng.normal(0.0, sd123, size=n)
        fit_info["ord123_r2"] = float(1.0 - np.var(y - y123) / np.var(y))
        fit_info["ord123_resid_sd"] = sd123

    return ctrls, fit_info


def top_mask(y, frac, rng):
    """Boolean mask of top `frac` fraction of rows with deterministic tie-breaking."""
    n = y.size
    n_hi = int(round(frac * n))
    key = y + 1e-12 * rng.random(n)
    order = np.argsort(-key, kind="stable")
    mask = np.zeros(n, dtype=bool)
    mask[order[:n_hi]] = True
    return mask


def auroc(scores, labels):
    labels = np.asarray(labels, bool)
    if not labels.any() or labels.all():
        return None
    ranks = stats.rankdata(scores)
    n1 = int(labels.sum())
    n0 = int(labels.size - n1)
    return float((ranks[labels].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _scan_mode(X, y, d, mode, *, threads, device, seed):
    """Run one public-API HGSSE scan for (X, y, order d, mode).
    Returns dict mapping d-tuple -> (z, g2, log10_p_exact_bonf, log10_p_exact, unident, capped)
    plus metadata (n_evaluated, n_testable, n_unidentifiable, dup_report, error)."""
    L = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(seed)

    if mode in ("contrast_q50", "contrast_q25"):
        frac = 0.50 if mode == "contrast_q50" else 0.25
        m_hi = top_mask(y, frac, rng)
        n_hi, n_lo = int(m_hi.sum()), int((~m_hi).sum())
        labels = np.where(m_hi, "high", "low")
        ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=0.0, compact=False)
        topo = hgsse.Topology.window(d, L - 1)
        n_cand = int(topo.count(ds.L, ds.c))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = hgsse.scan(ds, topo, metric="g2", top_k=n_cand, min_score=0.0,
                                 exact_p=True, contrast=labels, reference="low",
                                 n_threads=threads, device=device)
        except ValueError as exc:
            return dict(error=str(exc), n_hi=n_hi, n_lo=n_lo)
        h = res.hits
        loci = np.asarray(h.loci, dtype=np.int64)
        z = np.asarray(h["z_contrast"], dtype=np.float64)
        g2 = np.asarray(h["g2_contrast"], dtype=np.float64)
        lpe = np.asarray(h["log10_p_exact"], dtype=np.float64)
        lpe_b = np.asarray(h["log10_p_exact_bonf"], dtype=np.float64)
        lpe_tb = np.asarray(h["log10_p_exact_testable_bonf"], dtype=np.float64)
        unid = np.asarray(h["unidentifiable"], dtype=bool)
        cap = np.asarray(h["exact_capped"], dtype=bool) if "exact_capped" in h.column_names else np.zeros(len(h), bool)
        out = {tuple(int(x) for x in loci[i]): (float(z[i]), float(g2[i]), float(lpe_b[i]),
                                                float(lpe_tb[i]), float(lpe[i]), bool(unid[i]), bool(cap[i]))
               for i in range(len(h))}
        return dict(tuples=out, n_evaluated=int(res.n_evaluated), n_testable=int(res.n_testable),
                    n_unidentifiable=int(res.n_unidentifiable), n_hi=n_hi, n_lo=n_lo,
                    n_exact_capped=int(cap.sum()), seconds=float(res.seconds))

    if mode == "weighted_exp":
        sd = float(np.std(y))
        yn = (y - float(np.mean(y))) / (sd if sd > 1e-12 else 1.0)
        w = np.exp(np.clip(yn, -20.0, 20.0))
        p = w / float(np.sum(w))
        idx = rng.choice(n, size=n, replace=True, p=p)
        Xw = X[idx]
        ds = hgsse.Dataset.from_numpy(Xw, alphabet="binary", reduction="native", min_maf=0.0, compact=False)
        dup = ds.duplicate_report().to_dict()
        topo = hgsse.Topology.window(d, L - 1)
        n_cand = int(topo.count(ds.L, ds.c))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = hgsse.scan(ds, topo, metric="g2", top_k=n_cand, min_score=0.0,
                             exact_p=True, n_threads=threads, device=device)
        h = res.hits
        loci = np.asarray(h.loci, dtype=np.int64)
        z = np.asarray(h.z, dtype=np.float64)
        g2 = np.asarray(h.g2, dtype=np.float64)
        lpe = np.asarray(h.log10_p_exact, dtype=np.float64)
        lpe_b = np.asarray(h.log10_p_exact_bonf, dtype=np.float64)
        lpe_tb = np.asarray(h.log10_p_exact_testable_bonf, dtype=np.float64)
        unid = np.asarray(h.unidentifiable, dtype=bool)
        out = {tuple(int(x) for x in loci[i]): (float(z[i]), float(g2[i]), float(lpe_b[i]),
                                                float(lpe_tb[i]), float(lpe[i]), bool(unid[i]), False)
               for i in range(len(h))}
        return dict(tuples=out, n_evaluated=int(res.n_evaluated), n_testable=int(res.n_testable),
                    n_unidentifiable=int(res.n_unidentifiable), m_draw=int(n),
                    n_exact_capped=0, duplicate_report=dup, seconds=float(res.seconds))

    if mode == "phenocol_q25":
        m_hi = top_mask(y, 0.25, rng)
        y_col = m_hi.astype(np.uint8)[:, None]
        Xy = np.hstack([X, y_col])
        ds = hgsse.Dataset.from_numpy(Xy, alphabet="binary", reduction="native", min_maf=0.0, compact=False)
        topo = hgsse.Topology.window(d + 1, L)
        n_cand = int(topo.count(ds.L, ds.c))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = hgsse.scan(ds, topo, metric="g2", top_k=n_cand, min_score=0.0,
                             exact_p=True, n_threads=threads, device=device)
        h = res.hits
        loci = np.asarray(h.loci, dtype=np.int64)
        mask_y = (loci[:, -1] == L)
        z = np.asarray(h.z, dtype=np.float64)
        g2 = np.asarray(h.g2, dtype=np.float64)
        lpe = np.asarray(h.log10_p_exact, dtype=np.float64)
        lpe_b = np.asarray(h.log10_p_exact_bonf, dtype=np.float64)
        lpe_tb = np.asarray(h.log10_p_exact_testable_bonf, dtype=np.float64)
        unid = np.asarray(h.unidentifiable, dtype=bool)
        out = {tuple(int(x) for x in loci[i, :-1]): (float(z[i]), float(g2[i]), float(lpe_b[i]),
                                                     float(lpe_tb[i]), float(lpe[i]), bool(unid[i]), False)
               for i in np.flatnonzero(mask_y)}
        return dict(tuples=out, n_evaluated=int(res.n_evaluated), n_testable=int(res.n_testable),
                    n_unidentifiable=int(res.n_unidentifiable), n_tuples_with_y=int(mask_y.sum()),
                    n_exact_capped=0, seconds=float(res.seconds))

    raise ValueError(f"Unknown mode: {mode}")


def score_against_truth(scan_out, truth_d):
    """Compute rank correlation, precision/recall, AUROC, and sign agreement vs truth."""
    if "error" in scan_out:
        return dict(error=scan_out["error"])
    tmap = scan_out["tuples"]
    tlist = truth_d["tuples"]
    coef = truth_d["coef"]
    pval = truth_d["p"]
    have = truth_d.get("have", np.ones(len(tlist), dtype=bool))
    idx_h = np.flatnonzero(have)

    n_t = int(idx_h.size)
    z_arr = np.zeros(n_t, dtype=np.float64)
    g2_arr = np.zeros(n_t, dtype=np.float64)
    lpe_b = np.zeros(n_t, dtype=np.float64)
    unid = np.ones(n_t, dtype=bool)
    capped = np.zeros(n_t, dtype=bool)
    for k, i in enumerate(idx_h):
        rec = tmap.get(tlist[i])
        if rec is not None:
            z_arr[k], g2_arr[k], lpe_b[k], _lpe_tb, _lpe, unid[k], capped[k] = rec

    c_h = coef[idx_h]
    p_h = pval[idx_h]
    abs_z = np.abs(z_arr)
    abs_c = np.abs(c_h)
    valid_stat = (~unid) & np.isfinite(z_arr) & np.isfinite(lpe_b)
    n_test = int(valid_stat.sum())

    truth_sig = (p_h < (0.05 / max(n_t, 1)))
    hgsse_sig = valid_stat & (lpe_b <= LOG05)
    tp = int((hgsse_sig & truth_sig).sum())
    n_ts = int(truth_sig.sum())
    n_hs = int(hgsse_sig.sum())

    rho_abs = _fl(stats.spearmanr(abs_z, abs_c).statistic) if (n_t >= 3 and np.std(abs_z) > 0 and np.std(abs_c) > 0) else None
    rho_sgn = _fl(stats.spearmanr(z_arr, c_h).statistic) if (n_t >= 3 and np.std(z_arr) > 0 and np.std(c_h) > 0) else None
    prec = (tp / n_hs) if n_hs > 0 else None
    rec = (tp / n_ts) if n_ts > 0 else None
    f1 = (2.0 * tp / (n_hs + n_ts)) if (n_hs + n_ts) > 0 else None
    auc = auroc(abs_z, truth_sig)

    top_n = min(20, n_t)
    ord_z = np.argsort(-abs_z, kind="stable")[:top_n]
    ord_c = set(np.argsort(-abs_c, kind="stable")[:top_n].tolist())
    prec_top20 = float(np.mean([i in ord_c for i in ord_z])) if top_n > 0 else None

    def _sgn_agree(mask):
        m = mask & (np.abs(z_arr) > 0) & (np.abs(c_h) > 0)
        return float(np.mean(np.sign(z_arr[m]) == np.sign(c_h[m]))) if m.any() else None

    return dict(
        n_tuples=n_t,
        n_evaluated=int(scan_out["n_evaluated"]),
        n_testable=int(scan_out["n_testable"]),
        n_unidentifiable=int(scan_out["n_unidentifiable"]),
        n_exact_capped=int(scan_out.get("n_exact_capped", 0)),
        spearman_abs_z_vs_abs_coef=rho_abs,
        spearman_z_vs_coef=rho_sgn,
        n_truth_sig=n_ts,
        n_hgsse_sig_exact=n_hs,
        tp=tp,
        precision=prec,
        recall=rec,
        f1=f1,
        auroc=auc,
        precision_at_top20=prec_top20,
        sign_agree_sig_tp=_sgn_agree(hgsse_sig & truth_sig),
        sign_agree_hgsse_sig=_sgn_agree(hgsse_sig),
        sign_agree_truth_sig=_sgn_agree(truth_sig),
        sign_agree_top20=_sgn_agree(np.isin(np.arange(n_t), ord_z)),
        seconds=round(float(scan_out.get("seconds", 0.0)), 3),
    )


# ---------------------------------------------------------------------------
# Gate evaluation
# ---------------------------------------------------------------------------
def evaluate_gates(rows, mode_equiv, quick):
    g1_names = G1_LANDSCAPES_QUICK if quick else G1_LANDSCAPES_FULL
    g2_names = G2_LANDSCAPES_QUICK if quick else G2_LANDSCAPES_FULL
    g3_names = () if quick else G3_LANDSCAPES_FULL
    g5_names = G5_LANDSCAPES_QUICK if quick else G5_LANDSCAPES_FULL
    modes = ("contrast_q50", "contrast_q25", "weighted_exp")

    def _get(ds, d, m, src):
        for r in rows:
            if r["dataset"] == ds and r["order"] == d and r["mode"] == m and r["source"] == src:
                return r["metrics"]
        return None

    # M13-G1
    g1_detail = {}
    g1_mode_counts = {}
    for m in modes:
        g1_detail[m] = {}
        cnt = 0
        for ds in g1_names:
            obs, c1, c12, cge = _get(ds, 3, m, "observed"), _get(ds, 3, m, "ctrl_ord1"), _get(ds, 3, m, "ctrl_ord12"), _get(ds, 3, m, "ctrl_ord1_ge")
            rho = obs["spearman_abs_z_vs_abs_coef"]
            d_c1 = rho - c1["spearman_abs_z_vs_abs_coef"]
            d_c12 = rho - c12["spearman_abs_z_vs_abs_coef"]
            d_ge = rho - cge["spearman_abs_z_vs_abs_coef"]
            rec_o = obs["recall"] or 0.0
            rec_m = max(c1["recall"] or 0.0, c12["recall"] or 0.0)
            prec_o = obs["precision"] or 0.0
            sgn = obs["sign_agree_sig_tp"]
            ok = (rho >= 0.30 and d_c1 >= 0.15 and d_c12 >= 0.15 and d_ge >= 0.10
                  and rec_o >= 0.15 and prec_o >= 0.50 and (rec_o - rec_m) >= 0.10
                  and (obs["tp"] < 5 or (sgn is not None and sgn >= 0.90)))
            g1_detail[m][ds] = dict(passed=bool(ok), rho=rho, d_ord1=d_c1, d_ord12=d_c12, d_ord1_ge=d_ge,
                                    recall=rec_o, precision=prec_o, d_recall=rec_o - rec_m, sign_tp=sgn, tp=obs["tp"])
            if ok:
                cnt += 1
        g1_mode_counts[m] = cnt
    g1_req = 2 if quick else 5
    g1_pass = max(g1_mode_counts.values()) >= g1_req

    # M13-G2
    g2_detail = {}
    g2_mode_counts = {}
    for m in modes:
        g2_detail[m] = {}
        cnt = 0
        for ds in g2_names:
            obs = _get(ds, 4, m, "observed")
            c1, c12, c123 = _get(ds, 4, m, "ctrl_ord1"), _get(ds, 4, m, "ctrl_ord12"), _get(ds, 4, m, "ctrl_ord123")
            rho = obs["spearman_abs_z_vs_abs_coef"]
            d_c1 = rho - c1["spearman_abs_z_vs_abs_coef"]
            d_c12 = rho - c12["spearman_abs_z_vs_abs_coef"]
            d_c123 = (rho - c123["spearman_abs_z_vs_abs_coef"]) if c123 is not None else None
            rec_o = obs["recall"] or 0.0
            rec_m = max(c1["recall"] or 0.0, c12["recall"] or 0.0)
            prec_o = obs["precision"] or 0.0
            sgn = obs["sign_agree_sig_tp"]
            ok = (rho >= 0.20 and d_c1 >= 0.10 and d_c12 >= 0.10
                  and (d_c123 is None or d_c123 >= 0.10)
                  and rec_o >= 0.05 and prec_o >= 0.50 and rec_o > rec_m
                  and (obs["tp"] < 3 or (sgn is not None and sgn >= 0.90)))
            g2_detail[m][ds] = dict(passed=bool(ok), rho=rho, d_ord1=d_c1, d_ord12=d_c12, d_ord123=d_c123,
                                    recall=rec_o, precision=prec_o, d_recall=rec_o - rec_m, sign_tp=sgn, tp=obs["tp"])
            if ok:
                cnt += 1
        g2_mode_counts[m] = cnt
    g2_req = 1 if quick else 2
    g2_pass = max(g2_mode_counts.values()) >= g2_req

    # M13-G3
    g3_detail = {}
    g3_mode_counts = {}
    if not quick:
        for m in modes:
            g3_detail[m] = {}
            cnt = 0
            for ds in g3_names:
                obs = _get(ds, 5, m, "observed")
                c1, c12, c123 = _get(ds, 5, m, "ctrl_ord1"), _get(ds, 5, m, "ctrl_ord12"), _get(ds, 5, m, "ctrl_ord123")
                rho = obs["spearman_abs_z_vs_abs_coef"]
                d_c1 = rho - c1["spearman_abs_z_vs_abs_coef"]
                d_c12 = rho - c12["spearman_abs_z_vs_abs_coef"]
                d_c123 = (rho - c123["spearman_abs_z_vs_abs_coef"]) if c123 is not None else None
                rec_o = obs["recall"] or 0.0
                rec_m = max(c1["recall"] or 0.0, c12["recall"] or 0.0)
                prec_o = obs["precision"]
                ok = (rho >= 0.10 and d_c1 >= 0.05 and d_c12 >= 0.05
                      and (d_c123 is None or d_c123 >= 0.05)
                      and rec_o > rec_m
                      and (obs["n_hgsse_sig_exact"] == 0 or (prec_o is not None and prec_o >= 0.50)))
                g3_detail[m][ds] = dict(passed=bool(ok), rho=rho, d_ord1=d_c1, d_ord12=d_c12, d_ord123=d_c123,
                                        recall=rec_o, precision=prec_o, d_recall=rec_o - rec_m, n_sig=obs["n_hgsse_sig_exact"])
                if ok:
                    cnt += 1
            g3_mode_counts[m] = cnt
        g3_pass = max(g3_mode_counts.values()) >= 1
    else:
        g3_pass = None

    # M13-G4: ctrl_ord1 weighted_exp FP fraction <= 0.01 across gated cells
    gated_cells = [(ds, 3) for ds in g1_names] + [(ds, 4) for ds in g2_names] + [(ds, 5) for ds in g3_names]
    fp_by_mode = {}
    for m in modes:
        n_fp1 = n_fp12 = n_tot = 0
        for ds, d in gated_cells:
            c1 = _get(ds, d, m, "ctrl_ord1")
            c12 = _get(ds, d, m, "ctrl_ord12")
            n_tot += c1["n_tuples"]
            n_fp1 += c1["n_hgsse_sig_exact"]
            n_fp12 += c12["n_hgsse_sig_exact"]
        fp_by_mode[m] = dict(n_tuples_total=n_tot, ctrl_ord1_fp=n_fp1,
                             ctrl_ord1_fp_frac=n_fp1 / max(n_tot, 1),
                             ctrl_ord12_fp=n_fp12, ctrl_ord12_fp_frac=n_fp12 / max(n_tot, 1))
    g4_pass = fp_by_mode["weighted_exp"]["ctrl_ord1_fp_frac"] <= 0.01

    # M13-G5: mode (a) phenocol_q25 vs mode (b) contrast_q25 equivalence
    g5_ok = all(
        (e["max_abs_z_diff"] <= 1e-6 and e["max_abs_lpe_diff"] <= 1e-6)
        for e in mode_equiv if e["dataset"] in g5_names
    ) and len([e for e in mode_equiv if e["dataset"] in g5_names]) > 0

    return dict(
        M13_G1=dict(criterion=GATE_SPEC["M13_G1"], required=g1_req, n_landscapes=len(g1_names),
                    mode_pass_counts=g1_mode_counts, passed=bool(g1_pass), detail=g1_detail),
        M13_G2=dict(criterion=GATE_SPEC["M13_G2"], required=g2_req, n_landscapes=len(g2_names),
                    mode_pass_counts=g2_mode_counts, passed=bool(g2_pass), detail=g2_detail),
        M13_G3=dict(criterion=GATE_SPEC["M13_G3"], required=None if quick else 1,
                    n_landscapes=len(g3_names), mode_pass_counts=g3_mode_counts,
                    passed=g3_pass, detail=g3_detail),
        M13_G4=dict(criterion=GATE_SPEC["M13_G4"], passed=bool(g4_pass),
                    n_gated_cells=len(gated_cells), by_mode=fp_by_mode),
        M13_G5=dict(criterion=GATE_SPEC["M13_G5"], passed=bool(g5_ok), rows=mode_equiv),
    )


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--md-only", action="store_true")
    args = ap.parse_args()
    threads = min(max(args.threads, 1), 6)
    dev_used = "cpu" if args.device == "auto" else args.device

    stem = "higher_order_controls.quick" if args.quick else "higher_order_controls"
    os.makedirs(RESULTS_DIR, exist_ok=True)
    jpath = os.path.join(RESULTS_DIR, stem + ".json")
    mpath = os.path.join(RESULTS_DIR, stem + ".md")

    if args.md_only:
        with open(jpath) as f:
            out = json.load(f)
        with open(mpath, "w") as f:
            f.write(render_md(out))
        print(f"re-rendered {mpath}")
        return

    T0 = time.perf_counter()
    log = lambda s: print(s, flush=True)  # noqa: E731

    if args.quick:
        loaders = [
            lambda: load_ch65("MA90"),
            lambda: load_cr9114("H1"),
        ]
    else:
        loaders = [
            lambda: load_ch65("MA90"),
            lambda: load_ch65("G189E"),
            lambda: load_ch65("SI06"),
            lambda: load_cr9114("H1"),
            lambda: load_cr9114("H3"),
            lambda: load_cr6261("H1"),
            lambda: load_cr6261("H9"),
            load_omicron_ace2,
            load_trna,
            lambda: load_splice5("brca2"),
            lambda: load_splice5("smn1"),
            load_fas_exon6,
            load_fola_dhfr,
            load_tem1,
        ]

    datasets_meta = []
    rows = []
    secondary_biochem = []
    mode_equiv = []
    dup_reports = []
    shortfalls = []

    for ds_idx, loader in enumerate(loaders):
        td0 = time.perf_counter()
        D = loader()
        name = D["name"]
        orders = (3, 4) if (args.quick and name == "CR9114_H1") else D["orders"]
        log(f"[{name}] L={D['L']}, M={D['X'].shape[0]:,}/{D['n_total']:,}, complete={D['complete']}, orders={orders}")
        ctrls, fit_info = build_controls(D, args.seed + 1000 * ds_idx + 17)

        dmeta = dict(
            name=name, family=D["family"], source=D["source"],
            L=int(D["L"]), M=int(D["X"].shape[0]), n_total=int(D["n_total"]),
            complete=bool(D["complete"]), orders=list(orders),
            truth_source=D["truth_source"], parametrisation=D["parametrisation"],
            truth_sig_by_order={str(d): int((D["truth"][d]["p"] < 0.05 / max(int(D["truth"][d].get("have", np.ones(len(D["truth"][d]["p"]), bool)).sum()), 1)).sum())
                                for d in orders},
            n_terms_by_order={str(d): int(D["truth"][d].get("have", np.ones(len(D["truth"][d]["p"]), bool)).sum()) for d in orders},
            control_fit=fit_info, note=D["note"],
            gated_g1=bool(D["gated_g1"]), gated_g2=bool(D["gated_g2"]),
            gated_g3=bool(D["gated_g3"] and not args.quick), gated_g5=bool(D["gated_g5"]),
        )
        if "extra_meta" in D:
            dmeta["extra_meta"] = D["extra_meta"]
        datasets_meta.append(dmeta)

        for d in orders:
            modes = ("contrast_q50", "contrast_q25", "weighted_exp")
            obs_contrast_q25 = None
            for mode in modes:
                for src, yy in ctrls.items():
                    s_seed = args.seed + 1000 * ds_idx + 100 * d + (0 if mode == "contrast_q50" else 1 if mode == "contrast_q25" else 2) * 10
                    scan_out = _scan_mode(D["X"], yy, d, mode, threads=threads, device=dev_used, seed=s_seed)
                    met = score_against_truth(scan_out, D["truth"][d])
                    if "error" in met:
                        shortfalls.append(f"{name} d={d} {mode} {src}: {met['error']}")
                    rows.append(dict(dataset=name, family=D["family"], order=int(d), mode=mode, source=src, metrics=met))
                    if mode == "weighted_exp" and src == "observed" and "duplicate_report" in scan_out:
                        dup_reports.append(dict(dataset=name, order=int(d), m_draw=scan_out["m_draw"], **scan_out["duplicate_report"]))
                    if mode == "contrast_q25" and src == "observed":
                        obs_contrast_q25 = scan_out
                        if D["secondary_truth"] is not None:
                            smet = score_against_truth(scan_out, D["secondary_truth"]["data"][d])
                            secondary_biochem.append(dict(dataset=name, order=int(d), mode=mode,
                                                          secondary_label=D["secondary_truth"]["label"],
                                                          stat_rho=met.get("spearman_abs_z_vs_abs_coef"),
                                                          stat_recall=met.get("recall"),
                                                          stat_precision=met.get("precision"),
                                                          stat_sign_tp=met.get("sign_agree_sig_tp"),
                                                          bio_rho=smet.get("spearman_abs_z_vs_abs_coef"),
                                                          bio_recall=smet.get("recall"),
                                                          bio_precision=smet.get("precision"),
                                                          bio_sign_tp=smet.get("sign_agree_sig_tp")))
                if "error" not in rows[-1]["metrics"]:
                    mo = next(r["metrics"] for r in rows if r["dataset"] == name and r["order"] == d and r["mode"] == mode and r["source"] == "observed")
                    m1 = next(r["metrics"] for r in rows if r["dataset"] == name and r["order"] == d and r["mode"] == mode and r["source"] == "ctrl_ord1")
                    m2 = next(r["metrics"] for r in rows if r["dataset"] == name and r["order"] == d and r["mode"] == mode and r["source"] == "ctrl_ord12")
                    log(f"  d={d} {mode:12s}: rho={_f(mo['spearman_abs_z_vs_abs_coef'])} (c1={_f(m1['spearman_abs_z_vs_abs_coef'])}, c12={_f(m2['spearman_abs_z_vs_abs_coef'])}) "
                        f"sig={mo['n_hgsse_sig_exact']}/{mo['n_truth_sig']} tp={mo['tp']} prec={_f(mo['precision'])} rec={_f(mo['recall'])} "
                        f"c1_fp={m1['n_hgsse_sig_exact']} c12_fp={m2['n_hgsse_sig_exact']} cap={mo['n_exact_capped']}")

            # Mode (a) phenocol_q25 on G5 landscapes
            if D["gated_g5"] and obs_contrast_q25 is not None and "error" not in obs_contrast_q25:
                s_seed_p = args.seed + 1000 * ds_idx + 100 * d + 1 * 10
                scan_p = _scan_mode(D["X"], D["y"], d, "phenocol_q25", threads=threads, device=dev_used, seed=s_seed_p)
                met_p = score_against_truth(scan_p, D["truth"][d])
                rows.append(dict(dataset=name, family=D["family"], order=int(d), mode="phenocol_q25", source="observed", metrics=met_p))
                # Verify exact z and log10_p_exact equivalence
                shared = sorted(set(scan_p["tuples"]) & set(obs_contrast_q25["tuples"]))
                dz = max(abs(scan_p["tuples"][t][0] - obs_contrast_q25["tuples"][t][0]) for t in shared)
                dl = max(abs(scan_p["tuples"][t][4] - obs_contrast_q25["tuples"][t][4]) for t in shared)
                m_c25 = next(r["metrics"] for r in rows if r["dataset"] == name and r["order"] == d and r["mode"] == "contrast_q25" and r["source"] == "observed")
                mode_equiv.append(dict(
                    dataset=name, order=int(d), n_shared=len(shared),
                    max_abs_z_diff=float(dz), max_abs_lpe_diff=float(dl),
                    phenocol_n_eval=int(scan_p["n_evaluated"]), contrast_n_eval=int(obs_contrast_q25["n_evaluated"]),
                    phenocol_n_sig=int(met_p["n_hgsse_sig_exact"]), contrast_n_sig=int(m_c25["n_hgsse_sig_exact"]),
                    phenocol_recall=met_p["recall"], contrast_recall=m_c25["recall"],
                ))
                log(f"  d={d} phenocol_q25: max|dz|={dz:.2e} max|dlpe|={dl:.2e} sig={met_p['n_hgsse_sig_exact']} vs contrast={m_c25['n_hgsse_sig_exact']} (n_eval {scan_p['n_evaluated']} vs {obs_contrast_q25['n_evaluated']})")
        dmeta["seconds"] = round(time.perf_counter() - td0, 2)

    gates = evaluate_gates(rows, mode_equiv, args.quick)
    total_sec = round(time.perf_counter() - T0, 2)

    out = dict(
        regime="higher_order_controls",
        milestone="M13",
        script="validation/higher_order_controls.py",
        quick=bool(args.quick),
        device=dev_used,
        threads=threads,
        seed=args.seed,
        git_commit=_git_commit(),
        hgsse_version=hgsse.__version__,
        sample_size_convention="For weighted_exp, M_draw = M_observed rows are resampled with replacement; HGSSE counts rows, not unique genotypes.",
        p_value_convention="Exact conditional p (log10_p_exact_bonf <= log10(0.05)) is primary.",
        parametrisation_note="Statistical (+/-1) basis matches HGSSE's log-linear interaction term. CH65 provides only *_3order_biochem.txt, where top order biochem_3 == 8*stat_3 on a complete binary grid.",
        gates=gates,
        datasets=datasets_meta,
        rows=rows,
        secondary_biochem=secondary_biochem,
        mode_equivalence=mode_equiv,
        duplicate_reports=dup_reports,
        shortfalls_recorded=shortfalls,
        seconds=total_sec,
    )
    with open(jpath, "w") as f:
        json.dump(jclean(out), f, indent=1)
    with open(mpath, "w") as f:
        f.write(render_md(jclean(out)))
    log(f"wrote {jpath} and {mpath} in {total_sec} s")
    for gk in ("M13_G1", "M13_G2", "M13_G3", "M13_G4", "M13_G5"):
        log(f"  GATE {gk}: {gates[gk]['passed']}")


# ---------------------------------------------------------------------------
# Markdown renderer (every number read from the JSON object)
# ---------------------------------------------------------------------------
def render_md(out):
    q = out["quick"]
    stem = "higher_order_controls.quick" if q else "higher_order_controls"
    G = out["gates"]
    rows = out["rows"]

    def _get(ds, d, m, src):
        for r in rows:
            if r["dataset"] == ds and r["order"] == d and r["mode"] == m and r["source"] == src:
                return r["metrics"]
        return None

    s = ["# HGSSE M13 — Higher-order (k ≥ 3) positive controls\n"]
    if q:
        s.append("**QUICK RUN** (`--quick`: CH65_MA90 d=3 and CR9114_H1 d=3–4 only).\n")
    s.append(f"Generated by `{out['script']}` (device `{out['device']}`, {out['threads']} threads, "
             f"seed {out['seed']}, commit `{out['git_commit']}`, hgsse `{out['hgsse_version']}`, "
             f"{out['seconds']} s). Every number below is read from `validation/results/{stem}.json`.\n")
    s.append(f"> **Conventions:** {out['p_value_convention']} {out['sample_size_convention']} "
             f"{out['parametrisation_note']}\n")

    # 1. Shortfalls and negative results FIRST
    s.append("## 1. Shortfalls and negative results\n")
    for gk in ("M13_G1", "M13_G2", "M13_G3", "M13_G4", "M13_G5"):
        gv = G[gk]
        if gv["passed"] is False:
            s.append(f"- **Gate {gk} FAILED:** {gv['criterion']}" + (f" (mode pass counts: `{gv.get('mode_pass_counts')}`)." if "mode_pass_counts" in gv else "."))
    if G["M13_G4"]["by_mode"]["contrast_q50"]["ctrl_ord1_fp"] > 0 or G["M13_G4"]["by_mode"]["contrast_q25"]["ctrl_ord1_fp"] > 0:
        bm = G["M13_G4"]["by_mode"]
        s.append(f"- **Thresholding trap confirmed (contrast vs weighting on `ctrl_ord1` and `ctrl_ord12`):** "
                 f"across {G['M13_G4']['n_gated_cells']} gated cells ({bm['contrast_q25']['n_tuples_total']:,} tuples), "
                 f"`ctrl_ord1` exact-Bonf false positives are **{bm['contrast_q50']['ctrl_ord1_fp']:,}** (`contrast_q50`), "
                 f"**{bm['contrast_q25']['ctrl_ord1_fp']:,}** (`contrast_q25`), and "
                 f"**{bm['weighted_exp']['ctrl_ord1_fp']:,}** (`weighted_exp`, {_p_str(bm['weighted_exp']['ctrl_ord1_fp_frac'])}); "
                 f"`ctrl_ord12` false positives are **{bm['contrast_q50']['ctrl_ord12_fp']:,}** / "
                 f"**{bm['contrast_q25']['ctrl_ord12_fp']:,}** / **{bm['weighted_exp']['ctrl_ord12_fp']:,}**.")
    for sf in out["shortfalls_recorded"]:
        s.append(f"- **Skipped / error:** `{sf}`")
    if any(d["name"] == "tRNA_2to10" for d in out["datasets"]):
        s.append("- **tRNA `.RData` truth unreadable:** neither `Rscript` nor `rdata`/`pyreadr` is installed; fitness and order ≤ 4 statistical truth were recomputed from `tRNA_Phylo_varcounts.tab` (1,024-variant biallelic cube).")
    if any(d["family"] in ("splice5", "folA_DHFR") for d in out["datasets"]):
        s.append("- **`splice5` and `folA_DHFR` alphabet collapse:** DNA libraries were collapsed to binary `R/Y` (`C/T/U=1, A/G=0`) to run native binary HGSSE scans and compute exact WH truth on collapsed cell means.")
    s.append("")

    # 2. Pre-registered gate summary
    s.append("## 2. Pre-registered gate verdicts\n")
    s.append("| Gate | Verdict | Detail | Criterion |")
    s.append("|---|---|---|---|")
    for gk in ("M13_G1", "M13_G2", "M13_G3", "M13_G4", "M13_G5"):
        gv = G[gk]
        verd = "SKIP (quick)" if gv["passed"] is None else ("**PASS**" if gv["passed"] else "**FAIL**")
        if "mode_pass_counts" in gv and gv["mode_pass_counts"]:
            det = ", ".join(f"{m}: {c}/{gv['n_landscapes']}" for m, c in gv["mode_pass_counts"].items())
        elif gk == "M13_G4":
            det = f"weighted_exp ord1 FP = {_p_str(gv['by_mode']['weighted_exp']['ctrl_ord1_fp_frac'])}"
        elif gk == "M13_G5":
            det = f"{len(gv['rows'])} checks, max|Δz|={max((r['max_abs_z_diff'] for r in gv['rows']), default=0):.2e}"
        else:
            det = "–"
        s.append(f"| {gk} | {verd} | {det} | {gv['criterion']} |")
    s.append("")

    # 3. Datasets overview
    s.append("## 3. Datasets & truth tables\n")
    s.append("| Dataset | L | M / grid | Complete | Orders | Truth source | Gated | Fit R² (ord1 / ord12 / ord1+GE) |")
    s.append("|---|---:|---|---|---|---:|---|---|")
    for d in out["datasets"]:
        cf = d["control_fit"]
        gstr = ",".join(g for g, flag in (("G1", d["gated_g1"]), ("G2", d["gated_g2"]), ("G3", d["gated_g3"]), ("G5", d["gated_g5"])) if flag) or "info"
        s.append(f"| `{d['name']}` | {d['L']} | {d['M']:,} / {d['n_total']:,} | {d['complete']} | {d['orders']} | `{d['truth_source']}` | {gstr} | {_f(cf['ord1_r2'])} / {_f(cf['ord12_r2'])} / {_f(cf['ord1_ge']['r2'])} |")
    s.append("")

    # 4. Per-dataset recovery tables
    s.append("## 4. Per-dataset recovery with lower-order controls\n")
    hdr = ["Dataset", "d", "Mode", "ρ(|z|,|c|) obs (ord1 / ord12 / ord1+GE / ord123)", "truth sig", "obs sig / TP (prec, rec)", "sign TP", "ord1 / ord12 FP", "AUROC", "cap"]
    s.append("| " + " | ".join(hdr) + " |")
    s.append("|" + "---|" * len(hdr))
    for d in out["datasets"]:
        ds = d["name"]
        for o in d["orders"]:
            for m in ("contrast_q50", "contrast_q25", "weighted_exp"):
                mo = _get(ds, o, m, "observed")
                if mo is None or "error" in mo:
                    err = mo["error"] if mo else "missing"
                    s.append(f"| `{ds}` | {o} | `{m}` | error: {err} | – | – | – | – | – | – |")
                    continue
                c1 = _get(ds, o, m, "ctrl_ord1")
                c12 = _get(ds, o, m, "ctrl_ord12")
                cge = _get(ds, o, m, "ctrl_ord1_ge")
                c123 = _get(ds, o, m, "ctrl_ord123")
                rho_s = f"**{_f(mo['spearman_abs_z_vs_abs_coef'])}** ({_f(c1['spearman_abs_z_vs_abs_coef'])} / {_f(c12['spearman_abs_z_vs_abs_coef'])} / {_f(cge['spearman_abs_z_vs_abs_coef'])}" + (f" / {_f(c123['spearman_abs_z_vs_abs_coef'])})" if c123 else ")")
                sig_s = f"{mo['n_hgsse_sig_exact']:,} / {mo['tp']:,} ({_p_str(mo['precision'])}, {_p_str(mo['recall'])})"
                fp_s = f"{c1['n_hgsse_sig_exact']:,} / {c12['n_hgsse_sig_exact']:,}"
                s.append(f"| `{ds}` | {o} | `{m}` | {rho_s} | {mo['n_truth_sig']:,} | {sig_s} | {_p_str(mo['sign_agree_sig_tp'])} | {fp_s} | {_f(mo['auroc'])} | {mo['n_exact_capped']} |")
    s.append("")

    # 5. Mode (a) vs Mode (b) exact equivalence (M13-G5)
    if out["mode_equivalence"]:
        s.append("## 5. Entry mode (a) `phenocol_q25` vs mode (b) `contrast_q25` (M13-G5)\n")
        s.append("| Dataset | d | shared tuples | max |Δz| | max |Δlog10 p_exact| | n_eval phenocol vs contrast | sig phenocol vs contrast | recall phenocol vs contrast |")
        s.append("|---|---:|---:|---:|---:|---|---|---|")
        for e in out["mode_equivalence"]:
            s.append(f"| `{e['dataset']}` | {e['order']} | {e['n_shared']:,} | {e['max_abs_z_diff']:.2e} | {e['max_abs_lpe_diff']:.2e} | {e['phenocol_n_eval']:,} vs {e['contrast_n_eval']:,} | {e['phenocol_n_sig']:,} vs {e['contrast_n_sig']:,} | {_p_str(e['phenocol_recall'])} vs {_p_str(e['contrast_recall'])} |")
        s.append("")

    # 6. Secondary comparison: statistical (+/-1) vs biochemical (0/1)
    if out["secondary_biochem"]:
        s.append("## 6. Statistical (±1) vs biochemical (0/1) truth (`contrast_q25`)\n")
        s.append("| Dataset | d | stat ρ / prec / rec / sign | biochem ρ / prec / rec / sign |")
        s.append("|---|---:|---|---|")
        for b in out["secondary_biochem"]:
            s.append(f"| `{b['dataset']}` | {b['order']} | {_f(b['stat_rho'])} / {_p_str(b['stat_precision'])} / {_p_str(b['stat_recall'])} / {_p_str(b['stat_sign_tp'])} | {_f(b['bio_rho'])} / {_p_str(b['bio_precision'])} / {_p_str(b['bio_recall'])} / {_p_str(b['bio_sign_tp'])} |")
        s.append("")

    # 7. Notes per dataset
    s.append("## 7. Dataset notes & duplicate diagnostics\n")
    for d in out["datasets"]:
        s.append(f"- **`{d['name']}` ({d['seconds']} s):** {d['note']}")
    if out["duplicate_reports"]:
        s.append("")
        s.append("`weighted_exp` duplicate-row reports (M_draw = M_observed; HGSSE counts rows):")
        for dr in out["duplicate_reports"][:10]:
            s.append(f"- `{dr['dataset']}` d={dr['order']}: M_draw={dr['m_draw']:,}, dup_frac={_f(dr.get('duplicate_fraction'))}, max_copies={dr.get('max_copies')}")
        if len(out["duplicate_reports"]) > 10:
            s.append(f"- (+{len(out['duplicate_reports']) - 10} more in JSON)")
    s.append("")
    return "\n".join(s)


if __name__ == "__main__":
    main()
