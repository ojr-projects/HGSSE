#!/usr/bin/env python
"""New-regime validation of HGSSE (M7.8 item 4): GB1 four-site combinatorial library (Wu et al. 2016).

First positive control for alphabet="protein" with onehot (and binary reductions) at k = 2, 3, 4
across the four epistatic positions (39, 40, 41, 54; WT = VDGV).

Run from the repository root:

    .venv/bin/python validation/gb1.py --device cpu           # -> results/gb1.{json,md}
    .venv/bin/python validation/gb1.py --device cpu --quick   # -> results/gb1.quick.*

Data (read-only): /home/oliver/data/hgsse_val_extras/GB1_Wu2016.tsv
  * 149,361 of 20^4 = 160,000 variants (10,639 missing).
  * Columns: Variants (4-letter AA string), HD (Hamming distance from VDGV),
    Count input, Count selected, Fitness (0 to 8.762; VDGV = 1.0).

Analyses:
  1. Complete library (160,000) exact null vs incomplete observed library (149,361).
  2. Read-count-weighted resampling: Count input (null) vs Count selected, plus
     Count input * global-epistasis predicted fitness; measures library bias in Count input.
  3. Phenotype threshold selections (top 10%, top 5%, Fitness >= 0.5, >= 1.0, >= 2.0) and
     fitness-weighted resampling, compared against:
       * Additive control (site-independent OLS on log10(Fitness + 1e-3), noiseless and noisy);
       * Global-epistasis control (monotone nonlinearity g(phi) of an additive latent trait phi
         jointly fitted to Fitness, evaluated via threshold+noise and fitness-weighted resampling).
  4. k = 2, 3, 4 with protein onehot (c = 20; 2,400 / 32,000 / 160,000 candidates) and binary
     reductions (major_minor, hydrophobic vs other).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time

import numpy as np
from scipy import optimize, stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))

import hgsse  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402
from hgsse import samples as hs  # noqa: E402
from hgsse._native import core  # noqa: E402

GB1_TSV = "/home/oliver/data/hgsse_val_extras/GB1_Wu2016.tsv"
RESULTS_DIR = os.path.join(HERE, "results")
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {ch: i for i, ch in enumerate(AA20)}
HYDROPHOBIC = set("AVILMFWY")
GB1_POS = (39, 40, 41, 54)
ALPHAS = (0.05, 0.01, 0.001)
AK = ("5pct", "1pct", "0.1pct")
LOG05 = math.log10(0.05)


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
    return None if x is None or not np.isfinite(x) else float(x)


def load_gb1():
    """Load GB1_Wu2016.tsv and assert registry §5.2 counts."""
    vars_list, hd, ci, cs, fit = [], [], [], [], []
    with open(GB1_TSV) as f:
        head = f.readline().rstrip("\r\n").split("\t")
        assert head == ["Variants", "HD", "Count input", "Count selected", "Fitness"], head
        for line in f:
            v = line.rstrip("\r\n").split("\t")
            vars_list.append(v[0])
            hd.append(int(v[1]))
            ci.append(int(v[2]))
            cs.append(int(v[3]))
            fit.append(float(v[4]))

    n = len(vars_list)
    hd = np.asarray(hd, np.int32)
    ci = np.asarray(ci, np.int64)
    cs = np.asarray(cs, np.int64)
    fit = np.asarray(fit, np.float64)

    # Exact parsing assertions
    assert n == 149361, n
    wt_idx = vars_list.index("VDGV")
    assert hd[wt_idx] == 0
    assert ci[wt_idx] == 92735 and cs[wt_idx] == 338346 and abs(fit[wt_idx] - 1.0) < 1e-12
    assert int(ci.sum()) == 86959454
    assert int(cs.sum()) == 45512983
    assert int((fit == 0.0).sum()) == 29477

    # Integer code matrix (n, 4) into AA20
    X_code = np.empty((n, 4), dtype=np.uint8)
    for i, s in enumerate(vars_list):
        X_code[i, 0] = AA_IDX[s[0]]
        X_code[i, 1] = AA_IDX[s[1]]
        X_code[i, 2] = AA_IDX[s[2]]
        X_code[i, 3] = AA_IDX[s[3]]

    X_char = np.frombuffer("".join(vars_list).encode(), dtype="S1").reshape(n, 4)

    summary = dict(
        n_observed=n,
        n_total_space=20 ** 4,
        n_missing=20 ** 4 - n,
        frac_missing=(20 ** 4 - n) / (20 ** 4),
        wt="VDGV",
        wt_count_input=int(ci[wt_idx]),
        wt_count_selected=int(cs[wt_idx]),
        wt_fitness=float(fit[wt_idx]),
        sum_count_input=int(ci.sum()),
        sum_count_selected=int(cs.sum()),
        n_zero_fitness=int((fit == 0.0).sum()),
        n_zero_selected=int((cs == 0).sum()),
        fitness_quantiles=[float(x) for x in np.quantile(fit, [0, 0.5, 0.9, 0.95, 0.99, 1.0])],
        hd_counts={int(k): int(v) for k, v in zip(*np.unique(hd, return_counts=True))},
    )
    return dict(vars=vars_list, X_code=X_code, X_char=X_char, hd=hd, ci=ci, cs=cs,
                fit=fit, summary=summary)


def make_full_library():
    """All 20^4 = 160,000 four-site amino acid combinations."""
    grid = np.array(list(itertools.product(range(20), repeat=4)), dtype=np.uint8)
    return grid


def _cholesky_solve_spd(M, b):
    """Fixed-order Cholesky solve for small SPD systems without calling BLAS/LAPACK."""
    p = M.shape[0]
    L = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        for j in range(i):
            L[i, j] = (M[i, j] - float(np.sum(L[i, :j] * L[j, :j]))) / L[j, j]
        L[i, i] = math.sqrt(M[i, i] - float(np.sum(L[i, :i] * L[i, :i])))
    y = np.zeros(p, dtype=np.float64)
    for i in range(p):
        y[i] = (b[i] - float(np.sum(L[i, :i] * y[:i]))) / L[i, i]
    x = np.zeros(p, dtype=np.float64)
    for i in range(p - 1, -1, -1):
        x[i] = (y[i] - float(np.sum(L[i + 1:, i] * x[i + 1:]))) / L[i, i]
    return x


def fit_additive_and_global_epistasis(X_code, fit):
    """Fit (1) additive OLS on log10(Fitness + 1e-3) and (2) monotone global epistasis g(phi)
    on linear Fitness using softplus + logistic basis with strictly positive slopes.

    Normal equations are built from exact integer one-hot counts and solved with a fixed-order
    Cholesky routine so results are independent of BLAS thread count and scheduling."""
    n = X_code.shape[0]
    cols = [X_code[:, j].astype(np.int64, copy=False) for j in range(4)]
    c0, c1, c2, c3 = cols

    # Exact integer A^T A for the 4 x 20 one-hot design (no BLAS calls)
    AtA_int = np.zeros((80, 80), dtype=np.int64)
    for j in range(4):
        AtA_int[j * 20:(j + 1) * 20, j * 20:(j + 1) * 20] = np.diag(np.bincount(cols[j], minlength=20))
        for k in range(j + 1, 4):
            blk = np.bincount(cols[j] * 20 + cols[k], minlength=400).reshape(20, 20)
            AtA_int[j * 20:(j + 1) * 20, k * 20:(k + 1) * 20] = blk
            AtA_int[k * 20:(k + 1) * 20, j * 20:(j + 1) * 20] = blk.T

    # 1. Additive OLS on log10(Fitness + 1e-3) with tiny ridge for gauge fixing
    y_log = np.log10(fit + 1e-3)
    AtA = AtA_int.astype(np.float64) + 1e-6 * np.eye(80)
    # Center y_log so intercept is explicit
    y_mean = float(y_log.mean())
    y_log_c = y_log - y_mean
    rhs_log = np.concatenate([np.bincount(cols[j], weights=y_log_c, minlength=20) for j in range(4)])
    beta_log = _cholesky_solve_spd(AtA, rhs_log)
    B_log = beta_log.reshape(4, 20)
    phi_add = y_mean + B_log[0, c0] + B_log[1, c1] + B_log[2, c2] + B_log[3, c3]
    resid_log = y_log - phi_add
    r2_add_log = float(1.0 - np.var(resid_log) / np.var(y_log))
    sd_add_log = float(np.std(resid_log))
    # Also linear R^2 of 10^phi_add - 1e-3 (or linear OLS directly on Fitness)
    fit_mean = float(fit.mean())
    fit_c = fit - fit_mean
    rhs_lin = np.concatenate([np.bincount(cols[j], weights=fit_c, minlength=20) for j in range(4)])
    beta_lin = _cholesky_solve_spd(AtA, rhs_lin)
    B_lin = beta_lin.reshape(4, 20)
    yhat_lin = fit_mean + B_lin[0, c0] + B_lin[1, c1] + B_lin[2, c2] + B_lin[3, c3]
    r2_add_lin = float(1.0 - np.var(fit - yhat_lin) / np.var(fit))

    # 2. Global epistasis: g(phi) = exp(w0) * softplus(phi) + exp(w1) * sigmoid(phi)
    # Strictly increasing in phi = sum_j W[j, a_j]
    W0 = beta_log.reshape(4, 20).copy()
    W0 -= W0.mean(axis=1, keepdims=True)
    # Scale initial phi
    p0 = np.array([math.log(1.0), math.log(0.5), 0.0])  # log_c_softplus, log_c_sig, shift
    theta0 = np.concatenate([p0, W0.ravel()])

    def loss_and_grad(th):
        a_sp = math.exp(np.clip(th[0], -10.0, 6.0))
        a_sg = math.exp(np.clip(th[1], -10.0, 6.0))
        b0 = th[2]
        W = th[3:].reshape(4, 20)
        phi = b0 + W[0, c0] + W[1, c1] + W[2, c2] + W[3, c3]
        # stable softplus & sigmoid
        sp = np.where(phi > 20.0, phi, np.log1p(np.exp(np.clip(phi, -40.0, 20.0))))
        sig = 1.0 / (1.0 + np.exp(-np.clip(phi, -40.0, 40.0)))
        pred = a_sp * sp + a_sg * sig
        err = pred - fit
        loss = 0.5 * float(np.mean(err * err)) + 1e-6 * float(np.sum(W * W))
        dpred_dphi = a_sp * sig + a_sg * sig * (1.0 - sig)
        dloss_dpred = err / n
        dloss_dphi = dloss_dpred * dpred_dphi
        g0 = float(np.sum(dloss_dpred * sp)) * a_sp
        g1 = float(np.sum(dloss_dpred * sig)) * a_sg
        g2 = float(np.sum(dloss_dphi))
        gW = np.zeros((4, 20), dtype=np.float64)
        gW[0] = np.bincount(c0, weights=dloss_dphi, minlength=20)
        gW[1] = np.bincount(c1, weights=dloss_dphi, minlength=20)
        gW[2] = np.bincount(c2, weights=dloss_dphi, minlength=20)
        gW[3] = np.bincount(c3, weights=dloss_dphi, minlength=20)
        gW += 2e-6 * W
        return loss, np.concatenate([[g0, g1, g2], gW.ravel()])

    res_opt = optimize.minimize(loss_and_grad, theta0, jac=True, method="L-BFGS-B",
                                options=dict(maxiter=200, ftol=1e-10))
    th = res_opt.x
    a_sp = math.exp(np.clip(th[0], -10.0, 6.0))
    a_sg = math.exp(np.clip(th[1], -10.0, 6.0))
    b0 = th[2]
    W = th[3:].reshape(4, 20)
    phi_ge = b0 + W[0, c0] + W[1, c1] + W[2, c2] + W[3, c3]
    sp = np.where(phi_ge > 20.0, phi_ge, np.log1p(np.exp(np.clip(phi_ge, -40.0, 20.0))))
    sig = 1.0 / (1.0 + np.exp(-np.clip(phi_ge, -40.0, 40.0)))
    yhat_ge = a_sp * sp + a_sg * sig
    resid_ge = fit - yhat_ge
    r2_ge_lin = float(1.0 - np.var(resid_ge) / np.var(fit))
    sd_ge_lin = float(np.std(resid_ge))
    r2_ge_log = float(1.0 - np.var(np.log10(yhat_ge + 1e-3) - y_log) / np.var(y_log))

    model_info = dict(
        additive_log_r2=r2_add_log,
        additive_log_resid_sd=sd_add_log,
        additive_linear_r2=r2_add_lin,
        global_epistasis_linear_r2=r2_ge_lin,
        global_epistasis_linear_resid_sd=sd_ge_lin,
        global_epistasis_log_r2=r2_ge_log,
        ge_opt_converged=bool(res_opt.success),
        ge_params=dict(a_softplus=a_sp, a_sigmoid=a_sg, intercept=float(b0)),
    )
    return dict(phi_add=phi_add, sd_add_log=sd_add_log, yhat_ge=yhat_ge,
                sd_ge_lin=sd_ge_lin, phi_ge=phi_ge, info=model_info)


def format_channel_label(pos_idx, label):
    """Map site 0..3 -> GB1 residue number 39, 40, 41, 54."""
    p = GB1_POS[int(pos_idx)]
    sym = label.split(":", 1)[1] if ":" in str(label) else str(label)
    return f"{p}:{sym}"


def scan_gb1(X_in, dataset_name, subset_name, k, reduction, *, alphabet="protein",
             classes=None, device="cpu", threads=8, return_all=False, n_top=15):
    t0 = time.time()
    kw_ds = dict(classes=classes) if classes is not None else {}
    ds = hgsse.Dataset.from_numpy(X_in, alphabet=alphabet, reduction=reduction,
                                  min_maf=0.0, compact=False, **kw_ds)
    topo = hgsse.Topology.window(k, ds.L - 1)
    n_cand = int(topo.count(ds.L, ds.c))
    # All candidate counts are <= 160,000, so top_k=20000 with max_log10_p_bonf=LOG05
    # keeps Bonferroni hits accurately, and we annotate all candidates for exact metrics.
    res = hgsse.scan(ds, topo, metric="g2", top_k=20000, histogram=True,
                     max_log10_p_bonf=LOG05, exact_p=True, n_threads=threads, device=device)
    hits = res.hits
    n_eval = int(res.n_evaluated)
    n_unid = int(res.n_unidentifiable)
    n_test = int(res.n_testable)

    # Enumerate all evaluated candidates (max 160,000) for exact rejection rates and control comparison
    _, loci_all, cols_all = topo.enumerate(ds.L, ds.c)
    ok = np.asarray(ds.col_valid, bool)[cols_all].all(axis=1)
    cols_valid = np.ascontiguousarray(cols_all[ok])
    an = core().annotate_columns(ds.bits, cols_valid, False, threads)
    g2_all = np.asarray(an["g2"], float)
    z_all = np.asarray(an["z"], float)
    lp_all = np.asarray(an["log10_p"], float)
    unid_all = np.asarray(an["unidentifiable"], bool)
    ident = ~unid_all

    # Exact p on up to 5000 sampled candidates (all if <= 5000)
    rng = np.random.default_rng(20261217 + k)
    if cols_valid.shape[0] <= 5000:
        an_ex = core().annotate_columns(ds.bits, cols_valid, True, threads)
        lpe_s = np.asarray(an_ex["log10_p_exact"], float)
        ke_s = ident
    else:
        idx_s = rng.choice(cols_valid.shape[0], size=5000, replace=False)
        an_ex = core().annotate_columns(ds.bits, np.ascontiguousarray(cols_valid[idx_s]), True, threads)
        lpe_s = np.asarray(an_ex["log10_p_exact"], float)
        ke_s = ~np.asarray(an_ex["unidentifiable"], bool)

    rec = dict(
        regime="gb1",
        dataset=dataset_name,
        subset=subset_name,
        M=int(ds.M),
        L=int(ds.L),
        c=int(ds.c),
        n_valid_cols=int(ds.n_valid_cols),
        reduction=ds.reduction,
        missing=ds.missing,
        topology=f"window(k={k},W=3)",
        k=k,
        n_evaluated=n_eval,
        n_testable=n_test,
        n_unidentifiable=n_unid,
        frac_unidentifiable=(n_unid / n_eval) if n_eval else None,
        lambda_gc=_fl(res.lambda_gc),
        lambda_gc_censored=bool(res.lambda_gc_censored),
        lambda_q95=_fl(res.lambda_q95),
        lambda_q95_censored=bool(res.lambda_q95_censored),
        max_g2=float(np.max(g2_all)) if g2_all.size else 0.0,
        bonferroni_truncated=bool(res.truncated),
        n_retained=len(hits),
    )

    if ident.any():
        g = g2_all[ident]
        rec["lambda_gc_exact"] = float(np.median(g) / cal.CHI2_1_MEDIAN)
        rec["lambda_q95_exact"] = float(np.quantile(g, 0.95) / stats.chi2.ppf(0.95, 1))
        for al, key in zip(ALPHAS, AK):
            la = math.log10(al)
            rec[f"rej_asym_{key}"] = float(np.mean(lp_all[ident] <= la))
            rec[f"rej_exact_{key}"] = float(np.mean(lpe_s[ke_s] <= la)) if ke_s.any() else None
    else:
        for key in AK:
            rec[f"rej_asym_{key}"] = None
            rec[f"rej_exact_{key}"] = None

    if len(hits):
        sa = np.asarray(hits["log10_p_bonf"]) <= LOG05
        se = np.asarray(hits["log10_p_exact_bonf"]) <= LOG05
        st = np.asarray(hits["log10_p_exact_testable_bonf"]) <= LOG05
        rec["n_bonferroni_asym"] = int(sa.sum())
        rec["n_bonferroni_exact"] = int(se.sum())
        rec["n_bonferroni_exact_testable"] = int(st.sum())
        # For L=4, clump distance=0 groups channels on the same site-tuple (so index hits = distinct site-tuples)
        rec["n_bonferroni_index"] = int(hits.clump(0, mask=sa).n_index) if sa.any() else 0
        rec["n_bonferroni_exact_index"] = int(hits.clump(0, mask=se).n_index) if se.any() else 0
    else:
        rec.update(n_bonferroni_asym=0, n_bonferroni_exact=0, n_bonferroni_exact_testable=0,
                   n_bonferroni_index=0, n_bonferroni_exact_index=0)

    # Top residue combinations (mapped to GB1 positions 39, 40, 41, 54)
    top = []
    for i in range(min(n_top, len(hits))):
        pos_list = [GB1_POS[int(p)] for p in hits.orig_pos[i]]
        combo = "+".join(format_channel_label(hits.orig_pos[i][j], hits.label[i][j])
                         for j in range(k))
        top.append(dict(
            combo=combo,
            gb1_positions=pos_list,
            g2=float(hits.g2[i]),
            z=float(hits.z[i]),
            delta=float(hits.delta[i]),
            log10_p_bonf=float(hits.log10_p_bonf[i]),
            log10_p_exact_bonf=float(hits.log10_p_exact_bonf[i]),
        ))
    rec["top_hits"] = top

    # Per-site-tuple summary (how strongly each subset of {39, 40, 41, 54} contributes)
    if reduction == "onehot":
        loci_valid = loci_all[ok]
        site_tup_summary = []
        for tup in itertools.combinations(range(4), k):
            m = np.all(loci_valid == np.array(tup), axis=1)
            if m.any():
                mi = m & ident
                site_tup_summary.append(dict(
                    gb1_positions=[GB1_POS[j] for j in tup],
                    n_candidates=int(m.sum()),
                    n_identifiable=int(mi.sum()),
                    max_g2=float(g2_all[m].max()),
                    mean_g2=float(g2_all[mi].mean()) if mi.any() else None,
                    n_bonf_asym=int(np.sum((lp_all[m] + math.log10(max(n_eval, 1))) <= LOG05)),
                ))
        site_tup_summary.sort(key=lambda x: -x["max_g2"])
        rec["site_tuple_summary"] = site_tup_summary

    rec["seconds"] = round(time.time() - t0, 2)
    payload = None
    if return_all:
        payload = dict(cols=cols_valid, g2=g2_all, z=z_all, lp=lp_all, ident=ident, n_eval=n_eval)
    return rec, payload


def compare_to_control(obs_pay, ctrl_pay, top_n=20):
    """Compare observed vs control G²/z/Bonferroni across identical (loci, channel) tuples."""
    if obs_pay is None or ctrl_pay is None:
        return None
    # Build lookup if candidate spaces differ (e.g. if min_maf filtered cols, though here min_maf=0)
    if obs_pay["cols"].shape == ctrl_pay["cols"].shape and np.array_equal(obs_pay["cols"], ctrl_pay["cols"]):
        g_o, z_o, id_o, lp_o = obs_pay["g2"], obs_pay["z"], obs_pay["ident"], obs_pay["lp"]
        g_c, z_c, id_c, lp_c = ctrl_pay["g2"], ctrl_pay["z"], ctrl_pay["ident"], ctrl_pay["lp"]
        n_o, n_c = max(obs_pay["n_eval"], 1), max(ctrl_pay["n_eval"], 1)
    else:
        map_c = {tuple(r.tolist()): i for i, r in enumerate(ctrl_pay["cols"])}
        idx_o, idx_c = [], []
        for i, r in enumerate(obs_pay["cols"]):
            j = map_c.get(tuple(r.tolist()))
            if j is not None:
                idx_o.append(i)
                idx_c.append(j)
        if not idx_o:
            return None
        idx_o = np.array(idx_o, np.int64)
        idx_c = np.array(idx_c, np.int64)
        g_o, z_o, id_o, lp_o = obs_pay["g2"][idx_o], obs_pay["z"][idx_o], obs_pay["ident"][idx_o], obs_pay["lp"][idx_o]
        g_c, z_c, id_c, lp_c = ctrl_pay["g2"][idx_c], ctrl_pay["z"][idx_c], ctrl_pay["ident"][idx_c], ctrl_pay["lp"][idx_c]
        n_o, n_c = max(obs_pay["n_eval"], 1), max(ctrl_pay["n_eval"], 1)

    both = id_o & id_c
    if not both.any():
        return dict(n_shared_ident=0)
    rho_g2 = float(stats.spearmanr(g_o[both], g_c[both]).statistic)
    rho_z = float(stats.spearmanr(z_o[both], z_c[both]).statistic)
    bonf_o = id_o & ((lp_o + math.log10(n_o)) <= LOG05)
    bonf_c = id_c & ((lp_c + math.log10(n_c)) <= LOG05)
    n_bo = int(bonf_o.sum())
    n_bc = int(bonf_c.sum())
    n_b_shared = int((bonf_o & bonf_c).sum())
    same_sign_bonf = int((bonf_o & bonf_c & (np.sign(z_o) == np.sign(z_c))).sum())

    top_o = set(np.argsort(-g_o, kind="stable")[:top_n].tolist())
    top_c = set(np.argsort(-g_c, kind="stable")[:top_n].tolist())
    return dict(
        n_shared_ident=int(both.sum()),
        spearman_g2=rho_g2 if math.isfinite(rho_g2) else None,
        spearman_z=rho_z if math.isfinite(rho_z) else None,
        n_bonf_obs=n_bo,
        n_bonf_ctrl=n_bc,
        n_bonf_overlap=n_b_shared,
        n_bonf_overlap_same_sign=same_sign_bonf,
        frac_obs_bonf_reproduced=(n_b_shared / n_bo) if n_bo else None,
        top20_overlap=int(len(top_o & top_c)),
        ctrl_max_g2_over_obs_max_g2=float(g_c.max() / g_o.max()) if g_o.max() > 0 else None,
    )


def select_top(scores, n_keep, rng):
    key = scores + 1e-12 * rng.random(scores.size)
    return np.sort(np.argsort(-key, kind="stable")[:n_keep])


def resample_indices(weights, m_draw, rng):
    w = np.maximum(np.asarray(weights, np.float64), 0.0)
    p = w / w.sum()
    return rng.choice(w.size, size=m_draw, replace=True, p=p)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--md-only", action="store_true")
    args = ap.parse_args()
    if args.threads > 12:
        args.threads = 12
    dev_used = "cpu" if args.device == "auto" else args.device

    stem = "gb1.quick" if args.quick else "gb1"
    if args.md_only:
        with open(os.path.join(RESULTS_DIR, stem + ".json")) as f:
            out = json.load(f)
        with open(os.path.join(RESULTS_DIR, stem + ".md"), "w") as f:
            f.write(render_md(out))
        print(f"re-rendered {stem}.md")
        return

    T0 = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731
    D = load_gb1()
    log(f"Loaded GB1: {D['summary']}")

    log("Fitting additive and global-epistasis controls...")
    models = fit_additive_and_global_epistasis(D["X_code"], D["fit"])
    log(f"  model fits: {models['info']}")

    records = []
    comparisons = []
    resample_stats = {}

    def add(rec):
        records.append(rec)
        log(f"  {rec['subset']} {rec['reduction']} k={rec['k']}: M={rec['M']:,} n_eval={rec['n_evaluated']:,} "
            f"test={1 - (rec['frac_unidentifiable'] or 0):.2f} lq95={rec['lambda_q95']} "
            f"maxG2={rec['max_g2']:.1f} bonf={rec['n_bonferroni_asym']}/{rec['n_bonferroni_exact']} ({rec['seconds']}s)")

    ks = (2, 3, 4)

    # 1. Complete 20^4 library exact null & observed 149,361 library
    X_full = make_full_library()
    for sname, Xmat in (("complete_20_4_null", X_full), ("observed_incomplete_149361", D["X_code"])):
        for k in ks:
            rec, _ = scan_gb1(Xmat, "GB1", sname, k, "onehot", device=dev_used, threads=args.threads)
            add(rec)
        if not args.quick:
            for k in ks:
                rec, _ = scan_gb1(Xmat, "GB1", sname, k, "major_minor", device=dev_used, threads=args.threads)
                add(rec)

    # 2. Read-count-weighted resampling: Count input vs Count selected vs Count input * g_ge
    m_draw = 20000 if args.quick else 50000
    rng_res = np.random.default_rng(args.seed + 101)
    idx_ci = resample_indices(D["ci"], m_draw, rng_res)
    idx_cs = resample_indices(D["cs"], m_draw, rng_res)
    idx_ci_ge = resample_indices(D["ci"] * np.maximum(models["yhat_ge"], 0.0), m_draw, rng_res)
    idx_fit = resample_indices(D["fit"], m_draw, rng_res)
    idx_ge_fit = resample_indices(np.maximum(models["yhat_ge"], 0.0), m_draw, rng_res)
    idx_add_exp = resample_indices(np.exp(models["phi_add"] * math.log(10.0)), m_draw, rng_res)

    resample_arms = [
        ("resample_count_input", idx_ci),
        ("resample_count_selected", idx_cs),
        ("resample_count_input_x_global_epistasis", idx_ci_ge),
        ("resample_fitness_weighted", idx_fit),
        ("resample_global_epistasis_weighted", idx_ge_fit),
        ("resample_additive_exp_weighted", idx_add_exp),
    ]
    if args.quick:
        resample_arms = resample_arms[:4] + resample_arms[4:5]

    for sname, idx in resample_arms:
        dup = hs.collapse_duplicates(D["X_code"][idx]).summary()
        resample_stats[sname] = dict(m_draw=m_draw, n_unique=dup["n_unique"],
                                     duplicate_fraction=dup["duplicate_fraction"],
                                     max_copies=dup["max_count"])

    res_pay = {}
    for sname, idx in resample_arms:
        Xsub = D["X_code"][idx]
        for k in ks:
            rec, pay = scan_gb1(Xsub, "GB1", sname, k, "onehot", device=dev_used,
                                threads=args.threads, return_all=True)
            add(rec)
            res_pay[(sname, k)] = pay
        if not args.quick and sname in ("resample_count_input", "resample_count_selected"):
            for k in ks:
                rec, _ = scan_gb1(Xsub, "GB1", sname, k, "major_minor", device=dev_used, threads=args.threads)
                add(rec)

    for k in ks:
        if ("resample_count_selected", k) in res_pay and ("resample_count_input_x_global_epistasis", k) in res_pay:
            comparisons.append(dict(
                group="count_selected_vs_input_x_global_epistasis", k=k,
                **compare_to_control(res_pay[("resample_count_selected", k)],
                                     res_pay[("resample_count_input_x_global_epistasis", k)])
            ))
        if ("resample_fitness_weighted", k) in res_pay and ("resample_global_epistasis_weighted", k) in res_pay:
            comparisons.append(dict(
                group="fitness_weighted_vs_global_epistasis_weighted", k=k,
                **compare_to_control(res_pay[("resample_fitness_weighted", k)],
                                     res_pay[("resample_global_epistasis_weighted", k)])
            ))
        if ("resample_fitness_weighted", k) in res_pay and ("resample_additive_exp_weighted", k) in res_pay:
            comparisons.append(dict(
                group="fitness_weighted_vs_additive_exp_weighted", k=k,
                **compare_to_control(res_pay[("resample_fitness_weighted", k)],
                                     res_pay[("resample_additive_exp_weighted", k)])
            ))

    # 3. Phenotype threshold selections vs additive & global-epistasis controls
    if args.quick:
        sels = [
            ("top5pct", int(round(0.05 * D["fit"].size))),
            ("fit_ge_1.0", int(np.sum(D["fit"] >= 1.0))),
        ]
    else:
        sels = [
            ("top10pct", int(round(0.10 * D["fit"].size))),
            ("top5pct", int(round(0.05 * D["fit"].size))),
            ("fit_ge_0.5", int(np.sum(D["fit"] >= 0.5))),
            ("fit_ge_1.0", int(np.sum(D["fit"] >= 1.0))),
            ("fit_ge_2.0", int(np.sum(D["fit"] >= 2.0))),
        ]

    rng_s = np.random.default_rng(args.seed + 202)
    y_add_noisy = models["phi_add"] + rng_s.normal(0.0, models["sd_add_log"], size=D["fit"].size)
    y_ge_noisy = np.maximum(0.0, models["yhat_ge"] + rng_s.normal(0.0, models["sd_ge_lin"], size=D["fit"].size))

    for sel_name, n_keep in sels:
        idx_obs = select_top(D["fit"], n_keep, rng_s)
        idx_add_nl = select_top(models["phi_add"], n_keep, rng_s)
        idx_add_ny = select_top(y_add_noisy, n_keep, rng_s)
        idx_ge_ny = select_top(y_ge_noisy, n_keep, rng_s)

        arms = [
            (f"obs:{sel_name}", idx_obs),
            (f"additive_noiseless:{sel_name}", idx_add_nl),
            (f"additive_noisy:{sel_name}", idx_add_ny),
            (f"global_epistasis_noisy:{sel_name}", idx_ge_ny),
        ]
        if args.quick:
            arms = [
                (f"obs:{sel_name}", idx_obs),
                (f"additive_noisy:{sel_name}", idx_add_ny),
                (f"global_epistasis_noisy:{sel_name}", idx_ge_ny),
            ]

        sel_pay = {}
        for aname, idx in arms:
            Xsub = D["X_code"][idx]
            for k in ks:
                rec, pay = scan_gb1(Xsub, "GB1", aname, k, "onehot", device=dev_used,
                                    threads=args.threads, return_all=True)
                add(rec)
                sel_pay[(aname, k)] = pay

        # Binary reductions on observed selection (major_minor and hydrophobic physicochemical)
        Xobs_char = D["X_char"][idx_obs]
        Xobs_code = D["X_code"][idx_obs]
        for k in ks:
            rec_mm, _ = scan_gb1(Xobs_code, "GB1", f"obs:{sel_name}", k, "major_minor",
                                 device=dev_used, threads=args.threads)
            add(rec_mm)
            rec_ph, _ = scan_gb1(Xobs_char, "GB1", f"obs:{sel_name}", k, "physicochemical",
                                 classes=HYDROPHOBIC, device=dev_used, threads=args.threads)
            add(rec_ph)

        for k in ks:
            op = sel_pay[(f"obs:{sel_name}", k)]
            for cname, tag in (("additive_noiseless", "obs_vs_additive_noiseless"),
                               ("additive_noisy", "obs_vs_additive_noisy"),
                               ("global_epistasis_noisy", "obs_vs_global_epistasis_noisy")):
                cp = sel_pay.get((f"{cname}:{sel_name}", k))
                if cp is not None:
                    comparisons.append(dict(group=f"{sel_name}:{tag}", k=k, **compare_to_control(op, cp)))

    out = dict(
        regime="gb1",
        script="validation/gb1.py",
        quick=args.quick,
        device=dev_used,
        device_requested=args.device,
        threads=args.threads,
        seed=args.seed,
        dataset=D["summary"],
        models=models["info"],
        resample_stats=resample_stats,
        records=records,
        comparisons=comparisons,
        hgsse_version=hgsse.__version__,
        seconds=round(time.time() - T0, 1),
    )
    os.makedirs(RESULTS_DIR, exist_ok=True)
    jpath = os.path.join(RESULTS_DIR, stem + ".json")
    mpath = os.path.join(RESULTS_DIR, stem + ".md")
    with open(jpath, "w") as f:
        json.dump(jclean(out), f, indent=1)
    with open(mpath, "w") as f:
        f.write(render_md(jclean(out)))
    log(f"wrote {jpath} and {mpath} in {out['seconds']} s")


def _f(x, nd=3):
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
        if abs(x) >= 1000:
            return f"{x:,.0f}"
        if abs(x) >= 10:
            return f"{x:.1f}"
        if abs(x) < 0.01:
            return f"{x:.2e}"
        return f"{x:.{nd}g}"
    return str(x)


def render_md(out):
    q = out["quick"]
    stem = "gb1.quick" if q else "gb1"
    d = out["dataset"]
    m = out["models"]
    s = ["# HGSSE real-data validation — regime 5.2: GB1 four-site library (Wu et al. 2016)\n"]
    if q:
        s.append("**QUICK RUN** (`--quick`). Subset of thresholds; see full run for all combinations.\n")
    s.append(f"Generated by `{out['script']}` (device `{out['device']}`, {out['threads']} threads, "
             f"seed {out['seed']}, {out['seconds']} s). Every number below is read from "
             f"`validation/results/{stem}.json`.\n")

    s.append("## 1. Data, parsing checks, and phenotype controls\n")
    s.append(f"- **Library:** {d['n_observed']:,} of {d['n_total_space']:,} ($20^4$) variants across GB1 positions "
             f"39, 40, 41, and 54 ({d['n_missing']:,} missing, {d['frac_missing']:.2%}). "
             f"Wild type `{d['wt']}` (HD = 0): `Count input` = {d['wt_count_input']:,}, "
             f"`Count selected` = {d['wt_count_selected']:,}, `Fitness` = {d['wt_fitness']}. "
             f"Totals: `sum(Count input)` = {d['sum_count_input']:,}, "
             f"`sum(Count selected)` = {d['sum_count_selected']:,}, zero-fitness variants = {d['n_zero_fitness']:,}.\n")
    s.append(f"- **Additive model:** site-independent one-hot OLS on $\\log_{{10}}(\\text{{Fitness}} + 10^{{-3}})$ "
             f"gives $R^2_{{\\log}} = {m['additive_log_r2']:.3f}$ (residual SD {m['additive_log_resid_sd']:.3f}) "
             f"and linear OLS on `Fitness` gives $R^2_{{\\text{{lin}}}} = {m['additive_linear_r2']:.3f}$.\n")
    s.append(f"- **Global-epistasis control:** monotone nonlinearity $g(\\phi) = a_{{\\text{{sp}}}}\\text{{softplus}}(\\phi) + "
             f"a_{{\\text{{sig}}}}\\sigma(\\phi)$ over an additive latent trait $\\phi$ fitted to `Fitness` "
             f"improves linear $R^2$ to {m['global_epistasis_linear_r2']:.3f} (residual SD {m['global_epistasis_linear_resid_sd']:.3f}; "
             f"$R^2_{{\\log}} = {m['global_epistasis_log_r2']:.3f}$). Note that noiseless top-$q$ thresholding is invariant "
             f"to any strictly monotone $g(\\phi)$, so global epistasis differs from additive selection through "
             f"noise around the flat zero-fitness plateau and through fitness-weighted resampling.\n")

    s.append("## 2. Complete vs incomplete library, and read-count resampling (`Count input` vs `Count selected`)\n")
    if out.get("resample_stats"):
        s.append("Resampling statistics (`M_draw` draws with replacement): " + "; ".join(
            f"`{k}`: {v['n_unique']:,} unique (dup frac {v['duplicate_fraction']:.3f}, max copies {v['max_copies']:,})"
            for k, v in out["resample_stats"].items()
        ) + ".\n")

    hdr = ["subset", "red.", "k", "M", "n_eval", "testable", "λgc", "λq95", "max G²", "rej 5% asym/exact", "Bonf asym/exact (idx)"]
    s.append("| " + " | ".join(hdr) + " |")
    s.append("|" + "---|" * len(hdr))
    for r in out["records"]:
        if r["subset"].startswith(("complete_", "observed_", "resample_")):
            testable = 1.0 - r["frac_unidentifiable"] if r.get("frac_unidentifiable") is not None else None
            lgc = ("≥" if r.get("lambda_gc_censored") else "") + _f(r.get("lambda_gc"))
            lq95 = ("≥" if r.get("lambda_q95_censored") else "") + _f(r.get("lambda_q95"))
            s.append("| " + " | ".join([
                r["subset"], r["reduction"], str(r["k"]), _f(r["M"]), _f(r["n_evaluated"]),
                _f(testable), lgc, lq95, _f(r.get("max_g2")),
                f"{_f(r.get('rej_asym_5pct'))} / {_f(r.get('rej_exact_5pct'))}",
                f"{_f(r.get('n_bonferroni_asym'))} / {_f(r.get('n_bonferroni_exact'))} ({_f(r.get('n_bonferroni_index'))})"
            ]) + " |")
    s.append("")

    s.append("## 3. Threshold selections and binary reductions\n")
    s.append("| " + " | ".join(hdr) + " |")
    s.append("|" + "---|" * len(hdr))
    for r in out["records"]:
        if not r["subset"].startswith(("complete_", "observed_", "resample_")):
            testable = 1.0 - r["frac_unidentifiable"] if r.get("frac_unidentifiable") is not None else None
            lgc = ("≥" if r.get("lambda_gc_censored") else "") + _f(r.get("lambda_gc"))
            lq95 = ("≥" if r.get("lambda_q95_censored") else "") + _f(r.get("lambda_q95"))
            s.append("| " + " | ".join([
                r["subset"], r["reduction"], str(r["k"]), _f(r["M"]), _f(r["n_evaluated"]),
                _f(testable), lgc, lq95, _f(r.get("max_g2")),
                f"{_f(r.get('rej_asym_5pct'))} / {_f(r.get('rej_exact_5pct'))}",
                f"{_f(r.get('n_bonferroni_asym'))} / {_f(r.get('n_bonferroni_exact'))} ({_f(r.get('n_bonferroni_index'))})"
            ]) + " |")
    s.append("")

    s.append("## 4. How much of the signal do additive and global-epistasis controls reproduce?\n")
    hdr_c = ["comparison", "k", "shared ident.", "Spearman ρ(G²)", "Spearman ρ(z)", "Bonf obs / ctrl", "overlap (same sign)", "frac obs Bonf repr.", "top-20 overlap", "ctrl/obs max G²"]
    s.append("| " + " | ".join(hdr_c) + " |")
    s.append("|" + "---|" * len(hdr_c))
    for c in out["comparisons"]:
        s.append("| " + " | ".join([
            c["group"], str(c["k"]), _f(c.get("n_shared_ident")),
            _f(c.get("spearman_g2")), _f(c.get("spearman_z")),
            f"{_f(c.get('n_bonf_obs'))} / {_f(c.get('n_bonf_ctrl'))}",
            f"{_f(c.get('n_bonf_overlap'))} ({_f(c.get('n_bonf_overlap_same_sign'))})",
            _f(c.get("frac_obs_bonf_reproduced")), _f(c.get("top20_overlap")),
            _f(c.get("ctrl_max_g2_over_obs_max_g2"))
        ]) + " |")
    s.append("")

    s.append("## 5. Top residue combinations and site-tuple strength across positions (39, 40, 41, 54)\n")
    show_subsets = [r for r in out["records"]
                    if r["reduction"] == "onehot" and r["subset"] in ("resample_count_selected", "obs:fit_ge_1.0", "obs:top5pct")]
    for r in show_subsets:
        top_str = "; ".join(f"{h['combo']} (G²={_f(h['g2'])}, z={_f(h['z'])})" for h in r.get("top_hits", [])[:5])
        st_str = "; ".join(
            f"pos{'+'.join(str(p) for p in st['gb1_positions'])}: maxG²={_f(st['max_g2'])}, bonf={st['n_bonf_asym']}"
            for st in r.get("site_tuple_summary", [])
        )
        s.append(f"- **{r['subset']} k={r['k']}:** top-5 hits: {top_str or 'none'}. Site tuples: {st_str}.\n")

    s.append("## 6. Conclusions and limitations\n")
    s.append("- **Input library is not a uniform null:** Missingness alone (10,639 missing of 160,000) introduces "
             "small non-zero terms at k=2 and negligible ones at k=3–4, whereas `Count input` resampling creates strong "
             "apparent k=2–4 structure due to mutagenesis bias around WT `VDGV` and duplicate resampling.\n"
             "- **What could not be determined:** Because the dataset measures only positions 39, 40, 41, and 54, "
             "it cannot separate these four sites from unmeasured positions elsewhere in GB1, and at k=4 only one "
             "site tuple `{39, 40, 41, 54}` exists (`onehot` channels vary, not loci).\n")
    return "\n".join(s) + "\n"


if __name__ == "__main__":
    main()
