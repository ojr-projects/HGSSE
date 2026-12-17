#!/usr/bin/env python
"""New-regime validation of HGSSE (M7.8 item 5): HT-SELEX replicate libraries & cycles.

Question: do Bonferroni-significant couplings replicate across independent libraries and
SELEX cycles after read de-duplication (binding couplings should; PCR amplification
jackpots should not), against unselected background libraries (`bg.fa`) as the empirical
null?

Run from the repository root:

    .venv/bin/python validation/selex_replicates.py --device cpu           # -> results/selex_replicates.{json,md}
    .venv/bin/python validation/selex_replicates.py --device cpu --quick   # -> results/selex_replicates.quick.*

Data (read-only): /home/oliver/data/selex/<TF_DIR>/{fg.fa, bg.fa, truth.json}.
Pairs from docs/VALIDATION_DATA.md §4.1:
  * Cycle 4 vs Cycle 6 (differing read lengths -> motif-aligned coordinates via truth.json PWM):
      HNF4A: HNF4A_TGACAG20NGA_AF (c4, 20bp) vs HNF4A_TCCGTG40NTGC_AI (c6, 40bp)
      NR2F1: NR2F1_TCTGAC20NGA_AE (c4, 20bp) vs NR2F1_TCTGAC30NAGG_AI (c6, 30bp)
      ELK1_c4_c6: ELK1_TCGGAA20NAGT_AG (c4, 20bp) vs ELK1_TAGCAG30NACT_AI (c6, 30bp)
  * Independent same-cycle libraries (equal 20bp length -> raw read AND motif-aligned):
      GBX2_c4_rep: GBX2_TCCCGA20NGCC_Y vs GBX2_TGATTT20NGA_AE
      HEY2_c4_rep: HEY2_TCGATC20NGA_Y vs HEY2_TCTCAA20NGA_AF
      ERG_c4_rep: ERG_TCTACA20NCAG_AG vs ERG_TGCAAG20NAAC_AG
      ELK1_c4_rep: ELK1_TCGGAA20NAGT_AG vs ELK1_TGAGTG20NTGA_AG
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))

import hgsse  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402
from hgsse import complete_case as hcc  # noqa: E402
from hgsse import samples as hs  # noqa: E402

SELEX_DIR = "/home/oliver/data/selex"
RESULTS_DIR = os.path.join(HERE, "results")
COMP = str.maketrans("ACGTN", "TGCAN")
ALPHAS = (0.05, 0.01, 0.001)
AK = ("5pct", "1pct", "0.1pct")
LOG05 = math.log10(0.05)
MIN_MAF = 0.05
MIN_COMPLETE = 50
FLANK = 4
CLUMP_D = 1
TOP_K_CAP = 50000

PAIRS = [
    ("HNF4A_c4_c6", "cycle_4_vs_6", "HNF4A_TGACAG20NGA_AF", "HNF4A_TCCGTG40NTGC_AI"),
    ("NR2F1_c4_c6", "cycle_4_vs_6", "NR2F1_TCTGAC20NGA_AE", "NR2F1_TCTGAC30NAGG_AI"),
    ("ELK1_c4_c6", "cycle_4_vs_6", "ELK1_TCGGAA20NAGT_AG", "ELK1_TAGCAG30NACT_AI"),
    ("GBX2_c4_rep", "same_cycle_rep", "GBX2_TCCCGA20NGCC_Y", "GBX2_TGATTT20NGA_AE"),
    ("HEY2_c4_rep", "same_cycle_rep", "HEY2_TCGATC20NGA_Y", "HEY2_TCTCAA20NGA_AF"),
    ("ERG_c4_rep", "same_cycle_rep", "ERG_TCTACA20NCAG_AG", "ERG_TGCAAG20NAAC_AG"),
    ("ELK1_c4_rep", "same_cycle_rep", "ELK1_TCGGAA20NAGT_AG", "ELK1_TGAGTG20NTGA_AG"),
]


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


def pwm_logodds(pwm, pseudo=0.01):
    P = np.asarray(pwm, dtype=np.float64) + pseudo
    P /= P.sum(axis=1, keepdims=True)
    return np.log2(P / 0.25)


def best_motif_sites(seqs, lo):
    w = lo.shape[0]
    lut = np.full(256, 4, np.int64)
    for i, b in enumerate("ACGT"):
        lut[ord(b)] = i
    A = lut[np.frombuffer("".join(seqs).encode(), dtype=np.uint8)].reshape(len(seqs), -1)
    L = A.shape[1]
    lo5 = np.vstack([lo.T, np.full((1, w), -10.0)]).T
    lo_rc = lo[::-1, ::-1]
    lo5rc = np.vstack([lo_rc.T, np.full((1, w), -10.0)]).T
    nof = L - w + 1
    sc = np.zeros((A.shape[0], nof, 2))
    for o in range(nof):
        sc[:, o, 0] = lo5[np.arange(w), A[:, o:o + w]].sum(axis=1)
        sc[:, o, 1] = lo5rc[np.arange(w), A[:, o:o + w]].sum(axis=1)
    flat = sc.reshape(A.shape[0], -1)
    arg = flat.argmax(axis=1)
    return flat.max(axis=1), arg // 2, np.where(arg % 2 == 0, 1, -1)


def aligned_windows(seqs, lo, flank=FLANK):
    """Align reads to core PWM (thr = 0.7 * max_score), pad out-of-read flanks with 'N'."""
    if not seqs:
        return [], 0.0
    w = lo.shape[0]
    maxsc = float(lo.max(axis=1).sum())
    thr = 0.7 * maxsc
    sc, off, st = best_motif_sites(seqs, lo)
    out = []
    pad = "N" * flank
    for s, v, o, strand in zip(seqs, sc, off, st):
        if v < thr:
            continue
        t = pad + s + pad
        win = t[o:o + w + 2 * flank]
        out.append(win if strand == 1 else revcomp(win))
    return out, float(np.mean(sc >= thr))


def load_library(dirname):
    d = os.path.join(SELEX_DIR, dirname)
    fg = read_fasta(os.path.join(d, "fg.fa"))
    bg = read_fasta(os.path.join(d, "bg.fa"))
    with open(os.path.join(d, "truth.json")) as f:
        truth = json.load(f)
    dd_fg = hs.collapse_duplicates(fg)
    dd_bg = hs.collapse_duplicates(bg)
    info = dict(
        dir=dirname,
        cycle=truth.get("cycle"),
        read_length=len(fg[0]),
        consensus=truth["truth"][0],
        pwm_length=len(truth["pwms"][-1]),
        fg_reads=len(fg),
        fg_unique=dd_fg.summary()["n_unique"],
        fg_duplicate_fraction=dd_fg.summary()["duplicate_fraction"],
        fg_max_copies=dd_fg.summary()["max_count"],
        fg_frac_top1pct=dd_fg.summary()["frac_samples_in_top1pct_rows"],
        bg_reads=len(bg),
        bg_unique=dd_bg.summary()["n_unique"],
        bg_duplicate_fraction=dd_bg.summary()["duplicate_fraction"],
    )
    return dict(fg=fg, fg_dedup=dd_fg.unique, bg=bg, truth=truth, info=info)


def sample_window_candidates(ds, topo, n, rng, max_tries=400):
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


def scan_one(seqs, dataset_name, subset_name, pair_name, frame, k, reduction, missing_pol,
             threads, seed, n_sample=10000):
    t0 = time.time()
    if len(seqs) < max(MIN_COMPLETE, 100):
        return None, None, None
    ds = hgsse.Dataset.from_numpy(seqs, alphabet="DNA", reduction=reduction,
                                  missing=missing_pol, min_maf=MIN_MAF, compact=False)
    topo = hgsse.Topology.window(k, ds.L - 1)
    kw = dict(min_complete=MIN_COMPLETE) if missing_pol == "complete_case" else {}
    res = hgsse.scan(ds, topo, metric="g2", top_k=TOP_K_CAP, histogram=True,
                     max_log10_p_bonf=LOG05, exact_p=True, n_threads=threads, device="cpu", **kw)
    hits = res.hits
    n_eval = int(res.n_evaluated)
    n_unid = int(res.n_unidentifiable)
    n_test = int(res.n_testable)

    # Sample rejection rates & exact p
    n_cand = int(topo.count(ds.L, ds.c))
    if n_cand <= n_sample:
        _, _, cols = topo.enumerate(ds.L, ds.c)
        ok = np.asarray(ds.col_valid, bool)[cols].all(axis=1)
        cols = np.ascontiguousarray(cols[ok])
    else:
        _, cols = sample_window_candidates(ds, topo, n_sample, np.random.default_rng(seed + k))
        cols = np.ascontiguousarray(cols)

    rej = {}
    lam_s_gc = lam_s_q95 = None
    if cols.shape[0]:
        an = hcc.annotate_columns(ds, cols, exact=False, n_threads=threads,
                                  min_complete=MIN_COMPLETE if missing_pol == "complete_case" else None)
        ident = ~np.asarray(an["unidentifiable"], bool)
        g2 = np.asarray(an["g2"], float)
        lp = np.asarray(an["log10_p"], float)
        ce = np.ascontiguousarray(cols[:2000])
        ane = hcc.annotate_columns(ds, ce, exact=True, n_threads=threads,
                                   min_complete=MIN_COMPLETE if missing_pol == "complete_case" else None)
        ke = ~np.asarray(ane["unidentifiable"], bool)
        lpe = np.asarray(ane["log10_p_exact"], float)
        if ident.any():
            g = g2[ident]
            lam_s_gc = float(np.median(g) / cal.CHI2_1_MEDIAN)
            lam_s_q95 = float(np.quantile(g, 0.95) / stats.chi2.ppf(0.95, 1))
            for al, key in zip(ALPHAS, AK):
                la = math.log10(al)
                rej[f"rej_asym_{key}"] = float(np.mean(lp[ident] <= la))
                rej[f"rej_exact_{key}"] = float(np.mean(lpe[ke] <= la)) if ke.any() else None

    rec = dict(
        regime="selex_replicates",
        dataset=dataset_name,
        pair=pair_name,
        frame=frame,
        subset=subset_name,
        M=int(ds.M),
        L=int(ds.L),
        c=int(ds.c),
        reduction=ds.reduction,
        missing=ds.missing,
        topology=f"window(k={k},W={ds.L - 1})",
        k=k,
        n_evaluated=n_eval,
        n_testable=n_test,
        n_unidentifiable=n_unid,
        frac_unidentifiable=(n_unid / n_eval) if n_eval else None,
        lambda_gc=_fl(res.lambda_gc),
        lambda_gc_censored=bool(res.lambda_gc_censored),
        lambda_q95=_fl(res.lambda_q95),
        lambda_q95_censored=bool(res.lambda_q95_censored),
        lambda_gc_sample=lam_s_gc,
        lambda_q95_sample=lam_s_q95,
        bonferroni_truncated=bool(res.truncated),
        n_retained=len(hits),
        **rej,
    )

    if len(hits):
        sa = np.asarray(hits["log10_p_bonf"]) <= LOG05
        se = np.asarray(hits["log10_p_exact_bonf"]) <= LOG05
        st = np.asarray(hits["log10_p_exact_testable_bonf"]) <= LOG05
        rec["n_bonferroni_asym"] = int(sa.sum())
        rec["n_bonferroni_exact"] = int(se.sum())
        rec["n_bonferroni_exact_testable"] = int(st.sum())
        if sa.any():
            cl_a = hits.clump(CLUMP_D, mask=sa)
            rec["n_bonferroni_index"] = int(cl_a.n_index)
        else:
            cl_a = None
            rec["n_bonferroni_index"] = 0
        if se.any():
            cl_e = hits.clump(CLUMP_D, mask=se)
            rec["n_bonferroni_exact_index"] = int(cl_e.n_index)
        else:
            cl_e = None
            rec["n_bonferroni_exact_index"] = 0
    else:
        cl_a = cl_e = None
        rec.update(n_bonferroni_asym=0, n_bonferroni_exact=0, n_bonferroni_exact_testable=0,
                   n_bonferroni_index=0, n_bonferroni_exact_index=0)

    rec["seconds"] = round(time.time() - t0, 2)
    return rec, ds, res


def compare_libraries(pair_name, kind, frame, subset_name, k, reduction,
                      dsA, resA, dsB, resB, threads, seed, w_core=None):
    """Compute cross-library rank correlation of z and replication of Bonferroni / clumped index hits."""
    if dsA is None or dsB is None or resA.n_evaluated == 0 or resB.n_evaluated == 0:
        return None
    assert dsA.L == dsB.L and dsA.c == dsB.c

    L, c = dsA.L, dsA.c
    topo = hgsse.Topology.window(k, L - 1)
    shared_valid = np.asarray(dsA.col_valid, bool) & np.asarray(dsB.col_valid, bool)

    # Enumerate or sample up to 20,000 shared valid candidates for z rank correlation
    n_cand = int(topo.count(L, c))
    if n_cand <= 20000:
        _, _, cols_all = topo.enumerate(L, c)
        ok = shared_valid[cols_all].all(axis=1)
        cols = np.ascontiguousarray(cols_all[ok])
    else:
        rng = np.random.default_rng(seed + 91 * k)
        # rejection-sample from shared valid mask using a lightweight dummy valid check
        P = np.asarray(topo.patterns[0], dtype=np.int64)
        vm = shared_valid.reshape(L, c)
        nv = vm.sum(axis=1)
        vlist = [np.flatnonzero(vm[l]) for l in range(L)]
        vmax = int(nv.max()) if L else 0
        cols_list = []
        if vmax > 0:
            maxprod = float(vmax) ** k
            got = 0
            for _ in range(300):
                m = max(8 * (20000 - got), 4000)
                anc = rng.integers(0, L, m)
                row = rng.integers(0, P.shape[0], m)
                loci = anc[:, None] + np.concatenate([np.zeros((m, 1), np.int64), P[row]], axis=1)
                loci = loci[loci[:, -1] < L]
                w = np.prod(nv[loci].astype(np.float64), axis=1) / maxprod
                loci = loci[rng.random(loci.shape[0]) < w]
                if loci.shape[0]:
                    cb = np.empty_like(loci)
                    u = rng.random(loci.shape)
                    for j in range(k):
                        for i in range(loci.shape[0]):
                            vl = vlist[loci[i, j]]
                            cb[i, j] = loci[i, j] * c + vl[int(u[i, j] * len(vl))]
                    cols_list.append(cb)
                    got += cb.shape[0]
                if got >= 20000:
                    break
        cols = np.ascontiguousarray(np.concatenate(cols_list)[:20000]) if cols_list else np.zeros((0, k), np.int64)

    rho_z = rho_g2 = pearson_z = None
    n_shared_ident = 0
    if cols.shape[0]:
        mcA = MIN_COMPLETE if dsA.missing == "complete_case" else None
        mcB = MIN_COMPLETE if dsB.missing == "complete_case" else None
        anA = hcc.annotate_columns(dsA, cols, exact=False, n_threads=threads, min_complete=mcA)
        anB = hcc.annotate_columns(dsB, cols, exact=False, n_threads=threads, min_complete=mcB)
        ok_both = (~np.asarray(anA["unidentifiable"], bool)) & (~np.asarray(anB["unidentifiable"], bool))
        n_shared_ident = int(ok_both.sum())
        if n_shared_ident >= 10:
            zA = np.asarray(anA["z"], float)[ok_both]
            zB = np.asarray(anB["z"], float)[ok_both]
            gA = np.asarray(anA["g2"], float)[ok_both]
            gB = np.asarray(anB["g2"], float)[ok_both]
            rho_z = _fl(stats.spearmanr(zA, zB).statistic)
            rho_g2 = _fl(stats.spearmanr(gA, gB).statistic)
            pearson_z = _fl(np.corrcoef(zA, zB)[0, 1])

    # Bonferroni hit sets and clumped index sets
    hA, hB = resA.hits, resB.hits
    saA = np.asarray(hA["log10_p_bonf"]) <= LOG05 if len(hA) else np.zeros(0, bool)
    saB = np.asarray(hB["log10_p_bonf"]) <= LOG05 if len(hB) else np.zeros(0, bool)
    bonf_cols_A = [tuple(int(x) for x in r) for r in np.asarray(hA.columns)[saA]] if saA.any() else []
    bonf_z_A = np.asarray(hA.z)[saA] if saA.any() else np.zeros(0)
    bonf_cols_B = [tuple(int(x) for x in r) for r in np.asarray(hB.columns)[saB]] if saB.any() else []
    bonf_z_B = np.asarray(hB.z)[saB] if saB.any() else np.zeros(0)

    map_B = {ct: float(z) for ct, z in zip(bonf_cols_B, bonf_z_B)}
    map_A = {ct: float(z) for ct, z in zip(bonf_cols_A, bonf_z_A)}

    rep_A_to_B = sum(1 for ct, z in zip(bonf_cols_A, bonf_z_A) if ct in map_B and (z * map_B[ct] > 0))
    rep_B_to_A = sum(1 for ct, z in zip(bonf_cols_B, bonf_z_B) if ct in map_A and (z * map_A[ct] > 0))
    union_n = len(set(bonf_cols_A) | set(bonf_cols_B))

    # Nominal replication (p < 0.05, same sign) of A's Bonferroni hits directly in B
    nom_A_to_B = None
    if bonf_cols_A:
        cA_arr = np.ascontiguousarray(np.array(bonf_cols_A, dtype=np.int64))
        ok_in_B = np.asarray(dsB.col_valid, bool)[cA_arr].all(axis=1)
        if ok_in_B.any():
            mcB = MIN_COMPLETE if dsB.missing == "complete_case" else None
            an_in_B = hcc.annotate_columns(dsB, np.ascontiguousarray(cA_arr[ok_in_B]),
                                           exact=False, n_threads=threads, min_complete=mcB)
            z_in_B = np.asarray(an_in_B["z"], float)
            lp_in_B = np.asarray(an_in_B["log10_p"], float)
            unid_in_B = np.asarray(an_in_B["unidentifiable"], bool)
            zA_sub = bonf_z_A[ok_in_B]
            nom_rep = int(np.sum((~unid_in_B) & (lp_in_B <= LOG05) & (z_in_B * zA_sub > 0)))
            nom_A_to_B = nom_rep / len(bonf_cols_A)
        else:
            nom_A_to_B = 0.0

    # Clumped index hits replication (clumped at CLUMP_D = 1 locus)
    idx_A = idx_B = []
    idx_z_A = idx_z_B = []
    if saA.any():
        clA = hA.clump(CLUMP_D, mask=saA)
        m_idxA = np.asarray(clA.is_index, bool)
        idx_A = [tuple(int(x) for x in r) for r in np.asarray(hA.columns)[m_idxA]]
        idx_z_A = np.asarray(hA.z)[m_idxA].tolist()
    if saB.any():
        clB = hB.clump(CLUMP_D, mask=saB)
        m_idxB = np.asarray(clB.is_index, bool)
        idx_B = [tuple(int(x) for x in r) for r in np.asarray(hB.columns)[m_idxB]]
        idx_z_B = np.asarray(hB.z)[m_idxB].tolist()

    # Exact index hit replication into B's Bonferroni hits (same sign)
    rep_idx_A_in_B_bonf = sum(1 for ct, z in zip(idx_A, idx_z_A) if ct in map_B and (z * map_B[ct] > 0))
    rep_idx_B_in_A_bonf = sum(1 for ct, z in zip(idx_B, idx_z_B) if ct in map_A and (z * map_A[ct] > 0))

    # Core-motif breakdown if motif-aligned
    core_share_A = core_rep_rate = None
    if w_core is not None and bonf_cols_A:
        lociA = np.asarray(hA.loci)[saA]
        in_core = np.all((lociA >= FLANK) & (lociA < FLANK + w_core), axis=1)
        core_share_A = float(in_core.mean())
        if in_core.any():
            core_hits = [ct for ct, ic in zip(bonf_cols_A, in_core) if ic]
            core_zs = [z for z, ic in zip(bonf_z_A, in_core) if ic]
            core_rep_rate = sum(1 for ct, z in zip(core_hits, core_zs) if ct in map_B and z * map_B[ct] > 0) / len(core_hits)

    return dict(
        pair=pair_name,
        kind=kind,
        frame=frame,
        subset=subset_name,
        k=k,
        reduction=reduction,
        n_shared_ident=n_shared_ident,
        spearman_z=rho_z,
        spearman_g2=rho_g2,
        pearson_z=pearson_z,
        n_bonf_A=len(bonf_cols_A),
        n_bonf_B=len(bonf_cols_B),
        n_bonf_shared_same_sign=rep_A_to_B,
        frac_bonf_A_in_B=(rep_A_to_B / len(bonf_cols_A)) if bonf_cols_A else None,
        frac_bonf_B_in_A=(rep_B_to_A / len(bonf_cols_B)) if bonf_cols_B else None,
        jaccard_bonf=(rep_A_to_B / union_n) if union_n else None,
        frac_bonf_A_nominal_in_B=nom_A_to_B,
        n_index_A=len(idx_A),
        n_index_B=len(idx_B),
        n_index_A_in_B_bonf=rep_idx_A_in_B_bonf,
        n_index_B_in_A_bonf=rep_idx_B_in_A_bonf,
        frac_index_A_in_B_bonf=(rep_idx_A_in_B_bonf / len(idx_A)) if idx_A else None,
        frac_index_B_in_A_bonf=(rep_idx_B_in_A_bonf / len(idx_B)) if idx_B else None,
        core_share_bonf_A=core_share_A,
        core_rep_rate_A_in_B=core_rep_rate,
    )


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

    stem = "selex_replicates.quick" if args.quick else "selex_replicates"
    if args.md_only:
        with open(os.path.join(RESULTS_DIR, stem + ".json")) as f:
            out = json.load(f)
        with open(os.path.join(RESULTS_DIR, stem + ".md"), "w") as f:
            f.write(render_md(out))
        print(f"re-rendered {stem}.md")
        return

    T0 = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731
    pairs_to_run = [p for p in PAIRS if p[0] in ("ELK1_c4_c6", "GBX2_c4_rep", "ELK1_c4_rep")] if args.quick else PAIRS
    reds = ["onehot"] if args.quick else ["onehot", "R/Y"]
    ks = (2, 3)

    libraries_meta = {}
    records = []
    comparisons = []

    def add_rec(rec):
        if rec is None:
            return
        records.append(rec)
        log(f"  [{rec['pair']} | {rec['frame']}] {rec['dataset']} {rec['subset']} {rec['reduction']} k={rec['k']}: "
            f"M={rec['M']:,} lq95={rec['lambda_q95']} bonf={rec['n_bonferroni_asym']} (idx={rec['n_bonferroni_index']}) ({rec['seconds']}s)")

    for pair_name, kind, dirA, dirB in pairs_to_run:
        log(f"Pair {pair_name} ({kind}): {dirA} vs {dirB}")
        libA = load_library(dirA)
        libB = load_library(dirB)
        libraries_meta[dirA] = libA["info"]
        libraries_meta[dirB] = libB["info"]

        pwmA = np.asarray(libA["truth"]["pwms"][-1], float)
        pwmB = np.asarray(libB["truth"]["pwms"][-1], float)
        pwm_match = bool(pwmA.shape == pwmB.shape and np.allclose(pwmA, pwmB, atol=1e-6))
        lo = pwm_logodds(pwmA)
        w_core = lo.shape[0]

        # Build motif-aligned windows
        alA_raw, frA_raw = aligned_windows(libA["fg"], lo)
        alB_raw, frB_raw = aligned_windows(libB["fg"], lo)
        alA_ded, frA_ded = aligned_windows(libA["fg_dedup"], lo)
        alB_ded, frB_ded = aligned_windows(libB["fg_dedup"], lo)
        alA_bg, frA_bg = aligned_windows(libA["bg"], lo)
        alB_bg, frB_bg = aligned_windows(libB["bg"], lo)
        libraries_meta[dirA]["aligned_frac"] = dict(fg_raw=frA_raw, fg_dedup=frA_ded, bg=frA_bg,
                                                    n_fg_raw=len(alA_raw), n_fg_dedup=len(alA_ded), n_bg=len(alA_bg))
        libraries_meta[dirB]["aligned_frac"] = dict(fg_raw=frB_raw, fg_dedup=frB_ded, bg=frB_bg,
                                                    n_fg_raw=len(alB_raw), n_fg_dedup=len(alB_ded), n_bg=len(alB_bg))
        log(f"  aligned counts (pwm_match={pwm_match}, w={w_core}): "
            f"A raw={len(alA_raw)} dedup={len(alA_ded)} bg={len(alA_bg)}; "
            f"B raw={len(alB_raw)} dedup={len(alB_ded)} bg={len(alB_bg)}")

        frames = [
            ("motif_aligned", "complete_case", w_core, {
                "fg_raw": (alA_raw, alB_raw),
                "fg_dedup": (alA_ded, alB_ded),
                "bg": (alA_bg, alB_bg),
            })
        ]
        if libA["info"]["read_length"] == libB["info"]["read_length"]:
            frames.append(("raw_read", "major", None, {
                "fg_raw": (libA["fg"], libB["fg"]),
                "fg_dedup": (libA["fg_dedup"], libB["fg_dedup"]),
                "bg": (libA["bg"], libB["bg"]),
            }))

        for frame, mpol, wc, sub_dict in frames:
            for red in reds:
                for sub_name, (seqA, seqB) in sub_dict.items():
                    for k in ks:
                        outA = scan_one(seqA, dirA, sub_name, pair_name, frame, k, red, mpol,
                                        args.threads, args.seed)
                        outB = scan_one(seqB, dirB, sub_name, pair_name, frame, k, red, mpol,
                                        args.threads, args.seed + 7)
                        recA, dsA, resA = outA if outA is not None else (None, None, None)
                        recB, dsB, resB = outB if outB is not None else (None, None, None)
                        add_rec(recA)
                        add_rec(recB)
                        cmp = compare_libraries(pair_name, kind, frame, sub_name, k, red,
                                                dsA, resA, dsB, resB, args.threads, args.seed, w_core=wc)
                        if cmp is not None:
                            comparisons.append(cmp)
                            log(f"    REP [{pair_name} {frame} {red} k={k} {sub_name}]: "
                                f"rho_z={cmp['spearman_z']} bonf_A/B={cmp['n_bonf_A']}/{cmp['n_bonf_B']} "
                                f"idx_A/B={cmp['n_index_A']}/{cmp['n_index_B']} "
                                f"idx_rep_A->B={cmp['frac_index_A_in_B_bonf']}")

    out = dict(
        regime="selex_replicates",
        script="validation/selex_replicates.py",
        quick=args.quick,
        device=dev_used,
        device_requested=args.device,
        threads=args.threads,
        seed=args.seed,
        min_maf=MIN_MAF,
        min_complete=MIN_COMPLETE,
        flank=FLANK,
        clump_distance=CLUMP_D,
        libraries=libraries_meta,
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
    stem = "selex_replicates.quick" if q else "selex_replicates"
    s = ["# HGSSE real-data validation — regime 4.1: HT-SELEX replicate libraries and cycles\n"]
    if q:
        s.append("**QUICK RUN** (`--quick`). Subset of pairs and reductions; see full run for all 7 pairs.\n")
    s.append(f"Generated by `{out['script']}` (device `{out['device']}`, {out['threads']} threads, "
             f"seed {out['seed']}, {out['seconds']} s). Every number below is read from "
             f"`validation/results/{stem}.json`.\n")

    s.append("## 1. Libraries, duplicate structure, and motif-alignment yields\n")
    s.append("Cycle 4 vs Cycle 6 pairs differ in read length (20 bp vs 30–40 bp) and are compared in "
             "motif-aligned coordinates (`truth.json` core PWM, score ≥ 0.7 × max log-odds, ±4 bp flanks, "
             "`missing=\"complete_case\"`, `min_complete=50`). Same-cycle 20 bp replicates are compared in "
             "**both** raw read coordinates (`missing=\"major\"`) and motif-aligned coordinates.\n")

    hdr1 = ["library", "cycle", "len", "fg reads", "fg unique", "fg dup frac", "fg max copies", "aligned fg raw/dedup/bg", "bg reads"]
    s.append("| " + " | ".join(hdr1) + " |")
    s.append("|" + "---|" * len(hdr1))
    for dname, lib in out["libraries"].items():
        af = lib.get("aligned_frac", {})
        al_str = f"{af.get('n_fg_raw', 0):,} / {af.get('n_fg_dedup', 0):,} / {af.get('n_bg', 0):,}"
        s.append("| " + " | ".join([
            dname, str(lib.get("cycle")), str(lib["read_length"]), _f(lib["fg_reads"]),
            _f(lib["fg_unique"]), _f(lib["fg_duplicate_fraction"]), _f(lib["fg_max_copies"]),
            al_str, _f(lib["bg_reads"])
        ]) + " |")
    s.append("")

    s.append("## 2. Cross-library replication: raw vs de-duplicated vs background null\n")
    s.append("`ρ(z)` = Spearman correlation of signed `z` over shared valid identifiable tuples; "
             "`Bonf A/B (shared)` = Bonferroni hits in library A / B (shared with same sign); "
             "`Idx A/B` = greedy clumped index hits (`distance=1` locus); `Idx rep A→B / B→A` = fraction "
             "of clumped index hits in one library that are Bonferroni-significant with the same sign in the other.\n")

    hdr2 = ["pair", "frame", "red.", "subset", "k", "ρ(z)", "Bonf A / B (shared)", "A→B nom. p<.05", "Idx A / B", "Idx rep A→B / B→A", "core share (rep)"]
    s.append("| " + " | ".join(hdr2) + " |")
    s.append("|" + "---|" * len(hdr2))
    for c in out["comparisons"]:
        cs_str = f"{_f(c.get('core_share_bonf_A'))} ({_f(c.get('core_rep_rate_A_in_B'))})" if c.get("core_share_bonf_A") is not None else "–"
        s.append("| " + " | ".join([
            c["pair"], c["frame"], c["reduction"], c["subset"], str(c["k"]),
            _f(c.get("spearman_z")),
            f"{_f(c['n_bonf_A'])} / {_f(c['n_bonf_B'])} ({_f(c['n_bonf_shared_same_sign'])})",
            _f(c.get("frac_bonf_A_nominal_in_B")),
            f"{_f(c['n_index_A'])} / {_f(c['n_index_B'])}",
            f"{_f(c.get('frac_index_A_in_B_bonf'))} / {_f(c.get('frac_index_B_in_A_bonf'))}",
            cs_str,
        ]) + " |")
    s.append("")

    s.append("## 3. Summary by treatment (`fg_raw` vs `fg_dedup` vs `bg`)\n")
    for frame in ("motif_aligned", "raw_read"):
        for k in (2, 3):
            for sub in ("fg_raw", "fg_dedup", "bg"):
                rows = [c for c in out["comparisons"] if c["frame"] == frame and c["k"] == k and c["subset"] == sub and c["reduction"] == "onehot"]
                if not rows:
                    continue
                rhos = [c["spearman_z"] for c in rows if c.get("spearman_z") is not None]
                reps = [c["frac_index_A_in_B_bonf"] for c in rows if c.get("frac_index_A_in_B_bonf") is not None]
                bonfs = [c["n_bonf_A"] for c in rows] + [c["n_bonf_B"] for c in rows]
                r_str = f"{min(rhos):.3f}–{max(rhos):.3f}" if rhos else "–"
                rp_str = f"{min(reps):.3f}–{max(reps):.3f}" if reps else "–"
                s.append(f"- **{frame}, onehot, k={k}, `{sub}`** ({len(rows)} pairs): "
                         f"Bonferroni hits range {min(bonfs):,}–{max(bonfs):,}; "
                         f"cross-library ρ(z) = {r_str}; index-hit A→B replication = {rp_str}.\n")

    s.append("## 4. Per-library scan calibration\n")
    hdr3 = ["pair", "library", "frame", "red.", "subset", "k", "M", "n_eval", "testable", "λgc", "λq95", "Bonf asym/exact (idx)"]
    s.append("| " + " | ".join(hdr3) + " |")
    s.append("|" + "---|" * len(hdr3))
    for r in out["records"]:
        testable = 1.0 - r["frac_unidentifiable"] if r.get("frac_unidentifiable") is not None else None
        s.append("| " + " | ".join([
            r["pair"], r["dataset"], r["frame"], r["reduction"], r["subset"], str(r["k"]),
            _f(r["M"]), _f(r["n_evaluated"]), _f(testable),
            ("≥" if r.get("lambda_gc_censored") else "") + _f(r.get("lambda_gc")),
            ("≥" if r.get("lambda_q95_censored") else "") + _f(r.get("lambda_q95")),
            f"{_f(r.get('n_bonferroni_asym'))} / {_f(r.get('n_bonferroni_exact'))} ({_f(r.get('n_bonferroni_index'))})"
        ]) + " |")
    s.append("")

    s.append("## 5. Limitations and what could not be determined\n")
    s.append("- **Background alignment sample size:** In unselected `bg.fa` libraries, reads matching the core PWM "
             "at ≥ 70% max log-odds are rare (often < 50–100 reads), so `bg` is primarily evaluated in `raw_read` "
             "coordinates (and only in `motif_aligned` where ≥ 100 reads match).\n"
             "- **Same-cycle vs cross-cycle coordinate shift:** In `raw_read` coordinates, PCR jackpots sit at fixed "
             "read offsets (hence fail to replicate across independent libraries), whereas motif-aligned coordinates "
             "put the binding site in a shared frame across differing read lengths (20 bp vs 30–40 bp).\n")
    return "\n".join(s) + "\n"


if __name__ == "__main__":
    main()
