#!/usr/bin/env python
"""New-regime validation of HGSSE (M7.8 item 3): Stanford HIVdb drug-resistance isolates.

Hardest combined regime: strong clonal and subtype phylogeny + therapy selection +
textbook higher-order epistasis + Sanger mixtures and regional unsequenced tails (`.`).

Run from the repository root:

    .venv/bin/python validation/hivdb.py --device cpu           # -> results/hivdb.{json,md}
    .venv/bin/python validation/hivdb.py --device cpu --quick   # -> results/hivdb.quick.*

Data (read-only): /home/oliver/data/hgsse_val_extras/HIVdb_{PI,NRTI,NNRTI}_DataSet.txt
Encoding rules (docs/VALIDATION_DATA.md §3.4):
  * In P* columns, '-' matches the subtype-B consensus amino acid (a valid non-mutant
    residue, NOT a gap). Consensus amino acids are recovered unambiguously from CompMutList.
  * '.' is unsequenced (missing). Non-standard symbols (X, *, ~, #) are treated as missing.
  * Multi-letter tokens (e.g. 'IV', 'DN') are mixed Sanger calls: binary scans compare
    mix_as_mutant (1 if any non-consensus standard AA) against mix_as_missing (missing).
    Protein onehot scans treat mixtures and non-standard tokens as missing ('.').
  * Missingness uses missing="complete_case" (CPU only) with min_complete=50 unstratified
    and min_stratum_size=20 with strata. min_maf=0.02 retains G48V (3.6%), L100I (4.8%),
    and H221Y (3.3%).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
import warnings

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))

import hgsse  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402
from hgsse import complete_case as hcc  # noqa: E402
from hgsse import samples as hs  # noqa: E402
from hgsse import strata as hst  # noqa: E402
from hgsse.hits import clump as hgsse_clump  # noqa: E402

EXTRAS = "/home/oliver/data/hgsse_val_extras"
RESULTS_DIR = os.path.join(HERE, "results")
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_SET = set(AA20)
ALPHAS = (0.05, 0.01, 0.001)
AK = ("5pct", "1pct", "0.1pct")
LOG05 = math.log10(0.05)
MIN_MAF = 0.02
MIN_COMPLETE = 50
MIN_STRATUM_SIZE = 20
CLUMP_D = 5
TOP_K_CAP = 20000

DATASETS = (
    ("PI", "HIVdb_PI_DataSet.txt"),
    ("NRTI", "HIVdb_NRTI_DataSet.txt"),
    ("NNRTI", "HIVdb_NNRTI_DataSet.txt"),
)

# Curated textbook drug-resistance combinations (1-indexed positions and mutant AAs)
TEXTBOOK_PAIRS = {
    "PI": [
        ("D30N+N88D", [(30, "N"), (88, "D")]),
        ("G48V+I54V", [(48, "V"), (54, "V")]),
        ("G48V+V82A", [(48, "V"), (82, "A")]),
        ("I54V+V82A", [(54, "V"), (82, "A")]),
        ("M46I+L90M", [(46, "I"), (90, "M")]),
        ("L10I+L90M", [(10, "I"), (90, "M")]),
        ("D30N+M46I", [(30, "N"), (46, "I")]),
    ],
    "NRTI": [
        ("M41L+T215Y", [(41, "L"), (215, "Y")]),
        ("M41L+L210W", [(41, "L"), (210, "W")]),
        ("L210W+T215Y", [(210, "W"), (215, "Y")]),
        ("D67N+K70R", [(67, "N"), (70, "R")]),
        ("D67N+K219Q", [(67, "N"), (219, "Q")]),
        ("K70R+K219Q", [(70, "R"), (219, "Q")]),
    ],
    "NNRTI": [
        ("L100I+K103N", [(100, "I"), (103, "N")]),
        ("Y181C+G190A", [(181, "C"), (190, "A")]),
        ("Y181C+H221Y", [(181, "C"), (221, "Y")]),
        ("K103N+P225H", [(103, "N"), (225, "H")]),
    ],
}

TEXTBOOK_TRIPLES = {
    "PI": [
        ("G48V+I54V+V82A", [(48, "V"), (54, "V"), (82, "A")]),
        ("D30N+M46I+N88D", [(30, "N"), (46, "I"), (88, "D")]),
        ("M46I+I54V+V82A", [(46, "I"), (54, "V"), (82, "A")]),
        ("I54V+V82A+L90M", [(54, "V"), (82, "A"), (90, "M")]),
    ],
    "NRTI": [
        ("M41L+L210W+T215Y", [(41, "L"), (210, "W"), (215, "Y")]),
        ("D67N+K70R+K219Q", [(67, "N"), (70, "R"), (219, "Q")]),
        ("M41L+D67N+T215Y", [(41, "L"), (67, "N"), (215, "Y")]),
        ("M41L+M184V+T215Y", [(41, "L"), (184, "V"), (215, "Y")]),
    ],
    "NNRTI": [
        ("L100I+K103N+P225H", [(100, "I"), (103, "N"), (225, "H")]),
        ("K103N+Y181C+G190A", [(103, "N"), (181, "C"), (190, "A")]),
        ("K103N+Y181C+H221Y", [(103, "N"), (181, "C"), (221, "Y")]),
    ],
}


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


def load_hivdb(name, filename):
    """Parse one HIVdb dataset per registry §3.4 and run exact count assertions."""
    path = os.path.join(EXTRAS, filename)
    with open(path) as f:
        head = f.readline().rstrip("\r\n").split("\t")
        rows = [line.rstrip("\r\n").split("\t") for line in f if line.strip()]
    pcols = [c for c in head if c.startswith("P") and c[1:].isdigit()]
    pidx = [head.index(c) for c in pcols]
    L = len(pcols)
    M = len(rows)

    # Recover subtype-B consensus AA unambiguously from CompMutList
    cm_idx = head.index("CompMutList")
    wt_sets = {}
    mut_lists = []
    mut_single_counts = collections.Counter()
    pair_co = collections.Counter()
    triple_co = collections.Counter()
    for r in rows:
        muts = []
        for tok in r[cm_idx].split(","):
            tok = tok.strip()
            if not tok or tok == "None":
                continue
            muts.append(tok)
            if len(tok) >= 3 and tok[0] in AA_SET and tok[1:-1].isdigit():
                wt_sets.setdefault(int(tok[1:-1]), set()).add(tok[0])
        mut_lists.append(muts)
        for m in muts:
            mut_single_counts[m] += 1

    ambig = {k: sorted(v) for k, v in wt_sets.items() if len(v) > 1}
    if ambig:
        raise RuntimeError(f"{name}: ambiguous consensus residues in CompMutList: {ambig}")
    cons = {pos: next(iter(v)) for pos, v in wt_sets.items()}

    # Build encodings
    Xb_mut = np.full((M, L), -1, np.int8)   # binary: mix_as_mutant
    Xb_mis = np.full((M, L), -1, np.int8)   # binary: mix_as_missing
    Xp = np.full((M, L), ".", dtype="S1")   # protein AAs (consensus for '-')

    n_dash = 0
    n_dot = 0
    n_single_aa = 0
    n_mix_std = 0
    n_nonstd = 0

    for ri, r in enumerate(rows):
        for j, ci in enumerate(pidx):
            pos = j + 1
            v = r[ci].strip()
            c_aa = cons.get(pos, "A")
            if v == "-":
                n_dash += 1
                Xb_mut[ri, j] = 0
                Xb_mis[ri, j] = 0
                Xp[ri, j] = c_aa.encode()
            elif v == ".":
                n_dot += 1
            elif len(v) == 1:
                if v in AA_SET:
                    n_single_aa += 1
                    val = 0 if v == c_aa else 1
                    Xb_mut[ri, j] = val
                    Xb_mis[ri, j] = val
                    Xp[ri, j] = v.encode()
                else:
                    n_nonstd += 1
            else:
                if all(ch in AA_SET for ch in v):
                    n_mix_std += 1
                    if any(ch != c_aa for ch in v):
                        Xb_mut[ri, j] = 1
                    else:
                        Xb_mut[ri, j] = 0
                else:
                    n_nonstd += 1
                    # Mixed token containing non-standard symbol (e.g. L*, #): treat as missing
                    # in both unless a non-consensus standard AA is present in mix_as_mutant
                    if any(ch in AA_SET and ch != c_aa for ch in v):
                        Xb_mut[ri, j] = 1

    # Descriptive CompMutList co-occurrence (for standard substitutions only, freq >= 20)
    top_muts = {m for m, c in mut_single_counts.items() if c >= 20}
    from itertools import combinations
    for muts in mut_lists:
        ms = sorted(set(m for m in muts if m in top_muts))
        for a, b in combinations(ms, 2):
            pair_co[(a, b)] += 1
        for a, b, c in combinations(ms, 3):
            triple_co[(a, b, c)] += 1

    # Drug fold-change columns (numeric or NA)
    non_p = [c for c in head if c not in pcols and c not in ("SeqID", "CompMutList")]
    drugs = {}
    for dc in non_p:
        di = head.index(dc)
        arr = np.full(M, np.nan, np.float64)
        for ri, r in enumerate(rows):
            val = r[di].strip()
            if val not in ("", "NA", "na"):
                try:
                    arr[ri] = float(val)
                except ValueError:
                    pass
        drugs[dc] = arr

    # Registry count verification
    def _cnt_aa(pos, aa):
        ci = head.index(f"P{pos}")
        return sum(aa in r[ci].strip() for r in rows)

    def _cnt_both(p1, a1, p2, a2):
        i1, i2 = head.index(f"P{p1}"), head.index(f"P{p2}")
        return sum(a1 in r[i1].strip() and a2 in r[i2].strip() for r in rows)

    checks = {"M": M, "L": L}
    if name == "PI":
        assert M == 2171 and L == 99
        d30n, n88d, both_30_88 = _cnt_aa(30, "N"), _cnt_aa(88, "D"), _cnt_both(30, "N", 88, "D")
        assert (d30n, n88d, both_30_88) == (114, 124, 95), (d30n, n88d, both_30_88)
        g48v, i54v, v82a = _cnt_aa(48, "V"), _cnt_aa(54, "V"), _cnt_aa(82, "A")
        i48, i54, i82 = head.index("P48"), head.index("P54"), head.index("P82")
        tri_48_54_82 = sum("V" in r[i48] and "V" in r[i54] and "A" in r[i82] for r in rows)
        checks.update(D30N=d30n, N88D=n88d, D30N_and_N88D=both_30_88,
                      G48V=g48v, I54V=i54v, V82A=v82a, G48V_I54V_V82A=tri_48_54_82)
    elif name == "NRTI":
        assert M == 1867 and L == 240
        m41l, t215y, both_41_215 = _cnt_aa(41, "L"), _cnt_aa(215, "Y"), _cnt_both(41, "L", 215, "Y")
        assert (m41l, t215y, both_41_215) == (725, 635, 563), (m41l, t215y, both_41_215)
        l210w = _cnt_aa(210, "W")
        i41, i210, i215 = head.index("P41"), head.index("P210"), head.index("P215")
        tri_41_210_215 = sum("L" in r[i41] and "W" in r[i210] and "Y" in r[i215] for r in rows)
        checks.update(M41L=m41l, T215Y=t215y, M41L_and_T215Y=both_41_215,
                      L210W=l210w, M41L_L210W_T215Y=tri_41_210_215)
    elif name == "NNRTI":
        assert M == 2272 and L == 318
        checks.update(K103N=_cnt_aa(103, "N"), Y181C=_cnt_aa(181, "C"),
                      G190A=_cnt_aa(190, "A"), L100I=_cnt_aa(100, "I"),
                      H221Y=_cnt_aa(221, "Y"))

    dup_p = hs.collapse_duplicates([b"".join(row).decode() for row in Xp]).summary()
    dup_b = hs.collapse_duplicates(np.where(Xb_mut < 0, 2, Xb_mut).astype(np.uint8)).summary()

    total_cells = M * L
    summary = dict(
        name=name, file=filename, M=M, L=L,
        consensus_positions_recovered=len(cons),
        token_counts=dict(dash_consensus=n_dash, dot_unsequenced=n_dot,
                          single_aa=n_single_aa, multi_aa_mixture=n_mix_std,
                          non_standard_or_indel=n_nonstd, total=total_cells),
        missing_rate_binary_mix_as_mut=float((Xb_mut < 0).mean()),
        missing_rate_binary_mix_as_miss=float((Xb_mis < 0).mean()),
        missing_rate_protein_onehot=float((Xp == b".").mean()),
        cols_dot_gt_20pct=int(((Xp == b".").mean(axis=0) > 0.2).sum()),
        duplicate_summary_protein=dup_p,
        duplicate_summary_binary=dup_b,
        registry_checks=checks,
        drugs={k: int(np.isfinite(v).sum()) for k, v in drugs.items()},
        compmutlist_top_pairs=[{"pair": list(k), "count": int(v)} for k, v in pair_co.most_common(10)],
        compmutlist_top_triples=[{"triple": list(k), "count": int(v)} for k, v in triple_co.most_common(10)],
    )
    return dict(name=name, Xb_mut=Xb_mut, Xb_mis=Xb_mis, Xp=Xp, cons=cons,
                drugs=drugs, summary=summary)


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


def sample_rates(ds, ss, topo, n_sample, n_exact, min_complete, nt, seed):
    n_cand = int(topo.count(ds.L, ds.c))
    if n_cand <= n_sample:
        _, loci, cols = topo.enumerate(ds.L, ds.c)
        ok = np.asarray(ds.col_valid, bool)[cols].all(axis=1)
        cols = np.ascontiguousarray(cols[ok])
        is_all = True
    else:
        rng = np.random.default_rng(seed)
        _, cols = sample_window_candidates(ds, topo, n_sample, rng)
        cols = np.ascontiguousarray(cols)
        is_all = False

    if cols.shape[0] == 0:
        return dict(sample_n=0, sample_is_all_candidates=is_all)

    if ss is None:
        a = hcc.annotate_columns(ds, cols, exact=False, n_threads=nt, min_complete=min_complete)
        g2 = np.asarray(a["g2"], float)
        lp = np.asarray(a["log10_p"], float)
        unid = np.asarray(a["unidentifiable"]).astype(bool)
        ce = np.ascontiguousarray(cols[:n_exact])
        lpe = np.asarray(hcc.annotate_columns(ds, ce, exact=True, n_threads=nt,
                                              min_complete=min_complete)["log10_p_exact"])
        ninf = None
    else:
        a = hcc.annotate_strata(ss, ds, cols, exact=False, n_threads=nt)
        g2 = np.asarray(a["g2_common"], float)
        lp = np.asarray(a["log10_p_common"], float)
        ninf = np.asarray(a["n_informative"])
        unid = ninf == 0
        ce = np.ascontiguousarray(cols[:n_exact])
        lpe = np.asarray(hcc.annotate_strata(ss, ds, ce, exact=True, n_threads=nt)["log10_p_exact"])

    keep = ~unid
    ke = keep[:min(n_exact, cols.shape[0])]
    out = dict(sample_n=int(cols.shape[0]), sample_n_identifiable=int(keep.sum()),
               sample_is_all_candidates=is_all,
               sample_n_exact=int(min(n_exact, cols.shape[0])))
    if ninf is not None:
        out["sample_mean_n_informative"] = float(ninf.mean())
    if keep.any():
        g = g2[keep]
        out["sample_lambda_gc"] = float(np.median(g) / cal.CHI2_1_MEDIAN)
        out["sample_lambda_q95"] = float(np.quantile(g, 0.95) / stats.chi2.ppf(0.95, 1))
        for al, key in zip(ALPHAS, AK):
            la = math.log10(al)
            out[f"rej_asym_{key}"] = float(np.mean(lp[keep] <= la))
            out[f"rej_exact_{key}"] = float(np.mean(lpe[ke] <= la)) if ke.any() else None
    else:
        for key in AK:
            out[f"rej_asym_{key}"] = None
            out[f"rej_exact_{key}"] = None
    return out


def describe_top_hits(hits, n_top=10, is_stratified=False):
    out = []
    for i in range(min(n_top, len(hits))):
        d = dict(
            positions_1idx=[int(x) + 1 for x in hits.orig_pos[i]],
            label=[str(x) for x in hits.label[i]],
            g2=float(hits.g2[i]),
            z=float(hits.z[i]),
            log10_p=float(hits.log10_p[i]),
            log10_p_exact=float(hits.log10_p_exact[i]),
            log10_p_bonf=float(hits.log10_p_bonf[i]),
            log10_p_exact_bonf=float(hits.log10_p_exact_bonf[i]),
        )
        if not is_stratified:
            d["delta"] = float(hits.delta[i])
            d["m_complete"] = int(hits["m_complete"][i]) if "m_complete" in hits.column_names else None
        else:
            d["theta"] = _fl(hits["theta"][i])
            d["g2_pooled"] = float(hits["g2_pooled"][i])
            d["g2_het"] = float(hits["g2_het"][i])
            d["n_informative"] = int(hits["n_informative"][i])
        if "log10_p_twin_bonf" in hits.column_names:
            d["log10_p_twin_bonf"] = _fl(hits["log10_p_twin_bonf"][i])
        out.append(d)
    return out


def eval_textbook_targets(ds, ss, res, targets, reduction, min_complete, nt, twin_lam_q95=None):
    """Evaluate every textbook pair/triple directly on ds (and find exact rank in res.hits)."""
    hits = res.hits
    n_eval = max(int(res.n_evaluated), 1)
    n_test = max(int(res.n_testable), 1)

    # Map (col tuple) -> (1-based rank, index in hits)
    hit_map = {}
    if len(hits):
        cols_h = np.asarray(hits.columns, np.int64)
        for idx_h in range(len(hits)):
            hit_map[tuple(int(x) for x in cols_h[idx_h])] = (idx_h + 1, idx_h)

    rows = []
    valid_arr = np.asarray(ds.col_valid, bool)
    for tname, muts in targets:
        # muts: list of (pos_1idx, aa)
        muts_sorted = sorted(muts, key=lambda x: x[0])
        if reduction == "native":
            cols = [p - 1 for p, _ in muts_sorted]
        else:
            cols = [(p - 1) * 20 + AA20.index(aa) for p, aa in muts_sorted]
        col_t = tuple(cols)
        if not all(valid_arr[c] for c in cols):
            rows.append(dict(name=tname, positions=[p for p, _ in muts_sorted],
                             valid=False, reason="filtered by min_maf"))
            continue
        c_arr = np.ascontiguousarray(np.array([cols], dtype=np.int64))
        if ss is None:
            an = hcc.annotate_columns(ds, c_arr, exact=True, n_threads=nt, min_complete=min_complete)
            g2 = float(an["g2"][0])
            z = float(an["z"][0])
            delta = float(an["delta"][0])
            theta = None
            lp = float(an["log10_p"][0])
            lpe = float(an["log10_p_exact"][0])
            unid = bool(an["unidentifiable"][0])
            mc = int(an["m_complete"][0])
            n_inf = None
            g2_het = None
            table = [int(x) for x in an["table"][0]]
        else:
            an = hcc.annotate_strata(ss, ds, c_arr, exact=True, n_threads=nt)
            g2 = float(an["g2_common"][0])
            z = float(an["z"][0])
            delta = None
            theta = _fl(an["theta"][0])
            lp = float(an["log10_p_common"][0])
            lpe = float(an["log10_p_exact"][0])
            n_inf = int(an["n_informative"][0])
            unid = (n_inf == 0)
            mc = None
            g2_het = float(an["g2_het"][0])
            table = None

        lp_bonf = min(0.0, lp + math.log10(n_eval))
        lpe_bonf = min(0.0, lpe + math.log10(n_eval))
        lpe_tbonf = min(0.0, lpe + math.log10(n_test))
        rank_info = hit_map.get(col_t)
        rank = rank_info[0] if rank_info is not None else None

        # Twin-rescaled p if pooled twin lambda is available
        lp_twin = None
        lp_twin_bonf = None
        surv_twin = None
        if twin_lam_q95 is not None and np.isfinite(twin_lam_q95):
            lam_use = max(float(twin_lam_q95), 1.0)
            g2_adj = g2 / lam_use
            # log10 survival of chi2_1 = log10(2) + norm.logsf(sqrt(g2_adj)) / ln(10)
            lp_twin = float((math.log(2.0) + stats.norm.logsf(math.sqrt(max(g2_adj, 0.0)))) / math.log(10.0))
            lp_twin_bonf = min(0.0, lp_twin + math.log10(n_eval))
            surv_twin = bool((not unid) and lp_twin_bonf <= LOG05)

        rows.append(dict(
            name=tname,
            positions=[p for p, _ in muts_sorted],
            valid=True,
            unidentifiable=unid,
            rank_in_hits=rank,
            g2=g2,
            z=_fl(z),
            delta=_fl(delta),
            theta=theta,
            g2_het=g2_het,
            n_informative=n_inf,
            m_complete=mc,
            log10_p=lp,
            log10_p_exact=lpe,
            log10_p_bonf=lp_bonf,
            log10_p_exact_bonf=lpe_bonf,
            log10_p_exact_testable_bonf=lpe_tbonf,
            log10_p_twin_bonf=lp_twin_bonf,
            survives_bonf_asym=bool((not unid) and lp_bonf <= LOG05),
            survives_bonf_exact=bool((not unid) and lpe_bonf <= LOG05),
            survives_bonf_twin=surv_twin,
            table=table,
        ))
    return rows


def scan_arm(ds, k, subset_name, dataset_name, reduction, strata_name, ss, args, *,
             run_twins=False, textbook_targets=None, n_sample=20000):
    t0 = time.time()
    topo = hgsse.Topology.window(k, ds.L - 1, max_rows=10_000_000)
    nt = args.threads
    kw = dict(strata=ss, min_stratum_size=MIN_STRATUM_SIZE) if ss is not None else dict(min_complete=MIN_COMPLETE)
    # Retain all Bonferroni hits (plus generous top_k=20000)
    res = hgsse.scan(ds, topo, metric="g2", top_k=TOP_K_CAP, histogram=True,
                     max_log10_p_bonf=LOG05, exact_p=True, n_threads=nt, device="cpu", **kw)
    hits = res.hits
    n_eval = int(res.n_evaluated)
    n_unid = int(res.n_unidentifiable)
    n_test = int(res.n_testable)

    rec = dict(
        regime="hivdb",
        dataset=dataset_name,
        subset=subset_name,
        strata=strata_name,
        n_strata_counted=int(ss.n_counted) if ss is not None else 1,
        M=int(ds.M),
        L=int(ds.L),
        c=int(ds.c),
        n_valid_cols=int(ds.n_valid_cols),
        reduction=reduction,
        missing="complete_case",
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
        bonferroni_truncated=bool(res.truncated),
        n_retained=len(hits),
    )

    if len(hits):
        sa = np.asarray(hits["log10_p_bonf"]) <= LOG05
        se = np.asarray(hits["log10_p_exact_bonf"]) <= LOG05
        st = np.asarray(hits["log10_p_exact_testable_bonf"]) <= LOG05
        rec["n_bonferroni_asym"] = int(sa.sum())
        rec["n_bonferroni_exact"] = int(se.sum())
        rec["n_bonferroni_exact_testable"] = int(st.sum())
        rec["n_bonferroni_index"] = int(hgsse_clump(np.asarray(hits.loci)[sa], CLUMP_D).n_index) if sa.any() else 0
        rec["n_bonferroni_exact_index"] = int(hgsse_clump(np.asarray(hits.loci)[se], CLUMP_D).n_index) if se.any() else 0
    else:
        rec.update(n_bonferroni_asym=0, n_bonferroni_exact=0, n_bonferroni_exact_testable=0,
                   n_bonferroni_index=0, n_bonferroni_exact_index=0)

    # Sample rejection rates (asym & exact)
    n_exact_samp = 2000 if args.quick else 5000
    sr = sample_rates(ds, ss, topo, n_sample, n_exact_samp, MIN_COMPLETE, nt, args.seed + 17 * k)
    rec.update(sr)

    # Optional twins rescaling on unstratified scan hits (pure defaults; legacy overrides secondary)
    twin_lam_q95 = None
    if run_twins and ss is None and len(hits):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tw = res.twins(n_twins=8, seed=args.seed, n_threads=nt)
        twin_lam_q95 = _fl(tw.pooled.get("lambda_q95"))
        rec["twin_mode"] = "defaults"
        rec["twin_mean_n_found"] = float(np.mean(tw.n_found))
        rec["twin_shortfall_hits"] = int(tw.shortfall.sum())
        rec["twin_shortfall_frac"] = float(np.mean(tw.shortfall))
        rec["twin_z_rank"] = _fl(tw.aggregate.get("z_rank"))
        rec["twin_widen_tol_frac"] = float(int(tw.params.get("n_widen_tol", 0) or 0) / max(len(tw), 1))
        rec["twin_pooled_n"] = int(tw.pooled.get("n", 0))
        rec["twin_pooled_lambda_median"] = _fl(tw.pooled.get("lambda_median"))
        rec["twin_pooled_lambda_q95"] = twin_lam_q95
        if "log10_p_twin_bonf" in hits.column_names:
            lpb_tw = np.asarray(hits["log10_p_twin_bonf"], dtype=float)
            n_bonf_tw = int(np.sum(np.isfinite(lpb_tw) & (lpb_tw <= LOG05)))
            rec["n_bonferroni_twin"] = n_bonf_tw
            rec["twin_bonf_frac"] = float(n_bonf_tw / len(hits))
            if "log10_p_twin" in hits.column_names:
                lp_tw_col = np.asarray(hits["log10_p_twin"], dtype=float)
                rec["twin_rej_5pct_hits"] = float(np.mean(np.isfinite(lp_tw_col) & (lp_tw_col <= LOG05)))
            elif twin_lam_q95 is not None:
                lam_use = max(twin_lam_q95, 1.0)
                g2_adj = np.asarray(hits.g2) / lam_use
                lp_tw = np.array([(math.log(2.0) + stats.norm.logsf(math.sqrt(max(g, 0.0)))) / math.log(10.0)
                                  for g in g2_adj])
                rec["twin_rej_5pct_hits"] = float(np.mean(np.isfinite(lp_tw) & (lp_tw <= LOG05)))
            else:
                rec["twin_rej_5pct_hits"] = None
        elif twin_lam_q95 is not None:
            lam_use = max(twin_lam_q95, 1.0)
            g2_adj = np.asarray(hits.g2) / lam_use
            lp_tw = np.array([(math.log(2.0) + stats.norm.logsf(math.sqrt(max(g, 0.0)))) / math.log(10.0)
                              for g in g2_adj])
            n_bonf_tw = int(np.sum(np.isfinite(lp_tw) & (lp_tw + math.log10(max(n_eval, 1)) <= LOG05)))
            rec["n_bonferroni_twin"] = n_bonf_tw
            rec["twin_bonf_frac"] = float(n_bonf_tw / len(hits))
            rec["twin_rej_5pct_hits"] = float(np.mean(np.isfinite(lp_tw) & (lp_tw <= LOG05)))

        # Secondary legacy comparison arm (do not mutate res.hits)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tw_ov = cal.twin_background(
                ds, np.ascontiguousarray(hits.columns, dtype=np.int64), n_twins=8,
                blocks=topo.block_sizes, min_complete=MIN_COMPLETE,
                min_shift=1, max_shift=ds.L, exclude_targets=False, widen=True,
                selected=True, seed=args.seed, n_threads=nt,
            )
        hc_ov = tw_ov.hit_columns(n_evaluated=n_eval)
        lp_ov = np.asarray(hc_ov["log10_p_twin"], dtype=float)
        lpb_ov = np.asarray(hc_ov["log10_p_twin_bonf"], dtype=float)
        ov_n_bonf = int(np.sum(np.isfinite(lpb_ov) & (lpb_ov <= LOG05)))
        ov_rej_5pct = float(np.mean(np.isfinite(lp_ov) & (lp_ov <= LOG05)))
        rec["twins_overrides_secondary"] = dict(
            note=(
                "secondary legacy comparison (min_shift=1, max_shift=L, exclude_targets=False, widen=True); "
                "anti-conservative at k=2 on HIVdb nulls (validation/results/hivdb_twins.md), not recommended"
            ),
            mean_n_found=float(np.mean(tw_ov.n_found)),
            shortfall_hits=int(tw_ov.shortfall.sum()),
            shortfall_frac=float(np.mean(tw_ov.shortfall)),
            z_rank=_fl(tw_ov.aggregate.get("z_rank")),
            widen_tol_frac=float(int(tw_ov.params.get("n_widen_tol", 0) or 0) / max(len(tw_ov), 1)),
            pooled_n=int(tw_ov.pooled.get("n", 0)),
            pooled_lambda_median=_fl(tw_ov.pooled.get("lambda_median")),
            pooled_lambda_q95=_fl(tw_ov.pooled.get("lambda_q95")),
            n_bonferroni_twin=ov_n_bonf,
            bonf_frac=float(ov_n_bonf / len(hits)),
            rej_5pct_hits=ov_rej_5pct,
        )
    elif run_twins and ss is None:
        rec["twin_mode"] = "defaults"
        rec["twin_mean_n_found"] = 0.0
        rec["twin_shortfall_hits"] = 0
        rec["twin_shortfall_frac"] = 0.0
        rec["twin_z_rank"] = None
        rec["twin_widen_tol_frac"] = 0.0
        rec["twin_pooled_n"] = 0
        rec["twin_pooled_lambda_median"] = None
        rec["twin_pooled_lambda_q95"] = None
        rec["n_bonferroni_twin"] = 0
        rec["twin_bonf_frac"] = 0.0
        rec["twin_rej_5pct_hits"] = 0.0
        rec["twins_overrides_secondary"] = None

    rec["top_hits"] = describe_top_hits(hits, n_top=10, is_stratified=(ss is not None))
    if textbook_targets:
        rec["textbook_hits"] = eval_textbook_targets(
            ds, ss, res, textbook_targets, reduction, MIN_COMPLETE, nt, twin_lam_q95=twin_lam_q95
        )
    rec["seconds"] = round(time.time() - t0, 2)
    rec["engine_seconds"] = round(float(res.seconds), 2)
    return rec, res


def pairwise_vs_threeway(ds, ss, triples, min_complete, nt):
    """For each textbook triple (binary encoding), compare k=2 pairs vs k=3 pure 3-way."""
    out = []
    valid = np.asarray(ds.col_valid, bool)
    topo2 = hgsse.Topology.window(2, ds.L - 1)
    topo3 = hgsse.Topology.window(3, ds.L - 1)
    n2 = max(int(topo2.count(ds.L, ds.c)) - int(0), 1)
    # exact valid counts for k=2,3
    nv = int(valid.sum())
    n_eval_2 = nv * (nv - 1) // 2
    n_eval_3 = nv * (nv - 1) * (nv - 2) // 6

    for tname, muts in triples:
        ms = sorted(muts, key=lambda x: x[0])
        cols3 = [p - 1 for p, _ in ms]
        if not all(valid[c] for c in cols3):
            out.append(dict(name=tname, valid=False))
            continue
        p_pairs = [(cols3[0], cols3[1]), (cols3[0], cols3[2]), (cols3[1], cols3[2])]
        p_names = [f"P{ms[0][0]}+P{ms[1][0]}", f"P{ms[0][0]}+P{ms[2][0]}", f"P{ms[1][0]}+P{ms[2][0]}"]
        c2_arr = np.ascontiguousarray(np.array(p_pairs, dtype=np.int64))
        c3_arr = np.ascontiguousarray(np.array([cols3], dtype=np.int64))
        if ss is None:
            a2 = hcc.annotate_columns(ds, c2_arr, exact=True, n_threads=nt, min_complete=min_complete)
            a3 = hcc.annotate_columns(ds, c3_arr, exact=True, n_threads=nt, min_complete=min_complete)
            g2_2, z_2, lp2, lpe2 = a2["g2"], a2["z"], a2["log10_p"], a2["log10_p_exact"]
            g2_3, z_3, lp3, lpe3 = float(a3["g2"][0]), float(a3["z"][0]), float(a3["log10_p"][0]), float(a3["log10_p_exact"][0])
            mc3 = int(a3["m_complete"][0])
            unid3 = bool(a3["unidentifiable"][0])
            tab3 = [int(x) for x in a3["table"][0]]
        else:
            a2 = hcc.annotate_strata(ss, ds, c2_arr, exact=True, n_threads=nt)
            a3 = hcc.annotate_strata(ss, ds, c3_arr, exact=True, n_threads=nt)
            g2_2, z_2, lp2, lpe2 = a2["g2_common"], a2["z"], a2["log10_p_common"], a2["log10_p_exact"]
            g2_3, z_3, lp3, lpe3 = float(a3["g2_common"][0]), float(a3["z"][0]), float(a3["log10_p_common"][0]), float(a3["log10_p_exact"][0])
            mc3 = None
            unid3 = (int(a3["n_informative"][0]) == 0)
            tab3 = None

        pairs_info = []
        for idx in range(3):
            pairs_info.append(dict(
                pair=p_names[idx],
                g2=float(g2_2[idx]),
                z=_fl(z_2[idx]),
                log10_p_bonf=min(0.0, float(lp2[idx]) + math.log10(max(n_eval_2, 1))),
            ))
        lp3_bonf = min(0.0, lp3 + math.log10(max(n_eval_3, 1)))
        lpe3_bonf = min(0.0, lpe3 + math.log10(max(n_eval_3, 1)))
        out.append(dict(
            name=tname,
            valid=True,
            unidentifiable=unid3,
            m_complete=mc3,
            table=tab3,
            pairs=pairs_info,
            triple_g2=g2_3,
            triple_z=_fl(z_3),
            triple_log10_p=lp3,
            triple_log10_p_exact=lpe3,
            triple_log10_p_bonf=lp3_bonf,
            triple_log10_p_exact_bonf=lpe3_bonf,
            pure_3way_bonf_asym=bool((not unid3) and lp3_bonf <= LOG05),
            pure_3way_bonf_exact=bool((not unid3) and lpe3_bonf <= LOG05),
        ))
    return out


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
    if dev_used != "cpu":
        raise SystemExit("complete_case and sample strata validation runs on --device cpu")

    stem = "hivdb.quick" if args.quick else "hivdb"
    if args.md_only:
        with open(os.path.join(RESULTS_DIR, stem + ".json")) as f:
            out = json.load(f)
        with open(os.path.join(RESULTS_DIR, stem + ".md"), "w") as f:
            f.write(render_md(out))
        print(f"re-rendered {stem}.md")
        return

    T0 = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731
    datasets_meta = {}
    records = []
    pairwise_3way = {}
    cautionary = []

    ds_list = DATASETS if not args.quick else DATASETS  # all 3 parse quickly (~0.5s total)

    for dname, fname in ds_list:
        log(f"Loading {dname} ({fname})...")
        D = load_hivdb(dname, fname)
        datasets_meta[dname] = D["summary"]
        log(f"  checks: {D['summary']['registry_checks']}")

        # Build datasets
        ds_b = hgsse.Dataset.from_numpy(D["Xb_mut"], alphabet="binary", reduction="native",
                                        missing="complete_case", min_maf=MIN_MAF, compact=False)
        ds_bmis = hgsse.Dataset.from_numpy(D["Xb_mis"], alphabet="binary", reduction="native",
                                           missing="complete_case", min_maf=MIN_MAF, compact=False)
        ds_p = hgsse.Dataset.from_numpy(D["Xp"], alphabet="protein", reduction="onehot",
                                        missing="complete_case", min_maf=MIN_MAF, compact=False)

        # Clade strata from amino-acid alignment (missing=".")
        cl8 = hst.strata_from_clades(D["Xp"], n_clades=8, min_size=MIN_STRATUM_SIZE,
                                     small="merge", missing=".")
        ss8_b = hst.SampleStrata.from_labels(cl8.labels, ds_b.bits, min_stratum_size=MIN_STRATUM_SIZE,
                                             n_threads=args.threads)
        ss8_p = hst.SampleStrata.from_labels(cl8.labels, ds_p.bits, min_stratum_size=MIN_STRATUM_SIZE,
                                             n_threads=args.threads)
        datasets_meta[dname]["clade_strata_8"] = cl8.summary()

        ss16_b = None
        if not args.quick:
            cl16 = hst.strata_from_clades(D["Xp"], n_clades=16, min_size=MIN_STRATUM_SIZE,
                                          small="merge", missing=".")
            ss16_b = hst.SampleStrata.from_labels(cl16.labels, ds_b.bits, min_stratum_size=MIN_STRATUM_SIZE,
                                                  n_threads=args.threads)
            datasets_meta[dname]["clade_strata_16"] = cl16.summary()

        # Deduplicated binary dataset
        dd = hs.collapse_duplicates(np.where(D["Xb_mut"] < 0, 2, D["Xb_mut"]).astype(np.uint8))
        ds_b_dedup = hgsse.Dataset.from_numpy(D["Xb_mut"][dd.first], alphabet="binary", reduction="native",
                                              missing="complete_case", min_maf=MIN_MAF, compact=False)

        def add(rec):
            records.append(rec)
            log(f"  {rec['dataset']} {rec['reduction']} k={rec['k']} {rec['subset']}/{rec['strata']}: "
                f"n_eval={rec['n_evaluated']:,} test={1-(rec['frac_unidentifiable'] or 0):.2f} "
                f"lq95={rec['lambda_q95']} bonf={rec['n_bonferroni_asym']}/{rec['n_bonferroni_exact']} "
                f"({rec['seconds']}s)")

        n_samp = 5000 if args.quick else 20000
        ks_bin = (2, 3, 4) if (dname == "PI" or not args.quick) else (2, 3)

        for k in ks_bin:
            targets = TEXTBOOK_PAIRS[dname] if k == 2 else (TEXTBOOK_TRIPLES[dname] if k == 3 else None)
            # 1. Plain (mix_as_mutant)
            rec, _ = scan_arm(ds_b, k, "mix_as_mutant", dname, "native", "none", None, args,
                              run_twins=(k in (2, 3)), textbook_targets=targets, n_sample=n_samp)
            add(rec)

            # 2. Clade strata (8)
            rec, _ = scan_arm(ds_b, k, "mix_as_mutant", dname, "native", "clade_8", ss8_b, args,
                              run_twins=False, textbook_targets=targets, n_sample=n_samp)
            add(rec)

            # 3. Clade strata (16, full only)
            if ss16_b is not None and k in (2, 3):
                rec, _ = scan_arm(ds_b, k, "mix_as_mutant", dname, "native", "clade_16", ss16_b, args,
                                  run_twins=False, textbook_targets=targets, n_sample=n_samp)
                add(rec)

            # 4. Deduplicated (k=2, 3)
            if k in (2, 3) and (not args.quick or dname == "PI"):
                rec, _ = scan_arm(ds_b_dedup, k, "dedup", dname, "native", "none", None, args,
                                  run_twins=False, textbook_targets=targets, n_sample=n_samp)
                add(rec)

            # 5. Mixture sensitivity (mix_as_missing, k=2, 3)
            if k in (2, 3) and (not args.quick or dname in ("PI", "NRTI")):
                rec, _ = scan_arm(ds_bmis, k, "mix_as_missing", dname, "native", "none", None, args,
                                  run_twins=False, textbook_targets=targets, n_sample=n_samp)
                add(rec)

        # Pairwise vs pure 3-way decomposition (binary plain & clade_8)
        pairwise_3way[dname] = dict(
            plain=pairwise_vs_threeway(ds_b, None, TEXTBOOK_TRIPLES[dname], MIN_COMPLETE, args.threads),
            clade_8=pairwise_vs_threeway(ds_b, ss8_b, TEXTBOOK_TRIPLES[dname], MIN_COMPLETE, args.threads),
        )

        # One-hot protein scans
        ks_oh = (2, 3) if (not args.quick or dname == "PI") else (2,)
        for k in ks_oh:
            targets = TEXTBOOK_PAIRS[dname] if k == 2 else TEXTBOOK_TRIPLES[dname]
            rec, _ = scan_arm(ds_p, k, "onehot_aa", dname, "onehot", "none", None, args,
                              run_twins=False, textbook_targets=targets, n_sample=n_samp)
            add(rec)
            if not args.quick or dname == "PI":
                rec, _ = scan_arm(ds_p, k, "onehot_aa", dname, "onehot", "clade_8", ss8_p, args,
                                  run_twins=False, textbook_targets=targets, n_sample=n_samp)
                add(rec)

        # Cautionary downstream-conditioning example: stratify on drug resistance fold-change
        if dname == "PI":
            drug, thr, targets_2, targets_3 = "NFV", 3.0, TEXTBOOK_PAIRS["PI"][:3], TEXTBOOK_TRIPLES["PI"][:2]
        elif dname == "NRTI":
            drug, thr, targets_2, targets_3 = "AZT", 3.0, TEXTBOOK_PAIRS["NRTI"][:3], TEXTBOOK_TRIPLES["NRTI"][:2]
        else:
            drug = None
        if drug is not None:
            vals = D["drugs"][drug]
            ok = np.isfinite(vals)
            Xb_sub = D["Xb_mut"][ok]
            res_lab = np.where(vals[ok] >= thr, f"{drug}_resistant", f"{drug}_susceptible")
            ds_sub = hgsse.Dataset.from_numpy(Xb_sub, alphabet="binary", reduction="native",
                                            missing="complete_case", min_maf=MIN_MAF, compact=False)
            ss_drug = hst.SampleStrata.from_labels(res_lab, ds_sub.bits,
                                                   min_stratum_size=MIN_STRATUM_SIZE, n_threads=args.threads)
            for k, tgs in ((2, targets_2), (3, targets_3)):
                r_un, _ = scan_arm(ds_sub, k, f"caution_{drug}_nonNA", dname, "native", "none", None,
                                   args, textbook_targets=tgs, n_sample=n_samp)
                r_st, _ = scan_arm(ds_sub, k, f"caution_{drug}_nonNA", dname, "native",
                                   f"downstream_{drug}_ge_{thr}", ss_drug, args,
                                   textbook_targets=tgs, n_sample=n_samp)
                cautionary.append(dict(dataset=dname, drug=drug, threshold=thr, M_nonNA=int(ok.sum()),
                                       n_resistant=int((vals[ok] >= thr).sum()),
                                       n_susceptible=int((vals[ok] < thr).sum()),
                                       k=k, unstratified=r_un, stratified_downstream=r_st))

    out = dict(
        regime="hivdb",
        script="validation/hivdb.py",
        quick=args.quick,
        device=dev_used,
        device_requested=args.device,
        threads=args.threads,
        seed=args.seed,
        min_maf=MIN_MAF,
        min_complete=MIN_COMPLETE,
        min_stratum_size=MIN_STRATUM_SIZE,
        datasets=datasets_meta,
        records=records,
        pairwise_vs_threeway=pairwise_3way,
        cautionary_downstream=cautionary,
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
    stem = "hivdb.quick" if q else "hivdb"
    s = ["# HGSSE real-data validation — regime 3.4: Stanford HIVdb drug-resistance isolates\n"]
    if q:
        s.append("**QUICK RUN** (`--quick`). Subset of treatments/orders; see full run for all combinations.\n")
    s.append(f"Generated by `{out['script']}` (device `{out['device']}`, {out['threads']} threads, "
             f"seed {out['seed']}, {out['seconds']} s). Every number below is read from "
             f"`validation/results/{stem}.json`.\n")

    s.append("## 1. Data, encoding rules, and registry parsing checks\n")
    s.append("Three Stanford HIVdb genotype-phenotype files (read-only): protease (`PI`), "
             "reverse transcriptase nucleoside (`NRTI`), and non-nucleoside (`NNRTI`). "
             "In `P*` columns, `-` matches the subtype-B consensus amino acid (a valid non-mutant "
             "residue, **not** a gap; consensus residues were recovered unambiguously from `CompMutList` "
             "with zero conflicts), `.` marks unsequenced positions (missing), and multi-letter tokens "
             "are Sanger mixtures. Two binary mutant-vs-consensus encodings (`mix_as_mutant` vs "
             "`mix_as_missing`) and a protein `onehot` encoding (mixtures/non-standard symbols set to `.`) "
             f"were ingested with `missing=\"complete_case\"`, `min_maf={out['min_maf']}`, `compact=False`, "
             f"`min_complete={out['min_complete']}` (unstratified) and `min_stratum_size={out['min_stratum_size']}` (stratified). "
             "Covariates: the HIVdb files contain **no** subtype or treatment-regimen labels—only "
             "sequence profiles, drug-resistance fold changes, and `CompMutList`.\n")

    hdr = ["dataset", "M", "L", "dash (-)", "dot (.)", "single AA", "mixtures", "unique AA profiles", "verified registry counts"]
    s.append("| " + " | ".join(hdr) + " |")
    s.append("|" + "---|" * len(hdr))
    for dname, dm in out["datasets"].items():
        tc = dm["token_counts"]
        rc = dm["registry_checks"]
        if dname == "PI":
            chk = f"D30N={rc['D30N']}, N88D={rc['N88D']}, both={rc['D30N_and_N88D']}; G48V={rc['G48V']}, I54V={rc['I54V']}, V82A={rc['V82A']}, triple={rc['G48V_I54V_V82A']}"
        elif dname == "NRTI":
            chk = f"M41L={rc['M41L']}, T215Y={rc['T215Y']}, both={rc['M41L_and_T215Y']}; L210W={rc['L210W']}, triple={rc['M41L_L210W_T215Y']}"
        else:
            chk = f"K103N={rc['K103N']}, Y181C={rc['Y181C']}, G190A={rc['G190A']}, L100I={rc['L100I']}, H221Y={rc['H221Y']}"
        dup = dm["duplicate_summary_protein"]
        s.append("| " + " | ".join([
            dname, _f(dm["M"]), _f(dm["L"]), _f(tc["dash_consensus"]), _f(tc["dot_unsequenced"]),
            _f(tc["single_aa"]), _f(tc["multi_aa_mixture"]), f"{dup['n_unique']:,}/{dm['M']:,}", chk
        ]) + " |")
    s.append("")

    s.append("**Descriptive `CompMutList` context** (most frequent co-occurring mutation pairs/triples, ≥20 occurrences): ")
    ctx_parts = []
    for dname, dm in out["datasets"].items():
        tp = ", ".join(f"{'+'.join(x['pair'])} ({x['count']})" for x in dm["compmutlist_top_pairs"][:3])
        tt = ", ".join(f"{'+'.join(x['triple'])} ({x['count']})" for x in dm["compmutlist_top_triples"][:2])
        ctx_parts.append(f"**{dname}** pairs: {tp}; triples: {tt}")
    s.append("; ".join(ctx_parts) + ".\n")

    s.append("## 2. Inflation by order, encoding, and deconfounding treatment\n")
    s.append("Every scan uses `Topology.window(k, L-1)` (all k-tuples across the protein). Note that "
             "`g2` measures k-way association in the sampled therapy-selected isolates—which includes both "
             "shared subtype/clonal phylogeny and therapy-driven co-selection. Under `onehot`, biallelic "
             "positions emit two complementary channels (doubling candidate counts per biallelic site). "
             "Clade strata are derived via `strata_from_clades` on the consensus-mapped AA alignment. "
             "The `twin λq95 (Bonf)` column uses pure `res.twins(n_twins=8)` defaults "
             "(`search=\"staged\"`, M7.6e shift-only widening at k = 2).\n")

    hdr2 = ["dataset", "red.", "subset", "strata (counted)", "k", "M", "n_eval", "testable", "λgc", "λq95", "rej 5% asym/exact", "Bonf asym/exact (idx)", "twin λq95 (Bonf)"]
    s.append("| " + " | ".join(hdr2) + " |")
    s.append("|" + "---|" * len(hdr2))
    for r in out["records"]:
        testable = 1.0 - r["frac_unidentifiable"] if r.get("frac_unidentifiable") is not None else None
        lgc = ("≥" if r.get("lambda_gc_censored") else "") + _f(r.get("lambda_gc"))
        lq95 = ("≥" if r.get("lambda_q95_censored") else "") + _f(r.get("lambda_q95"))
        ra = _f(r.get("rej_asym_5pct"))
        re = _f(r.get("rej_exact_5pct"))
        ba = _f(r.get("n_bonferroni_asym")) + ("+" if r.get("bonferroni_truncated") else "")
        be = _f(r.get("n_bonferroni_exact"))
        bi = _f(r.get("n_bonferroni_index"))
        tw_cell = f"{_f(r.get('twin_pooled_lambda_q95'))} ({_f(r.get('n_bonferroni_twin'))})" if r.get("twin_pooled_lambda_q95") is not None else "–"
        s.append("| " + " | ".join([
            r["dataset"], r["reduction"], r["subset"], f"{r['strata']} ({r['n_strata_counted']})",
            str(r["k"]), _f(r["M"]), _f(r["n_evaluated"]), _f(testable), lgc, lq95,
            f"{ra} / {re}", f"{ba} / {be} ({bi})", tw_cell
        ]) + " |")
    s.append("")

    tw_recs = [r for r in out["records"] if r.get("twin_mode") or r.get("twin_pooled_n") is not None]
    if tw_recs:
        s.append("### 2b. Twins calibration: pure defaults (primary) vs legacy overrides (secondary comparison)\n")
        s.append("Pure `res.twins(n_twins=8)` defaults (`search=\"staged\"`, shift-only widening at k = 2) are the "
                 "recommended setting and drive `twin λq95 (Bonf)` and Section 3 below. The legacy overrides "
                 "(`min_shift=1, max_shift=L, exclude_targets=False, widen=True`) loosen k = 2 MAF matching and "
                 "were shown to be anti-conservative on HIVdb pre-specified nulls (`validation/results/hivdb_twins.md`: "
                 "4/9 calibrated at k = 2 vs 9/9 under pure defaults); they are kept here strictly as a secondary "
                 "comparison. Because scan hits are selected (`selected=True`), aggregate `p_rank` is withheld by design.\n")
        hdr2b = ["dataset", "k", "n_hits", "arm", "twins/hit (shortfall)", "tol %", "z_rank", "pooled λq95", "twin Bonf (rate)", "twin 5% hits"]
        s.append("| " + " | ".join(hdr2b) + " |")
        s.append("|" + "---|" * len(hdr2b))
        for r in tw_recs:
            tol_pct = f"{100.0 * r['twin_widen_tol_frac']:.1f}%" if r.get("twin_widen_tol_frac") is not None else "–"
            sf_str = f"{_f(r.get('twin_mean_n_found'))} ({_f(r.get('twin_shortfall_hits'))}/{_f(r.get('n_retained'))})"
            bf_str = f"{_f(r.get('n_bonferroni_twin'))} ({_f(r.get('twin_bonf_frac'))})" if r.get("twin_bonf_frac") is not None else _f(r.get("n_bonferroni_twin"))
            s.append("| " + " | ".join([
                r["dataset"], str(r["k"]), _f(r.get("n_retained")), "`defaults` (primary)",
                sf_str, tol_pct, _f(r.get("twin_z_rank")), _f(r.get("twin_pooled_lambda_q95")),
                bf_str, _f(r.get("twin_rej_5pct_hits"))
            ]) + " |")
            ov = r.get("twins_overrides_secondary")
            if isinstance(ov, dict):
                ov_tol = f"{100.0 * ov['widen_tol_frac']:.1f}%" if ov.get("widen_tol_frac") is not None else "–"
                ov_sf = f"{_f(ov.get('mean_n_found'))} ({_f(ov.get('shortfall_hits'))}/{_f(r.get('n_retained'))})"
                ov_bf = f"{_f(ov.get('n_bonferroni_twin'))} ({_f(ov.get('bonf_frac'))})" if ov.get("bonf_frac") is not None else _f(ov.get("n_bonferroni_twin"))
                s.append("| " + " | ".join([
                    r["dataset"], str(r["k"]), _f(r.get("n_retained")), "`overrides` (secondary, not recommended)",
                    ov_sf, ov_tol, _f(ov.get("z_rank")), _f(ov.get("pooled_lambda_q95")),
                    ov_bf, _f(ov.get("rej_5pct_hits"))
                ]) + " |")
        s.append("")

    s.append("## 3. Recovery of textbook resistance pairs and triples\n")
    s.append("Comparison of curated textbook resistance combinations across plain, clade-stratified (`clade_8`), "
             "twins-rescaled (pure `res.twins(n_twins=8)` defaults: `search=\"staged\"`, shift-only widening at k = 2), `mix_as_missing`, "
             "and residue-specific `onehot`. Ranks are within the retained hit list (`–` if not retained above the "
             "Bonferroni threshold, though G² and p-values are still computed directly via `annotate_columns`/`annotate_strata`).\n")

    hdr3 = ["dataset", "combination", "k", "encoding / strata", "rank", "G²", "z", "m_comp / n_inf", "log10 p_bonf (asym / exact / twin)", "survives Bonf (asym / exact / twin)"]
    s.append("| " + " | ".join(hdr3) + " |")
    s.append("|" + "---|" * len(hdr3))
    for r in out["records"]:
        tlist = r.get("textbook_hits")
        if not tlist:
            continue
        if r["subset"] == "dedup":
            continue
        if r["strata"] == "clade_16":
            continue
        tag = f"{r['reduction']}:{r['subset']}/{r['strata']}"
        for th in tlist:
            if not th.get("valid"):
                s.append("| " + " | ".join([r["dataset"], th["name"], str(r["k"]), tag, "–", "–", "–", "filtered", "–", "no"]) + " |")
                continue
            mn = str(th["m_complete"]) if th.get("m_complete") is not None else f"n_inf={th['n_informative']}"
            pstr = f"{_f(th['log10_p_bonf'])} / {_f(th['log10_p_exact_bonf'])} / {_f(th.get('log10_p_twin_bonf'))}"
            sstr = f"{_f(th['survives_bonf_asym'])} / {_f(th['survives_bonf_exact'])} / {_f(th.get('survives_bonf_twin'))}"
            s.append("| " + " | ".join([
                r["dataset"], th["name"], str(r["k"]), tag,
                str(th["rank_in_hits"]) if th["rank_in_hits"] is not None else "–",
                _f(th["g2"]), _f(th["z"]), mn, pstr, sstr
            ]) + " |")
    s.append("")

    s.append("## 4. Pairwise co-selection vs genuine pure 3-way terms\n")
    s.append("At k = 3, `g2` tests whether the 3-way log-linear interaction exceeds what all three pairwise margins "
             "imply. A strong pairwise resistance cluster can therefore have massive k = 2 `G²` yet weak or zero "
             "pure 3-way `G²`—or a genuine positive/negative 3-way term on top of pairwise co-selection.\n")
    hdr4 = ["dataset", "triple", "strata", "pair 1 G² (z)", "pair 2 G² (z)", "pair 3 G² (z)", "triple G² (z)", "log10 p_bonf (asym/exact)", "pure 3-way?"]
    s.append("| " + " | ".join(hdr4) + " |")
    s.append("|" + "---|" * len(hdr4))
    for dname, blocks in out["pairwise_vs_threeway"].items():
        for st_name, trows in blocks.items():
            for tr in trows:
                if not tr.get("valid"):
                    continue
                pcells = [f"{p['pair']}: {_f(p['g2'])} ({_f(p['z'])})" for p in tr["pairs"]]
                verdict = "yes (exact)" if tr["pure_3way_bonf_exact"] else ("asym only" if tr["pure_3way_bonf_asym"] else "no (pairwise only)")
                s.append("| " + " | ".join([
                    dname, tr["name"], st_name, *pcells,
                    f"{_f(tr['triple_g2'])} ({_f(tr['triple_z'])})",
                    f"{_f(tr['triple_log10_p_bonf'])} / {_f(tr['triple_log10_p_exact_bonf'])}",
                    verdict
                ]) + " |")
    s.append("")

    s.append("## 5. Cautionary example: stratifying on downstream resistance phenotype\n")
    s.append("Conditioning on a phenotype (such as drug fold-change resistance ≥ 3×) that lies downstream of the "
             "interacting resistance mutations is **not** a valid deconfounder (STATISTICS.md): it conditions on a "
             "collider/descendant, distorting or attenuating real therapy-selected interactions (or inducing spurious "
             "ones within strata).\n")
    hdr5 = ["dataset", "drug (≥3x)", "M (res/susc)", "k", "target", "unstratified G² (log10 p_bonf)", "downstream-stratified G² (log10 p_bonf)"]
    s.append("| " + " | ".join(hdr5) + " |")
    s.append("|" + "---|" * len(hdr5))
    for c in out["cautionary_downstream"]:
        u_map = {t["name"]: t for t in c["unstratified"].get("textbook_hits", [])}
        st_map = {t["name"]: t for t in c["stratified_downstream"].get("textbook_hits", [])}
        for tname, tu in u_map.items():
            ts = st_map.get(tname, {})
            if not tu.get("valid"):
                continue
            s.append("| " + " | ".join([
                c["dataset"], f"{c['drug']} ≥{c['threshold']}", f"{c['M_nonNA']} ({c['n_resistant']}/{c['n_susceptible']})",
                str(c["k"]), tname,
                f"{_f(tu.get('g2'))} ({_f(tu.get('log10_p_bonf'))})",
                f"{_f(ts.get('g2'))} ({_f(ts.get('log10_p_bonf'))})",
            ]) + " |")
    s.append("")

    s.append("## 6. Top k=3 / k=4 hits (plain vs clade_8) and conclusions\n")
    for dname in [d for d, _ in DATASETS if d in out["datasets"]]:
        for k_show in (3, 4):
            r_pl = next((r for r in out["records"] if r["dataset"] == dname and r["reduction"] == "native"
                         and r["subset"] == "mix_as_mutant" and r["strata"] == "none" and r["k"] == k_show), None)
            r_cl = next((r for r in out["records"] if r["dataset"] == dname and r["reduction"] == "native"
                         and r["subset"] == "mix_as_mutant" and r["strata"] == "clade_8" and r["k"] == k_show), None)
            if r_pl and r_pl.get("top_hits"):
                top_pl = "; ".join(f"{'+'.join(f'P{p}' for p in h['positions_1idx'])} ({_f(h['g2'])}, z={_f(h['z'])})"
                                   for h in r_pl["top_hits"][:5])
                top_cl = "; ".join(f"{'+'.join(f'P{p}' for p in h['positions_1idx'])} ({_f(h['g2'])}, z={_f(h['z'])})"
                                   for h in r_cl["top_hits"][:5]) if (r_cl and r_cl.get("top_hits")) else "none"
                s.append(f"- **{dname} k={k_show}:** plain top-5: {top_pl}; `clade_8` top-5: {top_cl}.\n")

    s.append("## 7. Limitations and what could not be determined\n")
    s.append("- **No subtype or treatment covariates:** The HIVdb flat files do not report viral subtype or exact "
             "patient treatment history, so `strata_from_clades` (identity clusters on the protein alignment) is the "
             "only phylogeny/subtype proxy available; shared ancestry within each clade remains.\n"
             "- **Twins scope:** `hivdb.py` runs twins only on unstratified `complete_case` scan hits (`selected=True`, "
             "where aggregate `p_rank` is withheld by design). Stratified complete-case twins (`clade_8` / `clade_16`) "
             "and 18-design pre-specified null calibration are covered in `validation/hivdb_twins.py` "
             "(`validation/results/hivdb_twins.md`).\n"
             "- **Twins geometry on short proteins:** Pure `res.twins(n_twins=8)` defaults (`search=\"staged\"`) "
             "handle short-protein `Window(k, L-1)` geometry automatically via `min_shift` fallback while keeping "
             "`widen=\"auto\"` shift-only at k = 2. The legacy overrides (`min_shift=1, max_shift=L, "
             "exclude_targets=False, widen=True`) loosen k = 2 MAF matching and were shown to be anti-conservative "
             "on HIVdb nulls (`validation/results/hivdb_twins.md`), so they are no longer recommended and are "
             "retained in §2b solely as a secondary comparison.\n")
    return "\n".join(s) + "\n"


if __name__ == "__main__":
    main()
