#!/usr/bin/env python
"""Follow-up validation: k = 3 and k = 4 binding-site dependencies with mixture removed.

Follows up on validation/binding_k34.py without modifying it or its result files.
Answers one question: does any k = 3 or k = 4 dependency survive once the motif+background
read mixture is removed by applying the SAME motif-score threshold to BOTH groups
(bound and unbound)?

Parts:
  Part A: Reproduce the original unthresholded binding_k34.py real-data scans,
          mixture-null q99, and motif-only fg checks (same seed & settings). Build the
          per-library 2x2 cross-tabulation of (exceeds mix_q99) x (motif-only verified),
          list hits passing both, and reconcile Section 4 vs Section 8 counts.
  Part B: Primary analysis with BOTH groups restricted to score >= 0.5 * max_score,
          plus sensitivity analysis at >= 0.7 * max_score:
            1. Contrast scans at k = 3 and k = 4 (discovery & replicate), exact Bonf.
            2. Rebuilt G1 (null calibration), G2 (planted recovery), G3 (lower-order null).
            3. Restricted pure-additive mixture simulation -> Gate G7 (<= 1.0 mean call
               per simulated scan per library and order).
            4. hgsse.hits.verify (dominant-pair + omnibus) on discovery calls.
            5. Westfall-Young permutation threshold (fwer="permutation", n_perm=1000,
               wy_depth large enough that every Bonf call gets a permutation p-value).
  Part C: Report the source of the 20,000 bound-read cap in HT-SELEX and record HGSSE's
          device="auto" choice and reason for every scan.

Candidate rule (strict, on restricted reads):
  1. exact-Bonferroni call in the discovery library;
  2. beyond lower order (|z_disc| > G3 z_q99) AND passes both hgsse.hits.verify checks;
  3. same sign and Bonferroni-significant (over the hits tested) in an independent
     replicate library (CTCF/MAX are consistency only, never candidates);
  4. |z_disc| > restricted mixture simulation's 99th percentile;
  5. its library and order pass G1, G3, and G7 on the same threshold.

Run from repository root:
    .venv/bin/python validation/binding_k34_followup.py --quick
    .venv/bin/python validation/binding_k34_followup.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import warnings
from collections import Counter, defaultdict

import numpy as np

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
import binding_k34 as bk  # noqa: E402
import selex_replicates as sr  # noqa: E402

ALPHA = bk.ALPHA
LOG05 = bk.LOG05
Z_80 = bk.Z_80
MIN_MAF = bk.MIN_MAF
FLANK = bk.FLANK
TOP_K_CAP = bk.TOP_K_CAP
MAX_LOG10_P_BONF_RETAIN = bk.MAX_LOG10_P_BONF_RETAIN
MAX_THREADS = bk.MAX_THREADS
BASE_ALPH = bk.BASE_ALPH
RESULTS_DIR = bk.RESULTS_DIR
ORIG_JSON_PATH = os.path.join(RESULTS_DIR, "binding_k34.json")


# ---------------------------------------------------------------------------
# Helpers: PWM scoring, locked scanning, Part C depth check
# ---------------------------------------------------------------------------
def get_dataset_pwm_lo(d: dict) -> np.ndarray:
    """Return the exact PWM log-odds matrix used by binding_k34.py for dataset d."""
    if "_pwm_lo" in d:
        return d["_pwm_lo"]
    if d["source"] == "ht_selex":
        with open(os.path.join(bk.SELEX_DIR, d["disc_lib"], "truth.json")) as f:
            tr = json.load(f)
        lo = sr.pwm_logodds(np.asarray(tr["pwms"][-1], dtype=np.float64))
    elif d["source"] == "selex_ctcf_max_jolma2013":
        fg_d_raw = bk.read_fastq_seqs(os.path.join(bk.CTCF_MAX_DIR, d["disc_lib"]))
        seed_lo = sr.pwm_logodds(bk.seed_pwm(d["consensus"], 0.85), pseudo=0.0)
        fg_d_u = hs.collapse_duplicates(bk.filter_acgt(fg_d_raw)).unique
        lo, _ = bk.refine_pwm_one_round(fg_d_u, seed_lo, score_frac=0.6, pseudo=0.01)
    elif d["source"] == "rbns_encode_rbfox2":
        lo = sr.pwm_logodds(bk.seed_pwm("TGCATG", 0.85), pseudo=0.0)
    else:
        raise ValueError(f"Unknown dataset source: {d['source']}")
    d["_pwm_lo"] = lo
    return lo


def score_anchored_codes(codes: np.ndarray, lo: np.ndarray) -> np.ndarray:
    """Score the core motif window [FLANK : FLANK + w] of anchored uint8 codes."""
    if codes.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    w = lo.shape[0]
    C = np.asarray(codes, dtype=np.int64)
    return lo[np.arange(w), C[:, FLANK:FLANK + w]].sum(axis=1)


def score_anchored_windows(seqs: list[str], lo: np.ndarray) -> np.ndarray:
    """Score the core motif window of anchored ACGT strings."""
    if not seqs:
        return np.zeros(0, dtype=np.float64)
    return score_anchored_codes(bk.encode_dna_codes(seqs), lo)


def _add_reason(counter_dict: dict, reason: str | None) -> None:
    key = str(reason) if reason is not None else "none"
    counter_dict[key] = counter_dict.get(key, 0) + 1


def run_scan_followup(
    ds,
    topo,
    *,
    device_req: str,
    n_threads: int,
    histogram: bool = False,
    contrast=None,
    reference=None,
    top_k: int = TOP_K_CAP,
    max_log10_p_bonf=None,
    exact_p: bool = True,
    fwer: str | None = None,
    n_perm: int | None = None,
    perm_seed: int | None = None,
    wy_depth: int | None = None,
    timing_sink: dict | None = None,
):
    """Run hgsse.scan with device=device_req (no forced GPU) and gpu.lock if CUDA is picked."""
    dev_pred, _ = bk.select_device(
        device_req,
        topology=topo,
        L=int(ds.L),
        c=int(ds.c),
        M=int(ds.M),
        metric="g2",
        histogram=histogram,
        n_threads=n_threads,
        contrast=(contrast is not None),
        sample_strata_counted=(2 if contrast is not None else None),
        complete_case=False,
        warn=False,
    )
    use_cuda = (dev_pred == "cuda")
    t0 = time.perf_counter()
    with bk.gpu_lock_if_cuda(use_cuda) as lock_wait:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kw = dict(
                metric="g2",
                top_k=top_k,
                histogram=histogram,
                device=device_req,
                n_threads=n_threads,
                exact_p=exact_p,
                max_log10_p_bonf=max_log10_p_bonf,
            )
            if contrast is not None:
                kw["contrast"] = contrast
                if reference is not None:
                    kw["reference"] = reference
            if fwer is not None:
                kw["fwer"] = fwer
                kw["n_perm"] = n_perm
                kw["perm_seed"] = perm_seed
                kw["wy_depth"] = wy_depth
            res = hgsse.scan(ds, topo, **kw)
    elapsed = time.perf_counter() - t0
    if timing_sink is not None:
        timing_sink["n_scans"] = timing_sink.get("n_scans", 0) + 1
        timing_sink["scan_seconds"] = timing_sink.get("scan_seconds", 0.0) + elapsed
        timing_sink["gpu_lock_wait_seconds"] = timing_sink.get("gpu_lock_wait_seconds", 0.0) + lock_wait
        if res.device == "cuda":
            timing_sink["n_cuda_scans"] = timing_sink.get("n_cuda_scans", 0) + 1
        timing_sink.setdefault("device_reasons", {})
        _add_reason(timing_sink["device_reasons"], res.device_reason)
        if fwer == "permutation" and res.wy is not None:
            timing_sink["n_wy_scans"] = timing_sink.get("n_wy_scans", 0) + 1
            timing_sink["wy_seconds"] = timing_sink.get("wy_seconds", 0.0) + elapsed
            if res.wy.device == "cuda":
                timing_sink["n_wy_cuda_scans"] = timing_sink.get("n_wy_cuda_scans", 0) + 1
            timing_sink.setdefault("wy_device_reasons", {})
            _add_reason(timing_sink["wy_device_reasons"], res.wy.device_reason)
    return res, elapsed, lock_wait


def inspect_selex_depth_part_c(selex_ds: list[dict]) -> dict:
    """Inspect actual FASTA record counts on disk across /home/oliver/data/selex."""
    fg_counts = []
    bg_counts = []
    for entry in sorted(os.listdir(bk.SELEX_DIR)):
        p_fg = os.path.join(bk.SELEX_DIR, entry, "fg.fa")
        p_bg = os.path.join(bk.SELEX_DIR, entry, "bg.fa")
        if os.path.exists(p_fg):
            with open(p_fg) as f:
                fg_counts.append(sum(1 for ln in f if ln.startswith(">")))
        if os.path.exists(p_bg):
            with open(p_bg) as f:
                bg_counts.append(sum(1 for ln in f if ln.startswith(">")))
    selected_counts = []
    for d in selex_ds:
        p_fg_d = os.path.join(bk.SELEX_DIR, d["disc_lib"], "fg.fa")
        p_bg_d = os.path.join(bk.SELEX_DIR, d["disc_lib"], "bg.fa")
        p_fg_r = os.path.join(bk.SELEX_DIR, d["rep_lib"], "fg.fa")
        p_bg_r = os.path.join(bk.SELEX_DIR, d["rep_lib"], "bg.fa")
        selected_counts.append(dict(
            dataset=d["name"],
            disc_lib=d["disc_lib"],
            rep_lib=d["rep_lib"],
            fg_disc_on_disk=sum(1 for ln in open(p_fg_d) if ln.startswith(">")),
            bg_disc_on_disk=sum(1 for ln in open(p_bg_d) if ln.startswith(">")),
            fg_rep_on_disk=sum(1 for ln in open(p_fg_r) if ln.startswith(">")),
            bg_rep_on_disk=sum(1 for ln in open(p_bg_r) if ln.startswith(">")),
        ))
    fg_max = max(fg_counts) if fg_counts else 0
    bg_max = max(bg_counts) if bg_counts else 0
    return dict(
        selex_dir=bk.SELEX_DIR,
        n_dirs_with_fg=len(fg_counts),
        fg_min=min(fg_counts) if fg_counts else 0,
        fg_max=fg_max,
        n_dirs_at_20000_fg=sum(1 for c in fg_counts if c == 20000),
        n_dirs_with_bg=len(bg_counts),
        bg_min=min(bg_counts) if bg_counts else 0,
        bg_max=bg_max,
        selected_libraries=selected_counts,
        conclusion=(
            "The 20,000 bound-read cap comes from the upstream fg.fa files in "
            f"{bk.SELEX_DIR} (max={fg_max:,} across {len(fg_counts)} directories; "
            f"{sum(1 for c in fg_counts if c == 20000)} directories hold exactly 20,000), "
            "NOT from validation/binding_k34.py. bg.fa files hold up to "
            f"{bg_max:,} reads and all available reads were used."
        ),
        other_limits_note=(
            "CTCF/MAX loaders in binding_k34.py read all FASTQ reads with no cap. "
            "RBFOX2 loader caps streaming at 500,000 reads/file (100,000 quick) and "
            "150,000 unique reads/group (40,000 quick); left unchanged to keep the same "
            "read sets as the original run."
        ),
    )


def _group_candidates(records: list[dict]) -> list[dict]:
    """Group allele-channel candidate records sharing (library, k, sorted positions_rel_motif)."""
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        key = (r["library"], int(r["k"]), tuple(sorted(int(x) for x in r["positions_rel_motif"])))
        buckets[key].append(r)
    grouped = []
    for (lib, k, pos_rel), recs in sorted(buckets.items()):
        recs_s = sorted(recs, key=lambda x: -abs(x["z_disc"] if x["z_disc"] is not None else 0.0))
        grouped.append(dict(
            library=lib,
            k=k,
            positions_rel_motif=list(pos_rel),
            n_allele_hits=len(recs_s),
            best_abs_z_disc=round(max(abs(r["z_disc"]) for r in recs_s if r["z_disc"] is not None), 4),
            hits=[
                dict(
                    letters=r["letters"],
                    sign=r["sign"],
                    theta_diff_disc=r["theta_diff_disc"],
                    theta_diff_rep=r["theta_diff_rep"],
                    z_disc=r["z_disc"],
                    z_rep=r["z_rep"],
                    log10_p_exact_disc=r["log10_p_exact_disc"],
                    log10_p_exact_rep=r["log10_p_exact_rep"],
                    log10_p_wy=r.get("log10_p_wy"),
                    p_wy=r.get("p_wy"),
                )
                for r in recs_s
            ],
        ))
    return grouped


def _mk_2x2(recs: list[dict]) -> dict:
    bp = sum(1 for r in recs if r["exceeds_mix_q99"] and r["motif_only_verified_both"])
    mx = sum(1 for r in recs if r["exceeds_mix_q99"] and not r["motif_only_verified_both"])
    mo = sum(1 for r in recs if (not r["exceeds_mix_q99"]) and r["motif_only_verified_both"])
    ne = sum(1 for r in recs if (not r["exceeds_mix_q99"]) and (not r["motif_only_verified_both"]))
    return dict(both_pass=bp, mix_only=mx, motif_only=mo, neither=ne, total=len(recs))


# ---------------------------------------------------------------------------
# Part A: Cross-tabulate original binding_k34.py hits (no threshold change)
# ---------------------------------------------------------------------------
def run_part_a(
    datasets: list[dict],
    *,
    seed: int,
    device_req: str,
    n_threads: int,
    n_g3_sims: int,
    n_mix_sims: int,
    n_verify_boot: int,
    quick: bool,
    timing_sink: dict,
    log,
) -> dict:
    log("\n==================== PART A: CROSS-TABULATE ORIGINAL HITS ====================")
    ks = (3, 4)
    bases_arr = np.array(list(BASE_ALPH), dtype="S1")

    all_hit_records = []
    extra_s4_records = []
    per_lib_rows = []
    sec8_checks = []

    orig_sec8_map = {}
    orig_s4_map = {}
    can_compare_orig = (not quick) and (seed == 20261220) and os.path.exists(ORIG_JSON_PATH)
    if can_compare_orig:
        with open(ORIG_JSON_PATH) as f:
            orig_j = json.load(f)
        for mr in orig_j.get("mixture_diagnostics", []):
            orig_sec8_map[(mr["dataset"], int(mr["k"]))] = mr
        for gr in orig_j.get("g4_rows", []):
            orig_s4_map[(gr["dataset"], int(gr["k"]))] = gr

    for d in datasets:
        name = d["name"]
        L = d["window_L"]
        fg_seqs = d["fg_disc"]
        bg_seqs = d["bg_disc"]
        fg_codes = bk.encode_dna_codes(fg_seqs)
        bg_codes = bk.encode_dna_codes(bg_seqs)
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

        # Fit lower-order all-pairs model identically to binding_k34.py
        t_fit = time.perf_counter()
        lo_model = bk._fit_logistic_lo(con_codes, labels_real, mode="all_pairs", reg=1e-3, maxiter=200)
        eta_bg_no_b0 = bk._eval_logistic_eta(lo_model, bg_codes, include_intercept=False)
        target_p = float(np.clip(len(fg_seqs) / (len(fg_seqs) + len(bg_seqs)), 0.15, 0.35))
        b0_tp = bk._calibrate_intercept(eta_bg_no_b0, target_p)
        b0_cap = math.log(0.80 / 0.20) - float(np.quantile(eta_bg_no_b0, 0.99))
        b0_star = min(b0_tp, b0_cap)
        p_bg_null = bk._sigmoid(b0_star + eta_bg_no_b0)
        timing_sink["fit_seconds"] += time.perf_counter() - t_fit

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

        # EM pure-additive mixture fit identically to binding_k34.py
        init_pi = d["fg_disc_stats"]["n_score_ge_05"] / max(d["fg_disc_stats"]["n_anchored"], 1)
        em_pi, em_p_mot = bk._fit_additive_mixture_em(fg_codes, bg_codes, init_pi=init_pi, n_iter=15)
        fg_ge05_mask = np.asarray(d["fg_disc_ge05_mask"], dtype=bool)
        n_fg_ge05 = int(np.sum(fg_ge05_mask))
        fg_motif_char = fg_char[fg_ge05_mask] if n_fg_ge05 >= 100 else None
        ds_fg_motif = (
            hgsse.Dataset.from_numpy(fg_motif_char, alphabet="DNA", reduction="onehot",
                                     missing="error", min_maf=MIN_MAF, compact=False)
            if fg_motif_char is not None else None
        )

        for k in ks:
            topo = hgsse.Topology.window(k, L - 1)
            # Reproduce G3 z_thr_99 and mean_calls identically
            g3_calls = []
            g3_max_z = []
            for r_i in range(n_g3_sims):
                rng_r = np.random.default_rng(bk.det_seed(seed, name, "G3_unsat", k, r_i))
                y_sim = (rng_r.random(len(bg_seqs)) < p_bg_null).astype(np.int64)
                res_s, _, _ = run_scan_followup(
                    ds_bg, topo, device_req=device_req, n_threads=n_threads,
                    histogram=False, contrast=y_sim, reference=0,
                    max_log10_p_bonf=MAX_LOG10_P_BONF_RETAIN, timing_sink=timing_sink,
                )
                hs_i = res_s.hits
                if len(hs_i):
                    nc = int((np.asarray(hs_i["log10_p_exact_bonf"]) <= LOG05).sum())
                    az = np.abs(np.asarray(hs_i["z_contrast"], dtype=float))
                    az = az[np.isfinite(az)]
                    mz = float(az.max()) if az.size else 0.0
                else:
                    nc, mz = 0, 0.0
                g3_calls.append(nc)
                g3_max_z.append(mz)
            z_thr_99 = float(np.quantile(g3_max_z, 0.99)) if g3_max_z else 0.0
            g3_mean_calls = float(np.mean(g3_calls)) if g3_calls else 0.0
            orig_g3_passed = (g3_mean_calls <= 1.0)

            # Real-data discovery scan
            res_r, _, _ = run_scan_followup(
                ds_con, topo, device_req=device_req, n_threads=n_threads,
                histogram=True, contrast=labels_real, reference=0,
                max_log10_p_bonf=MAX_LOG10_P_BONF_RETAIN, timing_sink=timing_sink,
            )
            hr_real = res_r.hits
            if len(hr_real):
                m_call = np.asarray(hr_real["log10_p_exact_bonf"]) <= LOG05
                zc_all = np.asarray(hr_real["z_contrast"], dtype=float)
                m_beyond = m_call & np.isfinite(zc_all) & (np.abs(zc_all) > z_thr_99)
            else:
                m_call = np.zeros(0, dtype=bool)
                m_beyond = np.zeros(0, dtype=bool)

            t_v = time.perf_counter()
            ver = bk.verify_hit_subset(
                hr_real, m_call, fg_char, ds_fg,
                n_boot=n_verify_boot, seed=bk.det_seed(seed, name, "real_ver", k),
                priority_mask=m_beyond,
            )
            timing_sink["verify_seconds"] += time.perf_counter() - t_v
            both_set = set(ver["both_pass_orig_idx"])
            beyond_idx = [int(i) for i in np.flatnonzero(m_beyond)]
            beyond_ver_idx = [i for i in beyond_idx if i in both_set]

            # MIX null identically to binding_k34.py
            mix_calls = []
            mix_max_z = []
            for r_i in range(n_mix_sims):
                rng_mx = np.random.default_rng(bk.det_seed(seed, name, "MIX_null", k, r_i))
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
                res_mx, _, _ = run_scan_followup(
                    ds_mx, topo, device_req=device_req, n_threads=n_threads,
                    histogram=False, contrast=labels_real, reference=0,
                    max_log10_p_bonf=MAX_LOG10_P_BONF_RETAIN, timing_sink=timing_sink,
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

            sec8_recs = []
            extra_recs = []
            n_rep_all = 0
            n_rep_ver_s4 = 0
            if beyond_idx and has_rep:
                cols_b = np.ascontiguousarray(np.asarray(hr_real.columns)[beyond_idx], dtype=np.int64)
                loci_b = np.asarray(hr_real.loci)[beyond_idx]
                zs_disc = np.asarray(hr_real["z_contrast"], dtype=float)[beyond_idx]
                td_disc = np.asarray(hr_real["theta_diff"], dtype=float)[beyond_idx]
                lp_disc = np.asarray(hr_real["log10_p_exact"], dtype=float)[beyond_idx]
                an_rep = cs_rep[k].annotate(cols_b, exact=True, n_threads=n_threads)
                z_rep = np.asarray(an_rep["z_contrast"], dtype=float)
                td_rep = np.asarray(an_rep["theta_diff"], dtype=float)
                lp_rep = np.asarray(an_rep["log10_p_exact"], dtype=float)
                thr_rep_all = math.log10(ALPHA / len(beyond_idx))
                thr_rep_ver = math.log10(ALPHA / len(beyond_ver_idx)) if beyond_ver_idx else None

                for j_h, orig_i in enumerate(beyond_idx):
                    is_v = orig_i in both_set
                    same_sgn = bool(np.isfinite(z_rep[j_h]) and (z_rep[j_h] * zs_disc[j_h] > 0))
                    reped_all = bool(same_sgn and np.isfinite(lp_rep[j_h]) and lp_rep[j_h] < thr_rep_all)
                    reped_ver = bool(is_v and thr_rep_ver is not None and same_sgn
                                     and np.isfinite(lp_rep[j_h]) and lp_rep[j_h] < thr_rep_ver)
                    n_rep_all += int(reped_all)
                    n_rep_ver_s4 += int(reped_ver)
                    if reped_ver:
                        rec = dict(
                            library=name,
                            k=k,
                            independent=bool(d["independent_replicate"]),
                            in_sec8_subset=bool(reped_all),
                            loci=[int(x) for x in loci_b[j_h]],
                            positions_rel_motif=[int(x) - FLANK for x in loci_b[j_h]],
                            cols=[int(x) for x in cols_b[j_h]],
                            letters=[BASE_ALPH[int(x) % 4] for x in cols_b[j_h]],
                            sign=("+" if zs_disc[j_h] > 0 else "-"),
                            z_disc=round(float(zs_disc[j_h]), 4),
                            z_rep=bk._fl(z_rep[j_h]),
                            theta_diff_disc=bk._fl(td_disc[j_h]),
                            theta_diff_rep=bk._fl(td_rep[j_h]),
                            log10_p_exact_disc=bk._fl(lp_disc[j_h]),
                            log10_p_exact_rep=bk._fl(lp_rep[j_h]),
                            exceeds_mix_q99=bool(abs(zs_disc[j_h]) > mix_z_q99),
                            motif_only_sig_same_sign=False,
                            motif_only_verified_both=False,
                            passes_both_controls=False,
                            orig_g3_passed=bool(orig_g3_passed),
                        )
                        if reped_all:
                            sec8_recs.append(rec)
                        else:
                            extra_recs.append(rec)

            def _apply_motif_only(recs_list: list[dict], ver_seed: int):
                if not recs_list or ds_fg_motif is None:
                    return 0, 0
                cols_mo = np.ascontiguousarray(np.array([r["cols"] for r in recs_list], dtype=np.int64))
                loci_mo = np.ascontiguousarray(np.array([r["loci"] for r in recs_list], dtype=np.int64))
                zs_mo = np.array([r["z_disc"] for r in recs_list], dtype=float)
                an_mo = hcc.annotate_columns(ds_fg_motif, cols_mo, exact=True, n_threads=n_threads)
                lp_mo = np.asarray(an_mo["log10_p_exact"], dtype=float)
                z_mo = np.asarray(an_mo["z"], dtype=float)
                g2_mo = np.asarray(an_mo["g2"], dtype=float)
                valid_cols_mo = np.asarray(ds_fg_motif.col_valid, dtype=bool)[cols_mo].all(axis=1)
                thr_mo = math.log10(ALPHA / max(int(res_r.n_evaluated), 1))
                m_mo_sig = valid_cols_mo & np.isfinite(lp_mo) & (lp_mo <= thr_mo) & np.isfinite(z_mo) & (z_mo * zs_mo > 0)
                for idx_r in range(len(recs_list)):
                    recs_list[idx_r]["motif_only_sig_same_sign"] = bool(m_mo_sig[idx_r])
                n_mo_sig = int(m_mo_sig.sum())
                n_mo_ver = 0
                if n_mo_sig > 0:
                    t_v2 = time.perf_counter()
                    h_mo = hhits.Hits(
                        rank=np.arange(len(cols_mo), dtype=np.int64),
                        loci=loci_mo,
                        columns=cols_mo,
                        score=g2_mo,
                        data={"g2": g2_mo},
                        meta={},
                    )
                    v_mo = bk.verify_hit_subset(
                        h_mo, m_mo_sig, fg_motif_char, ds_fg_motif,
                        n_boot=n_verify_boot, seed=ver_seed,
                    )
                    timing_sink["verify_seconds"] += time.perf_counter() - t_v2
                    mo_both_set = set(v_mo["both_pass_orig_idx"])
                    for idx_r in mo_both_set:
                        recs_list[idx_r]["motif_only_verified_both"] = True
                    n_mo_ver = int(v_mo["n_both_pass_05"])
                for r in recs_list:
                    r["passes_both_controls"] = bool(r["exceeds_mix_q99"] and r["motif_only_verified_both"])
                return n_mo_sig, n_mo_ver

            n_mo_sig_s8, n_mo_ver_s8 = _apply_motif_only(sec8_recs, bk.det_seed(seed, name, "MO_ver", k))
            n_mo_sig_ex, n_mo_ver_ex = _apply_motif_only(extra_recs, bk.det_seed(seed, name, "MO_ver_extra", k))

            all_hit_records.extend(sec8_recs)
            extra_s4_records.extend(extra_recs)

            tbl_s8 = _mk_2x2(sec8_recs)
            tbl_all = _mk_2x2(sec8_recs + extra_recs)
            row = dict(
                library=name,
                k=k,
                independent=bool(d["independent_replicate"]),
                orig_g3_mean_calls=round(g3_mean_calls, 4),
                orig_g3_passed=bool(orig_g3_passed),
                mix_mean_calls=round(float(np.mean(mix_calls)), 3),
                mix_z_q99=round(mix_z_q99, 4),
                n_rep_all_s4=n_rep_all,
                n_rep_ver_s4=n_rep_ver_s4,
                n_rep_ver_s8=len(sec8_recs),
                n_extra_s4_only=len(extra_recs),
                n_s8_gt_mix_q99=sum(1 for r in sec8_recs if r["exceeds_mix_q99"]),
                n_s8_mo_sig=n_mo_sig_s8,
                n_s8_mo_ver=n_mo_ver_s8,
                table_2x2_sec8=tbl_s8,
                n_extra_s4_gt_mix_q99=sum(1 for r in extra_recs if r["exceeds_mix_q99"]),
                n_extra_s4_mo_sig=n_mo_sig_ex,
                n_extra_s4_mo_ver=n_mo_ver_ex,
                n_extra_s4_both_pass=sum(1 for r in extra_recs if r["passes_both_controls"]),
                table_2x2_all_s4=tbl_all,
            )
            per_lib_rows.append(row)

            if can_compare_orig and (name, k) in orig_sec8_map:
                om = orig_sec8_map[(name, k)]
                os4 = orig_s4_map.get((name, k), {})
                diffs = {}
                for field, got, exp in (
                    ("n_rep_ver_s8", len(sec8_recs), om.get("n_rep_ver")),
                    ("n_s8_gt_mix_q99", row["n_s8_gt_mix_q99"], om.get("n_rep_ver_gt_mix_q99")),
                    ("n_s8_mo_sig", n_mo_sig_s8, om.get("motif_only_sig_same_sign")),
                    ("n_s8_mo_ver", n_mo_ver_s8, om.get("motif_only_verified_both")),
                    ("n_rep_ver_s4", n_rep_ver_s4, os4.get("n_replicated_verified")),
                ):
                    if got != exp:
                        diffs[field] = dict(got=got, expected=exp)
                sec8_checks.append(dict(library=name, k=k, matches=(len(diffs) == 0), diffs=diffs))

            log(f"  PartA {name} k={k}: s4_ver={n_rep_ver_s4}, s8_ver={len(sec8_recs)}, "
                f"extra={len(extra_recs)}, 2x2_s8={tbl_s8}, g3_ok={orig_g3_passed}")

    ind_s8 = [r for r in all_hit_records if r["independent"]]
    nonind_s8 = [r for r in all_hit_records if not r["independent"]]
    ind_all = [r for r in all_hit_records + extra_s4_records if r["independent"]]
    both_pass_hits = [r for r in all_hit_records + extra_s4_records if r["passes_both_controls"]]
    both_pass_sec8 = [r for r in all_hit_records if r["passes_both_controls"]]
    all_match_sec8 = (all(c["matches"] for c in sec8_checks) if sec8_checks else None)
    return dict(
        per_library=per_lib_rows,
        totals_sec8_independent=_mk_2x2(ind_s8),
        totals_sec8_non_independent=_mk_2x2(nonind_s8),
        totals_sec8_all=_mk_2x2(all_hit_records),
        totals_all_s4_independent=_mk_2x2(ind_all),
        totals_extra_s4_independent=_mk_2x2([r for r in extra_s4_records if r["independent"]]),
        totals_extra_s4_non_independent=_mk_2x2([r for r in extra_s4_records if not r["independent"]]),
        sec8_comparison_performed=can_compare_orig,
        matches_section_8=all_match_sec8,
        sec8_checks=sec8_checks,
        sec4_vs_sec8_explanation=(
            "In validation/binding_k34.py lines 1665-1678, reped_all used Bonferroni over "
            "len(beyond_idx) while reped_ver used Bonferroni over len(beyond_ver_idx). Only hits "
            "with reped_all=True entered all_rep_records, so Section 8 cross-checked "
            "reped_all & reped_ver (1,549 independent + 743 non-independent), whereas Section 4's "
            "n_replicated_verified counted reped_ver (1,642 independent + 748 non-independent). "
            "Both sets are reported here."
        ),
        hits_passing_both_sec8=both_pass_sec8,
        hits_passing_both_all_s4=both_pass_hits,
        records_sec8=all_hit_records,
        records_extra_s4=extra_s4_records,
    )


# ---------------------------------------------------------------------------
# Part B: Primary (0.5x max) and Sensitivity (0.7x max) with mixture removed
# ---------------------------------------------------------------------------
def _sample_restricted_mixture_fg(
    n_target: int,
    L: int,
    em_pi: float,
    em_p_mot: np.ndarray,
    bg_codes: np.ndarray,
    lo: np.ndarray,
    thr_score: float,
    rng: np.random.Generator,
    max_batches: int = 50,
) -> tuple[np.ndarray, float, int]:
    """Draw n_target reads from em_pi*indep_PWM + (1-em_pi)*bg passing score >= thr_score."""
    kept_chunks = []
    n_kept = 0
    n_drawn = 0
    n_bg = bg_codes.shape[0]
    batch_sz = max(n_target * 2, 1024)
    for _ in range(max_batches):
        if n_kept >= n_target:
            break
        need = n_target - n_kept
        cur_b = max(need * 2, min(batch_sz, 200000))
        is_m = rng.random(cur_b) < em_pi
        n_m = int(np.sum(is_m))
        cand = np.empty((cur_b, L), dtype=np.uint8)
        if n_m > 0:
            for pos_i in range(L):
                cand[is_m, pos_i] = rng.choice(4, size=n_m, p=em_p_mot[pos_i]).astype(np.uint8)
        if cur_b - n_m > 0:
            bg_pick = rng.integers(0, n_bg, size=cur_b - n_m)
            cand[~is_m] = bg_codes[bg_pick]
        sc = score_anchored_codes(cand, lo)
        good = cand[sc >= thr_score]
        n_drawn += cur_b
        if good.shape[0] > 0:
            if good.shape[0] > need:
                good = good[:need]
            kept_chunks.append(good)
            n_kept += int(good.shape[0])
    out = np.vstack(kept_chunks) if kept_chunks else np.zeros((0, L), dtype=np.uint8)
    acc = float(n_kept / n_drawn) if n_drawn > 0 else 0.0
    shortfall = max(n_target - n_kept, 0)
    return out, acc, shortfall


def run_part_b_threshold(
    datasets: list[dict],
    *,
    frac: float,
    tag: str,
    seed: int,
    device_req: str,
    n_threads: int,
    n_g3_sims: int,
    n_g2_plants_per_ds: int,
    n_mix_sims: int,
    n_verify_boot: int,
    n_wy_perm: int,
    quick: bool,
    timing_sink: dict,
    log,
) -> dict:
    log(f"\n==================== PART B ({tag}): BOTH GROUPS >= {frac}x MAX SCORE ====================")
    ks = (3, 4)
    bases_arr = np.array(list(BASE_ALPH), dtype="S1")

    restricted_meta = []
    excluded_libraries = []
    eligible = []

    for d in datasets:
        name = d["name"]
        lo = get_dataset_pwm_lo(d)
        maxsc = float(lo.max(axis=1).sum())
        thr_score = frac * maxsc

        def _restrict(seqs: list[str]) -> list[str]:
            if not seqs:
                return []
            sc = score_anchored_windows(seqs, lo)
            return [s for s, ok in zip(seqs, sc >= thr_score) if ok]

        fg_d_r = _restrict(d["fg_disc"])
        bg_d_r = _restrict(d["bg_disc"])
        fg_r_r = _restrict(d.get("fg_rep", []))
        bg_r_r = _restrict(d.get("bg_rep", []))

        has_orig_rep = (d.get("rep_lib") is not None)
        has_rep_r = has_orig_rep and len(fg_r_r) >= 20 and len(bg_r_r) >= 20
        rep_excl_reason = None
        if has_orig_rep and not has_rep_r:
            rep_excl_reason = f"Replicate below min_group_size=20 after >={frac}x restriction (fg_rep={len(fg_r_r)}, bg_rep={len(bg_r_r)})"

        disc_ok = (len(fg_d_r) >= 20 and len(bg_d_r) >= 20)
        bg_g1_g3_ok = disc_ok and (len(bg_d_r) >= 40)

        rm = dict(
            dataset=name,
            source=d["source"],
            independent_replicate=bool(d["independent_replicate"]),
            frac=frac,
            w=int(lo.shape[0]),
            L=int(d["window_L"]),
            max_score=round(maxsc, 4),
            thr_score=round(thr_score, 4),
            fg_disc_orig=len(d["fg_disc"]),
            fg_disc_rest=len(fg_d_r),
            bg_disc_orig=len(d["bg_disc"]),
            bg_disc_rest=len(bg_d_r),
            fg_rep_orig=len(d.get("fg_rep", [])),
            fg_rep_rest=len(fg_r_r),
            bg_rep_orig=len(d.get("bg_rep", [])),
            bg_rep_rest=len(bg_r_r),
            disc_eligible=disc_ok,
            rep_eligible=has_rep_r,
            g1_g3_eligible=bg_g1_g3_ok,
            rep_excluded_reason=rep_excl_reason,
        )
        restricted_meta.append(rm)

        if not disc_ok:
            reason = f"Discovery below min_group_size=20 after >={frac}x restriction (fg={len(fg_d_r)}, bg={len(bg_d_r)})"
            excluded_libraries.append(dict(dataset=name, scope="full_library", reason=reason))
            log(f"  EXCLUDE {name}: {reason}")
            continue
        if not bg_g1_g3_ok:
            reason = f"Background below 40 after >={frac}x restriction (bg={len(bg_d_r)}); 50/50 G1 split needs >=20/group"
            excluded_libraries.append(dict(dataset=name, scope="G1_and_G3_only", reason=reason))
            log(f"  NOTE {name}: {reason}")
        if rep_excl_reason:
            excluded_libraries.append(dict(dataset=name, scope="replicate_only", reason=rep_excl_reason))
            log(f"  NOTE {name}: {rep_excl_reason}")

        eligible.append(dict(
            d=d, lo=lo, thr_score=thr_score,
            fg_d=fg_d_r, bg_d=bg_d_r, fg_r=fg_r_r, bg_r=bg_r_r,
            has_rep=has_rep_r, bg_g1_g3_ok=bg_g1_g3_ok,
        ))

    # G2 datasets: top 3 eligible HT-SELEX datasets ranked by restricted bg count descending
    selex_elig = [e for e in eligible if e["d"]["source"] == "ht_selex" and e["bg_g1_g3_ok"]]
    selex_elig.sort(key=lambda e: (-len(e["bg_d"]), e["d"]["name"]))
    g2_names = {e["d"]["name"] for e in selex_elig[:3]}

    planning_rows = []
    g1_rows = []
    g2_rows = []
    g3_rows = []
    g3_sat_rows = []
    g3_cal_rows = []
    g7_rows = []
    real_rows = []
    wy_rows = []
    g4_rows = []
    per_lib_g1_ok = {}
    per_lib_g3_ok = {}
    per_lib_g7_ok = {}
    candidate_records = []
    consistent_records = []
    all_hit_evals = []

    for e in eligible:
        d = e["d"]
        name = d["name"]
        lo = e["lo"]
        thr_score = e["thr_score"]
        L = d["window_L"]
        fg_seqs, bg_seqs = e["fg_d"], e["bg_d"]
        log(f"\n  --- [{tag}] {name} (L={L}, fg={len(fg_seqs)}, bg={len(bg_seqs)}, rep={e['has_rep']}, g1g3={e['bg_g1_g3_ok']}) ---")

        fg_codes = bk.encode_dna_codes(fg_seqs)
        bg_codes = bk.encode_dna_codes(bg_seqs)
        con_codes = np.vstack([bg_codes, fg_codes])
        fg_char = np.array([list(s) for s in fg_seqs], dtype="S1")
        bg_char = np.array([list(s) for s in bg_seqs], dtype="S1")
        con_char = np.vstack([bg_char, fg_char])
        labels_r = np.concatenate([np.zeros(len(bg_seqs), dtype=np.int64),
                                   np.ones(len(fg_seqs), dtype=np.int64)])

        ds_fg = hgsse.Dataset.from_numpy(fg_char, alphabet="DNA", reduction="onehot",
                                         missing="error", min_maf=MIN_MAF, compact=False)
        ds_bg = hgsse.Dataset.from_numpy(bg_char, alphabet="DNA", reduction="onehot",
                                         missing="error", min_maf=MIN_MAF, compact=False)
        ds_con = hgsse.Dataset.from_numpy(con_char, alphabet="DNA", reduction="onehot",
                                          missing="error", min_maf=MIN_MAF, compact=False)

        # Tuner summary on restricted background
        mafs = np.minimum(ds_bg.col_freq, 1.0 - ds_bg.col_freq)[ds_bg.col_valid.astype(bool)]
        plan_k = {}
        for k in ks:
            topo = hgsse.Topology.window(k, L - 1)
            tf_est = htuner.testable_fraction(
                ds_bg, topo, n_samples=2000, seed=bk.det_seed(seed, tag, name, "plan", k),
                n_threads=n_threads,
            )
            pw = htuner.power(ds_bg.M, mafs, k, max(int(round(tf_est.n_testable)), 1), alpha=ALPHA)
            plan_k[str(k)] = dict(
                candidates=int(topo.count(ds_bg.L, ds_bg.c)),
                n_testable_est=int(round(tf_est.n_testable)),
                testable_fraction=round(float(tf_est.fraction), 4),
                min_cell_median=round(float(tf_est.min_cell_median), 2),
                eps_detectable=round(float(pw["eps_detectable"]), 5),
                underpowered=bool(pw["underpowered"]),
            )
        planning_rows.append(dict(dataset=name, L=L, n_valid_bg=int(ds_bg.n_valid_cols), orders=plan_k))

        # Replicate contrast dataset if eligible
        cs_rep = {}
        if e["has_rep"]:
            fg_rc = np.array([list(s) for s in e["fg_r"]], dtype="S1")
            bg_rc = np.array([list(s) for s in e["bg_r"]], dtype="S1")
            con_rc = np.vstack([bg_rc, fg_rc])
            labels_rep = np.concatenate([np.zeros(len(e["bg_r"]), dtype=np.int64),
                                         np.ones(len(e["fg_r"]), dtype=np.int64)])
            ds_con_rep = hgsse.Dataset.from_numpy(con_rc, alphabet="DNA", reduction="onehot",
                                                  missing="error", min_maf=MIN_MAF, compact=False)
            for k in ks:
                cs_rep[k] = hcon.build_contrast(labels_rep, ds_con_rep.bits, reference=0, n_threads=n_threads)

        # ---- B.2 G1 & G3 on restricted background (if M_bg >= 40) ----
        z_g3_q99 = {}
        if e["bg_g1_g3_ok"]:
            rng_g1 = np.random.default_rng(bk.det_seed(seed, tag, name, "G1_split"))
            perm_bg = rng_g1.permutation(len(bg_seqs))
            labels_g1 = np.zeros(len(bg_seqs), dtype=np.int64)
            labels_g1[perm_bg[len(bg_seqs) // 2:]] = 1

            t_fit = time.perf_counter()
            lo_model = bk._fit_logistic_lo(con_codes, labels_r, mode="all_pairs", reg=1e-3, maxiter=200)
            b0_fit = float(lo_model["theta"][0])
            eta_bg_no_b0 = bk._eval_logistic_eta(lo_model, bg_codes, include_intercept=False)
            target_p = float(np.clip(len(fg_seqs) / (len(fg_seqs) + len(bg_seqs)), 0.15, 0.35))
            b0_tp = bk._calibrate_intercept(eta_bg_no_b0, target_p)
            b0_cap = math.log(0.80 / 0.20) - float(np.quantile(eta_bg_no_b0, 0.99))
            b0_star = min(b0_tp, b0_cap)
            p_bg_null = bk._sigmoid(b0_star + eta_bg_no_b0)
            b_sat = bk._calibrate_saturating_intercept(eta_bg_no_b0, q=0.95, p_cap=0.98)
            p_bg_sat = bk._sigmoid(b_sat + eta_bg_no_b0)
            timing_sink["fit_seconds"] += time.perf_counter() - t_fit

            g3_cal_rows.append(dict(
                dataset=name, b0_fit=round(b0_fit, 4), b0_unsat=round(float(b0_star), 4),
                b0_cap_applied=bool(b0_cap < b0_tp), b_sat=round(float(b_sat), 4),
                target_p=round(target_p, 4),
                p_bg_null_mean=round(float(np.mean(p_bg_null)), 4),
                p_bg_null_q99=round(float(np.quantile(p_bg_null, 0.99)), 4),
                p_bg_sat_mean=round(float(np.mean(p_bg_sat)), 4),
            ))

            for k in ks:
                topo = hgsse.Topology.window(k, L - 1)
                # G1
                res_g1, _, _ = run_scan_followup(
                    ds_bg, topo, device_req=device_req, n_threads=n_threads,
                    histogram=True, contrast=labels_g1, reference=0,
                    max_log10_p_bonf=MAX_LOG10_P_BONF_RETAIN, timing_sink=timing_sink,
                )
                hg1 = res_g1.hits
                nc_g1 = int((np.asarray(hg1["log10_p_exact_bonf"]) <= LOG05).sum()) if len(hg1) else 0
                hr = bk.hist_rej_5pct(res_g1.histogram, res_g1.n_unidentifiable)
                in_band = (hr["rej_5pct_asym"] is not None and 0.040 <= hr["rej_5pct_asym"] <= 0.060)
                g1_ok_lk = (nc_g1 <= 1) and in_band
                per_lib_g1_ok[(name, k)] = g1_ok_lk
                g1_rows.append(dict(
                    dataset=name, k=k, M_bg=len(bg_seqs), status="ok",
                    n_evaluated=int(res_g1.n_evaluated), n_testable=int(res_g1.n_testable),
                    n_calls_exact_bonf=nc_g1,
                    rej_5pct_asym=round(hr["rej_5pct_asym"], 5) if hr["rej_5pct_asym"] is not None else None,
                    rej_5pct_in_band=in_band, passed=g1_ok_lk, device=res_g1.device,
                ))

                # G3 (unsaturated)
                sim_calls = []
                sim_max_z = []
                n_skipped_small = 0
                for r_i in range(n_g3_sims):
                    rng_r = np.random.default_rng(bk.det_seed(seed, tag, name, "G3_unsat", k, r_i))
                    y_sim = (rng_r.random(len(bg_seqs)) < p_bg_null).astype(np.int64)
                    n_pos = int(np.sum(y_sim))
                    if n_pos < 20 or (len(bg_seqs) - n_pos) < 20:
                        n_skipped_small += 1
                        continue
                    res_s, _, _ = run_scan_followup(
                        ds_bg, topo, device_req=device_req, n_threads=n_threads,
                        histogram=False, contrast=y_sim, reference=0,
                        max_log10_p_bonf=MAX_LOG10_P_BONF_RETAIN, timing_sink=timing_sink,
                    )
                    hs_i = res_s.hits
                    if len(hs_i):
                        nc = int((np.asarray(hs_i["log10_p_exact_bonf"]) <= LOG05).sum())
                        az = np.abs(np.asarray(hs_i["z_contrast"], dtype=float))
                        az = az[np.isfinite(az)]
                        mz = float(az.max()) if az.size else 0.0
                    else:
                        nc, mz = 0, 0.0
                    sim_calls.append(nc)
                    sim_max_z.append(mz)

                min_valid = max(1, n_g3_sims // 2)
                if len(sim_calls) >= min_valid:
                    z99 = float(np.quantile(sim_max_z, 0.99))
                    mc_g3 = float(np.mean(sim_calls))
                    g3_ok_lk = (mc_g3 <= 1.0)
                    g3_status = "ok"
                else:
                    z99 = None
                    mc_g3 = None
                    g3_ok_lk = False
                    g3_status = f"insufficient_valid_sims ({len(sim_calls)}/{n_g3_sims})"
                z_g3_q99[k] = z99
                per_lib_g3_ok[(name, k)] = g3_ok_lk
                g3_rows.append(dict(
                    dataset=name, k=k, status=g3_status, n_sims_requested=n_g3_sims,
                    n_sims_valid=len(sim_calls), n_skipped_small=n_skipped_small,
                    mean_calls_exact_bonf=round(mc_g3, 4) if mc_g3 is not None else None,
                    max_calls_exact_bonf=int(np.max(sim_calls)) if sim_calls else None,
                    total_calls_exact_bonf=int(np.sum(sim_calls)) if sim_calls else 0,
                    z_max_q99=round(z99, 4) if z99 is not None else None,
                    passed=g3_ok_lk,
                ))

                # G3 (saturating, informational)
                sat_calls = []
                sat_skip = 0
                for r_i in range(n_g3_sims):
                    rng_sat = np.random.default_rng(bk.det_seed(seed, tag, name, "G3_sat", k, r_i))
                    y_sat = (rng_sat.random(len(bg_seqs)) < p_bg_sat).astype(np.int64)
                    n_ps = int(np.sum(y_sat))
                    if n_ps < 20 or (len(bg_seqs) - n_ps) < 20:
                        sat_skip += 1
                        continue
                    res_sat, _, _ = run_scan_followup(
                        ds_bg, topo, device_req=device_req, n_threads=n_threads,
                        histogram=False, contrast=y_sat, reference=0,
                        max_log10_p_bonf=MAX_LOG10_P_BONF_RETAIN, timing_sink=timing_sink,
                    )
                    hsat = res_sat.hits
                    nc_sat = int((np.asarray(hsat["log10_p_exact_bonf"]) <= LOG05).sum()) if len(hsat) else 0
                    sat_calls.append(nc_sat)
                g3_sat_rows.append(dict(
                    dataset=name, k=k, n_sims_valid=len(sat_calls), n_skipped_small=sat_skip,
                    mean_calls_exact_bonf=round(float(np.mean(sat_calls)), 4) if sat_calls else None,
                    total_calls_exact_bonf=int(np.sum(sat_calls)) if sat_calls else 0,
                ))

            # ---- G2 planted recovery (top 3 eligible HT-SELEX by restricted bg size) ----
            if name in g2_names:
                for k in ks:
                    topo = hgsse.Topology.window(k, L - 1)
                    signs = np.array([1.0 if (bin(x).count("1") % 2 == k % 2) else -1.0 for x in range(1 << k)],
                                     dtype=np.float64)
                    rng_cand = np.random.default_rng(bk.det_seed(seed, tag, name, "G2_pool", k))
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
                    n_test_est = int(plan_k[str(k)]["n_testable_est"])
                    z_N = htuner.z_threshold(max(n_test_est, 1), ALPHA)
                    b0_plus_eta = b0_star + eta_bg_no_b0
                    for mult in (0.5, 1.0, 2.0):
                        n_rec = 0
                        n_pl = 0
                        n_small_draw = 0
                        for p_i, (li, chs, ci, V_con, idx_cell) in enumerate(valid_plants):
                            rng_p = np.random.default_rng(bk.det_seed(seed, tag, name, "G2_plant", k, mult, p_i))
                            sgn = 1.0 if (p_i % 2 == 0) else -1.0
                            theta_80 = (z_N + Z_80) * math.sqrt(V_con)
                            target_delta = mult * sgn * theta_80
                            c_val = bk._calibrate_planted_c(idx_cell, signs, b0_plus_eta, target_delta, k)
                            y_p = (rng_p.random(len(bg_seqs)) < bk._sigmoid(b0_plus_eta + c_val * signs[idx_cell])).astype(np.int64)
                            n_pos_p = int(np.sum(y_p))
                            if n_pos_p < 20 or (len(bg_seqs) - n_pos_p) < 20:
                                n_small_draw += 1
                                n_pl += 1
                                continue
                            res_p, _, _ = run_scan_followup(
                                ds_bg, topo, device_req=device_req, n_threads=n_threads,
                                histogram=False, contrast=y_p, reference=0,
                                max_log10_p_bonf=MAX_LOG10_P_BONF_RETAIN, timing_sink=timing_sink,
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
                            dataset=name, k=k, mult=mult,
                            n_planted=n_pl, n_recovered=n_rec,
                            n_small_group_draws=n_small_draw,
                            recovery=round(n_rec / n_pl, 4) if n_pl else None,
                        ))
                        log(f"    G2 k={k} {mult}x: {n_rec}/{n_pl}")
        else:
            for k in ks:
                z_g3_q99[k] = None
                per_lib_g1_ok[(name, k)] = False
                per_lib_g3_ok[(name, k)] = False
                g1_rows.append(dict(dataset=name, k=k, M_bg=len(bg_seqs), status="excluded_bg_lt_40",
                                    n_calls_exact_bonf=None, rej_5pct_asym=None, rej_5pct_in_band=False, passed=False))
                g3_rows.append(dict(dataset=name, k=k, status="excluded_bg_lt_40", n_sims_requested=n_g3_sims,
                                    n_sims_valid=0, n_skipped_small=0, mean_calls_exact_bonf=None,
                                    max_calls_exact_bonf=None, total_calls_exact_bonf=0, z_max_q99=None, passed=False))

        # ---- B.3 Restricted pure-additive mixture simulation -> Gate G7 ----
        em_pi, em_p_mot = bk._fit_additive_mixture_em(fg_codes, bg_codes, init_pi=0.80, n_iter=15)
        mix_z_q99 = {}
        for k in ks:
            topo = hgsse.Topology.window(k, L - 1)
            mix_calls = []
            mix_max_z = []
            acc_rates = []
            shortfalls = []
            for r_i in range(n_mix_sims):
                rng_mx = np.random.default_rng(bk.det_seed(seed, tag, name, "MIX_rest", k, r_i))
                fg_sim_c, acc_r, sf = _sample_restricted_mixture_fg(
                    len(fg_seqs), L, em_pi, em_p_mot, bg_codes, lo, thr_score, rng_mx, max_batches=50,
                )
                acc_rates.append(acc_r)
                shortfalls.append(sf)
                if fg_sim_c.shape[0] < 20:
                    continue
                labels_mx = np.concatenate([np.zeros(len(bg_seqs), dtype=np.int64),
                                            np.ones(fg_sim_c.shape[0], dtype=np.int64)])
                con_mx_char = np.vstack([bg_char, bases_arr[fg_sim_c]])
                ds_mx = hgsse.Dataset.from_numpy(con_mx_char, alphabet="DNA", reduction="onehot",
                                                 missing="error", min_maf=MIN_MAF, compact=False)
                res_mx, _, _ = run_scan_followup(
                    ds_mx, topo, device_req=device_req, n_threads=n_threads,
                    histogram=False, contrast=labels_mx, reference=0,
                    max_log10_p_bonf=MAX_LOG10_P_BONF_RETAIN, timing_sink=timing_sink,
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
            min_valid_mx = max(1, n_mix_sims // 2)
            if len(mix_calls) >= min_valid_mx:
                mc_mx = float(np.mean(mix_calls))
                zq_mx = float(np.quantile(mix_max_z, 0.99))
                g7_ok_lk = (mc_mx <= 1.0)
                g7_st = "ok"
            else:
                mc_mx = None
                zq_mx = None
                g7_ok_lk = False
                g7_st = f"insufficient_valid_sims ({len(mix_calls)}/{n_mix_sims})"
            mix_z_q99[k] = zq_mx
            per_lib_g7_ok[(name, k)] = g7_ok_lk
            g7_rows.append(dict(
                dataset=name, k=k, status=g7_st,
                em_motif_frac=round(em_pi, 4),
                n_sims_requested=n_mix_sims, n_sims_valid=len(mix_calls),
                mean_acceptance_rate=round(float(np.mean(acc_rates)), 4) if acc_rates else 0.0,
                max_shortfall=int(max(shortfalls)) if shortfalls else 0,
                mean_calls_exact_bonf=round(mc_mx, 4) if mc_mx is not None else None,
                max_calls_exact_bonf=int(np.max(mix_calls)) if mix_calls else None,
                total_calls_exact_bonf=int(np.sum(mix_calls)) if mix_calls else 0,
                mix_z_max_q99=round(zq_mx, 4) if zq_mx is not None else None,
                passed=g7_ok_lk,
            ))

        # ---- B.1 Real-data contrast scan + B.4 Verify + B.5 WY permutation + G4 ----
        for k in ks:
            topo = hgsse.Topology.window(k, L - 1)
            res_r, _, _ = run_scan_followup(
                ds_con, topo, device_req=device_req, n_threads=n_threads,
                histogram=True, contrast=labels_r, reference=0,
                max_log10_p_bonf=MAX_LOG10_P_BONF_RETAIN, timing_sink=timing_sink,
            )
            hr_real = res_r.hits
            n_hits_ret = len(hr_real)
            if n_hits_ret:
                m_call = np.asarray(hr_real["log10_p_exact_bonf"]) <= LOG05
                n_calls = int(m_call.sum())
                ranks_all = np.asarray(hr_real.rank, dtype=np.int64)
                zc_all = np.asarray(hr_real["z_contrast"], dtype=float)
                z99_cur = z_g3_q99[k]
                if z99_cur is not None:
                    m_beyond = m_call & np.isfinite(zc_all) & (np.abs(zc_all) > z99_cur)
                else:
                    m_beyond = np.zeros(n_hits_ret, dtype=bool)
                n_beyond = int(m_beyond.sum())
                # Call index positions in hit array (sorted by g2 desc) define buffer rank needed for WY
                bonf_pos = np.flatnonzero(m_call)
                max_bonf_pos = int(bonf_pos.max()) if bonf_pos.size else -1
            else:
                m_call = np.zeros(0, dtype=bool)
                m_beyond = np.zeros(0, dtype=bool)
                n_calls = n_beyond = 0
                max_bonf_pos = -1

            # B.4 verify exact-Bonferroni calls on ds_fg
            t_v = time.perf_counter()
            ver = bk.verify_hit_subset(
                hr_real, m_call, fg_char, ds_fg,
                n_boot=n_verify_boot, seed=bk.det_seed(seed, tag, name, "real_ver", k),
                priority_mask=m_beyond,
            )
            timing_sink["verify_seconds"] += time.perf_counter() - t_v
            both_set = set(ver["both_pass_orig_idx"])
            beyond_idx = [int(i) for i in np.flatnonzero(m_beyond)]
            beyond_ver_idx = [i for i in beyond_idx if i in both_set]

            # B.5 Westfall-Young permutation second opinion
            n_eval = max(int(res_r.n_evaluated), 1)
            wy_depth = min(max(200, max_bonf_pos + 50), n_eval)
            wy_top_k = max(TOP_K_CAP, wy_depth)
            perm_seed_i = int(bk.det_seed(seed, tag, name, "wy", k) % (2**31 - 1))
            res_wy, _, _ = run_scan_followup(
                ds_con, topo, device_req=device_req, n_threads=n_threads,
                histogram=False, contrast=labels_r, reference=0,
                top_k=wy_top_k, exact_p=True,
                fwer="permutation", n_perm=n_wy_perm, perm_seed=perm_seed_i,
                wy_depth=wy_depth, timing_sink=timing_sink,
            )
            wy_desc = res_wy.wy.describe(ALPHA)
            wy_cols = np.asarray(res_wy.hits.columns, dtype=np.int64)
            wy_lp = np.asarray(res_wy.wy.log10_p_wy, dtype=np.float64)
            wy_map = {}
            for row_i in range(len(wy_cols)):
                ck = tuple(int(x) for x in wy_cols[row_i])
                lv = float(wy_lp[row_i])
                wy_map[ck] = lv if math.isfinite(lv) else None
            n_wy_calls = int(np.sum(np.isfinite(wy_lp) & (wy_lp <= LOG05)))
            n_bonf_missing_wy = 0
            n_bonf_also_wy = 0
            for ci_idx in np.flatnonzero(m_call):
                ck = tuple(int(x) for x in np.asarray(hr_real.columns)[ci_idx])
                lv = wy_map.get(ck)
                if lv is None:
                    n_bonf_missing_wy += 1
                elif lv <= LOG05:
                    n_bonf_also_wy += 1

            wy_rows.append(dict(
                dataset=name, k=k, n_perm=n_wy_perm, wy_depth=wy_depth,
                n_calls_bonf=n_calls, n_wy_calls=n_wy_calls,
                n_bonf_also_wy=n_bonf_also_wy,
                n_bonf_missing_wy=n_bonf_missing_wy,
                log10_threshold=bk._fl(wy_desc["log10_threshold"]),
                log10_threshold_ci95=[bk._fl(x) for x in wy_desc["log10_threshold_ci95"]],
                fold_vs_bonferroni=bk._fl(wy_desc["fold_vs_bonferroni"]),
                boundary_flagged=bool(wy_desc["boundary"]["flagged"]),
                boundary_max_rank=int(wy_desc["boundary"]["max_rank"]),
                device=wy_desc["device"],
                device_reason=wy_desc["device_reason"],
            ))

            # Replication / consistency check over calls (so we know exact status of every call)
            n_rep_all = 0
            n_rep_ver = 0
            n_gt_mix = 0
            n_cand_lk = 0
            n_cons_lk = 0
            rep_status = ("replication" if d["independent_replicate"] else "consistency_non_independent") if e["has_rep"] else "no_replicate"
            if n_calls and e["has_rep"]:
                call_idx = [int(i) for i in np.flatnonzero(m_call)]
                cols_c = np.ascontiguousarray(np.asarray(hr_real.columns)[call_idx], dtype=np.int64)
                loci_c = np.asarray(hr_real.loci)[call_idx]
                zs_c = np.asarray(hr_real["z_contrast"], dtype=float)[call_idx]
                td_c = np.asarray(hr_real["theta_diff"], dtype=float)[call_idx]
                lp_c = np.asarray(hr_real["log10_p_exact"], dtype=float)[call_idx]
                an_rep = cs_rep[k].annotate(cols_c, exact=True, n_threads=n_threads)
                zr_c = np.asarray(an_rep["z_contrast"], dtype=float)
                tdr_c = np.asarray(an_rep["theta_diff"], dtype=float)
                lpr_c = np.asarray(an_rep["log10_p_exact"], dtype=float)
                thr_rep_all = math.log10(ALPHA / len(beyond_idx)) if beyond_idx else None
                thr_rep_ver = math.log10(ALPHA / len(beyond_ver_idx)) if beyond_ver_idx else None
                gates_lk_ok = bool(per_lib_g1_ok[(name, k)] and per_lib_g3_ok[(name, k)] and per_lib_g7_ok[(name, k)])
                mz99_cur = mix_z_q99[k]

                for j_c, orig_i in enumerate(call_idx):
                    is_beyond = bool(m_beyond[orig_i])
                    is_ver = (orig_i in both_set)
                    same_sgn = bool(np.isfinite(zr_c[j_c]) and (zr_c[j_c] * zs_c[j_c] > 0))
                    reped_all = bool(is_beyond and thr_rep_all is not None and same_sgn
                                     and np.isfinite(lpr_c[j_c]) and lpr_c[j_c] < thr_rep_all)
                    reped_ver = bool(is_beyond and is_ver and thr_rep_ver is not None and same_sgn
                                     and np.isfinite(lpr_c[j_c]) and lpr_c[j_c] < thr_rep_ver)
                    gt_mix = bool(mz99_cur is not None and np.isfinite(zs_c[j_c]) and abs(zs_c[j_c]) > mz99_cur)
                    n_rep_all += int(reped_all)
                    n_rep_ver += int(reped_ver)
                    if reped_ver and gt_mix:
                        n_gt_mix += 1
                    is_pass_all = bool(reped_ver and gt_mix and gates_lk_ok)
                    ck = tuple(int(x) for x in cols_c[j_c])
                    lwy = wy_map.get(ck)
                    rec_h = dict(
                        library=name, k=k, independent=bool(d["independent_replicate"]),
                        loci=[int(x) for x in loci_c[j_c]],
                        positions_rel_motif=[int(x) - FLANK for x in loci_c[j_c]],
                        cols=list(ck),
                        letters=[BASE_ALPH[x % 4] for x in ck],
                        sign=("+" if zs_c[j_c] > 0 else "-"),
                        z_disc=bk._fl(zs_c[j_c]),
                        z_rep=bk._fl(zr_c[j_c]),
                        theta_diff_disc=bk._fl(td_c[j_c]),
                        theta_diff_rep=bk._fl(tdr_c[j_c]),
                        log10_p_exact_disc=bk._fl(lp_c[j_c]),
                        log10_p_exact_rep=bk._fl(lpr_c[j_c]),
                        log10_p_wy=bk._fl(lwy),
                        p_wy=bk._fl(10.0 ** lwy) if lwy is not None else None,
                        beyond_lo=is_beyond,
                        verified_both=is_ver,
                        replicated_verified=reped_ver,
                        gt_mix_q99=gt_mix,
                        gates_g1_g3_g7_ok=gates_lk_ok,
                        status=("candidate" if (is_pass_all and d["independent_replicate"])
                                else ("consistent" if is_pass_all else "rejected")),
                    )
                    if is_pass_all:
                        if d["independent_replicate"]:
                            candidate_records.append(rec_h)
                            n_cand_lk += 1
                        else:
                            consistent_records.append(rec_h)
                            n_cons_lk += 1
                    if len(all_hit_evals) < 500 or is_pass_all:
                        all_hit_evals.append(rec_h)

            real_rows.append(dict(
                dataset=name, k=k, M_fg=len(fg_seqs), M_bg=len(bg_seqs), L=L,
                n_evaluated=int(res_r.n_evaluated), n_testable=int(res_r.n_testable),
                lambda_gc=bk._fl(res_r.lambda_gc), lambda_q95=bk._fl(res_r.lambda_q95),
                n_calls_exact_bonf=n_calls,
                verify_n_dp_pass=ver["n_dp_pass"],
                verify_n_om_pass_05=ver["n_omnibus_pass_05"],
                verify_n_both_pass_05=ver["n_both_pass_05"],
                z_thr_g3_q99=round(z_g3_q99[k], 4) if z_g3_q99[k] is not None else None,
                n_beyond_lo=n_beyond,
                n_beyond_lo_verified=len(beyond_ver_idx),
                n_replicated_all=n_rep_all,
                n_replicated_verified=n_rep_ver,
                n_rep_ver_gt_mix_q99=n_gt_mix,
                n_candidates=n_cand_lk,
                n_consistent=n_cons_lk,
                replicate_type=rep_status,
                device=res_r.device,
                device_reason=res_r.device_reason,
            ))
            g4_rows.append(dict(
                dataset=name, k=k, independent=bool(d["independent_replicate"]),
                check_type=rep_status,
                n_carried_forward=len(beyond_idx),
                n_carried_forward_verified=len(beyond_ver_idx),
                n_replicated=n_rep_all,
                n_replicated_verified=n_rep_ver,
                n_rep_ver_gt_mix_q99=n_gt_mix,
                n_candidates=n_cand_lk,
                n_consistent=n_cons_lk,
            ))
            log(f"    k={k}: calls={n_calls} (ver={ver['n_both_pass_05']}, wy={n_wy_calls}, miss_wy={n_bonf_missing_wy}), "
                f"beyond_lo={n_beyond} (ver={len(beyond_ver_idx)}), rep_ver={n_rep_ver}, "
                f"g7_mean={next(x['mean_calls_exact_bonf'] for x in g7_rows if x['dataset']==name and x['k']==k)}, "
                f"cand={n_cand_lk}, consist={n_cons_lk}")

    # Gate verdicts for this threshold (literal reading)
    def _eval_g1():
        by_k = {}
        ok_all = True
        for k in ks:
            rk = [r for r in g1_rows if r["k"] == k and r["status"] == "ok"]
            tot_calls = sum(r["n_calls_exact_bonf"] for r in rk)
            rejs = [r["rej_5pct_asym"] for r in rk if r["rej_5pct_asym"] is not None]
            all_in = all(r["rej_5pct_in_band"] for r in rk) if rk else False
            ok_k = bool(rk) and (tot_calls <= 1) and all_in
            by_k[str(k)] = dict(
                n_tested=len(rk),
                n_excluded=sum(1 for r in g1_rows if r["k"] == k and r["status"] != "ok"),
                total_calls_exact_bonf=tot_calls,
                rej5_min=min(rejs) if rejs else None,
                rej5_max=max(rejs) if rejs else None,
                all_in_4_to_6_pct=all_in,
                passed=ok_k,
            )
            ok_all = ok_all and ok_k
        return dict(
            name="G1_null_calibration",
            threshold="<= 1 exact-Bonferroni call across all tested datasets per order AND 5% rej rate in [4.0%, 6.0%] for every tested dataset",
            verdict="PASS" if ok_all else "FAIL",
            by_k=by_k,
        )

    def _eval_g2():
        by_k = {}
        ok_all = True
        for k in ks:
            by_m = {}
            for mult in (0.5, 1.0, 2.0):
                rs = [r for r in g2_rows if r["k"] == k and r["mult"] == mult]
                np_t = sum(r["n_planted"] for r in rs)
                nr_t = sum(r["n_recovered"] for r in rs)
                by_m[f"{mult}x"] = dict(
                    n_planted=np_t, n_recovered=nr_t,
                    recovery=round(nr_t / np_t, 4) if np_t else None,
                )
            r1 = by_m["1.0x"]["recovery"] or 0.0
            r2 = by_m["2.0x"]["recovery"] or 0.0
            ok_k = (by_m["1.0x"]["n_planted"] > 0) and (r1 >= 0.70) and (r2 >= 0.95)
            by_k[str(k)] = dict(**by_m, passed=ok_k)
            ok_all = ok_all and ok_k
        return dict(
            name="G2_planted_recovery",
            datasets=sorted(g2_names),
            threshold=">= 70% recovery at 1x and >= 95% at 2x (correct tuple, exact Bonf, correct sign), separately for k=3 and k=4",
            verdict="PASS" if ok_all else "FAIL",
            by_k=by_k,
        )

    def _eval_g3():
        by_k = {}
        ok_all = True
        for k in ks:
            rs = [r for r in g3_rows if r["k"] == k and r["status"] == "ok"]
            rs_sat = [r for r in g3_sat_rows if r["k"] == k and r["n_sims_valid"] > 0]
            tot_c = sum(r["total_calls_exact_bonf"] for r in rs)
            tot_s = sum(r["n_sims_valid"] for r in rs)
            gm = tot_c / tot_s if tot_s else None
            mx = max((r["mean_calls_exact_bonf"] for r in rs), default=None)
            sm = (sum(r["total_calls_exact_bonf"] for r in rs_sat) / sum(r["n_sims_valid"] for r in rs_sat)) if rs_sat else None
            n_bad_st = sum(1 for r in g3_rows if r["k"] == k and r["status"] != "ok" and r["status"] != "excluded_bg_lt_40")
            ok_k = bool(rs) and (n_bad_st == 0) and (gm <= 1.0) and (mx <= 1.0)
            by_k[str(k)] = dict(
                n_tested=len(rs),
                n_insufficient_sims=n_bad_st,
                n_excluded_bg_lt_40=sum(1 for r in g3_rows if r["k"] == k and r["status"] == "excluded_bg_lt_40"),
                grand_mean_calls=round(gm, 4) if gm is not None else None,
                max_dataset_mean_calls=round(mx, 4) if mx is not None else None,
                saturating_grand_mean_calls=round(sm, 4) if sm is not None else None,
                passed=ok_k,
            )
            ok_all = ok_all and ok_k
        return dict(
            name="G3_lower_order_null",
            threshold="<= 1.0 exact-Bonferroni call per simulated scan on average at k=3 and k=4 (per tested dataset and overall, unsaturated)",
            verdict="PASS" if ok_all else "FAIL",
            by_k=by_k,
        )

    def _eval_g7():
        by_k = {}
        ok_all = True
        for k in ks:
            rs = [r for r in g7_rows if r["k"] == k]
            ok_rs = [r for r in rs if r["status"] == "ok"]
            mx = max((r["mean_calls_exact_bonf"] for r in ok_rs), default=None)
            gm = (sum(r["total_calls_exact_bonf"] for r in ok_rs) / max(sum(r["n_sims_valid"] for r in ok_rs), 1)) if ok_rs else None
            n_fail = sum(1 for r in rs if not r["passed"])
            ok_k = bool(rs) and (n_fail == 0)
            by_k[str(k)] = dict(
                n_tested=len(rs),
                n_passed=sum(1 for r in rs if r["passed"]),
                n_failed=n_fail,
                grand_mean_calls=round(gm, 4) if gm is not None else None,
                max_dataset_mean_calls=round(mx, 4) if mx is not None else None,
                passed=ok_k,
            )
            ok_all = ok_all and ok_k
        return dict(
            name="G7_restricted_mixture_null",
            threshold="<= 1.0 exact-Bonferroni call per simulated scan on average, per library and order",
            verdict="PASS" if ok_all else "FAIL",
            by_k=by_k,
        )

    g4_ind = [r for r in g4_rows if r["independent"]]
    g4_con = [r for r in g4_rows if r["check_type"] == "consistency_non_independent"]
    grouped_cands = _group_candidates(candidate_records)
    grouped_consist = _group_candidates(consistent_records)
    gates = dict(
        G1=_eval_g1(),
        G2=_eval_g2(),
        G3=_eval_g3(),
        G4=dict(
            name="G4_replication",
            threshold="Informational (no pass threshold); candidate rule applies strict 5-point filter",
            verdict="INFO",
            total_calls_exact_bonf=sum(r["n_calls_exact_bonf"] for r in real_rows),
            total_beyond_lo=sum(r["n_beyond_lo"] for r in real_rows),
            total_beyond_lo_verified=sum(r["n_beyond_lo_verified"] for r in real_rows),
            independent_replicated_verified=sum(r["n_replicated_verified"] for r in g4_ind),
            independent_rep_ver_gt_mix_q99=sum(r["n_rep_ver_gt_mix_q99"] for r in g4_ind),
            n_candidate_groups=len(grouped_cands),
            n_candidate_hits=len(candidate_records),
            n_consistent_groups=len(grouped_consist),
            n_consistent_hits=len(consistent_records),
            non_indep_replicated_verified=sum(r["n_replicated_verified"] for r in g4_con),
        ),
        G7=_eval_g7(),
    )

    return dict(
        tag=tag,
        threshold_frac=frac,
        g2_datasets=sorted(g2_names),
        restricted_counts=restricted_meta,
        excluded_libraries=excluded_libraries,
        planning=planning_rows,
        gates=gates,
        g1_rows=g1_rows,
        g2_rows=g2_rows,
        g3_calibration=g3_cal_rows,
        g3_rows=g3_rows,
        g3_saturating_rows=g3_sat_rows,
        g7_rows=g7_rows,
        real_rows=real_rows,
        wy_rows=wy_rows,
        g4_rows=g4_rows,
        n_candidate_groups=len(grouped_cands),
        n_candidate_hits=len(candidate_records),
        candidates_grouped=grouped_cands,
        n_consistent_groups=len(grouped_consist),
        n_consistent_hits=len(consistent_records),
        consistent_grouped=grouped_consist,
        sample_hit_evaluations=all_hit_evals[:200],
    )


# ---------------------------------------------------------------------------
# G6 determinism helper & Markdown renderer
# ---------------------------------------------------------------------------
def record_g6_and_render(j3_path: str, j6_path: str, target_path: str) -> None:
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
        json.dump(bk.jclean(tgt), f, indent=1)
    md_path = os.path.splitext(target_path)[0] + ".md"
    with open(md_path, "w") as f:
        f.write(render_md(bk.jclean(tgt)))
    print(f"G6={g6_obj['verdict']} (sha3={h3[:12]}, sha6={h6[:12]}) -> updated {target_path} and {md_path}", flush=True)


def _fmt(x, nd=4):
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
    p05 = out["part_b_primary_05"]
    p07 = out["part_b_sensitivity_07"]
    pa = out["part_a"]
    pc = out["part_c"]
    g = out["gates"]
    tm = out["timings"]

    n_cand_g = p05["n_candidate_groups"]
    n_cand_h = p05["n_candidate_hits"]
    # First line states ONLY the candidate count under the strict rule and nothing larger.
    if n_cand_g == 0:
        first_line = "> **Result:** 0 candidates survive all controls on the restricted (≥ 0.5× max motif score) reads.\n"
    else:
        first_line = (f"> **Result:** {n_cand_g} candidate(s) (grouped by motif position; "
                      f"{n_cand_h} allele-channel hit(s)) survive all controls on the restricted "
                      "(≥ 0.5× max motif score) reads.\n")

    s = [first_line]
    s.append("# HGSSE Follow-Up — k = 3 and k = 4 Binding-Site Dependencies Without Mixture\n")
    if out["quick"]:
        s.append("**QUICK RUN** (`--quick`). Reduced dataset subset, simulations, and permutations.\n")
    s.append(
        f"Generated by `{out['script']}` (commit `{out['git_commit']}`, hgsse `{out['hgsse_version']}`, "
        f"seed `{out['seed']}`, device `{out['device_requested']}`, wall time **{tm['wall_seconds']} s**, "
        f"load-affected; scans={tm['n_scans']}, cuda_scans={tm['n_cuda_scans']}, "
        f"wy_scans={tm.get('n_wy_scans', 0)}, wy_cuda_scans={tm.get('n_wy_cuda_scans', 0)}, "
        f"gpu_lock_wait={tm['gpu_lock_wait_seconds']} s).\n"
    )

    # ---- Section 1: Gate Verdicts ----
    s.append("## 1. Gate Verdicts\n")
    s.append("Primary analysis (`≥ 0.5× max` motif score applied identically to BOTH groups):\n")
    s.append("| Gate | Verdict | Summary | Threshold |")
    s.append("|---|---|---|---|")
    for gid in ("G1", "G2", "G3", "G4", "G6", "G7"):
        gi = g[gid]
        if gid == "G1":
            summ = "; ".join(
                f"k={k}: calls={v['total_calls_exact_bonf']}, rej5={_fmt(v['rej5_min'])}–{_fmt(v['rej5_max'])} (n={v['n_tested']}, excl={v['n_excluded']})"
                for k, v in gi["by_k"].items()
            )
        elif gid == "G2":
            summ = "; ".join(
                f"k={k}: 0.5x={v['0.5x']['recovery']}, 1x={v['1.0x']['recovery']}, 2x={v['2.0x']['recovery']}"
                for k, v in gi["by_k"].items()
            )
        elif gid == "G3":
            summ = "; ".join(
                f"k={k}: mean={_fmt(v['grand_mean_calls'])}, max_ds={_fmt(v['max_dataset_mean_calls'])}, sat={_fmt(v['saturating_grand_mean_calls'])} (n={v['n_tested']}, excl={v['n_excluded_bg_lt_40']})"
                for k, v in gi["by_k"].items()
            )
        elif gid == "G4":
            summ = (f"candidates={gi['n_candidate_groups']} grouped ({gi['n_candidate_hits']} hits); "
                    f"consistent={gi['n_consistent_groups']} grouped ({gi['n_consistent_hits']} hits); "
                    f"calls={gi['total_calls_exact_bonf']}, beyond_lo={gi['total_beyond_lo']} (ver={gi['total_beyond_lo_verified']}), "
                    f"rep_ver={gi['independent_replicated_verified']}, gt_mix99={gi['independent_rep_ver_gt_mix_q99']}")
        elif gid == "G6":
            if "sha256_threads_3" in gi:
                summ = f"identical={gi['identical']} (sha3=`{gi['sha256_threads_3'][:12]}`, sha6=`{gi['sha256_threads_6'][:12]}`)"
            else:
                summ = "Run `--quick` at OMP_NUM_THREADS=3 vs 6 and record via `--record-g6`"
        elif gid == "G7":
            summ = "; ".join(
                f"k={k}: pass={v['n_passed']}/{v['n_tested']}, mean={_fmt(v['grand_mean_calls'])}, max_ds={_fmt(v['max_dataset_mean_calls'])}"
                for k, v in gi["by_k"].items()
            )
        s.append(f"| {gid} | **{gi['verdict']}** | {summ} | {gi['threshold']} |")
    s.append("")

    # Sensitivity summary
    s.append("Sensitivity analysis (`≥ 0.7× max` motif score applied identically to BOTH groups): "
             + ", ".join(f"{gid}=**{p07['gates'][gid]['verdict']}**" for gid in ("G1", "G2", "G3", "G7"))
             + f", candidates=**{p07['n_candidate_groups']}** grouped ({p07['n_candidate_hits']} hits).\n")

    # ---- Section 2: Candidates ----
    s.append("## 2. Candidates\n")
    s.append(f"### 2.1 Primary (`≥ 0.5× max`): {p05['n_candidate_groups']} candidate(s) ({p05['n_candidate_hits']} allele-channel hit(s))\n")
    if p05["candidates_grouped"]:
        s.append("| Library | k | pos rel motif | letters | sign | θ_diff disc / rep | z disc / rep | log10 p_exact disc / rep | log10 p_wy (p_wy) |")
        s.append("|---|---:|---|---|---|---:|---:|---|---|")
        for gc in p05["candidates_grouped"]:
            for h in gc["hits"]:
                s.append(
                    f"| {gc['library']} | {gc['k']} | {gc['positions_rel_motif']} | "
                    f"{''.join(h['letters'])} | {h['sign']} | "
                    f"{_fmt(h['theta_diff_disc'])} / {_fmt(h['theta_diff_rep'])} | "
                    f"{_fmt(h['z_disc'])} / {_fmt(h['z_rep'])} | "
                    f"{_fmt(h['log10_p_exact_disc'])} / {_fmt(h['log10_p_exact_rep'])} | "
                    f"{_fmt(h['log10_p_wy'])} ({_fmt(h['p_wy'])}) |"
                )
        s.append("")
    else:
        s.append("None.\n")

    s.append(f"### 2.2 Sensitivity (`≥ 0.7× max`): {p07['n_candidate_groups']} candidate(s) ({p07['n_candidate_hits']} allele-channel hit(s))\n")
    if p07["candidates_grouped"]:
        s.append("| Library | k | pos rel motif | letters | sign | θ_diff disc / rep | z disc / rep | log10 p_exact disc / rep | log10 p_wy (p_wy) |")
        s.append("|---|---:|---|---|---|---:|---:|---|---|")
        for gc in p07["candidates_grouped"]:
            for h in gc["hits"]:
                s.append(
                    f"| {gc['library']} | {gc['k']} | {gc['positions_rel_motif']} | "
                    f"{''.join(h['letters'])} | {h['sign']} | "
                    f"{_fmt(h['theta_diff_disc'])} / {_fmt(h['theta_diff_rep'])} | "
                    f"{_fmt(h['z_disc'])} / {_fmt(h['z_rep'])} | "
                    f"{_fmt(h['log10_p_exact_disc'])} / {_fmt(h['log10_p_exact_rep'])} | "
                    f"{_fmt(h['log10_p_wy'])} ({_fmt(h['p_wy'])}) |"
                )
        s.append("")
    else:
        s.append("None.\n")

    s.append(f"Non-independent consistency hits (CTCF/MAX; never counted as candidates): "
             f"primary `≥0.5×` = **{p05['n_consistent_groups']}** grouped ({p05['n_consistent_hits']} hits); "
             f"sensitivity `≥0.7×` = **{p07['n_consistent_groups']}** grouped ({p07['n_consistent_hits']} hits).\n")

    # ---- Section 3: Excluded Libraries ----
    s.append("## 3. Libraries Excluded and Why\n")
    s.append("### Primary (`≥ 0.5× max`)\n")
    if p05["excluded_libraries"]:
        for ex in p05["excluded_libraries"]:
            s.append(f"- **`{ex['dataset']}`** ({ex['scope']}): {ex['reason']}")
    else:
        s.append("- None.")
    s.append("\n### Sensitivity (`≥ 0.7× max`)\n")
    if p07["excluded_libraries"]:
        for ex in p07["excluded_libraries"]:
            s.append(f"- **`{ex['dataset']}`** ({ex['scope']}): {ex['reason']}")
    else:
        s.append("- None.")
    s.append("")

    # ---- Section 4: Part A ----
    s.append("## 4. Part A — Cross-Tabulation of Original Replicated Verified Hits\n")
    if pa["sec8_comparison_performed"]:
        s.append(f"**Section 8 reconciliation:** matches original `binding_k34.json` Section 8 totals = **{pa['matches_section_8']}**. "
                 f"{pa['sec4_vs_sec8_explanation']}\n")
    else:
        s.append(f"*(Quick mode or non-default seed; full-mode Section 8 reconciliation skipped.)* {pa['sec4_vs_sec8_explanation']}\n")

    s.append("| Library | k | indep | s4_ver | s8_ver | extra_s4 | both_pass (s8) | mix_only | motif_only | neither | orig G3 ok |")
    s.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in pa["per_library"]:
        t = r["table_2x2_sec8"]
        if r["n_rep_ver_s4"] == 0 and r["n_rep_ver_s8"] == 0:
            continue
        s.append(f"| {r['library']} | {r['k']} | {'yes' if r['independent'] else 'no'} | "
                 f"{r['n_rep_ver_s4']} | {r['n_rep_ver_s8']} | {r['n_extra_s4_only']} | "
                 f"{t['both_pass']} | {t['mix_only']} | {t['motif_only']} | {t['neither']} | "
                 f"{'yes' if r['orig_g3_passed'] else 'NO'} |")
    ti = pa["totals_sec8_independent"]
    tn = pa["totals_sec8_non_independent"]
    tex = pa["totals_extra_s4_independent"]
    s.append(f"| **TOTAL indep (s8)** | – | yes | – | {ti['total']} | – | **{ti['both_pass']}** | {ti['mix_only']} | {ti['motif_only']} | {ti['neither']} | – |")
    s.append(f"| **TOTAL non-indep (s8)** | – | no | – | {tn['total']} | – | **{tn['both_pass']}** | {tn['mix_only']} | {tn['motif_only']} | {tn['neither']} | – |")
    if tex["total"]:
        s.append(f"| **Extra s4-only indep** | – | yes | {tex['total']} | – | {tex['total']} | **{tex['both_pass']}** | {tex['mix_only']} | {tex['motif_only']} | {tex['neither']} | – |")
    s.append("")

    s.append("### Original hits passing BOTH controls (mix_q99 AND motif-only verify)\n")
    bp_all = pa["hits_passing_both_all_s4"]
    if bp_all:
        s.append("| Library | k | s8 subset | pos rel motif | letters | sign | z_disc | z_rep | log10 p_rep | orig G3 ok |")
        s.append("|---|---:|---|---|---|---:|---:|---:|---:|---|")
        for h in bp_all:
            s.append(f"| {h['library']} | {h['k']} | {'yes' if h['in_sec8_subset'] else 'no (s4-only)'} | "
                     f"{h['positions_rel_motif']} | {''.join(h['letters'])} | {h['sign']} | "
                     f"{_fmt(h['z_disc'])} | {_fmt(h['z_rep'])} | {_fmt(h['log10_p_exact_rep'])} | "
                     f"{'yes' if h['orig_g3_passed'] else 'NO'} |")
        s.append("")
    else:
        s.append("None.\n")

    # ---- Section 5 & 6: Part B tables ----
    def _render_part_b_section(pb: dict, heading: str):
        s.append(f"## {heading}\n")
        s.append("### Restricted read counts (identical rule on BOTH groups)\n")
        s.append("| Library | w → L | thr / max | fg disc (orig→rest) | bg disc (orig→rest) | fg rep (orig→rest) | bg rep (orig→rest) | eligible (disc / rep / G1-G3) |")
        s.append("|---|---|---|---|---|---|---|---|")
        for rc in pb["restricted_counts"]:
            s.append(f"| {rc['dataset']} | {rc['w']}→{rc['L']} | {rc['thr_score']} / {rc['max_score']} | "
                     f"{rc['fg_disc_orig']:,}→{rc['fg_disc_rest']:,} | {rc['bg_disc_orig']:,}→{rc['bg_disc_rest']:,} | "
                     f"{rc['fg_rep_orig']:,}→{rc['fg_rep_rest']:,} | {rc['bg_rep_orig']:,}→{rc['bg_rep_rest']:,} | "
                     f"{'yes' if rc['disc_eligible'] else 'NO'} / {'yes' if rc['rep_eligible'] else 'no'} / {'yes' if rc['g1_g3_eligible'] else 'NO'} |")
        s.append("")

        s.append("### Real-data contrast scans, verify, replication, and WY permutation\n")
        s.append("| Library | k | calls | dp / om / both | beyond_lo (ver) | rep_ver | >mix99 | cand | WY calls (depth, miss) | WY fold vs Bonf |")
        s.append("|---|---:|---:|---|---|---:|---:|---:|---|---:|")
        for rr in pb["real_rows"]:
            wr = next((x for x in pb["wy_rows"] if x["dataset"] == rr["dataset"] and x["k"] == rr["k"]), {})
            s.append(f"| {rr['dataset']} | {rr['k']} | {rr['n_calls_exact_bonf']} | "
                     f"{rr['verify_n_dp_pass']} / {rr['verify_n_om_pass_05']} / {rr['verify_n_both_pass_05']} | "
                     f"{rr['n_beyond_lo']} ({rr['n_beyond_lo_verified']}) | {rr['n_replicated_verified']} | "
                     f"{rr['n_rep_ver_gt_mix_q99']} | {rr['n_candidates']} | "
                     f"{wr.get('n_wy_calls', '–')} ({wr.get('wy_depth', '–')}, {wr.get('n_bonf_missing_wy', '–')}) | "
                     f"{_fmt(wr.get('fold_vs_bonferroni'))} |")
        s.append("")

        s.append("### G1 null calibration (restricted bg 50/50 split)\n")
        s.append("| Library | k | M_bg | status | calls | rej 5% asym | pass |")
        s.append("|---|---:|---:|---|---:|---:|---|")
        for r in pb["g1_rows"]:
            s.append(f"| {r['dataset']} | {r['k']} | {r['M_bg']:,} | {r['status']} | "
                     f"{_fmt(r['n_calls_exact_bonf'])} | {_fmt(r['rej_5pct_asym'])} | {'yes' if r['passed'] else 'NO'} |")
        s.append("")

        s.append(f"### G2 planted recovery (top 3 eligible HT-SELEX by restricted bg: {pb['g2_datasets']})\n")
        s.append("| Library | k | mult | planted | recovered | small draws | rate |")
        s.append("|---|---:|---:|---:|---:|---:|---:|")
        for r in pb["g2_rows"]:
            s.append(f"| {r['dataset']} | {r['k']} | {r['mult']}x | {r['n_planted']} | {r['n_recovered']} | "
                     f"{r['n_small_group_draws']} | {_fmt(r['recovery'])} |")
        s.append("")

        s.append("### G3 lower-order null & G7 restricted pure-additive mixture null\n")
        s.append("| Library | k | G3 status | G3 mean | G3 z_q99 | G3 sat | G3 ok | G7 status | EM π | G7 acc | G7 mean | G7 z_q99 | G7 ok |")
        s.append("|---|---:|---|---:|---:|---:|---|---|---:|---:|---:|---:|---|")
        for r3 in pb["g3_rows"]:
            r7 = next((x for x in pb["g7_rows"] if x["dataset"] == r3["dataset"] and x["k"] == r3["k"]), {})
            rs = next((x for x in pb["g3_saturating_rows"] if x["dataset"] == r3["dataset"] and x["k"] == r3["k"]), {})
            s.append(f"| {r3['dataset']} | {r3['k']} | {r3['status']} | {_fmt(r3['mean_calls_exact_bonf'])} | "
                     f"{_fmt(r3['z_max_q99'])} | {_fmt(rs.get('mean_calls_exact_bonf'))} | {'yes' if r3['passed'] else 'NO'} | "
                     f"{r7.get('status', '–')} | {_fmt(r7.get('em_motif_frac'))} | {_fmt(r7.get('mean_acceptance_rate'))} | "
                     f"{_fmt(r7.get('mean_calls_exact_bonf'))} | {_fmt(r7.get('mix_z_max_q99'))} | "
                     f"{'yes' if r7.get('passed') else 'NO'} |")
        s.append("")

    _render_part_b_section(p05, "5. Part B — Primary Restricted Analysis (≥ 0.5× max, both groups)")
    _render_part_b_section(p07, "6. Part B — Sensitivity Analysis (≥ 0.7× max, both groups)")

    # ---- Section 7: Part C ----
    s.append("## 7. Part C — Read Depth & Device Selection\n")
    s.append(f"- **Read depth:** {pc['conclusion']}")
    s.append(f"- **Other limits:** {pc['other_limits_note']}")
    s.append(f"- **GPU scans:** `{tm['n_cuda_scans']}` / `{tm['n_scans']}` total scans "
             f"(`{tm.get('n_wy_cuda_scans', 0)}` / `{tm.get('n_wy_scans', 0)}` WY permutation scans).")
    s.append("- **HGSSE `device=\"auto\"` reasons (all scans):**")
    for rsn, cnt in sorted(tm.get("device_reasons", {}).items(), key=lambda kv: -kv[1]):
        s.append(f"  - `{rsn}`: {cnt}")
    s.append("")

    # ---- Section 8: What Was Not Checked ----
    s.append("## 8. What Was Not Checked\n")
    for item in out["not_checked"]:
        s.append(f"- {item}")
    s.append("")

    # ---- Section 9: Timings ----
    s.append("## 9. Timings (load-affected)\n")
    for k_t, v_t in tm.items():
        if isinstance(v_t, dict):
            continue
        s.append(f"- `{k_t}`: `{v_t}`")
    s.append("")
    return "\n".join(s) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--outdir", default=RESULTS_DIR)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--md-only", action="store_true")
    ap.add_argument("--record-g6", nargs=2, metavar=("JSON_T3", "JSON_T6"))
    ap.add_argument("--target", default=None)
    args = ap.parse_args()

    if args.record_g6:
        if not args.target:
            raise SystemExit("--record-g6 requires --target <target_json>")
        record_g6_and_render(args.record_g6[0], args.record_g6[1], args.target)
        return

    omp_env = os.environ.get("OMP_NUM_THREADS")
    if args.threads is not None:
        n_threads = max(1, min(int(args.threads), MAX_THREADS))
    elif omp_env is not None and omp_env.isdigit():
        n_threads = max(1, min(int(omp_env), MAX_THREADS))
    else:
        n_threads = MAX_THREADS

    stem = "binding_k34_followup_quick" if args.quick else "binding_k34_followup"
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
        n_wy_scans=0,
        n_wy_cuda_scans=0,
        scan_seconds=0.0,
        wy_seconds=0.0,
        gpu_lock_wait_seconds=0.0,
        load_seconds=0.0,
        fit_seconds=0.0,
        verify_seconds=0.0,
        device_reasons={},
        wy_device_reasons={},
        load_affected_note="Shared machine with gpu.lock contention; timings are load-affected.",
    )
    log = lambda s: print(s, flush=True)  # noqa: E731

    n_selex = 3 if args.quick else 8
    n_g3_sims = 6 if args.quick else 20
    n_g2_plants_per_ds = 4 if args.quick else 8
    n_mix_sims = 4 if args.quick else 10
    n_verify_boot = 100 if args.quick else 200
    n_wy_perm = 100 if args.quick else 1000

    # ---- Load datasets using binding_k34.py loaders ----
    t_load = time.perf_counter()
    log(f"Loading HT-SELEX top-{n_selex}, CTCF/MAX, and RBFOX2 via binding_k34...")
    selex_ds, selex_sel_meta = bk.select_selex_datasets(n_selex)
    cm_ds = bk.load_ctcf_max(args.quick)
    rb_ds = bk.load_rbfox2(args.quick)
    datasets = selex_ds + cm_ds + [rb_ds]
    # Sanity-verify PWM scoring matches binding_k34's fg_disc_ge05_mask on every dataset
    for d in datasets:
        lo = get_dataset_pwm_lo(d)
        maxsc = float(lo.max(axis=1).sum())
        sc_fg = score_anchored_windows(d["fg_disc"], lo)
        if not np.array_equal(sc_fg >= 0.5 * maxsc, np.asarray(d["fg_disc_ge05_mask"], dtype=bool)):
            raise RuntimeError(f"PWM score mismatch vs fg_disc_ge05_mask for {d['name']}")
    part_c = inspect_selex_depth_part_c(selex_ds)
    timing_acc["load_seconds"] = time.perf_counter() - t_load
    log(f"  Loaded {len(datasets)} datasets; PWM masks verified 100% identical to binding_k34.")

    # ---- Part A ----
    part_a = run_part_a(
        datasets, seed=args.seed, device_req=args.device, n_threads=n_threads,
        n_g3_sims=n_g3_sims, n_mix_sims=n_mix_sims, n_verify_boot=n_verify_boot,
        quick=args.quick, timing_sink=timing_acc, log=log,
    )

    # ---- Part B (0.5x primary, 0.7x sensitivity) ----
    part_b_05 = run_part_b_threshold(
        datasets, frac=0.5, tag="t05", seed=args.seed, device_req=args.device,
        n_threads=n_threads, n_g3_sims=n_g3_sims, n_g2_plants_per_ds=n_g2_plants_per_ds,
        n_mix_sims=n_mix_sims, n_verify_boot=n_verify_boot, n_wy_perm=n_wy_perm,
        quick=args.quick, timing_sink=timing_acc, log=log,
    )
    part_b_07 = run_part_b_threshold(
        datasets, frac=0.7, tag="t07", seed=args.seed, device_req=args.device,
        n_threads=n_threads, n_g3_sims=n_g3_sims, n_g2_plants_per_ds=n_g2_plants_per_ds,
        n_mix_sims=n_mix_sims, n_verify_boot=n_verify_boot, n_wy_perm=n_wy_perm,
        quick=args.quick, timing_sink=timing_acc, log=log,
    )

    gates = dict(part_b_05["gates"])
    gates["G6"] = dict(
        name="G6_determinism",
        threshold="Quick JSON identical (apart from timing fields) at OMP_NUM_THREADS=3 and OMP_NUM_THREADS=6",
        verdict="CHECK_EXTERNALLY",
    )

    not_checked = [
        "Orders k = 2, k = 5, and k = 6 were not scanned (scope is k = 3 and k = 4 only).",
        "Exd-Hox oligomer tables (selex_exdhox_slattery2011) were skipped in binding_k34.py (no raw read counts) and not used here.",
        "Slim / Jstacs comparator was not re-run on restricted reads (only primary HGSSE controls, verify, and WY permutation were run).",
        "RBFOX2 ENCFF002DHC is a deeply sub-binding concentration (~14 nM) with no replicate library, so it cannot produce candidates.",
        "CTCF and MAX background counts collapse under >=0.5x/0.7x restriction (MAX bg=2/0, CTCF bg=26/3) and earlier cycles are non-independent.",
        "A continuous binding-energy / biophysical affinity model (beyond the 2-component EM PWM+bg mixture and all-pairs logistic null) was not fit.",
        "Alternative motif-discovery PWMs (de novo or dinucleotide-aware) and alternative anchoring windows (beyond FLANK=2) were not tested.",
        "RBFOX2 read streaming remained at binding_k34.py's 500,000-read / 150,000-unique cap (not expanded to the full FASTQ).",
        "HT-SELEX fg.fa files on disk hold at most 20,000 bound reads; deeper sequencing was not available locally.",
    ]

    timing_acc["wall_seconds"] = time.perf_counter() - T0
    timing_acc = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in timing_acc.items()}

    out = dict(
        regime="binding_k34_followup",
        script="validation/binding_k34_followup.py",
        quick=bool(args.quick),
        git_commit=bk._git_commit(),
        hgsse_version=hgsse.__version__,
        seed=int(args.seed),
        device_requested=args.device,
        settings=dict(
            primary_threshold_frac=0.5,
            sensitivity_threshold_frac=0.7,
            flank=FLANK,
            min_maf=MIN_MAF,
            alpha=ALPHA,
            top_k_cap=TOP_K_CAP,
            n_g3_sims=n_g3_sims,
            n_g2_plants_per_ds=n_g2_plants_per_ds,
            n_mix_sims=n_mix_sims,
            n_verify_boot=n_verify_boot,
            n_wy_perm=n_wy_perm,
        ),
        selex_selection=selex_sel_meta,
        gates=gates,
        part_a=part_a,
        part_b_primary_05=part_b_05,
        part_b_sensitivity_07=part_b_07,
        part_c=part_c,
        not_checked=not_checked,
        timings=timing_acc,
    )

    os.makedirs(args.outdir, exist_ok=True)
    with open(jpath, "w") as f:
        json.dump(bk.jclean(out), f, indent=1)
    with open(mpath, "w") as f:
        f.write(render_md(bk.jclean(out)))
    log(f"\nwrote {jpath} and {mpath} in {timing_acc['wall_seconds']} s "
        f"(primary candidates: {part_b_05['n_candidate_groups']} grouped / {part_b_05['n_candidate_hits']} hits)")


if __name__ == "__main__":
    main()
