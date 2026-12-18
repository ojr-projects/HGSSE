#!/usr/bin/env python
"""Real-data validation of k-twins short-sequence defaults, search='nearest' (M10),
and stratified complete-case twins on Stanford HIVdb (PI, NRTI, NNRTI).

Reuses `validation/hivdb.py` loaders, encodings (`Xb_mut`, `missing="complete_case"`,
`min_maf=0.02`), `Topology.window(k, L - 1)`, and `clade_8` / `clade_16` strata:
  1. Restated GATE 3 (plan §21.5): under pure defaults (`search="staged"`), all calls
     run without error (no setting overridden) and the null 5% rejection count lies
     inside the exact binomial 95% range across all 18 short-sequence designs.
     (The superseded §16.17 availability/override-matching criterion is kept for
     reference as superseded.)
  2. Four-arm short-sequence null calibration (250 sets per design, quick: 40;
     18 designs = PI/NRTI/NNRTI x k in {2, 3} x {random_50_unstratified,
     random_50_clade_8, disjoint_unstratified}):
       a. defaults   (search="staged", nothing else set; M7.6e shift-only at k=2)
       b. nearest    (search="nearest", nothing else set; M10)
       c. shift_only (search="staged", widen=((2,1),(4,1),(8,1),(16,1)))
       d. overrides  (min_shift=1, max_shift=L, exclude_targets=False, widen=True)
  3. Scan-hit rows (selected targets, multi-seed and single-seed across the 4 arms,
     plus clade_8 / clade_16 complete-case and textbook targets; informational, no gate).
  4. Explicit scope statement and plain conclusion on calibration and twins found.

Run from repository root:
    .venv/bin/python validation/hivdb_twins.py --device cpu
    .venv/bin/python validation/hivdb_twins.py --device cpu --quick
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import subprocess
import sys
import time
import warnings

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, HERE)

import hgsse  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402
from hgsse import strata as hst  # noqa: E402
import hivdb  # noqa: E402

RESULTS_DIR = os.path.join(HERE, "results")
LOG05 = hivdb.LOG05

GATE3_CRITERION = (
    "Restated Gate 3 (plan §21.5): under pure defaults (search='staged', no shift/widen/"
    "exclude overrides), (1) every call runs without error and no setting has to be "
    "overridden for the call to run, and (2) across all 18 short-sequence null designs "
    "(PI, NRTI, NNRTI x k in {2, 3} x {random_50_unstratified, random_50_clade_8, "
    "disjoint_unstratified}; 250 sets, quick: 40), the one-sided 5% rejection count of "
    "z_rank lies inside the exact binomial 95% range [binom.ppf(0.025, n, 0.05), "
    "binom.ppf(0.975, n, 0.05)]. Twins found are reported, not gated; comparison with "
    "hand-set overrides is informational only."
)

GATE3_SUPERSEDED_CRITERION = (
    "SUPERSEDED (plan §16.17): Across all 6 (dataset, k) cells (PI, NRTI, NNRTI x k in "
    "{2, 3}, unstratified scan hits): (1) pure defaults run without error; (2) twin "
    "availability mean_n_found >= 6.0 (of 8) and shortfall_frac <= 0.30; (3) across 10 "
    "seeds (quick: 3), defaults reproduce override aggregate z_rank and pooled "
    "lambda_q95 within sampling noise: |mean_def - mean_ov| <= 2 * sqrt(sd_def^2 + "
    "sd_ov^2) or |mean_def - mean_ov| / max(|mean_ov|, 1.0) <= 0.15."
)

SHIFT_ONLY_WIDEN = ((2, 1), (4, 1), (8, 1), (16, 1))

ARMS = [
    ("defaults", "defaults (search='staged')"),
    ("nearest", "nearest (search='nearest')"),
    ("shift_only", "shift-only at every k (widen=((2,1),(4,1),(8,1),(16,1)))"),
    ("overrides", "overrides (min_shift=1, max_shift=L, exclude_targets=False, widen=True)"),
]


def _arm_kwargs(arm_key, L):
    if arm_key == "defaults":
        return {}
    if arm_key == "nearest":
        return dict(search="nearest")
    if arm_key == "shift_only":
        return dict(search="staged", widen=SHIFT_ONLY_WIDEN)
    if arm_key == "overrides":
        return dict(min_shift=1, max_shift=int(L), exclude_targets=False, widen=True)
    raise ValueError(f"unknown arm: {arm_key}")


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "-C", REPO, "rev-parse", "--short", "HEAD"], cwd=REPO, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


@contextlib.contextmanager
def capture_warnings(sink, context_label):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        yield
    counts = {}
    examples = {}
    for w in rec:
        cat = w.category.__name__
        msg = str(w.message)
        counts[cat] = counts.get(cat, 0) + 1
        if cat not in examples:
            examples[cat] = msg
    for cat in sorted(counts):
        sink.append(dict(
            context=context_label,
            category=cat,
            count=int(counts[cat]),
            example_message=examples[cat],
        ))


def _twin_count_buckets(c0, c1_3, c4_7, c8):
    tot = int(c0) + int(c1_3) + int(c4_7) + int(c8)
    denom = max(tot, 1)
    return dict(
        frac_0=float(c0 / denom) if tot else None,
        frac_1_3=float(c1_3 / denom) if tot else None,
        frac_4_7=float(c4_7 / denom) if tot else None,
        frac_8=float(c8 / denom) if tot else None,
        counts={"0": int(c0), "1_3": int(c1_3), "4_7": int(c4_7), "8": int(c8)},
    )


def _buckets_from_array(n_found_arr):
    arr = np.asarray(n_found_arr, dtype=np.int64)
    c0 = int(np.sum(arr == 0))
    c1_3 = int(np.sum((arr >= 1) & (arr <= 3)))
    c4_7 = int(np.sum((arr >= 4) & (arr <= 7)))
    c8 = int(np.sum(arr == 8))
    return c0, c1_3, c4_7, c8


def _tied_comparison_counts(tr):
    """Count tied target-twin score comparisons over used targets using public TwinResult fields."""
    if not len(tr) or not np.any(tr.used):
        return 0, 0
    tu = np.asarray(tr.target_score[tr.used], dtype=np.float64)
    W = np.asarray(tr.twin_score[tr.used], dtype=np.float64)
    valid = np.isfinite(W)
    n_cmp = int(valid.sum())
    n_tie = int((valid & (W == tu[:, None])).sum())
    return n_tie, n_cmp


def _aggregate_param_quantiles(param_dicts, include_shortfall=False):
    """Aggregate per-set quantile dicts read from tr.params['twin_distance'] or ['twins_per_target']."""
    valid = [d for d in param_dicts if isinstance(d, dict) and (d.get("n") or 0) > 0]
    if not valid:
        out = dict(n_total=0, n_sets_nonempty=0, aggregation="mean_over_sets")
        if include_shortfall:
            out["n_short_total"] = sum(int(d.get("n_short", 0) or 0) for d in param_dicts if isinstance(d, dict))
            out["n_no_twins_total"] = sum(int(d.get("n_no_twins", 0) or 0) for d in param_dicts if isinstance(d, dict))
        return out
    n_tot = sum(int(d["n"]) for d in valid)
    w_mean = sum(float(d["mean"]) * int(d["n"]) for d in valid) / max(n_tot, 1)
    out = dict(
        n_total=int(n_tot),
        n_sets_nonempty=int(len(valid)),
        aggregation="mean_over_sets",
        mean=float(w_mean),
        min=float(min(float(d["min"]) for d in valid)),
        q10=float(np.mean([float(d["q10"]) for d in valid])),
        q25=float(np.mean([float(d["q25"]) for d in valid])),
        median=float(np.mean([float(d["median"]) for d in valid])),
        q75=float(np.mean([float(d["q75"]) for d in valid])),
        q90=float(np.mean([float(d["q90"]) for d in valid])),
        max=float(max(float(d["max"]) for d in valid)),
    )
    if include_shortfall:
        out["n_short_total"] = sum(int(d.get("n_short", 0) or 0) for d in param_dicts if isinstance(d, dict))
        out["n_no_twins_total"] = sum(int(d.get("n_no_twins", 0) or 0) for d in param_dicts if isinstance(d, dict))
    return out


def _load_previous_run(prev_arg, stem):
    if not prev_arg or prev_arg == "none":
        return None
    rel = f"validation/results/{stem}.json"
    if prev_arg == "git:HEAD":
        try:
            raw = subprocess.check_output(
                ["git", "show", f"HEAD:{rel}"], cwd=REPO, stderr=subprocess.DEVNULL
            ).decode()
            old = json.loads(raw)
            src = f"git:HEAD:{rel}"
        except Exception:
            return None
    else:
        if not os.path.exists(prev_arg):
            return None
        with open(prev_arg) as f:
            old = json.load(f)
        src = os.path.relpath(prev_arg, REPO) if prev_arg.startswith(REPO) else prev_arg

    gates_old = old.get("gates") or {}
    g3_old = gates_old.get("gate3") or {}
    g3_sup_old = gates_old.get("gate3_superseded") or g3_old
    cells = []
    for c in g3_sup_old.get("cells", []):
        cells.append(dict(
            dataset=c["dataset"],
            k=int(c["k"]),
            n_targets=int(c["n_targets"]),
            n_seeds=int(c["n_seeds"]),
            defaults_n_found=c["defaults_n_found"],
            defaults_shortfall=c["defaults_shortfall"],
            defaults_z_rank=c["defaults_z_rank"],
            defaults_lambda_q95=c["defaults_lambda_q95"],
            overrides_n_found=c["overrides_n_found"],
            overrides_shortfall=c["overrides_shortfall"],
            overrides_z_rank=c["overrides_z_rank"],
            overrides_lambda_q95=c["overrides_lambda_q95"],
            availability_pass=bool(c["availability_pass"]),
            z_rank_agree_pass=bool(c["z_rank_agree_pass"]),
            lambda_q95_agree_pass=bool(c["lambda_q95_agree_pass"]),
            cell_pass=bool(c["cell_pass"]),
        ))
    nulls = []
    for nr in old.get("null_calibration", []):
        if "arm" in nr and nr["arm"] != "defaults":
            continue
        nulls.append(dict(
            dataset=nr["dataset"],
            k=int(nr["k"]),
            mode=nr["mode"],
            mean_n_found=nr.get("mean_n_found"),
            mean_shortfall_frac=nr.get("mean_shortfall_frac"),
            widen_tol_frac=nr.get("widen_tol_frac"),
            z_rank_mean=nr.get("z_rank_mean"),
            z_rank_sd=nr.get("z_rank_sd"),
            n_rej_5pct_rank=nr.get("n_rej_5pct_rank"),
            n_sets_valid=nr.get("n_sets_valid"),
            rej_5pct_rank_onesided=nr.get("rej_5pct_rank_onesided"),
            rej_5pct_rank_ci95=nr.get("rej_5pct_rank_ci95"),
            binom95_count_range=nr.get("binom95_count_range"),
            outside_binom95=nr.get("outside_binom95"),
            binom95_status=nr.get("binom95_status"),
        ))
    n_in_tot = sum(1 for nr in nulls if nr.get("outside_binom95") is False)
    n_in_k2 = sum(1 for nr in nulls if nr["k"] == 2 and nr.get("outside_binom95") is False)
    n_in_k3 = sum(1 for nr in nulls if nr["k"] == 3 and nr.get("outside_binom95") is False)
    return dict(
        source=src,
        git_commit=old.get("git_commit"),
        quick=old.get("quick"),
        n_seeds=old.get("n_seeds"),
        n_null_sets=old.get("n_null_sets"),
        gate3_passed=bool(g3_old.get("passed")),
        gate3_superseded_passed=bool(g3_sup_old.get("passed")),
        gate3_cells=cells,
        null_calibration=nulls,
        null_inside_total=int(n_in_tot),
        null_inside_k2=int(n_in_k2),
        null_inside_k3=int(n_in_k3),
    )


def _summarize_twin_result(tr, *, res=None, label_info=None):
    d = tr.to_dict()
    a = d["aggregate"]
    p = d["pooled"]
    prm = d["params"]

    n_bonf_twin = None
    lam_q95 = hivdb._fl(p.get("lambda_q95"))
    if res is not None and lam_q95 is not None and len(res.hits):
        lam_use = max(float(lam_q95), 1.0)
        g2_adj = np.asarray(res.hits.g2, float) / lam_use
        lp_tw = np.array([
            (math.log(2.0) + stats.norm.logsf(math.sqrt(max(g, 0.0)))) / math.log(10.0)
            for g in g2_adj
        ])
        n_bonf_twin = int(np.sum(lp_tw + math.log10(max(int(res.n_evaluated), 1)) <= LOG05))
    elif res is not None:
        n_bonf_twin = 0

    elig_arr = np.asarray(tr.n_eligible, dtype=np.float64) if (tr.n_eligible is not None and len(tr)) else None
    n_widen_tol = int(prm.get("n_widen_tol", 0) or 0)
    n_tgt_int = int(d["n_targets"])
    c0, c1_3, c4_7, c8 = _buckets_from_array(tr.n_found)
    n_tie, n_cmp = _tied_comparison_counts(tr)

    out = dict(
        **(label_info or {}),
        n_targets=n_tgt_int,
        n_used=int(d["n_used"]),
        mean_n_found=float(np.mean(tr.n_found)) if len(tr) else 0.0,
        min_n_found=int(np.min(tr.n_found)) if len(tr) else 0,
        max_n_found=int(np.max(tr.n_found)) if len(tr) else 0,
        n_shortfall=int(d["n_shortfall"]),
        shortfall_frac=float(np.mean(tr.shortfall)) if len(tr) else 0.0,
        twins_count_buckets=_twin_count_buckets(c0, c1_3, c4_7, c8),
        n_no_twins=int(d["n_no_twins"]),
        n_widened=int(d["n_widened"]),
        widen_level_counts=d["widen_level_counts"],
        search_resolved=prm.get("search"),
        widen_scope=prm.get("widen_scope"),
        widen_tol_available=prm.get("widen_tol_available"),
        widen_tol_scope=prm.get("widen_tol_scope"),
        n_widen_tol=n_widen_tol,
        frac_widen_tol=(n_widen_tol / n_tgt_int) if n_tgt_int else 0.0,
        median_n_eligible=hivdb._fl(d.get("median_n_eligible")),
        mean_n_eligible=float(np.mean(elig_arr)) if elig_arr is not None else None,
        q25_n_eligible=float(np.quantile(elig_arr, 0.25)) if elig_arr is not None else None,
        q75_n_eligible=float(np.quantile(elig_arr, 0.75)) if elig_arr is not None else None,
        min_n_eligible=int(np.min(elig_arr)) if elig_arr is not None else None,
        max_n_eligible=int(np.max(elig_arr)) if elig_arr is not None else None,
        min_shift_level_counts=d.get("min_shift_level_counts"),
        min_shift_range=d.get("min_shift_range"),
        max_shift_range=d.get("max_shift_range"),
        exclude_targets_resolved=prm.get("exclude_targets"),
        target_locus_cover=hivdb._fl(prm.get("target_locus_cover")),
        widen_resolved=prm.get("widen"),
        targets_prespecified=prm.get("targets_prespecified"),
        n_tied_comparisons=int(n_tie),
        n_total_comparisons=int(n_cmp),
        tied_comparison_frac=float(n_tie / n_cmp) if n_cmp else None,
        z_rank=hivdb._fl(a.get("z_rank")),
        p_rank=hivdb._fl(a.get("p_rank")),
        z_perm=hivdb._fl(a.get("z_perm")),
        p_perm=hivdb._fl(a.get("p_perm")),
        p_perm_mc=hivdb._fl(a.get("p_perm_mc")),
        z_paired=hivdb._fl(a.get("z_paired")),
        p_paired=hivdb._fl(a.get("p_paired")),
        aggregate_valid=bool(a.get("valid")),
        pooled_n=int(p.get("n", 0)),
        pooled_lambda_median=hivdb._fl(p.get("lambda_median")),
        pooled_lambda_q95=lam_q95,
        n_bonferroni_twin=n_bonf_twin,
        seconds=round(float(tr.seconds), 4),
    )
    if "twin_distance" in prm:
        out["twin_distance_params"] = prm["twin_distance"]
    if "twins_per_target" in prm:
        out["twins_per_target_params"] = prm["twins_per_target"]
    return out


def _textbook_cols(ds, targets):
    valid = np.asarray(ds.col_valid, bool)
    cols_list, names = [], []
    for tname, muts in targets:
        ms = sorted(muts, key=lambda x: x[0])
        cols = [p - 1 for p, _ in ms]
        if all(valid[c] for c in cols):
            cols_list.append(cols)
            names.append(tname)
    if not cols_list:
        return np.zeros((0, 0), np.int64), []
    return np.ascontiguousarray(np.array(cols_list, dtype=np.int64)), names


def _disjoint_targets(ds, k, rng):
    """Sample site-disjoint valid k-tuples from ds (no shared locus across targets)."""
    valid_loci = np.flatnonzero(np.asarray(ds.col_valid, bool))
    n_t = len(valid_loci) // k
    if n_t == 0:
        return np.zeros((0, k), np.int64)
    perm = rng.permutation(valid_loci)[: n_t * k].reshape(n_t, k)
    return np.ascontiguousarray(np.sort(perm, axis=1))


def run_null_calibration(ds, topo, dname, k, ss8, n_sets, threads, base_seed, warn_sink):
    """Short-sequence null calibration on identical random pre-specified sets across 4 arms."""
    rng = np.random.default_rng(base_seed + 5000 + 100 * k + sum(ord(c) for c in dname))
    modes = [
        ("random_50_unstratified", None, "random_50"),
        ("random_50_clade_8", ss8, "random_50"),
        ("disjoint_unstratified", None, "disjoint"),
    ]
    rows = []
    for mode_name, ss_use, geom in modes:
        # Pre-generate the exact target sets once per mode so all 4 arms share identical sets
        # and the defaults arm preserves exact RNG correspondence with prior runs.
        cols_list = []
        for _r in range(n_sets):
            if geom == "random_50":
                _, cols = hivdb.sample_window_candidates(ds, topo, 50, rng)
            else:
                cols = _disjoint_targets(ds, k, rng)
            cols_list.append(np.ascontiguousarray(cols))
        n_tgt_per_set = int(cols_list[0].shape[0]) if cols_list else 0
        kw_strata = (
            dict(strata=ss_use, min_stratum_size=hivdb.MIN_STRATUM_SIZE)
            if ss_use is not None
            else dict(min_complete=hivdb.MIN_COMPLETE)
        )

        for arm_key, arm_label in ARMS:
            arm_kw = _arm_kwargs(arm_key, ds.L)
            t_arm = time.time()
            zr_list, pr_list = [], []
            zp_list, pp_list = [], []
            zpa_list, ppa_list = [], []
            found_list, short_list = [], []
            c0 = c1_3 = c4_7 = c8 = 0
            msl_totals = {}
            wl_totals = {}
            n_widen_tol_total = 0
            n_targets_total = 0
            n_tie_total = 0
            n_cmp_total = 0
            n_sets_empty = 0
            n_errors = 0
            errors = []
            all_elig = []
            td_params_list = []
            tpt_params_list = []

            ctx = f"null_{dname}_k{k}_{mode_name}_{arm_key}"
            with capture_warnings(warn_sink, ctx):
                for r, cols in enumerate(cols_list):
                    try:
                        tr = cal.twin_background(
                            ds, cols, n_twins=8, selected=False, n_permutations=0,
                            seed=base_seed + r, n_threads=threads, **kw_strata, **arm_kw
                        )
                    except Exception as exc:
                        n_errors += 1
                        msg = f"{type(exc).__name__}: {exc}"
                        if msg not in errors and len(errors) < 5:
                            errors.append(msg)
                        continue

                    a = tr.aggregate
                    if a.get("valid") and a.get("z_rank") is not None and np.isfinite(a["z_rank"]):
                        zr_list.append(float(a["z_rank"]))
                        pr_list.append(float(a["p_rank"]))
                        if a.get("z_perm") is not None and np.isfinite(a["z_perm"]) and a.get("p_perm") is not None:
                            zp_list.append(float(a["z_perm"]))
                            pp_list.append(float(a["p_perm"]))
                        if a.get("z_paired") is not None and np.isfinite(a["z_paired"]) and a.get("p_paired") is not None:
                            zpa_list.append(float(a["z_paired"]))
                            ppa_list.append(float(a["p_paired"]))
                    else:
                        n_sets_empty += 1

                    found_list.append(float(np.mean(tr.n_found)) if len(tr) else 0.0)
                    short_list.append(float(np.mean(tr.shortfall)) if len(tr) else 0.0)
                    b0, b13, b47, b8 = _buckets_from_array(tr.n_found)
                    c0 += b0
                    c1_3 += b13
                    c4_7 += b47
                    c8 += b8
                    if tr.min_shift_level is not None:
                        for lv, cnt in zip(*np.unique(tr.min_shift_level, return_counts=True)):
                            msl_totals[str(int(lv))] = msl_totals.get(str(int(lv)), 0) + int(cnt)
                    if tr.widen_level is not None:
                        for lv, cnt in zip(*np.unique(tr.widen_level, return_counts=True)):
                            wl_totals[str(int(lv))] = wl_totals.get(str(int(lv)), 0) + int(cnt)
                    n_widen_tol_total += int(tr.params.get("n_widen_tol", 0) or 0)
                    n_targets_total += len(tr)
                    ntie, ncmp = _tied_comparison_counts(tr)
                    n_tie_total += ntie
                    n_cmp_total += ncmp
                    if tr.n_eligible is not None and len(tr):
                        all_elig.append(np.asarray(tr.n_eligible, dtype=np.float64))
                    if "twin_distance" in tr.params:
                        td_params_list.append(tr.params["twin_distance"])
                    if "twins_per_target" in tr.params:
                        tpt_params_list.append(tr.params["twins_per_target"])

            n_val = len(zr_list)
            zr = np.asarray(zr_list, float)
            pr = np.asarray(pr_list, float)
            zp = np.asarray(zp_list, float)
            pp = np.asarray(pp_list, float)
            zpa = np.asarray(zpa_list, float)
            ppa = np.asarray(ppa_list, float)

            tot_msl = max(sum(msl_totals.values()), 1)
            msl_fracs = {lv: cnt / tot_msl for lv, cnt in sorted(msl_totals.items())}
            tot_wl = max(sum(wl_totals.values()), 1)
            wl_fracs = {lv: cnt / tot_wl for lv, cnt in sorted(wl_totals.items())}
            elig_cat = np.concatenate(all_elig) if all_elig else None

            ks_p = hivdb._fl(stats.kstest(pr, "uniform").pvalue) if n_val >= 5 else None
            n_rej_5 = int(np.sum(pr < 0.05)) if n_val else 0
            rej_5 = float(n_rej_5 / n_val) if n_val else None
            rej_5_two = float(np.mean(np.abs(zr) >= stats.norm.isf(0.025))) if n_val else None
            ci_lo = ci_hi = b_lo = b_hi = binom_p = None
            outside_binom = None
            binom_status = "no_valid_sets" if n_errors else None
            if n_val:
                ci = stats.binomtest(n_rej_5, n_val, 0.05).proportion_ci(confidence_level=0.95)
                ci_lo, ci_hi = float(ci.low), float(ci.high)
                b_lo = int(stats.binom.ppf(0.025, n_val, 0.05))
                b_hi = int(stats.binom.ppf(0.975, n_val, 0.05))
                binom_p = float(stats.binomtest(n_rej_5, n_val, 0.05).pvalue)
                outside_binom = bool(n_rej_5 < b_lo or n_rej_5 > b_hi)
                if n_rej_5 > b_hi:
                    binom_status = "high (anti-conservative)"
                elif n_rej_5 < b_lo:
                    binom_status = "low (conservative)"
                else:
                    binom_status = "within"

            rows.append(dict(
                arm=arm_key,
                arm_label=arm_label,
                dataset=dname,
                k=int(k),
                mode=mode_name,
                geometry=geom,
                stratified=(ss_use is not None),
                n_sets_requested=int(n_sets),
                n_sets_valid=int(n_val),
                n_sets_empty=int(n_sets_empty),
                n_errors=int(n_errors),
                errors=errors,
                n_targets_per_set=n_tgt_per_set,
                mean_n_found=float(np.mean(found_list)) if found_list else None,
                mean_shortfall_frac=float(np.mean(short_list)) if short_list else None,
                twins_count_buckets=_twin_count_buckets(c0, c1_3, c4_7, c8),
                median_n_eligible=float(np.median(elig_cat)) if elig_cat is not None else None,
                q25_n_eligible=float(np.quantile(elig_cat, 0.25)) if elig_cat is not None else None,
                q75_n_eligible=float(np.quantile(elig_cat, 0.75)) if elig_cat is not None else None,
                min_shift_level_fracs=msl_fracs,
                widen_level_fracs=wl_fracs,
                n_widen_tol_total=int(n_widen_tol_total),
                n_targets_total=int(n_targets_total),
                widen_tol_frac=float(n_widen_tol_total / n_targets_total) if n_targets_total else None,
                n_tied_comparisons=int(n_tie_total),
                n_total_comparisons=int(n_cmp_total),
                tied_comparison_frac=float(n_tie_total / n_cmp_total) if n_cmp_total else None,
                twin_distance_params=_aggregate_param_quantiles(td_params_list) if td_params_list else None,
                twins_per_target_params=_aggregate_param_quantiles(tpt_params_list, include_shortfall=True) if tpt_params_list else None,
                z_rank_mean=float(np.mean(zr)) if n_val else None,
                z_rank_sd=float(np.std(zr, ddof=1)) if n_val > 1 else None,
                n_rej_5pct_rank=int(n_rej_5) if n_val else None,
                rej_5pct_rank_onesided=rej_5,
                rej_5pct_rank_ci95=[ci_lo, ci_hi],
                binom95_count_range=[b_lo, b_hi] if b_lo is not None else None,
                binom95_rate_range=[b_lo / n_val, b_hi / n_val] if b_lo is not None else None,
                binom_p_rank=binom_p,
                outside_binom95=outside_binom,
                binom95_status=binom_status,
                rej_5pct_rank_twosided=rej_5_two,
                ks_p_rank=ks_p,
                z_perm_mean=float(np.mean(zp)) if len(zp) else None,
                z_perm_sd=float(np.std(zp, ddof=1)) if len(zp) > 1 else None,
                rej_5pct_perm=float(np.mean(pp < 0.05)) if len(pp) else None,
                z_paired_mean=float(np.mean(zpa)) if len(zpa) else None,
                z_paired_sd=float(np.std(zpa, ddof=1)) if len(zpa) > 1 else None,
                rej_5pct_paired=float(np.mean(ppa < 0.05)) if len(ppa) else None,
                arm_seconds=round(time.time() - t_arm, 2),
            ))
    return rows


def _agg_stats(runs, key):
    vals = [x[key] for x in runs if x.get(key) is not None and np.isfinite(x[key])]
    if not vals:
        return dict(mean=None, sd=None, min=None, max=None)
    return dict(
        mean=float(np.mean(vals)),
        sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        min=float(np.min(vals)),
        max=float(np.max(vals)),
    )


def _compute_arm_verdicts(null_rows):
    verdicts = {}
    for arm_key, arm_label in ARMS:
        arows = [r for r in null_rows if r["arm"] == arm_key]
        total_err = sum(int(r.get("n_errors", 0)) for r in arows)
        per_k = {}
        for kv in (2, 3):
            krows = [r for r in arows if r["k"] == kv]
            n_in = sum(1 for r in krows if r.get("outside_binom95") is False)
            n_hi = sum(1 for r in krows if r.get("binom95_status") == "high (anti-conservative)")
            n_lo = sum(1 for r in krows if r.get("binom95_status") == "low (conservative)")
            k_err = sum(int(r.get("n_errors", 0)) for r in krows)
            nfs = [r["mean_n_found"] for r in krows if r.get("mean_n_found") is not None]
            f0s = [r["twins_count_buckets"]["frac_0"] for r in krows if (r.get("twins_count_buckets") or {}).get("frac_0") is not None]
            f8s = [r["twins_count_buckets"]["frac_8"] for r in krows if (r.get("twins_count_buckets") or {}).get("frac_8") is not None]
            zms = [r["z_rank_mean"] for r in krows if r.get("z_rank_mean") is not None]
            rjs = [r["rej_5pct_rank_onesided"] for r in krows if r.get("rej_5pct_rank_onesided") is not None]
            tols = [r["widen_tol_frac"] for r in krows if r.get("widen_tol_frac") is not None]
            ties = [r["tied_comparison_frac"] for r in krows if r.get("tied_comparison_frac") is not None]
            per_k[f"k{kv}"] = dict(
                n_designs=len(krows),
                n_inside=int(n_in),
                n_high=int(n_hi),
                n_low=int(n_lo),
                n_errors=int(k_err),
                calibrated=bool(k_err == 0 and len(krows) == 9 and n_in == 9),
                mean_n_found_range=[float(min(nfs)), float(max(nfs))] if nfs else None,
                mean_n_found_avg=float(np.mean(nfs)) if nfs else None,
                frac_0_range=[float(min(f0s)), float(max(f0s))] if f0s else None,
                frac_8_range=[float(min(f8s)), float(max(f8s))] if f8s else None,
                z_rank_mean_range=[float(min(zms)), float(max(zms))] if zms else None,
                rej_5pct_range=[float(min(rjs)), float(max(rjs))] if rjs else None,
                widen_tol_frac_range=[float(min(tols)), float(max(tols))] if tols else None,
                tied_comparison_frac_range=[float(min(ties)), float(max(ties))] if ties else None,
            )
        n_in_tot = per_k["k2"]["n_inside"] + per_k["k3"]["n_inside"]
        verdicts[arm_key] = dict(
            arm=arm_key,
            label=arm_label,
            n_designs_total=len(arows),
            n_inside_total=int(n_in_tot),
            all_18_calibrated=bool(total_err == 0 and len(arows) == 18 and n_in_tot == 18),
            total_errors=int(total_err),
            **per_k,
        )
    return verdicts


def _build_conclusion(arm_verdicts, gate3):
    def _arm_summary(kkey):
        cal_names = [v["arm"] for v in arm_verdicts.values() if v[kkey]["calibrated"]]
        uncal = [
            f"{v['arm']} ({v[kkey]['n_inside']}/9)"
            for v in arm_verdicts.values()
            if not v[kkey]["calibrated"]
        ]
        return cal_names, uncal

    cal_k2, uncal_k2 = _arm_summary("k2")
    cal_k3, uncal_k3 = _arm_summary("k3")
    cal_all = [v["arm"] for v in arm_verdicts.values() if v["all_18_calibrated"]]

    cost_parts = []
    for arm_key, _ in ARMS:
        v = arm_verdicts[arm_key]
        k2, k3 = v["k2"], v["k3"]
        k2_nf = k2["mean_n_found_range"]
        k3_nf = k3["mean_n_found_range"]
        k2_txt = f"{k2_nf[0]:.2f}–{k2_nf[1]:.2f}/8" if k2_nf else "n/a"
        k3_txt = f"{k3_nf[0]:.2f}–{k3_nf[1]:.2f}/8" if k3_nf else "n/a"
        k2_f0 = k2["frac_0_range"]
        k3_f0 = k3["frac_0_range"]
        f0_txt = (
            f"0-twin share k=2 {100*k2_f0[0]:.1f}–{100*k2_f0[1]:.1f}%, "
            f"k=3 {100*k3_f0[0]:.1f}–{100*k3_f0[1]:.1f}%"
            if (k2_f0 and k3_f0) else ""
        )
        cost_parts.append(
            f"{arm_key}: k=2 {k2['n_inside']}/9 (twins {k2_txt}), "
            f"k=3 {k3['n_inside']}/9 (twins {k3_txt}; {f0_txt})"
        )

    lines = [
        f"Restated Gate 3 (pure defaults): {'PASS' if gate3['passed'] else 'FAIL'} "
        f"({gate3['n_designs_inside']}/18 designs inside the exact binomial 95% range; "
        f"k=2: {gate3['n_k2_inside']}/9, k=3: {gate3['n_k3_inside']}/9; "
        f"defaults errors: {gate3['defaults_errors']}).",
        f"Calibrated at k = 2 (9/9 inside binom95): {', '.join(cal_k2) if cal_k2 else 'none'}"
        + (f" (not calibrated: {', '.join(uncal_k2)})." if uncal_k2 else "."),
        f"Calibrated at k = 3 (9/9 inside binom95): {', '.join(cal_k3) if cal_k3 else 'none'}"
        + (f" (not calibrated: {', '.join(uncal_k3)})." if uncal_k3 else "."),
        f"Calibrated across all 18 designs (18/18): {', '.join(cal_all) if cal_all else 'none'}.",
        "Twins-found trade-off per arm — " + "; ".join(cost_parts) + ".",
    ]
    return " ".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--md-only", action="store_true")
    ap.add_argument("--previous", default="git:HEAD",
                    help="Previous result JSON for comparison ('git:HEAD', path, or 'none')")
    args = ap.parse_args()
    if args.threads > 12:
        args.threads = 12
    dev_used = "cpu" if args.device == "auto" else args.device
    if dev_used != "cpu":
        raise SystemExit("hivdb_twins.py uses complete_case and strata, which run on --device cpu")

    stem = "hivdb_twins.quick" if args.quick else "hivdb_twins"
    os.makedirs(RESULTS_DIR, exist_ok=True)
    jpath = os.path.join(RESULTS_DIR, stem + ".json")
    mpath = os.path.join(RESULTS_DIR, stem + ".md")

    if args.md_only:
        with open(jpath) as f:
            out = json.load(f)
        if args.previous != "git:HEAD" and args.previous != "none":
            prev_obj = _load_previous_run(args.previous, stem)
            if prev_obj is not None:
                out["previous_run"] = prev_obj
        with open(mpath, "w") as f:
            f.write(render_md(out))
        print(f"re-rendered {mpath}")
        return

    T0 = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731
    warn_sink = []
    prev_run = _load_previous_run(args.previous, stem)

    n_seeds = 3 if args.quick else 10
    n_null_sets = 40 if args.quick else 250

    records = []              # Single-seed comparisons across arms, strata, textbook
    scan_hits_multiseed = []  # Multi-seed unstratified scan-hit rows across all 4 arms (no gate)
    gate3_superseded_cells = []
    null_rows = []            # 4-arm null calibration rows (18 designs x 4 arms = 72 rows)
    provenance_checks = []
    strata_meta = {}

    for dname, fname in hivdb.DATASETS:
        log(f"Loading {dname} ({fname})...")
        D = hivdb.load_hivdb(dname, fname)
        with capture_warnings(warn_sink, f"ds_{dname}"):
            ds = hgsse.Dataset.from_numpy(
                D["Xb_mut"], alphabet="binary", reduction="native",
                missing="complete_case", min_maf=hivdb.MIN_MAF, compact=False,
            )
            cl8 = hst.strata_from_clades(
                D["Xp"], n_clades=8, min_size=hivdb.MIN_STRATUM_SIZE, small="merge", missing="."
            )
            ss8 = hst.SampleStrata.from_labels(
                cl8.labels, ds.bits, min_stratum_size=hivdb.MIN_STRATUM_SIZE, n_threads=args.threads
            )
            strata_meta[dname] = {"clade_8": cl8.summary()}
            ss16 = None
            if not args.quick:
                cl16 = hst.strata_from_clades(
                    D["Xp"], n_clades=16, min_size=hivdb.MIN_STRATUM_SIZE, small="merge", missing="."
                )
                ss16 = hst.SampleStrata.from_labels(
                    cl16.labels, ds.bits, min_stratum_size=hivdb.MIN_STRATUM_SIZE, n_threads=args.threads
                )
                strata_meta[dname]["clade_16"] = cl16.summary()

        for k in (2, 3):
            topo = hgsse.Topology.window(k, ds.L - 1, max_rows=10_000_000)
            with capture_warnings(warn_sink, f"scan_{dname}_k{k}_unstrat"):
                res_un = hgsse.scan(
                    ds, topo, metric="g2", top_k=hivdb.TOP_K_CAP, histogram=True,
                    max_log10_p_bonf=LOG05, exact_p=True, n_threads=args.threads, device="cpu",
                    min_complete=hivdb.MIN_COMPLETE,
                )
            with capture_warnings(warn_sink, f"scan_{dname}_k{k}_clade8"):
                res_s8 = hgsse.scan(
                    ds, topo, metric="g2", top_k=hivdb.TOP_K_CAP, histogram=True,
                    max_log10_p_bonf=LOG05, exact_p=True, n_threads=args.threads, device="cpu",
                    strata=ss8, min_stratum_size=hivdb.MIN_STRATUM_SIZE,
                )
            res_s16 = None
            if ss16 is not None:
                with capture_warnings(warn_sink, f"scan_{dname}_k{k}_clade16"):
                    res_s16 = hgsse.scan(
                        ds, topo, metric="g2", top_k=hivdb.TOP_K_CAP, histogram=True,
                        max_log10_p_bonf=LOG05, exact_p=True, n_threads=args.threads, device="cpu",
                        strata=ss16, min_stratum_size=hivdb.MIN_STRATUM_SIZE,
                    )

            cols_hits_un = np.ascontiguousarray(res_un.hits.columns, dtype=np.int64)
            cols_hits_s8 = np.ascontiguousarray(res_s8.hits.columns, dtype=np.int64)
            tb_raw = hivdb.TEXTBOOK_PAIRS[dname] if k == 2 else hivdb.TEXTBOOK_TRIPLES[dname]
            cols_tb, tb_names = _textbook_cols(ds, tb_raw)

            if dname == "PI" and k == 2 and cols_tb.shape[0] > 0:
                with capture_warnings(warn_sink, "provenance_check_selected_none"):
                    tr_none = cal.twin_background(
                        ds, cols_tb, n_twins=8, min_complete=hivdb.MIN_COMPLETE,
                        seed=args.seed, n_threads=args.threads,
                    )
                provenance_checks.append(dict(
                    dataset=dname, k=k,
                    targets_prespecified=tr_none.params.get("targets_prespecified"),
                    p_rank_reported=tr_none.aggregate.get("p_rank") is not None,
                ))

            # Single-seed comparisons across arms, strata, and textbook targets
            configs = []
            for arm_key, _ in ARMS:
                configs.append((
                    "unstratified", "scan_hits", cols_hits_un, res_un, None, True,
                    dict(min_complete=hivdb.MIN_COMPLETE), arm_key, _arm_kwargs(arm_key, ds.L)
                ))
            for arm_key, _ in ARMS:
                configs.append((
                    "clade_8", "scan_hits", cols_hits_s8, res_s8, ss8, True,
                    dict(min_stratum_size=hivdb.MIN_STRATUM_SIZE), arm_key, _arm_kwargs(arm_key, ds.L)
                ))
            if res_s16 is not None and len(res_s16.hits):
                cols_hits_s16 = np.ascontiguousarray(res_s16.hits.columns, dtype=np.int64)
                for arm_key in ("defaults", "nearest"):
                    configs.append((
                        "clade_16", "scan_hits", cols_hits_s16, res_s16, ss16, True,
                        dict(min_stratum_size=hivdb.MIN_STRATUM_SIZE), arm_key, _arm_kwargs(arm_key, ds.L)
                    ))
            if cols_tb.shape[0] > 0:
                for arm_key, _ in ARMS:
                    configs.append((
                        "unstratified", "textbook", cols_tb, None, None, False,
                        dict(min_complete=hivdb.MIN_COMPLETE), arm_key, _arm_kwargs(arm_key, ds.L)
                    ))
                configs.append((
                    "clade_8", "textbook", cols_tb, None, ss8, False,
                    dict(min_stratum_size=hivdb.MIN_STRATUM_SIZE), "defaults", {}
                ))

            # Verify res.twins() matches twin_background(..., selected=True) for defaults
            tw_res = tw_res_s8 = None
            if len(res_un.hits):
                with capture_warnings(warn_sink, f"verify_res_twins_{dname}_k{k}_unstrat"):
                    tw_res = res_un.twins(n_twins=8, seed=args.seed, n_threads=args.threads)
            if len(res_s8.hits):
                with capture_warnings(warn_sink, f"verify_res_twins_{dname}_k{k}_clade8"):
                    tw_res_s8 = res_s8.twins(n_twins=8, seed=args.seed, n_threads=args.threads)

            for strata_lbl, tset_lbl, tcols, r_obj, ss_obj, sel_flag, extra_kw, mode_lbl, tw_kw in configs:
                if tcols.shape[0] == 0:
                    continue
                ctx = f"tw_{dname}_k{k}_{strata_lbl}_{tset_lbl}_{mode_lbl}"
                lbl = dict(
                    dataset=dname, k=int(k), L=int(ds.L), n_valid_cols=int(ds.n_valid_cols),
                    strata=strata_lbl, target_set=tset_lbl, mode=mode_lbl, arm=mode_lbl,
                    n_scan_evaluated=int(r_obj.n_evaluated) if r_obj is not None else None,
                    n_scan_bonferroni_exact=int(np.sum(np.asarray(r_obj.hits["log10_p_exact_bonf"]) <= LOG05))
                    if (r_obj is not None and len(r_obj.hits)) else None,
                )
                try:
                    with capture_warnings(warn_sink, ctx):
                        tr = cal.twin_background(
                            ds, tcols, n_twins=8, selected=sel_flag, blocks=topo.block_sizes,
                            strata=ss_obj, seed=args.seed, n_threads=args.threads,
                            **extra_kw, **tw_kw
                        )
                    rec = _summarize_twin_result(tr, res=r_obj, label_info=lbl)
                    rec["error"] = None
                    if (tset_lbl == "scan_hits" and mode_lbl == "defaults"
                            and strata_lbl == "unstratified" and tw_res is not None):
                        rec["matches_scan_res_twins_z_rank"] = bool(
                            abs(float(tr.aggregate["z_rank"]) - float(tw_res.aggregate["z_rank"])) < 1e-12
                        )
                    if (tset_lbl == "scan_hits" and mode_lbl == "defaults"
                            and strata_lbl == "clade_8" and tw_res_s8 is not None):
                        rec["matches_scan_res_twins_z_rank"] = bool(
                            abs(float(tr.aggregate["z_rank"]) - float(tw_res_s8.aggregate["z_rank"])) < 1e-12
                        )
                except Exception as exc:
                    rec = dict(**lbl, n_targets=int(tcols.shape[0]), error=f"{type(exc).__name__}: {exc}")
                records.append(rec)

            # Multi-seed unstratified scan-hit rows across all 4 arms (informational, no gate)
            arm_runs = {arm_key: [] for arm_key, _ in ARMS}
            arm_errs = {arm_key: [] for arm_key, _ in ARMS}
            for arm_key, arm_label in ARMS:
                arm_kw = _arm_kwargs(arm_key, ds.L)
                for r in range(n_seeds):
                    sd = args.seed + r
                    try:
                        with capture_warnings(warn_sink, f"scanhit_{dname}_k{k}_{arm_key}_s{r}"):
                            t_run = cal.twin_background(
                                ds, cols_hits_un, n_twins=8, selected=True, blocks=topo.block_sizes,
                                min_complete=hivdb.MIN_COMPLETE, n_permutations=0, seed=sd,
                                n_threads=args.threads, **arm_kw
                            )
                        arm_runs[arm_key].append(_summarize_twin_result(t_run, res=res_un))
                    except Exception as exc:
                        msg = f"{type(exc).__name__}: {exc}"
                        if msg not in arm_errs[arm_key] and len(arm_errs[arm_key]) < 5:
                            arm_errs[arm_key].append(msg)

                runs_k = arm_runs[arm_key]
                errs_k = arm_errs[arm_key]
                nf_st = _agg_stats(runs_k, "mean_n_found")
                sf_st = _agg_stats(runs_k, "shortfall_frac")
                zr_st = _agg_stats(runs_k, "z_rank")
                lq_st = _agg_stats(runs_k, "pooled_lambda_q95")
                nb_st = _agg_stats(runs_k, "n_bonferroni_twin")
                tol_st = _agg_stats(runs_k, "frac_widen_tol")
                tie_st = _agg_stats(runs_k, "tied_comparison_frac")

                c0_tot = sum(x["twins_count_buckets"]["counts"]["0"] for x in runs_k)
                c13_tot = sum(x["twins_count_buckets"]["counts"]["1_3"] for x in runs_k)
                c47_tot = sum(x["twins_count_buckets"]["counts"]["4_7"] for x in runs_k)
                c8_tot = sum(x["twins_count_buckets"]["counts"]["8"] for x in runs_k)
                td_list = [x["twin_distance_params"] for x in runs_k if "twin_distance_params" in x]
                tpt_list = [x["twins_per_target_params"] for x in runs_k if "twins_per_target_params" in x]

                scan_hits_multiseed.append(dict(
                    dataset=dname,
                    k=int(k),
                    arm=arm_key,
                    arm_label=arm_label,
                    n_targets=int(cols_hits_un.shape[0]),
                    n_seeds=int(n_seeds),
                    n_runs_ok=int(len(runs_k)),
                    n_errors=int(n_seeds - len(runs_k)),
                    errors=errs_k,
                    mean_n_found=nf_st,
                    shortfall_frac=sf_st,
                    twins_count_buckets=_twin_count_buckets(c0_tot, c13_tot, c47_tot, c8_tot),
                    z_rank=zr_st,
                    pooled_lambda_q95=lq_st,
                    n_bonferroni_twin=nb_st,
                    frac_widen_tol=tol_st,
                    tied_comparison_frac=tie_st,
                    median_n_eligible=_agg_stats(runs_k, "median_n_eligible"),
                    twin_distance_params=_aggregate_param_quantiles(td_list) if td_list else None,
                    twins_per_target_params=_aggregate_param_quantiles(tpt_list, include_shortfall=True) if tpt_list else None,
                ))

            # Superseded Gate 3 cell computation (defaults vs overrides; informational only)
            def_runs = arm_runs["defaults"]
            ov_runs = arm_runs["overrides"]
            def_zr, ov_zr = _agg_stats(def_runs, "z_rank"), _agg_stats(ov_runs, "z_rank")
            def_lq, ov_lq = _agg_stats(def_runs, "pooled_lambda_q95"), _agg_stats(ov_runs, "pooled_lambda_q95")
            def_nf, ov_nf = _agg_stats(def_runs, "mean_n_found"), _agg_stats(ov_runs, "mean_n_found")
            def_sf, ov_sf = _agg_stats(def_runs, "shortfall_frac"), _agg_stats(ov_runs, "shortfall_frac")
            def_nb, ov_nb = _agg_stats(def_runs, "n_bonferroni_twin"), _agg_stats(ov_runs, "n_bonferroni_twin")

            def _within_noise(st_d, st_o):
                md, mo = st_d["mean"], st_o["mean"]
                if md is None or mo is None:
                    return False
                sd_d, sd_o = st_d["sd"] or 0.0, st_o["sd"] or 0.0
                diff = abs(md - mo)
                comb_sd = math.sqrt(sd_d ** 2 + sd_o ** 2)
                rel = diff / max(abs(mo), 1.0)
                return (diff <= 2.0 * comb_sd) or (rel <= 0.15)

            avail_ok = (def_nf["mean"] is not None) and (def_nf["mean"] >= 6.0) and (def_sf["mean"] <= 0.30)
            zr_ok = _within_noise(def_zr, ov_zr)
            lq_ok = _within_noise(def_lq, ov_lq)
            cell_pass = bool(avail_ok and zr_ok and lq_ok)

            gate3_superseded_cells.append(dict(
                dataset=dname, k=int(k), n_targets=int(cols_hits_un.shape[0]), n_seeds=int(n_seeds),
                defaults_n_found=def_nf, overrides_n_found=ov_nf,
                defaults_shortfall=def_sf, overrides_shortfall=ov_sf,
                defaults_z_rank=def_zr, overrides_z_rank=ov_zr,
                defaults_lambda_q95=def_lq, overrides_lambda_q95=ov_lq,
                defaults_n_bonf_twin=def_nb, overrides_n_bonf_twin=ov_nb,
                defaults_min_shift_level_counts=def_runs[0]["min_shift_level_counts"] if def_runs else None,
                defaults_widen_level_counts=def_runs[0]["widen_level_counts"] if def_runs else None,
                defaults_median_n_eligible=_agg_stats(def_runs, "median_n_eligible"),
                defaults_n_widen_tol=_agg_stats(def_runs, "n_widen_tol"),
                defaults_frac_widen_tol=_agg_stats(def_runs, "frac_widen_tol"),
                defaults_exclude_targets_resolved=def_runs[0]["exclude_targets_resolved"] if def_runs else None,
                defaults_target_locus_cover=def_runs[0]["target_locus_cover"] if def_runs else None,
                overrides_n_widen_tol=_agg_stats(ov_runs, "n_widen_tol"),
                overrides_median_n_eligible=_agg_stats(ov_runs, "median_n_eligible"),
                availability_pass=bool(avail_ok),
                z_rank_agree_pass=bool(zr_ok),
                lambda_q95_agree_pass=bool(lq_ok),
                cell_pass=cell_pass,
            ))
            log(f"  {dname} k={k} ({cols_hits_un.shape[0]} hits): "
                f"def found={def_nf['mean']:.2f} z_rank={def_zr['mean']:.2f} lq95={def_lq['mean']:.2f} | "
                f"ov found={ov_nf['mean']:.2f} z_rank={ov_zr['mean']:.2f} lq95={ov_lq['mean']:.2f} | "
                f"superseded_cell={cell_pass}")

            # 4-arm null calibration on random pre-specified targets
            nrows = run_null_calibration(
                ds, topo, dname, k, ss8, n_null_sets, args.threads, args.seed, warn_sink
            )
            null_rows.extend(nrows)
            for nr in nrows:
                nf_s = f"{nr['mean_n_found']:.2f}" if nr["mean_n_found"] is not None else "err"
                zr_s = f"{nr['z_rank_mean']:+.3f}±{nr['z_rank_sd']:.3f}" if nr["z_rank_mean"] is not None else "err"
                rj_s = f"{nr['rej_5pct_rank_onesided']:.3f}" if nr["rej_5pct_rank_onesided"] is not None else "err"
                log(f"    NULL {dname} k={k} {nr['mode']} [{nr['arm']}]: "
                    f"found={nf_s} z_rank={zr_s} rej5%={rj_s} status={nr['binom95_status']}")

    # Per-arm verdicts & restated Gate 3
    arm_verdicts = _compute_arm_verdicts(null_rows)
    def_null_rows = [r for r in null_rows if r["arm"] == "defaults"]
    def_rec_errs = sum(1 for r in records if r.get("arm") == "defaults" and r.get("error"))
    def_ms_errs = sum(int(r.get("n_errors", 0)) for r in scan_hits_multiseed if r["arm"] == "defaults")
    def_null_errs = int(arm_verdicts["defaults"]["total_errors"])
    defaults_errors = def_null_errs + def_ms_errs + def_rec_errs

    failed_designs = [
        dict(
            dataset=r["dataset"], k=r["k"], mode=r["mode"],
            n_rej_5pct_rank=r["n_rej_5pct_rank"], n_sets_valid=r["n_sets_valid"],
            binom95_count_range=r["binom95_count_range"],
            binom95_status=r["binom95_status"], z_rank_mean=r["z_rank_mean"],
        )
        for r in def_null_rows
        if r.get("outside_binom95") is not False
    ]

    gate3_restated = dict(
        criterion=GATE3_CRITERION,
        passed=bool(defaults_errors == 0 and arm_verdicts["defaults"]["all_18_calibrated"]),
        defaults_errors=int(defaults_errors),
        n_designs_total=int(arm_verdicts["defaults"]["n_designs_total"]),
        n_designs_inside=int(arm_verdicts["defaults"]["n_inside_total"]),
        n_k2_inside=int(arm_verdicts["defaults"]["k2"]["n_inside"]),
        n_k3_inside=int(arm_verdicts["defaults"]["k3"]["n_inside"]),
        failed_designs=failed_designs,
    )

    # Superseded Gate 3 summary
    sup_passed = bool(gate3_superseded_cells) and all(c["cell_pass"] for c in gate3_superseded_cells)
    sup_gap = []
    if sup_passed:
        sup_gap.append("All 6 (dataset, k) cells passed the superseded criterion.")
    else:
        for c in gate3_superseded_cells:
            if c["cell_pass"]:
                continue
            failed_parts = [
                lbl for lbl, ok in (
                    ("availability", c["availability_pass"]),
                    ("z_rank_agreement", c["z_rank_agree_pass"]),
                    ("lambda_q95_agreement", c["lambda_q95_agree_pass"]),
                ) if not ok
            ]
            sup_gap.append(
                f"{c['dataset']} k={c['k']}: failed {', '.join(failed_parts)} "
                f"(defaults found {c['defaults_n_found']['mean']:.2f}/8, "
                f"overrides found {c['overrides_n_found']['mean']:.2f}/8; "
                f"z_rank {c['defaults_z_rank']['mean']:.2f} vs {c['overrides_z_rank']['mean']:.2f})."
            )

    gate3_superseded = dict(
        superseded=True,
        criterion=GATE3_SUPERSEDED_CRITERION,
        passed=sup_passed,
        cells=gate3_superseded_cells,
        gap_analysis=sup_gap,
    )

    conclusion = _build_conclusion(arm_verdicts, gate3_restated)

    scope_statement = (
        "Twins calibrate regional site effects (LD level, frequency spectrum, missingness) "
        "for pre-specified targets (selected=False); they are NOT a valid aggregate null for "
        "hits selected by a scan of the same data (selected=True, where aggregate p-values are "
        "withheld by design because scan hits beat their twins by selection). On short proteins "
        "(L = 99–318) with Topology.window(k, L - 1), M7.6c triggers default min_shift fallback "
        "when fewer than 2*n_twins eligible shifts (valid, MAF-matched, non-excluded) exist on a "
        "saturated short sequence. Since M7.6e, `widen='auto'` at k = 2 uses shift-only levels "
        "((2, 1), (4, 1)) on short sequences; the k = 2 MAF tolerance tail (WIDEN_K2_TOLERANCE_TAIL) "
        "is opt-in only because it was anti-conservative on HIVdb nulls. `search='nearest'` (M10) "
        "takes eligible shifts in order of distance from min_shift outward without relaxing the match. "
        "Because HIVdb has 47–67% constant/filtered positions (min_maf=0.02), k = 3 targets on "
        "NRTI/NNRTI have few strictly frequency-matched twins."
    )

    out = dict(
        regime="hivdb_twins",
        script="validation/hivdb_twins.py",
        quick=args.quick,
        device=dev_used,
        device_requested=args.device,
        threads=args.threads,
        seed=args.seed,
        git_commit=_git_commit(),
        hgsse_version=hgsse.__version__,
        n_seeds=n_seeds,
        n_null_sets=n_null_sets,
        arms=[dict(key=k_, label=lbl_) for k_, lbl_ in ARMS],
        previous_run=prev_run,
        strata_meta=strata_meta,
        provenance_checks=provenance_checks,
        gates=dict(
            gate3=gate3_restated,
            gate3_superseded=gate3_superseded,
        ),
        arm_verdicts=arm_verdicts,
        conclusion=conclusion,
        null_calibration=null_rows,
        scan_hits_multiseed=scan_hits_multiseed,
        records=records,
        scope_statement=scope_statement,
        warnings_recorded=warn_sink,
        seconds=round(time.time() - T0, 2),
    )

    with open(jpath, "w") as f:
        json.dump(hivdb.jclean(out), f, indent=1)
    with open(mpath, "w") as f:
        f.write(render_md(hivdb.jclean(out)))
    log(f"wrote {jpath} and {mpath} in {out['seconds']} s")


def _fmt_buckets(b):
    if not b or b.get("frac_0") is None:
        return "–"
    return (
        f"{100.0 * b['frac_0']:.1f}% / {100.0 * b['frac_1_3']:.1f}% / "
        f"{100.0 * b['frac_4_7']:.1f}% / {100.0 * b['frac_8']:.1f}%"
    )


def render_md(out):
    q = out["quick"]
    stem = "hivdb_twins.quick" if q else "hivdb_twins"
    _f = hivdb._f
    s = ["# HGSSE real-data validation — HIVdb short-sequence `k`-twins (`search='staged'` vs `'nearest'`) & stratified complete-case twins\n"]
    if q:
        s.append("**QUICK RUN** (`--quick`). Fewer seeds/null sets; see full run for all settings.\n")
    s.append(f"Generated by `{out['script']}` (device `{out['device']}`, {out['threads']} threads, "
             f"seed {out['seed']}, commit `{out['git_commit']}`, {out['seconds']} s). "
             f"Every number below is read from `validation/results/{stem}.json`.\n")

    # Section 1: Changes since the previous run
    prev = out.get("previous_run")
    g3 = out["gates"]["gate3"]
    g3_sup = out["gates"].get("gate3_superseded")
    if prev:
        s.append("## 1. Changes since the previous run\n")
        s.append(
            f"Comparing previous committed run (`{prev['source']}`, commit `{prev.get('git_commit')}`, "
            f"M7.6d defaults where `widen='auto'` included the k=2 tolerance tail; null inside binom95: "
            f"**{prev.get('null_inside_total')}/18**, k=2: {prev.get('null_inside_k2')}/9, "
            f"k=3: {prev.get('null_inside_k3')}/9) against current run (M7.6e shift-only k=2 defaults + "
            f"M10 4-arm comparison; restated Gate 3: **{'PASS' if g3['passed'] else 'FAIL'}**, "
            f"defaults inside binom95: **{g3['n_designs_inside']}/18**, k=2: {g3['n_k2_inside']}/9, "
            f"k=3: {g3['n_k3_inside']}/9).\n"
        )
        if prev.get("null_calibration"):
            s.append("### Null calibration: previous defaults (M7.6d) vs current defaults (M7.6e)\n")
            prev_null_map = {(r["dataset"], int(r["k"]), r["mode"]): r for r in prev["null_calibration"]}
            curr_def_null = [r for r in out["null_calibration"] if r["arm"] == "defaults"]
            hdr_nc = [
                "dataset", "k", "mode",
                "prev found", "curr found",
                "prev tol %", "curr tol %",
                "prev z_rank", "curr z_rank",
                "prev 5% rej", "curr 5% rej",
                "status (prev → curr)",
            ]
            s.append("| " + " | ".join(hdr_nc) + " |")
            s.append("|" + "---|" * len(hdr_nc))
            for cr in curr_def_null:
                pr = prev_null_map.get((cr["dataset"], int(cr["k"]), cr["mode"]), {})
                p_tol = f"{100.0 * pr['widen_tol_frac']:.1f}%" if pr.get("widen_tol_frac") is not None else "–"
                c_tol = f"{100.0 * cr['widen_tol_frac']:.1f}%" if cr.get("widen_tol_frac") is not None else "–"
                p_rej = (
                    f"{_f(pr.get('rej_5pct_rank_onesided'))} ({pr.get('n_rej_5pct_rank')}/{pr.get('n_sets_valid')})"
                    if pr.get("n_rej_5pct_rank") is not None else _f(pr.get("rej_5pct_rank_onesided"))
                )
                c_rej = (
                    f"{_f(cr.get('rej_5pct_rank_onesided'))} ({cr.get('n_rej_5pct_rank')}/{cr.get('n_sets_valid')})"
                    if cr.get("n_rej_5pct_rank") is not None else "–"
                )
                s.append("| " + " | ".join([
                    cr["dataset"], str(cr["k"]), cr["mode"],
                    _f(pr.get("mean_n_found")), _f(cr.get("mean_n_found")),
                    p_tol, c_tol,
                    _f(pr.get("z_rank_mean")), _f(cr.get("z_rank_mean")),
                    p_rej, c_rej,
                    f"{pr.get('binom95_status', '–')} → {cr.get('binom95_status', '–')}",
                ]) + " |")
            s.append("")

        if prev.get("gate3_cells") and g3_sup and g3_sup.get("cells"):
            s.append("### Scan hits (informational / superseded Gate 3 cells): previous vs current defaults\n")
            prev_map = {(c["dataset"], int(c["k"])): c for c in prev["gate3_cells"]}
            hdr_c = ["dataset", "k", "prev def found (short)", "curr def found (short)", "ov found (short)",
                     "prev def z_rank", "curr def z_rank", "ov z_rank",
                     "prev def λq95", "curr def λq95", "ov λq95", "superseded cell (prev → curr)"]
            s.append("| " + " | ".join(hdr_c) + " |")
            s.append("|" + "---|" * len(hdr_c))
            for c in g3_sup["cells"]:
                pc = prev_map.get((c["dataset"], int(c["k"])), {})
                p_nf = (pc.get("defaults_n_found") or {}).get("mean")
                p_sf = (pc.get("defaults_shortfall") or {}).get("mean")
                p_zr = (pc.get("defaults_z_rank") or {}).get("mean")
                p_lq = (pc.get("defaults_lambda_q95") or {}).get("mean")
                p_pass = pc.get("cell_pass")
                s.append("| " + " | ".join([
                    c["dataset"], str(c["k"]),
                    f"{_f(p_nf)} ({_f(p_sf)})" if p_nf is not None else "–",
                    f"{_f(c['defaults_n_found']['mean'])} ({_f(c['defaults_shortfall']['mean'])})",
                    f"{_f(c['overrides_n_found']['mean'])} ({_f(c['overrides_shortfall']['mean'])})",
                    _f(p_zr), _f(c["defaults_z_rank"]["mean"]), _f(c["overrides_z_rank"]["mean"]),
                    _f(p_lq), _f(c["defaults_lambda_q95"]["mean"]), _f(c["overrides_lambda_q95"]["mean"]),
                    f"{'PASS' if p_pass else 'FAIL'} → {'PASS' if c['cell_pass'] else 'FAIL'}" if p_pass is not None else "–",
                ]) + " |")
            s.append("")
            ov_diffs = []
            for c in g3_sup["cells"]:
                pc = prev_map.get((c["dataset"], int(c["k"])))
                if pc:
                    dz = abs((c["overrides_z_rank"]["mean"] or 0.0) - ((pc.get("overrides_z_rank") or {}).get("mean") or 0.0))
                    df = abs((c["overrides_n_found"]["mean"] or 0.0) - ((pc.get("overrides_n_found") or {}).get("mean") or 0.0))
                    if dz > 1e-6 or df > 1e-6:
                        ov_diffs.append(f"{c['dataset']} k={c['k']} (Δfound={df:.4f}, Δz={dz:.4f})")
            if ov_diffs:
                s.append("- **Overrides check:** differed in " + ", ".join(ov_diffs) + ".\n")
            else:
                s.append("- **Overrides check:** unchanged across all 6 cells (exact agreement with previous run).\n")

    # Section 2: Restated Gate 3 & Per-arm verdicts
    s.append("## 2. GATE 3 (restated, plan §21.5) & Per-Arm Calibration Verdicts\n")
    s.append(f"- **Restated criterion:** {g3['criterion']}\n")
    s.append(
        f"- **Restated Gate 3 verdict (pure defaults):** **{'PASS' if g3['passed'] else 'FAIL'}** "
        f"({g3['n_designs_inside']}/18 designs inside exact binomial 95% range; "
        f"k = 2: {g3['n_k2_inside']}/9, k = 3: {g3['n_k3_inside']}/9; "
        f"defaults errors: {g3['defaults_errors']}).\n"
    )
    if g3["failed_designs"]:
        fd_desc = "; ".join(
            f"{fd['dataset']} k={fd['k']} {fd['mode']}: {fd['n_rej_5pct_rank']}/{fd['n_sets_valid']} "
            f"({fd['binom95_status']}, binom95={fd['binom95_count_range']}, z_rank mean={_f(fd['z_rank_mean'])})"
            for fd in g3["failed_designs"]
        )
        s.append(f"- **Defaults designs outside binomial range:** {fd_desc}.\n")

    s.append("### Per-arm summary across the 18 null designs\n")
    hdr_v = [
        "arm", "k=2 inside / 9", "k=3 inside / 9", "total inside / 18",
        "k=2 twins/8 (avg)", "k=3 twins/8 (avg)",
        "k=2 tol %", "k=3 tol %", "errors", "calibrated (18/18)",
    ]
    s.append("| " + " | ".join(hdr_v) + " |")
    s.append("|" + "---|" * len(hdr_v))
    for arm_key, _ in ARMS:
        v = out["arm_verdicts"][arm_key]
        k2, k3 = v["k2"], v["k3"]
        k2_nf = f"{_f(k2['mean_n_found_range'][0])}–{_f(k2['mean_n_found_range'][1])} ({_f(k2['mean_n_found_avg'])})" if k2["mean_n_found_range"] else "–"
        k3_nf = f"{_f(k3['mean_n_found_range'][0])}–{_f(k3['mean_n_found_range'][1])} ({_f(k3['mean_n_found_avg'])})" if k3["mean_n_found_range"] else "–"
        k2_tol = f"{100*k2['widen_tol_frac_range'][0]:.1f}–{100*k2['widen_tol_frac_range'][1]:.1f}%" if k2["widen_tol_frac_range"] else "–"
        k3_tol = f"{100*k3['widen_tol_frac_range'][0]:.1f}–{100*k3['widen_tol_frac_range'][1]:.1f}%" if k3["widen_tol_frac_range"] else "–"
        s.append("| " + " | ".join([
            f"`{arm_key}`",
            f"{k2['n_inside']}/9 (hi:{k2['n_high']}, lo:{k2['n_low']})",
            f"{k3['n_inside']}/9 (hi:{k3['n_high']}, lo:{k3['n_low']})",
            f"**{v['n_inside_total']}/18**",
            k2_nf, k3_nf, k2_tol, k3_tol,
            str(v["total_errors"]),
            "YES" if v["all_18_calibrated"] else "NO",
        ]) + " |")
    s.append("")

    s.append("### Conclusion\n")
    s.append(f"{out['conclusion']}\n")

    if g3_sup:
        s.append("### Superseded Gate 3 (informational only — superseded by plan §21.5)\n")
        s.append(f"- **Criterion (SUPERSEDED):** {g3_sup['criterion']}\n")
        s.append(f"- **Verdict (SUPERSEDED):** **{'PASS' if g3_sup['passed'] else 'FAIL'}** "
                 "(kept for historical comparison; availability floor and override-matching dropped in §21.5).\n")
        hdr2 = ["dataset", "k", "n_hits", "seeds", "def found (short)", "ov found (short)",
                "def z_rank (SD)", "ov z_rank (SD)", "def λq95 (SD)", "ov λq95 (SD)",
                "def/ov Bonf tw", "avail / z / λ", "superseded cell"]
        s.append("| " + " | ".join(hdr2) + " |")
        s.append("|" + "---|" * len(hdr2))
        for c in g3_sup["cells"]:
            s.append("| " + " | ".join([
                c["dataset"], str(c["k"]), _f(c["n_targets"]), str(c["n_seeds"]),
                f"{_f(c['defaults_n_found']['mean'])} ({_f(c['defaults_shortfall']['mean'])})",
                f"{_f(c['overrides_n_found']['mean'])} ({_f(c['overrides_shortfall']['mean'])})",
                f"{_f(c['defaults_z_rank']['mean'])} ({_f(c['defaults_z_rank']['sd'])})",
                f"{_f(c['overrides_z_rank']['mean'])} ({_f(c['overrides_z_rank']['sd'])})",
                f"{_f(c['defaults_lambda_q95']['mean'])} ({_f(c['defaults_lambda_q95']['sd'])})",
                f"{_f(c['overrides_lambda_q95']['mean'])} ({_f(c['overrides_lambda_q95']['sd'])})",
                f"{_f(c['defaults_n_bonf_twin']['mean'])} / {_f(c['overrides_n_bonf_twin']['mean'])}",
                f"{'P' if c['availability_pass'] else 'F'}/{'P' if c['z_rank_agree_pass'] else 'F'}/{'P' if c['lambda_q95_agree_pass'] else 'F'}",
                "PASS" if c["cell_pass"] else "FAIL",
            ]) + " |")
        s.append("")

    # Section 3: Four-arm null calibration side-by-side
    s.append("## 3. Short-sequence null calibration — Four-arm side-by-side comparison (`selected=False`)\n")
    s.append("Shares `0 / 1-3 / 4-7 / 8` are target shares by twin count found (`n_found` out of 8). "
             "All four arms use the identical target sets and seeds.\n")
    hdr3 = [
        "dataset", "k", "mode", "arm", "sets (tgt)",
        "found", "0 / 1-3 / 4-7 / 8", "tol %",
        "z_rank mean ± SD", "5% rej (cnt/n)", "binom95", "status", "tied cmp %",
    ]
    s.append("| " + " | ".join(hdr3) + " |")
    s.append("|" + "---|" * len(hdr3))
    for nr in out["null_calibration"]:
        br = nr.get("binom95_count_range")
        br_str = f"[{br[0]}, {br[1]}]" if br else "–"
        rej_str = (
            f"{_f(nr['rej_5pct_rank_onesided'])} ({nr['n_rej_5pct_rank']}/{nr['n_sets_valid']})"
            if nr.get("rej_5pct_rank_onesided") is not None else "–"
        )
        tol_str = f"{100.0 * nr['widen_tol_frac']:.1f}%" if nr.get("widen_tol_frac") is not None else "–"
        tie_str = f"{100.0 * nr['tied_comparison_frac']:.2f}%" if nr.get("tied_comparison_frac") is not None else "–"
        zr_str = f"{_f(nr['z_rank_mean'])} ± {_f(nr['z_rank_sd'])}" if nr.get("z_rank_mean") is not None else "ERR"
        s.append("| " + " | ".join([
            nr["dataset"], str(nr["k"]), nr["mode"], f"`{nr['arm']}`",
            f"{nr['n_sets_valid']} ({nr['n_targets_per_set']})",
            _f(nr.get("mean_n_found")),
            _fmt_buckets(nr.get("twins_count_buckets")),
            tol_str,
            zr_str,
            rej_str,
            br_str,
            str(nr.get("binom95_status") or "–"),
            tie_str,
        ]) + " |")
    s.append("")

    # Arm b (nearest) diagnostics from result params
    nearest_rows = [nr for nr in out["null_calibration"] if nr["arm"] == "nearest"]
    def_tie_map = {(nr["dataset"], nr["k"], nr["mode"]): nr.get("tied_comparison_frac")
                   for nr in out["null_calibration"] if nr["arm"] == "defaults"}
    if nearest_rows:
        s.append("### Arm b (`nearest`) diagnostics: `twin_distance` & `twins_per_target` quantiles (`params`) and tied comparisons\n")
        hdr_n = [
            "dataset", "k", "mode",
            "twins_per_target mean [q10/med/q90]",
            "twin_distance mean [q10/q25/med/q75/q90/max]",
            "tied cmp nearest vs defaults",
            "z_perm mean ± SD (rej)",
        ]
        s.append("| " + " | ".join(hdr_n) + " |")
        s.append("|" + "---|" * len(hdr_n))
        for nr in nearest_rows:
            tpt = nr.get("twins_per_target_params") or {}
            td = nr.get("twin_distance_params") or {}
            tpt_str = (
                f"{_f(tpt.get('mean'))} [{_f(tpt.get('q10'))}/{_f(tpt.get('median'))}/{_f(tpt.get('q90'))}]"
                if tpt.get("n_total") else "–"
            )
            td_str = (
                f"{_f(td.get('mean'))} [{_f(td.get('q10'))}/{_f(td.get('q25'))}/{_f(td.get('median'))}/"
                f"{_f(td.get('q75'))}/{_f(td.get('q90'))}/{_f(td.get('max'))}]"
                if td.get("n_total") else "–"
            )
            dtie = def_tie_map.get((nr["dataset"], nr["k"], nr["mode"]))
            ntie = nr.get("tied_comparison_frac")
            tie_cmp = (
                f"{100.0 * ntie:.2f}% vs {100.0 * dtie:.2f}%"
                if (ntie is not None and dtie is not None) else "–"
            )
            zp_str = (
                f"{_f(nr['z_perm_mean'])} ± {_f(nr['z_perm_sd'])} ({_f(nr['rej_5pct_perm'])})"
                if nr.get("z_perm_mean") is not None else "–"
            )
            s.append("| " + " | ".join([
                nr["dataset"], str(nr["k"]), nr["mode"],
                tpt_str, td_str, tie_cmp, zp_str,
            ]) + " |")
        s.append("")

    # Section 4: Scan-hit rows (no gate) & stratified complete-case
    s.append("## 4. Scan-hit rows (selected targets, no gate) & stratified complete-case (`clade_8` / `clade_16`)\n")
    s.append("### Multi-seed unstratified scan hits across the four arms (informational, no gate)\n")
    hdr_ms = [
        "dataset", "k", "n_hits", "seeds", "arm", "found (short)", "0 / 1-3 / 4-7 / 8",
        "tol %", "z_rank (SD)", "pooled λq95 (SD)", "Bonf tw", "tied cmp %",
    ]
    s.append("| " + " | ".join(hdr_ms) + " |")
    s.append("|" + "---|" * len(hdr_ms))
    for r in out.get("scan_hits_multiseed", []):
        tol_m = r["frac_widen_tol"]["mean"]
        tie_m = r["tied_comparison_frac"]["mean"]
        s.append("| " + " | ".join([
            r["dataset"], str(r["k"]), _f(r["n_targets"]), str(r["n_seeds"]), f"`{r['arm']}`",
            f"{_f(r['mean_n_found']['mean'])} ({_f(r['shortfall_frac']['mean'])})",
            _fmt_buckets(r.get("twins_count_buckets")),
            f"{100.0 * tol_m:.1f}%" if tol_m is not None else "–",
            f"{_f(r['z_rank']['mean'])} ({_f(r['z_rank']['sd'])})",
            f"{_f(r['pooled_lambda_q95']['mean'])} ({_f(r['pooled_lambda_q95']['sd'])})",
            _f(r["n_bonferroni_twin"]["mean"]),
            f"{100.0 * tie_m:.2f}%" if tie_m is not None else "–",
        ]) + " |")
    s.append("")

    s.append("### Single-seed fallback diagnostics, stratified complete-case (`clade_8` / `clade_16`), and textbook targets\n")
    hdr1 = ["dataset", "k", "strata", "targets", "arm", "n_tgt", "found", "short",
            "elig med [q25–q75]", "msl counts", "widen counts", "tol %",
            "z_rank (p)", "z_perm", "z_paired", "pool λq95 (Bonf tw)", "tied cmp %"]
    s.append("| " + " | ".join(hdr1) + " |")
    s.append("|" + "---|" * len(hdr1))
    for r in out["records"]:
        if r.get("error"):
            s.append("| " + " | ".join([
                r["dataset"], str(r["k"]), r["strata"], r["target_set"], f"`{r['mode']}`",
                _f(r["n_targets"]), "ERR", "–", "–", "–", "–", "–", r["error"], "–", "–", "–", "–"
            ]) + " |")
            continue
        msl_str = ", ".join(f"{lv}:{c}" for lv, c in sorted(r["min_shift_level_counts"].items())) if r.get("min_shift_level_counts") else "–"
        wid_str = str(r.get("widen_level_counts"))
        zr_str = f"{_f(r['z_rank'])} ({_f(r['p_rank'])})" if r.get("p_rank") is not None else _f(r["z_rank"])
        el_str = (f"{_f(r['median_n_eligible'])} [{_f(r['q25_n_eligible'])}–{_f(r['q75_n_eligible'])}]"
                  if r.get("median_n_eligible") is not None else "–")
        tol_str = f"{r['n_widen_tol']} ({100.0 * r['frac_widen_tol']:.1f}%)" if r.get("n_widen_tol") is not None else "–"
        tie_str = f"{100.0 * r['tied_comparison_frac']:.2f}%" if r.get("tied_comparison_frac") is not None else "–"
        s.append("| " + " | ".join([
            r["dataset"], str(r["k"]), r["strata"], r["target_set"], f"`{r['mode']}`",
            _f(r["n_targets"]), _f(r["mean_n_found"]), _f(r["shortfall_frac"]),
            el_str, msl_str, wid_str, tol_str, zr_str,
            _f(r["z_perm"]), _f(r["z_paired"]),
            f"{_f(r['pooled_lambda_q95'])} ({_f(r['n_bonferroni_twin'])})",
            tie_str,
        ]) + " |")
    s.append("")

    # Section 5: Scope, provenance checks & warnings
    s.append("## 5. Scope statement, provenance guard, and recorded warnings\n")
    s.append(f"- **Scope:** {out['scope_statement']}\n")
    for pc in out["provenance_checks"]:
        s.append(f"- **Provenance check (`selected=None` on plain array, {pc['dataset']} k={pc['k']}):** "
                 f"`targets_prespecified` = `{pc['targets_prespecified']}`, p_rank reported = {pc['p_rank_reported']}.\n")
    if out["warnings_recorded"]:
        by_cat = {}
        for w in out["warnings_recorded"]:
            by_cat[w["category"]] = by_cat.get(w["category"], 0) + w["count"]
        s.append("- **Warning counts by category:** " + ", ".join(
            f"`{cat}` ×{cnt}" for cat, cnt in sorted(by_cat.items())
        ) + ".\n")
    return "\n".join(s) + "\n"


if __name__ == "__main__":
    main()
