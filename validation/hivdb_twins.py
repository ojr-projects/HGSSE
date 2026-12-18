#!/usr/bin/env python
"""Real-data validation of k-twins short-sequence defaults and stratified complete-case
twins (M7.6b / M7.10 / M7.3) on Stanford HIVdb (PI, NRTI, NNRTI).

Reuses `validation/hivdb.py` loaders, encodings (`Xb_mut`, `missing="complete_case"`,
`min_maf=0.02`), `Topology.window(k, L - 1)`, and `clade_8` / `clade_16` strata:
  1. Pure defaults (`twin_background` with no shift/widen/exclude arguments) vs
     `hivdb.py` hand-set overrides (`min_shift=1, max_shift=L, exclude_targets=False,
     widen=True`) on identical scan-hit targets (`selected=True`) and textbook targets
     (`selected=False`) for k = 2, 3.
  2. GATE 3 (plan §16.17): defaults run without error, twin availability, and agreement
     with overrides across 10 seeds (quick: 3 seeds).
  3. Twins with clade strata (`clade_8`, and `clade_16` in full mode) on complete-case
     datasets, compared side-by-side with unstratified twins.
  4. Short-sequence null calibration check: >= 200 random pre-specified target sets per
     dataset and k (selected=False, pure defaults; both random_50 and site-disjoint sets;
     unstratified and clade_8-stratified), reporting mean/SD of z_rank, z_perm, z_paired
     and 5% rejection rates.
  5. Explicit scope statement on what twins do and do not mean here.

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
    "Across all 6 (dataset, k) cells (PI, NRTI, NNRTI x k in {2, 3}, unstratified scan hits): "
    "(1) pure defaults run without error; (2) twin availability mean_n_found >= 6.0 (of 8) "
    "and shortfall_frac <= 0.30; (3) across 10 seeds (quick: 3), defaults reproduce override "
    "aggregate z_rank and pooled lambda_q95 within sampling noise: |mean_def - mean_ov| <= "
    "2 * sqrt(sd_def^2 + sd_ov^2) or |mean_def - mean_ov| / max(|mean_ov|, 1.0) <= 0.15."
)


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, stderr=subprocess.DEVNULL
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

    g3_old = (old.get("gates") or {}).get("gate3") or {}
    cells = []
    for c in g3_old.get("cells", []):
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
        nulls.append(dict(
            dataset=nr["dataset"],
            k=int(nr["k"]),
            mode=nr["mode"],
            mean_n_found=nr.get("mean_n_found"),
            mean_shortfall_frac=nr.get("mean_shortfall_frac"),
            z_rank_mean=nr.get("z_rank_mean"),
            z_rank_sd=nr.get("z_rank_sd"),
            rej_5pct_rank_onesided=nr.get("rej_5pct_rank_onesided"),
            rej_5pct_rank_ci95=nr.get("rej_5pct_rank_ci95"),
        ))
    return dict(
        source=src,
        git_commit=old.get("git_commit"),
        quick=old.get("quick"),
        n_seeds=old.get("n_seeds"),
        n_null_sets=old.get("n_null_sets"),
        gate3_passed=bool(g3_old.get("passed")),
        gate3_cells=cells,
        null_calibration=nulls,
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

    out = dict(
        **(label_info or {}),
        n_targets=n_tgt_int,
        n_used=int(d["n_used"]),
        mean_n_found=float(np.mean(tr.n_found)) if len(tr) else 0.0,
        min_n_found=int(np.min(tr.n_found)) if len(tr) else 0,
        max_n_found=int(np.max(tr.n_found)) if len(tr) else 0,
        n_shortfall=int(d["n_shortfall"]),
        shortfall_frac=float(np.mean(tr.shortfall)) if len(tr) else 0.0,
        n_no_twins=int(d["n_no_twins"]),
        n_widened=int(d["n_widened"]),
        widen_level_counts=d["widen_level_counts"],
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
    """C.4: random pre-specified targets on short sequences under pure defaults."""
    rng = np.random.default_rng(base_seed + 5000 + 100 * k + sum(ord(c) for c in dname))
    modes = [
        ("random_50_unstratified", None, "random_50"),
        ("random_50_clade_8", ss8, "random_50"),
        ("disjoint_unstratified", None, "disjoint"),
    ]
    rows = []
    for mode_name, ss_use, geom in modes:
        zr_list, zp_list, zpa_list = [], [], []
        pr_list, pp_list, ppa_list = [], [], []
        found_list, short_list = [], []
        msl_totals = {}
        wl_totals = {}
        n_widen_tol_total = 0
        n_targets_total = 0
        all_elig = []
        n_tgt_per_set = None

        ctx = f"null_{dname}_k{k}_{mode_name}"
        with capture_warnings(warn_sink, ctx):
            for r in range(n_sets):
                if geom == "random_50":
                    _, cols = hivdb.sample_window_candidates(ds, topo, 50, rng)
                else:
                    cols = _disjoint_targets(ds, k, rng)
                cols = np.ascontiguousarray(cols)
                if r == 0:
                    n_tgt_per_set = int(cols.shape[0])
                kw = dict(strata=ss_use, min_stratum_size=hivdb.MIN_STRATUM_SIZE) if ss_use is not None else dict(min_complete=hivdb.MIN_COMPLETE)
                tr = cal.twin_background(
                    ds, cols, n_twins=8, selected=False, n_permutations=0,
                    seed=base_seed + r, n_threads=threads, **kw
                )
                a = tr.aggregate
                if a.get("valid") and a.get("z_rank") is not None and np.isfinite(a["z_rank"]):
                    zr_list.append(float(a["z_rank"]))
                    pr_list.append(float(a["p_rank"]))
                    zp_list.append(float(a["z_perm"]))
                    pp_list.append(float(a["p_perm"]))
                    zpa_list.append(float(a["z_paired"]))
                    ppa_list.append(float(a["p_paired"]))
                found_list.append(float(np.mean(tr.n_found)))
                short_list.append(float(np.mean(tr.shortfall)))
                if tr.min_shift_level is not None:
                    for lv, cnt in zip(*np.unique(tr.min_shift_level, return_counts=True)):
                        msl_totals[str(int(lv))] = msl_totals.get(str(int(lv)), 0) + int(cnt)
                if tr.widen_level is not None:
                    for lv, cnt in zip(*np.unique(tr.widen_level, return_counts=True)):
                        wl_totals[str(int(lv))] = wl_totals.get(str(int(lv)), 0) + int(cnt)
                n_widen_tol_total += int(tr.params.get("n_widen_tol", 0) or 0)
                n_targets_total += len(tr)
                if tr.n_eligible is not None and len(tr):
                    all_elig.append(np.asarray(tr.n_eligible, dtype=np.float64))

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
        binom_status = None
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
            dataset=dname,
            k=int(k),
            mode=mode_name,
            geometry=geom,
            stratified=(ss_use is not None),
            n_sets_requested=int(n_sets),
            n_sets_valid=int(n_val),
            n_targets_per_set=n_tgt_per_set,
            mean_n_found=float(np.mean(found_list)) if found_list else None,
            mean_shortfall_frac=float(np.mean(short_list)) if short_list else None,
            median_n_eligible=float(np.median(elig_cat)) if elig_cat is not None else None,
            q25_n_eligible=float(np.quantile(elig_cat, 0.25)) if elig_cat is not None else None,
            q75_n_eligible=float(np.quantile(elig_cat, 0.75)) if elig_cat is not None else None,
            min_shift_level_fracs=msl_fracs,
            widen_level_fracs=wl_fracs,
            n_widen_tol_total=int(n_widen_tol_total),
            n_targets_total=int(n_targets_total),
            widen_tol_frac=float(n_widen_tol_total / max(n_targets_total, 1)),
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
            z_perm_mean=float(np.mean(zp)) if n_val else None,
            z_perm_sd=float(np.std(zp, ddof=1)) if n_val > 1 else None,
            rej_5pct_perm=float(np.mean(pp < 0.05)) if n_val else None,
            z_paired_mean=float(np.mean(zpa)) if n_val else None,
            z_paired_sd=float(np.std(zpa, ddof=1)) if n_val > 1 else None,
            rej_5pct_paired=float(np.mean(ppa < 0.05)) if n_val else None,
        ))
    return rows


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

    records = []          # C.1 + C.3 single-seed comparison records
    gate3_cells = []      # C.2 multi-seed Gate 3 cells
    null_rows = []        # C.4 null calibration rows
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

            # Target sets: scan hits (unstratified / stratified) + pre-specified textbook
            cols_hits_un = np.ascontiguousarray(res_un.hits.columns, dtype=np.int64)
            cols_hits_s8 = np.ascontiguousarray(res_s8.hits.columns, dtype=np.int64)
            tb_raw = hivdb.TEXTBOOK_PAIRS[dname] if k == 2 else hivdb.TEXTBOOK_TRIPLES[dname]
            cols_tb, tb_names = _textbook_cols(ds, tb_raw)

            # Explicit provenance warning check once (PI k=2 textbook array without selected=)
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

            # C.1 & C.3: Single-seed comparisons (defaults vs overrides, unstratified & stratified)
            configs = [
                ("unstratified", "scan_hits", cols_hits_un, res_un, None, True,
                 dict(min_complete=hivdb.MIN_COMPLETE), "defaults", {}),
                ("unstratified", "scan_hits", cols_hits_un, res_un, None, True,
                 dict(min_complete=hivdb.MIN_COMPLETE), "overrides",
                 dict(min_shift=1, max_shift=ds.L, exclude_targets=False, widen=True)),
                ("clade_8", "scan_hits", cols_hits_s8, res_s8, ss8, True,
                 dict(min_stratum_size=hivdb.MIN_STRATUM_SIZE), "defaults", {}),
                ("clade_8", "scan_hits", cols_hits_s8, res_s8, ss8, True,
                 dict(min_stratum_size=hivdb.MIN_STRATUM_SIZE), "overrides",
                 dict(min_shift=1, max_shift=ds.L, exclude_targets=False, widen=True)),
            ]
            if res_s16 is not None and len(res_s16.hits):
                cols_hits_s16 = np.ascontiguousarray(res_s16.hits.columns, dtype=np.int64)
                configs.append((
                    "clade_16", "scan_hits", cols_hits_s16, res_s16, ss16, True,
                    dict(min_stratum_size=hivdb.MIN_STRATUM_SIZE), "defaults", {}
                ))
            if cols_tb.shape[0] > 0:
                configs.extend([
                    ("unstratified", "textbook", cols_tb, None, None, False,
                     dict(min_complete=hivdb.MIN_COMPLETE), "defaults", {}),
                    ("unstratified", "textbook", cols_tb, None, None, False,
                     dict(min_complete=hivdb.MIN_COMPLETE), "overrides",
                     dict(min_shift=1, max_shift=ds.L, exclude_targets=False, widen=True)),
                    ("clade_8", "textbook", cols_tb, None, ss8, False,
                     dict(min_stratum_size=hivdb.MIN_STRATUM_SIZE), "defaults", {}),
                ])

            # Verify res.twins() matches twin_background(..., selected=True)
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
                with capture_warnings(warn_sink, ctx):
                    tr = cal.twin_background(
                        ds, tcols, n_twins=8, selected=sel_flag, blocks=topo.block_sizes,
                        strata=ss_obj, seed=args.seed, n_threads=args.threads,
                        **extra_kw, **tw_kw
                    )
                rec = _summarize_twin_result(tr, res=r_obj, label_info=dict(
                    dataset=dname, k=int(k), L=int(ds.L), n_valid_cols=int(ds.n_valid_cols),
                    strata=strata_lbl, target_set=tset_lbl, mode=mode_lbl,
                    n_scan_evaluated=int(r_obj.n_evaluated) if r_obj is not None else None,
                    n_scan_bonferroni_exact=int(np.sum(np.asarray(r_obj.hits["log10_p_exact_bonf"]) <= LOG05)) if (r_obj is not None and len(r_obj.hits)) else None,
                ))
                if tset_lbl == "scan_hits" and mode_lbl == "defaults" and strata_lbl == "unstratified" and len(res_un.hits):
                    rec["matches_scan_res_twins_z_rank"] = bool(
                        abs(float(tr.aggregate["z_rank"]) - float(tw_res.aggregate["z_rank"])) < 1e-12
                    )
                if tset_lbl == "scan_hits" and mode_lbl == "defaults" and strata_lbl == "clade_8" and len(res_s8.hits):
                    rec["matches_scan_res_twins_z_rank"] = bool(
                        abs(float(tr.aggregate["z_rank"]) - float(tw_res_s8.aggregate["z_rank"])) < 1e-12
                    )
                records.append(rec)

            # C.2: Multi-seed Gate 3 comparison (defaults vs overrides on unstratified scan hits)
            def_runs, ov_runs = [], []
            for r in range(n_seeds):
                sd = args.seed + r
                with capture_warnings(warn_sink, f"gate3_{dname}_k{k}_def_s{r}"):
                    td = cal.twin_background(
                        ds, cols_hits_un, n_twins=8, selected=True, blocks=topo.block_sizes,
                        min_complete=hivdb.MIN_COMPLETE, n_permutations=0, seed=sd, n_threads=args.threads
                    )
                with capture_warnings(warn_sink, f"gate3_{dname}_k{k}_ov_s{r}"):
                    to = cal.twin_background(
                        ds, cols_hits_un, n_twins=8, selected=True, blocks=topo.block_sizes,
                        min_complete=hivdb.MIN_COMPLETE, min_shift=1, max_shift=ds.L,
                        exclude_targets=False, widen=True, n_permutations=0, seed=sd, n_threads=args.threads
                    )
                def_runs.append(_summarize_twin_result(td, res=res_un))
                ov_runs.append(_summarize_twin_result(to, res=res_un))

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

            def_zr, ov_zr = _agg_stats(def_runs, "z_rank"), _agg_stats(ov_runs, "z_rank")
            def_lq, ov_lq = _agg_stats(def_runs, "pooled_lambda_q95"), _agg_stats(ov_runs, "pooled_lambda_q95")
            def_nf, ov_nf = _agg_stats(def_runs, "mean_n_found"), _agg_stats(ov_runs, "mean_n_found")
            def_sf, ov_sf = _agg_stats(def_runs, "shortfall_frac"), _agg_stats(ov_runs, "shortfall_frac")
            def_nb, ov_nb = _agg_stats(def_runs, "n_bonferroni_twin"), _agg_stats(ov_runs, "n_bonferroni_twin")

            def _within_noise(st_d, st_o):
                md, mo = st_d["mean"], st_o["mean"]
                sd_d, sd_o = st_d["sd"] or 0.0, st_o["sd"] or 0.0
                if md is None or mo is None:
                    return False
                diff = abs(md - mo)
                comb_sd = math.sqrt(sd_d ** 2 + sd_o ** 2)
                rel = diff / max(abs(mo), 1.0)
                return (diff <= 2.0 * comb_sd) or (rel <= 0.15)

            avail_ok = (def_nf["mean"] >= 6.0) and (def_sf["mean"] <= 0.30)
            zr_ok = _within_noise(def_zr, ov_zr)
            lq_ok = _within_noise(def_lq, ov_lq)
            cell_pass = bool(avail_ok and zr_ok and lq_ok)

            gate3_cells.append(dict(
                dataset=dname, k=int(k), n_targets=int(cols_hits_un.shape[0]), n_seeds=int(n_seeds),
                defaults_n_found=def_nf, overrides_n_found=ov_nf,
                defaults_shortfall=def_sf, overrides_shortfall=ov_sf,
                defaults_z_rank=def_zr, overrides_z_rank=ov_zr,
                defaults_lambda_q95=def_lq, overrides_lambda_q95=ov_lq,
                defaults_n_bonf_twin=def_nb, overrides_n_bonf_twin=ov_nb,
                defaults_min_shift_level_counts=def_runs[0]["min_shift_level_counts"],
                defaults_widen_level_counts=def_runs[0]["widen_level_counts"],
                defaults_median_n_eligible=_agg_stats(def_runs, "median_n_eligible"),
                defaults_n_widen_tol=_agg_stats(def_runs, "n_widen_tol"),
                defaults_frac_widen_tol=_agg_stats(def_runs, "frac_widen_tol"),
                defaults_exclude_targets_resolved=def_runs[0]["exclude_targets_resolved"],
                defaults_target_locus_cover=def_runs[0]["target_locus_cover"],
                overrides_n_widen_tol=_agg_stats(ov_runs, "n_widen_tol"),
                overrides_median_n_eligible=_agg_stats(ov_runs, "median_n_eligible"),
                availability_pass=bool(avail_ok),
                z_rank_agree_pass=bool(zr_ok),
                lambda_q95_agree_pass=bool(lq_ok),
                cell_pass=cell_pass,
            ))
            log(f"  {dname} k={k} ({cols_hits_un.shape[0]} hits): "
                f"def found={def_nf['mean']:.2f} short={def_sf['mean']:.2f} z_rank={def_zr['mean']:.2f}±{def_zr['sd']:.2f} lq95={def_lq['mean']:.2f} | "
                f"ov found={ov_nf['mean']:.2f} z_rank={ov_zr['mean']:.2f}±{ov_zr['sd']:.2f} lq95={ov_lq['mean']:.2f} | pass={cell_pass}")

            # C.4: Null calibration on random pre-specified targets (pure defaults)
            nrows = run_null_calibration(
                ds, topo, dname, k, ss8, n_null_sets, args.threads, args.seed, warn_sink
            )
            null_rows.extend(nrows)
            for nr in nrows:
                log(f"    NULL {dname} k={k} {nr['mode']}: found={nr['mean_n_found']:.2f} "
                    f"z_rank={nr['z_rank_mean']:+.3f}±{nr['z_rank_sd']:.3f} "
                    f"rej5%={nr['rej_5pct_rank_onesided']:.3f} ks_p={nr['ks_p_rank']}")

    gate3_passed = bool(gate3_cells) and all(c["cell_pass"] for c in gate3_cells)
    gap_analysis = []
    if gate3_passed:
        gap_analysis.append("All 6 (dataset, k) cells passed Gate 3.")
    else:
        for c in gate3_cells:
            if c["cell_pass"]:
                continue
            failed_parts = [
                lbl for lbl, ok in (
                    ("availability", c["availability_pass"]),
                    ("z_rank_agreement", c["z_rank_agree_pass"]),
                    ("lambda_q95_agreement", c["lambda_q95_agree_pass"]),
                ) if not ok
            ]
            ov_avail = (c["overrides_n_found"]["mean"] >= 6.0) and (c["overrides_shortfall"]["mean"] <= 0.30)
            if not ov_avail:
                reason = (
                    f"Even hand-set overrides fail availability (found {c['overrides_n_found']['mean']:.2f}/8, "
                    f"shortfall {c['overrides_shortfall']['mean']:.3f}) because HIVdb has 47–67% constant/filtered "
                    f"positions; remaining default-vs-override gap (found {c['defaults_n_found']['mean']:.2f} vs "
                    f"{c['overrides_n_found']['mean']:.2f}) reflects settings the defaults deliberately avoid "
                    f"(min_shift=1 when >= 2*n_twins eligible shifts exist, exclude_targets={c['defaults_exclude_targets_resolved']} "
                    f"vs False, widen=True starting tolerance relaxation immediately)."
                )
            else:
                reason = (
                    f"Overrides pass availability (found {c['overrides_n_found']['mean']:.2f}/8, "
                    f"shortfall {c['overrides_shortfall']['mean']:.3f}), whereas defaults reach "
                    f"{c['defaults_n_found']['mean']:.2f}/8 (shortfall {c['defaults_shortfall']['mean']:.3f}). "
                    f"Defaults used exclude_targets={c['defaults_exclude_targets_resolved']} "
                    f"(locus cover {c['defaults_target_locus_cover']:.3f}), median n_eligible="
                    f"{c['defaults_median_n_eligible']['mean']:.1f}, and tol_tail="
                    f"{c['defaults_frac_widen_tol']['mean']:.3f}, leaving targets with >= 2*n_twins "
                    f"eligible shifts at lower min_shift_level or without immediate tolerance widening."
                )
            gap_analysis.append(
                f"{c['dataset']} k={c['k']}: failed {', '.join(failed_parts)} — {reason}"
            )

    scope_statement = (
        "Twins calibrate regional site effects (LD level, frequency spectrum, missingness) "
        "for pre-specified targets (selected=False); they are NOT a valid aggregate null for "
        "hits selected by a scan of the same data (selected=True, where aggregate p-values are "
        "withheld by design because scan hits beat their twins by selection). On short proteins "
        "(L = 99–318) with Topology.window(k, L - 1), M7.6c triggers default min_shift fallback "
        "when fewer than 2*n_twins eligible shifts (valid, MAF-matched, non-excluded) exist on a "
        "saturated short sequence, and M7.6d adds a last-resort MAF tolerance tail (x2, x4) at "
        "k = 2 for short-sequence targets. Because HIVdb has 47–67% constant/filtered positions "
        "(min_maf=0.02), k = 3 scan hits on NRTI/NNRTI still lack enough valid frequency-matched "
        "twins even under hand-set overrides."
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
        previous_run=prev_run,
        strata_meta=strata_meta,
        provenance_checks=provenance_checks,
        gates=dict(
            gate3=dict(
                criterion=GATE3_CRITERION,
                passed=gate3_passed,
                cells=gate3_cells,
                gap_analysis=gap_analysis,
            )
        ),
        records=records,
        null_calibration=null_rows,
        scope_statement=scope_statement,
        warnings_recorded=warn_sink,
        seconds=round(time.time() - T0, 2),
    )

    with open(jpath, "w") as f:
        json.dump(hivdb.jclean(out), f, indent=1)
    with open(mpath, "w") as f:
        f.write(render_md(hivdb.jclean(out)))
    log(f"wrote {jpath} and {mpath} in {out['seconds']} s")


def render_md(out):
    q = out["quick"]
    stem = "hivdb_twins.quick" if q else "hivdb_twins"
    _f = hivdb._f
    s = ["# HGSSE real-data validation — HIVdb short-sequence `k`-twins defaults & stratified complete-case twins\n"]
    if q:
        s.append("**QUICK RUN** (`--quick`). Fewer seeds/null sets; see full run for all settings.\n")
    s.append(f"Generated by `{out['script']}` (device `{out['device']}`, {out['threads']} threads, "
             f"seed {out['seed']}, commit `{out['git_commit']}`, {out['seconds']} s). "
             f"Every number below is read from `validation/results/{stem}.json`.\n")

    # Section 1: Changes since the previous run
    prev = out.get("previous_run")
    if prev and prev.get("gate3_cells"):
        s.append("## 1. Changes since the previous run\n")
        s.append(f"Comparing previous run (`{prev['source']}`, commit `{prev.get('git_commit')}`, "
                 f"Gate 3: **{'PASS' if prev.get('gate3_passed') else 'FAIL'}**) against current run "
                 f"(M7.6c eligible-shift fallback + M7.6d k=2 short-sequence tolerance tail, "
                 f"Gate 3: **{'PASS' if out['gates']['gate3']['passed'] else 'FAIL'}**).\n")
        prev_map = {(c["dataset"], int(c["k"])): c for c in prev["gate3_cells"]}
        hdr_c = ["dataset", "k", "prev def found (short)", "curr def found (short)", "ov found (short)",
                 "prev def z_rank", "curr def z_rank", "ov z_rank",
                 "prev def λq95", "curr def λq95", "ov λq95", "gate (prev → curr)"]
        s.append("| " + " | ".join(hdr_c) + " |")
        s.append("|" + "---|" * len(hdr_c))
        for c in out["gates"]["gate3"]["cells"]:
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
        # Verify overrides stayed unchanged
        ov_diffs = []
        for c in out["gates"]["gate3"]["cells"]:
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

    # Section 2: Gate 3
    g3 = out["gates"]["gate3"]
    s.append("## 2. GATE 3: Defaults vs overrides across seeds (sampling noise)\n")
    s.append(f"- **Pre-stated criterion (unchanged):** {g3['criterion']}\n")
    s.append(f"- **Overall Gate 3 verdict:** **{'PASS' if g3['passed'] else 'FAIL'}**\n")
    hdr2 = ["dataset", "k", "n_hits", "seeds", "def found (short)", "ov found (short)", "def z_rank (SD)", "ov z_rank (SD)", "def λq95 (SD)", "ov λq95 (SD)", "def/ov Bonf tw", "avail / z / λ", "cell gate"]
    s.append("| " + " | ".join(hdr2) + " |")
    s.append("|" + "---|" * len(hdr2))
    for c in g3["cells"]:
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
    if g3.get("gap_analysis"):
        s.append("### Gate 3 gap analysis\n")
        for line in g3["gap_analysis"]:
            s.append(f"- {line}\n")

    # Section 3: Fallback diagnostics & single-seed comparisons
    s.append("## 3. Fallback diagnostics, defaults vs overrides, and stratified complete-case (`clade_8` / `clade_16`)\n")
    hdr1 = ["dataset", "k", "strata", "targets", "mode", "n_tgt", "found", "short", "elig med [q25–q75]", "msl counts", "widen counts", "tol tail", "z_rank (p)", "z_perm", "z_paired", "pool λq95 (Bonf tw)"]
    s.append("| " + " | ".join(hdr1) + " |")
    s.append("|" + "---|" * len(hdr1))
    for r in out["records"]:
        msl_str = ", ".join(f"{lv}:{c}" for lv, c in sorted(r["min_shift_level_counts"].items())) if r.get("min_shift_level_counts") else "–"
        wid_str = str(r.get("widen_level_counts"))
        zr_str = f"{_f(r['z_rank'])} ({_f(r['p_rank'])})" if r.get("p_rank") is not None else _f(r["z_rank"])
        el_str = (f"{_f(r['median_n_eligible'])} [{_f(r['q25_n_eligible'])}–{_f(r['q75_n_eligible'])}]"
                  if r.get("median_n_eligible") is not None else "–")
        tol_str = f"{r['n_widen_tol']} ({100.0 * r['frac_widen_tol']:.1f}%)" if r.get("n_widen_tol") is not None else "–"
        s.append("| " + " | ".join([
            r["dataset"], str(r["k"]), r["strata"], r["target_set"], r["mode"],
            _f(r["n_targets"]), _f(r["mean_n_found"]), _f(r["shortfall_frac"]),
            el_str, msl_str, wid_str, tol_str, zr_str,
            _f(r["z_perm"]), _f(r["z_paired"]),
            f"{_f(r['pooled_lambda_q95'])} ({_f(r['n_bonferroni_twin'])})",
        ]) + " |")
    s.append("")
    # Tolerance-tail summary at k=2 (unstratified scan_hits defaults)
    k2_tol = [r for r in out["records"] if r["k"] == 2 and r["strata"] == "unstratified" and r["target_set"] == "scan_hits" and r["mode"] == "defaults"]
    if k2_tol:
        s.append("- **k = 2 tolerance-tail usage (unstratified scan hits, defaults):** " + "; ".join(
            f"{r['dataset']}: {r['n_widen_tol']}/{r['n_targets']} ({100.0 * r['frac_widen_tol']:.1f}%)"
            for r in k2_tol
        ) + ".\n")

    # Section 4: Null calibration on short sequences (C.4)
    s.append("## 4. Short-sequence null calibration (`selected=False`, pure defaults, random pre-specified tuples)\n")
    hdr3 = ["dataset", "k", "mode", "sets (tgt/set)", "found (short)", "med elig", "msl fracs", "tol tail %", "z_rank mean ± SD", "5% rej (95% CI)", "binom95 [lo, hi]", "status", "KS p(rank)", "z_perm mean ± SD (rej)", "z_paired mean ± SD (rej)"]
    s.append("| " + " | ".join(hdr3) + " |")
    s.append("|" + "---|" * len(hdr3))
    out_binom = []
    for nr in out["null_calibration"]:
        msl_str = ", ".join(f"{lv}:{_f(fr)}" for lv, fr in sorted(nr["min_shift_level_fracs"].items()))
        ci = nr["rej_5pct_rank_ci95"]
        ci_str = f"[{_f(ci[0])}, {_f(ci[1])}]" if ci[0] is not None else "–"
        br = nr.get("binom95_count_range")
        br_str = f"[{br[0]}, {br[1]}] ({nr['n_rej_5pct_rank']}/{nr['n_sets_valid']})" if br else "–"
        if nr.get("outside_binom95"):
            out_binom.append(nr)
        s.append("| " + " | ".join([
            nr["dataset"], str(nr["k"]), nr["mode"],
            f"{nr['n_sets_valid']} ({nr['n_targets_per_set']})",
            f"{_f(nr['mean_n_found'])} ({_f(nr['mean_shortfall_frac'])})",
            _f(nr.get("median_n_eligible")),
            msl_str,
            f"{100.0 * nr['widen_tol_frac']:.1f}%" if nr.get("widen_tol_frac") is not None else "–",
            f"{_f(nr['z_rank_mean'])} ± {_f(nr['z_rank_sd'])}",
            f"{_f(nr['rej_5pct_rank_onesided'])} {ci_str}",
            br_str,
            str(nr.get("binom95_status") or "–"),
            _f(nr["ks_p_rank"]),
            f"{_f(nr['z_perm_mean'])} ± {_f(nr['z_perm_sd'])} ({_f(nr['rej_5pct_perm'])})",
            f"{_f(nr['z_paired_mean'])} ± {_f(nr['z_paired_sd'])} ({_f(nr['rej_5pct_paired'])})",
        ]) + " |")
    s.append("")
    if out_binom:
        desc = "; ".join(
            f"{nr['dataset']} k={nr['k']} {nr['mode']}: {nr['n_rej_5pct_rank']}/{nr['n_sets_valid']} "
            f"({_f(nr['rej_5pct_rank_onesided'])}, {nr['binom95_status']}, binom95={nr['binom95_count_range']}, "
            f"z_rank mean={_f(nr['z_rank_mean'])})"
            for nr in out_binom
        )
        s.append(f"- **Binomial 95% range check:** {len(out_binom)} of {len(out['null_calibration'])} designs "
                 f"lie outside their exact 95% binomial range: {desc}.\n")
    else:
        s.append(f"- **Binomial 95% range check:** All {len(out['null_calibration'])} designs lie within "
                 f"their exact 95% binomial range (none outside).\n")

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
