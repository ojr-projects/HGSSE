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

    out = dict(
        **(label_info or {}),
        n_targets=int(d["n_targets"]),
        n_used=int(d["n_used"]),
        mean_n_found=float(np.mean(tr.n_found)) if len(tr) else 0.0,
        min_n_found=int(np.min(tr.n_found)) if len(tr) else 0,
        max_n_found=int(np.max(tr.n_found)) if len(tr) else 0,
        n_shortfall=int(d["n_shortfall"]),
        shortfall_frac=float(np.mean(tr.shortfall)) if len(tr) else 0.0,
        n_no_twins=int(d["n_no_twins"]),
        n_widened=int(d["n_widened"]),
        widen_level_counts=d["widen_level_counts"],
        median_n_eligible=hivdb._fl(d.get("median_n_eligible")),
        min_n_eligible=int(np.min(tr.n_eligible)) if (tr.n_eligible is not None and len(tr)) else None,
        max_n_eligible=int(np.max(tr.n_eligible)) if (tr.n_eligible is not None and len(tr)) else None,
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

        n_val = len(zr_list)
        zr = np.asarray(zr_list, float)
        pr = np.asarray(pr_list, float)
        zp = np.asarray(zp_list, float)
        pp = np.asarray(pp_list, float)
        zpa = np.asarray(zpa_list, float)
        ppa = np.asarray(ppa_list, float)

        tot_msl = max(sum(msl_totals.values()), 1)
        msl_fracs = {lv: cnt / tot_msl for lv, cnt in sorted(msl_totals.items())}

        ks_p = hivdb._fl(stats.kstest(pr, "uniform").pvalue) if n_val >= 5 else None
        rej_5 = float(np.mean(pr < 0.05)) if n_val else None
        rej_5_two = float(np.mean(np.abs(zr) >= stats.norm.isf(0.025))) if n_val else None
        ci_lo = ci_hi = None
        if n_val:
            ci = stats.binomtest(int(np.sum(pr < 0.05)), n_val, 0.05).proportion_ci(confidence_level=0.95)
            ci_lo, ci_hi = float(ci.low), float(ci.high)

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
            min_shift_level_fracs=msl_fracs,
            z_rank_mean=float(np.mean(zr)) if n_val else None,
            z_rank_sd=float(np.std(zr, ddof=1)) if n_val > 1 else None,
            rej_5pct_rank_onesided=rej_5,
            rej_5pct_rank_ci95=[ci_lo, ci_hi],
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
        with open(mpath, "w") as f:
            f.write(render_md(out))
        print(f"re-rendered {mpath}")
        return

    T0 = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731
    warn_sink = []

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
    scope_statement = (
        "Twins calibrate regional site effects (LD level, frequency spectrum, missingness) "
        "for pre-specified targets (selected=False); they are NOT a valid aggregate null for "
        "hits selected by a scan of the same data (selected=True, where aggregate p-values are "
        "withheld by design because scan hits beat their twins by selection). On short proteins "
        "(L = 99–318) with Topology.window(k, L - 1), default min_shift falls back when "
        "geometrically required so twins can overlap their targets' spans and share local LD/clonal "
        "neighbourhood; moreover, HIVdb has 47–67% constant/filtered positions (min_maf=0.02), so "
        "geometric min_shift fallback leaves sparse valid-column neighborhoods where defaults "
        "find fewer twins than explicit min_shift=1 + widen=True."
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
        strata_meta=strata_meta,
        provenance_checks=provenance_checks,
        gates=dict(
            gate3=dict(
                criterion=GATE3_CRITERION,
                passed=gate3_passed,
                cells=gate3_cells,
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

    # Section 1: Defaults vs Overrides (unstratified) & Stratified complete-case (C.1 + C.3)
    s.append("## 1. Twins on pure defaults vs overrides, and stratified complete-case (`clade_8` / `clade_16`)\n")
    hdr1 = ["dataset", "k", "strata", "targets", "mode", "n_tgt", "found", "short", "med elig", "msl counts", "widen counts", "z_rank (p)", "z_perm", "z_paired", "pool λq95 (Bonf tw)"]
    s.append("| " + " | ".join(hdr1) + " |")
    s.append("|" + "---|" * len(hdr1))
    for r in out["records"]:
        msl_str = ", ".join(f"{lv}:{c}" for lv, c in sorted(r["min_shift_level_counts"].items())) if r.get("min_shift_level_counts") else "–"
        wid_str = str(r.get("widen_level_counts"))
        zr_str = f"{_f(r['z_rank'])} ({_f(r['p_rank'])})" if r.get("p_rank") is not None else _f(r["z_rank"])
        s.append("| " + " | ".join([
            r["dataset"], str(r["k"]), r["strata"], r["target_set"], r["mode"],
            _f(r["n_targets"]), _f(r["mean_n_found"]), _f(r["shortfall_frac"]),
            _f(r["median_n_eligible"]), msl_str, wid_str, zr_str,
            _f(r["z_perm"]), _f(r["z_paired"]),
            f"{_f(r['pooled_lambda_q95'])} ({_f(r['n_bonferroni_twin'])})",
        ]) + " |")
    s.append("")

    # Section 2: Gate 3
    g3 = out["gates"]["gate3"]
    s.append("## 2. GATE 3: Defaults vs overrides across seeds (sampling noise)\n")
    s.append(f"- **Pre-stated criterion:** {g3['criterion']}\n")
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

    # Section 3: Null calibration on short sequences (C.4)
    s.append("## 3. Short-sequence null calibration (`selected=False`, pure defaults, random pre-specified tuples)\n")
    hdr3 = ["dataset", "k", "mode", "sets (tgt/set)", "found (short)", "msl fracs", "z_rank mean ± SD", "5% rej (95% CI)", "2-sided 5%", "KS p(rank)", "z_perm mean ± SD (rej)", "z_paired mean ± SD (rej)"]
    s.append("| " + " | ".join(hdr3) + " |")
    s.append("|" + "---|" * len(hdr3))
    for nr in out["null_calibration"]:
        msl_str = ", ".join(f"{lv}:{_f(fr)}" for lv, fr in sorted(nr["min_shift_level_fracs"].items()))
        ci = nr["rej_5pct_rank_ci95"]
        ci_str = f"[{_f(ci[0])}, {_f(ci[1])}]" if ci[0] is not None else "–"
        s.append("| " + " | ".join([
            nr["dataset"], str(nr["k"]), nr["mode"],
            f"{nr['n_sets_valid']} ({nr['n_targets_per_set']})",
            f"{_f(nr['mean_n_found'])} ({_f(nr['mean_shortfall_frac'])})",
            msl_str,
            f"{_f(nr['z_rank_mean'])} ± {_f(nr['z_rank_sd'])}",
            f"{_f(nr['rej_5pct_rank_onesided'])} {ci_str}",
            _f(nr["rej_5pct_rank_twosided"]),
            _f(nr["ks_p_rank"]),
            f"{_f(nr['z_perm_mean'])} ± {_f(nr['z_perm_sd'])} ({_f(nr['rej_5pct_perm'])})",
            f"{_f(nr['z_paired_mean'])} ± {_f(nr['z_paired_sd'])} ({_f(nr['rej_5pct_paired'])})",
        ]) + " |")
    s.append("")

    # Section 4: Scope, provenance checks & warnings (C.5)
    s.append("## 4. Scope statement, provenance guard, and recorded warnings\n")
    s.append(f"- **Scope:** {out['scope_statement']}\n")
    for pc in out["provenance_checks"]:
        s.append(f"- **Provenance check (`selected=None` on plain array, {pc['dataset']} k={pc['k']}):** "
                 f"`targets_prespecified` = `{pc['targets_prespecified']}`, p_rank reported = {pc['p_rank_reported']}.\n")
    if out["warnings_recorded"]:
        # Summarize warning categories across contexts
        by_cat = {}
        for w in out["warnings_recorded"]:
            by_cat[w["category"]] = by_cat.get(w["category"], 0) + w["count"]
        s.append("- **Warning counts by category:** " + ", ".join(
            f"`{cat}` ×{cnt}" for cat, cnt in sorted(by_cat.items())
        ) + ".\n")
    return "\n".join(s) + "\n"


if __name__ == "__main__":
    main()
