#!/usr/bin/env python
"""Real-data validation of group contrast (M9, plan §18.4 gate 3) on HT-SELEX libraries.

Compares selected (`fg.fa`) vs unselected background (`bg.fa`) libraries across the
coordinate frames and pairs of `validation/selex_replicates.py`, both raw and after
independent read de-duplication (`hgsse.samples.collapse_duplicates`), for k = 2, 3:
  1. Per-library `selected_alone`, `bg_alone`, and `contrast` (reference = "bg") scans:
     lambda_gc, lambda_q95, n_evaluated, n_testable, Bonferroni hits (asym & exact).
  2. GATE 2 (§18.4 gate 3): pairwise hits present in background libraries must not
     reappear as contrast hits carried by the background.
  3. Cross-library replication of contrast hits (Spearman z, Bonferroni overlap, clumped
     index-hit replication) next to selected-alone replication from selex_replicates.json.
  4. Power limit: group sizes, fraction of tuples untestable because the background has
     an empty cell (or < min_group_size complete samples), vs selected-alone n_testable.
  5. Motif core enrichment (`truth.json` core PWM window) in motif-aligned coordinates.

Run from repository root:
    .venv/bin/python validation/selex_contrast.py --device cpu
    .venv/bin/python validation/selex_contrast.py --device cpu --quick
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
from hgsse import complete_case as hcc  # noqa: E402
from hgsse import contrast as hcon  # noqa: E402
from hgsse import samples as hs  # noqa: E402
from hgsse.hits import carried_by as compute_carried_by  # noqa: E402
import selex_replicates as sr  # noqa: E402

RESULTS_DIR = os.path.join(HERE, "results")
SELEX_REP_JSON = os.path.join(RESULTS_DIR, "selex_replicates.json")
MIN_GROUP_SIZE = 20
LOG05 = sr.LOG05

GATE2_SUPERSEDED_CRITERION = (
    "SUPERSEDED (first pass, assumed contrast removes background structure): "
    "Pooled across all eligible raw_read onehot k=2 libraries (evaluated separately for raw "
    "and dedup): (1) >= 90% of bg-alone exact-Bonferroni hits are NOT bg-carried contrast "
    "hits (g2_bg > g2_fg and theta_bg * z_contrast < 0), and (2) among bg-alone hits where "
    "g2_fg <= g2_bg, >= 90% are removed from contrast exact-Bonferroni hits."
)

GATE2_RESTATED_THRESHOLDS = dict(
    max_frac_contrast_carried_by_bg=0.10,
    max_frac_bg_hits_contrast_carried_by_bg=0.15,
)

GATE2_RESTATED_CRITERION = (
    "RESTATED (M9b, using library `carried_by` and exact-Bonferroni hits at k=2 in raw_read "
    "onehot coordinates, evaluated separately for raw and dedup): "
    "(1) among exact-Bonferroni contrast hits, the fraction with `carried_by == 'bg'` is "
    f"<= {GATE2_RESTATED_THRESHOLDS['max_frac_contrast_carried_by_bg']:.2f}; and "
    "(2) among bg-alone exact-Bonferroni hits, the fraction that are exact-Bonferroni contrast "
    "hits with `carried_by == 'bg'` is "
    f"<= {GATE2_RESTATED_THRESHOLDS['max_frac_bg_hits_contrast_carried_by_bg']:.2f}."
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


def _annotate_plain(ds, cols, *, exact, threads, is_cc):
    mc = MIN_GROUP_SIZE if is_cc else None
    return hcc.annotate_columns(ds, cols, exact=exact, n_threads=threads, min_complete=mc)


def _annotate_con(cs, ds, cols, *, exact, threads):
    if hcc.is_complete_case(ds):
        sp = hcc.stratify_presence(cs, ds.presence, threads)
        return cs.annotate(cols, exact=exact, n_threads=threads,
                           presence_strata=sp, c=int(ds.c))
    return cs.annotate(cols, exact=exact, n_threads=threads)


def _old_direction_label(g2_bg, g2_fg, theta_bg, z_contrast, z_bg_fallback=0.0):
    sgn_bg = np.sign(theta_bg) if (np.isfinite(theta_bg) and theta_bg != 0) else np.sign(z_bg_fallback)
    if g2_bg > g2_fg and (sgn_bg * np.sign(z_contrast) < 0):
        return "bg_carried"
    if g2_fg >= g2_bg:
        return "fg_driven"
    return "other"


def _direction_matches(old_lbl, lib_lbl):
    return (old_lbl == "fg_driven" and lib_lbl == "fg") or (old_lbl == "bg_carried" and lib_lbl == "bg")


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
    g2_old = (old.get("gates") or {}).get("gate2") or (old.get("gates") or {}).get("gate2_superseded") or {}
    return dict(
        source=src,
        git_commit=old.get("git_commit"),
        quick=old.get("quick"),
        gate2_superseded_passed=g2_old.get("passed"),
        gate2_superseded_summary=g2_old.get("summary"),
        replication_summary=old.get("replication_summary"),
    )


def _clump_counts(hits, mask, d=sr.CLUMP_D):
    if not len(hits) or not mask.any():
        return 0
    return int(hits.clump(d, mask=mask).n_index)


def _scan_record(ds, res, dataset_name, frame, dedup_mode, subset_name, reduction, k,
                 *, M_fg=None, M_bg=None, w_core=None, t_sec=0.0):
    hits = res.hits
    n_eval = int(res.n_evaluated)
    n_unid = int(res.n_unidentifiable)
    n_test = int(res.n_testable)
    rec = dict(
        regime="selex_contrast",
        dataset=dataset_name,
        frame=frame,
        dedup_mode=dedup_mode,
        subset=subset_name,
        reduction=reduction,
        k=int(k),
        M=int(ds.M),
        M_fg=int(M_fg) if M_fg is not None else None,
        M_bg=int(M_bg) if M_bg is not None else None,
        L=int(ds.L),
        c=int(ds.c),
        n_valid_cols=int(ds.n_valid_cols),
        missing=ds.missing,
        topology=f"window(k={k},W={ds.L - 1})",
        n_evaluated=n_eval,
        n_testable=n_test,
        n_unidentifiable=n_unid,
        frac_unidentifiable=(n_unid / n_eval) if n_eval else None,
        lambda_gc=sr._fl(res.lambda_gc),
        lambda_gc_censored=bool(res.lambda_gc_censored),
        lambda_q95=sr._fl(res.lambda_q95),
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
        rec["n_bonferroni_asym_index"] = _clump_counts(hits, sa)
        rec["n_bonferroni_exact_index"] = _clump_counts(hits, se)
        if w_core is not None and se.any():
            loci_e = np.asarray(hits.loci)[se]
            in_core_all = np.all((loci_e >= sr.FLANK) & (loci_e < sr.FLANK + w_core), axis=1)
            in_core_any = np.any((loci_e >= sr.FLANK) & (loci_e < sr.FLANK + w_core), axis=1)
            rec["exact_bonf_frac_all_in_core"] = float(in_core_all.mean())
            rec["exact_bonf_frac_any_in_core"] = float(in_core_any.mean())
        else:
            rec["exact_bonf_frac_all_in_core"] = None
            rec["exact_bonf_frac_any_in_core"] = None
        if w_core is not None and sa.any():
            loci_a = np.asarray(hits.loci)[sa]
            rec["asym_bonf_frac_all_in_core"] = float(
                np.all((loci_a >= sr.FLANK) & (loci_a < sr.FLANK + w_core), axis=1).mean()
            )
        else:
            rec["asym_bonf_frac_all_in_core"] = None
    else:
        rec.update(
            n_bonferroni_asym=0, n_bonferroni_exact=0, n_bonferroni_exact_testable=0,
            n_bonferroni_asym_index=0, n_bonferroni_exact_index=0,
            exact_bonf_frac_all_in_core=None, exact_bonf_frac_any_in_core=None,
            asym_bonf_frac_all_in_core=None,
        )
    if subset_name == "contrast":
        dirs = ("fg", "bg", "reversed", "neither")
        if len(hits):
            sa = np.asarray(hits["log10_p_bonf"]) <= LOG05
            se = np.asarray(hits["log10_p_exact_bonf"]) <= LOG05
            cb_ex, cb_ex_idx, cb_as = {}, {}, {}
            core_dir = {}
            for g in dirs:
                mg = hits.is_carried_by(g)
                meg = se & mg
                mag = sa & mg
                cb_ex[g] = int(meg.sum())
                cb_ex_idx[g] = _clump_counts(hits, meg)
                cb_as[g] = int(mag.sum())
                if w_core is not None:
                    if meg.any():
                        loci_g = np.asarray(hits.loci)[meg]
                        in_all = np.all((loci_g >= sr.FLANK) & (loci_g < sr.FLANK + w_core), axis=1)
                        in_any = np.any((loci_g >= sr.FLANK) & (loci_g < sr.FLANK + w_core), axis=1)
                        core_dir[g] = dict(
                            n=int(meg.sum()),
                            frac_all_in_core=float(in_all.mean()),
                            frac_any_in_core=float(in_any.mean()),
                        )
                    else:
                        core_dir[g] = dict(n=0, frac_all_in_core=None, frac_any_in_core=None)
            rec["carried_by_exact"] = cb_ex
            rec["carried_by_exact_index"] = cb_ex_idx
            rec["carried_by_asym"] = cb_as
            rec["carried_by_retained"] = (hits.meta.get("contrast") or {}).get("carried_by_counts", {})
            rec["core_by_direction_exact"] = core_dir if w_core is not None else None
        else:
            rec["carried_by_exact"] = {g: 0 for g in dirs}
            rec["carried_by_exact_index"] = {g: 0 for g in dirs}
            rec["carried_by_asym"] = {g: 0 for g in dirs}
            rec["carried_by_retained"] = {}
            rec["core_by_direction_exact"] = (
                {g: dict(n=0, frac_all_in_core=None, frac_any_in_core=None) for g in dirs}
                if w_core is not None else None
            )
    rec["engine_seconds"] = round(float(res.seconds), 3)
    rec["seconds"] = round(float(t_sec), 3)
    return rec


def run_library_scan(lib_entry, frame, dedup_mode, reduction, k, threads, seed, warn_sink):
    """Run selected-alone, bg-alone, and contrast scans + Gate 2 & power diagnostics."""
    dirname = lib_entry["dir"]
    fg_seqs, bg_seqs, w_core, mpol = lib_entry["frames"][(frame, dedup_mode)]

    if len(bg_seqs) < MIN_GROUP_SIZE or len(fg_seqs) < MIN_GROUP_SIZE:
        return dict(
            skipped=True,
            dataset=dirname,
            frame=frame,
            dedup_mode=dedup_mode,
            reduction=reduction,
            k=int(k),
            M_fg=len(fg_seqs),
            M_bg=len(bg_seqs),
            reason=f"group_below_min_group_size_{MIN_GROUP_SIZE}",
        )

    is_cc = (mpol == "complete_case")
    with capture_warnings(warn_sink, f"ds_{dirname}_{frame}_{dedup_mode}_{reduction}_k{k}"):
        ds_fg = hgsse.Dataset.from_numpy(fg_seqs, alphabet="DNA", reduction=reduction,
                                         missing=mpol, min_maf=sr.MIN_MAF, compact=False)
        ds_bg = hgsse.Dataset.from_numpy(bg_seqs, alphabet="DNA", reduction=reduction,
                                         missing=mpol, min_maf=sr.MIN_MAF, compact=False)
        seqs_con = list(bg_seqs) + list(fg_seqs)
        labels = np.array(["bg"] * len(bg_seqs) + ["fg"] * len(fg_seqs))
        ds_con = hgsse.Dataset.from_numpy(seqs_con, alphabet="DNA", reduction=reduction,
                                          missing=mpol, min_maf=sr.MIN_MAF, compact=False)

    topo = hgsse.Topology.window(k, ds_con.L - 1)
    kw_alone = dict(min_complete=MIN_GROUP_SIZE) if is_cc else {}

    t0 = time.time()
    with capture_warnings(warn_sink, f"scan_fg_{dirname}_{frame}_{dedup_mode}_{reduction}_k{k}"):
        res_fg = hgsse.scan(ds_fg, topo, metric="g2", top_k=sr.TOP_K_CAP, histogram=True,
                            max_log10_p_bonf=LOG05, exact_p=True, n_threads=threads,
                            device="cpu", **kw_alone)
    rec_fg = _scan_record(ds_fg, res_fg, dirname, frame, dedup_mode, "selected_alone",
                          reduction, k, M_fg=len(fg_seqs), w_core=w_core, t_sec=time.time() - t0)

    t0 = time.time()
    with capture_warnings(warn_sink, f"scan_bg_{dirname}_{frame}_{dedup_mode}_{reduction}_k{k}"):
        res_bg = hgsse.scan(ds_bg, topo, metric="g2", top_k=sr.TOP_K_CAP, histogram=True,
                            max_log10_p_bonf=LOG05, exact_p=True, n_threads=threads,
                            device="cpu", **kw_alone)
    rec_bg = _scan_record(ds_bg, res_bg, dirname, frame, dedup_mode, "bg_alone",
                          reduction, k, M_bg=len(bg_seqs), w_core=w_core, t_sec=time.time() - t0)

    t0 = time.time()
    with capture_warnings(warn_sink, f"scan_con_{dirname}_{frame}_{dedup_mode}_{reduction}_k{k}"):
        res_con = hgsse.scan(ds_con, topo, metric="g2", top_k=sr.TOP_K_CAP, histogram=True,
                             max_log10_p_bonf=LOG05, exact_p=True, contrast=labels, reference="bg",
                             n_threads=threads, device="cpu")
    rec_con = _scan_record(ds_con, res_con, dirname, frame, dedup_mode, "contrast",
                           reduction, k, M_fg=len(fg_seqs), M_bg=len(bg_seqs),
                           w_core=w_core, t_sec=time.time() - t0)

    cs_con = res_con.extra["sample_strata"]

    # Power limit & background empty-cell untestable breakdown (B.4) + motif core baseline (B.5)
    n_cand = int(topo.count(ds_con.L, ds_con.c))
    if n_cand <= 20000:
        _, loci_all, cols_all = topo.enumerate(ds_con.L, ds_con.c)
        ok = np.asarray(ds_con.col_valid, bool)[cols_all].all(axis=1)
        cols_s = np.ascontiguousarray(cols_all[ok])
        loci_s = np.ascontiguousarray(loci_all[ok])
        sampled = False
    else:
        loci_s, cols_s = sr.sample_window_candidates(
            ds_con, topo, 20000, np.random.default_rng(seed + 13 * k)
        )
        cols_s = np.ascontiguousarray(cols_s)
        sampled = True

    power_info = dict(
        dataset=dirname, frame=frame, dedup_mode=dedup_mode, reduction=reduction, k=int(k),
        M_fg=len(fg_seqs), M_bg=len(bg_seqs),
        n_eval_contrast=int(res_con.n_evaluated),
        n_testable_contrast=int(res_con.n_testable),
        n_testable_fg=int(res_fg.n_testable),
        n_testable_bg=int(res_bg.n_testable),
        ratio_testable_contrast_to_fg=(
            int(res_con.n_testable) / int(res_fg.n_testable)
            if res_fg.n_testable else None
        ),
        sample_n=int(cols_s.shape[0]),
        sample_is_subset=sampled,
    )
    if cols_s.shape[0] > 0:
        an_s = _annotate_con(cs_con, ds_con, cols_s, exact=False, threads=threads)
        inf_g = np.asarray(an_s["n_informative_cells_group"], np.int64)  # (n, 2): col 0=bg, col 1=fg
        bg_ok = inf_g[:, 0] > 0
        fg_ok = inf_g[:, 1] > 0
        both_ok = bg_ok & fg_ok
        n_s = float(cols_s.shape[0])
        power_info.update(
            frac_untestable_bg_only=float(np.sum((~bg_ok) & fg_ok) / n_s),
            frac_untestable_fg_only=float(np.sum(bg_ok & (~fg_ok)) / n_s),
            frac_untestable_both=float(np.sum((~bg_ok) & (~fg_ok)) / n_s),
            frac_fg_testable_lost_to_bg=(
                float(np.sum((~bg_ok) & fg_ok) / np.sum(fg_ok)) if fg_ok.any() else None
            ),
        )
        if w_core is not None and both_ok.any():
            loci_t = loci_s[both_ok]
            power_info["baseline_testable_frac_all_in_core"] = float(
                np.all((loci_t >= sr.FLANK) & (loci_t < sr.FLANK + w_core), axis=1).mean()
            )
            if rec_con["exact_bonf_frac_all_in_core"] is not None and power_info["baseline_testable_frac_all_in_core"] > 0:
                power_info["contrast_core_enrichment_exact"] = (
                    rec_con["exact_bonf_frac_all_in_core"] / power_info["baseline_testable_frac_all_in_core"]
                )
            else:
                power_info["contrast_core_enrichment_exact"] = None
            if rec_fg["exact_bonf_frac_all_in_core"] is not None and power_info["baseline_testable_frac_all_in_core"] > 0:
                power_info["fg_core_enrichment_exact"] = (
                    rec_fg["exact_bonf_frac_all_in_core"] / power_info["baseline_testable_frac_all_in_core"]
                )
            else:
                power_info["fg_core_enrichment_exact"] = None
            base_c = power_info["baseline_testable_frac_all_in_core"]
            core_enr_dir = {}
            for g, cinfo in (rec_con.get("core_by_direction_exact") or {}).items():
                if cinfo["frac_all_in_core"] is not None and base_c > 0:
                    core_enr_dir[g] = float(cinfo["frac_all_in_core"] / base_c)
                else:
                    core_enr_dir[g] = None
            power_info["contrast_core_enrichment_by_direction_exact"] = core_enr_dir
        else:
            power_info["baseline_testable_frac_all_in_core"] = None
            power_info["contrast_core_enrichment_exact"] = None
            power_info["fg_core_enrichment_exact"] = None
            power_info["contrast_core_enrichment_by_direction_exact"] = None

    # Disagreement check across all exact-Bonferroni contrast hits (library carried_by vs old logic)
    con_disagree = dict(n_contrast_bonf_exact=0, n_disagree=0, matrix={}, examples=[])
    if len(res_con.hits):
        se_con = np.asarray(res_con.hits["log10_p_exact_bonf"]) <= LOG05
        if se_con.any():
            h_c = res_con.hits
            g2_bg_c = np.asarray(h_c["g2_bg"], float)
            g2_fg_c = np.asarray(h_c["g2_fg"], float)
            th_bg_c = np.asarray(h_c["theta_bg"], float)
            th_fg_c = np.asarray(h_c["theta_fg"], float)
            zc_c = np.asarray(h_c["z_contrast"], float)
            cb_c = np.asarray(h_c["carried_by"]).astype(str)
            mat = {}
            exs = []
            for idx_h in np.flatnonzero(se_con):
                old_l = _old_direction_label(float(g2_bg_c[idx_h]), float(g2_fg_c[idx_h]),
                                             float(th_bg_c[idx_h]), float(zc_c[idx_h]))
                lib_l = str(cb_c[idx_h])
                kpair = f"{old_l}->{lib_l}"
                mat[kpair] = mat.get(kpair, 0) + 1
                if not _direction_matches(old_l, lib_l):
                    con_disagree["n_disagree"] += 1
                    if len(exs) < 12:
                        exs.append(dict(
                            dataset=dirname, frame=frame, dedup_mode=dedup_mode,
                            reduction=reduction, k=int(k),
                            cols=[int(x) for x in h_c.columns[idx_h]],
                            old_label=old_l, carried_by=lib_l,
                            g2_bg=float(g2_bg_c[idx_h]), g2_fg=float(g2_fg_c[idx_h]),
                            theta_bg=sr._fl(th_bg_c[idx_h]), theta_fg=sr._fl(th_fg_c[idx_h]),
                            z_contrast=sr._fl(zc_c[idx_h]),
                        ))
            con_disagree["n_contrast_bonf_exact"] = int(se_con.sum())
            con_disagree["matrix"] = mat
            con_disagree["examples"] = exs

    # Gate 2: check bg-alone Bonferroni hits in contrast + library carried_by
    gate2_entry = _evaluate_bg_hits_in_contrast(
        ds_bg, res_bg, ds_con, res_con, cs_con, dirname, frame, dedup_mode, reduction, k, threads
    )

    return dict(
        skipped=False,
        records=[rec_fg, rec_bg, rec_con],
        power=power_info,
        gate2=gate2_entry,
        contrast_direction_disagreement=con_disagree,
        ds_fg=ds_fg, res_fg=res_fg,
        ds_bg=ds_bg, res_bg=res_bg,
        ds_con=ds_con, res_con=res_con, cs_con=cs_con,
        dup_fg=ds_fg.duplicate_report().to_dict(),
        dup_bg=ds_bg.duplicate_report().to_dict(),
    )


def _evaluate_bg_hits_in_contrast(ds_bg, res_bg, ds_con, res_con, cs_con,
                                  dirname, frame, dedup_mode, reduction, k, threads):
    h_bg = res_bg.hits
    h_con = res_con.hits
    n_eval_con = max(int(res_con.n_evaluated), 1)
    valid_con = np.asarray(ds_con.col_valid, bool)

    con_bonf_exact = int((np.asarray(h_con["log10_p_exact_bonf"]) <= LOG05).sum()) if len(h_con) else 0
    con_lib_bg = int(((np.asarray(h_con["log10_p_exact_bonf"]) <= LOG05) & h_con.is_carried_by("bg")).sum()) if len(h_con) else 0
    con_lib_fg = int(((np.asarray(h_con["log10_p_exact_bonf"]) <= LOG05) & h_con.is_carried_by("fg")).sum()) if len(h_con) else 0
    con_lib_rev = int(((np.asarray(h_con["log10_p_exact_bonf"]) <= LOG05) & h_con.is_carried_by("reversed")).sum()) if len(h_con) else 0
    con_lib_nei = int(((np.asarray(h_con["log10_p_exact_bonf"]) <= LOG05) & h_con.is_carried_by("neither")).sum()) if len(h_con) else 0

    def _eval(p_type):
        empty_ret = dict(
            p_type=p_type, n_bg_bonf=0, n_invalid_in_contrast=0, n_untestable_in_contrast=0,
            n_removed=0, n_bg_carried=0, n_fg_driven=0, n_other=0,
            n_bg_not_fg_stronger=0, n_bg_not_fg_stronger_removed=0,
            frac_removed_total=None, frac_not_bg_carried=None,
            frac_removed_when_not_fg_stronger=None,
            n_contrast_bonf=con_bonf_exact if p_type == "exact" else (int((np.asarray(h_con["log10_p_bonf"]) <= LOG05).sum()) if len(h_con) else 0),
            n_contrast_lib_bg=con_lib_bg if p_type == "exact" else (int(((np.asarray(h_con["log10_p_bonf"]) <= LOG05) & h_con.is_carried_by("bg")).sum()) if len(h_con) else 0),
            n_contrast_lib_fg=con_lib_fg, n_contrast_lib_reversed=con_lib_rev, n_contrast_lib_neither=con_lib_nei,
            n_bg_in_con_lib_bg=0, n_bg_in_con_lib_fg=0, n_bg_in_con_lib_reversed=0, n_bg_in_con_lib_neither=0,
            disagree_count=0, disagree_matrix={}, disagree_examples=[],
        )
        if len(h_bg) == 0:
            return empty_ret
        col_key = "log10_p_exact_bonf" if p_type == "exact" else "log10_p_bonf"
        mask = np.asarray(h_bg[col_key]) <= LOG05
        n_bg = int(mask.sum())
        if n_bg == 0:
            return empty_ret
        cols = np.ascontiguousarray(np.asarray(h_bg.columns, np.int64)[mask])
        z_bg_alone = np.asarray(h_bg.z, float)[mask]
        ok_con = valid_con[cols].all(axis=1)
        n_inv = int((~ok_con).sum())
        n_untest = n_rem = n_bg_car = n_fg_drv = n_oth = 0
        n_not_fg_strong = n_not_fg_strong_rem = 0
        lib_counts = {"bg": 0, "fg": 0, "reversed": 0, "neither": 0}
        dis_mat = {}
        dis_cnt = 0
        dis_exs = []

        # Map retained contrast hits by column tuple to read library carried_by directly via Hits
        con_hit_cb = {}
        if len(h_con):
            con_cols_arr = np.asarray(h_con.columns, np.int64)
            for grp_lbl in ("bg", "fg", "reversed", "neither"):
                for ridx in np.flatnonzero(h_con.is_carried_by(grp_lbl)):
                    con_hit_cb[tuple(int(x) for x in con_cols_arr[ridx])] = grp_lbl

        if ok_con.any():
            c_ok = np.ascontiguousarray(cols[ok_con])
            z_bg_ok = z_bg_alone[ok_con]
            an = _annotate_con(cs_con, ds_con, c_ok, exact=(p_type == "exact"), threads=threads)
            df = np.asarray(an["df"], np.int64)
            lp_raw = np.asarray(an["log10_p_exact"] if p_type == "exact" else an["log10_p_contrast"], float)
            lp_bonf = lp_raw + math.log10(n_eval_con)
            th_g = np.asarray(an["theta_group"], float)   # col 0=bg, col 1=fg
            g2_g = np.asarray(an["g2_group"], float)
            zc = np.asarray(an["z_contrast"], float)
            cb_fallback = compute_carried_by(th_g, g2_g, ["bg", "fg"])

            for i in range(c_ok.shape[0]):
                if df[i] == 0:
                    n_untest += 1
                    n_not_fg_strong += 1
                    n_not_fg_strong_rem += 1
                    continue
                gb, gf = float(g2_g[i, 0]), float(g2_g[i, 1])
                if gf <= gb:
                    n_not_fg_strong += 1
                if lp_bonf[i] > LOG05:
                    n_rem += 1
                    if gf <= gb:
                        n_not_fg_strong_rem += 1
                else:
                    old_l = _old_direction_label(gb, gf, float(th_g[i, 0]), float(zc[i]), float(z_bg_ok[i]))
                    if old_l == "bg_carried":
                        n_bg_car += 1
                    elif old_l == "fg_driven":
                        n_fg_drv += 1
                    else:
                        n_oth += 1
                    ct = tuple(int(x) for x in c_ok[i])
                    lib_l = con_hit_cb.get(ct) if not res_con.truncated else None
                    if lib_l is None:
                        lib_l = str(cb_fallback[i])
                    lib_counts[lib_l] = lib_counts.get(lib_l, 0) + 1
                    kpair = f"{old_l}->{lib_l}"
                    dis_mat[kpair] = dis_mat.get(kpair, 0) + 1
                    if not _direction_matches(old_l, lib_l):
                        dis_cnt += 1
                        if len(dis_exs) < 5:
                            dis_exs.append(dict(
                                dataset=dirname, frame=frame, dedup_mode=dedup_mode,
                                reduction=reduction, k=int(k),
                                cols=list(ct), old_label=old_l, carried_by=lib_l,
                                g2_bg=gb, g2_fg=gf,
                                theta_bg=sr._fl(th_g[i, 0]), theta_fg=sr._fl(th_g[i, 1]),
                                z_contrast=sr._fl(zc[i]),
                            ))

        n_not_bg_car = n_bg - n_bg_car
        con_n_all = empty_ret["n_contrast_bonf"]
        con_n_bg = empty_ret["n_contrast_lib_bg"]
        return dict(
            p_type=p_type,
            n_bg_bonf=n_bg,
            n_invalid_in_contrast=n_inv,
            n_untestable_in_contrast=n_untest,
            n_removed=n_rem + n_inv + n_untest,
            n_bg_carried=n_bg_car,
            n_fg_driven=n_fg_drv,
            n_other=n_oth,
            n_bg_not_fg_stronger=n_not_fg_strong + n_inv,
            n_bg_not_fg_stronger_removed=n_not_fg_strong_rem + n_inv,
            frac_removed_total=(n_rem + n_inv + n_untest) / n_bg,
            frac_not_bg_carried=n_not_bg_car / n_bg,
            frac_removed_when_not_fg_stronger=(
                (n_not_fg_strong_rem + n_inv) / (n_not_fg_strong + n_inv)
                if (n_not_fg_strong + n_inv) > 0 else 1.0
            ),
            n_contrast_bonf=con_n_all,
            n_contrast_lib_bg=con_n_bg,
            n_contrast_lib_fg=con_lib_fg,
            n_contrast_lib_reversed=con_lib_rev,
            n_contrast_lib_neither=con_lib_nei,
            n_bg_in_con_lib_bg=lib_counts["bg"],
            n_bg_in_con_lib_fg=lib_counts["fg"],
            n_bg_in_con_lib_reversed=lib_counts["reversed"],
            n_bg_in_con_lib_neither=lib_counts["neither"],
            frac_bg_in_con_lib_bg=lib_counts["bg"] / n_bg,
            disagree_count=dis_cnt,
            disagree_matrix=dis_mat,
            disagree_examples=dis_exs,
        )

    return dict(
        dataset=dirname, frame=frame, dedup_mode=dedup_mode, reduction=reduction, k=int(k),
        exact=_eval("exact"),
        asym=_eval("asym"),
    )


def compare_contrast_replicates(pair_name, kind, frame, dedup_mode, reduction, k,
                                outA, outB, threads, seed, w_core, rep_lookup):
    """Cross-library replication of contrast hits, side-by-side with selex_replicates.json."""
    if outA["skipped"] or outB["skipped"]:
        return dict(
            skipped=True, pair=pair_name, kind=kind, frame=frame, dedup_mode=dedup_mode,
            reduction=reduction, k=int(k),
            reasonA=outA.get("reason") if outA["skipped"] else None,
            reasonB=outB.get("reason") if outB["skipped"] else None,
        )

    dsA, resA, csA = outA["ds_con"], outA["res_con"], outA["cs_con"]
    dsB, resB, csB = outB["ds_con"], outB["res_con"], outB["cs_con"]
    assert dsA.L == dsB.L and dsA.c == dsB.c

    L, c = dsA.L, dsA.c
    topo = hgsse.Topology.window(k, L - 1)
    shared_valid = np.asarray(dsA.col_valid, bool) & np.asarray(dsB.col_valid, bool)

    n_cand = int(topo.count(L, c))
    if n_cand <= 20000:
        _, _, cols_all = topo.enumerate(L, c)
        ok = shared_valid[cols_all].all(axis=1)
        cols = np.ascontiguousarray(cols_all[ok])
    else:
        rng = np.random.default_rng(seed + 91 * k)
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
        anA = _annotate_con(csA, dsA, cols, exact=False, threads=threads)
        anB = _annotate_con(csB, dsB, cols, exact=False, threads=threads)
        ok_both = (np.asarray(anA["df"], np.int64) > 0) & (np.asarray(anB["df"], np.int64) > 0)
        n_shared_ident = int(ok_both.sum())
        if n_shared_ident >= 10:
            zA = np.asarray(anA["z_contrast"], float)[ok_both]
            zB = np.asarray(anB["z_contrast"], float)[ok_both]
            gA = np.asarray(anA["g2_contrast"], float)[ok_both]
            gB = np.asarray(anB["g2_contrast"], float)[ok_both]
            rho_z = sr._fl(stats.spearmanr(zA, zB).statistic)
            rho_g2 = sr._fl(stats.spearmanr(gA, gB).statistic)
            fin = np.isfinite(zA) & np.isfinite(zB)
            if fin.sum() >= 10:
                pearson_z = sr._fl(np.corrcoef(zA[fin], zB[fin])[0, 1])

    def _hit_rep(p_type, direction=None):
        col_key = "log10_p_exact_bonf" if p_type == "exact" else "log10_p_bonf"
        hA, hB = resA.hits, resB.hits
        saA = np.asarray(hA[col_key]) <= LOG05 if len(hA) else np.zeros(0, bool)
        saB = np.asarray(hB[col_key]) <= LOG05 if len(hB) else np.zeros(0, bool)
        if direction is not None:
            if len(hA):
                saA = saA & hA.is_carried_by(direction)
            if len(hB):
                saB = saB & hB.is_carried_by(direction)
        cols_A = [tuple(int(x) for x in r) for r in np.asarray(hA.columns)[saA]] if saA.any() else []
        z_A = np.asarray(hA["z_contrast"], float)[saA] if saA.any() else np.zeros(0)
        cols_B = [tuple(int(x) for x in r) for r in np.asarray(hB.columns)[saB]] if saB.any() else []
        z_B = np.asarray(hB["z_contrast"], float)[saB] if saB.any() else np.zeros(0)
        map_B = dict(zip(cols_B, z_B.tolist()))
        map_A = dict(zip(cols_A, z_A.tolist()))

        rep_AB = sum(1 for ct, z in zip(cols_A, z_A) if ct in map_B and (z * map_B[ct] > 0))
        rep_BA = sum(1 for ct, z in zip(cols_B, z_B) if ct in map_A and (z * map_A[ct] > 0))
        union_n = len(set(cols_A) | set(cols_B))

        nom_AB = None
        if cols_A:
            cA_arr = np.ascontiguousarray(np.array(cols_A, dtype=np.int64))
            ok_in_B = np.asarray(dsB.col_valid, bool)[cA_arr].all(axis=1)
            if ok_in_B.any():
                an_B = _annotate_con(csB, dsB, np.ascontiguousarray(cA_arr[ok_in_B]),
                                     exact=(p_type == "exact"), threads=threads)
                df_B = np.asarray(an_B["df"], np.int64)
                z_in_B = np.asarray(an_B["z_contrast"], float)
                lp_in_B = np.asarray(
                    an_B["log10_p_exact"] if p_type == "exact" else an_B["log10_p_contrast"], float
                )
                nom = int(np.sum((df_B > 0) & (lp_in_B <= LOG05) & (z_in_B * z_A[ok_in_B] > 0)))
                nom_AB = nom / len(cols_A)
            else:
                nom_AB = 0.0

        idx_A, idx_z_A, idx_B, idx_z_B = [], [], [], []
        if saA.any():
            clA = hA.clump(sr.CLUMP_D, mask=saA)
            mA = np.asarray(clA.is_index, bool)
            idx_A = [tuple(int(x) for x in r) for r in np.asarray(hA.columns)[mA]]
            idx_z_A = np.asarray(hA["z_contrast"], float)[mA].tolist()
        if saB.any():
            clB = hB.clump(sr.CLUMP_D, mask=saB)
            mB = np.asarray(clB.is_index, bool)
            idx_B = [tuple(int(x) for x in r) for r in np.asarray(hB.columns)[mB]]
            idx_z_B = np.asarray(hB["z_contrast"], float)[mB].tolist()

        rep_idx_AB = sum(1 for ct, z in zip(idx_A, idx_z_A) if ct in map_B and (z * map_B[ct] > 0))
        rep_idx_BA = sum(1 for ct, z in zip(idx_B, idx_z_B) if ct in map_A and (z * map_A[ct] > 0))

        core_share_A = core_rep_rate = None
        if w_core is not None and cols_A:
            lociA = np.asarray(hA.loci)[saA]
            in_core = np.all((lociA >= sr.FLANK) & (lociA < sr.FLANK + w_core), axis=1)
            core_share_A = float(in_core.mean())
            if in_core.any():
                chits = [ct for ct, ic in zip(cols_A, in_core) if ic]
                czs = [z for z, ic in zip(z_A, in_core) if ic]
                core_rep_rate = sum(1 for ct, z in zip(chits, czs) if ct in map_B and z * map_B[ct] > 0) / len(chits)

        return dict(
            n_bonf_A=len(cols_A), n_bonf_B=len(cols_B),
            n_bonf_shared_same_sign=rep_AB,
            frac_bonf_A_in_B=(rep_AB / len(cols_A)) if cols_A else None,
            frac_bonf_B_in_A=(rep_BA / len(cols_B)) if cols_B else None,
            jaccard_bonf=(rep_AB / union_n) if union_n else None,
            frac_bonf_A_nominal_in_B=nom_AB,
            n_index_A=len(idx_A), n_index_B=len(idx_B),
            n_index_A_in_B_bonf=rep_idx_AB, n_index_B_in_A_bonf=rep_idx_BA,
            frac_index_A_in_B_bonf=(rep_idx_AB / len(idx_A)) if idx_A else None,
            frac_index_B_in_A_bonf=(rep_idx_BA / len(idx_B)) if idx_B else None,
            core_share_bonf_A=core_share_A,
            core_rep_rate_A_in_B=core_rep_rate,
        )

    # Also check replicated bg-alone hits (for raw_read k=2 Gate 2 replicate check)
    bg_rep_check = None
    if frame == "raw_read" and k == 2:
        hbgA, hbgB = outA["res_bg"].hits, outB["res_bg"].hits
        sA = np.asarray(hbgA["log10_p_exact_bonf"]) <= LOG05 if len(hbgA) else np.zeros(0, bool)
        sB = np.asarray(hbgB["log10_p_exact_bonf"]) <= LOG05 if len(hbgB) else np.zeros(0, bool)
        mA = {tuple(int(x) for x in np.asarray(hbgA.columns)[i]): float(hbgA.z[i]) for i in np.flatnonzero(sA)}
        mB = {tuple(int(x) for x in np.asarray(hbgB.columns)[i]): float(hbgB.z[i]) for i in np.flatnonzero(sB)}
        rep_bg_cols = sorted(ct for ct, z in mA.items() if ct in mB and z * mB[ct] > 0)
        n_rep_bg = len(rep_bg_cols)
        n_rep_con_any = n_rep_con_bg_car = n_rep_con_lib_bg = 0
        if rep_bg_cols:
            hconA, hconB = resA.hits, resB.hits
            scA = np.asarray(hconA["log10_p_exact_bonf"]) <= LOG05 if len(hconA) else np.zeros(0, bool)
            scB = np.asarray(hconB["log10_p_exact_bonf"]) <= LOG05 if len(hconB) else np.zeros(0, bool)
            lib_bg_A = hconA.is_carried_by("bg") if len(hconA) else np.zeros(0, bool)
            lib_bg_B = hconB.is_carried_by("bg") if len(hconB) else np.zeros(0, bool)
            mcA = {tuple(int(x) for x in np.asarray(hconA.columns)[i]): i for i in np.flatnonzero(scA)}
            mcB = {tuple(int(x) for x in np.asarray(hconB.columns)[i]): i for i in np.flatnonzero(scB)}
            for ct in rep_bg_cols:
                if ct in mcA and ct in mcB:
                    ia, ib = mcA[ct], mcB[ct]
                    if hconA["z_contrast"][ia] * hconB["z_contrast"][ib] > 0:
                        n_rep_con_any += 1
                        if (hconA["g2_bg"][ia] > hconA["g2_fg"][ia] and
                                hconB["g2_bg"][ib] > hconB["g2_fg"][ib]):
                            n_rep_con_bg_car += 1
                        if lib_bg_A[ia] and lib_bg_B[ib]:
                            n_rep_con_lib_bg += 1
        bg_rep_check = dict(
            n_replicated_bg_hits=n_rep_bg,
            n_replicated_in_contrast_same_sign=n_rep_con_any,
            n_replicated_in_contrast_bg_carried=n_rep_con_bg_car,
            n_replicated_in_contrast_lib_bg_carried=n_rep_con_lib_bg,
        )

    sub_key = "fg_raw" if dedup_mode == "raw" else "fg_dedup"
    sel_ref = rep_lookup.get((pair_name, frame, reduction, sub_key, int(k)), {})

    return dict(
        skipped=False,
        pair=pair_name,
        kind=kind,
        frame=frame,
        dedup_mode=dedup_mode,
        subset=sub_key,
        reduction=reduction,
        k=int(k),
        n_shared_ident=n_shared_ident,
        spearman_z=rho_z,
        spearman_g2=rho_g2,
        pearson_z=pearson_z,
        exact=_hit_rep("exact"),
        asym=_hit_rep("asym"),
        exact_fg_carried=_hit_rep("exact", direction="fg"),
        asym_fg_carried=_hit_rep("asym", direction="fg"),
        bg_replicated_check=bg_rep_check,
        selected_alone_ref=dict(
            spearman_z=sel_ref.get("spearman_z"),
            n_bonf_A=sel_ref.get("n_bonf_A"),
            n_bonf_B=sel_ref.get("n_bonf_B"),
            n_bonf_shared_same_sign=sel_ref.get("n_bonf_shared_same_sign"),
            n_index_A=sel_ref.get("n_index_A"),
            n_index_B=sel_ref.get("n_index_B"),
            frac_index_A_in_B_bonf=sel_ref.get("frac_index_A_in_B_bonf"),
            frac_index_B_in_A_bonf=sel_ref.get("frac_index_B_in_A_bonf"),
            core_share_bonf_A=sel_ref.get("core_share_bonf_A"),
            core_rep_rate_A_in_B=sel_ref.get("core_rep_rate_A_in_B"),
        ) if sel_ref else None,
    )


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
        raise SystemExit("selex_contrast.py runs contrast+histogram/complete_case on --device cpu")

    stem = "selex_contrast.quick" if args.quick else "selex_contrast"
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

    rep_lookup = {}
    if os.path.exists(SELEX_REP_JSON):
        with open(SELEX_REP_JSON) as f:
            sr_data = json.load(f)
        for c in sr_data.get("comparisons", []):
            rep_lookup[(c["pair"], c["frame"], c["reduction"], c["subset"], int(c["k"]))] = c

    pairs_to_run = (
        [p for p in sr.PAIRS if p[0] in ("ELK1_c4_c6", "GBX2_c4_rep", "ELK1_c4_rep")]
        if args.quick else sr.PAIRS
    )
    reds = ("onehot",) if args.quick else ("onehot", "R/Y")
    ks = (2, 3)

    # Load each distinct library once and precompute raw/dedup + motif_aligned/raw_read sequences
    libs = {}
    for _, _, dA, dB in pairs_to_run:
        for d in (dA, dB):
            if d in libs:
                continue
            lib = sr.load_library(d)
            bg_dedup = hs.collapse_duplicates(lib["bg"]).unique
            lo = sr.pwm_logodds(np.asarray(lib["truth"]["pwms"][-1], float))
            w_core = lo.shape[0]
            al_fg_raw, _ = sr.aligned_windows(lib["fg"], lo)
            al_fg_ded, _ = sr.aligned_windows(lib["fg_dedup"], lo)
            al_bg_raw, _ = sr.aligned_windows(lib["bg"], lo)
            al_bg_ded, _ = sr.aligned_windows(bg_dedup, lo)
            lib["info"]["bg_unique_dedup"] = len(bg_dedup)
            lib["info"]["aligned_bg_dedup"] = len(al_bg_ded)
            libs[d] = dict(
                dir=d,
                info=lib["info"],
                w_core=w_core,
                frames={
                    ("motif_aligned", "raw"): (al_fg_raw, al_bg_raw, w_core, "complete_case"),
                    ("motif_aligned", "dedup"): (al_fg_ded, al_bg_ded, w_core, "complete_case"),
                    ("raw_read", "raw"): (lib["fg"], lib["bg"], None, "major"),
                    ("raw_read", "dedup"): (lib["fg_dedup"], bg_dedup, None, "major"),
                },
            )
            log(f"Loaded {d}: raw fg/bg={len(lib['fg']):,}/{len(lib['bg']):,} "
                f"dedup={len(lib['fg_dedup']):,}/{len(bg_dedup):,} "
                f"aligned_bg={len(al_bg_raw)}/{len(al_bg_ded)}")

    scan_cache = {}
    records = []
    power_rows = []
    gate2_rows = []
    disagree_all_rows = []
    skipped_libs = []
    dup_reports = []
    comparisons = []
    skipped_pairs = []

    def get_run(dname, frame, dedup_mode, red, k):
        key = (dname, frame, dedup_mode, red, k)
        if key not in scan_cache:
            res = run_library_scan(
                libs[dname], frame, dedup_mode, red, k, args.threads, args.seed, warn_sink
            )
            scan_cache[key] = res
            if res["skipped"]:
                skipped_libs.append(res)
                log(f"  SKIP {dname} {frame} {dedup_mode} {red} k={k}: "
                    f"M_fg={res['M_fg']}, M_bg={res['M_bg']} ({res['reason']})")
            else:
                records.extend(res["records"])
                power_rows.append(res["power"])
                gate2_rows.append(res["gate2"])
                disagree_all_rows.append(res["contrast_direction_disagreement"])
                if red == "onehot" and k == 2:
                    dup_reports.append(dict(
                        dataset=dname, frame=frame, dedup_mode=dedup_mode,
                        fg=res["dup_fg"], bg=res["dup_bg"],
                    ))
                rc = res["records"][2]
                rb = res["records"][1]
                rf = res["records"][0]
                log(f"  {dname} {frame} {dedup_mode} {red} k={k}: "
                    f"fg={rf['n_bonferroni_exact']} bg={rb['n_bonferroni_exact']} "
                    f"con={rc['n_bonferroni_exact']}/{rc['n_bonferroni_asym']} "
                    f"(lq95={rc['lambda_q95']})")
        return scan_cache[key]

    for pair_name, kind, dirA, dirB in pairs_to_run:
        len_eq = (libs[dirA]["info"]["read_length"] == libs[dirB]["info"]["read_length"])
        frames_pair = ["motif_aligned", "raw_read"] if len_eq else ["motif_aligned"]
        w_core = libs[dirA]["w_core"]
        for frame in frames_pair:
            for dedup_mode in ("raw", "dedup"):
                for red in reds:
                    for k in ks:
                        outA = get_run(dirA, frame, dedup_mode, red, k)
                        outB = get_run(dirB, frame, dedup_mode, red, k)
                        cmp = compare_contrast_replicates(
                            pair_name, kind, frame, dedup_mode, red, k,
                            outA, outB, args.threads, args.seed,
                            w_core if frame == "motif_aligned" else None,
                            rep_lookup,
                        )
                        if cmp["skipped"]:
                            skipped_pairs.append(cmp)
                        else:
                            comparisons.append(cmp)
                            log(f"    REP [{pair_name} {frame} {dedup_mode} {red} k={k}]: "
                                f"rho_z={cmp['spearman_z']} "
                                f"con_ex={cmp['exact']['n_bonf_A']}/{cmp['exact']['n_bonf_B']} "
                                f"idx_rep={cmp['exact']['frac_index_A_in_B_bonf']} "
                                f"(sel_ref={cmp['selected_alone_ref']['frac_index_A_in_B_bonf'] if cmp['selected_alone_ref'] else None})")

    # Gate 2 Superseded (first-pass criterion, preserved) + Restated (M9b carried_by)
    gate2_sup_summary = []
    gate2_res_summary = []
    t_max_con_bg = GATE2_RESTATED_THRESHOLDS["max_frac_contrast_carried_by_bg"]
    t_max_bg_con_bg = GATE2_RESTATED_THRESHOLDS["max_frac_bg_hits_contrast_carried_by_bg"]
    for dm in ("raw", "dedup"):
        sub = [g for g in gate2_rows if g["frame"] == "raw_read" and g["reduction"] == "onehot"
               and g["k"] == 2 and g["dedup_mode"] == dm]
        n_bg = sum(g["exact"]["n_bg_bonf"] for g in sub)
        n_rem = sum(g["exact"]["n_removed"] for g in sub)
        n_car = sum(g["exact"]["n_bg_carried"] for g in sub)
        n_fg_drv = sum(g["exact"]["n_fg_driven"] for g in sub)
        n_nf = sum(g["exact"]["n_bg_not_fg_stronger"] for g in sub)
        n_nf_rem = sum(g["exact"]["n_bg_not_fg_stronger_removed"] for g in sub)
        frac_not_car = (n_bg - n_car) / n_bg if n_bg else 1.0
        frac_nf_rem = n_nf_rem / n_nf if n_nf else 1.0
        frac_tot_rem = n_rem / n_bg if n_bg else 1.0
        passed_sup = (frac_not_car >= 0.90) and (frac_nf_rem >= 0.90)
        gate2_sup_summary.append(dict(
            dedup_mode=dm,
            n_libraries=len(sub),
            n_bg_bonf_exact=int(n_bg),
            n_removed_total=int(n_rem),
            n_bg_carried=int(n_car),
            n_fg_driven=int(n_fg_drv),
            n_not_fg_stronger=int(n_nf),
            n_not_fg_stronger_removed=int(n_nf_rem),
            frac_removed_total=frac_tot_rem,
            frac_not_bg_carried=frac_not_car,
            frac_removed_when_not_fg_stronger=frac_nf_rem,
            passed=bool(passed_sup),
        ))

        n_con_ex = sum(g["exact"]["n_contrast_bonf"] for g in sub)
        n_con_lib_bg = sum(g["exact"]["n_contrast_lib_bg"] for g in sub)
        n_con_lib_fg = sum(g["exact"]["n_contrast_lib_fg"] for g in sub)
        n_con_lib_rev = sum(g["exact"]["n_contrast_lib_reversed"] for g in sub)
        n_con_lib_nei = sum(g["exact"]["n_contrast_lib_neither"] for g in sub)
        n_bg_in_con_lib_bg = sum(g["exact"]["n_bg_in_con_lib_bg"] for g in sub)
        n_bg_in_con_lib_fg = sum(g["exact"]["n_bg_in_con_lib_fg"] for g in sub)
        n_bg_in_con_lib_rev = sum(g["exact"]["n_bg_in_con_lib_reversed"] for g in sub)
        n_bg_in_con_lib_nei = sum(g["exact"]["n_bg_in_con_lib_neither"] for g in sub)
        frac_con_bg = (n_con_lib_bg / n_con_ex) if n_con_ex else 0.0
        frac_bg_con_bg = (n_bg_in_con_lib_bg / n_bg) if n_bg else 0.0
        passed_res = (frac_con_bg <= t_max_con_bg) and (frac_bg_con_bg <= t_max_bg_con_bg)
        gate2_res_summary.append(dict(
            dedup_mode=dm,
            n_libraries=len(sub),
            n_contrast_bonf_exact=int(n_con_ex),
            n_contrast_carried_by_bg=int(n_con_lib_bg),
            n_contrast_carried_by_fg=int(n_con_lib_fg),
            n_contrast_carried_by_reversed=int(n_con_lib_rev),
            n_contrast_carried_by_neither=int(n_con_lib_nei),
            frac_contrast_carried_by_bg=frac_con_bg,
            n_bg_bonf_exact=int(n_bg),
            n_bg_in_contrast_carried_by_bg=int(n_bg_in_con_lib_bg),
            n_bg_in_contrast_carried_by_fg=int(n_bg_in_con_lib_fg),
            n_bg_in_contrast_carried_by_reversed=int(n_bg_in_con_lib_rev),
            n_bg_in_contrast_carried_by_neither=int(n_bg_in_con_lib_nei),
            frac_bg_hits_contrast_carried_by_bg=frac_bg_con_bg,
            passed=bool(passed_res),
        ))
    gate2_sup_passed = bool(gate2_sup_summary) and all(g["passed"] for g in gate2_sup_summary)
    gate2_res_passed = bool(gate2_res_summary) and all(g["passed"] for g in gate2_res_summary)

    # Aggregate direction disagreements (old logic vs library carried_by)
    all_con_mat = {}
    all_con_tot = 0
    all_con_dis = 0
    all_con_exs = []
    seen_pairs = {}
    for dr in disagree_all_rows:
        all_con_tot += dr["n_contrast_bonf_exact"]
        all_con_dis += dr["n_disagree"]
        for kpair, cnt in dr["matrix"].items():
            all_con_mat[kpair] = all_con_mat.get(kpair, 0) + cnt
        for ex in dr["examples"]:
            pair_k = (ex["old_label"], ex["carried_by"])
            if seen_pairs.get(pair_k, 0) < 3 and len(all_con_exs) < 12:
                seen_pairs[pair_k] = seen_pairs.get(pair_k, 0) + 1
                all_con_exs.append(ex)

    bg_con_mat = {}
    bg_con_tot = 0
    bg_con_dis = 0
    bg_con_exs = []
    seen_bg_pairs = {}
    for gr in gate2_rows:
        exd = gr["exact"]
        bg_con_dis += exd["disagree_count"]
        for kpair, cnt in exd["disagree_matrix"].items():
            bg_con_mat[kpair] = bg_con_mat.get(kpair, 0) + cnt
            bg_con_tot += cnt
        for ex in exd["disagree_examples"]:
            pair_k = (ex["old_label"], ex["carried_by"])
            if seen_bg_pairs.get(pair_k, 0) < 3 and len(bg_con_exs) < 12:
                seen_bg_pairs[pair_k] = seen_bg_pairs.get(pair_k, 0) + 1
                bg_con_exs.append(ex)

    direction_disagreement = dict(
        note="Old direction logic calls bg_carried if g2_bg > g2_fg and sign(theta_bg)*sign(z_contrast) < 0, "
             "fg_driven if g2_fg >= g2_bg, else other. Library carried_by requires |z_g| = sqrt(g2_g) >= 2.0 "
             "within a group ('neither' if neither group >= 2, 'reversed' if both >= 2 with opposite signs).",
        all_contrast_bonf_exact=dict(
            n_hits=int(all_con_tot),
            n_disagree=int(all_con_dis),
            frac_disagree=(all_con_dis / all_con_tot) if all_con_tot else 0.0,
            matrix=dict(sorted(all_con_mat.items())),
            examples=all_con_exs,
        ),
        bg_hits_in_contrast_exact=dict(
            n_hits=int(bg_con_tot),
            n_disagree=int(bg_con_dis),
            frac_disagree=(bg_con_dis / bg_con_tot) if bg_con_tot else 0.0,
            matrix=dict(sorted(bg_con_mat.items())),
            examples=bg_con_exs,
        ),
    )

    # B.3 Replication verdict summary (contrast all vs contrast fg-carried vs selected-alone)
    rep_summary = []
    for frame in ("motif_aligned", "raw_read"):
        for dm in ("raw", "dedup"):
            for k in ks:
                rows = [c for c in comparisons if c["frame"] == frame and c["dedup_mode"] == dm
                        and c["reduction"] == "onehot" and c["k"] == k and c.get("selected_alone_ref")]
                if not rows:
                    continue
                con_rhos = [c["spearman_z"] for c in rows if c["spearman_z"] is not None]
                sel_rhos = [c["selected_alone_ref"]["spearman_z"] for c in rows
                            if c["selected_alone_ref"]["spearman_z"] is not None]
                con_idx_as = [c["asym"]["frac_index_A_in_B_bonf"] for c in rows
                              if c["asym"]["frac_index_A_in_B_bonf"] is not None]
                con_fg_idx_as = [c["asym_fg_carried"]["frac_index_A_in_B_bonf"] for c in rows
                                 if c["asym_fg_carried"]["frac_index_A_in_B_bonf"] is not None]
                con_idx_ex = [c["exact"]["frac_index_A_in_B_bonf"] for c in rows
                              if c["exact"]["frac_index_A_in_B_bonf"] is not None]
                con_fg_idx_ex = [c["exact_fg_carried"]["frac_index_A_in_B_bonf"] for c in rows
                                 if c["exact_fg_carried"]["frac_index_A_in_B_bonf"] is not None]
                con_bonf_ex = [c["exact"]["frac_bonf_A_in_B"] for c in rows
                               if c["exact"]["frac_bonf_A_in_B"] is not None]
                con_fg_bonf_ex = [c["exact_fg_carried"]["frac_bonf_A_in_B"] for c in rows
                                  if c["exact_fg_carried"]["frac_bonf_A_in_B"] is not None]
                sel_idx_as = [c["selected_alone_ref"]["frac_index_A_in_B_bonf"] for c in rows
                              if c["selected_alone_ref"]["frac_index_A_in_B_bonf"] is not None]
                m_fg_as = float(np.mean(con_fg_idx_as)) if con_fg_idx_as else None
                m_sel_as = float(np.mean(sel_idx_as)) if sel_idx_as else None
                rep_summary.append(dict(
                    frame=frame, dedup_mode=dm, k=int(k), n_pairs=len(rows),
                    mean_contrast_rho_z=float(np.mean(con_rhos)) if con_rhos else None,
                    mean_selected_rho_z=float(np.mean(sel_rhos)) if sel_rhos else None,
                    mean_contrast_idx_rep_asym=float(np.mean(con_idx_as)) if con_idx_as else None,
                    mean_contrast_fg_idx_rep_asym=m_fg_as,
                    mean_selected_idx_rep_asym=m_sel_as,
                    mean_contrast_idx_rep_exact=float(np.mean(con_idx_ex)) if con_idx_ex else None,
                    mean_contrast_fg_idx_rep_exact=float(np.mean(con_fg_idx_ex)) if con_fg_idx_ex else None,
                    mean_contrast_bonf_rep_exact=float(np.mean(con_bonf_ex)) if con_bonf_ex else None,
                    mean_contrast_fg_bonf_rep_exact=float(np.mean(con_fg_bonf_ex)) if con_fg_bonf_ex else None,
                    fg_reaches_selected_idx_rep_asym=(
                        bool(m_fg_as >= m_sel_as) if (m_fg_as is not None and m_sel_as is not None) else None
                    ),
                ))

    out = dict(
        regime="selex_contrast",
        script="validation/selex_contrast.py",
        quick=args.quick,
        device=dev_used,
        device_requested=args.device,
        threads=args.threads,
        seed=args.seed,
        git_commit=_git_commit(),
        hgsse_version=hgsse.__version__,
        min_group_size=MIN_GROUP_SIZE,
        p_value_note="Exact conditional p (log10_p_exact_bonf) is primary for 2-group contrast; asymptotic log10_p_bonf is also reported for side-by-side comparison with selex_replicates.json.",
        previous_run=prev_run,
        libraries={d: libs[d]["info"] for d in sorted(libs)},
        skipped_libraries=skipped_libs,
        skipped_pairs=skipped_pairs,
        gates=dict(
            gate2_restated=dict(
                criterion=GATE2_RESTATED_CRITERION,
                thresholds=GATE2_RESTATED_THRESHOLDS,
                passed=gate2_res_passed,
                summary=gate2_res_summary,
                rows=gate2_rows,
            ),
            gate2_superseded=dict(
                criterion=GATE2_SUPERSEDED_CRITERION,
                passed=gate2_sup_passed,
                summary=gate2_sup_summary,
            ),
        ),
        direction_disagreement=direction_disagreement,
        records=records,
        comparisons=comparisons,
        replication_summary=rep_summary,
        power_limits=power_rows,
        duplicate_reports=dup_reports,
        warnings_recorded=warn_sink,
        seconds=round(time.time() - T0, 2),
    )

    with open(jpath, "w") as f:
        json.dump(sr.jclean(out), f, indent=1)
    with open(mpath, "w") as f:
        f.write(render_md(sr.jclean(out)))
    log(f"wrote {jpath} and {mpath} in {out['seconds']} s")


def render_md(out):
    q = out["quick"]
    stem = "selex_contrast.quick" if q else "selex_contrast"
    _f = sr._f
    s = ["# HGSSE real-data validation — HT-SELEX group contrast (`fg` vs `bg`)\n"]
    if q:
        s.append("**QUICK RUN** (`--quick`). Subset of pairs and reductions; see full run for all settings.\n")
    s.append(f"Generated by `{out['script']}` (device `{out['device']}`, {out['threads']} threads, "
             f"seed {out['seed']}, commit `{out['git_commit']}`, {out['seconds']} s). "
             f"Every number below is read from `validation/results/{stem}.json`.\n")
    s.append(f"> {out['p_value_note']} Minimum group size: {out['min_group_size']} "
             f"(libraries below this in `bg` or `fg` are skipped and counted, never forced). "
             f"Note: `carried_by` is descriptive only (within-group |z_g| >= 2 threshold); interpret "
             f"hits alongside their per-group terms `theta_bg`/`theta_fg` and `g2_bg`/`g2_fg`.\n")

    prev = out.get("previous_run")
    if prev:
        s.append("## Changes since the previous run\n")
        s.append(f"Previous run (`{prev['source']}`, commit `{prev.get('git_commit')}`): "
                 f"superseded Gate 2 verdict was **{'PASS' if prev.get('gate2_superseded_passed') else 'FAIL'}**. "
                 f"The underlying contrast scans are unchanged; this pass replaces the private `_annotate_contrast` "
                 f"import with public `ContrastStrata.annotate` / `hgsse.complete_case`, adds library `carried_by` "
                 f"breakdowns and direction-restricted (`carried_by == 'fg'`) replication and motif-core share, "
                 f"and evaluates the restated Gate 2 alongside the preserved superseded Gate 2.\n")

    # Section 1: Skipped libraries & per-library scans
    s.append("## 1. Skipped libraries (`bg` < min_group_size = 20) and per-library scans\n")
    if out["skipped_libraries"]:
        sk_uniq = sorted({(x["dataset"], x["frame"], x["dedup_mode"], x["M_fg"], x["M_bg"])
                          for x in out["skipped_libraries"]})
        s.append(f"- **Skipped library configurations ({len(sk_uniq)} distinct library×frame×dedup configs, "
                 f"{len(out['skipped_libraries'])} scan entries):** " + "; ".join(
                     f"`{d}` ({fr}/{dm}: M_fg={mf:,}, M_bg={mb:,})" for d, fr, dm, mf, mb in sk_uniq
                 ) + ".\n")

    hdr1 = ["library", "frame", "dedup", "red.", "k", "subset", "M", "n_eval", "n_testable", "λgc", "λq95", "Bonf asym / exact (exact idx)"]
    s.append("| " + " | ".join(hdr1) + " |")
    s.append("|" + "---|" * len(hdr1))
    for r in out["records"]:
        lgc = ("≥" if r.get("lambda_gc_censored") else "") + _f(r.get("lambda_gc"))
        lq95 = ("≥" if r.get("lambda_q95_censored") else "") + _f(r.get("lambda_q95"))
        s.append("| " + " | ".join([
            r["dataset"], r["frame"], r["dedup_mode"], r["reduction"], str(r["k"]), r["subset"],
            _f(r["M"]), _f(r["n_evaluated"]), _f(r["n_testable"]), lgc, lq95,
            f"{_f(r['n_bonferroni_asym'])} / {_f(r['n_bonferroni_exact'])} ({_f(r['n_bonferroni_exact_index'])})",
        ]) + " |")
    s.append("")

    # Section 2: Restated Gate 2 + Superseded Gate 2 + Disagreements
    g2r = out["gates"]["gate2_restated"]
    g2s = out["gates"]["gate2_superseded"]
    s.append("## 2. GATE 2: Background-carried contrast hits (`carried_by`), superseded Gate 2, and direction disagreements\n")
    s.append("### Restated Gate 2 (M9b)\n")
    s.append(f"- **Pre-stated criterion:** {g2r['criterion']}\n")
    s.append(f"- **Overall Restated Gate 2 verdict (`raw_read`, `onehot`, `k=2`):** **{'PASS' if g2r['passed'] else 'FAIL'}**\n")
    for gs in g2r["summary"]:
        s.append(f"- **`{gs['dedup_mode']}` ({gs['n_libraries']} libraries):** "
                 f"{gs['n_contrast_bonf_exact']:,} contrast exact-Bonf hits "
                 f"(fg={gs['n_contrast_carried_by_fg']:,}, bg={gs['n_contrast_carried_by_bg']:,}, "
                 f"rev={gs['n_contrast_carried_by_reversed']:,}, nei={gs['n_contrast_carried_by_neither']:,}), "
                 f"frac `carried_by=='bg'` = {_f(gs['frac_contrast_carried_by_bg'])}; "
                 f"among {gs['n_bg_bonf_exact']:,} bg-alone exact-Bonf hits, "
                 f"{gs['n_bg_in_contrast_carried_by_bg']:,} are contrast hits with `carried_by=='bg'` "
                 f"(frac = {_f(gs['frac_bg_hits_contrast_carried_by_bg'])}; "
                 f"fg={gs['n_bg_in_contrast_carried_by_fg']:,}, rev={gs['n_bg_in_contrast_carried_by_reversed']:,}, "
                 f"nei={gs['n_bg_in_contrast_carried_by_neither']:,}) — **{'PASS' if gs['passed'] else 'FAIL'}**.\n")

    hdr2r = ["library", "dedup", "con Bonf (ex.)", "con bg", "con fg", "con rev", "con nei", "frac con bg", "bg-alone Bonf", "bg->con bg", "frac bg->con bg"]
    s.append("| " + " | ".join(hdr2r) + " |")
    s.append("|" + "---|" * len(hdr2r))
    for row in g2r["rows"]:
        if row["frame"] != "raw_read" or row["reduction"] != "onehot" or row["k"] != 2:
            continue
        d = row["exact"]
        s.append("| " + " | ".join([
            row["dataset"], row["dedup_mode"], _f(d["n_contrast_bonf"]),
            _f(d["n_contrast_lib_bg"]), _f(d["n_contrast_lib_fg"]),
            _f(d["n_contrast_lib_reversed"]), _f(d["n_contrast_lib_neither"]),
            _f(d["n_contrast_lib_bg"] / d["n_contrast_bonf"]) if d["n_contrast_bonf"] else "–",
            _f(d["n_bg_bonf"]), _f(d["n_bg_in_con_lib_bg"]),
            _f(d["n_bg_in_con_lib_bg"] / d["n_bg_bonf"]) if d["n_bg_bonf"] else "–",
        ]) + " |")
    s.append("")

    s.append("### Superseded Gate 2 (first pass, preserved)\n")
    s.append(f"- **Superseded criterion:** {g2s['criterion']}\n")
    s.append(f"- **Superseded verdict (`raw_read`, `onehot`, `k=2`):** **{'PASS' if g2s['passed'] else 'FAIL'}**\n")
    for gs in g2s["summary"]:
        s.append(f"- **`{gs['dedup_mode']}` ({gs['n_libraries']} libraries):** "
                 f"{gs['n_bg_bonf_exact']:,} bg-alone exact-Bonf hits -> "
                 f"{gs['n_removed_total']:,} removed ({_f(gs['frac_removed_total'])}), "
                 f"{gs['n_bg_carried']:,} old bg-carried ({_f(gs['frac_not_bg_carried'])} not bg-carried), "
                 f"{gs['n_fg_driven']:,} old fg-driven; among {gs['n_not_fg_stronger']:,} where g2_fg ≤ g2_bg, "
                 f"{gs['n_not_fg_stronger_removed']:,} removed ({_f(gs['frac_removed_when_not_fg_stronger'])}) — "
                 f"**{'PASS' if gs['passed'] else 'FAIL'}**.\n")

    hdr2 = ["library", "frame", "dedup", "red.", "k", "bg Bonf (ex.)", "removed (untest.)", "old bg-car", "old fg-drv", "frac not bg-car", "frac rem (fg≤bg)"]
    s.append("| " + " | ".join(hdr2) + " |")
    s.append("|" + "---|" * len(hdr2))
    for row in g2r["rows"]:
        if row["k"] != 2:
            continue
        d = row["exact"]
        if d["n_bg_bonf"] == 0:
            continue
        s.append("| " + " | ".join([
            row["dataset"], row["frame"], row["dedup_mode"], row["reduction"], str(row["k"]),
            _f(d["n_bg_bonf"]), f"{_f(d['n_removed'])} ({_f(d['n_untestable_in_contrast'])})",
            _f(d["n_bg_carried"]), _f(d["n_fg_driven"]),
            _f(d["frac_not_bg_carried"]), _f(d["frac_removed_when_not_fg_stronger"]),
        ]) + " |")
    s.append("")

    dd = out["direction_disagreement"]
    s.append("### Disagreements between library `carried_by` and script's old direction logic\n")
    s.append(f"- {dd['note']}\n")
    for lbl, blk in (("All contrast exact-Bonf hits", dd["all_contrast_bonf_exact"]),
                     ("bg-alone exact-Bonf hits surviving in contrast", dd["bg_hits_in_contrast_exact"])):
        mat_str = ", ".join(f"`{k}`: {v:,}" for k, v in blk["matrix"].items()) or "none"
        s.append(f"- **{lbl}:** {blk['n_disagree']:,} / {blk['n_hits']:,} disagreements ({_f(blk['frac_disagree'])}); breakdown: {mat_str}.\n")
        for ex in blk["examples"][:4]:
            s.append(f"  - e.g. `{ex['dataset']}` ({ex['frame']}/{ex['dedup_mode']}/{ex['reduction']} k={ex['k']}): "
                     f"old=`{ex['old_label']}` vs `carried_by`=`{ex['carried_by']}` "
                     f"(g2_bg={_f(ex['g2_bg'])}, g2_fg={_f(ex['g2_fg'])}, "
                     f"θ_bg={_f(ex['theta_bg'])}, θ_fg={_f(ex['theta_fg'])}, z_c={_f(ex['z_contrast'])})\n")

    # Section 3: Contrast hits by carried_by
    s.append("## 3. Contrast hits by `carried_by` (`fg` / `bg` / `reversed` / `neither`)\n")
    hdr_cb = ["library", "frame", "dedup", "red.", "k", "exact Bonf total", "fg (idx)", "bg (idx)", "reversed (idx)", "neither (idx)"]
    s.append("| " + " | ".join(hdr_cb) + " |")
    s.append("|" + "---|" * len(hdr_cb))
    for r in out["records"]:
        if r["subset"] != "contrast":
            continue
        cbe = r["carried_by_exact"]
        cbi = r["carried_by_exact_index"]
        s.append("| " + " | ".join([
            r["dataset"], r["frame"], r["dedup_mode"], r["reduction"], str(r["k"]),
            _f(r["n_bonferroni_exact"]),
            f"{_f(cbe['fg'])} ({_f(cbi['fg'])})",
            f"{_f(cbe['bg'])} ({_f(cbi['bg'])})",
            f"{_f(cbe['reversed'])} ({_f(cbi['reversed'])})",
            f"{_f(cbe['neither'])} ({_f(cbi['neither'])})",
        ]) + " |")
    s.append("")

    # Section 4: Cross-library replication (all vs fg-carried vs selected-alone)
    s.append("## 4. Cross-library replication: all contrast vs `carried_by == 'fg'` vs selected-alone\n")
    hdr3 = ["pair", "frame", "dedup", "red.", "k", "con ρ(z) vs sel ρ(z)", "all con A/B (shared, ex.)", "fg-car A/B (shared, ex.)", "all idx rep A→B (ex./asym)", "fg-car idx rep A→B (ex./asym)", "sel idx rep A→B (asym)", "bg-rep in con (any/old-bg/lib-bg)"]
    s.append("| " + " | ".join(hdr3) + " |")
    s.append("|" + "---|" * len(hdr3))
    for c in out["comparisons"]:
        sr_ref = c.get("selected_alone_ref") or {}
        bgc = c.get("bg_replicated_check")
        bgc_str = (f"{bgc['n_replicated_bg_hits']} -> {bgc['n_replicated_in_contrast_same_sign']}/"
                   f"{bgc['n_replicated_in_contrast_bg_carried']}/{bgc['n_replicated_in_contrast_lib_bg_carried']}"
                   if bgc else "–")
        fg_ex = c["exact_fg_carried"]
        fg_as = c["asym_fg_carried"]
        s.append("| " + " | ".join([
            c["pair"], c["frame"], c["dedup_mode"], c["reduction"], str(c["k"]),
            f"{_f(c['spearman_z'])} vs {_f(sr_ref.get('spearman_z'))}",
            f"{_f(c['exact']['n_bonf_A'])}/{_f(c['exact']['n_bonf_B'])} ({_f(c['exact']['n_bonf_shared_same_sign'])})",
            f"{_f(fg_ex['n_bonf_A'])}/{_f(fg_ex['n_bonf_B'])} ({_f(fg_ex['n_bonf_shared_same_sign'])})",
            f"{_f(c['exact']['frac_index_A_in_B_bonf'])} / {_f(c['asym']['frac_index_A_in_B_bonf'])}",
            f"{_f(fg_ex['frac_index_A_in_B_bonf'])} / {_f(fg_as['frac_index_A_in_B_bonf'])}",
            _f(sr_ref.get("frac_index_A_in_B_bonf")),
            bgc_str,
        ]) + " |")
    s.append("")
    if out["replication_summary"]:
        for rs in out["replication_summary"]:
            s.append(f"- **Summary (`{rs['frame']}`, `{rs['dedup_mode']}`, `onehot`, `k={rs['k']}`, {rs['n_pairs']} pairs):** "
                     f"mean ρ(z) contrast={_f(rs['mean_contrast_rho_z'])} vs sel={_f(rs['mean_selected_rho_z'])}; "
                     f"idx rep A→B (asym) all-con={_f(rs['mean_contrast_idx_rep_asym'])}, "
                     f"fg-carried={_f(rs['mean_contrast_fg_idx_rep_asym'])} vs sel={_f(rs['mean_selected_idx_rep_asym'])}; "
                     f"exact idx rep all={_f(rs['mean_contrast_idx_rep_exact'])}, "
                     f"fg-carried={_f(rs['mean_contrast_fg_idx_rep_exact'])}; "
                     f"fg-carried >= sel (asym)? `{rs['fg_reaches_selected_idx_rep_asym']}`.\n")

    # Section 5: Power limit & motif-core share by direction
    s.append("## 5. Power limit, untestable cells, and motif-core share by direction\n")
    hdr4 = ["library", "frame", "dedup", "red.", "k", "M_fg / M_bg", "n_testable con / fg (ratio)", "untest bg-only", "fg lost to bg", "con core share (enrich.)"]
    s.append("| " + " | ".join(hdr4) + " |")
    s.append("|" + "---|" * len(hdr4))
    for p in out["power_limits"]:
        if p["reduction"] != "onehot":
            continue
        con_rec = next((r for r in out["records"]
                        if r["dataset"] == p["dataset"] and r["frame"] == p["frame"]
                        and r["dedup_mode"] == p["dedup_mode"] and r["reduction"] == p["reduction"]
                        and r["k"] == p["k"] and r["subset"] == "contrast"), {})
        cs_str = (f"{_f(con_rec.get('exact_bonf_frac_all_in_core'))} ({_f(p.get('contrast_core_enrichment_exact'))}×)"
                  if con_rec.get("exact_bonf_frac_all_in_core") is not None else "–")
        s.append("| " + " | ".join([
            p["dataset"], p["frame"], p["dedup_mode"], p["reduction"], str(p["k"]),
            f"{p['M_fg']:,} / {p['M_bg']:,}",
            f"{_f(p['n_testable_contrast'])} / {_f(p['n_testable_fg'])} ({_f(p['ratio_testable_contrast_to_fg'])})",
            _f(p.get("frac_untestable_bg_only")),
            _f(p.get("frac_fg_testable_lost_to_bg")),
            cs_str,
        ]) + " |")
    s.append("")

    s.append("### Motif-core share by direction (`motif_aligned`, exact-Bonferroni hits)\n")
    hdr_core = ["library", "dedup", "red.", "k", "baseline core", "sel-alone core (n)", "all con core (n)", "fg core (n)", "bg core (n)", "rev core (n)", "nei core (n)"]
    s.append("| " + " | ".join(hdr_core) + " |")
    s.append("|" + "---|" * len(hdr_core))
    for r in out["records"]:
        if r["frame"] != "motif_aligned" or r["subset"] != "contrast" or r["n_bonferroni_exact"] == 0:
            continue
        fg_rec = next((x for x in out["records"]
                       if x["dataset"] == r["dataset"] and x["frame"] == r["frame"]
                       and x["dedup_mode"] == r["dedup_mode"] and x["reduction"] == r["reduction"]
                       and x["k"] == r["k"] and x["subset"] == "selected_alone"), {})
        pw = next((p for p in out["power_limits"]
                   if p["dataset"] == r["dataset"] and p["frame"] == r["frame"]
                   and p["dedup_mode"] == r["dedup_mode"] and p["reduction"] == r["reduction"]
                   and p["k"] == r["k"]), {})
        cbd = r.get("core_by_direction_exact") or {}
        def _cs(d):
            if not d or d["n"] == 0:
                return "0 (0)"
            return f"{_f(d['frac_all_in_core'])} ({d['n']})"
        s.append("| " + " | ".join([
            r["dataset"], r["dedup_mode"], r["reduction"], str(r["k"]),
            _f(pw.get("baseline_testable_frac_all_in_core")),
            f"{_f(fg_rec.get('exact_bonf_frac_all_in_core'))} ({_f(fg_rec.get('n_bonferroni_exact'))})",
            f"{_f(r.get('exact_bonf_frac_all_in_core'))} ({_f(r.get('n_bonferroni_exact'))})",
            _cs(cbd.get("fg")), _cs(cbd.get("bg")), _cs(cbd.get("reversed")), _cs(cbd.get("neither")),
        ]) + " |")
    s.append("")

    # Section 6: Duplicates & warnings
    s.append("## 6. Duplicate-row reports and recorded warnings\n")
    for dr in out["duplicate_reports"]:
        s.append(f"- **`{dr['dataset']}` ({dr['frame']}/{dr['dedup_mode']}):** "
                 f"fg dup={dr['fg']['duplicate_fraction']:.4f} (max {dr['fg']['max_copies']:,}), "
                 f"bg dup={dr['bg']['duplicate_fraction']:.4f} (max {dr['bg']['max_copies']:,}).\n")
    if out["warnings_recorded"]:
        s.append(f"- **Warnings recorded ({len(out['warnings_recorded'])} entries):** " + "; ".join(
            f"`{w['context']}` {w['category']} (×{w['count']})" for w in out["warnings_recorded"][:12]
        ) + (f" ... (+{len(out['warnings_recorded']) - 12} more)" if len(out["warnings_recorded"]) > 12 else "") + ".\n")
    else:
        s.append("- **Warnings recorded:** none.\n")
    return "\n".join(s) + "\n"


if __name__ == "__main__":
    main()
