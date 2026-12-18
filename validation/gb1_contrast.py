#!/usr/bin/env python
"""Real-data validation of group contrast (M9, plan §18.4 gates 2 & 4) on GB1 (Wu et al. 2016).

Evaluates two-group contrast (`selected` vs `input`, count-weighted resampling) across
k = 2, 3, 4 and protein encodings (`onehot`, `major_minor`, `physicochemical`):
  1. Per-group alone (`input`, `selected`) vs `contrast` calibration and Bonferroni hits
     (exact conditional p primary for 2 groups; asymptotic χ²₁ also reported).
  2. GATE 1 (§18.4 gate 2): input-alone Bonferroni hits must not reappear as contrast hits
     attributable to the input library.
  3. Survival of selected-alone hits in contrast, and contrast hits not significant alone.
  4. Agreement with fitness-weighted and additive / global-epistasis controls in gb1.json.
  5. Resampling noise (§18.4 gate 4): 10 seeds at 100k and 400k rows/group (quick: 3 seeds
     at 20k and 50k) — between-seed SD of z_contrast vs |z| and pairwise Jaccard overlap.
  6. Duplicate-row diagnostics (`Dataset.duplicate_report()`).

Run from repository root:
    .venv/bin/python validation/gb1_contrast.py --device cpu
    .venv/bin/python validation/gb1_contrast.py --device cpu --quick
"""
from __future__ import annotations

import argparse
import contextlib
import itertools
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
from hgsse import complete_case as hcc  # noqa: E402
from hgsse import contrast as hcon  # noqa: E402
from hgsse.hits import carried_by as compute_carried_by  # noqa: E402
import gb1  # noqa: E402

RESULTS_DIR = os.path.join(HERE, "results")
GB1_JSON = os.path.join(RESULTS_DIR, "gb1.json")
LOG05 = gb1.LOG05
STABILITY_JACCARD_THRESHOLD = 0.85

GATE1_CRITERION = (
    "On the primary encoding `onehot` across k in {2, 3, 4}, of the exact-Bonferroni hits "
    "of `input` scanned alone, the fraction that are exact-Bonferroni contrast hits carried "
    "by the input group (`g2_input > g2_selected` and `theta_input * z_contrast < 0`) must be "
    "<= 0.10 when n_input_bonf > 5, and 0 when n_input_bonf <= 5."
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
    g1_old = (old.get("gates") or {}).get("gate1") or {}
    return dict(
        source=src,
        git_commit=old.get("git_commit"),
        quick=old.get("quick"),
        gate1_passed=g1_old.get("passed"),
        resampling_noise_cells=(old.get("resampling_noise") or {}).get("cells"),
    )


def make_dataset(X_sub, encoding, warn_sink, ctx):
    with capture_warnings(warn_sink, ctx):
        if encoding == "onehot":
            return hgsse.Dataset.from_numpy(
                X_sub, alphabet="protein", reduction="onehot", min_maf=0.0, compact=False
            )
        if encoding == "major_minor":
            return hgsse.Dataset.from_numpy(
                X_sub, alphabet="protein", reduction="major_minor", min_maf=0.0, compact=False
            )
        if encoding == "physicochemical":
            return hgsse.Dataset.from_numpy(
                X_sub, alphabet="protein", reduction="physicochemical",
                classes=gb1.HYDROPHOBIC, min_maf=0.0, compact=False
            )
    raise ValueError(f"Unknown encoding: {encoding}")


def _combo_from_cols(ds, cols):
    return "+".join(
        gb1.format_channel_label(int(c) // ds.c, ds.column_label(int(c)))
        for c in cols
    )


def scan_gb1_mode(ds, k, dataset_name, subset_name, encoding, *,
                  contrast_labels=None, reference=None, threads=8, device="cpu",
                  warn_sink=None, ctx="scan"):
    t0 = time.time()
    topo = hgsse.Topology.window(k, ds.L - 1)
    kw = {}
    if contrast_labels is not None:
        kw = dict(contrast=contrast_labels, reference=reference)
    with capture_warnings(warn_sink if warn_sink is not None else [], ctx):
        res = hgsse.scan(
            ds, topo, metric="g2", top_k=20000, histogram=True,
            max_log10_p_bonf=LOG05, exact_p=True, n_threads=threads, device=device, **kw
        )
    hits = res.hits
    n_eval = int(res.n_evaluated)
    n_unid = int(res.n_unidentifiable)
    n_test = int(res.n_testable)

    is_contrast = contrast_labels is not None
    cs = res.extra.get("sample_strata") if is_contrast else None

    rec = dict(
        regime="gb1_contrast",
        dataset=dataset_name,
        subset=subset_name,
        encoding=encoding,
        reduction=ds.reduction,
        k=int(k),
        M=int(ds.M),
        L=int(ds.L),
        c=int(ds.c),
        n_valid_cols=int(ds.n_valid_cols),
        topology=f"window(k={k},W={ds.L - 1})",
        n_evaluated=n_eval,
        n_testable=n_test,
        n_unidentifiable=n_unid,
        frac_unidentifiable=(n_unid / n_eval) if n_eval else None,
        lambda_gc=gb1._fl(res.lambda_gc),
        lambda_gc_censored=bool(res.lambda_gc_censored),
        lambda_q95=gb1._fl(res.lambda_q95),
        lambda_q95_censored=bool(res.lambda_q95_censored),
        bonferroni_truncated=bool(res.truncated),
        n_retained=len(hits),
        max_g2=float(np.max(hits.g2)) if len(hits) else 0.0,
    )
    if is_contrast and cs is not None:
        rec["M_input"] = int(cs.group_sizes[0])
        rec["M_selected"] = int(cs.group_sizes[1])

    if len(hits):
        sa = np.asarray(hits["log10_p_bonf"]) <= LOG05
        se = np.asarray(hits["log10_p_exact_bonf"]) <= LOG05
        st = np.asarray(hits["log10_p_exact_testable_bonf"]) <= LOG05
        rec["n_bonferroni_asym"] = int(sa.sum())
        rec["n_bonferroni_exact"] = int(se.sum())
        rec["n_bonferroni_exact_testable"] = int(st.sum())
        rec["n_bonferroni_asym_index"] = int(hits.clump(0, mask=sa).n_index) if sa.any() else 0
        rec["n_bonferroni_exact_index"] = int(hits.clump(0, mask=se).n_index) if se.any() else 0
        if is_contrast:
            rec["carried_by_exact"] = {
                g: int((se & hits.is_carried_by(g)).sum())
                for g in ("selected", "input", "reversed", "neither")
            }
            rec["carried_by_asym"] = {
                g: int((sa & hits.is_carried_by(g)).sum())
                for g in ("selected", "input", "reversed", "neither")
            }
    else:
        rec.update(
            n_bonferroni_asym=0, n_bonferroni_exact=0, n_bonferroni_exact_testable=0,
            n_bonferroni_asym_index=0, n_bonferroni_exact_index=0,
        )
        if is_contrast:
            rec["carried_by_exact"] = {g: 0 for g in ("selected", "input", "reversed", "neither")}
            rec["carried_by_asym"] = {g: 0 for g in ("selected", "input", "reversed", "neither")}

    top = []
    for i in range(min(15, len(hits))):
        entry = dict(
            combo=_combo_from_cols(ds, hits.columns[i]),
            gb1_positions=[gb1.GB1_POS[int(p)] for p in hits.orig_pos[i]],
            g2=float(hits.g2[i]),
            z=gb1._fl(hits.z[i]),
            log10_p_bonf=float(hits.log10_p_bonf[i]),
            log10_p_exact_bonf=float(hits.log10_p_exact_bonf[i]),
        )
        if is_contrast:
            entry.update(
                carried_by=str(hits["carried_by"][i]),
                z_contrast=gb1._fl(hits["z_contrast"][i]),
                theta_diff=gb1._fl(hits["theta_diff"][i]),
                theta_input=gb1._fl(hits["theta_input"][i]),
                theta_selected=gb1._fl(hits["theta_selected"][i]),
                g2_input=float(hits["g2_input"][i]),
                g2_selected=float(hits["g2_selected"][i]),
                log10_p_input=float(hits["log10_p_input"][i]),
                log10_p_selected=float(hits["log10_p_selected"][i]),
            )
        else:
            entry["delta"] = float(hits["delta"][i])
        top.append(entry)
    rec["top_hits"] = top
    rec["engine_seconds"] = round(float(res.seconds), 3)
    rec["seconds"] = round(time.time() - t0, 3)
    return rec, res


def full_enumerate_valid(ds, k):
    topo = hgsse.Topology.window(k, ds.L - 1)
    _, loci_all, cols_all = topo.enumerate(ds.L, ds.c)
    ok = np.asarray(ds.col_valid, bool)[cols_all].all(axis=1)
    return np.ascontiguousarray(cols_all[ok]), np.ascontiguousarray(loci_all[ok])


def annotate_full_plain(ds, cols, k, threads):
    """Exact and asymptotic annotation over all valid candidates (<= 160,000)."""
    an = hcc.annotate_columns(ds, cols, exact=True, n_threads=threads)
    n_eval = cols.shape[0]
    unid = np.asarray(an["unidentifiable"], bool)
    n_test = int((~unid).sum())
    lp = np.asarray(an["log10_p"], float)
    lpe = np.asarray(an["log10_p_exact"], float)
    return dict(
        cols=cols,
        n_eval=n_eval,
        n_test=n_test,
        g2=np.asarray(an["g2"], float),
        z=np.asarray(an["z"], float),
        delta=np.asarray(an["delta"], float),
        unid=unid,
        lp=lp,
        lpe=lpe,
        lp_bonf=np.minimum(0.0, lp + math.log10(max(n_eval, 1))),
        lpe_bonf=np.minimum(0.0, lpe + math.log10(max(n_eval, 1))),
    )


def annotate_full_contrast(ds, cs, cols, k, threads):
    """Exact and asymptotic contrast annotation over all valid candidates."""
    an = cs.annotate(cols, exact=True, n_threads=threads)
    n_eval = cols.shape[0]
    df = np.asarray(an["df"], np.int64)
    unid = df == 0
    n_test = int((~unid).sum())
    lp = np.asarray(an["log10_p_contrast"], float)
    lpe = np.asarray(an["log10_p_exact"], float)
    th_g = np.asarray(an["theta_group"], float)
    g2_g = np.asarray(an["g2_group"], float)
    cb = compute_carried_by(th_g, g2_g, ["input", "selected"])
    return dict(
        cols=cols,
        n_eval=n_eval,
        n_test=n_test,
        g2=np.asarray(an["g2_contrast"], float),
        z=np.asarray(an["z_contrast"], float),
        theta_diff=np.asarray(an["theta_diff"], float),
        theta_input=th_g[:, 0],
        theta_selected=th_g[:, 1],
        g2_input=g2_g[:, 0],
        g2_selected=g2_g[:, 1],
        carried_by=cb,
        unid=unid,
        lp=lp,
        lpe=lpe,
        lp_bonf=np.minimum(0.0, lp + math.log10(max(n_eval, 1))),
        lpe_bonf=np.minimum(0.0, lpe + math.log10(max(n_eval, 1))),
    )


def evaluate_gate1_and_overlap(ds_in, ds_sel, ds_con, cs_con, k, encoding, threads):
    """Gate 1 (input-hit suppression) + A.3 (selected survival & contrast-only hits)."""
    cols_in, _ = full_enumerate_valid(ds_in, k)
    cols_sel, _ = full_enumerate_valid(ds_sel, k)
    cols_con, _ = full_enumerate_valid(ds_con, k)
    # Candidate spaces can differ only if min_maf > 0; here min_maf=0 so check alignment
    if not (np.array_equal(cols_in, cols_con) and np.array_equal(cols_sel, cols_con)):
        # Align via tuple map
        map_in = {tuple(r.tolist()): i for i, r in enumerate(cols_in)}
        map_sel = {tuple(r.tolist()): i for i, r in enumerate(cols_sel)}
        ann_in_raw = annotate_full_plain(ds_in, cols_in, k, threads)
        ann_sel_raw = annotate_full_plain(ds_sel, cols_sel, k, threads)
        ann_con = annotate_full_contrast(ds_con, cs_con, cols_con, k, threads)
        idx_in = [map_in.get(tuple(r.tolist()), -1) for r in cols_con]
        idx_sel = [map_sel.get(tuple(r.tolist()), -1) for r in cols_con]

        def _align(raw, idx_list):
            n = len(idx_list)
            out = dict(n_eval=raw["n_eval"], n_test=raw["n_test"])
            for key, default in (("g2", 0.0), ("z", 0.0), ("delta", 0.0),
                                 ("lp", 0.0), ("lpe", 0.0), ("lp_bonf", 0.0),
                                 ("lpe_bonf", 0.0), ("unid", True)):
                arr = np.full(n, default, dtype=raw[key].dtype)
                for p, j in enumerate(idx_list):
                    if j >= 0:
                        arr[p] = raw[key][j]
                out[key] = arr
            return out

        ann_in = _align(ann_in_raw, idx_in)
        ann_sel = _align(ann_sel_raw, idx_sel)
    else:
        ann_in = annotate_full_plain(ds_in, cols_in, k, threads)
        ann_sel = annotate_full_plain(ds_sel, cols_sel, k, threads)
        ann_con = annotate_full_contrast(ds_con, cs_con, cols_con, k, threads)

    def _summarize_mode(p_mode):
        if p_mode == "exact":
            in_sig = (~ann_in["unid"]) & (ann_in["lpe_bonf"] <= LOG05)
            sel_sig = (~ann_sel["unid"]) & (ann_sel["lpe_bonf"] <= LOG05)
            con_sig = (~ann_con["unid"]) & (ann_con["lpe_bonf"] <= LOG05)
        else:
            in_sig = (~ann_in["unid"]) & (ann_in["lp_bonf"] <= LOG05)
            sel_sig = (~ann_sel["unid"]) & (ann_sel["lp_bonf"] <= LOG05)
            con_sig = (~ann_con["unid"]) & (ann_con["lp_bonf"] <= LOG05)

        n_in = int(in_sig.sum())
        n_sel = int(sel_sig.sum())
        n_con = int(con_sig.sum())

        # Gate 1 breakdown of input-alone Bonferroni hits
        in_idx = np.flatnonzero(in_sig)
        n_untest = 0
        n_removed = 0
        n_input_carried = 0
        n_input_carried_only = 0
        n_selected_amplified = 0
        n_sign_reversed = 0
        n_other = 0
        input_carried_examples = []
        in_lib_cb = {"input": 0, "selected": 0, "reversed": 0, "neither": 0}
        in_disagree_mat = {}
        in_disagree_exs = []
        in_disagree_cnt = 0

        def _old_dir(idx):
            ti = ann_con["theta_input"][idx]
            ts = ann_con["theta_selected"][idx]
            gi = ann_con["g2_input"][idx]
            gs = ann_con["g2_selected"][idx]
            zc = ann_con["z"][idx]
            sgn_in = np.sign(ti) if np.isfinite(ti) and ti != 0 else np.sign(ann_in["z"][idx])
            sgn_z = np.sign(zc)
            if gi > gs and (sgn_in * sgn_z < 0):
                return "input_carried"
            if np.isfinite(ti) and np.isfinite(ts) and (ti * ts < 0) and gs >= gi:
                return "sign_reversed"
            if gs >= gi:
                return "selected_amplified"
            return "other"

        def _dir_matches(old_l, lib_l):
            return ((old_l == "input_carried" and lib_l == "input")
                    or (old_l == "selected_amplified" and lib_l == "selected")
                    or (old_l == "sign_reversed" and lib_l == "reversed"))

        for idx in in_idx:
            if ann_con["unid"][idx]:
                n_untest += 1
            elif not con_sig[idx]:
                n_removed += 1
            else:
                ti = ann_con["theta_input"][idx]
                ts = ann_con["theta_selected"][idx]
                gi = ann_con["g2_input"][idx]
                gs = ann_con["g2_selected"][idx]
                zc = ann_con["z"][idx]
                old_l = _old_dir(idx)
                lib_l = str(ann_con["carried_by"][idx])
                in_lib_cb[lib_l] = in_lib_cb.get(lib_l, 0) + 1
                kp = f"{old_l}->{lib_l}"
                in_disagree_mat[kp] = in_disagree_mat.get(kp, 0) + 1
                if not _dir_matches(old_l, lib_l):
                    in_disagree_cnt += 1
                    if len(in_disagree_exs) < 5:
                        in_disagree_exs.append(dict(
                            combo=_combo_from_cols(ds_con, cols_con[idx]),
                            old_label=old_l, carried_by=lib_l,
                            g2_input=float(gi), g2_selected=float(gs),
                            theta_input=gb1._fl(ti), theta_selected=gb1._fl(ts),
                            z_contrast=gb1._fl(zc),
                        ))
                if old_l == "input_carried":
                    n_input_carried += 1
                    if not sel_sig[idx]:
                        n_input_carried_only += 1
                    if len(input_carried_examples) < 5:
                        input_carried_examples.append(dict(
                            combo=_combo_from_cols(ds_con, cols_con[idx]),
                            carried_by=lib_l,
                            g2_input=float(gi),
                            g2_selected=float(gs),
                            theta_input=gb1._fl(ti),
                            theta_selected=gb1._fl(ts),
                            z_contrast=gb1._fl(zc),
                            g2_contrast=float(ann_con["g2"][idx]),
                        ))
                elif old_l == "sign_reversed":
                    n_sign_reversed += 1
                elif old_l == "selected_amplified":
                    n_selected_amplified += 1
                else:
                    n_other += 1

        frac_input_carried = (n_input_carried / n_in) if n_in > 0 else 0.0
        frac_removed = ((n_removed + n_untest) / n_in) if n_in > 0 else 1.0
        passed = (n_input_carried == 0) if n_in <= 5 else (frac_input_carried <= 0.10)

        # Library carried_by breakdown & disagreements across ALL contrast Bonferroni hits
        con_idx_all = np.flatnonzero(con_sig)
        con_lib_cb = {"selected": 0, "input": 0, "reversed": 0, "neither": 0}
        con_disagree_mat = {}
        con_disagree_exs = []
        con_disagree_cnt = 0
        for idx in con_idx_all:
            lib_l = str(ann_con["carried_by"][idx])
            con_lib_cb[lib_l] = con_lib_cb.get(lib_l, 0) + 1
            old_l = _old_dir(idx)
            kp = f"{old_l}->{lib_l}"
            con_disagree_mat[kp] = con_disagree_mat.get(kp, 0) + 1
            if not _dir_matches(old_l, lib_l):
                con_disagree_cnt += 1
                if len(con_disagree_exs) < 5:
                    con_disagree_exs.append(dict(
                        combo=_combo_from_cols(ds_con, cols_con[idx]),
                        old_label=old_l, carried_by=lib_l,
                        g2_input=float(ann_con["g2_input"][idx]),
                        g2_selected=float(ann_con["g2_selected"][idx]),
                        theta_input=gb1._fl(ann_con["theta_input"][idx]),
                        theta_selected=gb1._fl(ann_con["theta_selected"][idx]),
                        z_contrast=gb1._fl(ann_con["z"][idx]),
                    ))

        # Selected-alone survival & contrast hit decomposition (A.3)
        sel_survive = int((sel_sig & con_sig).sum())
        # Same sign: sign(z_selected) == sign(z_contrast) (since reference='input', theta_sel - theta_in has sign of theta_sel when theta_in ~ 0)
        sel_survive_same_sign = int((sel_sig & con_sig & (np.sign(ann_sel["z"]) == np.sign(ann_con["z"]))).sum())
        sel_untest = int((sel_sig & ann_con["unid"]).sum())
        sel_lost = int((sel_sig & (~con_sig) & (~ann_con["unid"])).sum())

        con_in_sel_only = int((con_sig & sel_sig & (~in_sig)).sum())
        con_in_in_only = int((con_sig & in_sig & (~sel_sig)).sum())
        con_in_both = int((con_sig & sel_sig & in_sig).sum())
        con_in_neither = int((con_sig & (~sel_sig) & (~in_sig)).sum())

        neither_examples = []
        if con_in_neither > 0:
            n_idx = np.flatnonzero(con_sig & (~sel_sig) & (~in_sig))
            order = n_idx[np.argsort(-ann_con["g2"][n_idx], kind="stable")]
            for idx in order[:5]:
                neither_examples.append(dict(
                    combo=_combo_from_cols(ds_con, cols_con[idx]),
                    carried_by=str(ann_con["carried_by"][idx]),
                    g2_contrast=float(ann_con["g2"][idx]),
                    z_contrast=gb1._fl(ann_con["z"][idx]),
                    g2_input=float(ann_con["g2_input"][idx]),
                    g2_selected=float(ann_con["g2_selected"][idx]),
                    theta_input=gb1._fl(ann_con["theta_input"][idx]),
                    theta_selected=gb1._fl(ann_con["theta_selected"][idx]),
                    log10_p_exact_bonf=float(ann_con["lpe_bonf"][idx]),
                    log10_p_bonf=float(ann_con["lp_bonf"][idx]),
                ))

        return dict(
            p_type=p_mode,
            n_input_bonf=n_in,
            n_untestable_in_contrast=n_untest,
            n_not_contrast_hit=n_removed,
            n_contrast_input_carried=n_input_carried,
            n_contrast_input_carried_only=n_input_carried_only,
            n_contrast_selected_amplified=n_selected_amplified,
            n_contrast_sign_reversed=n_sign_reversed,
            n_contrast_other=n_other,
            frac_input_carried=frac_input_carried,
            frac_removed_or_untestable=frac_removed,
            gate1_pass=bool(passed),
            input_carried_examples=input_carried_examples,
            n_input_lib_cb_input=in_lib_cb["input"],
            n_input_lib_cb_selected=in_lib_cb["selected"],
            n_input_lib_cb_reversed=in_lib_cb["reversed"],
            n_input_lib_cb_neither=in_lib_cb["neither"],
            frac_input_lib_cb_input=(in_lib_cb["input"] / n_in) if n_in > 0 else 0.0,
            input_disagree_count=in_disagree_cnt,
            input_disagree_matrix=dict(sorted(in_disagree_mat.items())),
            input_disagree_examples=in_disagree_exs,
            n_selected_bonf=n_sel,
            n_selected_survive_contrast=sel_survive,
            frac_selected_survive=(sel_survive / n_sel) if n_sel else None,
            n_selected_survive_same_sign=sel_survive_same_sign,
            n_selected_untestable_in_contrast=sel_untest,
            n_selected_lost_shared_or_power=sel_lost,
            n_contrast_bonf=n_con,
            n_contrast_in_selected_only=con_in_sel_only,
            n_contrast_in_input_only=con_in_in_only,
            n_contrast_in_both=con_in_both,
            n_contrast_in_neither_alone=con_in_neither,
            n_con_cb_selected=con_lib_cb["selected"],
            n_con_cb_input=con_lib_cb["input"],
            n_con_cb_reversed=con_lib_cb["reversed"],
            n_con_cb_neither=con_lib_cb["neither"],
            con_disagree_count=con_disagree_cnt,
            con_disagree_matrix=dict(sorted(con_disagree_mat.items())),
            con_disagree_examples=con_disagree_exs,
            neither_alone_examples=neither_examples,
        )

    return dict(
        encoding=encoding,
        k=int(k),
        exact=_summarize_mode("exact"),
        asym=_summarize_mode("asym"),
    ), ann_con


def compare_to_gb1_controls(D, models, ann_con_by_k, m_draw_ref, threads, seed_ref, gb1_json_data):
    """A.4: Agreement of onehot contrast with fitness-weighted and additive/global-epistasis controls."""
    # Reconstruct gb1.py's exact resample draws (gb1.py uses rng = default_rng(seed + 101) in exact order)
    rng_res = np.random.default_rng(seed_ref + 101)
    _ = gb1.resample_indices(D["ci"], m_draw_ref, rng_res)
    _ = gb1.resample_indices(D["cs"], m_draw_ref, rng_res)
    idx_ci_ge = gb1.resample_indices(D["ci"] * np.maximum(models["yhat_ge"], 0.0), m_draw_ref, rng_res)
    idx_fit = gb1.resample_indices(D["fit"], m_draw_ref, rng_res)
    idx_ge_fit = gb1.resample_indices(np.maximum(models["yhat_ge"], 0.0), m_draw_ref, rng_res)
    idx_add_exp = gb1.resample_indices(np.exp(models["phi_add"] * math.log(10.0)), m_draw_ref, rng_res)

    ref_arms = [
        ("resample_fitness_weighted", idx_fit),
        ("resample_count_input_x_global_epistasis", idx_ci_ge),
        ("resample_global_epistasis_weighted", idx_ge_fit),
        ("resample_additive_exp_weighted", idx_add_exp),
    ]

    # Stored counts from gb1.json for verification / reporting
    gb1_json_map = {}
    if gb1_json_data:
        for r in gb1_json_data.get("records", []):
            if r.get("reduction") == "onehot":
                gb1_json_map[(r["subset"], int(r["k"]))] = r

    out = []
    for ref_name, idx in ref_arms:
        X_ref = D["X_code"][idx]
        ds_ref = hgsse.Dataset.from_numpy(
            X_ref, alphabet="protein", reduction="onehot", min_maf=0.0, compact=False
        )
        for k in (2, 3, 4):
            ann_con = ann_con_by_k[k]
            cols = ann_con["cols"]
            ann_ref = annotate_full_plain(ds_ref, cols, k, threads)

            both_id = (~ann_con["unid"]) & (~ann_ref["unid"])
            rho_g2 = rho_z = None
            if both_id.sum() >= 3:
                rho_g2 = gb1._fl(stats.spearmanr(ann_con["g2"][both_id], ann_ref["g2"][both_id]).statistic)
                # Exclude +/-inf in z_contrast when computing rank correlation (finite or clamped)
                zc = ann_con["z"][both_id]
                zr = ann_ref["z"][both_id]
                rho_z = gb1._fl(stats.spearmanr(zc, zr).statistic)

            con_ex = (~ann_con["unid"]) & (ann_con["lpe_bonf"] <= LOG05)
            ref_ex = (~ann_ref["unid"]) & (ann_ref["lpe_bonf"] <= LOG05)
            con_as = (~ann_con["unid"]) & (ann_con["lp_bonf"] <= LOG05)
            ref_as = (~ann_ref["unid"]) & (ann_ref["lp_bonf"] <= LOG05)

            ov_ex = int((con_ex & ref_ex).sum())
            ov_ex_ss = int((con_ex & ref_ex & (np.sign(ann_con["z"]) == np.sign(ann_ref["z"]))).sum())
            ov_as = int((con_as & ref_as).sum())
            ov_as_ss = int((con_as & ref_as & (np.sign(ann_con["z"]) == np.sign(ann_ref["z"]))).sum())
            u_ex = int((con_ex | ref_ex).sum())

            top20_c = set(np.argsort(-ann_con["g2"], kind="stable")[:20].tolist())
            top20_r = set(np.argsort(-ann_ref["g2"], kind="stable")[:20].tolist())

            stored = gb1_json_map.get((ref_name, k), {})
            out.append(dict(
                reference_arm=ref_name,
                m_draw_ref=int(m_draw_ref),
                k=int(k),
                n_shared_ident=int(both_id.sum()),
                spearman_g2=rho_g2,
                spearman_z=rho_z,
                n_bonf_contrast_exact=int(con_ex.sum()),
                n_bonf_ref_exact=int(ref_ex.sum()),
                n_overlap_exact=ov_ex,
                n_overlap_exact_same_sign=ov_ex_ss,
                frac_contrast_in_ref_exact=(ov_ex / int(con_ex.sum())) if con_ex.any() else None,
                frac_ref_in_contrast_exact=(ov_ex / int(ref_ex.sum())) if ref_ex.any() else None,
                jaccard_exact=(ov_ex / u_ex) if u_ex else None,
                n_bonf_contrast_asym=int(con_as.sum()),
                n_bonf_ref_asym=int(ref_as.sum()),
                n_overlap_asym=ov_as,
                n_overlap_asym_same_sign=ov_as_ss,
                top20_overlap=int(len(top20_c & top20_r)),
                gb1_json_m=stored.get("M"),
                gb1_json_n_bonf_asym=stored.get("n_bonferroni_asym"),
                gb1_json_n_bonf_exact=stored.get("n_bonferroni_exact"),
            ))
    return out


def resampling_noise_study(D, row_counts, n_seeds, threads, base_seed, warn_sink):
    """A.5: Repeat resampling over n_seeds at two row counts (onehot, k=2,3,4)."""
    results_by_cell = []
    dup_summaries = []

    for m_draw in row_counts:
        per_seed_data = {k: [] for k in (2, 3, 4)}
        union_top_cols = {k: set() for k in (2, 3, 4)}
        datasets_seed = []

        for r in range(n_seeds):
            s_seed = base_seed + 1000 + r
            rng = np.random.default_rng(s_seed)
            i_in = gb1.resample_indices(D["ci"], m_draw, rng)
            i_sel = gb1.resample_indices(D["cs"], m_draw, rng)
            X_pair = np.vstack([D["X_code"][i_in], D["X_code"][i_sel]])
            labels = np.repeat(["input", "selected"], m_draw)
            ds = make_dataset(X_pair, "onehot", warn_sink, f"noise_m{m_draw}_s{r}")

            if r == 0:
                ds_i = make_dataset(D["X_code"][i_in], "onehot", warn_sink, f"noise_dup_in_m{m_draw}")
                ds_s = make_dataset(D["X_code"][i_sel], "onehot", warn_sink, f"noise_dup_sel_m{m_draw}")
                dup_summaries.append(dict(
                    m_draw_per_group=int(m_draw),
                    input=ds_i.duplicate_report().to_dict(),
                    selected=ds_s.duplicate_report().to_dict(),
                    combined=ds.duplicate_report().to_dict(),
                ))

            datasets_seed.append((ds, labels))
            for k in (2, 3, 4):
                topo = hgsse.Topology.window(k, ds.L - 1)
                res = hgsse.scan(
                    ds, topo, metric="g2", top_k=2500, histogram=True,
                    exact_p=False, contrast=labels, reference="input",
                    n_threads=threads, device="cpu",
                )
                hits = res.hits
                cols_h = np.asarray(hits.columns, np.int64)
                sa = np.asarray(hits["log10_p_bonf"]) <= LOG05 if len(hits) else np.zeros(0, bool)
                bonf_asym = {tuple(int(x) for x in cols_h[i]) for i in np.flatnonzero(sa)}
                # Exact p only on asymptotic Bonferroni hits (exact p >= asym p; check margin +0.5)
                near = np.asarray(hits["log10_p_bonf"]) <= (LOG05 + 0.5) if len(hits) else np.zeros(0, bool)
                bonf_exact = set()
                if near.any():
                    cs_s = res.extra["sample_strata"]
                    cols_near = np.ascontiguousarray(cols_h[near])
                    an_ex = cs_s.annotate(cols_near, exact=True, n_threads=threads)
                    lpe_b = np.asarray(an_ex["log10_p_exact"], float) + math.log10(max(int(res.n_evaluated), 1))
                    for idx_n in np.flatnonzero(lpe_b <= LOG05):
                        bonf_exact.add(tuple(int(x) for x in cols_near[idx_n]))
                top50 = [tuple(int(x) for x in cols_h[i]) for i in range(min(50, len(hits)))]
                union_top_cols[k].update(top50)
                union_top_cols[k].update(bonf_exact)
                per_seed_data[k].append(dict(
                    seed=int(s_seed),
                    n_testable=int(res.n_testable),
                    lambda_q95=gb1._fl(res.lambda_q95),
                    bonf_asym=bonf_asym,
                    bonf_exact=bonf_exact,
                ))

        # Now annotate the union of top/Bonferroni tuples across ALL seeds for z_contrast stability
        for k in (2, 3, 4):
            cand_list = sorted(union_top_cols[k])
            z_mat = np.full((n_seeds, len(cand_list)), np.nan, dtype=np.float64)
            g2_mat = np.full((n_seeds, len(cand_list)), np.nan, dtype=np.float64)
            unid_mat = np.ones((n_seeds, len(cand_list)), dtype=bool)

            if cand_list:
                cols_arr = np.ascontiguousarray(np.array(cand_list, dtype=np.int64))
                for r, (ds, labels) in enumerate(datasets_seed):
                    cs = hcon.build_contrast(labels, ds.bits, reference="input", n_threads=threads)
                    an = cs.annotate(cols_arr, exact=False, n_threads=threads)
                    df = np.asarray(an["df"], np.int64)
                    z_mat[r] = np.asarray(an["z_contrast"], dtype=np.float64)
                    g2_mat[r] = np.asarray(an["g2_contrast"], dtype=np.float64)
                    unid_mat[r] = (df == 0)

            # Pairwise Jaccard across all seed pairs
            jacc_ex, jacc_as = [], []
            for a, b in itertools.combinations(range(n_seeds), 2):
                s1e, s2e = per_seed_data[k][a]["bonf_exact"], per_seed_data[k][b]["bonf_exact"]
                ue = len(s1e | s2e)
                jacc_ex.append(len(s1e & s2e) / ue if ue else 1.0)
                s1a, s2a = per_seed_data[k][a]["bonf_asym"], per_seed_data[k][b]["bonf_asym"]
                ua = len(s1a | s2a)
                jacc_as.append(len(s1a & s2a) / ua if ua else 1.0)

            counts_ex = [len(d["bonf_exact"]) for d in per_seed_data[k]]
            counts_as = [len(d["bonf_asym"]) for d in per_seed_data[k]]
            s0_ex = per_seed_data[k][0]["bonf_exact"]
            if s0_ex:
                in_all = sum(1 for c in s0_ex if all(c in per_seed_data[k][r]["bonf_exact"] for r in range(n_seeds)))
                in_80 = sum(1 for c in s0_ex if sum(c in per_seed_data[k][r]["bonf_exact"] for r in range(n_seeds)) >= 0.8 * n_seeds)
                frac_s0_all = in_all / len(s0_ex)
                frac_s0_80 = in_80 / len(s0_ex)
            else:
                frac_s0_all = frac_s0_80 = None

            # Per-hit z_contrast SD across seeds (for top-20 hits by mean |z| with >= 50% finite seeds)
            hit_stats = []
            for j, ct in enumerate(cand_list):
                valid_r = (~unid_mat[:, j]) & np.isfinite(z_mat[:, j])
                n_fin = int(valid_r.sum())
                if n_fin < max(2, n_seeds // 2):
                    continue
                vals = z_mat[valid_r, j]
                mz = float(np.mean(vals))
                sdz = float(np.std(vals, ddof=1))
                rel = float(sdz / abs(mz)) if abs(mz) > 1e-12 else None
                sc = bool(np.all(vals > 0) or np.all(vals < 0))
                n_bonf_seeds = sum(1 for r in range(n_seeds) if ct in per_seed_data[k][r]["bonf_exact"])
                hit_stats.append(dict(
                    combo=_combo_from_cols(datasets_seed[0][0], ct),
                    n_finite_seeds=n_fin,
                    n_exact_bonf_seeds=int(n_bonf_seeds),
                    mean_z=mz,
                    sd_z=sdz,
                    rel_sd=rel,
                    sign_consistent=sc,
                    mean_g2=float(np.mean(g2_mat[valid_r, j])),
                ))
            hit_stats.sort(key=lambda x: (-abs(x["mean_z"]), x["combo"]))
            top20 = hit_stats[:20]
            top20_sd = [h["sd_z"] for h in top20]
            top20_rel = [h["rel_sd"] for h in top20 if h["rel_sd"] is not None]
            top20_absz = [abs(h["mean_z"]) for h in top20]

            results_by_cell.append(dict(
                m_draw_per_group=int(m_draw),
                k=int(k),
                n_seeds=int(n_seeds),
                mean_n_testable=float(np.mean([d["n_testable"] for d in per_seed_data[k]])),
                mean_lambda_q95=float(np.mean([d["lambda_q95"] for d in per_seed_data[k] if d["lambda_q95"] is not None])),
                exact_bonf_count_mean=float(np.mean(counts_ex)),
                exact_bonf_count_min=int(min(counts_ex)),
                exact_bonf_count_max=int(max(counts_ex)),
                asym_bonf_count_mean=float(np.mean(counts_as)),
                jaccard_exact_mean=float(np.mean(jacc_ex)),
                jaccard_exact_sd=float(np.std(jacc_ex, ddof=1)) if len(jacc_ex) > 1 else 0.0,
                jaccard_exact_min=float(min(jacc_ex)),
                jaccard_exact_max=float(max(jacc_ex)),
                jaccard_asym_mean=float(np.mean(jacc_as)),
                frac_seed0_exact_in_all=frac_s0_all,
                frac_seed0_exact_in_80pct=frac_s0_80,
                n_top_hits_tracked=len(top20),
                top20_mean_abs_z=float(np.mean(top20_absz)) if top20_absz else None,
                top20_sd_z_median=float(np.median(top20_sd)) if top20_sd else None,
                top20_sd_z_max=float(np.max(top20_sd)) if top20_sd else None,
                top20_rel_sd_median=float(np.median(top20_rel)) if top20_rel else None,
                top20_rel_sd_max=float(np.max(top20_rel)) if top20_rel else None,
                top10_hits=hit_stats[:10],
            ))
    return dict(cells=results_by_cell, duplicate_reports=dup_summaries)


def resample_averaging_study(D, row_counts, R_values, n_reps, threads, base_seed, warn_sink, log):
    """C.2: Combine contrast statistics across R independent resamples (mean_z and median exact log10 p)."""
    max_R = max(R_values)
    n_total = n_reps * max_R
    ks = (2, 3, 4)

    # Global 4-site x 20-AA onehot candidate space (columns 0..79)
    L_full, c_full = D["X_code"].shape[1], 20
    cols_global = {}
    combos_global = {}
    aa_list = list(gb1.AA20)
    for k in ks:
        topo_g = hgsse.Topology.window(k, L_full - 1)
        _, _, cols_k = topo_g.enumerate(L_full, c_full)
        cols_global[k] = np.ascontiguousarray(cols_k, dtype=np.int64)
        combos_global[k] = [
            "+".join(gb1.format_channel_label(int(col) // c_full, aa_list[int(col) % c_full]) for col in row)
            for row in cols_k
        ]

    cells = []
    effect_readings = []

    for m_idx, m_draw in enumerate(row_counts):
        n_cand_k = {k: cols_global[k].shape[0] for k in ks}
        z_mat = {k: np.zeros((n_total, n_cand_k[k]), dtype=np.float64) for k in ks}
        lpe_mat = {k: np.zeros((n_total, n_cand_k[k]), dtype=np.float64) for k in ks}
        tdiff_mat = {k: np.full((n_total, n_cand_k[k]), np.nan, dtype=np.float64) for k in ks}
        test_mat = {k: np.zeros((n_total, n_cand_k[k]), dtype=bool) for k in ks}

        build_times = []
        k_times = {k: [] for k in ks}

        for r in range(n_total):
            t_b0 = time.time()
            s_seed = base_seed + 50000 + m_idx * 1000 + r
            rng = np.random.default_rng(s_seed)
            i_in = gb1.resample_indices(D["ci"], m_draw, rng)
            i_sel = gb1.resample_indices(D["cs"], m_draw, rng)
            X_pair = np.vstack([D["X_code"][i_in], D["X_code"][i_sel]])
            labels = np.repeat(["input", "selected"], m_draw)
            ds = make_dataset(X_pair, "onehot", warn_sink, f"avg_m{m_draw}_r{r}")
            cs = hcon.build_contrast(labels, ds.bits, reference="input", n_threads=threads)
            build_times.append(time.time() - t_b0)

            col_valid = np.asarray(ds.col_valid, bool)
            # Map ds columns back to global (4, 20) indices (in case a rare AA is absent at small M)
            ds_to_glob = np.array([
                int(col // ds.c) * c_full + aa_list.index(ds.channel_labels[int(col) % ds.c])
                for col in range(ds.L * ds.c)
            ], dtype=np.int64)
            glob_to_ds = {int(g): int(d_i) for d_i, g in enumerate(ds_to_glob)}

            for k in ks:
                t_k0 = time.time()
                cg = cols_global[k]
                if len(glob_to_ds) == L_full * c_full and np.array_equal(ds_to_glob, np.arange(L_full * c_full)):
                    vm = col_valid[cg].all(axis=1)
                    cols_pass = np.ascontiguousarray(cg[vm])
                    idx_pass = np.flatnonzero(vm)
                else:
                    mapped = np.full_like(cg, -1)
                    for r_i in range(cg.shape[0]):
                        for c_j in range(k):
                            mapped[r_i, c_j] = glob_to_ds.get(int(cg[r_i, c_j]), -1)
                    in_ds = (mapped >= 0).all(axis=1)
                    vm = np.zeros(cg.shape[0], dtype=bool)
                    if in_ds.any():
                        vm[in_ds] = col_valid[mapped[in_ds]].all(axis=1)
                    cols_pass = np.ascontiguousarray(mapped[vm])
                    idx_pass = np.flatnonzero(vm)

                if cols_pass.shape[0] > 0:
                    an = cs.annotate(cols_pass, exact=False, n_threads=threads)
                    df = np.asarray(an["df"], np.int64)
                    ok = df > 0
                    idx_ok = idx_pass[ok]
                    test_mat[k][r, idx_ok] = True
                    zc_ok = np.asarray(an["z_contrast"], float)[ok]
                    lp_ok = np.asarray(an["log10_p_contrast"], float)[ok]
                    td_ok = np.asarray(an["theta_diff"], float)[ok]
                    z_mat[k][r, idx_ok] = zc_ok
                    lpe_mat[k][r, idx_ok] = lp_ok
                    tdiff_mat[k][r, idx_ok] = td_ok

                    # Exact p on all candidates within +4.0 log10 units of Bonferroni threshold
                    n_eval_r = max(int(cols_pass.shape[0]), 1)
                    near_ok = lp_ok + math.log10(n_eval_r) <= (LOG05 + 4.0)
                    if near_ok.any():
                        cols_near = np.ascontiguousarray(cols_pass[ok][near_ok])
                        an_ex = cs.annotate(cols_near, exact=True, n_threads=threads)
                        lpe_mat[k][r, idx_ok[near_ok]] = np.asarray(an_ex["log10_p_exact"], float)
                k_times[k].append(time.time() - t_k0)

        mean_build_sec = float(np.mean(build_times))

        for k in ks:
            n_eval_g = n_cand_k[k]
            log_n = math.log10(max(n_eval_g, 1))
            z_thr = float(stats.norm.isf(0.05 / (2.0 * max(n_eval_g, 1))))
            mean_k_sec = float(np.mean(k_times[k]))
            mean_1_sec = mean_build_sec + mean_k_sec

            # Fixed top-20 reference set across all n_total resamples (testable in >= 50% of resamples)
            test_frac = np.mean(test_mat[k], axis=0)
            fin_z = np.isfinite(z_mat[k])
            mean_z_all = np.mean(np.where(fin_z, z_mat[k], 0.0), axis=0)
            elig_top = np.flatnonzero(test_frac >= 0.5)
            top20_idx = elig_top[np.argsort(-np.abs(mean_z_all[elig_top]), kind="stable")[:20]]

            # Single-resample exact-Bonferroni call fraction across all n_total resamples
            r1_ex_sig = test_mat[k] & (lpe_mat[k] + log_n <= LOG05)
            frac_r1_ex = np.mean(r1_ex_sig, axis=0)

            # Evaluate R in {1, 2, 5, 10} across n_reps disjoint blocks
            r10_hit_sets = None
            for R in R_values:
                hits_mz = []
                hits_mlpe = []
                z_rep_top = np.zeros((n_reps, len(top20_idx)), dtype=np.float64)
                for b in range(n_reps):
                    sl = slice(b * max_R, b * max_R + R)
                    any_t = np.any(test_mat[k][sl], axis=0)
                    z_comb = np.mean(z_mat[k][sl], axis=0)
                    lpe_med = np.median(lpe_mat[k][sl], axis=0)
                    sig_mz = any_t & (np.abs(z_comb) >= z_thr)
                    sig_mlpe = any_t & (lpe_med + log_n <= LOG05)
                    hits_mz.append(set(np.flatnonzero(sig_mz).tolist()))
                    hits_mlpe.append(set(np.flatnonzero(sig_mlpe).tolist()))
                    if len(top20_idx):
                        z_rep_top[b] = z_comb[top20_idx]
                if R == max_R:
                    r10_hit_sets = hits_mlpe

                def _set_stats(sets_list):
                    cnts = [len(st) for st in sets_list]
                    jaccs = []
                    for a, b in itertools.combinations(range(len(sets_list)), 2):
                        u = len(sets_list[a] | sets_list[b])
                        jaccs.append(len(sets_list[a] & sets_list[b]) / u if u else 1.0)
                    jm = float(np.mean(jaccs)) if jaccs else None
                    n_m = float(np.mean(cnts))
                    return dict(
                        n_hits_mean=n_m,
                        n_hits_min=int(min(cnts)),
                        n_hits_max=int(max(cnts)),
                        jaccard_mean=jm,
                        jaccard_sd=float(np.std(jaccs, ddof=1)) if len(jaccs) > 1 else 0.0,
                        jaccard_min=float(min(jaccs)) if jaccs else None,
                        jaccard_max=float(max(jaccs)) if jaccs else None,
                        stable=(bool(jm >= STABILITY_JACCARD_THRESHOLD) if (n_m > 0 and jm is not None) else None),
                    )

                mz_st = _set_stats(hits_mz)
                mlpe_st = _set_stats(hits_mlpe)

                if len(top20_idx):
                    abs_m = np.abs(np.mean(z_rep_top, axis=0))
                    sd_z = np.std(z_rep_top, axis=0, ddof=1)
                    rel_sd = [float(sd_z[i] / abs_m[i]) for i in range(len(top20_idx)) if abs_m[i] > 1e-12]
                    top20_mean_absz = float(np.mean(abs_m))
                    top20_sd_med = float(np.median(sd_z))
                    top20_sd_max = float(np.max(sd_z))
                    top20_rel_med = float(np.median(rel_sd)) if rel_sd else None
                    top20_rel_max = float(np.max(rel_sd)) if rel_sd else None
                else:
                    top20_mean_absz = top20_sd_med = top20_sd_max = top20_rel_med = top20_rel_max = None

                cells.append(dict(
                    m_draw_per_group=int(m_draw),
                    k=int(k),
                    R=int(R),
                    n_reps=int(n_reps),
                    n_evaluated=int(n_eval_g),
                    z_bonf_threshold=z_thr,
                    mean_z=mz_st,
                    median_exact_log10_p=mlpe_st,
                    n_top_hits_tracked=int(len(top20_idx)),
                    top20_mean_abs_z=top20_mean_absz,
                    top20_sd_z_median=top20_sd_med,
                    top20_sd_z_max=top20_sd_max,
                    top20_rel_sd_median=top20_rel_med,
                    top20_rel_sd_max=top20_rel_max,
                    mean_resample_build_seconds=round(mean_build_sec, 4),
                    mean_resample_k_seconds=round(mean_k_sec, 4),
                    mean_resample_total_seconds=round(mean_1_sec, 4),
                    est_R_total_seconds=round(R * mean_1_sec, 3),
                ))

            # Effect-size (theta_diff) readings for top & borderline hits
            r10_union = sorted(set().union(*r10_hit_sets)) if r10_hit_sets else []
            frac_r10_ex = np.array([
                sum(1 for hs_ in r10_hit_sets if j in hs_) / n_reps
                for j in range(n_eval_g)
            ], dtype=np.float64)

            def _tuple_reading(j):
                tm = test_mat[k][:, j]
                zv = z_mat[k][tm, j]
                lpev = lpe_mat[k][tm, j]
                td = tdiff_mat[k][:, j]
                td_t = td[tm]
                fin_td = td_t[np.isfinite(td_t)]
                n_pos_inf = int(np.sum(np.isposinf(td_t)))
                n_neg_inf = int(np.sum(np.isneginf(td_t)))
                # R=1 and R=max_R SD across n_reps blocks
                zr1 = np.array([z_mat[k][b * max_R, j] for b in range(n_reps)], float)
                zr10 = np.array([np.mean(z_mat[k][b * max_R : b * max_R + max_R, j]) for b in range(n_reps)], float)
                return dict(
                    combo=combos_global[k][j],
                    n_testable_resamples=int(tm.sum()),
                    mean_z=float(np.mean(zv)) if zv.size else None,
                    sd_z_R1=float(np.std(zr1, ddof=1)) if n_reps > 1 else 0.0,
                    sd_z_R10=float(np.std(zr10, ddof=1)) if n_reps > 1 else 0.0,
                    median_lpe_bonf_all=float(np.median(lpe_mat[k][:, j]) + log_n),
                    median_abs_theta_diff_finite=float(np.median(np.abs(fin_td))) if fin_td.size else None,
                    median_theta_diff_finite=float(np.median(fin_td)) if fin_td.size else None,
                    mean_theta_diff_finite=float(np.mean(fin_td)) if fin_td.size else None,
                    sd_theta_diff_finite=float(np.std(fin_td, ddof=1)) if fin_td.size > 1 else None,
                    n_finite_theta_diff=int(fin_td.size),
                    n_pos_inf_theta_diff=n_pos_inf,
                    n_neg_inf_theta_diff=n_neg_inf,
                    frac_separated=float((n_pos_inf + n_neg_inf) / max(int(tm.sum()), 1)),
                    frac_r1_exact_bonf=float(frac_r1_ex[j]),
                    frac_r10_exact_bonf=float(frac_r10_ex[j]),
                )

            def _group_td_summary(indices):
                if not indices:
                    return dict(n_tuples=0, median_abs_theta_diff=None, q25_abs_theta_diff=None,
                                q75_abs_theta_diff=None, min_abs_theta_diff=None, max_abs_theta_diff=None,
                                n_all_separated=0, frac_separated_mean=None)
                meds = []
                sep_fracs = []
                n_all_sep = 0
                for j in indices:
                    rd = _tuple_reading(j)
                    sep_fracs.append(rd["frac_separated"])
                    if rd["median_abs_theta_diff_finite"] is not None:
                        meds.append(rd["median_abs_theta_diff_finite"])
                    else:
                        n_all_sep += 1
                return dict(
                    n_tuples=len(indices),
                    median_abs_theta_diff=float(np.median(meds)) if meds else None,
                    q25_abs_theta_diff=float(np.quantile(meds, 0.25)) if meds else None,
                    q75_abs_theta_diff=float(np.quantile(meds, 0.75)) if meds else None,
                    min_abs_theta_diff=float(np.min(meds)) if meds else None,
                    max_abs_theta_diff=float(np.max(meds)) if meds else None,
                    n_all_separated=int(n_all_sep),
                    frac_separated_mean=float(np.mean(sep_fracs)) if sep_fracs else None,
                )

            top_idx_sorted = elig_top[np.argsort(-np.abs(mean_z_all[elig_top]), kind="stable")[:5]].tolist()
            bord_cand = np.flatnonzero((frac_r1_ex >= 0.20) & (frac_r1_ex <= 0.80))
            if bord_cand.size:
                bord_sorted = bord_cand[np.argsort(-np.abs(mean_z_all[bord_cand]), kind="stable")[:8]].tolist()
            else:
                # Fallback: top candidates near threshold if none in [0.2, 0.8]
                near_any = np.flatnonzero(frac_r1_ex > 0)
                bord_sorted = near_any[np.argsort(np.abs(frac_r1_ex[near_any] - 0.5), kind="stable")[:5]].tolist()

            consistent_idx = np.flatnonzero(frac_r1_ex >= 0.80).tolist()
            effect_readings.append(dict(
                m_draw_per_group=int(m_draw),
                k=int(k),
                top_hits=[_tuple_reading(j) for j in top_idx_sorted],
                borderline_hits=[_tuple_reading(j) for j in bord_sorted],
                consistent_hits_theta_diff_summary=_group_td_summary(consistent_idx),
                borderline_hits_theta_diff_summary=_group_td_summary(bord_cand.tolist()),
                r10_union_hits_theta_diff_summary=_group_td_summary(r10_union),
            ))

        log(f"  avg M={m_draw:,}: completed {n_total} resamples (build={mean_build_sec:.3f}s/resample)")

    return dict(
        stability_jaccard_threshold=STABILITY_JACCARD_THRESHOLD,
        R_values=list(R_values),
        n_reps=int(n_reps),
        n_total_resamples_per_M=int(n_total),
        combiner_a_definition=(
            "mean_z: unweighted mean of signed z_contrast across R independent resamples per "
            "repetition (untestable resamples contribute 0; NO sqrt(R) scaling), called significant "
            "iff testable in >= 1 resample and |mean_z| >= norm.isf(0.05 / (2 * n_evaluated))."
        ),
        combiner_b_definition=(
            "median_exact_log10_p: median of per-resample two-group exact conditional log10 p "
            "across R independent resamples per repetition (untestable resamples contribute 0.0), "
            "called significant iff testable in >= 1 resample and median_log10_p + log10(n_evaluated) <= log10(0.05)."
        ),
        cells=cells,
        effect_size_readings=effect_readings,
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
        raise SystemExit("gb1_contrast.py runs contrast+histogram scans on --device cpu")

    stem = "gb1_contrast.quick" if args.quick else "gb1_contrast"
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

    D = gb1.load_gb1()
    log(f"Loaded GB1: {D['summary']['n_observed']:,} variants")
    models = gb1.fit_additive_and_global_epistasis(D["X_code"], D["fit"])

    gb1_json_data = None
    if os.path.exists(GB1_JSON):
        with open(GB1_JSON) as f:
            gb1_json_data = json.load(f)

    m_draw = 20000 if args.quick else 100000
    rng_main = np.random.default_rng(args.seed + 101)
    idx_in = gb1.resample_indices(D["ci"], m_draw, rng_main)
    idx_sel = gb1.resample_indices(D["cs"], m_draw, rng_main)
    labels = np.repeat(["input", "selected"], m_draw)

    encodings = ("onehot", "major_minor") if args.quick else ("onehot", "major_minor", "physicochemical")
    ks = (2, 3, 4)

    records = []
    gate1_rows = []
    dup_reports = {}
    ann_con_onehot = {}

    for enc in encodings:
        src = D["X_char"] if enc == "physicochemical" else D["X_code"]
        X_in = src[idx_in]
        X_sel = src[idx_sel]
        X_pair = np.vstack([X_in, X_sel])

        ds_in = make_dataset(X_in, enc, warn_sink, f"main_ds_{enc}_input")
        ds_sel = make_dataset(X_sel, enc, warn_sink, f"main_ds_{enc}_selected")
        ds_con = make_dataset(X_pair, enc, warn_sink, f"main_ds_{enc}_contrast")

        if enc == "onehot":
            dup_reports = dict(
                m_draw_per_group=int(m_draw),
                input=ds_in.duplicate_report().to_dict(),
                selected=ds_sel.duplicate_report().to_dict(),
                combined=ds_con.duplicate_report().to_dict(),
            )

        for k in ks:
            r_in, _ = scan_gb1_mode(ds_in, k, "GB1", "input_alone", enc,
                                    threads=args.threads, device=dev_used,
                                    warn_sink=warn_sink, ctx=f"scan_{enc}_k{k}_in")
            r_sel, _ = scan_gb1_mode(ds_sel, k, "GB1", "selected_alone", enc,
                                     threads=args.threads, device=dev_used,
                                     warn_sink=warn_sink, ctx=f"scan_{enc}_k{k}_sel")
            r_con, res_con = scan_gb1_mode(ds_con, k, "GB1", "contrast", enc,
                                           contrast_labels=labels, reference="input",
                                           threads=args.threads, device=dev_used,
                                           warn_sink=warn_sink, ctx=f"scan_{enc}_k{k}_con")
            records.extend([r_in, r_sel, r_con])
            log(f"  {enc} k={k}: in_bonf={r_in['n_bonferroni_exact']}/{r_in['n_bonferroni_asym']} "
                f"sel_bonf={r_sel['n_bonferroni_exact']}/{r_sel['n_bonferroni_asym']} "
                f"con_bonf={r_con['n_bonferroni_exact']}/{r_con['n_bonferroni_asym']} "
                f"(lq95={r_con['lambda_q95']})")

            cs_con = res_con.extra["sample_strata"]
            g1, ann_con = evaluate_gate1_and_overlap(ds_in, ds_sel, ds_con, cs_con, k, enc, args.threads)
            # Sanity check: compute_carried_by matches Hits['carried_by'] on retained hits
            if len(res_con.hits):
                col_to_cb = {
                    tuple(int(x) for x in ann_con["cols"][i]): str(ann_con["carried_by"][i])
                    for i in range(ann_con["cols"].shape[0])
                }
                for hi in range(len(res_con.hits)):
                    ct = tuple(int(x) for x in res_con.hits.columns[hi])
                    assert col_to_cb[ct] == str(res_con.hits["carried_by"][hi]), (
                        f"carried_by mismatch for {enc} k={k} {ct}: "
                        f"{col_to_cb[ct]} vs {res_con.hits['carried_by'][hi]}"
                    )
            gate1_rows.append(g1)
            if enc == "onehot":
                ann_con_onehot[k] = ann_con

    # Gate 1 overall verdict (primary: onehot exact across k = 2, 3, 4)
    onehot_g1 = [g for g in gate1_rows if g["encoding"] == "onehot"]
    gate1_pass = all(g["exact"]["gate1_pass"] for g in onehot_g1)

    # A.4: agreement with gb1.json controls
    m_draw_ref = 20000 if args.quick else 50000
    control_agreement = compare_to_gb1_controls(
        D, models, ann_con_onehot, m_draw_ref, args.threads, 20261217, gb1_json_data
    )

    # A.5: resampling noise across seeds and two row counts
    row_counts = (20000, 50000) if args.quick else (100000, 400000)
    n_seeds = 3 if args.quick else 10
    noise = resampling_noise_study(D, row_counts, n_seeds, args.threads, args.seed, warn_sink)
    for c in noise["cells"]:
        log(f"  noise M={c['m_draw_per_group']:,} k={c['k']}: "
            f"bonf_ex={c['exact_bonf_count_mean']:.1f} jacc={c['jaccard_exact_mean']:.3f} "
            f"top20_sdz_med={c['top20_sd_z_median']} rel_sd_med={c['top20_rel_sd_median']}")

    # C.2: Resample averaging study (R in {1, 2, 5, 10})
    R_values = (1, 2, 5, 10)
    n_avg_reps = 3 if args.quick else 5
    avg_study = resample_averaging_study(D, row_counts, R_values, n_avg_reps, args.threads, args.seed, warn_sink, log)
    for ac in avg_study["cells"]:
        log(f"  avg M={ac['m_draw_per_group']:,} k={ac['k']} R={ac['R']}: "
            f"mean_z hits={ac['mean_z']['n_hits_mean']:.1f} jacc={ac['mean_z']['jaccard_mean']} | "
            f"med_lpe hits={ac['median_exact_log10_p']['n_hits_mean']:.1f} jacc={ac['median_exact_log10_p']['jaccard_mean']} | "
            f"top20_sdz_med={ac['top20_sd_z_median']}")

    # Plain conclusion on resampling noise (A.5 / §19.2), strictly from measured values
    c_lo_k2 = next((c for c in noise["cells"] if c["m_draw_per_group"] == row_counts[0] and c["k"] == 2), None)
    c_lo_k3 = next((c for c in noise["cells"] if c["m_draw_per_group"] == row_counts[0] and c["k"] == 3), None)
    c_hi_k2 = next((c for c in noise["cells"] if c["m_draw_per_group"] == row_counts[-1] and c["k"] == 2), None)
    c_hi_k3 = next((c for c in noise["cells"] if c["m_draw_per_group"] == row_counts[-1] and c["k"] == 3), None)
    c_hi_k4 = next((c for c in noise["cells"] if c["m_draw_per_group"] == row_counts[-1] and c["k"] == 4), None)
    max_med_rel = max(
        x for x in (c_hi_k2["top20_rel_sd_median"], c_hi_k3["top20_rel_sd_median"]) if x is not None
    )
    need_mult = (
        c_hi_k3["jaccard_exact_mean"] < 0.75
        or (c_hi_k4["exact_bonf_count_mean"] > 0 and c_hi_k4["jaccard_exact_mean"] < 0.5)
        or max_med_rel > 0.15
    )
    noise_conclusion = (
        f"Across {n_seeds} seeds, raising M/group from {row_counts[0]:,} to {row_counts[-1]:,} "
        f"changes exact-Bonferroni Jaccard from {gb1._f(c_lo_k2['jaccard_exact_mean'])} to {gb1._f(c_hi_k2['jaccard_exact_mean'])} (k=2) "
        f"and {gb1._f(c_lo_k3['jaccard_exact_mean'])} to {gb1._f(c_hi_k3['jaccard_exact_mean'])} (k=3); "
        f"at M={row_counts[-1]:,}/group, top-20 z_contrast median SD is {gb1._f(c_hi_k2['top20_sd_z_median'])} "
        f"(rel SD {gb1._f(c_hi_k2['top20_rel_sd_median'])}, mean |z| {gb1._f(c_hi_k2['top20_mean_abs_z'])}) at k=2, "
        f"{gb1._f(c_hi_k3['top20_sd_z_median'])} (rel SD {gb1._f(c_hi_k3['top20_rel_sd_median'])}, mean |z| {gb1._f(c_hi_k3['top20_mean_abs_z'])}) at k=3, "
        f"and {gb1._f(c_hi_k4['top20_sd_z_median'])} (rel SD {gb1._f(c_hi_k4['top20_rel_sd_median'])}, mean |z| {gb1._f(c_hi_k4['top20_mean_abs_z'])}; "
        f"exact Bonf mean {gb1._f(c_hi_k4['exact_bonf_count_mean'])}, Jaccard {gb1._f(c_hi_k4['jaccard_exact_mean'])}) at k=4. "
        + (
            "Conclusion (§19.2): while top k=2 hits have small relative SD and high overlap, "
            "borderline k=3–4 hit sets show substantial between-seed turnover (Jaccard < 0.75 at k=3 or < 0.5 at k=4), "
            "so per-row integer multiplicities in the engine would remove this Monte Carlo boundary noise and use the full ~87M/45.5M read counts directly."
            if need_mult else
            "Conclusion (§19.2): resampling noise is small relative to top-hit |z| and Bonferroni hit sets are stable across seeds, so per-row integer multiplicities are not needed here."
        )
    )

    # Plain conclusion on resample averaging (C.3)
    def _avg_row(m, k, r):
        return next(x for x in avg_study["cells"] if x["m_draw_per_group"] == m and x["k"] == k and x["R"] == r)

    avg_parts = []
    for k in (3, 4):
        for m in row_counts:
            r1 = _avg_row(m, k, 1)
            r10 = _avg_row(m, k, 10)
            first_stable_mz = next((r for r in R_values if _avg_row(m, k, r)["mean_z"]["stable"]), None)
            first_stable_ml = next((r for r in R_values if _avg_row(m, k, r)["median_exact_log10_p"]["stable"]), None)
            er = next(x for x in avg_study["effect_size_readings"] if x["m_draw_per_group"] == m and x["k"] == k)
            b_td = er["borderline_hits_theta_diff_summary"]
            c_td = er["consistent_hits_theta_diff_summary"]
            avg_parts.append(
                f"k={k} M={m:,}: median_exact_log10_p Jaccard {gb1._f(r1['median_exact_log10_p']['jaccard_mean'])} (R=1) -> "
                f"{gb1._f(r10['median_exact_log10_p']['jaccard_mean'])} (R=10, hits={gb1._f(r10['median_exact_log10_p']['n_hits_mean'])}, "
                f"stable_R={first_stable_ml}); "
                f"mean_z Jaccard {gb1._f(r1['mean_z']['jaccard_mean'])} -> {gb1._f(r10['mean_z']['jaccard_mean'])} "
                f"(hits={gb1._f(r10['mean_z']['n_hits_mean'])}, stable_R={first_stable_mz}); "
                f"top-20 SD(z) med {gb1._f(r1['top20_sd_z_median'])} -> {gb1._f(r10['top20_sd_z_median'])}; "
                f"consistent |theta_diff| med={gb1._f(c_td['median_abs_theta_diff'])} vs borderline med={gb1._f(b_td['median_abs_theta_diff'])}."
            )
    avg_conclusion = (
        f"Stability threshold: mean pairwise Jaccard >= {STABILITY_JACCARD_THRESHOLD:.2f} with >0 hits across "
        f"{n_avg_reps} independent repetitions. " + " ".join(avg_parts) + " "
        f"Note: averaging R resamples at fixed M={row_counts[0]:,} or {row_counts[-1]:,} stabilizes Monte Carlo "
        f"draw variance (SD(z) shrinks by ~1/sqrt(R)), but does not remove the finite-M empty-cell untestability "
        f"or power ceiling (which only true integer multiplicities at ~87M/45.5M reads address); conversely, "
        f"full read multiplicities would make much smaller |theta_diff| values statistically significant, so "
        f"effect-size thresholds on |theta_diff| should accompany significance if multiplicities are added."
    )

    out = dict(
        regime="gb1_contrast",
        script="validation/gb1_contrast.py",
        quick=args.quick,
        device=dev_used,
        device_requested=args.device,
        threads=args.threads,
        seed=args.seed,
        git_commit=_git_commit(),
        hgsse_version=hgsse.__version__,
        p_value_note="For two-group contrast without strata, exact conditional p (log10_p_exact_bonf) is primary; asymptotic chi2_1 (log10_p_bonf) is also reported.",
        duplicate_note="Resampling by read count creates duplicate rows by design; HGSSE counts rows, so effective sample size is the resampled read count M_draw, not the number of distinct variants.",
        previous_run=prev_run,
        m_draw_per_group=int(m_draw),
        duplicate_reports=dup_reports,
        gates=dict(
            gate1=dict(
                criterion=GATE1_CRITERION,
                passed=bool(gate1_pass),
                rows=gate1_rows,
            )
        ),
        records=records,
        control_agreement=control_agreement,
        resampling_noise=noise,
        resampling_noise_conclusion=noise_conclusion,
        resample_averaging=avg_study,
        resample_averaging_conclusion=avg_conclusion,
        warnings_recorded=warn_sink,
        seconds=round(time.time() - T0, 2),
    )

    with open(jpath, "w") as f:
        json.dump(gb1.jclean(out), f, indent=1)
    with open(mpath, "w") as f:
        f.write(render_md(gb1.jclean(out)))
    log(f"wrote {jpath} and {mpath} in {out['seconds']} s")


def render_md(out):
    q = out["quick"]
    stem = "gb1_contrast.quick" if q else "gb1_contrast"
    _f = gb1._f
    s = ["# HGSSE real-data validation — GB1 four-site group contrast (`selected` vs `input`)\n"]
    if q:
        s.append("**QUICK RUN** (`--quick`). Smaller draws/seeds/encodings; see full run for all settings.\n")
    s.append(f"Generated by `{out['script']}` (device `{out['device']}`, {out['threads']} threads, "
             f"seed {out['seed']}, commit `{out['git_commit']}`, {out['seconds']} s). "
             f"Every number below is read from `validation/results/{stem}.json`.\n")
    s.append(f"> **p-value & sample-size conventions:** {out['p_value_note']} {out['duplicate_note']} "
             f"Note: `carried_by` is descriptive only (within-group |z_g| >= 2); read hits with per-group terms.\n")

    prev = out.get("previous_run")
    if prev:
        s.append("## Changes since the previous run\n")
        s.append(f"Previous run (`{prev['source']}`, commit `{prev.get('git_commit')}`): "
                 f"Gate 1 verdict was **{'PASS' if prev.get('gate1_passed') else 'FAIL'}**. "
                 f"This pass replaces the private `hgsse._native.core` import with `hgsse.complete_case`, "
                 f"adds library `carried_by` columns and disagreement checks to Gate 1 and survival tables, "
                 f"and adds the resample-averaging study (`R in {{1, 2, 5, 10}}`) with `theta_diff` effect-size readings.\n")

    # Section 1: Main scans
    s.append("## 1. Per-group alone vs contrast scans\n")
    hdr1 = ["enc.", "k", "subset", "M", "n_eval", "n_testable", "λgc", "λq95", "Bonf asym / exact (exact idx)"]
    s.append("| " + " | ".join(hdr1) + " |")
    s.append("|" + "---|" * len(hdr1))
    for r in out["records"]:
        lgc = ("≥" if r.get("lambda_gc_censored") else "") + _f(r.get("lambda_gc"))
        lq95 = ("≥" if r.get("lambda_q95_censored") else "") + _f(r.get("lambda_q95"))
        s.append("| " + " | ".join([
            r["encoding"], str(r["k"]), r["subset"], _f(r["M"]), _f(r["n_evaluated"]),
            _f(r["n_testable"]), lgc, lq95,
            f"{_f(r['n_bonferroni_asym'])} / {_f(r['n_bonferroni_exact'])} ({_f(r['n_bonferroni_exact_index'])})",
        ]) + " |")
    s.append("")

    # Top contrast hits
    s.append("### Top contrast hits (`onehot`, `reference='input'`)\n")
    for r in out["records"]:
        if r["encoding"] == "onehot" and r["subset"] == "contrast":
            th_str = "; ".join(
                f"{h['combo']} [`{h['carried_by']}`] (G²={_f(h['g2'])}, z_c={_f(h['z_contrast'])}, "
                f"θ_diff={_f(h['theta_diff'])}, θ_in={_f(h['theta_input'])}, θ_sel={_f(h['theta_selected'])}, "
                f"g2_in={_f(h['g2_input'])}, g2_sel={_f(h['g2_selected'])})"
                for h in r.get("top_hits", [])[:5]
            )
            s.append(f"- **k={r['k']}:** {th_str or 'none'}.\n")

    # Section 2: GATE 1
    g1 = out["gates"]["gate1"]
    s.append("## 2. GATE 1: Input-library structure suppression (with `carried_by`)\n")
    s.append(f"- **Pre-stated criterion (unchanged):** {g1['criterion']}\n")
    s.append(f"- **Overall Gate 1 verdict (`onehot` exact, k=2..4):** **{'PASS' if g1['passed'] else 'FAIL'}**\n")
    hdr2 = ["enc.", "k", "p-type", "input Bonf", "untest.", "removed", "old in-car (only)", "old sel-amp", "old rev", "lib cb (in/sel/rev/nei)", "frac old in-car", "frac lib in", "disagree", "gate"]
    s.append("| " + " | ".join(hdr2) + " |")
    s.append("|" + "---|" * len(hdr2))
    for row in g1["rows"]:
        for pm in ("exact", "asym"):
            d = row[pm]
            cb_str = f"{d['n_input_lib_cb_input']}/{d['n_input_lib_cb_selected']}/{d['n_input_lib_cb_reversed']}/{d['n_input_lib_cb_neither']}"
            s.append("| " + " | ".join([
                row["encoding"], str(row["k"]), pm, _f(d["n_input_bonf"]),
                _f(d["n_untestable_in_contrast"]), _f(d["n_not_contrast_hit"]),
                f"{_f(d['n_contrast_input_carried'])} ({_f(d['n_contrast_input_carried_only'])})",
                _f(d["n_contrast_selected_amplified"]), _f(d["n_contrast_sign_reversed"]),
                cb_str, _f(d["frac_input_carried"]), _f(d["frac_input_lib_cb_input"]),
                str(d["input_disagree_count"]),
                "PASS" if d["gate1_pass"] else "FAIL",
            ]) + " |")
    s.append("")
    # Disagreement details across exact Gate 1 and all contrast hits
    in_dis = [(r["encoding"], r["k"], r["exact"]) for r in g1["rows"] if r["exact"]["input_disagree_count"] > 0]
    con_dis = [(r["encoding"], r["k"], r["exact"]) for r in g1["rows"] if r["exact"]["con_disagree_count"] > 0]
    if in_dis:
        s.append("- **Input-hit direction disagreements (exact):** " + "; ".join(
            f"{e} k={k}: {d['input_disagree_count']} ({d['input_disagree_matrix']})"
            for e, k, d in in_dis
        ) + ".\n")
    else:
        s.append("- **Input-hit direction disagreements (exact):** 0 across all encodings and k.\n")
    if con_dis:
        s.append("- **All-contrast-hit direction disagreements (exact):** " + "; ".join(
            f"{e} k={k}: {d['con_disagree_count']}/{d['n_contrast_bonf']} ({d['con_disagree_matrix']})"
            for e, k, d in con_dis
        ) + ".\n")
        for e, k, d in con_dis[:2]:
            for ex in d["con_disagree_examples"][:3]:
                s.append(f"  - `{e}` k={k} `{ex['combo']}`: old=`{ex['old_label']}` vs `carried_by`=`{ex['carried_by']}` "
                         f"(g2_in={_f(ex['g2_input'])}, g2_sel={_f(ex['g2_selected'])}, "
                         f"θ_in={_f(ex['theta_input'])}, θ_sel={_f(ex['theta_selected'])}, z_c={_f(ex['z_contrast'])})\n")
    else:
        s.append("- **All-contrast-hit direction disagreements (exact):** 0 across all encodings and k.\n")

    # Section 3: Selected survival & neither-alone hits
    s.append("## 3. Selected-alone survival, `carried_by` breakdown, and contrast-only discoveries\n")
    hdr3 = ["enc.", "k", "p-type", "sel Bonf", "survive (same sign)", "sel untest.", "sel lost", "contrast Bonf", "cb (sel/in/rev/nei)", "sel-only", "in-only", "both", "neither alone"]
    s.append("| " + " | ".join(hdr3) + " |")
    s.append("|" + "---|" * len(hdr3))
    for row in g1["rows"]:
        for pm in ("exact", "asym"):
            d = row[pm]
            cb_con = f"{d['n_con_cb_selected']}/{d['n_con_cb_input']}/{d['n_con_cb_reversed']}/{d['n_con_cb_neither']}"
            s.append("| " + " | ".join([
                row["encoding"], str(row["k"]), pm, _f(d["n_selected_bonf"]),
                f"{_f(d['n_selected_survive_contrast'])} ({_f(d['n_selected_survive_same_sign'])})",
                _f(d["n_selected_untestable_in_contrast"]), _f(d["n_selected_lost_shared_or_power"]),
                _f(d["n_contrast_bonf"]), cb_con,
                _f(d["n_contrast_in_selected_only"]),
                _f(d["n_contrast_in_input_only"]), _f(d["n_contrast_in_both"]),
                _f(d["n_contrast_in_neither_alone"]),
            ]) + " |")
    s.append("")
    for row in g1["rows"]:
        if row["encoding"] == "onehot" and row["exact"]["neither_alone_examples"]:
            exs = "; ".join(
                f"{e['combo']} [`{e['carried_by']}`] (z_c={_f(e['z_contrast'])}, g2_in={_f(e['g2_input'])}, g2_sel={_f(e['g2_selected'])}, "
                f"θ_in={_f(e['theta_input'])}, θ_sel={_f(e['theta_selected'])})"
                for e in row["exact"]["neither_alone_examples"][:3]
            )
            s.append(f"- **Neither-alone examples (`onehot`, k={row['k']}, exact):** {exs}.\n")

    # Section 4: Agreement with gb1.json controls
    s.append("## 4. Agreement with `validation/results/gb1.json` fitness and model controls\n")
    hdr4 = ["control arm (gb1.json)", "k", "shared ident.", "ρ(G²)", "ρ(z)", "contrast / ref Bonf (ex.)", "overlap (same sign)", "frac con in ref", "Jaccard", "top-20 overlap", "gb1.json ref Bonf (ex.)"]
    s.append("| " + " | ".join(hdr4) + " |")
    s.append("|" + "---|" * len(hdr4))
    for c in out["control_agreement"]:
        s.append("| " + " | ".join([
            c["reference_arm"], str(c["k"]), _f(c["n_shared_ident"]),
            _f(c["spearman_g2"]), _f(c["spearman_z"]),
            f"{_f(c['n_bonf_contrast_exact'])} / {_f(c['n_bonf_ref_exact'])}",
            f"{_f(c['n_overlap_exact'])} ({_f(c['n_overlap_exact_same_sign'])})",
            _f(c["frac_contrast_in_ref_exact"]), _f(c["jaccard_exact"]),
            _f(c["top20_overlap"]), _f(c.get("gb1_json_n_bonf_exact")),
        ]) + " |")
    s.append("")

    # Section 5: Resampling noise
    s.append("## 5. Resampling noise across seeds and row counts (`onehot`)\n")
    hdr5 = ["M/group", "k", "seeds", "mean testable", "mean λq95", "exact Bonf (min–max)", "Jaccard exact (min–max)", "Jaccard asym", "seed0 in all / 80%", "top-20 |z| mean", "top-20 SD(z) med (max)", "top-20 rel SD med (max)"]
    s.append("| " + " | ".join(hdr5) + " |")
    s.append("|" + "---|" * len(hdr5))
    for c in out["resampling_noise"]["cells"]:
        s.append("| " + " | ".join([
            _f(c["m_draw_per_group"]), str(c["k"]), str(c["n_seeds"]),
            _f(c["mean_n_testable"]), _f(c["mean_lambda_q95"]),
            f"{_f(c['exact_bonf_count_mean'])} ({c['exact_bonf_count_min']}–{c['exact_bonf_count_max']})",
            f"{_f(c['jaccard_exact_mean'])} ({_f(c['jaccard_exact_min'])}–{_f(c['jaccard_exact_max'])})",
            _f(c["jaccard_asym_mean"]),
            f"{_f(c['frac_seed0_exact_in_all'])} / {_f(c['frac_seed0_exact_in_80pct'])}",
            _f(c["top20_mean_abs_z"]),
            f"{_f(c['top20_sd_z_median'])} ({_f(c['top20_sd_z_max'])})",
            f"{_f(c['top20_rel_sd_median'])} ({_f(c['top20_rel_sd_max'])})",
        ]) + " |")
    s.append("")
    s.append(f"- **Resampling noise conclusion:** {out['resampling_noise_conclusion']}\n")

    # Section 5b: Resample averaging study (C.2)
    avg = out["resample_averaging"]
    s.append("## 5b. Resample averaging over R in {1, 2, 5, 10} (`onehot`)\n")
    s.append(f"- **Pre-stated stability threshold:** mean pairwise Jaccard >= {avg['stability_jaccard_threshold']:.2f} "
             f"(with >0 hits) across {avg['n_reps']} independent repetitions of {avg['R_values']} resamples.\n")
    s.append(f"- **Combiner (a):** {avg['combiner_a_definition']}\n")
    s.append(f"- **Combiner (b):** {avg['combiner_b_definition']}\n")
    hdr5b = ["M/group", "k", "R", "reps", "single-res. Jacc (ex.)", "mean_z hits (min–max)", "mean_z Jacc", "med_lpe hits (min–max)", "med_lpe Jacc", "top-20 SD(z) med (max)", "est cost (s)"]
    s.append("| " + " | ".join(hdr5b) + " |")
    s.append("|" + "---|" * len(hdr5b))
    for ac in avg["cells"]:
        s_ref = next((x for x in out["resampling_noise"]["cells"]
                      if x["m_draw_per_group"] == ac["m_draw_per_group"] and x["k"] == ac["k"]), {})
        mz = ac["mean_z"]
        ml = ac["median_exact_log10_p"]
        s.append("| " + " | ".join([
            _f(ac["m_draw_per_group"]), str(ac["k"]), str(ac["R"]), str(ac["n_reps"]),
            _f(s_ref.get("jaccard_exact_mean")),
            f"{_f(mz['n_hits_mean'])} ({mz['n_hits_min']}–{mz['n_hits_max']})",
            _f(mz["jaccard_mean"]),
            f"{_f(ml['n_hits_mean'])} ({ml['n_hits_min']}–{ml['n_hits_max']})",
            _f(ml["jaccard_mean"]),
            f"{_f(ac['top20_sd_z_median'])} ({_f(ac['top20_sd_z_max'])})",
            _f(ac["est_R_total_seconds"]),
        ]) + " |")
    s.append("")

    s.append("### Effect-size (`theta_diff`) readings for top and borderline hits\n")
    hdr_td = ["M/group", "k", "group", "n_tuples", "med |θ_diff| (finite)", "IQR |θ_diff|", "min–max |θ_diff|", "frac separated (±inf)"]
    s.append("| " + " | ".join(hdr_td) + " |")
    s.append("|" + "---|" * len(hdr_td))
    for er in avg["effect_size_readings"]:
        for glbl, gkey in (("consistent (R=1 >=80%)", "consistent_hits_theta_diff_summary"),
                           ("borderline (R=1 20–80%)", "borderline_hits_theta_diff_summary"),
                           ("R=10 union (med lpe)", "r10_union_hits_theta_diff_summary")):
            gs = er[gkey]
            iqr = f"{_f(gs['q25_abs_theta_diff'])}–{_f(gs['q75_abs_theta_diff'])}" if gs["q25_abs_theta_diff"] is not None else "–"
            mm = f"{_f(gs['min_abs_theta_diff'])}–{_f(gs['max_abs_theta_diff'])}" if gs["min_abs_theta_diff"] is not None else "–"
            s.append("| " + " | ".join([
                _f(er["m_draw_per_group"]), str(er["k"]), glbl, str(gs["n_tuples"]),
                _f(gs["median_abs_theta_diff"]), iqr, mm, _f(gs["frac_separated_mean"]),
            ]) + " |")
    s.append("")
    for er in avg["effect_size_readings"]:
        top_s = "; ".join(
            f"{h['combo']} (z={_f(h['mean_z'])}, sd1={_f(h['sd_z_R1'])}->sd10={_f(h['sd_z_R10'])}, "
            f"med θ_diff={_f(h['median_theta_diff_finite'])}, sep={_f(h['frac_separated'])}, "
            f"call1={_f(h['frac_r1_exact_bonf'])}->call10={_f(h['frac_r10_exact_bonf'])})"
            for h in er["top_hits"][:3]
        )
        bord_s = "; ".join(
            f"{h['combo']} (z={_f(h['mean_z'])}, sd1={_f(h['sd_z_R1'])}->sd10={_f(h['sd_z_R10'])}, "
            f"med θ_diff={_f(h['median_theta_diff_finite'])}, sep={_f(h['frac_separated'])}, "
            f"call1={_f(h['frac_r1_exact_bonf'])}->call10={_f(h['frac_r10_exact_bonf'])})"
            for h in er["borderline_hits"][:3]
        )
        s.append(f"- **M={er['m_draw_per_group']:,} k={er['k']} top:** {top_s or 'none'} | **borderline:** {bord_s or 'none'}.\n")
    s.append(f"- **Resample averaging conclusion:** {out['resample_averaging_conclusion']}\n")

    # Section 6: Duplicate reports & warnings
    s.append("## 6. Duplicate rows and recorded warnings\n")
    dr = out["duplicate_reports"]
    for grp in ("input", "selected", "combined"):
        d = dr[grp]
        s.append(f"- **Main M={dr['m_draw_per_group']:,} `{grp}`:** {d['n_unique']:,} / {d['n_samples']:,} unique "
                 f"(duplicate fraction {d['duplicate_fraction']:.4f}, max copies {d['max_copies']:,}, level `{d['level']}`).\n")
    for drow in out["resampling_noise"]["duplicate_reports"]:
        di, ds_, dc = drow["input"], drow["selected"], drow["combined"]
        s.append(f"- **Noise M={drow['m_draw_per_group']:,}:** input dup={di['duplicate_fraction']:.4f} (max {di['max_copies']:,}), "
                 f"selected dup={ds_['duplicate_fraction']:.4f} (max {ds_['max_copies']:,}), "
                 f"combined dup={dc['duplicate_fraction']:.4f}.\n")
    if out["warnings_recorded"]:
        s.append(f"- **Warnings recorded ({len(out['warnings_recorded'])} entries):** " + "; ".join(
            f"`{w['context']}` {w['category']} (×{w['count']})" for w in out["warnings_recorded"][:12]
        ) + ".\n")
    else:
        s.append("- **Warnings recorded:** none.\n")

    return "\n".join(s) + "\n"


if __name__ == "__main__":
    main()
