#!/usr/bin/env python
"""M22: re-read the k >= 3 results of the protein-alignment validations against the merge
artefact (docs/investigations/onehot_collapse.md).

Run from the repository root (CPU only; the virtualenv is the main checkout's .venv):

    OMP_NUM_THREADS=6 .venv/bin/python validation/onehot_reread.py           # -> results/onehot_reread.{json,md}
    OMP_NUM_THREADS=6 .venv/bin/python validation/onehot_reread.py --quick   # -> results/onehot_reread.quick.*
    .venv/bin/python validation/onehot_reread.py --md-only [--quick]          # re-render the .md

Question. Every binary channel of a site with three or more letters is a merge of letters
(`major_minor`, and `onehot` too), so alignments with only pairwise structure among the residues
give non-zero k >= 3 terms in the engine's 1-df channel tests. How much of the k >= 3 signal the
protein-alignment validations reported is that artefact, and how much is a k-way term among the
residues themselves?

Nothing that the existing scripts compute is changed: the hit lists are reproduced by importing
their loaders and scan helpers, and the reproduction is checked against their stored JSON
(Bonferroni counts, contact rates, z_rank):

  msa        validation/msa.py: raw alignments with complete-case counting (the setting msa.py
             recommends), `major_minor` k = 3 (W = 30) and k = 4 (W = 12), and `onehot`
             k = 3 (W = 8) and k = 4 (W = 4), whose k >= 3 hits msa.py never verified. The
             cleaned-alignment `major_minor` rows of msa.py's section I are the same scans as
             msa_phylo's `plain` rows (same cleaning rule, same Bonferroni counts) and are read
             there. Section I itself is refreshed by re-running msa.py.
  msa_phylo  validation/msa_phylo.py: cleaned alignments, `major_minor` k = 3 (W = 30) and
             k = 4 (W = 12) under `plain`, `clade_strata_S32` and `filter0.8+clade_strata_S32`
             (the phylogeny treatments; S8 in --quick), and the first C20 AliSim phylogeny-null
             replicate (`plain`). Headlines recomputed: the k = 3 contact clique / chain rates of
             the top 50 far triples, and the real-over-null Bonferroni excess.
  twins_q4d  validation/twins.py Q4d: contact triples (3-cliques of the contact map) as
             pre-specified targets, ranked among 8 joint-shift twins (deep pool, no strata).
             Headline recomputed: z_rank on the binary g2 (reproduced), on the dominant-pair g2
             and on the omnibus chi-square p of the same targets and twins.
             (twins_external, twins_k3_exception, twins_unify*, twins_ld report no contact
             triples: they are null calibrations with random targets.)

Per hit list: `hgsse.hits.verify` (M17: dominant-pair test, omnibus on the unmerged table that
drops samples with untabulated letters) on the asymptotic Bonferroni hits. When a list has more
than --cap hits, --cap are sampled across ranks (one uniformly inside each of --cap equal rank
bins, fixed seed); shares are then estimates for the whole list.

Calibration arm (null). For each verified real hit, the full-alphabet table of its k columns (the
rows the hit counted) is projected onto the model with every (k-1)-margin of the data and no
k-way term among the letters (IPF, as validation/investigations/onehot_collapse/real_pairwise.py
does). From that model:
  * P_art: the probability that the hit's own channel tuple reaches the scan's Bonferroni level
    from merging alone (exact non-centrality of the collapsed table, chi2_1);
  * `fixed` null: one table of the hit's size drawn from the model, verified like the real hit;
  * `selected` null: the first of --null-draws tables whose channel test reaches the Bonferroni
    level (as the real hit did), verified; tuples where no draw qualifies are counted.
The selected null mimics "called by the scan" only in part: the real hits are the extreme tail
of 10^4-10^6 correlated tests, the null tables were only required to pass the threshold. For
stratified and phylogeny-null lists there is no null arm (the scan statistic is not the pooled
one, or the data are themselves a null).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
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
from hgsse._native import core  # noqa: E402
from hgsse.hits import Hits, _raw_codes, verify  # noqa: E402

import msa  # noqa: E402
import msa_phylo  # noqa: E402
import twins  # noqa: E402

RESULTS = os.path.join(HERE, "results")
LOG05 = math.log10(0.05)
SEED = 20261222
MIN_SEP = 6


def log(m):
    print(m, flush=True)


# =======================================================================================
# Exact machinery (the no-k-way projection and the 1-df statistic)
# =======================================================================================
def ipf(T, n_iter=500, tol=1e-11):
    """No-k-way (every (k-1)-margin fixed) fit of a batch of tables T (n, r_1, ..., r_k)."""
    k = T.ndim - 1
    fit = np.ones_like(T) * (T.reshape(T.shape[0], -1).sum(1) / np.prod(T.shape[1:])).reshape(
        (-1,) + (1,) * k)
    for _ in range(n_iter):
        worst = 0.0
        for ax in range(1, k + 1):
            tgt = T.sum(axis=ax, keepdims=True)
            cur = fit.sum(axis=ax, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                fit = fit * np.where(cur > 0, tgt / cur, 0.0)
            worst = max(worst, float(np.abs(cur - tgt).max()))
        if worst < tol:
            break
    return fit


def g2_of(T):
    """G2 of the no-k-way model for a batch of count (or probability x m) tables."""
    F = ipf(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(T > 0, T * np.log(T / np.where(F > 0, F, 1.0)), 0.0)
    return 2.0 * v.reshape(v.shape[0], -1).sum(axis=1)


def collapse(T, masks):
    """T (n, r_1, ..., r_k) -> (n, 2, ..., 2) with class 1 = masks[j] (bool over r_j)."""
    out = T
    for j, m in enumerate(masks):
        A = np.stack([~m, m], axis=1).astype(float)      # (r_j, 2)
        out = np.moveaxis(np.tensordot(out, A, axes=([1 + j], [0])), -1, 1 + j)
    return out


# =======================================================================================
# Hit lists, sampling, verify
# =======================================================================================
def rank_sample(n, cap, rng):
    """All indices if n <= cap, else one uniform index inside each of cap equal rank bins."""
    if n <= cap:
        return np.arange(n), False
    edges = np.linspace(0, n, cap + 1)
    lo, hi = np.ceil(edges[:-1]).astype(int), np.ceil(edges[1:]).astype(int)
    hi = np.maximum(hi, lo + 1)
    return np.minimum(lo + (rng.random(cap) * (hi - lo)).astype(int), n - 1), True


def sub_hits(hits, rows):
    rows = np.asarray(rows, np.int64)
    return Hits(rank=np.asarray(hits.rank)[rows], loci=np.asarray(hits.loci)[rows],
                columns=np.asarray(hits.columns)[rows], score=np.asarray(hits.score)[rows],
                data={"g2": np.asarray(hits.g2)[rows]}, meta={})


def run_verify(h, seq, ds, args, seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return verify(h, seq, ds, n_boot=args.n_boot, seed=seed, add_columns=False)


def per_hit(v, i):
    """The verify fields kept per hit."""
    f = lambda x: (None if not np.isfinite(x) else round(float(x), 4))  # noqa: E731
    return dict(dp_log10_p_exact=f(v["dp_log10_p_exact"][i]), dp_confirmed=bool(v["dp_confirmed"][i]),
                dp_frac_kept=f(v["dp_frac_kept"][i]),
                omnibus_status=str(v["omnibus_status"][i]), omnibus_df=f(v["omnibus_df"][i]),
                omnibus_log10_p=f(v["omnibus_log10_p"][i]),
                omnibus_log10_p_boot=f(v["omnibus_log10_p_boot"][i]),
                omnibus_chi2_doubtful=bool(v["omnibus_chi2_doubtful"][i]),
                omnibus_dropped_frac=(round(float(v["omnibus_dropped"][i]) /
                                            max(1, int(v["omnibus_dropped"][i]) + int(v["omnibus_m"][i])), 4)))


PER_HIT_KEEP = ("rank", "dp_log10_p_exact", "omnibus_log10_p", "omnibus_log10_p_boot",
                "omnibus_status", "omnibus_chi2_doubtful", "p_art", "m", "n_qualifying")


def columnar(rows):
    """List of per-hit dicts -> dict of lists (compact JSON); floats to 3 decimals; only the
    PER_HIT_KEEP fields (the summaries keep the rest)."""
    keys = [kk for kk in (list(rows[0]) if rows else []) if kk in PER_HIT_KEEP]
    r3 = lambda x: round(x, 3) if isinstance(x, float) else x  # noqa: E731
    return {kk: [r3(r.get(kk)) for r in rows] for kk in keys}


def slim(out):
    """Apply the PER_HIT_KEEP selection to an existing result (idempotent)."""
    for sec in ("msa", "msa_phylo", "twins_q4d"):
        for r in out.get(sec, []):
            for key in ("per_hit", "null_per_hit", "per_target"):
                if isinstance(r.get(key), dict):
                    r[key] = {kk: v for kk, v in r[key].items() if kk in PER_HIT_KEEP}
    return out


def write_json(path, out):
    """indent=1 like the other result files, with lists of scalars on one line."""
    import re
    s = json.dumps(jclean(slim(out)), indent=1)
    s = re.sub(r"\[\s*([^\[\]{}]*?)\s*\]",
               lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",\n")) + "]", s)
    with open(path, "w") as f:
        f.write(s + "\n")


def classify(rows, n_ver):
    """Shares over a list of per_hit dicts. dp confirmed = Bonferroni over the n_ver hits
    verified in the list (as verify's dp_confirmed); 'artefact-plausible' = neither the
    dominant-pair exact p nor the omnibus p (bootstrap where available, else chi-square;
    no test counts as no rejection) reaches 0.05."""
    n = len(rows)
    if n == 0:
        return dict(n=0)
    dp_thr = math.log10(0.05 / max(n_ver, 1))
    dpc = np.array([r["dp_log10_p_exact"] is not None and r["dp_log10_p_exact"] <= dp_thr for r in rows])
    dpn = np.array([r["dp_log10_p_exact"] is not None and r["dp_log10_p_exact"] <= LOG05 for r in rows])
    dpd = np.array([r["dp_log10_p_exact"] is not None for r in rows])
    ok = np.array([r["omnibus_status"] == "ok" for r in rows])
    chi = np.array([r["omnibus_log10_p"] is not None and r["omnibus_log10_p"] <= LOG05 for r in rows])
    bt_fin = np.array([r["omnibus_log10_p_boot"] is not None for r in rows])
    bt = np.array([r["omnibus_log10_p_boot"] is not None and r["omnibus_log10_p_boot"] <= LOG05 for r in rows])
    doubt = np.array([r["omnibus_chi2_doubtful"] for r in rows]) & ok
    om_any = np.where(bt_fin, bt, chi)
    status = {}
    for r in rows:
        status[r["omnibus_status"]] = status.get(r["omnibus_status"], 0) + 1
    return dict(
        n=n, dp_confirmed=float(dpc.mean()), dp_nominal=float(dpn.mean()), dp_defined=float(dpd.mean()),
        omnibus_ok=int(ok.sum()), omnibus_status_counts=status,
        omnibus_chi2_rej=float(chi[ok].mean()) if ok.any() else None,
        omnibus_chi2_rej_not_doubtful=float(chi[ok & ~doubt].mean()) if (ok & ~doubt).any() else None,
        omnibus_n_doubtful=int(doubt.sum()), omnibus_n_boot_nan=int((ok & ~bt_fin).sum()),
        omnibus_boot_rej=float(bt[ok & bt_fin].mean()) if (ok & bt_fin).any() else None,
        either_confirmed=float((dpc | (ok & om_any)).mean()),
        artefact_plausible=float((~dpn & ~(ok & om_any)).mean()))


# =======================================================================================
# Null arm: the no-k-way projection of each hit's own table
# =======================================================================================
def hit_letters(codes, ds, loci, cols, complete):
    """(rows x k) letter codes the hit counted and the class-1 masks of its channels."""
    opos = np.asarray(ds.orig_pos)[loci]
    X = codes[:, opos].astype(np.int64)
    if complete:
        X = X[(X >= 0).all(axis=1)]
    else:   # missing="major": gaps take the locus' major symbol (as the engine)
        for j, l in enumerate(loci):
            X[X[:, j] < 0, j] = int(ds.major[l])
    cm = np.asarray(ds.channel_map)
    masks = [cm[0 if cm.shape[0] == 1 else int(l), int(c) % ds.c].astype(bool) for l, c in zip(loci, cols)]
    return X, masks


def null_for_hit(X, masks, n_tests, red, args, rng, seed, g2_engine):
    """P_art and the fixed / selected null verifies for one hit (see module docstring)."""
    m, k = X.shape
    S = len(masks[0])
    letters = [np.unique(X[:, j]) for j in range(k)]
    r = [len(x) for x in letters]
    idx = np.zeros(m, np.int64)
    for j in range(k):
        idx = idx * r[j] + np.searchsorted(letters[j], X[:, j])
    P = np.bincount(idx, minlength=int(np.prod(r))).reshape((1,) + tuple(r)).astype(float)
    sub_masks = [masks[j][letters[j]] for j in range(k)]
    g2_real = float(g2_of(collapse(P, sub_masks))[0])
    Q = ipf(P / m)
    Q = Q / Q.sum()
    ncp = float(g2_of(collapse(Q, sub_masks))[0])           # per-sample non-centrality
    crit = float(stats.chi2.isf(min(1.0, 0.05 / n_tests), 1))
    p_art = float(stats.ncx2.sf(crit, 1, max(m * ncp, 1e-12)))
    out = dict(m=int(m), cells=int(np.prod(r)), g2_check=round(g2_real - g2_engine, 6),
               ncp_m=round(m * ncp, 4), p_art=round(p_art, 5))
    if args.null_draws <= 0:
        return out
    qf = Q.ravel()
    R = args.null_draws if p_art > 1e-3 else 1
    draws = rng.multinomial(m, qf, size=R)
    g2s = g2_of(collapse(draws.reshape((R,) + tuple(r)).astype(float), sub_masks))
    sel = np.flatnonzero(g2s > crit)
    out["n_draws"] = int(R)
    out["n_qualifying"] = int(sel.size)

    def verify_draw(d):
        cells = np.repeat(np.arange(qf.size), draws[d])
        sub = np.stack(np.unravel_index(cells, r), axis=1)
        L = np.stack([letters[j][sub[:, j]] for j in range(k)], axis=1)
        sym = np.array(list(msa.AA), dtype="S1")
        seq = sym[L]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dsn = hgsse.Dataset.from_numpy(seq, alphabet="protein", reduction=red, missing="major",
                                           min_maf=0.05)
        op = np.asarray(dsn.orig_pos)
        cm = np.asarray(dsn.channel_map)
        valid = np.asarray(dsn.col_valid).astype(bool)
        lo, co = [], []
        for j in range(k):
            w = np.flatnonzero(op == j)
            if w.size != 1:
                return None, "site dropped"
            l = int(w[0])
            rows = cm[0 if cm.shape[0] == 1 else l][:, :S].astype(bool)
            hit = [c for c in range(rows.shape[0]) if np.array_equal(rows[c][:20], masks[j][:20])]
            if not hit or not valid[l * dsn.c + hit[0]]:
                return None, "channel changed"
            lo.append(l)
            co.append(l * dsn.c + hit[0])
        h = Hits(rank=np.array([0]), loci=np.array([lo]), columns=np.array([co]),
                 score=np.array([g2s[d]]), data={"g2": np.array([g2s[d]])}, meta={})
        return per_hit(run_verify(h, seq, dsn, args, seed + d), 0), None

    out["fixed"], why = verify_draw(0)
    if why:
        out["fixed_unusable"] = why
    if sel.size:
        d = int(sel[0])
        if d == 0:
            out["selected"] = out["fixed"]
        else:
            out["selected"], why = verify_draw(d)
            if why:
                out["selected_unusable"] = why
    return out


# =======================================================================================
# One hit list
# =======================================================================================
def reread_list(name, hits, seq, ds, args, seed, *, null=True, complete=False, extra_rows=None):
    """Verify the Bonferroni hits of one list (capped, rank-stratified) and, for each, the null
    arm. extra_rows: further hit rows to verify (e.g. the top far triples for contacts).
    Returns (record, {row: per_hit dict})."""
    t0 = time.time()
    lp = np.asarray(hits.log10_p_bonf) if len(hits) else np.zeros(0)
    bon = np.flatnonzero(lp < LOG05)
    rng = np.random.default_rng([seed, 1])
    pick, capped = rank_sample(bon.size, args.cap, rng)
    rows = bon[pick]
    allrows = np.unique(np.concatenate([rows, np.asarray(extra_rows if extra_rows is not None else [], np.int64)]))
    rec = dict(name=name, k=int(np.asarray(hits.loci).shape[1]) if len(hits) else None,
               n_retained=int(len(hits)), retained_saturated=bool(len(hits) >= 20000),
               n_bonferroni=int(bon.size), n_verified=int(rows.size), capped=bool(capped),
               reduction=ds.reduction, missing=ds.missing, M=int(ds.M))
    res = {}
    if allrows.size == 0:
        rec["seconds"] = round(time.time() - t0, 1)
        return rec, res
    v = run_verify(sub_hits(hits, allrows), seq, ds, args, seed)
    for i, rr in enumerate(allrows):
        res[int(rr)] = per_hit(v, i)
        res[int(rr)]["rank"] = int(rr)
    vrows = [res[int(rr)] for rr in rows]
    rec["real"] = classify(vrows, rows.size)
    rec["verify_seconds"] = round(time.time() - t0, 1)
    if null and rows.size:
        t1 = time.time()
        codes = _raw_codes(seq, ds)
        lp_raw = np.asarray(hits.log10_p)
        nrng = np.random.default_rng([seed, 2])
        nulls = []
        for i, rr in enumerate(rows):
            X, masks = hit_letters(codes, ds, np.asarray(hits.loci)[rr], np.asarray(hits.columns)[rr],
                                   complete)
            n_tests = 10 ** (lp[rr] - lp_raw[rr])
            nr = null_for_hit(X, masks, n_tests, ds.reduction, args, nrng, seed + 1000 + 97 * i,
                              float(np.asarray(hits.g2)[rr]))
            nr["rank"] = int(rr)
            res[int(rr)]["p_art"] = nr["p_art"]
            nulls.append(nr)
        pa = np.array([x["p_art"] for x in nulls])
        fx = [x["fixed"] for x in nulls if x.get("fixed")]
        sl = [x["selected"] for x in nulls if x.get("selected")]
        rec["null"] = dict(
            p_art_mean=float(pa.mean()), p_art_median=float(np.median(pa)),
            share_p_art_gt_0_5=float(np.mean(pa > 0.5)),
            expected_artefact_calls=float(pa.mean() * bon.size),
            max_abs_g2_check=float(max(abs(x["g2_check"]) for x in nulls)),
            n_with_qualifying_draw=int(sum(1 for x in nulls if x.get("n_qualifying"))),
            n_fixed_unusable=int(sum(1 for x in nulls if x.get("fixed_unusable"))),
            n_selected_unusable=int(sum(1 for x in nulls if x.get("selected_unusable"))),
            fixed=classify(fx, max(len(fx), 1)), selected=classify(sl, max(len(sl), 1)),
            seconds=round(time.time() - t1, 1))
        rec["null_per_hit"] = columnar([{kk: x.get(kk) for kk in ("rank", "m", "ncp_m", "p_art", "n_qualifying")}
                                        for x in nulls])
    rec["seconds"] = round(time.time() - t0, 1)
    rec["per_hit"] = columnar([res[int(rr)] for rr in rows])
    log(f"  [{name}] Bonf {bon.size} verified {rows.size} dp conf {rec['real'].get('dp_confirmed'):.2f} "
        f"omni boot {rec['real'].get('omnibus_boot_rej')} artefact-plausible "
        f"{rec['real'].get('artefact_plausible'):.2f}"
        + (f" | null P_art {rec['null']['p_art_mean']:.2f}, fixed dp/omni-boot "
           f"{rec['null']['fixed'].get('dp_nominal')}/{rec['null']['fixed'].get('omnibus_boot_rej')}, "
           f"selected n={rec['null']['selected'].get('n')} dp/omni-boot "
           f"{rec['null']['selected'].get('dp_nominal')}/{rec['null']['selected'].get('omnibus_boot_rej')}"
           if rec.get("null") else "") + f" ({rec['seconds']} s)")
    return rec, res


# =======================================================================================
# Section msa: raw alignments, complete-case counting
# =======================================================================================
def section_msa(args, out):
    man = msa.read_manifest()
    files = msa.MSA_FILES[:1] if args.quick else msa.MSA_FILES
    ks = (3,) if args.quick else (3, 4)
    stored = load_json("msa.quick.json" if args.quick else "msa.json")
    recs = []
    for fi, fname in enumerate(files):
        name = fname.replace(".a3m", "")
        A = msa.load_a3m(fname, int(man[fname]["query_len"]))
        if args.quick:
            A = A[:4000]
        for red, wins in (("major_minor", msa.WINDOWS), ("onehot", msa.WINDOWS_ONEHOT)):
            for k in ks:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ds = msa.make_ds(A, red, "complete_case")
                topo = hgsse.Topology.window(k, wins[k])
                t0 = time.time()
                r0, hits, _, _ = msa.run_config(ds, topo, device="cpu", n_sample=2000, seed=args.seed)
                st = [x for x in (stored or {}).get("records", []) if x.get("dataset") == name and
                      x.get("subset") == "all" and x.get("reduction") == red and
                      x.get("missing") == "complete_case" and x.get("k") == k]
                rec, _ = reread_list(f"msa/{name}/cc/{red}/k{k}", hits, A, ds, args,
                                     args.seed + 1000 * fi + 10 * k + (5 if red == "onehot" else 0),
                                     complete=True)
                rec.update(source="msa", dataset=name, config=f"complete_case {red} k={k} W={wins[k]}",
                           scan_seconds=round(time.time() - t0, 1), n_evaluated=r0.get("n_evaluated"),
                           stored_n_bonferroni=st[0].get("n_bonferroni_asym") if st else None)
                recs.append(rec)
    out["msa"] = recs


# =======================================================================================
# Section msa_phylo: cleaned alignments, phylogeny treatments and the AliSim null
# =======================================================================================
class _A:
    pass


def far_rows(hits, ds, core_cols):
    """Row indices (rank order) of the deduplicated hits whose query positions are all >= 6
    apart, mirroring msa_phylo.hits_to_query + contact_metrics (k = 3)."""
    op = np.asarray(hits.orig_pos)[:20000]
    q = core_cols[op]
    _, first = np.unique(q, axis=0, return_index=True)
    first = np.sort(first)
    Q = np.sort(q[first], axis=1)
    far = (np.abs(Q[:, None, :] - Q[:, :, None]) + np.eye(3, dtype=int)[None] * 99).min(axis=(1, 2)) >= MIN_SEP
    return first[far], Q[far]


def section_phylo(args, out):
    man = msa_phylo.read_manifest()
    files = msa_phylo.MSA_FILES[:1] if args.quick else msa_phylo.MSA_FILES
    n_rep = 1 if args.quick else 3                 # must match msa_phylo's AliSim stamp
    S = 8 if args.quick else 32
    topos = [(3, 2, "k3_W30"), (4, 3, "k4_W12")] if not args.quick else [(3, 2, "k3_W30")]
    stored = load_json("msa_phylo.quick.json" if args.quick else "msa_phylo.json")
    sa = _A()
    sa.device, sa.threads = "cpu", args.threads
    recs, contacts = [], []
    for fname in files:
        fi = msa_phylo.MSA_FILES.index(fname)
        name = fname.replace(".a3m", "")
        fam = "_".join(name.split("_")[:3])
        qlen = int(man[fname]["query_len"])
        A, C, cols, info, _ = msa_phylo.prepare_clean(fname, man, args.quick, args.seed_phylo)
        nl = msa_phylo.phylo_null(fname, man, args.quick, args.seed_phylo, n_rep, log)
        gapmask = msa_phylo.aa_codes(C) < 0
        Bs = msa_phylo.read_fasta(nl["sims"][0], C.shape[0]).copy()
        Bs[gapmask] = b"-"
        lab = msa_phylo.tree_groups(nl["tree"], C.shape[0], S, msa_phylo.CLADE_MIN)
        keep = msa_phylo.greedy_filter(msa_phylo.aa_codes(C), msa_phylo.FILTER_THR)
        Cm, _ = msa_phylo.load_contacts(fam, qlen)
        treat = [("real", "plain", C, None, True), ("real", f"clade_strata_S{S}", C, lab, False)]
        if not args.quick:
            treat.append(("real", f"filter0.8+clade_strata_S{S}", C[keep], lab[keep], False))
        treat.append(("phylo_null_1", "plain", Bs, None, False))
        for dn, tname, D, labt, do_null in treat:
            for k, ti, cname in topos:
                mk = (lambda L, k=k: hgsse.Topology.window(k, msa_phylo.WINDOWS[k]))
                t0 = time.time()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r0, hits, ds = msa_phylo.scan_measure(D, "major_minor", mk, labels=labt, args=sa,
                                                          seed=args.seed_phylo + 7919 * k + ti,
                                                          n_sample=2000)
                st = [x for x in (stored or {}).get("records", []) if x.get("dataset") == name and
                      x.get("data") == dn and x.get("treatment") == tname and x.get("config") == cname]
                extra = None
                frows = fq = None
                if k == 3 and dn == "real" and hits is not None and len(hits):
                    frows, fq = far_rows(hits, ds, cols)
                    extra = frows[:50]
                rec, res = reread_list(f"msa_phylo/{name}/{dn}/{tname}/{cname}", hits, D, ds, args,
                                       args.seed + 7 * fi + 101 * k + 3 * len(recs), null=do_null,
                                       complete=False, extra_rows=extra)
                rec.update(source="msa_phylo", dataset=name, data=dn, treatment=tname, config=cname,
                           scan_seconds=round(time.time() - t0, 1),
                           stored_n_bonferroni=st[0].get("n_bonferroni_asym") if st else None)
                if frows is not None and frows.size:
                    top = frows[:50]
                    Q = fq[:50]
                    nc = (Cm[Q[:, 0], Q[:, 1]].astype(int) + Cm[Q[:, 0], Q[:, 2]] + Cm[Q[:, 1], Q[:, 2]])
                    vh = [res[int(rr)] for rr in top]
                    dpc = np.array([x["dp_log10_p_exact"] is not None and
                                    x["dp_log10_p_exact"] <= math.log10(0.05 / len(top)) for x in vh])
                    dpn = np.array([x["dp_log10_p_exact"] is not None and x["dp_log10_p_exact"] <= LOG05 for x in vh])
                    omb = np.array([x["omnibus_log10_p_boot"] is not None and x["omnibus_log10_p_boot"] <= LOG05
                                    for x in vh])
                    stc = (st[0].get("contacts") or {}) if st else {}

                    def rates(mask):
                        return dict(n=int(mask.sum()),
                                    clique=float((nc[mask] == 3).mean()) if mask.any() else None,
                                    chain=float((nc[mask] >= 2).mean()) if mask.any() else None)
                    cr = dict(dataset=name, treatment=tname, n_far=int(top.size),
                              all=rates(np.ones(top.size, bool)), dp_confirmed=rates(dpc),
                              dp_nominal=rates(dpn), omnibus_boot_rej=rates(omb),
                              dp_nominal_and_omnibus=rates(dpn & omb),
                              unverified=rates(~dpn & ~omb),
                              stored_clique=stc.get("top50_clique"), stored_chain=stc.get("top50_chain"),
                              base_clique=stc.get("top50_clique_base"), base_chain=stc.get("top50_chain_base"))
                    contacts.append(cr)
                    rec["contacts_top50"] = cr
                recs.append(rec)
    out["msa_phylo"] = recs
    out["msa_phylo_contacts"] = contacts


# =======================================================================================
# Section twins Q4d: contact triples as targets
# =======================================================================================
def contact_triples(ds, qc, Cq, seed):
    """The Q4d contact triples, built as validation/twins.py q4d() builds them (inline there)."""
    valid = np.asarray(ds.col_valid) != 0
    L = ds.L
    I, J = np.triu_indices(L, 1)
    sep = np.abs(qc[J] - qc[I])
    ok = valid[I] & valid[J] & (sep >= 6)
    con = ok & Cq[qc[I], qc[J]]
    pairs = np.stack([I[con], J[con]], 1)
    CC = np.zeros((L, L), bool)
    CC[pairs[:, 0], pairs[:, 1]] = CC[pairs[:, 1], pairs[:, 0]] = True
    tri = []
    for a, b in pairs:
        for c3 in np.flatnonzero(CC[b] & CC[a]):
            if c3 > b:
                tri.append((a, b, c3))
    tri = np.asarray(tri, np.int64).reshape(-1, 3)
    rng = np.random.default_rng(seed + 17)
    if tri.shape[0] > 3000:
        tri = tri[np.sort(rng.choice(tri.shape[0], 3000, replace=False))]
    return tri


def section_twins(args, out):
    ta = _A()
    ta.quick, ta.seed = args.quick, 0                    # twins.py defaults (--seed 0)
    ctx = twins.msa_load(ta)
    stored = load_json("twins.quick.json" if args.quick else "twins.json")
    recs = []
    for fi, (fam, md) in enumerate(ctx.items()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = hgsse.Dataset.from_numpy(md["C"], alphabet="protein", reduction="major_minor",
                                          missing="major", min_maf=0.05, compact=False)
        qc, Cq = md["core_cols"], md["contacts"]
        T = contact_triples(ds, qc, Cq, ta.seed)
        rec = dict(source="twins_q4d", dataset=fam, M=int(ds.M), n_contact_triples=int(T.shape[0]))
        if T.shape[0] < 10:
            rec["skipped"] = f"{T.shape[0]} targets"
            recs.append(rec)
            continue
        T = T[twins.identifiable(ds, T)]
        t0 = time.time()
        trd = twins.tb(ds, T, twins.DEEP, blocks=(3,), block_shift="joint", exclude_targets=False,
                       max_shift=50, strata=None)
        f8 = twins.first_n(trd, 8)
        used = f8["used"]
        tw = np.asarray(trd.twin_columns)[:, :8, :]
        tw_ok = np.isfinite(np.asarray(trd.twin_score)[:, :8]) & (tw >= 0).all(axis=2)
        # verify targets and every used twin in one call (columns = loci: major_minor, c = 1)
        allc = [T]
        idx_t = np.arange(T.shape[0])
        tw_list = tw[tw_ok]
        allc.append(tw_list)
        Call = np.concatenate(allc).astype(np.int64)
        g2 = np.asarray(core().annotate_columns(ds.bits, np.ascontiguousarray(Call), False, 0)["g2"])
        h = Hits(rank=np.arange(Call.shape[0]), loci=Call // ds.c, columns=Call, score=g2,
                 data={"g2": g2}, meta={})
        v = run_verify(h, md["C"], ds, args, args.seed + 31 * fi)
        ph = [per_hit(v, i) for i in range(Call.shape[0])]
        nT = T.shape[0]

        def score_mats(key, fn):
            st_ = np.array([fn(v, i) for i in range(nT)])
            W = np.full(tw_ok.shape, np.nan)
            W[tw_ok] = np.array([fn(v, nT + i) for i in range(tw_list.shape[0])])
            return st_, W
        bin_t = np.asarray(trd.target_score)
        bin_W = np.asarray(trd.twin_score)[:, :8]
        z = {}
        agg = cal._twin_aggregate(bin_t, bin_W, used, alternative="greater", n_permutations=0,
                                  seed=0, selected=False)
        z["binary_g2"] = agg.get("z_rank")
        for key, fn in (("dp_g2", lambda v_, i: v_["dp_g2"][i]),
                        ("omnibus_chi2", lambda v_, i: (-v_["omnibus_log10_p"][i]))):
            st_, W = score_mats(key, fn)
            u = used & np.isfinite(st_) & np.isfinite(W).any(axis=1)
            a2 = cal._twin_aggregate(st_, W, u, alternative="greater", n_permutations=0, seed=0,
                                     selected=False)
            z[key] = a2.get("z_rank")
            z[key + "_n_used"] = int(u.sum())
        stq = [x for x in (stored or {}).get("q4d", []) if x.get("family") == fam and
               x.get("targets") == "contact triples" and x.get("strata") == "none"]
        if not stq:
            stq = [x for x in _iter_records(stored) if x.get("family") == fam and
                   x.get("targets") == "contact triples" and x.get("strata") == "none"]
        tgt = ph[:nT]
        twn = ph[nT:]
        rec.update(n_targets=int(nT), n_used=int(used.sum()), n_twins_verified=int(len(twn)),
                   z_rank=z, stored_z_rank=stq[0].get("z_rank") if stq else None,
                   targets=classify(tgt, nT), twins=classify(twn, nT),
                   per_target=columnar(tgt))
        # null arm (fixed unit only: the targets are pre-specified, not selected)
        if args.null_draws > 0:
            codes = _raw_codes(md["C"], ds)
            nrng = np.random.default_rng([args.seed, 3, fi])
            nulls = []
            for i in range(nT):
                X, masks = hit_letters(codes, ds, T[i] // ds.c, T[i], False)
                nr = null_for_hit(X, masks, 1.0, "major_minor", _with(args, null_draws=1), nrng,
                                  args.seed + 5000 + 13 * i, float(g2[i]))
                nulls.append(nr)
            fx = [x["fixed"] for x in nulls if x.get("fixed")]
            rec["null"] = dict(fixed=classify(fx, max(len(fx), 1)),
                               n_fixed_unusable=int(sum(1 for x in nulls if x.get("fixed_unusable"))),
                               max_abs_g2_check=float(max(abs(x["g2_check"]) for x in nulls)))
        rec["seconds"] = round(time.time() - t0, 1)
        log(f"  [twins_q4d/{fam}] n={nT} z_rank binary {z['binary_g2']} (stored "
            f"{rec['stored_z_rank']}) dp {z['dp_g2']} omnibus {z['omnibus_chi2']}; targets dp-nominal "
            f"{rec['targets']['dp_nominal']:.2f} twins {rec['twins']['dp_nominal']:.2f} ({rec['seconds']} s)")
        recs.append(rec)
    out["twins_q4d"] = recs


def _with(args, **kw):
    a = _A()
    a.__dict__.update(vars(args) if isinstance(args, argparse.Namespace) else args.__dict__)
    a.__dict__.update(kw)
    return a


def _iter_records(stored):
    if not stored:
        return []
    for key in ("records", "q4"):
        if isinstance(stored.get(key), list):
            yield from stored[key]
    for v in stored.values():
        if isinstance(v, dict):
            for vv in v.values():
                if isinstance(vv, list):
                    for x in vv:
                        if isinstance(x, dict):
                            yield x
        elif isinstance(v, list):
            for x in v:
                if isinstance(x, dict):
                    yield x


def load_json(fn):
    p = os.path.join(RESULTS, fn)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


# =======================================================================================
# Report
# =======================================================================================
def jclean(x):
    if isinstance(x, dict):
        return {str(k): jclean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jclean(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return round(v, 6) if math.isfinite(v) else None
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jclean(x.tolist())
    return x


def _p(x):
    return "–" if x is None else f"{100 * x:.0f}%"


def _f(x, nd=2):
    if x is None:
        return "–"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    if not math.isfinite(x):
        return "–"
    if abs(x) >= 100:
        return f"{x:,.0f}"
    return f"{x:.{nd}f}"


def _omni_cell(c):
    if not c or not c.get("n"):
        return "–", "–", "–"
    sc = c.get("omnibus_status_counts", {})
    other = ", ".join(f"{k} {v}" for k, v in sorted(sc.items()) if k != "ok")
    return (_p(c.get("omnibus_chi2_rej")), _p(c.get("omnibus_boot_rej")),
            f"{c.get('omnibus_n_doubtful', 0)} / {c.get('omnibus_n_boot_nan', 0)}"
            + (f" / {other}" if other else ""))


def list_table(recs, with_null=True):
    hdr = ["list", "Bonf calls", "verified", "dp confirmed", "dp p≤0.05", "omnibus χ² rej",
           "omnibus boot rej", "doubtful / boot NaN / other status", "artefact-plausible"]
    if with_null:
        hdr += ["mean P_art", "E[artefact calls]", "null fixed: dp p≤0.05 / boot rej",
                "null selected (n): dp p≤0.05 / boot rej / artefact-plausible"]
    s = "| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n"
    for r in recs:
        c = r.get("real") or {}
        chi, bt, dd = _omni_cell(c)
        sat = r.get("retained_saturated") and r["n_bonferroni"] >= r["n_retained"]
        row = [r["name"].split("/", 1)[1], (">=" if sat else "") + _f(r["n_bonferroni"]),
               f"{r['n_verified']}" + (" (sampled)" if r.get("capped") else ""),
               _p(c.get("dp_confirmed")), _p(c.get("dp_nominal")), chi, bt, dd, _p(c.get("artefact_plausible"))]
        if with_null:
            n = r.get("null")
            if n:
                fx, sl = n["fixed"], n["selected"]
                row += [_f(n["p_art_mean"]), _f(n["expected_artefact_calls"], 0),
                        f"{_p(fx.get('dp_nominal'))} / {_p(fx.get('omnibus_boot_rej'))}",
                        f"({sl.get('n', 0)}) {_p(sl.get('dp_nominal'))} / {_p(sl.get('omnibus_boot_rej'))} / "
                        f"{_p(sl.get('artefact_plausible'))}"]
            else:
                row += ["–"] * 4
        s += "| " + " | ".join(row) + " |\n"
    return s


def pooled(recs, key="real"):
    """Shares pooled over lists, each list weighted by its Bonferroni count (the verified hits
    are a rank-stratified sample of the list)."""
    w, acc = 0.0, {}
    for r in recs:
        c = r.get(key) if key == "real" else (r.get("null") or {}).get(key)
        if not c or not c.get("n"):
            continue
        wt = r["n_bonferroni"]
        for f in ("dp_confirmed", "dp_nominal", "artefact_plausible", "omnibus_boot_rej", "omnibus_chi2_rej"):
            if c.get(f) is not None:
                acc.setdefault(f, [0.0, 0.0])
                acc[f][0] += wt * c[f]
                acc[f][1] += wt
        w += wt
    return {f: (a / b if b else None) for f, (a, b) in acc.items()}, w


def render_md(out):
    q = out["quick"]
    s = ["# M22: k ≥ 3 results of the alignment validations, re-read against the merge artefact\n"]
    if q:
        s.append("**QUICK RUN** (one family, k = 3 only, small subsamples and caps). Numbers differ "
                 "from the full run (`onehot_reread.json`).\n")
    s.append(f"Generated by `validation/onehot_reread.py` (CPU, {out['threads']} threads, seed "
             f"{out['seed']}, {_f(out['total_seconds'], 0)} s). Every number below is read from "
             f"`validation/results/{'onehot_reread.quick' if q else 'onehot_reread'}.json`. "
             "Background: `docs/investigations/onehot_collapse.md`.\n")
    s.append("## Method\n")
    s.append(
        "- **Hit lists** are reproduced with the validations' own loaders and scan helpers "
        "(`msa.run_config`, `msa_phylo.scan_measure`, `twins.msa_load` / `twins.tb`); the "
        "`stored` columns check the reproduction against their JSON.\n"
        f"- **verify**: `hgsse.hits.verify` (M17), `n_boot` = {out['n_boot']}, on the asymptotic "
        f"Bonferroni hits; lists with more than {out['cap']} hits are sampled across ranks (one hit "
        "uniformly inside each of "
        f"{out['cap']} equal rank bins, fixed seed), so shares estimate the whole list. Lists that "
        "hit the 20,000 retention cap (`>=`) are samples of the retained hits.\n"
        "- **dp confirmed** = dominant-pair exact p ≤ 0.05 / (hits verified in the list), "
        "verify's own rule; **dp p≤0.05** = nominal. **omnibus χ² rej** / **boot rej** = omnibus p ≤ "
        "0.05 among hits with `omnibus_status == \"ok\"`; the bootstrap share is over hits with a "
        "finite bootstrap p. **doubtful / boot NaN / other status** = counts of hits with "
        "`omnibus_chi2_doubtful`, with a NaN bootstrap p, and with another status (`unavailable`: "
        "fewer than two kept letters at a site; `too_large`).\n"
        "- **artefact-plausible** = neither the dominant-pair exact p nor the omnibus p (bootstrap "
        "where finite, else χ²; no omnibus = no rejection) reaches 0.05: no letter-level evidence "
        "of a k-way term.\n"
        "- **Null arm.** For each verified hit, its full-alphabet table (the rows it counted) is "
        "projected onto the model with the data's own (k−1)-margins and no k-way term among the "
        "letters (IPF, as `real_pairwise.py`). **P_art** = the exact probability that the hit's "
        "channel tuple reaches the scan's Bonferroni level from merging alone; **E[artefact "
        "calls]** = mean P_art × Bonferroni calls. **null fixed** = verify on one table of the "
        "hit's size drawn from that model; **null selected** = verify on the first of "
        f"{out['null_draws']} draws whose channel test reaches the Bonferroni level (n = hits with "
        "such a draw). At k = 4 the projection keeps the data's 3-way terms, so it is the null "
        "for a 4-way term only.\n"
        "- **Selection caveat.** The real hits are the extreme tail of 10⁴–10⁶ correlated tests "
        "and verify reuses the samples that selected them. The selected null only requires the "
        "threshold to be passed, so it under-states that selection; the documented omnibus rate "
        "on selected pairwise-only hits with rare letters is 0.14–0.28 at 5 %. Read the real "
        "rates against the null rates, not against 5 %.\n")

    if out.get("msa"):
        s.append("\n## 1. `msa.py`: raw alignments, complete-case counting\n")
        s.append("`major_minor` (W = 30 / 12) and `onehot` (W = 8 / 4, no gap channel). The onehot "
                 "rows were never verified by msa.py.\n")
        s.append(list_table(out["msa"]))
        s.append(_repro_line(out["msa"]))
        s.append(_pool_line(out["msa"]))
    if out.get("msa_section_I"):
        s.append(SECTION_I(out["msa_section_I"]))
    if out.get("msa_phylo"):
        s.append("\n## 2. `msa_phylo.py`: cleaned alignments, phylogeny treatments, AliSim null\n")
        s.append("`plain` is also msa.py's cleaned-alignment section I scan. Stratified lists are "
                 "verified on pooled tables (verify ignores strata) and have no null arm. "
                 "`phylo_null_1` = the first C20 AliSim replicate (sites independent given the "
                 "tree, no co-evolution); its hits are all false as co-evolution, but a tree makes "
                 "k-way terms among the letters (a mixture over clades), so verify is expected to "
                 "confirm some of them.\n")
        s.append(list_table(out["msa_phylo"]))
        s.append(_repro_line(out["msa_phylo"]))
        real = [r for r in out["msa_phylo"] if r.get("data") == "real" and r.get("treatment") == "plain"]
        s.append(_pool_line(real, "plain real lists"))
        s.append(HEADLINE_PHYLO(out))
    if out.get("twins_q4d"):
        s.append(SECTION_TWINS(out))
    s.append(VERDICT(out))
    s.append("\n## Reproduce\n")
    s.append("```\nOMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 .venv/bin/python validation/onehot_reread.py"
             + (" --quick" if q else "") + "\n```\n")
    s.append("Inputs as the three validations (read-only); the caches under `validation/cache/` "
             "(`msa_*.npy`, `msa_phylo/`, `twins_clade_*.npy`) are reused, so no external tool runs.\n")
    return "\n".join(s) + "\n"


def _repro_line(recs):
    bad = [r["name"] for r in recs if r.get("stored_n_bonferroni") is not None and
           r["stored_n_bonferroni"] != r["n_bonferroni"]]
    have = [r for r in recs if r.get("stored_n_bonferroni") is not None]
    if not have:
        return "\nReproduction: no stored counts to compare.\n"
    return (f"\nReproduction: {len(have) - len(bad)} of {len(have)} lists have the stored Bonferroni "
            "count" + ("." if not bad else f"; differing: {', '.join(bad)}.") + "\n")


def _pool_line(recs, label="these lists"):
    pr, w = pooled(recs)
    pn, _ = pooled([r for r in recs if r.get("null")], "selected")
    pf, _ = pooled([r for r in recs if r.get("null")], "fixed")
    ea = sum((r.get("null") or {}).get("expected_artefact_calls", 0) for r in recs)
    nb = sum(r["n_bonferroni"] for r in recs if r.get("null"))
    s = (f"\nPooled over {label} (weighted by Bonferroni calls, {int(w):,} calls): dp confirmed "
         f"{_p(pr.get('dp_confirmed'))}, dp p≤0.05 {_p(pr.get('dp_nominal'))}, omnibus boot rej "
         f"{_p(pr.get('omnibus_boot_rej'))}, artefact-plausible {_p(pr.get('artefact_plausible'))}.")
    if pf:
        s += (f" Null arm: fixed dp p≤0.05 {_p(pf.get('dp_nominal'))}, boot rej "
              f"{_p(pf.get('omnibus_boot_rej'))}; selected dp p≤0.05 {_p(pn.get('dp_nominal'))}, boot rej "
              f"{_p(pn.get('omnibus_boot_rej'))}, artefact-plausible {_p(pn.get('artefact_plausible'))}. "
              f"Merging alone is expected to produce {ea:,.0f} of the {nb:,} calls with a null arm "
              f"({_p(ea / nb if nb else None)}).")
    return s + "\n"


def SECTION_I(si):
    s = ["\n## 1b. `msa.py` section I before and after the M17 omnibus fix\n",
         "Old = `validation/results/msa.json` at the start of M22 (M7.4 omnibus with the merged "
         "\"other\" class); new = msa.py re-run on the current engine (M17 omnibus; msa.py reads "
         "`omnibus_log10_p_boot`). The dominant-pair columns use the same test in both and "
         "should agree up to the bootstrap seed stream.\n",
         "| MSA | subset | missing | k | Bonf hits old / new | confirmed old / new | nominal old / new | omni rej old / new | both null old / new |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in si:
        s.append(f"| {r['dataset']} | {r['subset']} | {r['missing']} | {r['k']} | {r['old'].get('n_bonferroni')} / "
                 f"{r['new'].get('n_bonferroni')} | {_f(r['old'].get('dp_confirmation_rate'), 3)} / "
                 f"{_f(r['new'].get('dp_confirmation_rate'), 3)} | {_f(r['old'].get('dp_nominal_rate'), 3)} / "
                 f"{_f(r['new'].get('dp_nominal_rate'), 3)} | {_f(r['old'].get('omnibus_rate'), 3)} / "
                 f"{_f(r['new'].get('omnibus_rate'), 3)} | {_f(r['old'].get('both_null_rate'), 3)} / "
                 f"{_f(r['new'].get('both_null_rate'), 3)} |")
    return "\n".join(s) + "\n"


def HEADLINE_PHYLO(out):
    s = ["\n**Headline 1: k = 3 contacts of the top 50 far triples** (all three pairwise "
         "separations ≥ 6), clique (3 contacts) / chain (≥ 2) rates; `stored` = msa_phylo.json, "
         "base = matched-offset base rate there. Restricted columns keep only the triples that "
         "verify supports.\n",
         "| family | treatment | n | all: clique / chain (stored) | base | dp confirmed: n, clique / chain | "
         "dp p≤0.05 and omnibus boot: n, clique / chain | no support: n, clique / chain |",
         "|---|---|---|---|---|---|---|---|"]
    for c in out.get("msa_phylo_contacts", []):
        def cc(x):
            return f"{x['n']}, {_p(x['clique'])} / {_p(x['chain'])}"
        s.append(f"| {c['dataset']} | {c['treatment']} | {c['n_far']} | {_p(c['all']['clique'])} / "
                 f"{_p(c['all']['chain'])} ({_p(c['stored_clique'])} / {_p(c['stored_chain'])}) | "
                 f"{_p(c['base_clique'])} / {_p(c['base_chain'])} | {cc(c['dp_confirmed'])} | "
                 f"{cc(c['dp_nominal_and_omnibus'])} | {cc(c['unverified'])} |")
    s.append("\n**Headline 2: real-over-null Bonferroni excess** (`plain`; null = the first C20 "
             "replicate here, msa_phylo.md reports the mean of three). `verified` = Bonferroni "
             "calls × dp-confirmed share (rank-stratified estimate).\n")
    s.append("| family | k | real calls | null calls | real / null | real verified | null verified | "
             "real / null (verified) |")
    s.append("|---|---|---|---|---|---|---|---|")
    R = out["msa_phylo"]
    for r in R:
        if r.get("data") != "real" or r.get("treatment") != "plain":
            continue
        n = [x for x in R if x.get("dataset") == r["dataset"] and x.get("config") == r["config"]
             and x.get("data") == "phylo_null_1"]
        if not n:
            continue
        n = n[0]
        rv = r["n_bonferroni"] * (r.get("real") or {}).get("dp_confirmed", 0)
        nv = n["n_bonferroni"] * (n.get("real") or {}).get("dp_confirmed", 0)
        s.append(f"| {r['dataset']} | {r['k']} | {_f(r['n_bonferroni'])} | {_f(n['n_bonferroni'])} | "
                 f"{_f(r['n_bonferroni'] / max(n['n_bonferroni'], 1))} | {_f(rv, 0)} | {_f(nv, 0)} | "
                 f"{_f(rv / nv) if nv else '–'} |")
    return "\n".join(s) + "\n"


def SECTION_TWINS(out):
    R = out["twins_q4d"]
    s = ["\n## 3. `twins.py` Q4d: contact triples as targets\n",
         "Contact triples (3-cliques, separations ≥ 6) of the cleaned alignments, each ranked "
         "among its first 8 joint-shift twins (deep pool, no strata, as twins.py). z_rank on "
         "the binary g2 is recomputed with the current library; the stored twins.json value is in "
         "brackets (twins.json was last written at M7.10, and the twin search has changed since, "
         "so a family can differ slightly); the dp and omnibus z_ranks rank the same targets "
         "among the same twins on the dominant-pair g2 and on the omnibus χ² p (−log10), which "
         "carry no merge artefact. Targets are pre-specified (not selected), so the null arm is "
         "the fixed unit.\n",
         "| family | targets | z_rank binary (stored) | z_rank dp (n) | z_rank omnibus (n) | targets: dp p≤0.05 / boot rej / artefact-plausible | "
         "twins: dp p≤0.05 / boot rej / artefact-plausible | null fixed: dp p≤0.05 / boot rej | omnibus doubtful / NaN / other (targets) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in R:
        if r.get("skipped"):
            s.append(f"| {r['dataset']} | skipped: {r['skipped']} |" + " |" * 7)
            continue
        z = r["z_rank"]
        t, w = r["targets"], r["twins"]
        nf = (r.get("null") or {}).get("fixed") or {}
        _, _, dd = _omni_cell(t)
        s.append(f"| {r['dataset']} | {r['n_targets']} | {_f(z.get('binary_g2'))} ({_f(r.get('stored_z_rank'))}) | "
                 f"{_f(z.get('dp_g2'))} ({z.get('dp_g2_n_used')}) | {_f(z.get('omnibus_chi2'))} "
                 f"({z.get('omnibus_chi2_n_used')}) | {_p(t.get('dp_nominal'))} / {_p(t.get('omnibus_boot_rej'))} / "
                 f"{_p(t.get('artefact_plausible'))} | {_p(w.get('dp_nominal'))} / {_p(w.get('omnibus_boot_rej'))} / "
                 f"{_p(w.get('artefact_plausible'))} | {_p(nf.get('dp_nominal'))} / {_p(nf.get('omnibus_boot_rej'))} | {dd} |")
    return "\n".join(s) + "\n"


def VERDICT(out):
    s = ["\n## Reading\n"]
    if out.get("msa"):
        for red in ("major_minor", "onehot"):
            for k in (3, 4):
                rr = [r for r in out["msa"] if r["config"].startswith(f"complete_case {red} k={k}")]
                if not rr:
                    continue
                pr, w = pooled(rr)
                ps, _ = pooled(rr, "selected")
                ea = sum((r.get("null") or {}).get("expected_artefact_calls", 0) for r in rr)
                s.append(f"- msa complete-case `{red}` k = {k}: {int(w):,} calls; dp confirmed "
                         f"{_p(pr.get('dp_confirmed'))}, artefact-plausible {_p(pr.get('artefact_plausible'))} "
                         f"(selected null {_p(ps.get('artefact_plausible'))}); merging alone predicts "
                         f"{ea:,.0f} calls ({_p(ea / w if w else None)}).")
    if out.get("msa_phylo"):
        for tr in sorted({r["treatment"] for r in out["msa_phylo"]}):
            for dn in ("real", "phylo_null_1"):
                for k in (3, 4):
                    rr = [r for r in out["msa_phylo"] if r["treatment"] == tr and r["data"] == dn and r["k"] == k]
                    if not rr:
                        continue
                    pr, w = pooled(rr)
                    s.append(f"- msa_phylo {dn} `{tr}` k = {k}: {int(w):,} calls; dp confirmed "
                             f"{_p(pr.get('dp_confirmed'))}, omnibus boot rej {_p(pr.get('omnibus_boot_rej'))}, "
                             f"artefact-plausible {_p(pr.get('artefact_plausible'))}.")
    # what the numbers say, computed (nothing here is typed in by hand)
    alln = [r for sec in ("msa", "msa_phylo") for r in out.get(sec, []) if r.get("null")]
    if alln:
        pf, _ = pooled(alln, "fixed")
        psel, _ = pooled(alln, "selected")
        pr, _ = pooled(alln)
        s.append(
            f"\n**1. verify is calibrated on these tables.** On pairwise-only tables matched to the "
            f"real hits (every list with a null arm, weighted by calls) the dominant-pair test "
            f"rejects at 0.05 in {_p(pf.get('dp_nominal'))} (fixed) and {_p(psel.get('dp_nominal'))} "
            f"(selected by the channel test) and the omnibus bootstrap in "
            f"{_p(pf.get('omnibus_boot_rej'))} / {_p(psel.get('omnibus_boot_rej'))}; on the same "
            f"hits' real tables the rates are {_p(pr.get('dp_nominal'))} and "
            f"{_p(pr.get('omnibus_boot_rej'))}. Bootstrap p NaN on "
            f"{sum((r.get('real') or {}).get('omnibus_n_boot_nan', 0) for sec in ('msa', 'msa_phylo') for r in out.get(sec, []))}"
            " real hits; omnibus unavailable on "
            f"{sum(((r.get('real') or {}).get('omnibus_status_counts') or {}).get('unavailable', 0) for sec in ('msa', 'msa_phylo') for r in out.get(sec, []))}.")
    ph = out.get("msa_phylo") or []
    if ph:
        def pool_of(dn, k):
            return pooled([r for r in ph if r["data"] == dn and r["treatment"] == "plain" and r["k"] == k])[0]
        r3, n3, r4, n4 = pool_of("real", 3), pool_of("phylo_null_1", 3), pool_of("real", 4), pool_of("phylo_null_1", 4)
        s.append(
            f"\n**2. Most k ≥ 3 calls are not the merge artefact, but verify does not separate "
            f"co-evolution from phylogeny.** On the cleaned alignments the omnibus rejects for "
            f"{_p(r3.get('omnibus_boot_rej'))} of the k = 3 and {_p(r4.get('omnibus_boot_rej'))} of the "
            f"k = 4 calls; on the AliSim phylogeny null, which has no co-evolution, for "
            f"{_p(n3.get('omnibus_boot_rej'))} and {_p(n4.get('omnibus_boot_rej'))} (dominant pair "
            f"confirmed: real {_p(r3.get('dp_confirmed'))} / {_p(r4.get('dp_confirmed'))}, null "
            f"{_p(n3.get('dp_confirmed'))} / {_p(n4.get('dp_confirmed'))}). A tree makes the letters of "
            "distant sites a mixture over clades, which is a genuine k-way term among the letters; "
            "verify confirms it like any other.")
    if out.get("msa"):
        s.append(
            "\n**3. P_art and verify answer different questions.** P_art is the chance that the "
            "data's own lower-order structure would produce the call through merging alone, so a "
            "hit with large P_art is no evidence by itself; verify asks whether the letters carry "
            "a k-way term at all. A hit can be both (a call merging would have produced, on letters "
            "that also have a k-way term), which is why the expected artefact share (E[artefact "
            "calls]) is larger than the artefact-plausible share at k = 3.")
    tq = [r for r in out.get("twins_q4d", []) if not r.get("skipped")]
    if tq:
        s.append(
            "\n**4. Q4d contact triples.** z_rank on the dominant-pair g2 / on the omnibus p "
            "against the binary g2: " + "; ".join(
                f"{r['dataset'].replace('fs_fam_', '')} {_f(r['z_rank'].get('dp_g2'))} / "
                f"{_f(r['z_rank'].get('omnibus_chi2'))} vs {_f(r['z_rank'].get('binary_g2'))}" for r in tq)
            + ". Families with z_rank > 1.645 on all three statistics: "
            + (", ".join(r["dataset"].replace("fs_fam_", "") for r in tq
                         if all((r["z_rank"].get(x) or -9) > 1.645 for x in ("binary_g2", "dp_g2", "omnibus_chi2")))
               or "none")
            + ". The binary and the merge-free statistics rank the same targets among the same "
              "twins, so a z_rank that holds on the dp or omnibus statistic is not the merge "
              "artefact.")
    return "\n".join(s) + "\n"


# =======================================================================================
def section_I_compare(old, new):
    """msa.py section I rows, old (stored at the start of M22) vs new (re-run)."""
    if not old or not new:
        return []
    out = []
    for r in new.get("records", []):
        if not r.get("verify"):
            continue
        o = [x for x in old.get("records", []) if all(x.get(kk) == r.get(kk) for kk in
                                                      ("dataset", "subset", "missing", "k", "reduction"))]
        out.append(dict(dataset=r["dataset"].replace("fs_fam_", ""), subset=r["subset"], missing=r["missing"],
                        k=r["k"], old=(o[0].get("verify") or {}) if o else {}, new=r["verify"]))
    return out


def provenance():
    def git(*a):
        try:
            return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except Exception:  # pragma: no cover
            return None
    return dict(git_head=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain")),
                python=platform.python_version(), numpy=np.__version__,
                omp_num_threads=os.environ.get("OMP_NUM_THREADS"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="msa,phylo,twins")
    ap.add_argument("--cap", type=int, default=None, help="verified hits per list (default 200, quick 20)")
    ap.add_argument("--n-boot", type=int, default=None, help="omnibus bootstrap tables (default 200, quick 50)")
    ap.add_argument("--null-draws", type=int, default=None, help="null tables per hit (default 20, quick 5)")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "6")))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--seed-phylo", type=int, default=20261217, help="msa_phylo.py's --seed")
    ap.add_argument("--msa-old", default=None,
                    help="msa.json before the re-run, for the section I comparison (default: git HEAD~ version "
                         "via `git show <rev>:validation/results/msa.json`, rev from --msa-old-rev)")
    ap.add_argument("--msa-old-rev", default="3de8829")
    ap.add_argument("--md-only", action="store_true")
    args = ap.parse_args(argv)
    q = args.quick
    args.cap = args.cap or (20 if q else 200)
    args.n_boot = args.n_boot or (50 if q else 200)
    args.null_draws = args.null_draws if args.null_draws is not None else (5 if q else 20)
    stem = os.path.join(RESULTS, "onehot_reread" + (".quick" if q else ""))
    if args.md_only:
        with open(stem + ".json") as f:
            out = json.load(f)
        write_json(stem + ".json", out)       # idempotent: per-hit field selection, layout
        with open(stem + ".md", "w") as f:
            f.write(render_md(out))
        return
    T0 = time.time()
    out = dict(quick=q, seed=args.seed, cap=args.cap, n_boot=args.n_boot, null_draws=args.null_draws,
               threads=args.threads, device="cpu")
    only = set(args.only.split(","))
    if "msa" in only:
        log("== msa")
        section_msa(args, out)
        # section I: old (before M22) vs new (this checkout's re-run of msa.py)
        old = None
        if args.msa_old:
            with open(args.msa_old) as f:
                old = json.load(f)
        else:
            try:
                fn = "msa.quick.json" if q else "msa.json"
                txt = subprocess.run(["git", "-C", REPO, "show", f"{args.msa_old_rev}:validation/results/{fn}"],
                                     capture_output=True, text=True, check=True).stdout
                old = json.loads(txt)
            except Exception as e:  # pragma: no cover
                log(f"  no old msa json: {e!r}")
        out["msa_section_I"] = section_I_compare(old, load_json("msa.quick.json" if q else "msa.json"))
    if "phylo" in only:
        log("== msa_phylo")
        section_phylo(args, out)
    if "twins" in only:
        log("== twins Q4d")
        section_twins(args, out)
    out["total_seconds"] = round(time.time() - T0, 1)
    out["provenance"] = provenance()
    os.makedirs(RESULTS, exist_ok=True)
    write_json(stem + ".json", out)
    with open(stem + ".md", "w") as f:
        f.write(render_md(jclean(out)))
    log(f"wrote {stem}.json/.md in {out['total_seconds']} s")


if __name__ == "__main__":
    main()
