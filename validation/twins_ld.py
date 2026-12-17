#!/usr/bin/env python
"""M7.10: k-twins matched on within-tuple LD (``twin_background(..., ld_match=...)``).

Run from the repository root:

    .venv/bin/python validation/twins_ld.py            # full  -> results/twins_ld.{json,md}
    .venv/bin/python validation/twins_ld.py --quick    # smaller sets -> results/twins_ld.quick.*

Investigation of docs/IMPLEMENTATION_PLAN.md §16.16, with its stop rule. Twins match geometry
and per-site MAF; on neutral coalescent data the k = 3 window hits carry less LD inside the
tuple than their twins, and 65-98 of 1,461 clumped hits survive pooled twin rescaling
(validation/results/twins.md Q3). Two opt-in matchers are tried:

  approach 1  ``ld_match="r2"``: |mean pairwise r² (twin) - mean pairwise r² (target)| <= tol
  approach 2  ``ld_match="margins"``: every pair's minor-allele-oriented r within tol of the
              target's (with the per-site MAF match: the pairwise tables, i.e. the (k-1)-way
              margins the k = 3 test conditions on)

Sections:
  G1 primary gate: neutral coalescent OOA_EUR (validation/coalescent.py generator), dense
     windows window(3, 30), clumped Bonferroni index hits, survivors of pooled twin rescaling
     per matcher / tolerance / shift range; shortfall, pooled lambda, per-hit F survivors.
  G2 the same on real 1000 Genomes EUR founders (subsampled to the simulated M): read as the
     number of tuples exceeding their local haplotype background.
  G3 calibration of the aggregate test on real nulls with and without ld_match (EUR founders
     cross-chromosome k = 3, coalescent window targets k = 3), and a check that ld_match=None
     is bit-identical to the default call.
  G4 power for planted 3-way terms inside LD (coalescent haplotypes + plant_loglinear at
     pre-specified window tuples; pairwise margins unchanged by the plant): planted tuples
     among the scan's index hits that survive twin rescaling, and the aggregate z_rank of the
     planted set as pre-specified targets.
  G5 compute cost (seconds per twins call).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import types
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, HERE)

import hgsse  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402
from hgsse import synth  # noqa: E402

import twins as TW  # noqa: E402

RESULTS = os.path.join(HERE, "results")
NOMINAL_MAX = 5          # primary gate: about the nominal number of survivors (0-5)


def log(msg):
    print(msg, flush=True)


def configs(quick):
    c = [("off (default)", {}),
         ("r2 tol 0.05", dict(ld_match="r2", ld_tol=0.05)),
         ("r2 tol 0.02", dict(ld_match="r2", ld_tol=0.02)),
         ("r2 tol 0.01", dict(ld_match="r2", ld_tol=0.01)),
         ("margins tol 0.3", dict(ld_match="margins", ld_tol=0.3)),
         ("margins tol 0.2", dict(ld_match="margins", ld_tol=0.2)),
         ("margins tol 0.1", dict(ld_match="margins", ld_tol=0.1)),
         ("margins tol 0.2, max_shift 1000", dict(ld_match="margins", ld_tol=0.2,
                                                  max_shift=1000))]
    if not quick:
        c += [("off, max_shift 1000", dict(max_shift=1000)),
              ("margins tol 0.1, max_shift 1000", dict(ld_match="margins", ld_tol=0.1,
                                                       max_shift=1000))]
    return c


def gate_rows(ds, X, h, idx, n_eval, cfgs, k=3):
    cols = np.asarray(h.columns)[idx]
    loci = np.asarray(h.loci)[idx]
    r2_hit = TW.r2_tuples(X, loci)
    rows = []
    for name, kw in cfgs:
        t0 = time.time()
        tr = TW.tb(ds, cols, 8, blocks=(k,), selected=True, **kw)
        secs = time.time() - t0
        st = TW.rescale_stats(tr, n_eval)
        st.pop("survive_rescaled_mask", None)
        st.pop("survive_f_mask", None)
        tl = np.where(tr.twin_columns >= 0, tr.twin_columns // ds.c, -1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r2_tw = np.nanmean(np.stack([TW.r2_tuples(X, tl[:, j, :]) for j in range(8)], 1), 1)
        # pooled rescaling applies to every hit, including those without twins
        n_all = None
        if st["lambda_q95"] is not None:
            lp = cal.gc_adjust_log10_p(tr.target_g2, st["lambda_q95"])
            n_all = int(np.sum(cal.bonferroni_log10(lp, n_eval) <= TW.LOG05))
        st["n_survive_rescaled_all"] = n_all
        rec = dict(config=name, params=kw, n_index=int(idx.size), **st,
                   frac_widened=float(np.mean(tr.widen_level > 0)),
                   r2_hits=TW._r(np.nanmean(r2_hit), 4), r2_twins=TW._r(np.nanmean(r2_tw), 4),
                   seconds=round(secs, 2),
                   passes=bool(n_all is not None and n_all <= NOMINAL_MAX))
        rows.append(rec)
        log(f"  {name:36s} found {st['mean_twins_found']:.2f} short {st['frac_short']:.3f} "
            f"λq95 {TW._fmt(st['lambda_q95'])} survivors {n_all} (with twins "
            f"{st['n_survive_rescaled']}) "
            f"F {st['n_survive_f']} r2 hit/twin {rec['r2_hits']}/{rec['r2_twins']} {secs:.1f}s")
    return rows


def scan_hits(ds, args, W=30, k=3):
    a = types.SimpleNamespace(top_k=args.top_k, threads=args.threads, device=args.device)
    r, h, idx, res = TW.scan_arm(ds, hgsse.Topology.window(k, W), a, local_null=False)
    return r, h, idx


def g1_g2(ctx, args):
    out = {}
    sim, hd = ctx["sim"], ctx["human"]
    Xs = sim["H"][sim["hap_pop"] == "EUR"]
    rng = np.random.default_rng(args.seed + 3)            # same subsample as twins.py Q3
    n_ind = Xs.shape[0] // 2
    mF = TW.human_mask(hd, "EUR_F")
    inds = np.unique(hd["individual"][mF])
    pick = np.sort(rng.choice(inds, size=min(n_ind, inds.size), replace=False))
    Xr = hd["H"][np.isin(hd["individual"], pick)]
    for key, X, n1 in (("g1", Xs, sim["n1"]), ("g2", Xr, hd["n1"])):
        if key == "g2" and args.quick:
            continue
        Xp = TW.pad_chr(X, n1)
        ds = TW.dset(Xp)
        r, h, idx = scan_hits(ds, args)
        log(f"[{key.upper()}] {'coalescent OOA_EUR' if key == 'g1' else 'real EUR founders'}: "
            f"M={ds.M}, {r['n_index']} clumped index hits of {r['n_bonf']} Bonferroni, "
            f"n_evaluated {r['n_evaluated']:,}")
        rows = gate_rows(ds, Xp, h, idx, r["n_evaluated"], configs(args.quick))
        out[key] = dict(data="coalescent OOA_EUR (neutral)" if key == "g1"
                        else "1000G EUR founders (subsampled to the simulated M)",
                        M=int(ds.M), topology="window(k=3,W=30)", scan=r, rows=rows)
    return out


G1B_CONFIGS = ("off (default)", "r2 tol 0.05", "margins tol 0.3", "margins tol 0.2",
               "margins tol 0.2, max_shift 1000")


def g1b(ctx, args):
    """The primary gate on independent coalescent replicates (seeds 1-3 of the cached
    OOA simulations), for a few configs: is the pass robust or tuned to one sample?"""
    import coalescent
    cf = [c for c in configs(False) if c[0] in G1B_CONFIGS]
    reps = []
    for seed in ((1,) if args.quick else (1, 2, 3)):
        sim = coalescent.build_model("OOA", 5000, 5.0e6, seed, log)
        n1 = int((sim["chrom"] == "chrA").sum())
        Xs = sim["H"][sim["hap_pop"] == "EUR"]
        Xp = TW.pad_chr(Xs, n1)
        ds = TW.dset(Xp)
        r, h, idx = scan_hits(ds, args)
        log(f"[G1b] coalescent OOA_EUR seed {seed}: {r['n_index']} clumped index hits")
        rows = gate_rows(ds, Xp, h, idx, r["n_evaluated"], cf)
        reps.append(dict(seed=seed, M=int(ds.M), scan=r, rows=rows))
    return reps


def g3(ctx, args):
    """Aggregate-test calibration with ld_match on real nulls (random pre-specified targets)."""
    hd, sim = ctx["human"], ctx["sim"]
    ns = 60 if args.quick else args.n_sets
    recs = []
    X = hd["H"][TW.human_mask(hd, "EUR_F")]
    ds = TW.dset(TW.pad_chr(X, hd["n1"]))
    # bit-identity of ld_match=None with the default call
    rng = np.random.default_rng(1)
    T = TW.draw_identifiable(ds, TW.gen_cross(hd["n1"], hd["n2"], 3), 200, rng)
    a = TW.tb(ds, T, 8, blocks=(1, 2), block_shift="independent", seed=7)
    b = TW.tb(ds, T, 8, blocks=(1, 2), block_shift="independent", seed=7, ld_match=None)
    identical = bool(np.array_equal(a.twin_columns, b.twin_columns)
                     and np.array_equal(np.nan_to_num(a.twin_g2), np.nan_to_num(b.twin_g2))
                     and a.aggregate["z_rank"] == b.aggregate["z_rank"])
    variants = [("off", {}), ("r2 tol 0.05", dict(ld_match="r2", ld_tol=0.05)),
                ("margins tol 0.2", dict(ld_match="margins", ld_tol=0.2))]
    designs = [("human_EUR_F_cross", "1000G EUR founders chr21 x chr22 (blocks 1+2)", ds,
                TW.gen_cross(hd["n1"], hd["n2"], 3), (1, 2), "independent", 13)]
    Xs = sim["H"][sim["hap_pop"] == "EUR"]
    dss = TW.dset(TW.pad_chr(Xs, sim["n1"]))
    segs = [(0, sim["n1"]), (sim["n1"] + TW.PAD, Xs.shape[1] - sim["n1"])]
    designs.append(("sim_OOA_EUR_window", "coalescent OOA_EUR, window(3, 30) targets", dss,
                    TW.gen_window(segs, 3, 30), (3,), "joint", 42))
    for regime, desc, d, gen, blocks, bs, seed in designs:
        for name, kw in variants:
            res = TW.calib(d, gen, n_sets=ns, n_targets=args.n_targets, seed=seed,
                           blocks=blocks, block_shift=bs, twin_kw=kw)
            res.pop("z_raw", None)
            rec = dict(regime=regime, data=desc, k=3, variant=name, params=kw, **res)
            recs.append(rec)
            zr = res["z_rank"]
            log(f"[G3] {regime:20s} {name:16s} z_rank {zr.get('mean', float('nan')):+.3f}/"
                f"{zr.get('sd', float('nan')):.3f}/{zr.get('rej05')} {zr.get('binom95')} found "
                f"{res['mean_twins_found']:.2f} {res['seconds']}s")
    return dict(ld_match_none_identical=identical, n_sets=ns, n_targets=args.n_targets,
                records=recs)


def plant_sites(ds, X, rng, n, W=30, min_gap=60, min_maf=0.1, min_cell=5):
    """n window(3, W) tuples of common sites whose 2^3 table has every cell >= min_cell (so
    a 3-way term can be planted with the pairwise margins fixed; most window tuples inside LD
    have empty haplotype cells), at least min_gap loci apart."""
    from hgsse._native import core
    maf = np.minimum(ds.col_freq, 1 - ds.col_freq)
    ok = (np.asarray(ds.col_valid) != 0) & (maf >= min_maf)
    L = ds.L
    cand = np.flatnonzero(ok[: L - W])
    s = rng.choice(cand, size=200 * n)
    offs = np.sort(np.stack([rng.choice(np.arange(1, W + 1), 2, replace=False)
                             for _ in range(s.size)]), axis=1)
    T = np.stack([s, s + offs[:, 0], s + offs[:, 1]], axis=1)
    T = T[ok[T].all(axis=1)]
    tab = np.asarray(core().annotate_columns(ds.bits, np.ascontiguousarray(T), False,
                                             0)["table"])
    T = T[tab.reshape(T.shape[0], -1).min(axis=1) >= min_cell]
    T = T[np.argsort(T[:, 0], kind="stable")]
    out, last = [], -10 ** 9
    for t in T:
        if t[0] - last < min_gap:
            continue
        out.append(t)
        last = t[0]
    out = np.array(out)
    return out[np.sort(rng.choice(len(out), size=min(n, len(out)), replace=False))]


def g4(ctx, args, g1_lambdas):
    """Planted 3-way terms inside LD: n window tuples with a full 2^3 table get a log-linear
    3-way term (pairwise margins fixed); per config: the aggregate z_rank of the planted set
    as pre-specified targets, how many planted tuples beat all their own twins, the per-tuple
    F(1, n) test at 5 %, and Bonferroni survival after rescaling by the pooled λq95 of the
    neutral index hits' twins (G1, same config). The same tuples without a plant are the
    null control."""
    sim = ctx["sim"]
    Xs = sim["H"][sim["hap_pop"] == "EUR"]
    X0 = TW.pad_chr(Xs, sim["n1"])
    ds0 = TW.dset(X0)
    rng = np.random.default_rng(args.seed + 44)
    n_plant = 20 if args.quick else 60
    P = plant_sites(ds0, X0, rng, n_plant)
    n_eval = int(out_g1_n_eval(ctx))
    arms = [("no plant (null control)", 0.0)] + [(f"plant λ = {x}", x)
                                               for x in args.plant_lambdas]
    res = []
    for arm, lam in arms:
        Xp = X0.copy()
        realized = []
        if lam > 0:
            for t in P:
                _, tr = synth.plant_loglinear(Xp, tuple(int(x) for x in t), lam, rng,
                                              inplace=True)
                realized.append(float(tr.realized))
        ds = TW.dset(Xp) if lam > 0 else ds0
        rows = []
        for name, kw in configs(True):
            ta = TW.tb(ds, P, 8, units="loci", blocks=(3,), selected=False, **kw)
            nf = ta.n_found
            beat = int(np.sum((nf > 0) & (ta.rank == nf) & ta.used))
            f05 = int(np.sum(ta.used & (ta.log10_p_f <= math.log10(0.05))))
            lam_g1 = g1_lambdas.get(name)
            lp = cal.gc_adjust_log10_p(ta.target_g2, lam_g1) if lam_g1 else None
            surv = (None if lp is None
                    else int(np.sum(cal.bonferroni_log10(lp, n_eval) <= TW.LOG05)))
            rows.append(dict(config=name, params=kw, z_rank=ta.aggregate["z_rank"],
                             twins_found=float(nf.mean()), n_used=int(ta.used.sum()),
                             beat_all_twins=beat, f_test_05=f05,
                             lambda_q95_g1=lam_g1, bonferroni_after_rescaling=surv,
                             median_target_g2=float(np.median(ta.target_g2))))
            log(f"[G4] {arm:24s} {name:36s} z_rank {ta.aggregate['z_rank']:+.2f} found "
                f"{nf.mean():.2f} beat-all {beat} F<.05 {f05} rescaled-Bonf {surv} "
                f"(median g2 {np.median(ta.target_g2):.1f})")
        res.append(dict(arm=arm, plant_lambda=lam,
                        realized_lambda_median=(float(np.nanmedian(realized)) if realized
                                                else None), rows=rows))
    return dict(n_planted=int(len(P)), n_evaluated=n_eval, arms=res)


def out_g1_n_eval(ctx):
    return ctx.get("g1_n_eval", 4332020)


def g5(out):
    """Compute cost from G1: seconds per twins call by config (1,461 targets x 8 twins)."""
    rows = out.get("g1", {}).get("rows", [])
    return [dict(config=r["config"], seconds=r["seconds"], n_targets=r["n_index"]) for r in rows]


# =======================================================================================
def provenance():
    return TW.provenance()


def f_(x, nd=2):
    return TW.f_(x, nd)


def write_md(out, path):
    s = ["# M7.10: k-twins matched on within-tuple LD\n"]
    m = out["meta"]
    s.append(f"Generated by `validation/twins_ld.py{' --quick' if m['quick'] else ''}` "
             f"(engine {str(m['provenance'].get('git_head'))[:9]}; device {m['device']}). "
             "Investigation of IMPLEMENTATION_PLAN §16.16 with its stop rule. Matchers (opt-in "
             "parameters of `twin_background`): **approach 1** `ld_match=\"r2\"` — the twin's mean "
             "pairwise r² within `ld_tol` of the target's; **approach 2** `ld_match=\"margins\"` — "
             "every pair's minor-allele-oriented r within `ld_tol` (with the per-site MAF match "
             "this matches the pairwise tables, the (k−1)-way margins of a k = 3 test). Pairs are "
             "the site pairs inside each shifted unit (their lag is preserved by the shift); "
             "`ld_tol` is not relaxed by widening. Approach 3 (model-based local null) is "
             "assessed in writing only (see the plan).\n")
    for key, title in (("g1", "G1. Primary gate: neutral coalescent, window(3, 30)"),
                       ("g2", "G2. Real EUR founders, window(3, 30) (reading, not a gate)")):
        g = out.get(key)
        if not g:
            continue
        sc = g["scan"]
        s.append(f"\n## {title}\n")
        s.append(f"{g['data']}, M = {g['M']}: {f_(sc['n_index'])} clumped index hits of "
                 f"{f_(sc['n_bonf'])} Bonferroni hits (n_evaluated {f_(sc['n_evaluated'])}). "
                 f"Survivors = index hits still Bonferroni-significant after dividing g2 by the "
                 f"pooled twin λq95 (counted over all index hits, and over the hits that "
                 f"have twins); `F` = per-hit F(1, n) test against its own twins. "
                 + (f"Gate: survivors ≤ {NOMINAL_MAX} (about the nominal number).\n"
                    if key == "g1" else "\n"))
        rows = []
        for r in g["rows"]:
            rows.append([r["config"], f_(r["mean_twins_found"]), f_(100 * r["frac_short"], 1) + " %",
                         f_(100 * r["frac_widened"], 0) + " %", f_(r["lambda_q95"]),
                         f_(r["n_survive_rescaled_all"]), f_(r["n_survive_rescaled"]),
                         f_(r["n_survive_f"]),
                         f"{f_(r['r2_hits'], 3)} / {f_(r['r2_twins'], 3)}", f_(r["seconds"], 1),
                         ("✓" if r["passes"] else "✗") if key == "g1" else ""])
        s.append(TW.table(["twin config", "twins found", "short (< 8)", "widened",
                           "pooled twin λq95", "survivors rescaled (all hits)",
                           "survivors rescaled (hits with twins)", "survivors F",
                           "mean r² hits / twins", "seconds", "gate" if key == "g1" else ""],
                          rows))
    reps = out.get("g1b")
    if reps:
        s.append("\n## G1b. The primary gate on independent coalescent replicates\n")
        s.append("Seeds 1–3 of the cached OOA simulations (same model and filters as G1, seed "
                 "0), EUR haplotypes, window(3, 30); survivors of pooled rescaling over all "
                 "index hits / % of hits short of 8 twins / pooled twin λq95.\n")
        names = [r["config"] for r in reps[0]["rows"]]
        rows = []
        for nm in names:
            cells = []
            for rep in reps:
                r = next(x for x in rep["rows"] if x["config"] == nm)
                cells.append(f"{f_(r['n_survive_rescaled_all'])} / "
                             f"{f_(100 * r['frac_short'], 1)} % / {f_(r['lambda_q95'])}"
                             + ("" if r["passes"] else " ✗"))
            rows.append([nm] + cells)
        s.append(TW.table(["twin config"] + [f"seed {rep['seed']} ({f_(rep['scan']['n_index'])} "
                                             "index hits)" for rep in reps], rows))
    g = out.get("g3")
    if g:
        s.append("\n## G3. Aggregate-test calibration on real nulls with and without ld_match\n")
        s.append(f"Random pre-specified target sets ({g['n_sets']} sets × {g['n_targets']} "
                 "targets, as twins.md Q1); cells: z_rank mean / sd / one-sided 5 % rejections "
                 "[binomial 95 % range]. `ld_match=None` is bit-identical to the default call: "
                 f"**{'yes' if g['ld_match_none_identical'] else 'NO'}**.\n")
        rows = []
        for r in g["records"]:
            z = r["z_rank"]
            rows.append([r["regime"], r["variant"], f_(r["mean_twins_found"]),
                         f"{f_(z.get('mean'))} / {f_(z.get('sd'))} / {z.get('rej05')} "
                         f"[{z['binom95'][0]}–{z['binom95'][1]}]" + ("" if z.get("gate") else " ✗"),
                         f_(r["pooled_lambda_q95_median"])])
        s.append(TW.table(["regime", "ld_match", "twins found", "z_rank", "pooled twin λq95"],
                          rows))
    g = out.get("g4")
    if g:
        s.append("\n## G4. Power: planted 3-way terms inside LD\n")
        s.append(f"{g['n_planted']} window(3, 30) tuples of common sites (MAF ≥ 0.1, every cell of "
                 "the 2^3 table ≥ 5, ≥ 60 loci apart) on the coalescent EUR haplotypes; a 3-way "
                 "log-linear term is planted with `plant_loglinear` (pairwise margins fixed, so the "
                 "LD the matchers see is unchanged). The tuples are tested as pre-specified "
                 "targets: `z_rank` = aggregate test of the set; `beat all` = tuples above all "
                 "their twins; `F < 0.05` = per-tuple F(1, n) test; `rescaled Bonf.` = tuples "
                 "significant after Bonferroni over the scan's "
                 f"{f_(g['n_evaluated'])} candidates when g2 is divided by the pooled λq95 of the "
                 "G1 index hits' twins under the same config (the rescaling a scan hit gets). The "
                 "first block is the null control (same tuples, no plant).\n")
        rows = []
        for a in g["arms"]:
            for r in a["rows"]:
                rows.append([a["arm"] + (f" (realised {f_(a['realized_lambda_median'])})"
                                         if a.get("realized_lambda_median") else ""),
                             r["config"], f_(r["median_target_g2"], 1), f_(r["twins_found"]),
                             f_(r["z_rank"]), f"{r['beat_all_twins']}", f"{r['f_test_05']}",
                             f"{r['bonferroni_after_rescaling']}"])
        s.append(TW.table(["arm", "twin config", "median g2", "twins found", "z_rank",
                           "beat all", "F < 0.05", "rescaled Bonf."], rows))
    s.append("\n## Verdict\n")
    s.append(verdict(out))
    with open(path, "w") as f:
        f.write("\n".join(s) + "\n")


def verdict(out):
    g1 = out.get("g1", {}).get("rows", [])
    if not g1:
        return "n/a"
    reps = out.get("g1b") or []
    base = g1[0]
    lines = [f"Without LD matching {base['n_survive_rescaled_all']} of {base['n_index']} neutral "
             f"index hits survive pooled twin rescaling on the gate sample (G1, seed 0; gate "
             f"≤ {NOMINAL_MAX})"
             + (", and " + ", ".join(
                 f"{next(x for x in r['rows'] if x['config'] == base['config'])['n_survive_rescaled_all']}"
                 f" of {r['n_index'] if 'n_index' in r else r['scan']['n_index']}"
                 for r in reps) + " on the replicates (G1b)" if reps else "") + "."]
    robust = []
    for a, nm in (("r2", "Approach 1 (mean r²)"), ("margins", "Approach 2 (pairwise margins)")):
        rs = [r for r in g1 if r["params"].get("ld_match") == a]
        if not rs:
            continue
        best = min(rs, key=lambda r: (r["n_survive_rescaled_all"], r["frac_short"]))
        ok = [r for r in rs if r["passes"]]
        txt = (f"{nm}: fewest survivors on the gate sample {best['n_survive_rescaled_all']} "
               f"({best['config']}; {f_(best['mean_twins_found'])} twins found, "
               f"{f_(100 * best['frac_short'], 1)} % of hits short of 8, pooled λq95 "
               f"{f_(best['lambda_q95'])})")
        if ok:
            txt += "; passing the gate on the gate sample: " + ", ".join(
                f"{r['config']} ({r['n_survive_rescaled_all']} survivors, "
                f"{f_(100 * r['frac_short'], 1)} % short)" for r in ok)
        for r in ok:
            rr = [next((x for x in rep["rows"] if x["config"] == r["config"]), None)
                  for rep in reps]
            rr = [x for x in rr if x is not None]
            if rr:
                txt += (f"; {r['config']} on the replicates: "
                        + ", ".join(str(x["n_survive_rescaled_all"]) for x in rr) + " survivors")
                if all(x["passes"] for x in rr):
                    robust.append(r["config"])
        lines.append(txt + ".")
    if robust:
        lines.append("**Passes the primary gate on every replicate: " + ", ".join(robust)
                     + ".**")
    else:
        lines.append("**No configuration passes the primary gate on the independent replicates** "
                     "(stop rule: negative result; LD matching lowers the survivors but twins "
                     "remain documented as not a null inside LD).")
    return " ".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-sets", type=int, default=200)
    ap.add_argument("--n-targets", type=int, default=200)
    ap.add_argument("--top-k", type=int, default=20000)
    ap.add_argument("--plant-lambdas", type=float, nargs="+", default=[0.2, 0.35])
    ap.add_argument("--only", default=None, help="comma list of g1g2,g1b,g3,g4")
    ap.add_argument("--md-only", action="store_true")
    args = ap.parse_args(argv)
    stem = os.path.join(RESULTS, "twins_ld" + (".quick" if args.quick else ""))
    if args.md_only:
        with open(stem + ".json") as f:
            write_md(json.load(f), stem + ".md")
        return
    T0 = time.time()
    ctx = dict(human=TW.human_data(5000), sim=TW.sim_data(False))
    secs = ["g1g2", "g1b", "g3", "g4"]
    if args.only:
        secs = [x for x in secs if x in args.only.split(",")]
    out = {}
    if args.only and os.path.exists(stem + ".json"):
        with open(stem + ".json") as f:
            out = json.load(f)
    timing = dict(out.get("meta", {}).get("section_seconds", {}))
    for sname in secs:
        t0 = time.time()
        if sname == "g1g2":
            out.update(g1_g2(ctx, args))
            out["g5"] = g5(out)
        elif sname == "g1b":
            out["g1b"] = g1b(ctx, args)
        elif sname == "g3":
            out["g3"] = g3(ctx, args)
        else:
            g1 = out.get("g1", {})
            ctx["g1_n_eval"] = g1.get("scan", {}).get("n_evaluated", 4332020)
            lams = {r["config"]: r["lambda_q95"] for r in g1.get("rows", [])}
            out["g4"] = g4(ctx, args, lams)
        timing[sname] = round(time.time() - t0, 1)
        log(f"== {sname} done in {timing[sname]} s")
    out["meta"] = dict(regime="twins_ld", script="validation/twins_ld.py", argv=sys.argv[1:],
                       quick=args.quick, device=args.device, threads=args.threads,
                       seed=args.seed, n_sets=args.n_sets, n_targets=args.n_targets,
                       top_k=args.top_k, plant_lambdas=args.plant_lambdas,
                       nominal_max=NOMINAL_MAX, section_seconds=timing,
                       total_seconds_this_invocation=round(time.time() - T0, 1),
                       provenance=provenance())
    clean = cal._clean_json(out)
    os.makedirs(RESULTS, exist_ok=True)
    with open(stem + ".json", "w") as f:
        json.dump(clean, f, indent=1)
    write_md(clean, stem + ".md")
    log(f"wrote {stem}.json / .md in {time.time() - T0:.1f} s")


if __name__ == "__main__":
    main()
