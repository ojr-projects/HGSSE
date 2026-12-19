#!/usr/bin/env python
"""M8b gates (plan §17, M8b progress log): the allocator's cost model for long windows and
the far-split gap under sample strata.

Run from the repository root:

    .venv/bin/python validation/allocator_cost.py                  # all parts
    .venv/bin/python validation/allocator_cost.py --part time      # gate 1 (synthetic time)
    .venv/bin/python validation/allocator_cost.py --part gap       # gate 4 (split gap)
    .venv/bin/python validation/allocator_cost.py --md-only        # rewrite the .md

Output: validation/results/allocator_cost.{json,md}.

Gate 1 (time). Synthetic haplotypes: the msprime out-of-Africa simulation of
``validation/coalescent.py`` (cache file coalescent_OOA_5000_s0.npz: 2,744 haplotypes of
four populations, 2 × 5,000 SNVs; dense LD windows retain thousands of hits, as on real
data). Modes: plain top-K, sample strata (the
four population labels) and complete-case (3 % missing). Orders k = 2-4, families window
and split. Budgets are "equivalents": the planner's only time scale is ``bench_seconds``
(default 0.1 s), so a budget B at ``bench_seconds = 0.1 · s`` is the plan of budget B / s
at the default; s = 0.25 (budgets 2.5 / 7.5 / 30 / 150 s = 10 s / 30 s / 2 min / 10 min
equivalents) keeps the gate affordable. Each plan is built twice from the same data: the
M8 cost model (affine fit on the window ladder only; pooled split gap) and the M8b model
(long-window curve; within-stratum split gap), then executed (``stop_at_budget=False``).
The plan total is compared with its estimate (warm-up adjusted as in
``validation/allocator.py``). The GPU arm (plain, strata) checks the GPU model on the
same designs (its cost model is unchanged by M8b).

Gate 4 (split gap). (a) Synthetic: two strata with different LD decay (Markov chains with
lag-1 correlation exp(-1/4) and exp(-1/40), allele frequencies drifted apart with
Fst 0.1, so the pooled data carry between-stratum LD at every distance), sizes 600 / 600
and 900 / 300: pooled vs within-stratum decay (size-weighted, per stratum, max), the
plan's split gap and split candidates with ``split_gap="pooled"`` vs "auto", and the
plan-significant far-split hits when the plans run (k >= 3 tuples of a Markov chain are an
exact null within a stratum; k = 2 far pairs carry the chain's residual LD rho^h). (b) The
1000 Genomes founders with super-population strata (the ``validation/allocator.py`` slice):
the same comparison at 2 min on ``device="auto"``, false positives = cross-chromosome
far-split hits.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, HERE)

import hgsse  # noqa: E402
from hgsse import allocator as A  # noqa: E402
from hgsse import scan_cuda  # noqa: E402
from hgsse import synth as S  # noqa: E402
from hgsse import tuner as T  # noqa: E402
from hgsse.scan import DeviceFallbackWarning  # noqa: E402

RESULTS = os.path.join(HERE, "results")
TOL = {"cpu": dict(factor=2.0, short=0.1, slack=0.05),
       "cuda": dict(factor=1.5, short=0.25, slack=0.1)}


def log(msg):
    print(msg, flush=True)


def planner(ds, device, threads, bench_seconds, model, orders=(2, 3, 4),
            families=("window", "split"), strata=None, seed=0, n_power=500):
    kw = A._planner_kwargs(orders, families, None, device, 0.05, "union", None,
                           A.DEFAULT_EPS_CAP, 5.0, "median", strata,
                           20 if strata is not None else None, "common", None, None,
                           "sample", 20000, n_power, True, threads, seed, "testable",
                           A.DEFAULT_RETAIN_FACTOR, bench_seconds,
                           "auto" if model == "new" else "pooled")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", A.PlanWarning)
        pl = A._Planner(ds, **kw)
    pl.long_windows = model == "new"
    return pl


def run_plan(plan, ds, threads):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", A.PlanWarning)
        warnings.simplefilter("ignore", DeviceFallbackWarning)
        res = plan.run(ds, stop_at_budget=False, n_threads=threads)
    est_adj = plan.est_seconds - plan.gpu_warmup_seconds + res.gpu_warmup_seconds
    scans = []
    for r in res.scans:
        s = plan[r["name"]]
        scans.append(dict(name=r["name"], k=r["k"], family=r["family"], device=r["device"],
                          W=s.profile.params.get("W"), candidates=int(s.candidates),
                          est=r["est_seconds"], actual=r["actual_seconds"],
                          ratio=r["actual_seconds"] / max(r["est_seconds"], 1e-9)))
    return res, dict(est=plan.est_seconds, est_adj=est_adj, actual=res.seconds,
                     ratio=res.seconds / max(est_adj, 1e-12),
                     budget=plan.budget_seconds, n_scans=len(plan.scans), scans=scans,
                     plan_seconds=plan.plan_seconds)


def load_coalescent(quick):
    """The msprime out-of-Africa simulation of ``validation/coalescent.py`` (American
    admixture model: AFR / EUR / ASIA / ADMIX haplotypes; two independent 'chromosomes'
    chrA / chrB with recombination hotspots), from validation/cache (read-only)."""
    n = 1500 if quick else 5000
    path = os.path.join(HERE, "cache", f"coalescent_OOA_{n}_s0.npz")
    z = np.load(path, allow_pickle=False)
    H = np.unpackbits(z["haps_packed"], axis=1, count=int(z["n_snps"]))
    return dict(H=np.ascontiguousarray(H), chrom=z["chrom"].astype(str),
                hap_pop=z["hap_pop"].astype(str), path=os.path.relpath(path, REPO))


# ---------------------------------------------------------------------------------------
# Gate 1
# ---------------------------------------------------------------------------------------
def gate_time(args):
    sc = args.scale
    budgets_eq = [10.0, 30.0, 120.0, 600.0] if not args.quick else [10.0, 60.0]
    co = load_coalescent(args.quick)
    X, labels = co["H"], co["hap_pop"]
    M, L = X.shape
    ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=0.0)
    Xm = X.astype(np.int16)
    Xm[np.random.default_rng(1).random(X.shape) < 0.03] = -1
    ds_cc = hgsse.Dataset.from_numpy(Xm, alphabet="binary", missing="complete_case")
    arms = [("cpu", "plain", ds, None), ("cpu", "strata", ds, labels),
            ("cpu", "complete-case", ds_cc, None)]
    if scan_cuda.cuda_usable() and not args.no_gpu:
        arms += [("cuda", "plain", ds, None), ("cuda", "strata", ds, labels)]
    arms = [a for a in arms if a[0] in args.devices.split(",")]
    rows = []
    for dev, mode, d, strata in arms:
        for model in ("old", "new"):
            t0 = time.time()
            pl = planner(d, dev, args.threads, 0.1 * sc, model, strata=strata,
                         seed=args.seed)
            for beq in budgets_eq:
                B = beq * sc
                plan = pl.allocate(B)
                res, rec = run_plan(plan, d, args.threads)
                t = TOL[dev]
                rec.update(device=dev, mode=mode, model=model, budget_eq=beq,
                           ok_15=1 / 1.5 <= rec["ratio"] <= 1.5,
                           ok_2=1 / 2.0 <= rec["ratio"] <= 2.0,
                           ok_dev=(abs(rec["actual"] - rec["est_adj"]) <= t["slack"]
                                   if max(rec["actual"], rec["est_adj"]) < t["short"] else
                                   1 / t["factor"] <= rec["ratio"] <= t["factor"]))
                rows.append(rec)
                log(f"[{dev} {mode} {model} {beq:g}s-eq] est {rec['est_adj']:.2f} actual "
                    f"{rec['actual']:.2f} ratio {rec['ratio']:.2f}; scans "
                    + ", ".join(f"{s['name']} {s['est']:.2f}->{s['actual']:.2f}"
                                for s in rec["scans"]))
            cm = {d_: {k_: dict(v) for k_, v in x.items()} for d_, x in plan.cost_model.items()}
            rows[-1]["cost_model"] = cm
            log(f"  ({time.time() - t0:.0f} s)")
    return dict(M=M, L=L, scale=sc, budgets_equivalent=budgets_eq,
                bench_seconds=0.1 * sc, rows=rows,
                data=f"coalescent out-of-Africa simulation ({co['path']}; strata = the four "
                     "population labels)")


# ---------------------------------------------------------------------------------------
# Gate 4
# ---------------------------------------------------------------------------------------
def two_decay_data(sizes, block_lengths, L, seed, n_founders=6, flip=0.02):
    """Strata with different LD decay: within stratum s the samples copy one of
    ``n_founders`` stratum-specific founder haplotypes per block of ``block_lengths[s]``
    loci (independent picks between blocks, ``flip`` mutation noise), so LD extends over
    about one block; founder allele frequencies drift between strata (Fst 0.1), so the
    pooled data carry between-stratum LD at every distance."""
    rng = np.random.default_rng(seed)
    p = S.draw_freqs(L, (0.2, 0.5), rng)
    fst = 0.1
    a, b = p * (1 - fst) / fst, (1 - p) * (1 - fst) / fst
    parts, labels = [], []
    for i, (m, B) in enumerate(zip(sizes, block_lengths)):
        f = np.clip(rng.beta(a, b), 0.05, 0.95)
        F = (rng.random((n_founders, L)) < f).astype(np.uint8)
        X = np.empty((m, L), dtype=np.uint8)
        start = int(rng.integers(0, B))
        edges = [0] + list(range(start, L, B)) + [L]
        for lo, hi in zip(edges[:-1], edges[1:]):
            if hi > lo:
                X[:, lo:hi] = F[rng.integers(0, n_founders, m), lo:hi]
        X ^= (rng.random((m, L)) < flip).astype(np.uint8)
        parts.append(X)
        labels += [f"pop{i}_block{B}"] * m
    return np.vstack(parts), np.array(labels)


def gap_compare(ds, strata, device, budget, threads, seed, chrom=None, run=True,
                n_power=500, orders=None):
    out = {}
    ld = T.ld_decay(ds, seed=seed)
    lw = T.ld_decay_within_strata(ds, strata, min_stratum_size=20, seed=seed)
    out["decay"] = dict(pooled=ld["decay_length"], pooled_reached=ld["reached"],
                        within=lw["decay_length"], within_reached=lw["reached"],
                        max_stratum=lw["max_stratum_decay"], per_stratum=lw["per_stratum"])
    for gap in ("pooled", "auto"):
        kw = A._planner_kwargs(orders, ("window", "split", "dilated"), None, device, 0.05,
                               "union", None, A.DEFAULT_EPS_CAP, 5.0, "median", strata, 20,
                               "common", None, None, "sample", 20000, n_power, True,
                               threads, seed, "testable", A.DEFAULT_RETAIN_FACTOR, 0.1, gap)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", A.PlanWarning)
            pl = A._Planner(ds, **kw)
            plan = pl.allocate(budget)
        splits = [s for s in plan.scans if s.key[1] == "split"]
        # every split configuration of the grid at the gap (the plan picks among them)
        grid = {k: v for k, v in pl.ladders.items() if k[1] == "split"}
        rec = dict(gap_min=pl.decay + 1, split_gap=gap,
                   plan_split_scans=[s.name for s in splits],
                   plan_split_candidates=int(sum(s.candidates for s in splits)),
                   plan_split_testable=float(sum(s.testable_est for s in splits)),
                   grid_split_max_candidates={A._key_label(k): int(max(c.candidates
                                                                       for c in v))
                                              for k, v in grid.items()},
                   plan_scans=[s.name for s in plan.scans], est_seconds=plan.est_seconds,
                   n_tests_est=plan.n_tests_est)
        if run:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = plan.run(ds, stop_at_budget=False, n_threads=threads)
            h = res.hits
            fam = np.array(list(h["family"]))
            sig = np.asarray(h["significant"], bool)
            msk = sig & (fam == "split")
            rec["far_split_significant"] = int(msk.sum())
            by_k = {}
            for j in np.flatnonzero(msk):
                kk = len(h["loci"][j])
                by_k[kk] = by_k.get(kk, 0) + 1
            rec["far_split_significant_by_k"] = by_k
            if chrom is not None:
                cross = sum(1 for j in np.flatnonzero(msk)
                            if len({str(chrom[x]) for x in h["loci"][j]}) > 1)
                rec["far_split_cross_chr"] = int(cross)
                rec["far_split_same_chr"] = int(msk.sum()) - int(cross)
            rec["far_split_lambda_q95"] = [r.get("lambda_q95") for r in res.scans
                                           if r.get("ran") and r.get("family") == "split"]
            rec["run_seconds"] = res.seconds
        out[gap] = rec
        log(f"  gap {gap}: gap_min {rec['gap_min']}, split scans {rec['plan_split_scans']}, "
            f"candidates {rec['plan_split_candidates']:.3g}, significant far-split "
            f"{rec.get('far_split_significant')} {rec.get('far_split_significant_by_k')}"
            + (f", cross-chr {rec.get('far_split_cross_chr')}" if chrom is not None else ""))
    return out


def gate_gap(args):
    out = {"synthetic": [], "founders": None}
    L = 3000 if not args.quick else 1500
    for sizes in ([600, 600], [900, 300], [300, 900]):
        X, lab = two_decay_data(sizes, (5, 60), L, seed=5)
        ds = hgsse.Dataset.from_numpy(X)
        log(f"[gap synthetic sizes {sizes}]")
        r = gap_compare(ds, lab, "auto", 20.0, args.threads, args.seed, orders=(2, 3))
        r.update(sizes=sizes, decays=[5, 60], L=L)
        out["synthetic"].append(r)
    co = load_coalescent(args.quick)
    ds = hgsse.Dataset.from_numpy(co["H"], alphabet="binary", reduction="native",
                                  min_maf=0.0)
    log("[gap coalescent OOA, population strata]")
    r = gap_compare(ds, co["hap_pop"], "auto", 60.0, args.threads, args.seed,
                    chrom=co["chrom"])
    r.update(M=int(ds.M), L=int(ds.L), data=co["path"])
    out["coalescent"] = r
    if not args.no_real:
        import human_ld
        import human_strata
        data = human_ld.load_slice(5000 if not args.quick else 1500, False, log)
        sup, pop, fnd = human_strata.read_pedigree(list(data["samples"]))
        X = data["H"][fnd]
        ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=0.0)
        log("[gap founders, super-population strata]")
        r = gap_compare(ds, sup[fnd], "auto", 120.0, args.threads, args.seed,
                        chrom=data["chrom"])
        r.update(M=int(ds.M), L=int(ds.L))
        out["founders"] = r
        # the admixed AMR stratum carries admixture LD along the chromosome; without it
        m = fnd & (sup != "AMR")
        ds2 = hgsse.Dataset.from_numpy(data["H"][m], alphabet="binary", reduction="native",
                                       min_maf=0.0)
        log("[gap founders without AMR, super-population strata]")
        r = gap_compare(ds2, sup[m], "auto", 120.0, args.threads, args.seed,
                        chrom=data["chrom"])
        r.update(M=int(ds2.M), L=int(ds2.L))
        out["founders_no_amr"] = r
    return out


# ---------------------------------------------------------------------------------------
# Write-up
# ---------------------------------------------------------------------------------------
def write_md(out, path):
    L = []
    w = L.append
    meta = out["meta"]
    w("# M8b: allocator cost model for long CPU windows, split gap under strata\n")
    w(f"Generated by `validation/allocator_cost.py` ({'quick' if meta['quick'] else 'full'} "
      f"run, {meta['threads']} CPU threads, {meta['total_seconds']:.0f} s). Every number is "
      "read from `allocator_cost.json`. Plans and seconds are run-dependent (the cost model "
      "is measured at run time).\n")
    def render_time(g, title):
        w(f"## {title}\n")
        w(f"Data: {g['data']}, M = {g['M']:,}, L = {g['L']:,}. Orders 2-4, families window "
          f"and split. Budgets are equivalents at the default `bench_seconds` = 0.1 s: each "
          f"plan ran at {g['scale']:g} × the equivalent with `bench_seconds` = "
          f"{g['bench_seconds']:g} s. old = M8 cost model (affine window ladder, pooled split "
          "gap); new = M8b (long-window curve, within-stratum split gap). Ratio = actual / "
          "estimate of the plan total (warm-up adjusted).\n")
        w("| device | mode | budget (equiv.) | budget run (s) | old est | old actual | old ratio "
          "| new est | new actual | new ratio |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        rows = g["rows"]
        keys = sorted({(r["device"], r["mode"], r["budget_eq"]) for r in rows},
                      key=lambda x: (x[0] != "cpu", x[0], x[1], x[2]))
        for key in keys:
            o = next((r for r in rows if (r["device"], r["mode"], r["budget_eq"]) == key
                      and r["model"] == "old"), None)
            n = next((r for r in rows if (r["device"], r["mode"], r["budget_eq"]) == key
                      and r["model"] == "new"), None)

            def cell(r):
                if r is None:
                    return "n/a | n/a | n/a"
                flag = "" if r["ok_15"] else (" (>1.5×)" if r["ok_2"] else " **(>2×)**")
                return f"{r['est_adj']:.2f} | {r['actual']:.2f} | {r['ratio']:.2f}{flag}"
            w(f"| {key[0]} | {key[1]} | {key[2]:g} s | {key[2] * g['scale']:g} | {cell(o)} | "
              f"{cell(n)} |")
        w("")
        for dev in ("cpu", "cuda"):
            for model in ("old", "new"):
                rr = [r for r in rows if r["device"] == dev and r["model"] == model]
                if not rr:
                    continue
                n15 = sum(r["ok_15"] for r in rr)
                n2 = sum(r["ok_2"] for r in rr)
                w(f"- {dev}, {model} model: {n15} of {len(rr)} plan totals within 1.5×, "
                  f"{n2} of {len(rr)} within 2× (ratio {min(r['ratio'] for r in rr):.2f}–"
                  f"{max(r['ratio'] for r in rr):.2f}).")
        w("")
        w("Per-scan detail (scans of at least 1 s estimated or actual):\n")
        w("| device | mode | model | budget (equiv.) | scan | W | candidates | est s | actual s "
          "| ratio |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            for s in r["scans"]:
                if max(s["est"], s["actual"]) >= 1.0:
                    w(f"| {r['device']} | {r['mode']} | {r['model']} | {r['budget_eq']:g} s | "
                      f"{s['name']} | {s['W'] if s['W'] is not None else '-'} | "
                      f"{s['candidates']:.3g} | {s['est']:.2f} | {s['actual']:.2f} | "
                      f"{s['ratio']:.2f} |")
        w("")
    titles = {"time": "Gate 1: predicted vs measured plan time (synthetic, run 1)",
              "time_run2": "Gate 1, run 2 (CPU; same designs, fresh benchmarks)",
              "time_gpu": "Gate 1, GPU re-run after the GPU ladder change (scale 0.25)",
              "time_gpu_scale1": "GPU check at the default bench_seconds (scale 1)"}
    if out.get("time_gpu"):
        w("The GPU rows of run 1 predate the last M8b change (the GPU window ladder no "
          "longer stops at a single point); the GPU re-run below uses the final code.\n")
    for key, title in titles.items():
        if out.get(key):
            render_time(out[key], title)
    if out.get("time") and out.get("time_run2"):
        w("### Spread between the two CPU runs (plan total actual / estimate)\n")
        w("| mode | budget (equiv.) | old run 1 | old run 2 | new run 1 | new run 2 |")
        w("|---|---|---|---|---|---|")
        r1 = {(r["mode"], r["budget_eq"], r["model"]): r for r in out["time"]["rows"]
              if r["device"] == "cpu"}
        r2 = {(r["mode"], r["budget_eq"], r["model"]): r for r in out["time_run2"]["rows"]
              if r["device"] == "cpu"}
        for (mode, beq) in sorted({(m, b) for m, b, _ in r1}):
            cells = []
            for model in ("old", "new"):
                for rr in (r1, r2):
                    x = rr.get((mode, beq, model))
                    cells.append("n/a" if x is None else f"{x['ratio']:.2f}")
            w(f"| {mode} | {beq:g} s | " + " | ".join(cells) + " |")
        w("")
    gg = out.get("gap")
    if gg:
        w("## Gate 4: far-split gap from within-stratum LD decay\n")
        w("Decay lengths in loci (`ld_decay` pooled; `ld_decay_within_strata`: size-weighted "
          "combination, per stratum, max). `gap_min` = decay + 1. Split candidates = Σ over "
          "the plan's split scans; significant = plan-level exact p ≤ 0.05.\n")
        w("| data | pooled decay | within (size-weighted) | per stratum | max | split_gap "
          "| gap_min | plan split scans | split candidates | significant far-split (by k) "
          "| cross-chr |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        items = [(f"synthetic sizes {r['sizes']} LD blocks {r['decays']}", r)
                 for r in gg["synthetic"]]
        if gg.get("coalescent"):
            items.append(("coalescent OOA, population strata (1 min, auto)", gg["coalescent"]))
        if gg.get("founders"):
            items.append(("1000G founders, super strata (2 min, auto)", gg["founders"]))
        if gg.get("founders_no_amr"):
            items.append(("1000G founders without AMR, super strata (2 min, auto)",
                          gg["founders_no_amr"]))
        for name, r in items:
            d = r["decay"]
            per = ", ".join(f"{p['name']} {p['decay_length']}" for p in d["per_stratum"])
            for gap in ("pooled", "auto"):
                x = r[gap]
                w(f"| {name} | {d['pooled']} | {d['within']} | {per} | {d['max_stratum']} | "
                  f"{gap} | {x['gap_min']} | {', '.join(x['plan_split_scans']) or '-'} | "
                  f"{x['plan_split_candidates']:.3g} | {x.get('far_split_significant', 'n/a')}"
                  f" {x.get('far_split_significant_by_k', '')} | "
                  f"{x.get('far_split_cross_chr', 'n/a')} |")
        w("")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", choices=("all", "time", "gap"), default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=0.25)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--devices", default="cpu,cuda")
    ap.add_argument("--key", default="time", help="JSON key of the time part")
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--md-only", action="store_true")
    args = ap.parse_args(argv)
    stem = args.out or os.path.join(RESULTS, "allocator_cost" + (".quick" if args.quick
                                                                  else ""))
    if args.md_only:
        with open(stem + ".json") as f:
            write_md(json.load(f), stem + ".md")
        return
    T0 = time.time()
    out = {}
    if os.path.exists(stem + ".json") and args.part != "all":
        with open(stem + ".json") as f:
            out = json.load(f)
    if args.part in ("all", "time"):
        out[args.key] = gate_time(args)
    if args.part in ("all", "gap"):
        out["gap"] = gate_gap(args)
    prev = out.get("meta", {})
    parts = dict(prev.get("seconds_by_part", {}))
    parts[args.key if args.part == "time" else args.part] = round(time.time() - T0, 1)
    out["meta"] = dict(script="validation/allocator_cost.py", argv=sys.argv[1:],
                       quick=args.quick, threads=args.threads, seed=args.seed,
                       seconds_by_part=parts, total_seconds=round(sum(parts.values()), 1))
    os.makedirs(RESULTS, exist_ok=True)
    with open(stem + ".json", "w") as f:
        json.dump(out, f, indent=1, default=A._json_default)
    with open(stem + ".json") as f:
        out = json.load(f)
    write_md(out, stem + ".md")
    log(f"wrote {stem}.json / .md in {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
