#!/usr/bin/env python
"""Real-data validation of the M8 budget allocator (plan §17.3 gate 4): `hgsse.allocate` on
the 1000 Genomes haplotype slice, single ancestry and pooled with super-population strata.

Run from the repository root:

    .venv/bin/python validation/allocator.py              # full -> results/allocator.{json,md}
    .venv/bin/python validation/allocator.py --quick      # reduced -> results/allocator.quick.*
    .venv/bin/python validation/allocator.py --md-only    # rewrite the .md from the .json

Devices: --device all (default: plans built and run on cpu, cuda and auto; cuda skipped when
no GPU is usable) or one of cpu / cuda / auto. Threads: --threads (default 12). Seeds fixed
(--seed, default 0). The plans depend on the measured cost model (benchmark scans on the
dataset itself), so which scans a plan picks and every time are run-dependent; the
statistics of a given scan are deterministic.

Data (read-only, never modified): the haplotype slice of validation/human_ld.py and the
1000 Genomes pedigree, loaded by validation/human_strata.py's loaders (the first n_per_chr
biallelic SNVs per chromosome from chr21:15.0 Mb and chr22:17.0 Mb; cached in
validation/cache/human_ld_slice.npz).

Arms (haplotypes; founders only, so no trios / relatives):
  EUR_F, AFR_F    single ancestry (EUR / AFR founders): far-split scans are a near-null
  FOUNDERS        all 2,590 founders (five continents), planned with structure= (the
                  structure_report of the same samples) and a dict of labelings
                  {super, pop}: the plan takes the labeling the report recommends
  FOUNDERS_NONE   the same samples planned without strata (structure= given, strata not):
                  the plan warns, and the calibration λ's show the inflation
  FOUNDERS_B1     FOUNDERS on the CPU with bench_seconds=1.0 (default 0.1): sensitivity of
                  the cost model to the benchmark length (one run budget)

For each arm and device one planner is built (`hgsse.allocator.marginal_return` over a budget
ladder); the plans at the run budgets are executed with `Plan.run`. A naive baseline (one
window scan per covered order at the largest reach that fits an equal share of the budget)
is priced with the allocator's own cost model and power sample.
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
from hgsse import calibrate as cal  # noqa: E402
from hgsse import scan_cuda  # noqa: E402

import human_ld  # noqa: E402  (same slice, same loader, same cache)
import human_strata  # noqa: E402  (pedigree labels)

RESULTS = os.path.join(HERE, "results")
ALPHA = 0.05
LOGA = math.log10(ALPHA)
#: gate 1 / plan §17.3 time tolerances: factor per device, absolute slack for short scans
TOL = {"cpu": dict(factor=2.0, short=0.1, slack=0.05),
       "cuda": dict(factor=1.5, short=0.25, slack=0.1)}


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------
def design_class(family):
    """What a scan family means on haplotype data (for the false-positive check)."""
    return {"split": "far split (near-null)", "window": "within-window (LD, not a null)",
            "dilated": "dilated (local LD + far sites, mixed)"}[family]


def time_ok(device, est, act):
    t = TOL["cuda" if device == "cuda" else "cpu"]
    if max(est, act) < t["short"]:
        return abs(act - est) <= t["slack"]
    return 1.0 / t["factor"] <= act / max(est, 1e-12) <= t["factor"]


def compact_plan(p):
    """Plan summary for the JSON (scans with the plan's estimates; non-coverage)."""
    return dict(
        budget_seconds=p.budget_seconds, est_seconds=p.est_seconds, budget_left=p.budget_left,
        n_tests_est=p.n_tests_est, plan_seconds=p.plan_seconds,
        gpu_warmup_seconds=p.gpu_warmup_seconds, notes=list(p.notes),
        scans=[dict(name=s.name, k=s.k, family=s.key[1], shape=s.shape, device=s.device,
                    device_reason=s.device_reason, stage=s.stage, candidates=int(s.candidates),
                    reach=s.span_reach, testable_est=s.testable_est,
                    testable_fraction=s.testable_fraction, est_seconds=s.est_seconds,
                    est_scan_seconds=s.est_scan_seconds,
                    est_calibration_seconds=s.est_calibration_seconds,
                    cumulative_seconds=s.cumulative_seconds, alpha_weight=s.alpha_weight,
                    log10_level=s.log10_level, z_joint=s.z_joint,
                    eps_median=s.eps_detectable_median, eps_p10=s.eps_detectable_p10,
                    theta_median=s.theta_detectable_median, theta_p10=s.theta_detectable_p10,
                    min_cell_median=s.min_cell_median, min_cell_p10=s.min_cell_p10,
                    lambda_q95_sample=s.lambda_q95_sample)
               for s in p.scans],
        not_covered=[{k: v for k, v in nc.items() if k in (
            "label", "order", "family", "blocks", "reason", "detail", "config",
            "budget_needed_seconds", "testable_fraction", "min_cell_median",
            "eps_detectable_at_joint")} for nc in p.not_covered])


def classify_hits(res, chrom, pos):
    """Plan-significant hits (exact p) and asymptotic ones, by design class; far-split hits
    split into cross-chromosome and same-chromosome (long-range LD) with their distance."""
    h = res.hits
    n = len(h["scan"])
    fam = list(h["family"])
    sig = np.asarray(h["significant"], bool)
    sig_a = np.asarray(h["log10_p_plan_asym"]) <= LOGA
    trunc = {r["name"]: bool(r.get("truncated")) for r in res.scans if r["ran"]}
    out = {}
    for f in ("split", "window", "dilated"):
        m = np.array([x == f for x in fam], bool) if n else np.zeros(0, bool)
        d = dict(n_significant=int((sig & m).sum()), n_significant_asym=int((sig_a & m).sum()),
                 truncated=any(trunc.get(s, False) for s, x in zip(h["scan"], fam) if x == f))
        if f == "split":
            cross, same, dist = 0, 0, []
            ex = []
            for j in np.flatnonzero(sig & m):
                loci = h["loci"][j]
                ch = {str(chrom[x]) for x in loci}
                if len(ch) > 1:
                    cross += 1
                    gap_bp = None
                else:
                    same += 1
                    ps = sorted(int(pos[x]) for x in loci)
                    gap_bp = max(b - a for a, b in zip(ps, ps[1:]))
                    dist.append(gap_bp)
                if len(ex) < 10:
                    ex.append(dict(scan=h["scan"][j], loci=[int(x) for x in loci],
                                   chrom=[str(chrom[x]) for x in loci],
                                   pos=[int(pos[x]) for x in loci],
                                   max_gap_bp=gap_bp, g2=float(h["g2"][j]),
                                   log10_p_exact=float(h["log10_p_exact"][j]),
                                   log10_p_plan=float(h["log10_p_plan"][j])))
            d.update(n_cross_chr=cross, n_same_chr=same,
                     same_chr_max_gap_bp_median=float(np.median(dist)) if dist else None,
                     same_chr_max_gap_bp_min=int(min(dist)) if dist else None,
                     examples=ex)
        out[f] = d
    return out


def expected_null_hits(run_rows):
    """Bound on the expected number of plan-level false positives among the far-split scans:
    alpha × Σ w_s over those scans (weighted Bonferroni)."""
    return ALPHA * sum(r["alpha_weight"] for r in run_rows if r.get("family") == "split"
                       and r["ran"])


def naive_baseline(pl, plan, budget):
    """One window scan per order the plan covers, at the largest window that fits an equal
    share of the budget (allocator cost model, same device rule), joint union Bonferroni."""
    orders = sorted({s.k for s in plan.scans})
    if not orders:
        return dict(orders=[], scans=[], n_tests_est=0.0)
    share = budget / len(orders)
    cfgs = []
    for k in orders:
        lad = pl.ladders.get((k, "window", ()), [])
        best = None
        for c in sorted(lad, key=lambda c: c.candidates):
            d, ts, tc, _ = pl.estimate(c)
            if ts + tc <= share:
                best = (c, d, ts + tc)
        if best is not None:
            cfgs.append(best)
    if not cfgs:
        return dict(orders=orders, share_seconds=share, scans=[], n_tests_est=0.0)
    lv = pl._levels([c for c, _, _ in cfgs])
    scans = []
    for (c, d, t), l in zip(cfgs, lv):
        det = pl._detect(c, float(l))
        ps = pl.power_sample(c)
        st_ok, why = pl._static_ok(c)
        scans.append(dict(name=c.name, k=c.k, reach=c.reach, candidates=int(c.candidates),
                          device=d, est_seconds=t, testable_est=float(ps["N"]),
                          z_joint=det["z"], eps_median=det["eps_med"], eps_p10=det["eps_p10"],
                          min_cell_median=ps["min_cell_median"],
                          powered=bool(st_ok and pl._eps(det) <= pl.eps_cap),
                          why_not_powered=why or (None if pl._eps(det) <= pl.eps_cap else
                                                  f"ε {pl._eps(det):.3g} > cap")))
    return dict(orders=orders, share_seconds=share, scans=scans,
                n_tests_est=float(sum(pl._tests(c) for c, _, _ in cfgs)),
                est_seconds=float(sum(s["est_seconds"] for s in scans)))


# ---------------------------------------------------------------------------------------
# One arm on one device
# ---------------------------------------------------------------------------------------
def run_arm_device(arm, ds, device, akw, args, chrom, pos, log, run_budgets,
                   bench_seconds=0.1):
    rec = dict(arm=arm, device=device, bench_seconds=bench_seconds)
    t0 = time.time()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always", A.PlanWarning)
        mr = A.marginal_return(ds, args.ladder[0] / 60.0,
                               factors=[b / args.ladder[0] for b in args.ladder],
                               device=device, n_threads=args.threads, seed=args.seed,
                               n_power_samples=args.n_power, bench_seconds=bench_seconds,
                               **akw)
    rec["plan_warnings"] = sorted({str(w.message) for w in wl
                                   if issubclass(w.category, A.PlanWarning)})
    rec["planning_seconds"] = round(time.time() - t0, 2)
    rec["marginal_return"] = dict(rows=mr.rows, steps=mr.steps,
                                  stops_paying_at=mr.stops_paying_at)
    rec["plans"] = {str(int(round(b))): compact_plan(p) for b, p in zip(mr.budgets, mr.plans)}
    p0 = mr.plans[0]
    rec["cost_model"] = p0.cost_model
    rec["mode"] = {k: v for k, v in p0.mode.items() if k != "strata"}
    rec["strata"] = p0.mode.get("strata")
    rec["linkage_decay_length"] = p0.dataset_summary.get("linkage_decay_length")
    rec["linkage_decay_length_pooled"] = p0.dataset_summary.get("linkage_decay_length_pooled")
    rec["linkage_decay_length_within_strata"] = p0.dataset_summary.get(
        "linkage_decay_length_within_strata")
    rec["linkage_decay_within_strata"] = p0.dataset_summary.get("linkage_decay_within_strata")
    log(f"[{arm} {device}] planned the ladder in {rec['planning_seconds']:.1f} s")
    log(mr.summary())
    # baseline with the same planner settings (cost model reused from the cache)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", A.PlanWarning)
        pl = A._Planner(ds, **A._planner_kwargs(
            None, ("window", "split", "dilated"), None, device, ALPHA, "union", None,
            A.DEFAULT_EPS_CAP, 5.0, "median", akw.get("strata"), akw.get("min_stratum_size"),
            "common", akw.get("structure"), None, "sample", 20000, args.n_power, True,
            args.threads, args.seed, "testable", A.DEFAULT_RETAIN_FACTOR, bench_seconds))
    rec["runs"] = {}
    for b in run_budgets:
        p = mr.plans[int(np.argmin([abs(x - float(b)) for x in mr.budgets]))]
        rb = dict(plan=compact_plan(p))
        rb["baseline"] = naive_baseline(pl, p, float(b))
        if args.no_run:
            rec["runs"][str(int(b))] = rb
            continue
        log(p.summary())
        t1 = time.time()
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always", A.PlanWarning)
            res = p.run(ds, n_threads=args.threads, seed=args.seed)
        log(res.summary())
        rows = []
        for r in res.scans:
            r = {k: v for k, v in r.items()}
            if r["ran"]:
                r["time_ok"] = time_ok(r["device"], r["est_seconds"], r["actual_seconds"])
            rows.append(r)
        hits = classify_hits(res, chrom, pos)
        devs = {r["device"] for r in rows if r["ran"]}
        tot_dev = "cuda" if devs == {"cuda"} else "cpu"
        # the plan prices one GPU warm-up; a GPU still warm from the previous run skips it
        est_adj = p.est_seconds - p.gpu_warmup_seconds + res.gpu_warmup_seconds
        rb.update(
            run_seconds=res.seconds, wall_seconds=round(time.time() - t1, 2),
            gpu_warmup_seconds=res.gpu_warmup_seconds, scans=rows,
            not_reached=res.not_reached, n_significant=res.n_significant,
            n_significant_asym=int(np.sum(np.asarray(res.hits["log10_p_plan_asym"]) <= LOGA)),
            n_retained=len(res), hits=hits, expected_null_bound=expected_null_hits(rows),
            run_warnings=sorted({str(w.message) for w in wl}),
            total_ratio_raw=res.seconds / max(p.est_seconds, 1e-12),
            est_seconds_warmup_adjusted=est_adj,
            total_ratio=res.seconds / max(est_adj, 1e-12),
            total_tolerance_device=tot_dev,
            total_time_ok=time_ok(tot_dev, est_adj, res.seconds),
            scans_time_ok=all(r.get("time_ok", True) for r in rows),
            within_budget=res.seconds <= p.budget_seconds * TOL[tot_dev]["factor"])
        ran_totals(rb)
        rec["runs"][str(int(b))] = rb
        log(f"[{arm} {device} {b}s] total est {p.est_seconds:.2f} s actual {res.seconds:.2f} s "
            f"(ratio {rb['total_ratio']:.2f}, ok {rb['total_time_ok']}); per scan ok "
            f"{rb['scans_time_ok']}; significant {res.n_significant}; far-split "
            f"{hits['split']['n_significant']} (bound {rb['expected_null_bound']:.3g})")
    return rec


def ran_totals(rb):
    """M8b: the plan total compares like with like. ``Plan.run`` skips a scan whose
    estimate no longer fits the budget ("not reached"); the plan's estimate then still
    counts it while the run's seconds do not, and the ratio reads as a 2-3x overestimate
    (quick founders, 5 s: a k = 2 window of 2.8 s skipped with 0.002 s missing). The gate
    ratio uses the estimates of the scans that ran (plus the warm-up the run performed);
    the estimate over all scans stays in ``est_seconds_warmup_adjusted`` /
    ``total_ratio_all``."""
    rows = rb.get("scans") or []
    if not rows:
        return rb
    est_ran = sum(r["est_seconds"] for r in rows if r["ran"]) + rb.get("gpu_warmup_seconds", 0.0)
    rb["est_seconds_ran"] = est_ran
    rb["total_ratio_all"] = rb["run_seconds"] / max(rb["est_seconds_warmup_adjusted"], 1e-12)
    rb["total_ratio"] = rb["run_seconds"] / max(est_ran, 1e-12)
    rb["total_time_ok"] = time_ok(rb["total_tolerance_device"], est_ran, rb["run_seconds"])
    return rb


# ---------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", choices=("all", "cpu", "cuda", "auto"), default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-per-chr", type=int, default=None)
    ap.add_argument("--n-power", type=int, default=1000)
    ap.add_argument("--n-report", type=int, default=None)
    ap.add_argument("--arms", default=None, help="comma list (default: all)")
    ap.add_argument("--no-run", action="store_true", help="plans and baselines only")
    ap.add_argument("--out", default=None)
    ap.add_argument("--md-only", action="store_true",
                    help="rewrite the .md from the existing .json (no scans)")
    args = ap.parse_args(argv)
    q = args.quick
    args.n_per_chr = args.n_per_chr or (1500 if q else 5000)
    args.n_report = args.n_report or (5000 if q else 20000)
    args.ladder = [2.0, 5.0, 15.0, 30.0] if q else [7.5, 15.0, 30.0, 60.0, 120.0, 300.0,
                                                    600.0, 1200.0]
    args.run_budgets = [5.0, 30.0] if q else [30.0, 120.0, 600.0]
    stem = args.out or os.path.join(RESULTS, "allocator" + (".quick" if q else ""))
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    if args.md_only:
        with open(stem + ".json") as f:
            res = json.load(f)
        for rec in res["records"]:
            for rb in (rec.get("runs") or {}).values():
                ran_totals(rb)
        with open(stem + ".json", "w") as f:
            json.dump(res, f, indent=1, default=A._json_default)
        write_md(res, stem + ".md")
        return

    def log(msg):
        print(msg, flush=True)

    T0 = time.time()
    cuda_ok = bool(scan_cuda.cuda_usable())
    devices = ["cpu", "cuda", "auto"] if args.device == "all" else [args.device]
    skipped = []
    if not cuda_ok and "cuda" in devices:
        devices.remove("cuda")
        skipped.append("cuda (no usable GPU)")
    data = human_ld.load_slice(args.n_per_chr, False, log)
    sup, pop, fnd = human_strata.read_pedigree(list(data["samples"]))
    chrom, pos = data["chrom"], data["pos"]
    arms_all = ["EUR_F", "AFR_F", "FOUNDERS", "FOUNDERS_NONE", "FOUNDERS_B1"]
    arms = arms_all if not args.arms else [a for a in args.arms.split(",") if a in arms_all]
    masks = {"EUR_F": (sup == "EUR") & fnd, "AFR_F": (sup == "AFR") & fnd, "FOUNDERS": fnd, "FOUNDERS_NONE": fnd,
             "FOUNDERS_B1": fnd}
    datasets, arm_meta, records = {}, {}, []
    report = None
    for arm in arms:
        m = masks[arm]
        X = data["H"][m]
        dkey = arm if arm in ("EUR_F", "AFR_F") else "FOUNDERS"
        if dkey not in datasets:
            ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=0.0)
            if ds.n_valid_cols != X.shape[1]:
                raise RuntimeError(f"{arm}: columns dropped")
            datasets[dkey] = ds
        ds = datasets[dkey]
        f = X.mean(0)
        meta = dict(M=int(ds.M), L=int(ds.L), n_individuals=int(ds.M // 2),
                    maf_min=float(np.min(np.minimum(f, 1 - f))))
        akw = {}
        if arm.startswith("FOUNDERS"):
            if report is None:
                n = args.n_per_chr
                S = hgsse.Topology.split
                topo = {2: S((1, 1), inner_w=1, gap_min=n), 3: S((1, 2), inner_w=5, gap_min=n),
                        4: S((2, 2), inner_w=4, gap_min=n)}
                t0 = time.time()
                report = cal.structure_report(
                    ds, topo, ks=(2, 3, 4), strata={"super": sup[m], "pop": pop[m]},
                    scan=False, twins=False, n_candidates=args.n_report, seed=args.seed,
                    n_threads=args.threads, min_stratum_size=20, device="cpu")
                report_seconds = round(time.time() - t0, 1)
                log(report.summary())
            akw["structure"] = report
            if arm != "FOUNDERS_NONE":
                akw.update(strata={"super": sup[m], "pop": pop[m]}, min_stratum_size=20)
        budgets, bench = args.run_budgets, 0.1
        if arm == "FOUNDERS_NONE":       # the comparison arm: auto only
            arm_devs = ["auto"] if "auto" in devices else devices[-1:]
        elif arm == "FOUNDERS_B1":       # cost-model sensitivity: CPU, bench_seconds = 1
            arm_devs = ["cpu"] if "cpu" in devices else []
            budgets, bench = args.run_budgets[1:2], 1.0
        else:
            arm_devs = devices
        arm_meta[arm] = dict(meta, devices=arm_devs, bench_seconds=bench,
                             run_budgets_seconds=budgets)
        for dev in arm_devs:
            records.append(run_arm_device(arm, ds, dev, akw, args, chrom, pos, log, budgets,
                                          bench))
    out = dict(
        meta=dict(regime="allocator", script="validation/allocator.py", argv=sys.argv[1:],
                  quick=q, device=args.device, devices=devices, skipped=skipped,
                  threads=args.threads, seed=args.seed, n_per_chr=args.n_per_chr,
                  n_power_samples=args.n_power, n_report=args.n_report, alpha=ALPHA,
                  ladder_seconds=args.ladder, run_budgets_seconds=args.run_budgets,
                  no_run=args.no_run, time_tolerance=TOL, arms=arm_meta,
                  provenance=human_ld.provenance(), total_seconds=round(time.time() - T0, 1),
                  notes=[
                      "Plans depend on the cost model measured on the dataset at run time, "
                      "so the scans chosen and all seconds vary between runs; the statistics "
                      "of a given scan are deterministic (fixed seeds).",
                      "Plan-significant = log10_p_plan (exact conditional p × N_s / w_s) ≤ "
                      "log10 0.05; asym = the same with the χ²₁ p. Counts are among the "
                      "retained hits (top_k 10,000 per scan; 'truncated' = lower bound).",
                      "Expected far-split false positives under the null ≤ alpha × Σ w_s over "
                      "the far-split scans (weighted Bonferroni).",
                      "Time gate (plan §17.3, gate 1 tolerances): per scan actual / estimate "
                      "within 2× on the CPU and 1.5× on the GPU; scans under 0.1 s (CPU) / "
                      "0.25 s (GPU) within 0.05 s / 0.1 s. Plan total: the GPU factor if every "
                      "scan ran on the GPU, else the CPU factor; the plan's estimate counts the "
                      "GPU warm-up it prices (0.3 s) only if the run performed one (a GPU still "
                      "warm from the previous run skips it; raw ratio also recorded).",
                      "Far-split tuples on the same chromosome lie beyond the measured LD decay "
                      "length but can still carry long-range LD; only cross-chromosome tuples "
                      "are an exact null within one ancestry. The false-positive gate counts "
                      "cross-chromosome far-split hits.",
                  ]),
        records=records,
        structure_report=None if report is None else report.to_dict(),
        structure_report_text=None if report is None else report.summary(),
    )
    if report is not None:
        out["meta"]["structure_report_seconds"] = report_seconds
    out = cal._clean_json(out)
    with open(stem + ".json", "w") as f:
        json.dump(out, f, indent=1, default=A._json_default)
    with open(stem + ".json") as f:
        out = json.load(f)
    write_md(out, stem + ".md")
    log(f"wrote {stem}.json and {stem}.md in {time.time() - T0:.1f} s")


# ---------------------------------------------------------------------------------------
# Write-up
# ---------------------------------------------------------------------------------------
def _f(x, nd=2):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    if not math.isfinite(x):
        return "n/a"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    return f"{x:.{nd}f}"


def _g(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, int) or (isinstance(x, float) and abs(x) >= 1e4):
        return f"{x:.3g}" if abs(x) >= 1e6 else f"{int(round(x)):,}"
    return f"{x:.{nd}g}"


def _sec(x):
    return "n/a" if x is None else (f"{x:.3g}" if x < 100 else f"{x:.0f}")


def _bud(b):
    b = float(b)
    return f"{b / 60:g} min" if b >= 60 else f"{b:g} s"


def _beps(s):
    return f"k={s['k']}: {s['eps_median']:.3f} / {s['eps_p10']:.3f}"


def write_md(out, path):
    meta, recs = out["meta"], out["records"]
    L = []
    w = L.append
    w("# Real-data validation: the budget allocator (M8, plan §17.3 gate 4)\n")
    w(f"Generated by `validation/allocator.py` ({'quick' if meta['quick'] else 'full'} run, "
      f"devices {', '.join(meta['devices'])}{' (skipped: ' + ', '.join(meta['skipped']) + ')' if meta['skipped'] else ''}, "
      f"{meta['threads']} CPU threads, seed {meta['seed']}, {meta['total_seconds']:.0f} s). "
      f"Every number below is read from `{os.path.basename(path)[:-3]}.json`.\n")
    w("## Data, arms and settings\n")
    w(f"- The haplotype slice of `human_ld.py`: L = {2 * meta['n_per_chr']:,} biallelic SNVs "
      f"({meta['n_per_chr']:,} on chr21 then {meta['n_per_chr']:,} on chr22), haplotypes as "
      "binary samples; founders only (1000 Genomes pedigree), so no trios.")
    for a, m in meta["arms"].items():
        desc = {"EUR_F": "single ancestry (EUR founders)",
                "AFR_F": "single ancestry (AFR founders)",
                "FOUNDERS": "all founders, five continents, planned with `structure=` and "
                            "`strata={super, pop}`",
                "FOUNDERS_NONE": "the same founders planned without strata "
                                 "(`structure=` given, strata not)",
                "FOUNDERS_B1": "as `FOUNDERS` on the CPU with `bench_seconds=1.0` (ten "
                               "times the default benchmark length): cost-model "
                               "sensitivity"}[a]
        w(f"- `{a}`: {desc}; M = {m['M']:,} haplotypes, minimum MAF {m['maf_min']:.3f}; "
          f"devices {', '.join(m['devices'])}.")
    w(f"- `hgsse.allocate` defaults (alpha {meta['alpha']}, union weighted Bonferroni over "
      "testable counts, ε cap 0.5 at the median testable profile, median smallest cell ≥ 5, "
      "families window / split / dilated, calibration from 20,000 sampled candidates per "
      f"scan), {meta['n_power_samples']:,} power samples per configuration. Budget ladder "
      + ", ".join(_bud(b) for b in meta["ladder_seconds"]) + "; plans run at "
      + ", ".join(_bud(b) for b in meta["run_budgets_seconds"]) + ".")
    w("- Design classes on haplotype data: **far split** (blocks separated by more than the "
      "measured LD decay length: a near-null within one ancestry; long-range LD on the same "
      "chromosome and ancestry are its violations), **window** (dense tuples inside LD: "
      "haplotype structure, not a null), **dilated** (a local LD cluster plus far sites: "
      "mixed). Hits in windows and dilated scans are haplotype structure, not interactions.")
    for n in meta["notes"]:
        w(f"- {n}")
    w("")

    # ---- time gate
    w("## Gate: estimated vs actual time\n")
    w("Since M8b the plan total compares the estimates of the scans that ran (in brackets: "
      "warm-up adjusted) with the run's seconds; a scan skipped by `Plan.run` because its "
      "estimate no longer fitted the budget is listed under 'not reached' and left out of "
      "both (before M8b it stayed in the estimate only). Raw ratio = run seconds / the "
      "plan's whole estimate.\n")
    w("| arm | device | budget | scans | est. total s (warm-up adj.) | actual total s "
      "| ratio (raw) | total ok | scans outside tolerance | within budget | not reached |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    all_ok = []
    for r in recs:
        for b, rb in r["runs"].items():
            if "scans" not in rb:
                continue
            bad = [f"{s['name']} ({s['device']}: {s['est_seconds']:.3g} → "
                   f"{s['actual_seconds']:.3g} s)" for s in rb["scans"]
                   if s["ran"] and not s["time_ok"]]
            all_ok.append(rb["total_time_ok"])
            nr = ", ".join(f"{s['name']} ({_sec(s['est_seconds'])} s)" for s in rb["scans"]
                           if not s["ran"]) or "-"
            w(f"| {r['arm']} | {r['device']} | {_bud(b)} | {len(rb['scans'])} "
              f"| {_sec(rb['plan']['est_seconds'])} ({_sec(rb.get('est_seconds_ran', rb['est_seconds_warmup_adjusted']))}) "
              f"| {_sec(rb['run_seconds'])} "
              f"| {rb['total_ratio']:.2f} ({rb['total_ratio_raw']:.2f}) "
              f"| {'yes' if rb['total_time_ok'] else '**no**'} "
              f"| {'; '.join(bad) or 'none'} | {'yes' if rb['within_budget'] else '**no**'} "
              f"| {nr} |")
    w("")
    n_scan = sum(1 for r in recs for rb in r["runs"].values() for s in rb.get("scans", [])
                 if s["ran"])
    n_bad = sum(1 for r in recs for rb in r["runs"].values() for s in rb.get("scans", [])
                if s["ran"] and not s["time_ok"])
    w(f"Plan totals within tolerance: {sum(all_ok)} of {len(all_ok)}; scans within tolerance: "
      f"{n_scan - n_bad} of {n_scan}.\n")

    # ---- plans chosen
    w("## Plans chosen and what they found\n")
    w("Per run: the scans in run order with the plan's estimates (testable candidates, "
      "joint z, detectable ε at the median / 10th-percentile testable profile) and the run's "
      "numbers (seconds, realised testable count, calibration λ from 20,000 sampled "
      "candidates, plan-significant hits with the exact p / with χ²₁; `+` = retention cap "
      "reached).\n")
    for r in recs:
        for b, rb in r["runs"].items():
            p = rb["plan"]
            w(f"### {r['arm']}, {r['device']}, budget {_bud(b)}\n")
            w(f"Planned in {r['planning_seconds']:.0f} s (whole ladder); est. "
              f"{_sec(p['est_seconds'])} s of {_sec(p['budget_seconds'])} s; Σ N_est = "
              f"{_g(p['n_tests_est'])}; LD decay length {r['linkage_decay_length']} loci"
              + (f" (split gap from the LD decay within strata; pooled "
                 f"{r['linkage_decay_length_pooled']})"
                 if r.get("linkage_decay_length_within_strata") is not None else "")
              + (f"; strata: {r['strata']['n_counted']} counted ("
                 + ", ".join(r['strata']['names']) + ")" if r.get("strata") else "; no strata")
              + ".\n")
            if "scans" in rb:
                rs = {s["name"]: s for s in rb["scans"]}
            else:
                rs = {}
            w("| # | scan | k | shape | dev | stage | testable est. | z | ε med / p10 "
              "| est s | actual s | testable | λ_gc | λ_q95 | sig exact / asym |")
            w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            for i, s in enumerate(p["scans"]):
                x = rs.get(s["name"], {})
                sig = (f"{x.get('n_significant', 0):,}{'+' if x.get('truncated') else ''}"
                       if x.get("ran") else "n/a")
                w(f"| {i + 1} | {s['name']} | {s['k']} | {s['shape']} | {s['device']} "
                  f"| {s['stage']} | {_g(s['testable_est'])} | {s['z_joint']:.2f} "
                  f"| {s['eps_median']:.3f} / {s['eps_p10']:.3f} | {_sec(s['est_seconds'])} "
                  f"| {_sec(x.get('actual_seconds'))} "
                  f"| {_g(x.get('n_testable')) if x.get('ran') else 'n/a'} "
                  f"| {_f(x.get('lambda_gc'))} | {_f(x.get('lambda_q95'))} | {sig} |")
            if "scans" in rb:
                h = rb["hits"]
                w(f"\nPlan-significant hits (exact / asym): {rb['n_significant']:,} / "
                  f"{rb['n_significant_asym']:,} — far split {h['split']['n_significant']} / "
                  f"{h['split']['n_significant_asym']} (cross-chromosome "
                  f"{h['split']['n_cross_chr']}, same chromosome {h['split']['n_same_chr']}"
                  + (f", median largest gap {h['split']['same_chr_max_gap_bp_median'] / 1e3:.0f} kb"
                     if h['split']['same_chr_max_gap_bp_median'] else "")
                  + f"; expected under the null ≤ {rb['expected_null_bound']:.3g}), "
                  f"window {h['window']['n_significant']:,}"
                  f"{'+' if h['window']['truncated'] else ''}, dilated "
                  f"{h['dilated']['n_significant']:,}{'+' if h['dilated']['truncated'] else ''}.")
            nc = [x for x in p["not_covered"] if x["reason"] != "not supported"]
            if nc:
                w("\nNot covered: " + "; ".join(
                    f"{x['label']} — {x['reason']}"
                    + (f" (needs {_sec(x['budget_needed_seconds'])} s)"
                       if x.get("budget_needed_seconds") is not None
                       and x["reason"] == "not affordable" else "")
                    + (f" ({x['detail']})" if x["reason"] != "not affordable" else "")
                    for x in nc) + ".")
            if p["notes"]:
                w("\nPlan notes: " + " ".join(p["notes"]))
            if rb.get("run_warnings"):
                w("\nRun warnings: " + " ".join(rb["run_warnings"]))
            w("")

    # ---- false positives
    w("## False-positive check\n")
    w("| arm | device | budget | far-split scans | far-split testable | λ_q95 (far split) "
      "| plan-significant far split (cross / same chr) | expected under null ≤ "
      "| window hits | dilated hits |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for r in recs:
        for b, rb in r["runs"].items():
            if "scans" not in rb:
                continue
            sp = [s for s in rb["scans"] if s.get("family") == "split" and s["ran"]]
            h = rb["hits"]
            w(f"| {r['arm']} | {r['device']} | {_bud(b)} | {len(sp)} "
              f"| {_g(sum(s['n_testable'] for s in sp))} "
              f"| {', '.join(_f(s['lambda_q95']) for s in sp) or 'n/a'} "
              f"| {h['split']['n_significant']:,}{'+' if h['split']['truncated'] else ''} "
              f"({h['split']['n_cross_chr']:,} / "
              f"{h['split']['n_same_chr']}) | {rb['expected_null_bound']:.3g} "
              f"| {h['window']['n_significant']:,}{'+' if h['window']['truncated'] else ''} "
              f"| {h['dilated']['n_significant']:,}{'+' if h['dilated']['truncated'] else ''} |")
    w("")
    ex = []
    for r in recs:
        for b, rb in r["runs"].items():
            for e in rb.get("hits", {}).get("split", {}).get("examples", []):
                ex.append((r["arm"], r["device"], b, e))
    if ex:
        w("Far-split plan-significant hits (first ten per run):\n")
        w("| arm | device | budget | scan | chromosomes | positions | largest gap | G² "
          "| log10 p exact | log10 p plan |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for a, d, b, e in ex[:60]:
            w(f"| {a} | {d} | {_bud(b)} | {e['scan']} | {', '.join(e['chrom'])} "
              f"| {', '.join(f'{x:,}' for x in e['pos'])} "
              f"| {('%.0f kb' % (e['max_gap_bp'] / 1e3)) if e['max_gap_bp'] else 'cross-chr'} "
              f"| {e['g2']:.1f} | {e['log10_p_exact']:.2f} | {e['log10_p_plan']:.2f} |")
        w("")

    # ---- structure
    if out.get("structure_report_text"):
        w("## Pooled ancestry: without strata vs with `structure=`\n")
        w("`structure_report` on the founders (cross-chromosome designs as in "
          "`human_strata.py`, sample-based λ, no twins):\n")
        w("```")
        w(out["structure_report_text"])
        w("```\n")
        w("| arm | device | budget | strata | far-split λ_q95 | median λ_q95 (all scans) "
          "| plan-significant far split | window | dilated | plan notes |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for r in recs:
            if r["arm"] not in ("FOUNDERS", "FOUNDERS_NONE", "FOUNDERS_B1"):
                continue
            for b, rb in r["runs"].items():
                if "scans" not in rb:
                    continue
                sp = [s for s in rb["scans"] if s.get("family") == "split" and s["ran"]]
                lq = [s["lambda_q95"] for s in rb["scans"] if s["ran"]
                      and s.get("lambda_q95") is not None]
                h = rb["hits"]
                st = (f"{r['strata']['n_counted']} ({', '.join(r['strata']['names'])})"
                      if r.get("strata") else "none")
                w(f"| {r['arm']} | {r['device']} | {_bud(b)} | {st} "
                  f"| {', '.join(_f(s['lambda_q95']) for s in sp) or 'n/a'} "
                  f"| {_f(float(np.median(lq))) if lq else 'n/a'} "
                  f"| {h['split']['n_significant']:,}{'+' if h['split']['truncated'] else ''} "
                  f"| {h['window']['n_significant']:,}{'+' if h['window']['truncated'] else ''} "
                  f"| {h['dilated']['n_significant']:,}{'+' if h['dilated']['truncated'] else ''} "
                  f"| {' '.join(rb['plan']['notes']) or '—'} |")
        w("")

    # ---- marginal return
    w("## Marginal return across the budget ladder\n")
    for r in recs:
        mr = r["marginal_return"]
        w(f"### {r['arm']}, {r['device']}\n")
        w("| budget | scans | orders | est. s | log10 Σ N | best ε by order | what the step buys |")
        w("|---|---|---|---|---|---|---|")
        steps = [None] + mr["steps"]
        for row, st in zip(mr["rows"], steps):
            buys = "—" if st is None else ("; ".join(st["buys"]) or "nothing")
            eps = ", ".join(f"k={k}: {v:.3f}" for k, v in row["eps_by_order"].items())
            w(f"| {_bud(row['budget_seconds'])} | {row['n_scans']} | "
              f"{', '.join(map(str, row['orders']))} | {_sec(row['est_seconds'])} "
              f"| {row['log10_tests']:.2f} | {eps} | {buys} |")
        sp = mr["stops_paying_at"]
        w(f"\nStops paying at: {_bud(sp) if sp is not None else 'not within the ladder'}.\n")

    # ---- baseline
    w("## Naive baseline at the same budget\n")
    w("One window scan per order the plan covers, at the largest window whose estimated time "
      "fits an equal share of the budget; union Bonferroni over the baseline's own scans; "
      "priced with the allocator's cost model and power sample.\n")
    w("| arm | device | budget | plan: scans / keys | plan Σ testable | plan best ε by order "
      "| baseline windows | baseline Σ testable | baseline ε by order (median / p10) "
      "| baseline unpowered |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for r in recs:
        for b, rb in r["runs"].items():
            p, bl = rb["plan"], rb["baseline"]
            pe = {}
            for s in p["scans"]:
                pe[s["k"]] = min(pe.get(s["k"], 9.9), s["eps_median"])
            w(f"| {r['arm']} | {r['device']} | {_bud(b)} | {len(p['scans'])} "
              f"| {_g(sum(s['testable_est'] for s in p['scans']))} "
              f"| {', '.join(f'k={k}: {v:.3f}' for k, v in sorted(pe.items()))} "
              f"| {', '.join(s['name'] for s in bl['scans']) or 'none'} "
              f"| {_g(sum(s['testable_est'] for s in bl['scans']))} "
              f"| {', '.join(_beps(s) for s in bl['scans'])} "
              f"| {', '.join(s['name'] for s in bl['scans'] if not s['powered']) or 'none'} |")
    w("")
    w(conclusions(out))
    pv = meta["provenance"]
    w(f"\n_Provenance: git {pv.get('git_head')}, engine tree dirty: "
      f"{pv.get('engine_tree_dirty')}; hgsse {pv.get('hgsse_version')}._\n")
    with open(path, "w") as f:
        f.write("\n".join(L))


def conclusions(out):
    """Plain-language reading; every number from the JSON."""
    meta, recs = out["meta"], out["records"]
    L = []
    w = L.append
    w("## Conclusions\n")
    runs = [(r, b, rb) for r in recs for b, rb in r["runs"].items() if "scans" in rb]
    if not runs:
        w("Plans only (`--no-run`).")
        return "\n".join(L)
    tot = [rb["total_time_ok"] for _, _, rb in runs]
    bad = [(r, b, s) for r, b, rb in runs for s in rb["scans"] if s["ran"] and not s["time_ok"]]
    ratios = [rb["total_ratio"] for _, _, rb in runs]
    w(f"1. **Time.** Plan totals within the §17.3 tolerance in {sum(tot)} of {len(tot)} runs "
      f"(actual / estimate {min(ratios):.2f}–{max(ratios):.2f}); "
      + (f"{len(bad)} scans outside the per-scan tolerance: " + "; ".join(
          f"{r['arm']} {r['device']} {_bud(b)} {s['name']} ({s['est_seconds']:.3g} → "
          f"{s['actual_seconds']:.3g} s)" for r, b, s in bad[:8])
         if bad else "every scan within the per-scan tolerance") + ".")
    single = [(r, b, rb) for r, b, rb in runs if r["arm"] in ("EUR_F", "AFR_F")]
    if single:
        fp = sum(rb["hits"]["split"]["n_significant"] for _, _, rb in single)
        fpx = sum(rb["hits"]["split"]["n_cross_chr"] for _, _, rb in single)
        bnd = max(rb["expected_null_bound"] for _, _, rb in single)
        win = [rb["hits"]["window"]["n_significant"] for _, _, rb in single]
        lq = [s["lambda_q95"] for _, _, rb in single for s in rb["scans"]
              if s["ran"] and s.get("family") == "split" and s.get("lambda_q95") is not None]
        fps = fp - fpx
        gaps = [rb["hits"]["split"]["same_chr_max_gap_bp_min"] for _, _, rb in single
                if rb["hits"]["split"]["same_chr_max_gap_bp_min"] is not None]
        locs = sorted({f"{e['chrom'][0]} {min(e['pos']) / 1e6:.1f} × {max(e['pos']) / 1e6:.1f} Mb"
                       for _, _, rb in single for e in rb["hits"]["split"]["examples"]
                       if e["max_gap_bp"]})
        w(f"2. **False positives (single-ancestry founders).** Cross-chromosome far-split "
          f"tuples (the exact null): {fpx} plan-significant hits over {len(single)} runs, "
          f"against an expected number ≤ {bnd:.3g} per run (gate: consistent with alpha — "
          f"{'PASS' if fpx <= 1 else 'FAIL'}). Same-chromosome far-split tuples (beyond the "
          f"LD decay length): {fps} plan-significant hits"
          + (f" (shortest largest gap {min(gaps) / 1e3:.0f} kb; the listed examples lie at "
             + "; ".join(locs[:6]) + ")" if gaps else "")
          + " — long-range LD, not interactions. Far-split λ_q95 "
          + (f"{min(lq):.2f}–{max(lq):.2f}" if lq else "n/a")
          + f". Within-window scans: {min(win):,}–{max(win):,} plan-significant hits per run "
          "(retention cap 10,000 per scan) — haplotype structure (LD), expected, and not "
          "interactions.")
    pooled = [(r, b, rb) for r, b, rb in runs if r["arm"] in ("FOUNDERS", "FOUNDERS_NONE")]
    if pooled:
        def sl(arm):
            v = [s["lambda_q95"] for r, _, rb in pooled if r["arm"] == arm for s in rb["scans"]
                 if s["ran"] and s.get("family") == "split" and s.get("lambda_q95") is not None]
            return (min(v), max(v)) if v else (None, None)

        def nsp(arm):
            return [f"{rb['hits']['split']['n_significant']:,}"
                    + ("+" if rb["hits"]["split"]["truncated"] else "")
                    for r, _, rb in pooled if r["arm"] == arm]
        a0, a1 = sl("FOUNDERS_NONE"), sl("FOUNDERS")
        chosen = sorted({n for r, _, rb in pooled if r["arm"] == "FOUNDERS"
                         for n in rb["plan"]["notes"] if n.startswith("strata:")})
        txt = ("3. **Pooled ancestry.** " + (" ".join(chosen) + ". " if chosen else ""))
        if a0[0] is not None and a1[0] is not None:
            xc = [rb["hits"]["split"]["n_cross_chr"] for r, _, rb in pooled
                  if r["arm"] == "FOUNDERS"]
            x0 = [rb["hits"]["split"]["n_cross_chr"] for r, _, rb in pooled
                  if r["arm"] == "FOUNDERS_NONE"]
            txt += (f"Far-split λ_q95 without strata {a0[0]:.2f}–{a0[1]:.2f}, with the "
                    f"recommended strata {a1[0]:.2f}–{a1[1]:.2f}; plan-significant far-split "
                    f"hits {', '.join(nsp('FOUNDERS_NONE'))} without strata "
                    f"({min(x0):,}–{max(x0):,} of them cross-chromosome) vs "
                    f"{', '.join(nsp('FOUNDERS'))} with (per run; cross-chromosome "
                    f"{min(xc)}–{max(xc)}: the remaining far-split hits are on one chromosome, "
                    "long-range LD as in the single-ancestry arms). ")
        txt += ("Without strata the plan warns that the structure report recommends strata; "
                "its far-split hits are ancestry, not interactions.")
        w(txt)
    sens = [(r, b, rb) for r, b, rb in runs if r["arm"] == "FOUNDERS_B1"]
    for r1, b, rb1 in sens:
        ref = [(r, rb) for r, bb, rb in runs if r["arm"] == "FOUNDERS" and r["device"] == "cpu"
               and bb == b]
        if not ref:
            continue
        r0, rb0 = ref[0]

        def worst(rb):
            v = [s["actual_seconds"] / s["est_seconds"] for s in rb["scans"] if s["ran"]
                 and max(s["est_seconds"], s["actual_seconds"]) >= TOL["cpu"]["short"]]
            return (min(v), max(v)) if v else (float("nan"), float("nan"))
        a0, a1 = worst(rb0), worst(rb1)
        w(f"   *Cost-model sensitivity (FOUNDERS, CPU, {_bud(b)}).* Benchmark length "
          f"{r0['bench_seconds']:g} s: plan total actual / estimate {rb0['total_ratio']:.2f}, "
          f"per-scan {a0[0]:.2f}–{a0[1]:.2f}, planning {r0['planning_seconds']:.0f} s; "
          f"{r1['bench_seconds']:g} s: {rb1['total_ratio']:.2f}, per-scan "
          f"{a1[0]:.2f}–{a1[1]:.2f}, planning {r1['planning_seconds']:.0f} s.")
    # marginal return reading
    w("4. **Marginal return (what extra budget buys).** Per arm and device: the budget "
      "beyond which the plan no longer changes (saturation), the estimated spend there, the "
      "orders covered, and the best detectable ε per order at the largest budget:")
    for r in recs:
        rows = r["marginal_return"]["rows"]
        if not rows:
            continue
        last = rows[-1]
        sat = next((row for row in rows if abs(row["est_seconds"] - last["est_seconds"])
                    <= 0.01 * max(last["est_seconds"], 1e-9)
                    and row["log10_tests"] >= last["log10_tests"] - 1e-9), last)
        m = meta["arms"][r["arm"]]["M"]
        absent = sorted({nc["order"] for nc in
                         r["plans"][str(int(round(last["budget_seconds"])))]["not_covered"]
                         if nc["reason"] == "not powered"} - set(last["orders"]))
        eps = ", ".join(f"k={k}: {v:.3f}" for k, v in last["eps_by_order"].items())
        sat_txt = (f"saturates at {_bud(sat['budget_seconds'])} (spend {_sec(sat['est_seconds'])} s)"
                   if sat is not last or len(rows) == 1 or
                   rows[-2]["est_seconds"] >= 0.99 * last["est_seconds"]
                   else f"still spending at {_bud(last['budget_seconds'])} "
                        f"({_sec(last['est_seconds'])} s)")
        w(f"   - {r['arm']} (M = {m:,}), {r['device']}: {sat_txt}; orders "
          f"{', '.join(map(str, last['orders']))}"
          + (f" (k = {', '.join(map(str, absent))} not powered at any reach)" if absent else "")
          + f"; log10 Σ N {rows[0]['log10_tests']:.2f} → {last['log10_tests']:.2f}; best ε {eps}.")
    w("   Extra budget buys reach (longer windows, wider split blocks) and, on the larger "
      "pooled sample, new orders; it never buys an order whose tables are too sparse: power "
      "is set by the sample size, and more tests raise the joint threshold, so ε at an order "
      "can rise with the budget.")
    rat, cov, worse = [], [], []
    for r, b, rb in runs:
        p, base = rb["plan"], rb["baseline"]
        tp = sum(s["testable_est"] for s in p["scans"])
        tb = sum(s["testable_est"] for s in base["scans"] if s["powered"])
        if tb > 0:
            rat.append(tp / tb)
            if tp < 0.8 * tb:
                big = max(p["scans"], key=lambda s: s["est_seconds"])
                worse.append(f"{r['arm']} {r['device']} {_bud(b)} ({tp / tb:.2f}; largest "
                             f"plan scan {big['name']}, {_sec(big['est_seconds'])} s)")
        cov.append((len({(s["k"], s["family"], s["shape"]) for s in p["scans"]}),
                    len(base["scans"]), sum(not s["powered"] for s in base["scans"]),
                    sum(s["family"] == "split" for s in p["scans"])))
    if rat:
        w(f"5. **Against the naive baseline** (one window per covered order, equal shares of "
          f"the budget, same cost model): plan / baseline testable candidates (the "
          f"baseline's powered windows) "
          f"{min(rat):.2f}–{max(rat):.2f} over {len(rat)} runs (median "
          f"{float(np.median(rat)):.2f}); the plan covers {min(c[0] for c in cov)}–"
          f"{max(c[0] for c in cov)} (order, shape) keys against the baseline's "
          f"{min(c[1] for c in cov)}–{max(c[1] for c in cov)} windows, including "
          f"{min(c[3] for c in cov)}–{max(c[3] for c in cov)} far-split scans (the only "
          "near-null designs, which the baseline lacks); baseline windows unpowered at its own "
          f"joint threshold: {sum(c[2] for c in cov)} over all runs (they would still spend its "
          f"alpha). Plan ≥ 0.8 × baseline in {len(rat) - len(worse)} of "
          f"{len(rat)} runs; where one window already exhausts the grid (GPU, small samples) "
          "the two reach the same count."
          + (" Below it: " + "; ".join(worse) + ". There the plan spent the budget on "
             "securing every (order, shape) key first (the settled objective: breadth before "
             "depth), e.g. a dense k = 2 window whose cost is mostly the annotation of its "
             "10,000 retained LD hits, which the baseline does not cover or covers at the same "
             "cost while dropping far-split designs." if worse else ""))
    return "\n".join(L)


if __name__ == "__main__":
    main()
