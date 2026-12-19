#!/usr/bin/env python
"""Planning time of the budget allocator (M8c): the same planner calls as
validation/allocator.py (`hgsse.allocator.marginal_return` over the full budget ladder), timed
per arm and device, with a per-phase profile of where the planning time goes.

Run from the repository root:

    .venv/bin/python validation/allocator_plan_time.py                 # 3 repeats
    .venv/bin/python validation/allocator_plan_time.py --repeats 1 --arms EUR_F --devices cpu

Arms as in validation/allocator.py (EUR_F, AFR_F, FOUNDERS with the structure report and the
{super, pop} labelings, FOUNDERS_B1 = FOUNDERS on the CPU with bench_seconds=1.0). Each
repeat clears the in-process benchmark cache, so every repeat measures a cold planner (as the
first call of a session does). The structure report of the founders is computed once and is
not part of the planning time (validation/allocator.py does not count it either).

Phases (exclusive seconds; scans are attributed to the phase that ran them):
  setup.ld_decay / setup.ld_within / setup.summary / setup.strata / setup.other
  power_sample      the pre-flight testable estimate (n_power_samples per configuration)
  cal_seconds       the calibration-scoring rate
  window_ladder     the full-data window ladder (affine fit)
  long.*            the long-window curve: engine re-runs of the ladder's last window,
                    thinned engine runs, annotated runs (per-hit annotation cost)
  key_affine        the two shape scans of split / dilated keys
  large_key         the scaled-top_k re-runs of large split / dilated keys
  prefix_count      prefix counts (curve points and window pricing)
  gpu_warm          GPU warm-up
  allocate          the allocation logic itself (everything else)
Output: validation/results/allocator_plan_time.{json,md} (or --out stem).
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import statistics
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, HERE)
# --pkg DIR: time another copy of the package (e.g. the M8 / M8b allocator for a reference
# measured under the same machine load); parsed before hgsse is imported
if "--pkg" in sys.argv:
    sys.path.insert(0, os.path.abspath(sys.argv[sys.argv.index("--pkg") + 1]))

import hgsse  # noqa: E402
from hgsse import allocator as A  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402
from hgsse import scan_cuda  # noqa: E402
from hgsse import tuner as T  # noqa: E402

import human_ld  # noqa: E402
import human_strata  # noqa: E402

RESULTS = os.path.join(HERE, "results")
LADDER = [7.5, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0]


# ---------------------------------------------------------------------------------------
# Phase profiler: exclusive time per phase (a stack of wrapped calls)
# ---------------------------------------------------------------------------------------
class Prof:
    def __init__(self):
        self.stack = []
        self.excl = {}
        self.counts = {}

    def wrap(self, owner, attr, name):
        orig = getattr(owner, attr, None)
        if orig is None:          # an older package (--pkg) without this function
            return None
        prof = self

        def namer(args, kwargs):
            return name(args, kwargs) if callable(name) else name

        @functools.wraps(orig)
        def w(*args, **kwargs):
            nm = namer(args, kwargs)
            if nm is None:
                return orig(*args, **kwargs)
            prof.stack.append([nm, 0.0])
            t0 = time.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                dt = time.perf_counter() - t0
                _, child = prof.stack.pop()
                prof.excl[nm] = prof.excl.get(nm, 0.0) + dt - child
                prof.counts[nm] = prof.counts.get(nm, 0) + 1
                if prof.stack:
                    prof.stack[-1][1] += dt
        setattr(owner, attr, w)
        return orig

    def reset(self):
        self.stack, self.excl, self.counts = [], {}, {}


PROF = Prof()
TRACE: list = []


def _scan_phase(args, kwargs):
    # (self, topo, device, top_k, annotate, with_hits)
    annotate = kwargs.get("annotate", args[4] if len(args) > 4 else True)
    parent = PROF.stack[-1][0] if PROF.stack else "?"
    return f"{parent}:scan_{'annot' if annotate else 'engine'}"


def install_profiler():
    P = A._Planner
    PROF.wrap(P, "__init__", "setup.other")
    PROF.wrap(A, "ld_decay", "setup.ld_decay")
    PROF.wrap(T, "ld_decay_within_strata", "setup.ld_within")
    import hgsse.hits as H
    PROF.wrap(H, "dataset_summary", "setup.summary")
    PROF.wrap(cal, "_resolve_sample_strata", "setup.strata")
    PROF.wrap(P, "power_sample", "power_sample")
    PROF.wrap(P, "cal_seconds", "cal_seconds")
    PROF.wrap(P, "_measure_window", "window_ladder")
    PROF.wrap(P, "_measure_long_windows", "long")
    PROF.wrap(P, "_measure_key_affine", "key_affine")
    PROF.wrap(P, "_measure_large_key", "large_key")
    PROF.wrap(P, "allocate", "allocate")
    PROF.wrap(A, "prefix_count", "prefix_count")
    PROF.wrap(T, "_gpu_warm_up", "gpu_warm")
    PROF.wrap(P, "_run_bench_scan", _scan_phase)
    orig = P._run_bench_scan
    import inspect
    old_sig = len(inspect.signature(orig).parameters) <= 3

    @functools.wraps(orig)
    def traced(self, topo, device, top_k=A.DEFAULT_TOP_K, annotate=True, with_hits=False):
        parent = PROF.stack[-1][0] if PROF.stack else "?"
        t0 = time.perf_counter()
        if old_sig:                    # M8: _run_bench_scan(topo, device) -> seconds
            r = (orig(self, topo, device), -1)
        else:
            r = orig(self, topo, device, top_k, annotate, True)
        TRACE.append(dict(phase=parent, k=int(topo.k), rows=int(topo.patterns[0].shape[0]),
                          top_k=int(top_k), annotate=bool(annotate), device=device,
                          seconds=time.perf_counter() - t0, hits=int(r[1])))
        return r if with_hits else r[0]
    P._run_bench_scan = traced


# ---------------------------------------------------------------------------------------
def load(args, log):
    data = human_ld.load_slice(args.n_per_chr, False, log)
    sup, pop, fnd = human_strata.read_pedigree(list(data["samples"]))
    out = {}
    for arm, m in (("EUR_F", (sup == "EUR") & fnd), ("AFR_F", (sup == "AFR") & fnd),
                   ("FOUNDERS", fnd)):
        X = data["H"][m]
        ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=0.0)
        out[arm] = (ds, sup[m], pop[m])
    return out


def founders_report(ds, sup, pop, args):
    n = args.n_per_chr
    S = hgsse.Topology.split
    topo = {2: S((1, 1), inner_w=1, gap_min=n), 3: S((1, 2), inner_w=5, gap_min=n),
            4: S((2, 2), inner_w=4, gap_min=n)}
    return cal.structure_report(
        ds, topo, ks=(2, 3, 4), strata={"super": sup, "pop": pop}, scan=False, twins=False,
        n_candidates=args.n_report, seed=args.seed, n_threads=args.threads,
        min_stratum_size=20, device="cpu")


def plan_once(ds, device, akw, args, bench, budget=None):
    """Cold planning: the marginal_return ladder (budget None) or one allocate(budget)."""
    A._BENCH_CACHE.clear()
    PROF.reset()
    TRACE.clear()
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kw = dict(device=device, n_threads=args.threads, seed=args.seed,
                  n_power_samples=args.n_power, bench_seconds=bench, **akw)
        if budget is None:
            mr = A.marginal_return(ds, LADDER[0] / 60.0,
                                   factors=[b / LADDER[0] for b in LADDER], **kw)
            budgets, pl = mr.budgets, mr.plans
        else:
            budgets, pl = [budget], [hgsse.allocate(ds, budget / 60.0, **kw)]
    total = time.perf_counter() - t0
    run = None
    if budget is not None and args.run:
        # G4: the accuracy of the plan at this benchmark length (Plan.run, as
        # validation/allocator.py: the estimate of the scans that ran vs their seconds)
        p = pl[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = p.run(ds, n_threads=args.threads, seed=args.seed)
        rows = [r for r in res.scans if r["ran"]]
        est = sum(r["est_seconds"] for r in rows) + res.gpu_warmup_seconds
        run = dict(est_seconds=est, run_seconds=res.seconds,
                   ratio=res.seconds / max(est, 1e-12),
                   scans=[dict(name=r["name"], device=r["device"], est=r["est_seconds"],
                               actual=r["actual_seconds"]) for r in rows])
    plans = {str(int(round(b))): sorted((s.name, s.device) for s in p.scans)
             for b, p in zip(budgets, pl)}
    ests = {str(int(round(b))): round(p.est_seconds, 3) for b, p in zip(budgets, pl)}
    return total, dict(PROF.excl), dict(PROF.counts), plans, ests, list(TRACE), run


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default="EUR_F,AFR_F,FOUNDERS,FOUNDERS_B1")
    ap.add_argument("--devices", default="cpu,cuda")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-per-chr", type=int, default=5000)
    ap.add_argument("--n-power", type=int, default=1000)
    ap.add_argument("--n-report", type=int, default=20000)
    ap.add_argument("--label", default="")
    ap.add_argument("--single", default=None,
                    help="comma list of budgets (s): time one allocate() per budget instead "
                         "of the marginal_return ladder (planning time vs budget, G4)")
    ap.add_argument("--merge", default=None,
                    help="comma list of result .json files to merge into --out (no runs); "
                         "each row keeps its file's label")
    ap.add_argument("--run", action="store_true",
                    help="with --single: run each plan and record actual / estimate")
    ap.add_argument("--bench", default=None,
                    help="bench_seconds for every arm (default 0.1; FOUNDERS_B1 1.0)")
    ap.add_argument("--pkg", default=None, help="package directory to time instead")
    ap.add_argument("--trace", action="store_true", help="record every benchmark scan")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    stem = args.out or os.path.join(RESULTS, "allocator_plan_time")

    def log(msg):
        print(msg, flush=True)

    if args.merge:
        metas, rows = [], []
        for f in args.merge.split(","):
            with open(f) as fh:
                d = json.load(fh)
            metas.append(d["meta"])
            for r in d["rows"]:
                for x in r["repeats"]:
                    x.pop("trace", None)
                rows.append(dict(r, label=d["meta"].get("label") or os.path.basename(f)))
        out = dict(meta=dict(metas[0], argv=sys.argv[1:], label="merged",
                             merged=[dict(label=m.get("label"), argv=m.get("argv"),
                                          pkg=m.get("pkg")) for m in metas]), rows=rows)
        with open(stem + ".json", "w") as f:
            json.dump(out, f, indent=1, default=A._json_default)
        write_md(out, stem + ".md")
        log(f"wrote {stem}.json / .md")
        return

    install_profiler()
    data = load(args, log)
    devices = [d for d in args.devices.split(",") if d]
    if "cuda" in devices and not scan_cuda.cuda_usable():
        devices.remove("cuda")
    report = None
    rows = []
    for arm in args.arms.split(","):
        dkey = "FOUNDERS" if arm.startswith("FOUNDERS") else arm
        ds, sup, pop = data[dkey]
        akw, bench = {}, 0.1
        if dkey == "FOUNDERS":
            if report is None:
                report = founders_report(ds, sup, pop, args)
            akw = dict(structure=report, strata={"super": sup, "pop": pop},
                       min_stratum_size=20)
        devs = devices
        if arm == "FOUNDERS_B1":
            devs, bench = [d for d in devices if d == "cpu"], 1.0
        if args.bench is not None:
            bench = args.bench if args.bench == "auto" else float(args.bench)
        budgets = ([None] if not args.single else
                   [float(x) for x in args.single.split(",")])
        for dev in devs:
            for budget in budgets:
                reps = []
                for r in range(args.repeats):
                    total, excl, counts, plans, ests, trace, run = plan_once(
                        ds, dev, akw, args, bench, budget)
                    reps.append(dict(total=total, phases=excl, counts=counts, plans=plans,
                                     est=ests, run=run,
                                     **({"trace": trace} if args.trace else {})))
                    if run is not None:
                        log(f"   run: est {run['est_seconds']:.2f} s actual "
                            f"{run['run_seconds']:.2f} s ratio {run['ratio']:.2f}")
                    top = sorted(excl.items(), key=lambda kv: -kv[1])[:8]
                    log(f"[{arm} {dev} {budget or 'ladder'} rep {r}] {total:.2f} s: "
                        + ", ".join(f"{k} {v:.2f}" for k, v in top))
                tots = [x["total"] for x in reps]
                rows.append(dict(arm=arm, device=dev, bench_seconds=bench, budget=budget,
                                 repeats=reps, median=statistics.median(tots),
                                 min=min(tots), max=max(tots)))
                log(f"== {arm} {dev} {budget or 'ladder'}: median {rows[-1]['median']:.2f} s "
                    f"(range {min(tots):.2f}-{max(tots):.2f})")
    out = dict(meta=dict(script="validation/allocator_plan_time.py", argv=sys.argv[1:],
                         label=args.label, pkg=args.pkg, hgsse_file=hgsse.__file__,
                         threads=args.threads, seed=args.seed,
                         n_per_chr=args.n_per_chr, n_power=args.n_power, ladder=LADDER,
                         repeats=args.repeats,
                         note="machine shared with other jobs (load average 6-65 during M8c; see the M8c progress log)"),
               rows=rows)
    with open(stem + ".json", "w") as f:
        json.dump(out, f, indent=1, default=A._json_default)
    write_md(out, stem + ".md")
    log(f"wrote {stem}.json / .md")


def write_md(out, path):
    L = [f"# Allocator planning time ({out['meta'].get('label') or 'M8c'})", "",
         f"`{out['meta']['script']}` {' '.join(out['meta']['argv'])}; threads "
         f"{out['meta']['threads']}; n = cold repeats per row (median and range over them); "
         f"{out['meta']['note']}.", "",
         "| code | arm | device | bench_seconds | planned | n | median (s) | range (s) | "
         "/ 30 s | / 2 min | / 10 min |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out["rows"]:
        m = r["median"]
        b = r.get("budget")
        L.append(f"| {r.get('label') or out['meta'].get('label')} | {r['arm']} | {r['device']} | "
                 f"{r['bench_seconds']} | "
                 f"{'ladder (8 budgets)' if b is None else f'allocate({b:g} s)'} | "
                 f"{len(r['repeats'])} | {m:.1f} | "
                 f"{r['min']:.1f}–{r['max']:.1f} | {m / 30:.2f} | {m / 120:.2f} | "
                 f"{m / 600:.3f} |")
    runs = [(r, x["run"]) for r in out["rows"] for x in r["repeats"] if x.get("run")]
    if runs:
        L += ["", "Plans run (G4 accuracy): estimate of the scans that ran vs their seconds",
              "", "| code | arm | device | bench_seconds | budget (s) | planning (s) | est (s) | "
              "actual (s) | actual / est |", "|---|---|---|---|---|---|---|---|---|"]
        for r, x in runs:
            L.append(f"| {r.get('label') or ''} | {r['arm']} | {r['device']} | {r['bench_seconds']} | "
                     f"{r['budget']:g} | {r['median']:.1f} | {x['est_seconds']:.2f} | "
                     f"{x['run_seconds']:.2f} | {x['ratio']:.2f} |")
    L += ["", "Per-phase exclusive seconds (median over repeats):", ""]
    for r in out["rows"]:
        keys = sorted({k for x in r["repeats"] for k in x["phases"]})
        med = {k: statistics.median([x["phases"].get(k, 0.0) for x in r["repeats"]])
               for k in keys}
        top = sorted(med.items(), key=lambda kv: -kv[1])
        L.append(f"- {r.get('label') or ''} {r['arm']} {r['device']} {r.get('budget') or 'ladder'}"
                 f" (bench {r['bench_seconds']}): " + ", ".join(
            f"{k} {v:.2f}" for k, v in top if v >= 0.05))
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
