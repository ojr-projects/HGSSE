#!/usr/bin/env python
"""M10 (plan §21): synthetic gates for the nearest-first twin search, side by side with the
staged search.

Run from the repository root (CPU, about 6 min with 20 workers; --quick under 1 min):

    .venv/bin/python validation/repro/repro_twins_nearest.py [--quick] [--workers 20]
        -> validation/results/twins_nearest_synth.{json,md}   (--quick: .quick.{json,md})

Gate 1 (null calibration, pure defaults, k = 2-4): the designs of
tests/test_twins_defaults.py (long LD chain; short sequences with half the columns invalid,
L = 100 / 200 / 300, random or in runs, rho 0.2 and 0.6; HIVdb-like triples spanning >= 60 %
of a short sequence), tests/test_twins_k4_calibration.py (k = 4 cross tuples, two chains, four
MAF classes) and LD chains with slowly decaying LD (rho 0.9 / 0.97 / 0.99: decay lengths
about 10 / 33 / 100 loci). Per design n_sets target sets (default 200); criterion: z_rank mean
within +-0.15 and the number of sets with p_rank < 0.05 inside the exact binomial 95 % range.

Gate 3 (min_shift question, plan §21.2 item 3): the short-sequence designs also run
search="nearest" with the overlap fallback switched off (min_shift fixed at span + 1).

Gate 4 (power): XORs planted at sparse pre-specified targets (k = 2, 3, 4) on an LD chain;
power = fraction of sets with p_rank < 0.05, n_twins = 8 for both searches.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "python"))

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import hgsse  # noqa: E402
import hgsse.calibrate as cal  # noqa: E402
from hgsse import synth  # noqa: E402

RESULTS = os.path.join(REPO, "validation", "results")
QUIET = dict(selected=False, n_permutations=0, n_threads=1)
ARMS = ("staged", "nearest")


# ---------------------------------------------------------------------------------------
# Designs: each returns (ds, targets as loci, twin kwargs) for one set index
# ---------------------------------------------------------------------------------------
def _random_targets(rng, lo, hi, n, k, max_off=6, step=1):
    a = rng.choice(np.arange(lo, hi, step), n, replace=False)
    offs = np.sort(np.stack([rng.choice(np.arange(1, max_off + 1), k - 1, replace=False)
                             for _ in range(n)]), axis=1)
    return np.concatenate([a[:, None], a[:, None] + offs], axis=1)


def _ds(X, min_maf=0.05):
    return hgsse.Dataset.from_numpy(X, min_maf=min_maf, compact=False)


def d_long(s, k, rho, L=3000, M=600, n=200):
    X, _ = synth.binary_ld(M=M, L=L, maf=(0.1, 0.5), rho=rho, seed=500 + 10 * k + s)
    T = _random_targets(np.random.default_rng(s), 50, L - 100, n, k, step=7)
    return _ds(X), T, {}


def _short_invalid(L, pattern, seed, rho, M=800):
    X, _ = synth.binary_ld(M=M, L=L, maf=(0.05, 0.5), rho=rho, seed=seed)
    rng = np.random.default_rng(seed + 7)
    bad = np.zeros(L, bool)
    if pattern == "random":
        bad[rng.choice(L, L // 2, replace=False)] = True
    else:
        while bad.sum() < L // 2:
            a = rng.integers(0, L)
            bad[a:a + rng.integers(3, 13)] = True
    X[:, bad] = 0
    return _ds(X)


def d_short(s, k, L, pattern, rho, n=40):
    ds = _short_invalid(L, pattern, 7000 + 1000 * k + L + s, rho)
    v = np.flatnonzero(np.asarray(ds.col_valid) != 0)
    rng = np.random.default_rng(s)
    T = np.array([np.sort(rng.choice(v, k, replace=False)) for _ in range(n)])
    return ds, T, {}


def d_span(s, k, L, n=100, frac=0.6):
    """HIVdb-like: k-tuples spanning >= 60 % of a short sequence (test_twins_defaults._short)."""
    X, _ = synth.binary_ld(M=800, L=L, maf=(0.1, 0.5), rho=0.2, seed=9000 + L + s)
    ds = _ds(X)
    rng = np.random.default_rng(s)
    T = []
    while len(T) < n:
        t = np.sort(rng.choice(L, k, replace=False))
        if t[-1] - t[0] >= frac * L:
            T.append(t)
    return ds, np.array(T), {}


K4_CLASSES = np.array([0.03, 0.2, 0.35, 0.5])
K4_P = np.array([0.4, 0.2, 0.2, 0.2])


def d_k4cross(s, k=4, M=600, L1=3000, PAD=1700, n=200):
    """tests/test_twins_k4_calibration.py: 2 + 2 cross tuples, independent block shifts."""
    from hgsse._native import core

    def freqs(rng, L):
        m = rng.choice(K4_CLASSES, size=L, p=K4_P)
        return np.where(rng.random(L) < 0.5, m, 1 - m)
    d0 = s - s % 4
    xa, _ = synth.binary_ld(M=M, L=L1, maf=freqs, rho=0.5, seed=d0)
    xb, _ = synth.binary_ld(M=M, L=L1, maf=freqs, rho=0.5, seed=d0 + 10_000)
    ds = _ds(np.concatenate([xa, np.zeros((M, PAD), np.uint8), xb], axis=1), min_maf=0.01)
    rng = np.random.default_rng(1000 + s)
    valid = np.asarray(ds.col_valid) != 0
    out, got = [], 0
    while got < n:
        m = 4 * n
        a = rng.integers(0, L1 - 10, m)
        b = rng.integers(0, L1 - 10, m) + L1 + PAD
        T = np.stack([a, a + rng.integers(1, 11, m), b, b + rng.integers(1, 11, m)], axis=1)
        T = np.ascontiguousarray(T[valid[T].all(axis=1)])
        u = np.asarray(core().annotate_columns(ds.bits, T, False, 1)["unidentifiable"])
        out.append(T[u == 0])
        got += int((u == 0).sum())
    return ds, np.concatenate(out)[:n], dict(blocks=(2, 2), block_shift="independent")


def gate1_designs():
    D = []
    for rho in (0.5,):
        for k in (2, 3, 4):
            D.append((f"long L3000 rho{rho} k{k}", "d_long", dict(k=k, rho=rho)))
    for rho in (0.9, 0.97, 0.99):
        for k in (2, 3, 4):
            D.append((f"slow-LD L3000 rho{rho} k{k}", "d_long", dict(k=k, rho=rho)))
    D.append(("k4 cross 2+2 (test_twins_k4_calibration)", "d_k4cross", {}))
    for rho in (0.2, 0.6, 0.9):
        for L in (100, 200, 300):
            for pat in ("random", "runs"):
                for k in (2, 3):
                    if rho == 0.9 and L != 200:
                        continue
                    D.append((f"short L{L} {pat} rho{rho} k{k}", "d_short",
                              dict(k=k, L=L, pattern=pat, rho=rho)))
    for L in (100, 200, 300):
        D.append((f"span>=60% L{L} k3", "d_span", dict(k=3, L=L)))
    return D


FNS = dict(d_long=d_long, d_short=d_short, d_span=d_span, d_k4cross=d_k4cross)


def _one(tr):
    a = tr.aggregate
    sh = np.abs(tr.twin_shift).max(axis=2)[tr.twin_columns[:, :, 0] >= 0]
    return dict(z=a.get("z_rank", float("nan")), p=a.get("p_rank", float("nan")),
                found=float(tr.n_found.mean()), short=float(tr.shortfall.mean()),
                zero=float((tr.n_found == 0).mean()), used=int(tr.used.sum()),
                dist=float(np.median(sh)) if sh.size else float("nan"),
                ms_fallback=float(np.mean(tr.min_shift_level >= 1)))


def run_set(job):
    fn, kw, s, extra_arm = job
    warnings.simplefilter("ignore")
    ds, T, tk = FNS[fn](s, **kw)
    out = {}
    for arm in ARMS:
        tr = cal.twin_background(ds, T, units="loci", seed=s, search=arm, **QUIET, **tk)
        out[arm] = _one(tr)
    if extra_arm:
        cal._NEAREST_OVERLAP_FALLBACK = False
        try:
            tr = cal.twin_background(ds, T, units="loci", seed=s, search="nearest", **QUIET,
                                     **tk)
            out["nearest_fixed_ms"] = _one(tr)
        finally:
            cal._NEAREST_OVERLAP_FALLBACK = True
    return out


def summarise(rows, arm):
    z = np.array([r[arm]["z"] for r in rows], float)
    p = np.array([r[arm]["p"] for r in rows], float)
    ok = np.isfinite(z)
    n = int(ok.sum())
    rec = dict(n_sets=len(rows), n_sets_with_z=n,
               found=float(np.mean([r[arm]["found"] for r in rows])),
               short=float(np.mean([r[arm]["short"] for r in rows])),
               zero=float(np.mean([r[arm]["zero"] for r in rows])),
               dist_median=float(np.nanmedian([r[arm]["dist"] for r in rows]))
               if any(np.isfinite(r[arm]["dist"]) for r in rows) else None,
               ms_fallback=float(np.mean([r[arm]["ms_fallback"] for r in rows])))
    if n >= 2:
        rej = int((p[ok] < 0.05).sum())
        lo, hi = stats.binom.interval(0.95, n, 0.05)
        rec.update(z_mean=float(z[ok].mean()), z_sd=float(z[ok].std(ddof=1)), rej=rej,
                   rej_frac=rej / n, binom95=[int(lo), int(hi)],
                   gate_mean=bool(abs(z[ok].mean()) <= 0.15), gate_rej=bool(lo <= rej <= hi))
        rec["gate"] = bool(rec["gate_mean"] and rec["gate_rej"])
    else:
        rec["gate"] = False
    return rec


def gate1(args, pool):
    out = []
    for name, fn, kw in gate1_designs():
        if args.only and not any(o in name for o in args.only.split(";")):
            continue
        t0 = time.time()
        n_sets = args.sets if fn != "d_k4cross" else args.sets_k4
        extra = fn in ("d_short", "d_span")
        rows = pool.map(run_set, [(fn, kw, s, extra) for s in range(n_sets)], chunksize=1)
        rec = dict(design=name, **{a: summarise(rows, a) for a in
                                   (ARMS + (("nearest_fixed_ms",) if extra else ()))})
        rec["seconds"] = round(time.time() - t0, 1)
        out.append(rec)
        st, ne = rec["staged"], rec["nearest"]
        fx = rec.get("nearest_fixed_ms")
        print(f"[gate1] {name:40s} staged z {st.get('z_mean', float('nan')):+.3f} "
              f"rej {st.get('rej')}/{st['n_sets_with_z']} found {st['found']:.2f} "
              f"{'PASS' if st['gate'] else 'FAIL'} | nearest z "
              f"{ne.get('z_mean', float('nan')):+.3f} "
              f"rej {ne.get('rej')}/{ne['n_sets_with_z']} found {ne['found']:.2f} dist "
              f"{ne['dist_median']} {'PASS' if ne['gate'] else 'FAIL'}"
              + (f" | fixed-ms found {fx['found']:.2f} zero {fx['zero']:.2f} z "
                 f"{fx.get('z_mean', float('nan')):+.3f} {'PASS' if fx['gate'] else 'FAIL'}"
                 if fx else "") + f" ({rec['seconds']} s)", flush=True)
    return out


# ---------------------------------------------------------------------------------------
# Gate 4: power on planted XORs at pre-specified sparse targets
# ---------------------------------------------------------------------------------------
POWER_OFFS = {2: (0, 2), 3: (0, 1, 3), 4: (0, 1, 3, 4)}


def power_set(job):
    k, eps, s, n_t = job
    warnings.simplefilter("ignore")
    spacing = 40
    L = n_t * spacing + 200
    X, _ = synth.binary_ld(M=1000, L=L, maf=(0.2, 0.5), rho=0.3, seed=40_000 + 100 * k + s)
    rng = np.random.default_rng(s)
    starts = np.arange(100, 100 + n_t * spacing, spacing)
    T = starts[:, None] + np.array(POWER_OFFS[k])[None, :]
    for t in T:
        synth.plant_xor(X, tuple(int(x) for x in t), eps, rng, eps_mode="added",
                        parity="auto", inplace=True, on_infeasible="clip")
    ds = _ds(X)
    out = {}
    for arm in ARMS:
        tr = cal.twin_background(ds, T, units="loci", seed=s, search=arm, **QUIET)
        out[arm] = _one(tr)
    return out


def gate4(args, pool):
    out = []
    nts = [int(x) for x in args.power_targets.split(",")]
    for k, eps, n_t in ((2, args.eps2, nts[0]), (3, args.eps3, nts[1]), (4, args.eps4, nts[2])):
        t0 = time.time()
        rows = pool.map(power_set, [(k, eps, s, n_t)
                                    for s in range(args.power_sets)], chunksize=1)
        rec = dict(k=k, eps=eps, n_targets=n_t, n_sets=len(rows))
        for arm in ARMS:
            z = np.array([r[arm]["z"] for r in rows])
            p = np.array([r[arm]["p"] for r in rows])
            rec[arm] = dict(power=float(np.mean(p < 0.05)), z_mean=float(np.nanmean(z)),
                            found=float(np.mean([r[arm]["found"] for r in rows])),
                            dist_median=float(np.nanmedian([r[arm]["dist"] for r in rows])))
        ps, pn = rec["staged"]["power"], rec["nearest"]["power"]
        rec["relative_loss"] = (ps - pn) / ps if ps > 0 else None
        rec["gate"] = bool(ps == 0 or pn >= 0.9 * ps)
        rec["seconds"] = round(time.time() - t0, 1)
        out.append(rec)
        print(f"[gate4] k={k} eps {eps}: power staged {ps:.3f} (z {rec['staged']['z_mean']:.2f}, "
              f"found {rec['staged']['found']:.2f}) nearest {pn:.3f} "
              f"(z {rec['nearest']['z_mean']:.2f}, found {rec['nearest']['found']:.2f}) "
              f"{'PASS' if rec['gate'] else 'FAIL'} ({rec['seconds']} s)", flush=True)
    return out


# ---------------------------------------------------------------------------------------
def _f(x, nd=3, sign=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def write_md(res, path):
    L = ["# M10: nearest-first twin search, synthetic gates", "",
         f"Script `validation/repro/repro_twins_nearest.py`; {res['meta']['sets']} target sets "
         f"per design ({res['meta']['sets_k4']} for the k = 4 cross design), pure defaults "
         "except `search=`. Criterion (plan §21.3 gate 1): z_rank mean within ±0.15 and the "
         "number of sets with p_rank < 0.05 inside the exact binomial 95 % range. "
         "`fixed min_shift` = `search=\"nearest\"` with the overlap fallback switched off "
         "(gate 3 question).", "",
         "## Gate 1: null calibration", "",
         "| design | staged: twins / 8, z_rank mean, rej (range) | gate | nearest: twins / 8, "
         "z_rank mean, rej, median twin distance | gate | fixed min_shift: twins / 8, no twin, "
         "z_rank mean, rej | gate |",
         "|---|---|---|---|---|---|---|"]
    for r in res.get("gate1", []):
        st, ne, fx = r["staged"], r["nearest"], r.get("nearest_fixed_ms")

        def cell(a):
            return (f"{a['found']:.2f}, {_f(a.get('z_mean'), 3, True)}, {a.get('rej', 'n/a')}"
                    f"/{a['n_sets_with_z']} ({a.get('binom95', ['', ''])[0]}–"
                    f"{a.get('binom95', ['', ''])[1]})")
        row = (f"| {r['design']} | {cell(st)} | {'PASS' if st['gate'] else 'FAIL'} | "
               f"{cell(ne)}, {_f(ne['dist_median'], 0)} | {'PASS' if ne['gate'] else 'FAIL'} | ")
        if fx:
            row += (f"{fx['found']:.2f}, {fx['zero']:.0%}, {_f(fx.get('z_mean'), 3, True)}, "
                    f"{fx.get('rej', 'n/a')}/{fx['n_sets_with_z']} | "
                    f"{'PASS' if fx['gate'] else 'FAIL'} |")
        else:
            row += "– | – |"
        L.append(row)
    if res.get("gate4"):
        L += ["", "## Gate 4: power (planted XORs at pre-specified targets, n_twins = 8)", "",
              "| k | eps | targets / set | sets | staged power (z_rank mean, twins) | "
              "nearest power "
              "(z_rank mean, twins, median distance) | relative loss | gate |",
              "|---|---|---|---|---|---|---|---|"]
        for r in res["gate4"]:
            st, ne = r["staged"], r["nearest"]
            L.append(f"| {r['k']} | {r['eps']} | {r['n_targets']} | {r['n_sets']} | "
                     f"{st['power']:.3f} ({st['z_mean']:.2f}, {st['found']:.2f}) | "
                     f"{ne['power']:.3f} ({ne['z_mean']:.2f}, {ne['found']:.2f}, "
                     f"{_f(ne['dist_median'], 0)}) | {_f(r['relative_loss'], 3)} | "
                     f"{'PASS' if r['gate'] else 'FAIL'} |")
    L += ["", f"Runtime {res['meta']['seconds']} s, {res['meta']['workers']} workers."]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sets", type=int, default=200)
    ap.add_argument("--sets-k4", type=int, default=200)
    ap.add_argument("--power-sets", type=int, default=400)
    # planted XOR strength (eps_mode="added": |D| = round(eps M / 2^k) samples, M = 1000) and
    # targets per set, chosen for an intermediate power (pilot runs)
    ap.add_argument("--power-targets", default="60,250,15", help="targets per set, k = 2,3,4")
    ap.add_argument("--eps2", type=float, default=0.03)
    ap.add_argument("--eps3", type=float, default=0.015)
    ap.add_argument("--eps4", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--only", default=None, help="semicolon list of design-name substrings")
    ap.add_argument("--gates", default="1,4")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.quick:
        args.sets, args.sets_k4, args.power_sets = 20, 8, 20
    stem = args.out or os.path.join(RESULTS, "twins_nearest_synth" + (".quick" if args.quick
                                                                      else ""))
    t0 = time.time()
    res = {}
    with Pool(args.workers) as pool:
        if "1" in args.gates.split(","):
            res["gate1"] = gate1(args, pool)
        if "4" in args.gates.split(","):
            res["gate4"] = gate4(args, pool)
    res["meta"] = dict(script="validation/repro/repro_twins_nearest.py", argv=sys.argv[1:],
                       sets=args.sets, sets_k4=args.sets_k4, power_sets=args.power_sets,
                       workers=args.workers, seconds=round(time.time() - t0, 1),
                       hgsse_version=hgsse.__version__)
    with open(stem + ".json", "w") as f:
        json.dump(cal._clean_json(res), f, indent=1)
    write_md(res, stem + ".md")
    print(f"wrote {stem}.json / .md in {res['meta']['seconds']} s")


if __name__ == "__main__":
    main()
