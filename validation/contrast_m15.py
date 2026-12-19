"""M15 gates: the two-group contrast exact p without the work cap (tilted windows of the two
groups with a certified error bound, docs/STATISTICS.md "Two-group contrast exact p: tilted
computation").

Run from the repository root (the virtualenv is the main checkout's .venv):

    .venv/bin/python validation/contrast_m15.py            # full  -> results/contrast_m15.{json,md}
    .venv/bin/python validation/contrast_m15.py --quick    # minutes -> results/contrast_m15.quick.*
    .venv/bin/python validation/contrast_m15.py --only c1,c3
    .venv/bin/python validation/contrast_m15.py --base /path/to/pre-M15/python

Sections (docs/IMPLEMENTATION_PLAN.md "M15 progress log"):
  c1  agreement: tilted (forced) vs the M9c enumeration on >= 2,000 random two-group tables
      (k = 2..5, 1..50 strata per group, null, planted contrasts, a strong common term, very
      small p) where the enumeration runs; tilted vs the pure-Python reference on small tables
  c2  bit-identity below the switch: automatic choice = enumeration on >= 2,000 tables (and
      = a pre-M15 build when --base is given)
  c3  the cap: two groups with strata (and without) at M = 5e4 .. 1e6 per group, dense: share
      capped before / after, cost per hit (single thread, median of 3), agreement with an
      independent computation that uses no lgamma (log ratios from the mode in long double,
      numpy linear-space convolution)
  c4  null calibration: rejection at 5 / 1 / 0.1 % on null designs (sparse, tilted forced,
      as M9c B2; and dense designs that were capped, automatic)
  c5  no regression: contrast scans on synthetic designs, every hit column compared with a
      pre-M15 build (--base) or with a forced-enumeration re-annotation

Threads: timings single-threaded (the table functions are serial); scans and annotation with
4 threads. Data: synthetic only.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
from scipy import special, stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results")
NT = 4
MSS = 20


def _setup_path(python_dir):
    sys.path.insert(0, python_dir)


def med_time(f, n=3):
    ts, v = [], None
    for _ in range(n):
        t0 = time.perf_counter()
        v = f()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), v


# =======================================================================================
# Tables
# =======================================================================================
def _bits(k):
    x = np.arange(1 << k)
    return (x[:, None] >> np.arange(k - 1, -1, -1)[None, :]) & 1


def random_two_group(rng, ref, k=None, S=None, Mh=None):
    """Random two-group cell tables (2 S, 2^k), groups [0]*S + [1]*S: per-cell sizes and
    allele frequencies around a base, group sizes equal or 3:1, effect none .. extreme in
    group 1 only (a contrast), or a strong k-way term shared by both groups (null contrast
    with 0 far in each group's own tail)."""
    k = int(rng.integers(2, 6)) if k is None else k
    S = int(rng.choice([1, 2, 3, 5, 10, 20, 50])) if S is None else S
    base = float(rng.choice([0.5, 0.3, 0.1, 0.05]))
    Mh = int(rng.choice([25, 60, 150, 400, 1000, 3000])) if Mh is None else Mh
    eff = str(rng.choice(["null", "null", "weak", "mid", "strong", "extreme", "common"]))
    ratio = float(rng.choice([1.0, 1.0, 1 / 3, 3.0]))
    bits = _bits(k)
    s = ref.sign_vector(k).astype(np.int64)
    out = []
    for g in range(2):
        for _ in range(S):
            n = max(5, int(Mh * (ratio if g == 1 else 1.0) * rng.uniform(0.3, 1.7)))
            ph = np.clip(base * rng.uniform(0.5, 1.5, size=k), 0.005, 0.995)
            pr = np.prod(np.where(bits == 1, ph, 1 - ph), axis=1)
            t = rng.multinomial(n, pr).astype(np.int64)
            if (eff != "null" and g == 1) or eff == "common":
                frac = dict(weak=0.02, mid=0.08, strong=0.3, extreme=1.0, common=0.3)[eff]
                sg = 1 if (rng.random() < 0.85 or eff == "common") else -1
                cap = int(t[s < 0].min()) if sg > 0 else int(t[s > 0].min())
                u = min(cap, int(round(frac * n / (1 << k) + 0.5)))
                t = t + sg * u * s
            out.append(t)
    return dict(k=k, S=S, base=base, Mh=Mh, effect=eff, ratio=ratio, T=np.stack(out),
                g=np.repeat([0, 1], S).astype(np.int32))


def loglinear_cells(rng, ref, k, n_cells, n, theta, beta_sd=0.5, pair_sd=0.3, theta_g=None):
    """Multinomial cell tables from a log-linear model: main effects N(0, beta_sd) per site
    and cell, pairwise terms N(0, pair_sd) per pair and cell (k >= 3), k-way term `theta`
    (theta_g: per-cell override)."""
    bits = _bits(k)
    s = ref.sign_vector(k).astype(float)
    out = []
    for i in range(n_cells):
        lm = bits @ rng.normal(0.0, beta_sd, k)
        if k >= 3:
            for a in range(k):
                for b in range(a + 1, k):
                    lm = lm + rng.normal(0.0, pair_sd) * bits[:, a] * bits[:, b]
        th = theta if theta_g is None else theta_g[i]
        lm = lm + th * s / (1 << k)
        p = np.exp(lm - lm.max())
        out.append(rng.multinomial(n, p / p.sum()))
    return np.asarray(out, dtype=np.int64)


# =======================================================================================
# Independent computation for large M (no lgamma)
# =======================================================================================
def _cell_mode_logw(t, s, cut):
    """(u_lo, ln w(u) - ln w(mode) for u = u_lo..) over the u within `cut` nats of the mode,
    from the log ratios r(j) = ln w(j+1) - ln w(j) = sum_{s=+1} ln(c - j) - sum_{s=-1}
    ln(c + j + 1), accumulated outward from the mode in long double."""
    c = t.astype(np.longdouble)
    cp, cm = c[s > 0], c[s < 0]
    lo, hi = -int(t[s < 0].min()), int(t[s > 0].min())
    if hi == lo:
        return lo, np.zeros(1)
    j = np.arange(lo, hi, dtype=np.int64).astype(np.longdouble)
    r = (np.log(cp[None, :] - j[:, None]).sum(1) - np.log(cm[None, :] + j[:, None] + 1).sum(1))
    m = int(np.sum(r > 0))            # r is decreasing: mode = lo + #(r > 0)
    right = np.cumsum(r[m:])          # ln w(mode + i) - ln w(mode), i = 1..
    left = np.cumsum(-r[:m][::-1])    # ln w(mode - i) - ln w(mode), i = 1..
    right = right[right >= -cut]
    left = left[left >= -cut]
    lw = np.concatenate([left[::-1], [0.0], right]).astype(np.float64)
    return lo + m - left.size, lw


def _group_lin(T, rows, s, cut=700.0):
    dist, off, lsc = np.ones(1), 0, 0.0
    for h in rows:
        ulo, lw = _cell_mode_logw(T[h], s, cut)
        dist = np.convolve(dist, np.exp(lw))
        off += ulo
        mx = dist.max()
        dist = dist / mx
        lsc += math.log(mx)
        kk = np.flatnonzero(dist >= 1e-300)
        dist = dist[kk[0]:kk[-1] + 1]
        off += int(kk[0])
    return off, np.log(dist) + lsc


def independent_log10_p(ref, T, g, mss=MSS):
    """Two-group exact contrast p by an independent route: per cell ln w relative to its mode
    from long-double log ratios (no lgamma), cells kept within 700 nats of their mode, group
    laws by numpy linear-space convolution (truncated at 1e-300 of their maximum), then
    P(v) = W_0(v) W_1(-v) and the two-sided rule. NaN if v = 0 falls outside the kept range."""
    k = int(T.shape[1]).bit_length() - 1
    s = ref.sign_vector(k)
    inf = ref.stratum_informative(T, mss)
    o0, w0 = _group_lin(T, np.flatnonzero(inf & (g == 0)), s)
    o1, w1 = _group_lin(T, np.flatnonzero(inf & (g == 1)), s)
    vlo, vhi = max(o0, -(o1 + w1.size - 1)), min(o0 + w0.size - 1, -o1)
    if not (vlo <= 0 <= vhi):
        return float("nan")
    v = np.arange(vlo, vhi + 1)
    lp = w0[v - o0] + w1[-v - o1]
    lp0 = lp[-vlo]
    sel = lp <= lp0 + math.log1p(1e-7)
    return min(0.0, float((special.logsumexp(lp[sel]) - special.logsumexp(lp)) / math.log(10)))


# =======================================================================================
# Baseline (pre-M15 build) worker: runs in a subprocess with the old package on sys.path
# =======================================================================================
def baseline_worker(job_path, out_path):
    job = np.load(job_path, allow_pickle=True)
    kind = str(job["kind"])
    from hgsse._native import core
    C = core()
    if kind == "tables":
        n = int(job["n"])
        out = np.empty(n)
        cap = np.zeros(n, bool)
        for i in range(n):
            d = C.exact_log10_p_contrast(job[f"T{i}"], job[f"g{i}"], 2, MSS)
            out[i] = d["log10_p"]
            cap[i] = d["capped"]
        np.savez(out_path, log10_p=out, capped=cap)
    elif kind == "scans":
        res = {}
        for i, design in enumerate(json.loads(str(job["designs"]))):
            h = run_design(design)
            for key, val in hit_arrays(h).items():
                res[f"d{i}__{key}"] = val
        np.savez(out_path, **res)


def run_design(design):
    import hgsse
    from hgsse import synth as SY
    X, groups, _ = SY.binary_groups_blocks(design["sizes"], design["n_blocks"], design["k"],
                                           theta=np.asarray(design["theta"], float),
                                           seed=design["seed"])
    ds = hgsse.Dataset.from_numpy(X)
    strata = None
    if design.get("n_strata"):
        strata = np.random.default_rng(design["seed"] + 1).integers(0, design["n_strata"], ds.M)
    topo = hgsse.Topology.window(design["k"], design["window"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return hgsse.scan(ds, topo, contrast=groups, strata=strata, top_k=design["top_k"],
                          device="cpu", n_threads=NT).hits


def hit_arrays(h):
    out = dict(rank=np.asarray(h.rank), score=np.asarray(h.score), loci=np.asarray(h.loci),
               columns=np.asarray(h.columns))
    for key, val in h.data.items():
        a = np.asarray(val)
        if a.dtype == object:
            a = np.asarray([str(x) for x in a.reshape(-1)])
        out[key] = a
    return out


def run_baseline(base, kind, payload):
    with tempfile.TemporaryDirectory() as td:
        job = os.path.join(td, "job.npz")
        out = os.path.join(td, "out.npz")
        np.savez(job, kind=kind, **payload)
        env = dict(os.environ, PYTHONPATH=base)
        subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--worker", job, out,
                        "--base", base], check=True, env=env)
        with np.load(out) as f:
            return {k: f[k] for k in f.files}


# =======================================================================================
# Gates
# =======================================================================================
def c1(quick, log):
    from hgsse import reference as R
    from hgsse._native import core
    C = core()
    rng = np.random.default_rng(2027)
    target = 200 if quick else 2000
    rows, n_drawn = [], 0
    while len(rows) < target:
        n_drawn += 1
        d = random_two_group(rng, R)
        T, g = d["T"], d["g"]
        a = C.exact_log10_p_contrast(T, g, 2, MSS)
        if a["method"] == "trivial" or a["predicted_work"] > (3e6 if quick else 3e7):
            continue
        e = C.exact_log10_p_contrast(T, g, 2, MSS, max_points=int(5e7), method="enumeration")
        if e["capped"]:
            continue
        t = C.exact_log10_p_contrast(T, g, 2, MSS, method="tilted")
        rows.append(dict(k=d["k"], S=d["S"], Mh=d["Mh"], effect=d["effect"], ratio=d["ratio"],
                         predicted_work=a["predicted_work"], enumeration=e["log10_p"],
                         tilted=t["log10_p"], err=abs(t["log10_p"] - e["log10_p"]),
                         fallback=bool(t["fallback"]), bound_ln=t["error_bound"],
                         n_windows=t["n_windows"]))
    err = np.array([r["err"] for r in rows])
    lp = np.array([r["enumeration"] for r in rows])
    fb = int(sum(r["fallback"] for r in rows))
    cert = np.array([not r["fallback"] for r in rows])
    by_p = []
    for name, m in (("p > 1e-2", lp > -2), ("1e-2 .. 1e-12", (lp <= -2) & (lp > -12)),
                    ("1e-12 .. 1e-100", (lp <= -12) & (lp > -100)),
                    ("1e-100 .. 1e-300", (lp <= -100) & (lp > -300)), ("< 1e-300", lp <= -300)):
        if m.any():
            by_p.append(dict(range=name, n=int(m.sum()), max_err=float(err[m].max()),
                             median_err=float(np.median(err[m]))))
    by = dict(k={int(k): int(np.sum([r["k"] == k for r in rows])) for k in range(2, 6)},
              S={int(S): int(np.sum([r["S"] == S for r in rows])) for S in sorted({r["S"] for r in rows})},
              effect={e: int(np.sum([r["effect"] == e for r in rows])) for e in sorted({r["effect"] for r in rows})})
    log(f"  C1 tilted vs enumeration: n={len(rows)} (drawn {n_drawn}), max |dlog10 p| "
        f"{err.max():.2e} (certified only {err[cert].max() if cert.any() else 0:.2e}), median "
        f"{np.median(err):.1e}, fallbacks {fb}, min log10 p {lp.min():.1f}, max bound (ln) "
        f"{max(r['bound_ln'] for r in rows):.1e}")
    # pure-Python reference on small tables
    refrows = []
    rng2 = np.random.default_rng(78)
    while len(refrows) < (30 if quick else 300):
        d = random_two_group(rng2, R, S=int(rng2.choice([1, 2, 3, 5])),
                             Mh=int(rng2.choice([25, 60, 150])))
        T, g = d["T"], d["g"]
        a = C.exact_log10_p_contrast(T, g, 2, MSS)
        if a["method"] == "trivial" or a["predicted_work"] > 2e5:
            continue
        rv = R.exact_log10_p_contrast_cells(T, g, 2, MSS)
        t = C.exact_log10_p_contrast(T, g, 2, MSS, method="tilted")
        refrows.append(dict(k=d["k"], S=d["S"], ref=rv, tilted=t["log10_p"],
                            err=abs(t["log10_p"] - rv), fallback=bool(t["fallback"])))
    eref = np.array([r["err"] for r in refrows])
    log(f"  C1 tilted vs Python reference: n={len(refrows)}, max {eref.max():.2e}, fallbacks "
        f"{sum(r['fallback'] for r in refrows)}, min log10 p {min(r['ref'] for r in refrows):.1f}")
    return dict(n=len(rows), n_drawn=n_drawn, max_err=float(err.max()),
                max_err_certified=float(err[cert].max()) if cert.any() else None,
                median_err=float(np.median(err)), n_fallback=fb, min_log10_p=float(lp.min()),
                n_below_1e100=int(np.sum(lp <= -100)), n_below_1e300=int(np.sum(lp <= -300)),
                max_bound_ln=float(max(r["bound_ln"] for r in rows)),
                max_windows=int(max(r["n_windows"] for r in rows)), by_p=by_p, counts=by,
                reference=dict(n=len(refrows), max_err=float(eref.max()),
                               n_fallback=int(sum(r["fallback"] for r in refrows)),
                               min_log10_p=float(min(r["ref"] for r in refrows))))


def c2(quick, log, base):
    from hgsse import reference as R
    from hgsse._native import core
    C = core()
    rng = np.random.default_rng(31)
    target = 300 if quick else 2000
    below, above, tabs = [], 0, []
    while len(below) < target:
        d = random_two_group(rng, R)
        T, g = d["T"], d["g"]
        a = C.exact_log10_p_contrast(T, g, 2, MSS)
        if a["method"] == "tilted":
            above += 1
            continue
        if a["method"] == "trivial":
            continue
        e = C.exact_log10_p_contrast(T, g, 2, MSS, method="enumeration")
        below.append((a["log10_p"], e["log10_p"], bool(a["capped"]), bool(e["capped"])))
        tabs.append((T, g))
    same = sum(np.float64(x).tobytes() == np.float64(y).tobytes() and cx == cy
               for x, y, cx, cy in below)
    out = dict(n=len(below), bit_identical_enumeration=int(same), n_above_switch=above,
               n_capped=int(sum(c for _, _, c, _ in below)))
    msg = (f"  C2 below the switch: {same}/{len(below)} bit-identical to method='enumeration'; "
           f"{above} drawn tables above it went tilted")
    if base:
        payload = dict(n=len(tabs))
        for i, (T, g) in enumerate(tabs):
            payload[f"T{i}"] = T
            payload[f"g{i}"] = g
        b = run_baseline(base, "tables", payload)
        sb = sum(np.float64(x[0]).tobytes() == np.float64(y).tobytes()
                 for x, y in zip(below, b["log10_p"]))
        out["bit_identical_pre_m15"] = int(sb)
        msg += f"; {sb}/{len(below)} bit-identical to the pre-M15 build"
    log(msg)
    return out


def c3(quick, log):
    from hgsse import reference as R
    from hgsse._native import core
    C = core()
    ks = (2, 3) if quick else (2, 3, 4, 5)
    Ms = (50000, 100000) if quick else (50000, 100000, 300000, 1000000)
    Ss = (2, 4) if quick else (1, 2, 4, 10, 50)
    effs = (0.0, 30.0) if quick else (0.0, 6.0, 30.0)
    alleles = (("balanced", 0.5),) if quick else (("balanced", 0.5), ("rare", 0.1))
    rows = []
    for k in ks:
        for M in Ms:
            for S in Ss:
                for al, maf in alleles:
                    for z in effs:
                        rng = np.random.default_rng(k * 1000 + S * 10 + int(z) + (M // 1000))
                        beta = math.log(maf / (1 - maf))
                        # theta difference giving about z sd at this size (planted in group 1)
                        th1 = z * (1 << k) / math.sqrt(M) * (1.0 if maf == 0.5 else 2.5)
                        T = np.concatenate([
                            loglinear_cells(rng, R, k, S, M // S, 0.0, beta_sd=0.3)
                            + 0, loglinear_cells(rng, R, k, S, M // S, th1, beta_sd=0.3)])
                        if maf != 0.5:   # shift every site's frequency towards maf
                            T = np.concatenate([
                                _rare_cells(rng, R, k, S, M // S, 0.0, maf),
                                _rare_cells(rng, R, k, S, M // S, th1, maf)])
                        g = np.repeat([0, 1], S).astype(np.int32)
                        t0 = time.perf_counter()
                        bef = C.exact_log10_p_contrast(T, g, 2, MSS, method="enumeration")
                        tb = time.perf_counter() - t0
                        ta, aft = med_time(lambda: C.exact_log10_p_contrast(T, g, 2, MSS))
                        ind = independent_log10_p(R, T, g)
                        row = dict(k=k, M_per_group=M, S=S, alleles=al, z=z,
                                   capped_before=bool(bef["capped"]), before_s=tb,
                                   before_log10_p=bef["log10_p"], after_s=ta,
                                   method=aft["method"], capped_after=bool(aft["capped"]),
                                   log10_p=aft["log10_p"], bound_ln=aft["error_bound"],
                                   n_windows=aft["n_windows"], predicted_work=aft["predicted_work"],
                                   independent=ind, err_independent=abs(aft["log10_p"] - ind))
                        if not bef["capped"]:
                            row["err_before"] = abs(aft["log10_p"] - bef["log10_p"])
                        rows.append(row)
                        log(f"  C3 k={k} M={M:>7}/group S={S:>2} {al:<8} z={z:>4.0f}: before "
                            f"{'capped' if bef['capped'] else 'exact '} {tb * 1e3:7.1f} ms; after "
                            f"{aft['method']:<11} {ta * 1e3:7.2f} ms log10 p {aft['log10_p']:10.4f} "
                            f"|d indep| {row['err_independent']:.1e}"
                            + (f" |d before| {row['err_before']:.1e}" if "err_before" in row else ""))
    cap_b = [r for r in rows if r["capped_before"]]
    worst = {M: max(r["after_s"] for r in rows if r["M_per_group"] == M) for M in Ms}
    return dict(rows=rows, n=len(rows), n_capped_before=len(cap_b),
                n_capped_after=int(sum(r["capped_after"] for r in rows)),
                n_capped_before_now_exact=int(sum(not r["capped_after"] for r in cap_b)),
                max_err_independent=float(max(r["err_independent"] for r in rows)),
                max_err_before=float(max([r["err_before"] for r in rows if "err_before" in r],
                                         default=0.0)),
                worst_after_s_by_M={int(M): float(v) for M, v in worst.items()},
                median_after_s_by_M={int(M): float(np.median([r["after_s"] for r in rows
                                                               if r["M_per_group"] == M]))
                                     for M in Ms},
                median_before_capped_s=float(np.median([r["before_s"] for r in cap_b])) if cap_b else None)


def _rare_cells(rng, ref, k, n_cells, n, theta, maf):
    bits = _bits(k)
    s = ref.sign_vector(k).astype(float)
    out = []
    for _ in range(n_cells):
        ph = np.clip(maf * rng.uniform(0.6, 1.4, size=k), 0.01, 0.99)
        lm = bits @ np.log(ph / (1 - ph)) + theta * s / (1 << k)
        p = np.exp(lm - lm.max())
        out.append(rng.multinomial(n, p / p.sum()))
    return np.asarray(out, dtype=np.int64)


def c4(quick, log):
    from hgsse import reference as R
    from hgsse._native import core
    C = core()
    levels = (0.05, 0.01, 0.001)
    out = dict(sparse=[], dense=[])
    nrep = 300 if quick else 2000
    # (a) sparse null tables (M9c B2 designs, two groups): tilted forced vs enumeration
    for S in ((1, 4) if quick else (1, 4, 10)):
        for k in ((2, 3) if quick else (2, 3, 4)):
            for mean in (2, 6):
                rng = np.random.default_rng(100 * S + 10 * k + mean)
                lt, le, fb, n_test = [], [], 0, 0
                for _ in range(nrep):
                    tabs = []
                    bits = _bits(k)
                    for _c in range(2 * S):
                        beta = rng.normal(0.0, 0.7, k)
                        lm = bits @ beta + 0.8 * R.sign_vector(k) / (1 << k)
                        if k >= 3:
                            for a in range(k):
                                for b in range(a + 1, k):
                                    lm = lm + rng.normal(0, 0.5) * bits[:, a] * bits[:, b]
                        m = np.exp(lm)
                        tabs.append(rng.poisson(m / m.mean() * mean))
                    T = np.asarray(tabs, dtype=np.int64)
                    g = np.repeat([0, 1], S).astype(np.int32)
                    t = C.exact_log10_p_contrast(T, g, 2, 1, method="tilted")
                    if t["method"] == "trivial":
                        continue
                    e = C.exact_log10_p_contrast(T, g, 2, 1, method="enumeration")
                    n_test += 1
                    fb += int(t["fallback"])
                    lt.append(t["log10_p"])
                    le.append(e["log10_p"])
                lt, le = np.asarray(lt), np.asarray(le)
                row = dict(S=S, k=k, mean_count=mean, n_testable=n_test, n_fallback=fb,
                           max_diff=float(np.max(np.abs(lt - le))) if n_test else 0.0,
                           **{f"rej_{a:g}": float(np.mean(lt <= math.log10(a))) for a in levels})
                out["sparse"].append(row)
                log(f"  C4 sparse 2 x {S} strata k={k} mean {mean}: n={n_test} rejection "
                    + " / ".join(f"{100 * row[f'rej_{a:g}']:.2f} %" for a in levels)
                    + f" (tilted forced; |d| vs enumeration {row['max_diff']:.1e}, fallbacks {fb})")
    # (b) dense null designs that the enumeration caps: automatic choice
    nd = 200 if quick else 2000
    designs = [(2, 4, 100000), (3, 4, 100000)] if quick else \
        [(2, 4, 100000), (3, 4, 100000), (2, 10, 200000), (4, 4, 100000), (2, 2, 1000000)]
    for k, S, M in designs:
        rng = np.random.default_rng(k * 7 + S)
        lp, meth, lasym = [], {}, []
        for _ in range(nd):
            T = loglinear_cells(rng, R, k, 2 * S, M // S, 0.4, beta_sd=0.5)
            g = np.repeat([0, 1], S).astype(np.int32)
            a = C.exact_log10_p_contrast(T, g, 2, MSS)
            meth[a["method"] + ("/capped" if a["capped"] else "")] = \
                meth.get(a["method"] + ("/capped" if a["capped"] else ""), 0) + 1
            lp.append(a["log10_p"])
            gc = C.g2_contrast(T, g, 2, MSS)
            lasym.append(R.asymptotic_log10_p(gc["g2_contrast"]))
        lp = np.asarray(lp)
        n = lp.size
        row = dict(k=k, S=S, M_per_group=M, n=n, methods=meth,
                   ks_uniform_p=float(stats.kstest(10 ** lp, "uniform").pvalue),
                   **{f"rej_{a:g}": float(np.mean(lp <= math.log10(a))) for a in levels},
                   **{f"rej_{a:g}_upper95": float(stats.beta.ppf(0.975, np.sum(lp <= math.log10(a)) + 1,
                                                                  n - np.sum(lp <= math.log10(a))))
                      for a in levels},
                   **{f"asym_rej_{a:g}": float(np.mean(np.asarray(lasym) <= math.log10(a)))
                      for a in levels})
        out["dense"].append(row)
        log(f"  C4 dense 2 x {S} strata k={k} M={M}/group: n={n} methods {meth} rejection "
            + " / ".join(f"{100 * row[f'rej_{a:g}']:.2f} %" for a in levels)
            + f"; KS p {row['ks_uniform_p']:.2f}; asymptotic "
            + " / ".join(f"{100 * row[f'asym_rej_{a:g}']:.2f} %" for a in levels))
    return out


C5_DESIGNS = [
    dict(name="2 groups, k=2", sizes=[600, 400], n_blocks=12, k=2, theta=[0.0, 1.5], seed=1,
         window=4, top_k=40),
    dict(name="2 groups, k=3", sizes=[700, 500], n_blocks=8, k=3, theta=[0.0, 2.5], seed=2,
         window=5, top_k=40),
    dict(name="2 groups x 3 strata, k=2", sizes=[900, 900], n_blocks=10, k=2,
         theta=[0.0, 1.5], seed=3, window=4, top_k=40, n_strata=3),
    dict(name="2 groups x 2 strata, k=3", sizes=[1200, 800], n_blocks=8, k=3,
         theta=[0.0, 2.5], seed=4, window=5, top_k=40, n_strata=2),
    dict(name="3 groups, k=2", sizes=[500, 400, 300], n_blocks=10, k=2,
         theta=[0.0, 1.5, 0.0], seed=5, window=4, top_k=40),
    dict(name="2 groups x 4 strata, k=2, M = 2e5 (capped before)", sizes=[100000, 100000],
         n_blocks=6, k=2, theta=[0.0, 0.05], seed=6, window=3, top_k=30, n_strata=4),
    dict(name="2 groups x 4 strata, k=3, M = 1e5 (capped before)", sizes=[50000, 50000],
         n_blocks=5, k=3, theta=[0.0, 0.1], seed=7, window=4, top_k=30, n_strata=4),
]
_EXACT_COLS = ("log10_p_exact", "log10_p_exact_bonf", "log10_p_exact_testable_bonf",
               "exact_capped")


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return np.zeros(a.shape[:1] if a.ndim else (1,), bool)
    if a.dtype.kind == "f":
        eq = (a == b) | (np.isnan(a) & np.isnan(b))
    else:
        eq = a == b
    return eq.reshape(eq.shape[0], -1).all(axis=1) if eq.ndim > 1 else np.atleast_1d(eq)


def c5(quick, log, base):
    designs = C5_DESIGNS if not quick else C5_DESIGNS[:3] + C5_DESIGNS[5:6]
    new = {i: hit_arrays(run_design(d)) for i, d in enumerate(designs)}
    if base:
        b = run_baseline(base, "scans", dict(designs=json.dumps(designs)))
        old = {i: {key.split("__", 1)[1]: v for key, v in b.items() if key.startswith(f"d{i}__")}
               for i in range(len(designs))}
        against = "pre-M15 build"
    else:
        old = {}
        for i, d in enumerate(designs):  # forced-enumeration re-annotation of the same hits
            h = run_design(d)
            old[i] = hit_arrays(h)
        against = "the same build (no --base given)"
    rows = []
    for i, d in enumerate(designs):
        a, o = new[i], old[i]
        cols_new, cols_old = set(a), set(o)
        diff_cols = []
        for key in sorted(cols_new & cols_old):
            same = _same(a[key], o[key])
            if not same.all():
                diff_cols.append((key, int((~same).sum())))
        capped_old = np.asarray(o.get("exact_capped", np.zeros(0, bool)), bool)
        changed = np.zeros_like(capped_old)
        for key in ("log10_p_exact",):
            if key in a and key in o:
                changed |= ~_same(a[key], o[key])
        only_capped = bool(np.all(capped_old[changed])) if changed.any() else True
        other = [c for c, _ in diff_cols if c not in _EXACT_COLS]
        now_finite = int(np.sum(capped_old & np.isfinite(np.asarray(a["log10_p_exact"]))))
        row = dict(design=d["name"], n_hits=int(len(a["rank"])), differing_columns=diff_cols,
                   other_columns_differ=other, n_capped_before=int(capped_old.sum()),
                   n_capped_after=int(np.sum(a["exact_capped"])),
                   n_capped_now_exact=now_finite, changes_only_where_capped=only_capped,
                   new_columns=sorted(cols_new - cols_old), dropped_columns=sorted(cols_old - cols_new))
        rows.append(row)
        log(f"  C5 {d['name']}: {row['n_hits']} hits; vs {against}: columns differing "
            f"{diff_cols or 'none'}; capped before {row['n_capped_before']} -> after "
            f"{row['n_capped_after']}; changes only where capped: {only_capped}")
    return dict(against=against, rows=rows)


# =======================================================================================
# Output
# =======================================================================================
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return x


def write_md(out, path):
    L = [f"# M15: two-group contrast exact p without the cap ({'quick' if out['quick'] else 'full'})",
         "", f"Generated by `validation/contrast_m15.py`; {out['provenance']}.", ""]
    if "c1" in out:
        r = out["c1"]
        L += ["## C1 agreement", "",
              f"- tilted (forced) vs the M9c enumeration: {r['n']} tables (drawn {r['n_drawn']}), "
              f"max |Δlog10 p| {r['max_err']:.2e} (median {r['median_err']:.1e}); "
              f"{r['n_fallback']} not certified (fell back to the enumeration); min log10 p "
              f"{r['min_log10_p']:.1f} ({r['n_below_1e100']} below 1e-100, {r['n_below_1e300']} "
              f"below 1e-300); largest certified bound {r['max_bound_ln']:.1e} (ln).",
              f"- tilted vs `reference.exact_log10_p_contrast_cells`: {r['reference']['n']} small "
              f"tables, max {r['reference']['max_err']:.2e}.", "",
              "| p range | n | max err | median err |", "|---|---:|---:|---:|"]
        L += [f"| {b['range']} | {b['n']} | {b['max_err']:.1e} | {b['median_err']:.1e} |"
              for b in r["by_p"]]
        L += ["", f"Counts: {json.dumps(r['counts'])}", ""]
    if "c2" in out:
        r = out["c2"]
        L += ["## C2 bit-identity below the switch", "",
              f"- {r['bit_identical_enumeration']}/{r['n']} bit-identical to method='enumeration'"
              + (f"; {r['bit_identical_pre_m15']}/{r['n']} to the pre-M15 build"
                 if "bit_identical_pre_m15" in r else "")
              + f"; {r['n_above_switch']} drawn tables were above the switch.", ""]
    if "c3" in out:
        r = out["c3"]
        L += ["## C3 the cap", "",
              f"- {r['n']} tables; capped before {r['n_capped_before']}, of which now exact "
              f"{r['n_capped_before_now_exact']}; capped after {r['n_capped_after']}.",
              f"- max |Δlog10 p| vs the independent computation {r['max_err_independent']:.1e}; vs "
              f"the enumeration where it was not capped {r['max_err_before']:.1e}.",
              f"- cost per hit (single thread, median of 3): worst by M per group "
              + ", ".join(f"{M}: {v * 1e3:.1f} ms" for M, v in r["worst_after_s_by_M"].items())
              + "; median " + ", ".join(f"{M}: {v * 1e3:.1f} ms"
                                        for M, v in r["median_after_s_by_M"].items())
              + (f"; a capped enumeration took {r['median_before_capped_s'] * 1e3:.0f} ms (median)"
                 if r["median_before_capped_s"] else "") + ".", "",
              "| k | M/group | S | alleles | z | before | after | method | log10 p | |Δ indep| |",
              "|---|---:|---:|---|---:|---|---:|---|---:|---:|"]
        for x in r["rows"]:
            L.append(f"| {x['k']} | {x['M_per_group']} | {x['S']} | {x['alleles']} | {x['z']:g} | "
                     f"{'capped' if x['capped_before'] else 'exact'} {x['before_s'] * 1e3:.0f} ms | "
                     f"{x['after_s'] * 1e3:.2f} ms | {x['method']} | {x['log10_p']:.4f} | "
                     f"{x['err_independent']:.1e} |")
        L.append("")
    if "c4" in out:
        r = out["c4"]
        L += ["## C4 null calibration", "", "Sparse (tilted forced; M9c B2 designs, two groups):", "",
              "| strata | k | mean count | n | 5 % | 1 % | 0.1 % | max |Δ| vs enumeration | fallbacks |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for x in r["sparse"]:
            L.append(f"| {x['S']} | {x['k']} | {x['mean_count']} | {x['n_testable']} | "
                     f"{100 * x['rej_0.05']:.2f} % | {100 * x['rej_0.01']:.2f} % | "
                     f"{100 * x['rej_0.001']:.2f} % | {x['max_diff']:.1e} | {x['n_fallback']} |")
        L += ["", "Dense (capped before M15; automatic):", "",
              "| k | strata | M/group | n | methods | 5 % | 1 % | 0.1 % | KS p | asymptotic 5 % |",
              "|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
        for x in r["dense"]:
            L.append(f"| {x['k']} | {x['S']} | {x['M_per_group']} | {x['n']} | {x['methods']} | "
                     f"{100 * x['rej_0.05']:.2f} % (≤ {100 * x['rej_0.05_upper95']:.1f}) | "
                     f"{100 * x['rej_0.01']:.2f} % | {100 * x['rej_0.001']:.2f} % | "
                     f"{x['ks_uniform_p']:.2f} | {100 * x['asym_rej_0.05']:.2f} % |")
        L.append("")
    if "c5" in out:
        r = out["c5"]
        L += ["## C5 no regression (scans)", "", f"Compared against {r['against']}.", "",
              "| design | hits | columns differing (rows) | capped before → after | only where capped |",
              "|---|---:|---|---|---|"]
        for x in r["rows"]:
            L.append(f"| {x['design']} | {x['n_hits']} | {x['differing_columns'] or 'none'} | "
                     f"{x['n_capped_before']} → {x['n_capped_after']} | {x['changes_only_where_capped']} |")
        L.append("")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--only", default="c1,c2,c3,c4,c5")
    p.add_argument("--base", default=None, help="python/ directory of a pre-M15 build")
    p.add_argument("--worker", nargs=2, default=None, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.worker:
        _setup_path(a.base)
        baseline_worker(*a.worker)
        return
    _setup_path(os.path.join(REPO, "python"))
    t_start = time.time()

    def log(m):
        print(m, flush=True)

    sections = a.only.split(",")
    rev = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    out = dict(quick=a.quick, provenance=f"HEAD {rev}, {time.strftime('%Y-%m-%d %H:%M')}, "
               f"OMP {os.environ.get('OMP_NUM_THREADS')} threads for scans, load average "
               f"{os.getloadavg()[0]:.1f} at the start")
    os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
    for sec in sections:
        log(f"[{sec}]")
        if sec == "c1":
            out["c1"] = c1(a.quick, log)
        elif sec == "c2":
            out["c2"] = c2(a.quick, log, a.base)
        elif sec == "c3":
            out["c3"] = c3(a.quick, log)
        elif sec == "c4":
            out["c4"] = c4(a.quick, log)
        elif sec == "c5":
            out["c5"] = c5(a.quick, log, a.base)
    out["seconds"] = time.time() - t_start
    stem = os.path.join(RESULTS, "contrast_m15" + (".quick" if a.quick else ""))
    if set(sections) == {"c1", "c2", "c3", "c4", "c5"}:
        with open(stem + ".json", "w") as f:
            json.dump(_jsonable(out), f, indent=1)
        write_md(out, stem + ".md")
        log(f"wrote {stem}.json / .md ({out['seconds']:.0f} s)")
    else:
        log(f"partial run ({out['seconds']:.0f} s): results not written")


if __name__ == "__main__":
    main()
