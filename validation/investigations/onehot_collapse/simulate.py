"""Step 2 and 3: scan exact pairwise-only (Potts) data with the real engine.

Each replicate ("block") draws a fresh k-site Potts model with single-site fields and
pairwise couplings only (chain or all pairs), samples M rows from its exact joint
distribution (multinomial over the r^k states), and scans the single position tuple with
the public API (hgsse.Dataset.from_numpy + hgsse.scan, Topology.window(k, k-1), every
channel tuple retained).  Every test is a test of a k-way term that is ZERO among the
symbols, so any excess over nominal is the merge artefact.

Per block it also records:
  * the same rows under reduction="major_minor" (and "R/Y" when r = 4: ACGT);
  * the full r^k table no-k-way G2 (IPF, chi2 with (r-1)^k df; M >= 1e4 only, where the
    table is not sparse) -- the reference test that must stay null;
  * the exact predicted rejection rates from the model (common.py), for comparison;
  * hgsse.hits.verify on the onehot tuples with asymptotic p < 1e-4 (strong couplings,
    M = 1e5 only, n_boot = 100).

Deterministic: model seed = f(config, block), data seed = f(config, block, M).
Usage: python simulate.py [--blocks 100] [--workers 3] [--threads 2] [--quick]
Writes results/simulate.json (one record per (config, M) cell, plus per-block summaries).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402

SIGMAS = {"none": 0.0, "weak": 0.1, "moderate": 0.3, "strong": 1.0}
MS = [1_000, 10_000, 100_000, 1_000_000]
EXACT_P_MAX_M = 10_000
ALPHAS = (0.05, 1e-3, 5e-8)
LETTERS = {3: ["A", "B", "C"], 4: "DNA", 20: "protein"}


def seed_of(*parts) -> int:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "little")


def configs(quick=False):
    out = []
    for r in (3, 4):
        for k in (3, 4):
            out.append(dict(r=r, k=k, topology="none", coupling="none"))
            for topo in ("chain", "clique"):
                for cp in ("weak", "moderate", "strong"):
                    out.append(dict(r=r, k=k, topology=topo, coupling=cp))
    # 20 letters, k = 3: null and strong only (cost)
    out.append(dict(r=20, k=3, topology="none", coupling="none"))
    for topo in ("chain", "clique"):
        out.append(dict(r=20, k=3, topology=topo, coupling="strong"))
    if quick:
        out = [c for c in out if c["coupling"] in ("none", "strong") and c["r"] != 20]
    return out


def full_table_test(rows, r, k):
    idx = np.zeros(rows.shape[0], dtype=np.int64)
    for j in range(k):
        idx = idx * r + rows[:, j]
    T = np.bincount(idx, minlength=r ** k).reshape((r,) * k).astype(float)
    # drop letters absent at a site (structural zeros) to keep df honest
    for ax in range(k):
        keep = T.sum(axis=tuple(a for a in range(k) if a != ax)) > 0
        T = np.compress(keep, T, axis=ax)
    fit = C.ipf_no_kway(T, tol=1e-10, max_iter=5000)
    m = T > 0
    g2 = float(2 * np.sum(T[m] * np.log(T[m] / fit[m])))
    df = int(np.prod([s - 1 for s in T.shape]))
    return g2, df, float(stats.chi2.sf(g2, df))


def g2_rows(ds, k, hgsse, n_threads, exact):
    res = hgsse.scan(ds, hgsse.Topology.window(k, k - 1), top_k=10 ** 6, device="cpu",
                     n_threads=n_threads, exact_p=exact)
    h = res.hits
    ident = ~np.asarray(h.unidentifiable, dtype=bool)
    lp = np.asarray(h.log10_p, dtype=float)[ident]
    lpe = np.asarray(h.log10_p_exact, dtype=float)[ident] if exact else None
    return res, h, ident, np.asarray(h.g2, dtype=float)[ident], lp, lpe


def run_block(task):
    cfg, b, n_threads, do_verify_cells = task
    os.environ.setdefault("OMP_NUM_THREADS", str(n_threads))
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "python"))
    import warnings
    import hgsse
    import hgsse.hits as hh
    warnings.simplefilter("ignore")
    r, k = cfg["r"], cfg["k"]
    mrng = np.random.default_rng(seed_of("model", r, k, cfg["topology"], cfg["coupling"], b))
    sh = 0.5 if r < 20 else 1.0
    h, J = C.draw_model(mrng, k, r, sh, SIGMAS[cfg["coupling"]],
                        cfg["topology"] if cfg["coupling"] != "none" else "none")
    P = C.joint(h, J, k, r)
    pred_ncp = np.array([C.ncp_per_sample(t) for _, t in
                         C.channel_tuples(P, [C.onehot_maps(r)] * k, 0.05)])
    out = []
    for M in MS:
        if r == 20 and M > 100_000:
            continue
        drng = np.random.default_rng(seed_of("data", r, k, cfg["topology"], cfg["coupling"], b, M))
        rows = C.sample_rows(drng, P, M)
        exact = M <= EXACT_P_MAX_M
        rec = dict(M=M, block=b)
        reds = ["onehot", "major_minor"] + (["R/Y"] if r == 4 else [])
        for red in reds:
            ds = hgsse.Dataset.from_numpy(rows, alphabet=LETTERS[r], reduction=red, min_maf=0.05,
                                          compact=False)
            if ds.n_valid_cols < 1:
                rec[red] = dict(n=0)
                continue
            res, hits, ident, g2, lp, lpe = g2_rows(ds, k, hgsse, n_threads, exact)
            d = dict(n=int(len(hits)), n_ident=int(ident.sum()), g2=g2.tolist())
            for a in ALPHAS:
                la = math.log10(a)
                d[f"rej_asym_{a:g}"] = int(np.sum(lp <= la))
                if lpe is not None:
                    d[f"rej_exact_{a:g}"] = int(np.sum(lpe <= la))
            # Bonferroni within the block (family = testable channel tuples of this tuple)
            fam = max(int(ident.sum()), 1)
            src = lpe if lpe is not None else lp
            d["bonf_block"] = int(np.sum(src <= math.log10(0.05 / fam)))
            if red == "onehot" and do_verify_cells and M == 100_000 and cfg["coupling"] == "strong":
                sel = np.flatnonzero(np.asarray(hits.log10_p) <= -4)
                if sel.size:
                    try:
                        v = hh.verify(hits, rows, ds, n_boot=100, seed=b, add_columns=False)
                        d["verify"] = dict(n=int(sel.size),
                                           dp_confirmed=int(np.sum(np.asarray(v["dp_confirmed"])[sel])),
                                           dp_log10_p_exact=np.asarray(v["dp_log10_p_exact"])[sel].tolist(),
                                           omni_log10_p_boot=np.asarray(v["omni_log10_p_boot"])[sel].tolist(),
                                           hit_log10_p=np.asarray(hits.log10_p)[sel].tolist())
                    except Exception as e:  # noqa: BLE001
                        d["verify_error"] = repr(e)
            rec[red] = d
        rec["pred"] = {f"{a:g}": float(np.mean([C.power_1df(M * n, a) for n in pred_ncp]))
                       for a in ALPHAS} if pred_ncp.size else None
        if M >= 10_000 and r <= 4:
            g2f, df, pf = full_table_test(rows, r, k)
            rec["full"] = dict(g2=g2f, df=df, p=pf)
        out.append(rec)
    return dict(cfg=cfg, block=b, n_pred_tuples=int(pred_ncp.size),
                pred_ncp1_median=float(np.median(pred_ncp)) if pred_ncp.size else None,
                cells=out)


def lam(g2, q):
    if len(g2) == 0:
        return float("nan")
    return float(np.quantile(g2, q) / stats.chi2.ppf(q, 1))


def summarise(blocks):
    from collections import defaultdict
    cells = defaultdict(list)
    for bl in blocks:
        key = (bl["cfg"]["r"], bl["cfg"]["k"], bl["cfg"]["topology"], bl["cfg"]["coupling"])
        for c in bl["cells"]:
            cells[key + (c["M"],)].append(c)
    rows = []
    for key, cs in sorted(cells.items()):
        r, k, topo, cp, M = key
        rec = dict(r=r, k=k, topology=topo, coupling=cp, M=M, n_blocks=len(cs))
        for red in ("onehot", "major_minor", "R/Y"):
            ds = [c[red] for c in cs if red in c and c[red].get("n", 0) > 0]
            if not ds:
                continue
            n_per = np.array([d["n_ident"] for d in ds], dtype=float)
            N = n_per.sum()
            g2 = np.concatenate([np.array(d["g2"]) for d in ds]) if N else np.zeros(0)
            s = dict(n_tests=int(N), lambda_gc=lam(g2, 0.5), lambda_q95=lam(g2, 0.95))
            for kind in ("asym", "exact"):
                for a in ALPHAS:
                    key2 = f"rej_{kind}_{a:g}"
                    if key2 not in ds[0]:
                        continue
                    x = np.array([d[key2] for d in ds], dtype=float)
                    rate = x.sum() / N
                    # cluster (block) standard error of a ratio estimator
                    nb = len(ds)
                    resid = x - rate * n_per
                    se = math.sqrt(nb / max(nb - 1, 1) * np.sum(resid ** 2)) / N if nb > 1 else float("nan")
                    s[key2] = rate
                    s[key2 + "_se"] = se
                    s[key2 + "_binom_se"] = math.sqrt(a * (1 - a) / N)
            s["bonf_block_calls"] = int(sum(d["bonf_block"] for d in ds))
            s["bonf_block_frac_blocks"] = float(np.mean([d["bonf_block"] > 0 for d in ds]))
            if red == "onehot":
                vs = [d["verify"] for d in ds if "verify" in d]
                if vs:
                    nv = sum(v["n"] for v in vs)
                    omni = np.concatenate([np.array(v["omni_log10_p_boot"]) for v in vs])
                    dpe = np.concatenate([np.array(v["dp_log10_p_exact"]) for v in vs])
                    s["verify"] = dict(n_hits=int(nv),
                                       dp_confirmed=int(sum(v["dp_confirmed"] for v in vs)),
                                       dp_rate_p_lt_0p05=float(np.mean(dpe <= math.log10(0.05))),
                                       omni_rate_p_lt_0p05=float(np.nanmean(omni <= math.log10(0.05))),
                                       omni_n_finite=int(np.isfinite(omni).sum()))
            rec[red] = s
        preds = [c["pred"] for c in cs if c.get("pred")]
        if preds:
            rec["pred_onehot"] = {a: float(np.mean([p[a] for p in preds])) for a in preds[0]}
        fulls = [c["full"] for c in cs if "full" in c]
        if fulls:
            p = np.array([f["p"] for f in fulls])
            rec["full_table"] = dict(n=len(p), rej_0p05=float(np.mean(p <= 0.05)),
                                     rej_0p001=float(np.mean(p <= 1e-3)),
                                     mean_g2_over_df=float(np.mean([f["g2"] / f["df"] for f in fulls])))
        rows.append(rec)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=100)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "simulate.json"))
    a = ap.parse_args()
    cfgs = configs(a.quick)
    tasks = []
    for cfg in cfgs:
        nb = a.blocks if cfg["r"] < 20 else max(10, a.blocks // 4)
        for b in range(nb):
            tasks.append((cfg, b, a.threads, True))
    t0 = time.time()
    blocks = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, res in enumerate(ex.map(run_block, tasks, chunksize=1)):
            blocks.append(res)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(tasks)} blocks, {time.time() - t0:.0f}s", flush=True)
    summ = summarise(blocks)
    # per-block g2 lists are large: keep only the summary plus light per-block records
    light = [dict(cfg=b["cfg"], block=b["block"], n_pred_tuples=b["n_pred_tuples"],
                  pred_ncp1_median=b["pred_ncp1_median"]) for b in blocks]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(dict(blocks_per_config=a.blocks, ms=MS, sigmas=SIGMAS, alphas=ALPHAS,
                       exact_p_max_m=EXACT_P_MAX_M, seconds=time.time() - t0,
                       summary=summ, blocks=light), f, indent=1)
    for s in summ:
        oh = s.get("onehot", {})
        print(s["r"], s["k"], s["topology"], s["coupling"], s["M"],
              f"oh5%={oh.get('rej_asym_0.05', float('nan')):.4f}",
              f"oh0.1%={oh.get('rej_asym_0.001', float('nan')):.4f}",
              f"pred0.1%={s.get('pred_onehot', {}).get('0.001', float('nan')):.4f}",
              f"lq95={oh.get('lambda_q95', float('nan')):.3f}",
              f"bonf={oh.get('bonf_block_calls')}",
              "full", s.get("full_table", {}).get("rej_0p001"), flush=True)


if __name__ == "__main__":
    main()
