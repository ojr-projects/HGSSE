"""Synthetic FWER and power of Westfall-Young thresholds (prototype: one scan per permutation).

Designs (all candidates of a window topology are tested; M = 1000):

contrast (label permutation; the WY threshold is computed on each dataset from its own
J permutations, then the dataset rejects if its observed family minimum is <= threshold):
  C-null-k2   : both groups the same first-order Markov chain (strong LD), labels random.
  C-null-k3   : as above at k = 3.
  C-part-k2   : groups differ in allele frequencies (independent sites within each group):
                every pairwise log OR is 0 in both groups, so every pair is a true null of
                the contrast, but the groups are NOT exchangeable (margins differ).
  C-part-k3   : each group its own Markov chain (different frequencies and LD): every triple
                has no 3-way term in either group (Markov chains), so every triple is a true
                null, groups not exchangeable.
  C-strata-k2 : two populations as strata= with different frequencies, label 75/25
                confounded with population; contrast within strata; labels permuted WITHIN
                strata (the exchangeable unit).
  C-strataX-k2: same data, labels permuted ignoring strata (wrong exchangeability).
plain g2 (no label), data = first-order Markov chain (every k >= 3 tuple is null):
  P-site-k3   : WY from per-site (column-wise) independent row permutation.
  P-boot-k3   : WY from a parametric bootstrap of a first-order Markov chain fitted to the
                data (frequencies and transition probabilities), correctly specified here.
Power (planted effects in LD data), threshold = WY on the same data vs Bonferroni vs full
Tarone (plain g2 only):
  C-pow-k3    : a 3-way term planted in group 1 only (contrast).
  P-pow-k3    : a 3-way term planted in all rows (plain g2, parametric-bootstrap WY).
"""
from __future__ import annotations

import argparse
import math
import os
import time
import zlib

import numpy as np

import wy_common as wc
from wy_common import hgsse

M = 1000
LAM_C = 0.35
LAM_P = 0.08


def chain(M, f, rho, rng):
    from hgsse.synth import _chain
    X, _ = _chain(M, np.asarray(f, float), np.asarray(rho, float), rng)
    return X


def make_ds(X):
    with wc.quiet():
        return hgsse.Dataset.from_numpy(np.asarray(X, np.uint8), min_maf=0.05, compact=False)


def fit_chain(X):
    """Per-site frequency and lag-1 transition probabilities of a binary chain."""
    X = np.asarray(X, np.uint8)
    f0 = X[:, 0].mean()
    a = np.empty(X.shape[1] - 1)  # P(1 | prev 1)
    b = np.empty(X.shape[1] - 1)  # P(1 | prev 0)
    for l in range(1, X.shape[1]):
        p = X[:, l - 1] == 1
        a[l - 1] = X[p, l].mean() if p.any() else 0.0
        b[l - 1] = X[~p, l].mean() if (~p).any() else 0.0
    return f0, a, b


def sample_chain(fit, M, rng):
    f0, a, b = fit
    L = a.size + 1
    X = np.empty((M, L), np.uint8)
    X[:, 0] = rng.random(M) < f0
    for l in range(1, L):
        thr = np.where(X[:, l - 1] == 1, a[l - 1], b[l - 1])
        X[:, l] = rng.random(M) < thr
    return X


def design_data(name, rng):
    """Returns (X, labels or None, k, strata or None)."""
    if name in ("C-strata-k2", "C-strataX-k2"):
        # two populations (strata) with different allele frequencies, sites independent
        # within each population; group label confounded with population (75 / 25 %).
        L = 40
        f = rng.uniform(0.15, 0.5, L)
        lg = np.log(f / (1 - f))
        pop = np.repeat([0, 1], M // 2)
        X = np.empty((M, L), np.uint8)
        for p in (0, 1):
            fp = 1 / (1 + np.exp(-(lg + rng.normal(0, 0.8, L))))
            X[pop == p] = rng.random((M // 2, L)) < fp
        y = (rng.random(M) < np.where(pop == 0, 0.75, 0.25)).astype(np.int64)
        return X, y, 2, pop
    if name in ("C-null-k2", "C-null-k3", "C-pow-k3"):
        k = 2 if name.endswith("k2") else 3
        L = 40 if k == 2 else 24
        f = rng.uniform(0.15, 0.5, L)
        X = chain(M, f, np.full(L - 1, 0.8), rng)
        y = np.repeat([0, 1], M // 2)
        y = y[rng.permutation(M)]
        if name == "C-pow-k3":
            from hgsse.synth import plant_loglinear
            g1 = np.flatnonzero(y == 1)
            loci = [3, 11, 19]
            Xg, _ = plant_loglinear(X[g1].copy(), loci, LAM_C, rng)
            X[g1] = Xg
        return X, y, k, None
    if name == "C-part-k2":
        L = 40
        f = rng.uniform(0.15, 0.5, L)
        lg = np.log(f / (1 - f))
        X0 = (rng.random((M // 2, L)) < 1 / (1 + np.exp(-(lg + rng.normal(0, 0.7, L))))).astype(np.uint8)
        X1 = (rng.random((M // 2, L)) < 1 / (1 + np.exp(-(lg + rng.normal(0, 0.7, L))))).astype(np.uint8)
        return np.vstack([X0, X1]), np.repeat([0, 1], M // 2), 2, None
    if name == "C-part-k3":
        L = 24
        f0 = rng.uniform(0.15, 0.5, L)
        f1 = np.clip(f0 + rng.normal(0, 0.12, L), 0.1, 0.6)
        X0 = chain(M // 2, f0, np.full(L - 1, 0.85), rng)
        X1 = chain(M // 2, f1, rng.uniform(0.2, 0.6, L - 1), rng)
        return np.vstack([X0, X1]), np.repeat([0, 1], M // 2), 3, None
    if name in ("P-site-k3", "P-boot-k3", "P-pow-k3"):
        L = 24
        f = rng.uniform(0.15, 0.5, L)
        X = chain(M, f, np.full(L - 1, 0.8), rng)
        if name == "P-pow-k3":
            from hgsse.synth import plant_loglinear
            X, _ = plant_loglinear(X, [3, 11, 19], LAM_P, rng)
        return X, None, 3, None
    raise ValueError(name)


def one_dataset(name, seed, J, top_k):
    rng = np.random.default_rng(seed)
    X, y, k, strata = design_data(name, rng)
    L = X.shape[1]
    topo = hgsse.Topology.window(k, L - 1)
    ds = make_ds(X)
    plain = y is None
    perm_strata = strata if name != "C-strataX-k2" else None
    obs, _ = wc.scan_minp(ds, topo, contrast=y, strata=strata, top_k=top_k, threads=1,
                          tarone=wc.ALPHA if plain else None)
    mins_a, mins_e = [], []
    fit = fit_chain(X) if name.startswith("P-") else None
    for j in range(J):
        if plain:
            if name == "P-site-k3":
                Xp = np.empty_like(X)
                for l in range(L):
                    Xp[:, l] = X[rng.permutation(M), l]
            else:
                Xp = sample_chain(fit, M, rng)
            o, _ = wc.scan_minp(make_ds(Xp), topo, top_k=top_k, threads=1)
        else:
            o, _ = wc.scan_minp(ds, topo, contrast=wc.permute_within(y, perm_strata, rng),
                                strata=strata, top_k=top_k, threads=1)
        mins_a.append(o["min_log10_p"])
        mins_e.append(o["min_log10_p_exact"])
    ta, _ = wc.wy_threshold(mins_a)
    te, _ = wc.wy_threshold(mins_e)
    lb = math.log10(wc.ALPHA / obs["n_evaluated"])
    lbt = math.log10(wc.ALPHA / max(obs["n_testable"], 1))
    rec = dict(seed=seed, n_eval=obs["n_evaluated"], n_testable=obs["n_testable"],
               obs_a=obs["min_log10_p"], obs_e=obs["min_log10_p_exact"],
               t_wy_a=ta, t_wy_e=te, t_bonf_a=lb, t_bonf_e=lbt,
               rej_wy_a=obs["min_log10_p"] <= ta, rej_wy_e=obs["min_log10_p_exact"] <= te,
               rej_bonf_a=obs["min_log10_p"] <= lb, rej_bonf_e=obs["min_log10_p_exact"] <= lbt,
               rank_exact_max=max(0, obs["rank_exact"]))
    if plain:
        lt = math.log10(wc.ALPHA / max(obs["n_testable_tarone"], 1))
        rec.update(n_tarone=obs["n_testable_tarone"], t_tarone=lt,
                   rej_tarone=obs["min_log10_p_exact"] <= lt)
    return rec


def worker(args):
    name, seed, J, top_k = args
    return name, one_dataset(name, seed, J, top_k)


def cp(x, n):
    from scipy import stats
    lo = stats.beta.ppf(0.025, x, n - x + 1) if x > 0 else 0.0
    hi = stats.beta.ppf(0.975, x + 1, n - x) if x < n else 1.0
    return float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--power-reps", type=int, default=100)
    ap.add_argument("--top-k", type=int, default=30)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--name-seeds", action="store_true", help="seed by design name (C-strataX shares C-strata data)")
    ap.add_argument("--out", default="sim_fwer.json")
    ap.add_argument("--designs", default="C-null-k2,C-null-k3,C-part-k2,C-part-k3,"
                                         "C-strata-k2,C-strataX-k2,P-site-k3,P-boot-k3,C-pow-k3,P-pow-k3")
    a = ap.parse_args()
    from multiprocessing import Pool
    designs = a.designs.split(",")
    jobs = []
    for di, d in enumerate(designs):
        n = a.power_reps if "pow" in d else a.reps
        base = zlib.crc32(d.replace("strataX", "strata").encode()) % 1_000_000 if a.name_seeds else 1_000_003 * (di + 1)
        jobs += [(d, base * 1000 + r, a.perms, a.top_k) if a.name_seeds else (d, base + r, a.perms, a.top_k) for r in range(n)]
    t0 = time.time()
    out = {d: [] for d in designs}
    with Pool(a.procs) as pool:
        for i, (d, rec) in enumerate(pool.imap_unordered(worker, jobs, chunksize=1)):
            out[d].append(rec)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    summ = {}
    for d in designs:
        rs = out[d]
        n = len(rs)
        s = dict(n=n, J=a.perms)
        keys = ["rej_wy_a", "rej_wy_e", "rej_bonf_a", "rej_bonf_e"] + (
            ["rej_tarone"] if d.startswith("P-") else [])
        for key in keys:
            x = int(sum(bool(r[key]) for r in rs))
            s[key] = x / n
            s[key + "_ci"] = cp(x, n)
        s["median_fold_wy_vs_bonf_a"] = float(np.median([10 ** (r["t_wy_a"] - r["t_bonf_a"]) for r in rs]))
        s["median_fold_wy_vs_bonf_e"] = float(np.median([10 ** (r["t_wy_e"] - r["t_bonf_e"]) for r in rs]))
        if d.startswith("P-"):
            s["median_fold_wy_vs_tarone_e"] = float(np.median([10 ** (r["t_wy_e"] - r["t_tarone"]) for r in rs]))
            s["median_fold_tarone_vs_bonf_e"] = float(np.median([10 ** (r["t_tarone"] - r["t_bonf_e"]) for r in rs]))
        s["n_eval"] = int(np.median([r["n_eval"] for r in rs]))
        s["n_testable"] = int(np.median([r["n_testable"] for r in rs]))
        s["max_rank_exact_obs"] = int(max(r["rank_exact_max"] for r in rs))
        summ[d] = s
        print(d, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()
                  if not k.endswith("_ci")}, flush=True)
    wc.jdump(os.path.join(wc.RESULTS, a.out),
             dict(args=vars(a), summary=summ, records=out, secs=time.time() - t0))


if __name__ == "__main__":
    main()
