"""Power and null calibration: one-hot 1-df channel tests (real engine) vs table-level tests.

Case/control (contrast) setting, 0/1/2 genotypes in Hardy-Weinberg proportions, independent
sites, logit P(case | g) = b0 + beta * f(g), f standardised to unit variance under the
genotype distribution and b0 = -beta * E f (prevalence ~ 0.5).

Methods, at family-wise level 0.05 over a realistic family (k = 3: all triples of 1,000 SNPs,
N = 1.66e8; k = 2: all pairs of 10,000 SNPs, N = 5.0e7):
  onehot : the engine today: hgsse.scan(contrast=y) on the k SNPs (one-hot, min_maf 0.01,
           as M14), min exact conditional p over the channel tests, Bonferroni over
           c^k * N channel tests ("onehot_asy": same with the asymptotic p).
  omni   : omnibus (c-1)^k-df LR test of the (k+1)-way site x group term (IPF), chi2 p,
           Bonferroni over N tuples (k = 2: PLINK BOOST's model).
  assoc  : 2 N MI(X;Y) (MPI3SNP / Fiuncho association statistic as a chi2_{c^k-1} test),
           Bonferroni over N. Not an interaction test: it also detects main effects.
Null calibration: per-test rejection rates of every method under (a) main effects only and
(b) main effects plus pairwise (site x site x phenotype) epistasis, no k-way term.
Usage: python sims.py power|null|all [--reps R] [--procs P]
Output: results/power.jsonl, results/null.jsonl
"""
import argparse
import itertools
import json
import os
import sys
import warnings
from math import comb
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import omnibus as om  # noqa: E402

C = 3
FAMILY = {3: comb(1000, 3), 2: comb(10000, 2)}
ALPHA = 0.05


# ------------------------------------------------------------------ effect shapes
def f_shape(name, g, maf):
    """g: (..., k) genotypes; returns raw f (unstandardised)."""
    k = g.shape[-1]
    p = np.asarray(maf)
    if name.startswith("cell_"):  # one genotype combination, e.g. cell_111
        tgt = np.array([int(ch) for ch in name[5:]])
        return np.all(g == tgt, axis=-1).astype(float)
    if name == "additive":
        return np.prod(g - 2 * p, axis=-1)
    if name == "domdomrec":  # dominant x dominant (x recessive for k=3)
        out = (g[..., 0] >= 1) & (g[..., 1] >= 1)
        if k == 3:
            out = out & (g[..., 2] == 2)
        else:
            out = (g[..., 0] >= 1) & (g[..., 1] == 2)
        return out.astype(float)
    if name == "parity":  # parity of the genotype sum = XOR of heterozygote indicators
        return (np.sum(g, axis=-1) % 2).astype(float)
    if name == "domrec_xor":  # dominant indicator of site 0 XOR recessive of site 1 (XOR site 2 het)
        a = (g[..., 0] >= 1).astype(int)
        b = (g[..., 1] == 2).astype(int)
        out = a ^ b
        if k == 3:
            out = out ^ (g[..., 2] >= 1).astype(int)
        return out.astype(float)
    raise ValueError(name)


def genotype_grid(k):
    return np.array(list(itertools.product(range(C), repeat=k)))


def grid_probs(maf):
    k = len(maf)
    gg = genotype_grid(k)
    pr = np.ones(len(gg))
    for j, p in enumerate(maf):
        pj = np.array([(1 - p) ** 2, 2 * p * (1 - p), p * p])
        pr = pr * pj[gg[:, j]]
    return gg, pr


def standardise(name, maf):
    gg, pr = grid_probs(maf)
    f = f_shape(name, gg, maf)
    mu = float(np.sum(pr * f))
    sd = float(np.sqrt(np.sum(pr * (f - mu) ** 2)))
    return mu, sd


def simulate(rng, R, M, maf, name, beta, pair_terms=None):
    k = len(maf)
    G = np.stack([rng.binomial(2, p, size=(R, M)) for p in maf], axis=-1)
    eta = np.zeros((R, M))
    if name is not None and beta != 0:
        mu, sd = standardise(name, maf)
        eta = beta * (f_shape(name, G, maf) - mu) / sd
    if pair_terms:  # null with pairwise epistasis: list of (i, j, shape, beta)
        for i, j, shp, b in pair_terms:
            sub = G[..., [i, j]]
            m2 = [maf[i], maf[j]]
            mu, sd = standardise(shp, m2)
            eta = eta + b * (f_shape(shp, sub, m2) - mu) / sd
    # main effects (additive dosage) present in every scenario: they are nuisance terms
    main = np.array([0.15, -0.1, 0.1][:k])
    eta = eta + np.tensordot(G - 2 * np.asarray(maf), main, axes=([-1], [0]))
    pcase = 1.0 / (1.0 + np.exp(-eta))
    y = (rng.random((R, M)) < pcase).astype(np.int64)
    return G, y


# ------------------------------------------------------------------ engine (one-hot)
def engine_onehot(G1, y1):
    """Real engine on one replicate: list of (log10_p_exact, log10_p) over channel tests."""
    import hgsse
    k = G1.shape[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = hgsse.Dataset.from_numpy(G1.astype(np.int64), alphabet=["0", "1", "2"],
                                      reduction="onehot", min_maf=0.01, compact=False)
        r = hgsse.scan(ds, hgsse.Topology.window(k, k - 1), contrast=y1, top_k=C ** k,
                       n_threads=1, device="cpu")
    h = r.hits
    if len(h["score"]) == 0:
        return np.array([0.0]), np.array([0.0]), int(r.n_evaluated)
    return np.asarray(h["log10_p_exact"], float), np.asarray(h["log10_p"], float), int(r.n_evaluated)


# ------------------------------------------------------------------ jobs
def power_job(args):
    k, M, maf, name, beta, R, seed = args
    rng = np.random.default_rng(seed)
    G, y = simulate(rng, R, M, maf, name, beta)
    n = om.tables_from_genotypes(G, y, C)
    N = FAMILY[k]
    thr_t = np.log10(ALPHA / N)
    thr_c = np.log10(ALPHA / (N * C ** k))
    lp_omni = om.log10_sf(om.omnibus_contrast(n), (C - 1) ** k)
    lp_assoc = om.log10_sf(om.assoc_g2(n), C ** k - 1)
    oh_ex, oh_as = [], []
    for r in range(R):
        ex, asy, _ = engine_onehot(G[r], y[r])
        oh_ex.append(ex.min())
        oh_as.append(asy.min())
    oh_ex, oh_as = np.array(oh_ex), np.array(oh_as)
    return dict(k=k, M=M, maf=list(maf), shape=name, beta=beta, reps=R, seed=seed,
                power_onehot=float(np.mean(oh_ex <= thr_c)),
                power_onehot_asy=float(np.mean(oh_as <= thr_c)),
                power_omni=float(np.mean(lp_omni <= thr_t)),
                power_assoc=float(np.mean(lp_assoc <= thr_t)),
                med_log10p_onehot_bonf=float(np.median(oh_ex) - thr_c + np.log10(ALPHA)),
                med_log10p_omni_bonf=float(np.median(lp_omni) - thr_t + np.log10(ALPHA)))


def null_job(args):
    k, M, maf, scen, R, seed, R_engine = args
    if M > 2000:
        R = max(R // 4, 2000)
    rng = np.random.default_rng(seed)
    pt = None
    if scen == "pairwise" and k == 3:
        # strong: the (0,2) recessive-by-recessive cell has raw log-OR ~ 5.6 (near separation)
        pt = [(0, 1, "domdomrec", 0.5), (1, 2, "additive", 0.5), (0, 2, "cell_22", 0.5)]
    if scen == "pairwise_moderate" and k == 3:
        # dominant-by-recessive pairs (raw log-OR ~ 1.0 at MAF 0.3) and an additive product
        pt = [(0, 1, "domdomrec", 0.2), (1, 2, "additive", 0.2), (0, 2, "domdomrec", 0.2)]
    df = (C - 1) ** k
    block = max(1, int(4e6 // M))
    g2s, las, Gkeep, ykeep = [], [], [], []
    done = 0
    while done < R:
        b = min(block, R - done)
        G, y = simulate(rng, b, M, maf, None, 0.0, pair_terms=pt)
        n = om.tables_from_genotypes(G, y, C)
        g2s.append(om.omnibus_contrast(n))
        las.append(om.log10_sf(om.assoc_g2(n), C ** k - 1))
        if sum(len(x) for x in Gkeep) < R_engine:
            Gkeep.append(G)
            ykeep.append(y)
        done += b
    g2 = np.concatenate(g2s)
    lp = om.log10_sf(g2, df)
    la = np.concatenate(las)
    G, y = np.concatenate(Gkeep), np.concatenate(ykeep)
    out = dict(k=k, M=M, maf=list(maf), scenario=scen, reps=R, seed=seed, df=df,
               omni_mean_g2=float(g2.mean()), omni_var_g2=float(g2.var()),
               min_expected_cell=float(M * np.prod(np.asarray(maf) ** 2) / 2))
    for a in (0.05, 0.01, 1e-3, 1e-4):
        out[f"omni_rate_{a:g}"] = float(np.mean(lp <= np.log10(a)))
        out[f"assoc_rate_{a:g}"] = float(np.mean(la <= np.log10(a)))
    # engine one-hot channel tests on the first R_engine replicates
    ex_all, as_all, fw_ex = [], [], []
    for r in range(min(R, R_engine)):
        ex, asy, ne = engine_onehot(G[r], y[r])
        ex_all.append(ex)
        as_all.append(asy)
        fw_ex.append(ex.min() <= np.log10(0.05 / max(ne, 1)))
    ex_all, as_all = np.concatenate(ex_all), np.concatenate(as_all)
    out["onehot_n_tests"] = int(len(ex_all))
    for a in (0.05, 0.01, 1e-3):
        out[f"onehot_exact_rate_{a:g}"] = float(np.mean(ex_all <= np.log10(a)))
        out[f"onehot_asy_rate_{a:g}"] = float(np.mean(as_all <= np.log10(a)))
    out["onehot_within_tuple_bonf_fwer"] = float(np.mean(fw_ex))
    out["engine_reps"] = int(min(R, R_engine))
    return out


def stable_seed(*parts):
    # hash() is salted per process; use a deterministic digest instead
    import hashlib
    h = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
    return int(h[:8], 16)


def power_plan(reps):
    jobs = []
    common3 = (0.3, 0.3, 0.3)
    rare3 = (0.05, 0.3, 0.3)
    shapes3 = [("cell_111", common3), ("cell_222", (0.4, 0.4, 0.4)), ("additive", common3),
               ("domdomrec", common3), ("parity", common3), ("domrec_xor", common3),
               ("additive", rare3), ("cell_111", rare3)]
    shapes2 = [("cell_11", (0.3, 0.3)), ("cell_22", (0.4, 0.4)), ("additive", (0.3, 0.3)),
               ("domdomrec", (0.3, 0.3)), ("additive", (0.05, 0.3)), ("cell_11", (0.05, 0.3))]
    mult = [0.5, 0.7, 0.85, 1.0, 1.2, 1.5]
    for k, shapes in ((3, shapes3), (2, shapes2)):
        for M in (2000, 20000):
            for name, maf in shapes:
                b50 = beta50(k, M, maf, name)
                for m in mult:
                    b = round(b50 * m, 5)
                    jobs.append((k, M, maf, name, b, reps if k == 3 else max(reps // 2, 50),
                                 stable_seed("power", k, M, list(maf), name, b)))
    return jobs


def beta50(k, M, maf, name):
    """beta at which the omnibus test has ~50% power (pilot: noncentral chi2 approximation
    from the expected table under the alternative)."""
    from scipy.stats import chi2, ncx2
    gg, pr = grid_probs(maf)
    mu, sd = standardise(name, maf)
    f = (f_shape(name, gg, maf) - mu) / sd
    main = np.array([0.15, -0.1, 0.1][:k])
    lin = (gg - 2 * np.asarray(maf)) @ main
    df = (C - 1) ** k
    crit = chi2.isf(ALPHA / FAMILY[k], df)
    lo, hi = 1e-3, 20.0
    for _ in range(50):
        b = np.sqrt(lo * hi)
        pc = 1 / (1 + np.exp(-(lin + b * f)))
        exp = np.stack([pr * (1 - pc), pr * pc], axis=-1).reshape((1,) + (C,) * k + (2,)) * M
        lam = float(om.omnibus_contrast(exp)[0])
        pw = ncx2.sf(crit, df, lam)
        if pw < 0.5:
            lo = b
        else:
            hi = b
    return float(np.sqrt(lo * hi))


def null_plan(reps, reps_engine):
    jobs = []
    for k in (3, 2):
        for M in ((500, 2000, 20000) if k == 3 else (2000, 20000)):
            for maf in ((0.3,) * k, (0.05,) + (0.3,) * (k - 1), (0.1,) * k):
                for scen in ("main", "pairwise") if k == 3 else ("main",):
                    jobs.append((k, M, maf, scen, reps, stable_seed("null", k, M, list(maf), scen),
                                 reps_engine))
    return jobs


def extra_plan(reps, reps_engine):
    jobs = []
    for M in (2000, 20000, 100000):
        for maf in ((0.3, 0.3, 0.3), (0.05, 0.3, 0.3)):
            jobs.append((3, M, maf, "pairwise_moderate", reps,
                         stable_seed("null", 3, M, list(maf), "pairwise_moderate"), reps_engine))
    return jobs


def power_extra_plan(reps):
    """Sparse shapes at M = 2000 whose omnibus beta50 search saturated: a raw log-odds-ratio
    grid instead (beta = raw * sd of the shape indicator)."""
    jobs = []
    for name, maf in (("domdomrec", (0.3, 0.3, 0.3)), ("cell_111", (0.05, 0.3, 0.3)),
                      ("cell_222", (0.4, 0.4, 0.4))):
        _, sd = standardise(name, maf)
        for raw in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            b = round(raw * sd, 5)
            jobs.append((3, 2000, maf, name, b, reps, stable_seed("power_extra", list(maf), name, b)))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["power", "null", "all", "extra", "power_extra"])
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--null-reps", type=int, default=20000)
    ap.add_argument("--null-engine-reps", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with Pool(a.procs) as pool:
        if a.what in ("null", "all"):
            path = os.path.join(HERE, "results", "null.jsonl")
            open(path, "w").close()
            for res in pool.imap_unordered(null_job, null_plan(a.null_reps, a.null_engine_reps)):
                with open(path, "a") as f:
                    f.write(json.dumps(res) + "\n")
                print("null", res["k"], res["M"], res["maf"], res["scenario"], flush=True)
        if a.what == "extra":
            path = os.path.join(HERE, "results", "null.jsonl")
            for res in pool.imap_unordered(null_job, extra_plan(a.null_reps, a.null_engine_reps)):
                with open(path, "a") as f:
                    f.write(json.dumps(res) + "\n")
                print("null", res["k"], res["M"], res["maf"], res["scenario"], flush=True)
        if a.what == "power_extra":
            path = os.path.join(HERE, "results", "power_extra.jsonl")
            open(path, "w").close()
            for res in pool.imap_unordered(power_job, power_extra_plan(a.reps)):
                with open(path, "a") as f:
                    f.write(json.dumps(res) + "\n")
                print("power", res["shape"], res["beta"], res["power_onehot"], res["power_omni"], flush=True)
        if a.what in ("power", "all"):
            path = os.path.join(HERE, "results", "power.jsonl")
            open(path, "w").close()
            for res in pool.imap_unordered(power_job, power_plan(a.reps)):
                with open(path, "a") as f:
                    f.write(json.dumps(res) + "\n")
                print("power", res["k"], res["M"], res["shape"], res["maf"], res["beta"],
                      res["power_onehot"], res["power_omni"], flush=True)


if __name__ == "__main__":
    main()
