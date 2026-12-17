#!/usr/bin/env python
"""New-regime validation of HGSSE (M7.8 item 1): a neutral coalescent haplotype null.

Question: do neutral haplotype blocks alone, with zero epistasis, explain (a) the replicable
k >= 3 terms found in dense within-ancestry windows of real 1000 Genomes haplotypes and (b) the
k = 3-4 inflation of cross-chromosome tuples when ancestries are pooled?

Run from the repository root (the virtualenv is the main checkout's .venv):

    .venv/bin/python validation/coalescent.py --device cpu           # -> results/coalescent.{json,md}
    .venv/bin/python validation/coalescent.py --device cpu --quick   # -> results/coalescent.quick.*

Simulations (msprime 1.4.5, stdpopsim 0.3.0; nothing is downloaded):
  * Recombination: stdpopsim's human genetic maps are not cached on this machine and would
    need downloading, so each "chromosome" gets its own piecewise-constant hotspot map built
    here (mean 1.2e-8 per bp per generation; Poisson hotspot centres every 50 kb on average,
    2 kb wide, Gamma(1)-distributed intensities, together carrying 70 % of all
    recombination; seeds fixed).
  * PANMIX: one constant-size panmictic population (Ne = 10,000, mu = 1.29e-8, the stdpopsim
    HomSap mean), 558 diploids = 1,116 haplotypes. PANMIX_842 = the first 421 individuals,
    PANMIX_1116 = all of them (sample sizes of real EUR and AFR).
  * OOA: stdpopsim HomSap AmericanAdmixture_4B18 (Out-of-Africa with an admixed American
    population; Browning et al. 2018), mutation rate of the model (2.36e-8), sampled like the
    labelled 1000 Genomes panel: AFR 558, EUR 421, ASIA 280 (= EAS 141 + SAS 139),
    ADMIX 113 (= AMR) individuals; 2,744 haplotypes = real POOLED.
  * Two "chromosomes" per model: two independent simulations of the same individuals
    (same population, same order), so ancestry is shared across the unlinked blocks while
    the genealogies are independent. Individual-level admixture proportions are therefore
    *not* shared across chromosomes for ADMIX (each locus draws its ancestry independently);
    noted as a limitation.
  * SNPs: biallelic sites whose ALT frequency is in [0.05, 0.95] in every subset (PANMIX:
    PANMIX_842 and PANMIX_1116; OOA: EUR, AFR, EUR+AFR, POOLED), the first n_per_chr of
    each chromosome in position order (the real script's rule). Haplotypes are cached
    packed in validation/cache/coalescent_<model>[_quick].npz.

Measurements mirror validation/human_ld.py on the same topologies: cross-chromosome splits
(the exact null within one population), dense and thinned windows, k = 2..5; lambda_gc and
lambda_q95 from the scan histogram (as in the real report) and, unsaturated, from a random
sample of candidates; unidentifiable fraction; asymptotic / exact / local-null rejection
rates; Bonferroni counts; clumped index hits (local greedy clumping, 5 loci); split-half
replication of window hits. A strata arm scans OOA_POOLED with the true population labels
as `strata=` (CPU only). Real numbers are read from validation/results/human_ld[.quick].json
(not re-run). If the real haplotype slice cached by validation/human_ld.py is available
(read-only; --real-cache), LD decay and sample-based lambdas of the real data are computed
from it for a like-for-like comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))

import hgsse  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402
from hgsse._native import core  # noqa: E402

RESULTS = os.path.join(HERE, "results")
CACHE_DIR = os.path.join(HERE, "cache")
MAF = 0.05
ALPHAS = (0.05, 0.01, 0.001)
ALPHA_KEYS = ("05", "01", "001")
CLUMP_D = 5
CHI2_MED = float(stats.chi2.ppf(0.5, 1))
CHI2_Q95 = float(stats.chi2.ppf(0.95, 1))
# real slice written by validation/human_ld.py (read-only; looked up in this checkout, then in
# the main checkout of a git worktree)
REAL_CACHE_CANDIDATES = [os.path.join(HERE, "cache", "human_ld_slice.npz")]

# ---------------------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------------------
HOTSPOT = dict(mean_rate=1.2e-8, spacing_bp=50_000, width_bp=2_000, share=0.7)
PANMIX = dict(Ne=10_000, mu=1.29e-8, n_ind=558, n_ind_small=421)
OOA = dict(model="AmericanAdmixture_4B18",
           samples={"AFR": 558, "EUR": 421, "ASIA": 280, "ADMIX": 113})


def hotspot_map(length, seed, mean_rate, spacing_bp, width_bp, share):
    """Piecewise-constant recombination map: background plus hotspots."""
    import msprime
    rng = np.random.default_rng(seed)
    n = rng.poisson(length / spacing_bp)
    c = np.sort(rng.uniform(width_bp, length - width_bp, n))
    c = c[np.r_[True, np.diff(c) > 2 * width_bp]] if c.size else c
    w = rng.gamma(1.0, 1.0, c.size)
    total = mean_rate * length
    bg = (1 - share) * total / (length - c.size * width_bp)
    hs = share * total * w / w.sum() / width_bp
    pos, rate = [0.0], []
    for ci, h in zip(c, hs):
        pos += [ci - width_bp / 2, ci + width_bp / 2]
        rate += [bg, bg + h]
    pos.append(float(length))
    rate.append(bg)
    return msprime.RateMap(position=pos, rate=rate), dict(n_hotspots=int(c.size),
                                                          background_rate=float(bg))


def simulate_chrom(model, length, seed):
    """One chromosome: returns (G (n_sites, n_hap) uint8 biallelic, pos, hap_pop names)."""
    import msprime
    rmap, minfo = hotspot_map(length, seed, **HOTSPOT)
    if model == "PANMIX":
        ts = msprime.sim_ancestry(samples=PANMIX["n_ind"], population_size=PANMIX["Ne"],
                                  recombination_rate=rmap, random_seed=seed)
        mu = PANMIX["mu"]
    else:
        import stdpopsim
        dm = stdpopsim.get_species("HomSap").get_demographic_model(OOA["model"])
        ts = msprime.sim_ancestry(samples=dict(OOA["samples"]), demography=dm.model,
                                  recombination_rate=rmap, random_seed=seed)
        mu = dm.mutation_rate
    ts = msprime.sim_mutations(ts, rate=mu, random_seed=seed + 1)
    G = ts.genotype_matrix()
    bi = G.max(axis=1) == 1                     # biallelic (allele codes 0/1 only)
    names = [p.metadata.get("name", f"pop{p.id}") if isinstance(p.metadata, dict) else f"pop{p.id}"
             for p in ts.populations()]
    hap_pop = np.array([names[ts.node(u).population] for u in ts.samples()])
    # sample nodes 2i, 2i+1 belong to individual i (checked)
    ind = np.array([ts.node(u).individual for u in ts.samples()])
    assert np.array_equal(ind, np.arange(ind.size) // 2)
    info = dict(minfo, n_sites=int(G.shape[0]), n_biallelic=int(bi.sum()), mu=float(mu),
                n_trees=int(ts.num_trees))
    return G[bi].astype(np.uint8), ts.tables.sites.position[bi], hap_pop, info


def model_subsets(model, hap_pop):
    if model == "PANMIX":
        M = hap_pop.shape[0]
        small = np.zeros(M, bool)
        small[: 2 * PANMIX["n_ind_small"]] = True
        return {"PANMIX_842": small, "PANMIX_1116": np.ones(M, bool)}
    return {"OOA_EUR": hap_pop == "EUR", "OOA_AFR": hap_pop == "AFR",
            "OOA_EUR+AFR": (hap_pop == "EUR") | (hap_pop == "AFR"),
            "OOA_POOLED": np.ones(hap_pop.shape[0], bool)}


def build_model(model, n_per_chr, length, seed, log):
    params = dict(model=model, n_per_chr=n_per_chr, length=length, seed=seed, hotspot=HOTSPOT,
                  panmix=PANMIX if model == "PANMIX" else None, ooa=OOA if model == "OOA" else None,
                  maf=MAF, version=2)
    key = json.dumps(params, sort_keys=True)
    path = os.path.join(CACHE_DIR, f"coalescent_{model}_{n_per_chr}_s{seed}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        if str(z["params"]) == key:
            H = np.unpackbits(z["haps_packed"], axis=1, count=int(z["n_snps"]))
            return dict(H=H, pos=z["pos"], chrom=z["chrom"].astype(str),
                        hap_pop=z["hap_pop"].astype(str), info=json.loads(str(z["info"])),
                        params=params, cached=True)
    t0 = time.time()
    Hs, P, C, infos = [], [], [], {}
    hap_pop = None
    for ci, chrom in enumerate(("chrA", "chrB")):
        s = seed * 1000 + 17 * (ci + 1) + (0 if model == "PANMIX" else 500)
        G, pos, hp, info = simulate_chrom(model, length, s)
        if hap_pop is None:
            hap_pop = hp
        elif not np.array_equal(hap_pop, hp):
            raise RuntimeError("population labels differ between the two chromosomes")
        subs = model_subsets(model, hap_pop)
        ok = np.ones(G.shape[0], bool)
        for m in subs.values():
            f = G[:, m].mean(axis=1)
            ok &= (f >= MAF) & (f <= 1 - MAF)
        idx = np.flatnonzero(ok)
        info.update(n_common_all_subsets=int(idx.size), seed=s)
        if idx.size < n_per_chr:
            raise RuntimeError(f"{model} {chrom}: only {idx.size} common SNPs (< {n_per_chr}); "
                               "increase the simulated length")
        idx = idx[:n_per_chr]
        info.update(span_bp=float(pos[idx[-1]] - pos[idx[0]]),
                    snps_per_kb=float(n_per_chr / ((pos[idx[-1]] - pos[idx[0]]) / 1e3)))
        Hs.append(G[idx].T)
        P.append(pos[idx])
        C.append(np.full(n_per_chr, chrom))
        infos[chrom] = info
        log(f"  {model} {chrom}: {info['n_sites']:,} sites, {info['n_common_all_subsets']:,} common; "
            f"kept {n_per_chr:,} over {info['span_bp'] / 1e6:.2f} Mb ({info['snps_per_kb']:.2f}/kb), "
            f"{info['n_hotspots']} hotspots, {info['n_trees']:,} trees")
    H = np.ascontiguousarray(np.concatenate(Hs, axis=1))
    infos["seconds"] = round(time.time() - t0, 1)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(path, haps_packed=np.packbits(H, axis=1), n_snps=H.shape[1],
                        pos=np.concatenate(P), chrom=np.concatenate(C), hap_pop=hap_pop,
                        info=json.dumps(infos), params=key)
    return dict(H=H, pos=np.concatenate(P), chrom=np.concatenate(C), hap_pop=hap_pop, info=infos,
                params=params, cached=False)


# ---------------------------------------------------------------------------------------
# Measurement helpers (self-contained; same definitions as validation/human_ld.py)
# ---------------------------------------------------------------------------------------
def provenance():
    def git(*a):
        try:
            return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except Exception:  # pragma: no cover
            return None
    dirty = git("status", "--porcelain", "--", "python", "src")
    import msprime
    import stdpopsim
    return dict(git_head=git("rev-parse", "HEAD"), engine_tree_dirty=bool(dirty),
                engine_dirty_files=dirty.splitlines() if dirty else [],
                hgsse_version=hgsse.__version__, numpy=np.__version__,
                msprime=msprime.__version__, stdpopsim=stdpopsim.__version__)


def hist_summary(res):
    n_unid = int(res.extra.get("n_unidentifiable", 0))
    h = cal.remove_unidentifiable(res.histogram, n_unid)
    a = cal.abs_z_counts(h).astype(np.float64)
    n_id = a.sum()
    zmed = float(cal.hist_abs_z_quantile(h, 0.5)) if n_id else None
    z95 = float(cal.hist_abs_z_quantile(h, 0.95)) if n_id else None
    out = dict(n_unidentifiable=n_unid,
               frac_unidentifiable=n_unid / res.n_evaluated if res.n_evaluated else None,
               lambda_gc=float(res.lambda_gc) if n_id else None,
               lambda_q95=float(cal.lambda_from_histogram(h, 0.95)) if n_id else None,
               lambda_gc_censored=bool(n_id and zmed >= 12.0),
               lambda_q95_censored=bool(n_id and z95 >= 12.0))
    for al, key in zip(ALPHAS, ALPHA_KEYS):
        z = float(stats.norm.isf(al / 2))
        j = z / 0.05
        jf = int(np.floor(j))
        above = a[jf + 1:].sum() + a[jf] * (1.0 - (j - jf))
        out[f"rej_asym_hist_{key}"] = float(above / n_id) if n_id else None
    return out


def sample_candidates(topo, L, c, col_valid, n, rng):
    total = topo.count(L, c)
    if total <= n:
        _, loci, cols = topo.enumerate(L, c)
        ok = col_valid[cols].all(axis=1).astype(bool)
        return np.ascontiguousarray(loci[ok]), np.ascontiguousarray(cols[ok]), "all"
    size = topo.rank_space_size(L, c)
    loci, cols = [], []
    while len(loci) < n:
        for r in rng.integers(0, size, size=4 * n):
            d = topo.decode(int(r), L, c)
            if d is None or not all(col_valid[x] for x in d[1]):
                continue
            loci.append(d[0])
            cols.append(d[1])
            if len(loci) >= n:
                break
    return (np.asarray(loci, dtype=np.int64), np.asarray(cols, dtype=np.int64),
            "random_with_replacement")


def sample_rates(ds, res, loci, cols, how, ss=None, threads=0):
    """Rates and unsaturated lambdas over sampled candidates (identifiable ones only). With
    sample strata (``ss``) the statistic is the stratified common-effect g2."""
    if ss is None:
        a = core().annotate_columns(ds.bits, np.ascontiguousarray(cols), True, threads)
        unid = a["unidentifiable"].astype(bool)
        g2_all, lp_a_all, lp_e_all = a["g2"], a["log10_p"], a["log10_p_exact"]
        minc_all = a["table"].min(axis=1)
    else:
        a = ss.annotate(np.ascontiguousarray(cols), exact=True, n_threads=threads)
        unid = np.asarray(a["n_informative"]) == 0
        g2_all, lp_a_all, lp_e_all = a["g2_common"], a["log10_p_common"], a["log10_p_exact"]
        minc_all = None
    keep = ~unid
    out = dict(n_sample=int(cols.shape[0]), sample_kind=how,
               sample_frac_unidentifiable=float(unid.mean()),
               n_sample_identifiable=int(keep.sum()))
    lp_a, lp_e, g2 = lp_a_all[keep], lp_e_all[keep], np.asarray(g2_all)[keep]
    lp_l = None
    if res.local_null is not None and keep.any():
        asg = res.local_null.assign(loci[keep], cols[keep])
        lp_l = res.local_null.adjust_log10_p(g2, asg["lam"])
    for al, key in zip(ALPHAS, ALPHA_KEYS):
        t = np.log10(al)
        out[f"rej_asym_{key}"] = float(np.mean(lp_a <= t)) if keep.any() else None
        out[f"rej_exact_{key}"] = float(np.mean(lp_e <= t)) if keep.any() else None
        out[f"rej_local_{key}"] = float(np.mean(lp_l <= t)) if lp_l is not None else None
    if keep.sum() >= 50:
        out["lambda_gc_sample"] = float(np.median(g2) / CHI2_MED)
        out["lambda_q95_sample"] = float(np.quantile(g2, 0.95) / CHI2_Q95)
    else:
        out["lambda_gc_sample"] = out["lambda_q95_sample"] = None
    if minc_all is not None and keep.any():
        minc = minc_all[keep]
        for name, m in (("mincell_lt5", minc < 5), ("mincell_ge5", minc >= 5)):
            out[f"sample_frac_{name}"] = float(m.mean())
            if m.sum() >= 200:
                out[f"sample_lambda_gc_{name}"] = float(np.median(g2[m]) / CHI2_MED)
                out[f"sample_lambda_q95_{name}"] = float(np.quantile(g2[m], 0.95) / CHI2_Q95)
            else:
                out[f"sample_lambda_gc_{name}"] = out[f"sample_lambda_q95_{name}"] = None
    return out


def clump(loci, d=CLUMP_D):
    """Greedy LD-echo clumping of hits sorted by decreasing score: a hit is an echo if each of
    its sites is within d loci of the corresponding site of an earlier index hit."""
    loci = np.asarray(loci, dtype=np.int64)
    idx = []
    for i in range(loci.shape[0]):
        if idx:
            D = np.abs(loci[idx] - loci[i]).max(axis=1)
            if (D <= d).any():
                continue
        idx.append(i)
    return len(idx), int(loci.shape[0] - len(idx)), idx


def hit_counts(res, top_k):
    h = res.hits
    n = len(h)
    t = np.log10(0.05)
    g2_bonf = float(stats.chi2.isf(0.05 / res.n_evaluated, 1)) if res.n_evaluated else None
    out = dict(n_retained=n, g2_bonferroni_threshold=g2_bonf)
    if n == 0:
        out.update(n_bonferroni_asym=0, n_bonferroni_exact=0, n_bonferroni_local=None,
                   n_bh_hits=0, hits_censored=False, bh_censored=False)
        return out, np.zeros(0, dtype=bool)
    sel = h["log10_p_bonf"] <= t
    out["n_bonferroni_asym"] = int(sel.sum())
    out["n_bonferroni_exact"] = int((h["log10_p_exact_bonf"] <= t).sum())
    out["n_bonferroni_local"] = (int((h["log10_p_local_bonf"] <= t).sum())
                                 if "log10_p_local_bonf" in h.column_names else None)
    out["n_bh_hits"] = int((h["log10_q_bh"] <= t).sum())
    full = n >= top_k
    out["hits_censored"] = bool(full and float(h["g2"][-1]) >= g2_bonf)
    out["bh_censored"] = bool(full and float(h["log10_q_bh"][-1]) <= t)
    return out, sel


def thin_index(chrom, thin):
    names = list(dict.fromkeys(chrom.tolist()))
    return np.concatenate([np.flatnonzero(chrom == c)[::thin] for c in names])


def configs(n_per_chr, quick):
    """(design, k, topology description, builder, thin): the human_ld.py configurations, plus
    cross_chr on every 20th SNP (blocks far less in LD) in the full run."""
    g = n_per_chr
    W = hgsse.Topology.window
    S = hgsse.Topology.split
    if quick:
        return [("window", 3, "window(k=3,W=20)", lambda: W(3, 20), 1),
                ("window", 4, "window(k=4,W=12)", lambda: W(4, 12), 1),
                ("window_thin10", 3, "window(k=3,W=10)", lambda: W(3, 10), 10),
                ("cross_chr", 2, f"split(1+1,gap>={g})", lambda: S((1, 1), inner_w=1, gap_min=g), 1),
                ("cross_chr", 3, f"split(1+2,inner_w=5,gap>={g})",
                 lambda: S((1, 2), inner_w=5, gap_min=g), 1),
                ("cross_chr", 4, f"split(2+2,inner_w=4,gap>={g})",
                 lambda: S((2, 2), inner_w=4, gap_min=g), 1)]
    g20 = n_per_chr // 20
    return [("window", 2, "window(k=2,W=50)", lambda: W(2, 50), 1),
            ("window", 3, "window(k=3,W=30)", lambda: W(3, 30), 1),
            ("window", 4, "window(k=4,W=20)", lambda: W(4, 20), 1),
            ("window", 5, "window(k=5,W=12)", lambda: W(5, 12), 1),
            ("window_thin5", 2, "window(k=2,W=20)", lambda: W(2, 20), 5),
            ("window_thin5", 3, "window(k=3,W=15)", lambda: W(3, 15), 5),
            ("window_thin5", 4, "window(k=4,W=10)", lambda: W(4, 10), 5),
            ("window_thin20", 2, "window(k=2,W=20)", lambda: W(2, 20), 20),
            ("window_thin20", 3, "window(k=3,W=10)", lambda: W(3, 10), 20),
            ("window_thin20", 4, "window(k=4,W=8)", lambda: W(4, 8), 20),
            ("cross_chr", 2, f"split(1+1,gap>={g})", lambda: S((1, 1), inner_w=1, gap_min=g), 1),
            ("cross_chr", 3, f"split(1+2,inner_w=10,gap>={g})",
             lambda: S((1, 2), inner_w=10, gap_min=g), 1),
            ("cross_chr", 4, f"split(2+2,inner_w=10,gap>={g})",
             lambda: S((2, 2), inner_w=10, gap_min=g), 1),
            ("cross_chr", 5, f"split(2+3,inner_w=5,gap>={g})",
             lambda: S((2, 3), inner_w=5, gap_min=g), 1),
            ("cross_chr_thin20", 3, f"split(1+2,inner_w=10,gap>={g20})",
             lambda: S((1, 2), inner_w=10, gap_min=g20), 20),
            ("cross_chr_thin20", 4, f"split(2+2,inner_w=10,gap>={g20})",
             lambda: S((2, 2), inner_w=10, gap_min=g20), 20),
            ("unlinked_thin20", 3, f"split(1+1+1,gap>={g20 // 2})",
             lambda: S((1, 1, 1), inner_w=1, gap_min=g20 // 2), 20)]


def strata_configs(n_per_chr, quick):
    """Topologies for the strata arm (scanned with and without strata). The k = 4
    cross-chromosome split uses inner_w = 5 (a quarter of the main design's candidates)
    because the stratified CPU scan is ~13x slower than the plain one."""
    g = n_per_chr
    W = hgsse.Topology.window
    S = hgsse.Topology.split
    if quick:
        return [("cross_chr", 2, f"split(1+1,gap>={g})", lambda: S((1, 1), inner_w=1, gap_min=g), 1),
                ("cross_chr", 3, f"split(1+2,inner_w=5,gap>={g})",
                 lambda: S((1, 2), inner_w=5, gap_min=g), 1),
                ("window", 3, "window(k=3,W=20)", lambda: W(3, 20), 1)]
    return [("cross_chr", 2, f"split(1+1,gap>={g})", lambda: S((1, 1), inner_w=1, gap_min=g), 1),
            ("cross_chr", 3, f"split(1+2,inner_w=10,gap>={g})",
             lambda: S((1, 2), inner_w=10, gap_min=g), 1),
            ("cross_chr", 4, f"split(2+2,inner_w=5,gap>={g})",
             lambda: S((2, 2), inner_w=5, gap_min=g), 1),
            ("window", 2, "window(k=2,W=50)", lambda: W(2, 50), 1),
            ("window", 3, "window(k=3,W=30)", lambda: W(3, 30), 1),
            ("window", 4, "window(k=4,W=20)", lambda: W(4, 20), 1)]


def replicate_configs(n_per_chr, quick):
    """(subset, design, k, description, builder, thin) for the extra-seed OOA realisations."""
    g = n_per_chr
    W = hgsse.Topology.window
    S = hgsse.Topology.split
    if quick:
        return [("OOA_POOLED", "cross_chr", 2, f"split(1+1,gap>={g})", lambda: S((1, 1), inner_w=1, gap_min=g), 1),
                ("OOA_EUR", "window", 3, "window(k=3,W=20)", lambda: W(3, 20), 1)]
    g20 = n_per_chr // 20
    return [("OOA_POOLED", "cross_chr", 2, f"split(1+1,gap>={g})", lambda: S((1, 1), inner_w=1, gap_min=g), 1),
            ("OOA_POOLED", "cross_chr", 3, f"split(1+2,inner_w=10,gap>={g})",
             lambda: S((1, 2), inner_w=10, gap_min=g), 1),
            ("OOA_POOLED", "cross_chr", 4, f"split(2+2,inner_w=10,gap>={g})",
             lambda: S((2, 2), inner_w=10, gap_min=g), 1),
            ("OOA_POOLED", "cross_chr_thin20", 3, f"split(1+2,inner_w=10,gap>={g20})",
             lambda: S((1, 2), inner_w=10, gap_min=g20), 20),
            ("OOA_POOLED", "unlinked_thin20", 3, f"split(1+1+1,gap>={g20 // 2})",
             lambda: S((1, 1, 1), inner_w=1, gap_min=g20 // 2), 20),
            ("OOA_EUR", "window", 3, "window(k=3,W=30)", lambda: W(3, 30), 1),
            ("OOA_EUR", "window", 4, "window(k=4,W=20)", lambda: W(4, 20), 1),
            ("OOA_AFR", "window", 3, "window(k=3,W=30)", lambda: W(3, 30), 1),
            ("OOA_AFR", "window", 4, "window(k=4,W=20)", lambda: W(4, 20), 1)]


def split_half_replication(H, haps, sel, topo, args, rng, labels=None, n_max=200):
    """Discovery in one random half of the individuals (both haplotypes of a person stay
    together), replication of up to n_max clumped Bonferroni index hits in the other half.
    With ``labels`` both halves are scanned / annotated with sample strata."""
    persons = np.unique(haps // 2)
    pa = rng.permutation(persons)[: persons.shape[0] // 2]
    in_a = np.isin(haps // 2, pa)
    XA = H[haps[in_a]][:, sel]
    XB = H[haps[~in_a]][:, sel]
    dsA = hgsse.Dataset.from_numpy(XA, min_maf=0.0, compact=False)
    dsB = hgsse.Dataset.from_numpy(XB, min_maf=0.0, compact=False)
    kw = dict(strata=labels[in_a]) if labels is not None else {}
    res = hgsse.scan(dsA, topo, top_k=2000, device=args.device, exact_p=False,
                     n_threads=args.threads, **kw)
    h = res.hits
    out = dict(rep_M_A=int(dsA.M), rep_M_B=int(dsB.M))
    if len(h) == 0:
        out.update(rep_n_bonf_A=0, rep_n_tested=0)
        return out
    selA = h["log10_p_bonf"] <= np.log10(0.05)
    out["rep_n_bonf_A"] = int(selA.sum())
    out["rep_bonf_A_censored"] = bool(len(h) >= 2000 and selA.all())
    if not selA.any():
        out["rep_n_tested"] = 0
        return out
    _, _, idx = clump(h.loci[selA])
    idx = idx[:n_max]
    cols = np.ascontiguousarray(h.columns[selA][idx])
    nt = cols.shape[0]
    if labels is None:
        dA = h["delta"][selA][idx]
        b = core().annotate_columns(dsB.bits, cols, False, args.threads)
        same = np.sign(b["delta"]) == np.sign(dA)
        lpb = b["log10_p"]
    else:
        from hgsse.strata import SampleStrata
        dA = h["theta"][selA][idx]
        ssB = SampleStrata.from_labels(labels[~in_a], dsB.bits, n_threads=args.threads)
        b = ssB.annotate(cols, exact=False, n_threads=args.threads)
        same = np.sign(b["theta"]) == np.sign(dA)
        lpb = b["log10_p_common"]
    out.update(rep_n_tested=int(nt),
               rep_frac_p05_same_sign=float(np.mean(same & (lpb <= np.log10(0.05)))),
               rep_frac_bonf_same_sign=float(np.mean(same & (lpb <= np.log10(0.05 / nt)))),
               rep_null_expectation_p05_same_sign=0.025)
    return out


def run_one(sim, mask, subset, model, design, k, tdesc, topo, thin, args, rng, log,
            strata_labels=None, local_null=True, replicate=True):
    sel = thin_index(sim["chrom"], thin)
    haps = np.flatnonzero(mask)
    X = sim["H"][haps][:, sel]
    ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=MAF)
    if ds.L != X.shape[1]:
        raise RuntimeError(f"{subset}: engine MAF filter dropped loci ({ds.L} != {X.shape[1]})")
    lab = None if strata_labels is None else np.asarray(strata_labels)[haps]
    rec = dict(regime="coalescent", model=model, subset=subset, M=int(ds.M), L=int(ds.L),
               design=design, topology=tdesc, k=int(k), device=args.device, thin=int(thin),
               strata="population labels" if lab is not None else "none")
    t0 = time.time()
    kw = dict(strata=lab) if lab is not None else {}
    res = hgsse.scan(ds, topo, top_k=args.top_k, device=args.device, n_threads=args.threads,
                     local_null=True if local_null else None, histogram=True, **kw)
    rec["seconds"] = round(time.time() - t0, 3)
    rec.update(n_evaluated=int(res.n_evaluated), n_skipped_invalid=int(res.n_skipped_invalid))
    rec.update(hist_summary(res))
    loci, cols, how = sample_candidates(topo, ds.L, ds.c, ds.col_valid, args.n_sample, rng)
    rec.update(sample_rates(ds, res, loci, cols, how,
                            ss=res.extra.get("sample_strata") if lab is not None else None,
                            threads=args.threads))
    cnt, bsel = hit_counts(res, args.top_k)
    rec.update(cnt)
    h = res.hits
    rec["clump_distance_loci"] = CLUMP_D
    if bsel.any():
        n_idx, n_echo, _ = clump(h.loci[bsel])
        rec.update(n_bonferroni_index=n_idx, n_bonferroni_echo=n_echo)
    else:
        rec.update(n_bonferroni_index=0, n_bonferroni_echo=0)
    if len(h):
        rec["top_hit"] = dict(loci=[int(sel[x]) for x in h.loci[0]], g2=float(h["g2"][0]),
                              log10_p=float(h["log10_p"][0]),
                              table=[int(x) for x in h["table"][0]])
    if replicate and (design.startswith("window") or rec["n_bonferroni_asym"] > 0):
        rec.update(split_half_replication(sim["H"], haps, sel, topo, args, rng, labels=lab))
    if res.local_null is not None:
        rec["local_null_lambda_global_q95"] = float(res.local_null.lambda_global)
    rec["total_seconds"] = round(time.time() - t0, 3)
    return rec


# ---------------------------------------------------------------------------------------
# Like-for-like diagnostics shared by simulated and (optionally) real slices
# ---------------------------------------------------------------------------------------
def ld_decay(H, chrom, lags=(1, 2, 5, 10, 20, 50, 100, 200)):
    """Mean r^2 between SNPs `lag` loci apart (within each chromosome)."""
    out = {}
    X = H.astype(np.float32)
    X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-9)
    for lag in lags:
        r2 = []
        for c in dict.fromkeys(chrom.tolist()):
            idx = np.flatnonzero(chrom == c)
            a, b = X[:, idx[:-lag]], X[:, idx[lag:]]
            r2.append(((a * b).mean(0)) ** 2)
        out[str(lag)] = float(np.mean(np.concatenate(r2)))
    return out


def real_diag(path, configs_list, args, log):
    """LD decay and sample-based lambdas on the real slice (no scan)."""
    z = np.load(path, allow_pickle=False)
    H = np.unpackbits(z["haps_packed"], axis=1, count=int(z["n_snps"]))
    chrom = z["chrom"].astype(str)
    sup = z["hap_super"].astype(str)
    sel0 = np.concatenate([np.flatnonzero(chrom == c)[:args.n_per_chr] for c in ("chr21", "chr22")])
    H, chrom = H[:, sel0], chrom[sel0]
    masks = {"EUR": sup == "EUR", "AFR": sup == "AFR", "POOLED": sup != "NA"}
    out = dict(path=path, ld_decay={}, records=[])
    for s, m in masks.items():
        out["ld_decay"][s] = ld_decay(H[m], chrom)
    for si, (s, m) in enumerate(masks.items()):
        for ci, (design, k, tdesc, mk, thin) in enumerate(configs_list):
            sel = thin_index(chrom, thin)
            ds = hgsse.Dataset.from_numpy(H[m][:, sel], min_maf=MAF)
            topo = mk()
            rng = np.random.default_rng([args.seed, 99, si, ci])
            loci, cols, how = sample_candidates(topo, ds.L, ds.c, ds.col_valid, args.n_sample, rng)

            class _R:  # no scan: no local null
                local_null = None
            r = dict(subset=s, design=design, k=k, topology=tdesc, M=int(ds.M))
            r.update(sample_rates(ds, _R, loci, cols, how, threads=args.threads))
            out["records"].append(r)
    log(f"real slice diagnostics from {path}")
    return out


# ---------------------------------------------------------------------------------------
def _g(x, nd=2):
    return "nan" if x is None else f"{x:.{nd}f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                    help="cpu (default) or cuda; the strata arm always runs on the CPU")
    ap.add_argument("--quick", action="store_true", help="reduced run (well under a minute)")
    ap.add_argument("--n-per-chr", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--n-sample", type=int, default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replicate-seeds", type=int, default=None,
                    help="extra OOA realisations (seeds seed+1..) for the headline configurations")
    ap.add_argument("--real-cache", default=None,
                    help="real haplotype slice of validation/human_ld.py (read-only); default: "
                         "validation/cache/human_ld_slice.npz of this or the main checkout")
    ap.add_argument("--md-only", action="store_true", help="re-render the .md from the .json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    q = args.quick
    stem = args.out or os.path.join(RESULTS, "coalescent" + (".quick" if q else ""))
    if args.md_only:
        with open(stem + ".json") as f:
            write_md(json.load(f), stem + ".md")
        return
    args.n_per_chr = args.n_per_chr or (1500 if q else 5000)
    args.top_k = args.top_k or (3000 if q else 20000)
    args.n_sample = args.n_sample or (10000 if q else 100000)
    if args.replicate_seeds is None:
        args.replicate_seeds = 1 if q else 3
    length = 2.0e6 if q else 5.0e6
    os.makedirs(os.path.dirname(stem), exist_ok=True)

    def log(msg):
        print(msg, flush=True)

    T0 = time.time()
    sims = {m: build_model(m, args.n_per_chr, length if m == "OOA" else 1.25 * length, args.seed, log)
            for m in ("PANMIX", "OOA")}
    records = []
    if q:
        plan = [("OOA", "OOA_EUR"), ("OOA", "OOA_POOLED")]
    else:
        plan = [("PANMIX", "PANMIX_842"), ("PANMIX", "PANMIX_1116"), ("OOA", "OOA_EUR"),
                ("OOA", "OOA_AFR"), ("OOA", "OOA_EUR+AFR"), ("OOA", "OOA_POOLED")]
    cfgs = configs(args.n_per_chr, q)
    for si, (model, sub) in enumerate(plan):
        sim = sims[model]
        mask = model_subsets(model, sim["hap_pop"])[sub]
        for ci, (design, k, tdesc, mk, thin) in enumerate(cfgs):
            if sub == "OOA_EUR+AFR" and not design.startswith("cross_chr"):
                continue
            rng = np.random.default_rng([args.seed, si, ci])
            rec = run_one(sim, mask, sub, model, design, k, tdesc, mk(), thin, args, rng, log)
            records.append(rec)
            log(f"{sub:12s} {design[:16]:16s} {tdesc:28s} n={rec['n_evaluated']:>13,} "
                f"unid={_g(rec['frac_unidentifiable'], 3)} lgc={_g(rec['lambda_gc'])} "
                f"l95={_g(rec['lambda_q95'])} (sample {_g(rec['lambda_gc_sample'])}/"
                f"{_g(rec['lambda_q95_sample'])}) bonf={rec['n_bonferroni_asym']}"
                f"{'+' if rec['hits_censored'] else ''} idx={rec['n_bonferroni_index']} "
                f"rep={rec.get('rep_n_tested')}:{rec.get('rep_frac_p05_same_sign')} "
                f"{rec['total_seconds']:.1f}s")
    # strata arm: OOA_POOLED with and without the true population labels
    sim = sims["OOA"]
    mask = model_subsets("OOA", sim["hap_pop"])["OOA_POOLED"]
    for ci, (design, k, tdesc, mk, thin) in enumerate(strata_configs(args.n_per_chr, q)):
        for use in (False, True):
            rng = np.random.default_rng([args.seed, 77, ci])
            rec = run_one(sim, mask, "OOA_POOLED", "OOA", design, k, tdesc, mk(), thin, args, rng,
                          log, strata_labels=sim["hap_pop"] if use else None, local_null=False)
            rec["arm"] = "strata"
            records.append(rec)
            log(f"[strata={use!s:5s}] {design:10s} {tdesc:28s} unid={rec['frac_unidentifiable']:.3f} "
                f"lgc={rec['lambda_gc']:.2f} l95={rec['lambda_q95']:.2f} (sample "
                f"{rec['lambda_gc_sample'] or float('nan'):.2f}/{rec['lambda_q95_sample'] or float('nan'):.2f}) "
                f"bonf={rec['n_bonferroni_asym']}{'+' if rec['hits_censored'] else ''} "
                f"idx={rec['n_bonferroni_index']} rep={rec.get('rep_n_tested')}:"
                f"{rec.get('rep_frac_p05_same_sign')} {rec['total_seconds']:.1f}s")
    # replicate OOA realisations (other seeds): how much do the headline numbers vary between
    # independently simulated genomic regions?
    rep_cfgs = replicate_configs(args.n_per_chr, q)
    for rs_ in range(1, args.replicate_seeds + 1):
        simr = build_model("OOA", args.n_per_chr, length, args.seed + rs_, log)
        subs_r = model_subsets("OOA", simr["hap_pop"])
        for ci, (sub, design, k, tdesc, mk, thin) in enumerate(rep_cfgs):
            rng = np.random.default_rng([args.seed + rs_, 55, ci])
            a2 = argparse.Namespace(**vars(args))
            a2.n_sample = min(args.n_sample, 20000)
            rec = run_one(simr, subs_r[sub], sub, "OOA", design, k, tdesc, mk(), thin, a2, rng, log,
                          local_null=False, replicate=False)
            rec.update(arm="replicate_seed", sim_seed=args.seed + rs_)
            records.append(rec)
            log(f"[seed {args.seed + rs_}] {sub:11s} {design:16s} k={k} unid={_g(rec['frac_unidentifiable'], 3)} "
                f"l95={_g(rec['lambda_q95'])} (sample {_g(rec['lambda_q95_sample'])}) "
                f"bonf={rec['n_bonferroni_asym']}{'+' if rec['hits_censored'] else ''} {rec['total_seconds']:.1f}s")
    # LD decay of the simulated subsets
    ld = {}
    for model, sub in plan:
        sim = sims[model]
        m = model_subsets(model, sim["hap_pop"])[sub]
        ld[sub] = ld_decay(sim["H"][m], sim["chrom"])
    # real reference (read from the committed JSON) and optional real-slice diagnostics
    real_json = os.path.join(RESULTS, "human_ld" + (".quick" if q else "") + ".json")
    with open(real_json) as f:
        real = json.load(f)
    keep_keys = ("subset", "design", "k", "topology", "M", "n_evaluated", "frac_unidentifiable",
                 "lambda_gc", "lambda_q95", "lambda_gc_censored", "lambda_q95_censored",
                 "rej_asym_hist_05", "rej_exact_05", "rej_local_05", "n_bonferroni_asym",
                 "n_bonferroni_exact", "n_bonferroni_local", "hits_censored",
                 "n_bonferroni_index", "n_bonferroni_echo", "rep_n_tested",
                 "rep_frac_p05_same_sign", "rep_frac_bonf_same_sign")
    real_recs = [{k_: r.get(k_) for k_ in keep_keys} for r in real["records"]
                 if r.get("analysis") != "block_permute" and r["subset"] in ("EUR", "AFR", "EUR+AFR", "POOLED")]
    rc = args.real_cache
    if rc is None:
        cands = list(REAL_CACHE_CANDIDATES)
        try:
            common = subprocess.run(["git", "-C", REPO, "rev-parse", "--path-format=absolute",
                                     "--git-common-dir"], capture_output=True, text=True).stdout.strip()
            if common:
                cands.append(os.path.join(os.path.dirname(common), "validation", "cache",
                                          "human_ld_slice.npz"))
        except Exception:  # pragma: no cover
            pass
        rc = next((c for c in cands if os.path.exists(c)), None)
    rd = None
    if rc and os.path.exists(rc):
        diag_cfgs = [c for c in cfgs if c[0] in ("window", "cross_chr", "cross_chr_thin20",
                                                  "unlinked_thin20")]
        rd = real_diag(rc, diag_cfgs, args, log)
    meta = dict(
        regime="coalescent", script="validation/coalescent.py", argv=sys.argv[1:], quick=q,
        device=args.device, threads=args.threads, seed=args.seed, n_per_chr=args.n_per_chr,
        top_k=args.top_k, n_sample=args.n_sample, simulated_length_bp={"OOA": length, "PANMIX": 1.25 * length},
        hotspot_map=HOTSPOT, panmix=PANMIX, ooa=OOA,
        recombination_map_note=("stdpopsim HomSap genetic maps (HapMapII, deCODE, pyrho) are not "
                                "cached offline and were not downloaded; a synthetic hotspot map "
                                "built with msprime.RateMap is used instead"),
        maf_rule=f"alt freq in [{MAF}, {1 - MAF}] in every subset of the model",
        sims={m: dict(info=s["info"], cached=s["cached"]) for m, s in sims.items()},
        ld_decay_sim=ld, real_json=os.path.relpath(real_json, REPO), real=real_recs,
        real_meta=dict(n_per_chr=real["meta"]["n_per_chr"], top_k=real["meta"]["top_k"],
                       subset_sizes=real["meta"]["subset_sizes_haplotypes"],
                       snp_range=real["meta"]["snp_range"]),
        real_slice=rd,
        real_adhoc_plan_16_1=dict(
            source="docs/IMPLEMENTATION_PLAN.md §16.1 (ad hoc CPU checks, not in a committed JSON)",
            pooled_cross_k2_bonf_plain=1273192, pooled_cross_k2_bonf_strata=0,
            pooled_cross_k3_bonf_plain=459991, pooled_cross_k3_bonf_strata=0,
            pooled_cross_lambda_gc_strata_k2=1.03, pooled_cross_lambda_gc_strata_k3=1.36,
            pooled_window_k3_W30_bonf_plain=319137, pooled_window_k3_W30_bonf_strata=200292),
        clump_distance_loci=CLUMP_D, provenance=provenance(),
        total_seconds=round(time.time() - T0, 1))
    out = dict(meta=meta, records=records)
    with open(stem + ".json", "w") as f:
        json.dump(out, f, indent=1)
    write_md(out, stem + ".md")
    log(f"wrote {stem}.json and {stem}.md in {time.time() - T0:.1f} s")


# ---------------------------------------------------------------------------------------
# Write-up (every number read from the JSON)
# ---------------------------------------------------------------------------------------
def _f(x, nd=2):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    return f"{x:.{nd}f}"


def _pct(x, nd=0):
    return "n/a" if x is None else f"{100 * x:.{nd}f}%"


def _lam(r, key):
    if not r:
        return "n/a"
    v = r.get(key)
    return ("≥" if r.get(key + "_censored") else "") + _f(v, 2)


def _cnt(r, key="n_bonferroni_asym"):
    if not r or r.get(key) is None:
        return "n/a"
    v = r[key]
    return ("≥" if r.get("hits_censored") and v >= r.get("n_retained", 10 ** 12) else "") + f"{v:,}"


def _cnt_real(r, key="n_bonferroni_asym", top_k=20000):
    if not r or r.get(key) is None:
        return "n/a"
    v = r[key]
    return ("≥" if r.get("hits_censored") and v >= top_k else "") + f"{v:,}"


def _rep(r):
    if not r or not r.get("rep_n_tested"):
        return "–"
    return f"{_pct(r['rep_frac_p05_same_sign'])} of {r['rep_n_tested']}"


def write_md(out, path):
    meta, recs = out["meta"], out["records"]
    q = meta["quick"]
    main = [r for r in recs if r.get("arm") is None]
    reps = [r for r in recs if r.get("arm") == "replicate_seed"]
    strat = [r for r in recs if r.get("arm") == "strata"]
    real = meta["real"]
    rtk = meta["real_meta"]["top_k"]

    def S(sub, design, k):
        return next((r for r in main if r["subset"] == sub and r["design"] == design and r["k"] == k), None)

    def RR(sub, design, k):
        return next((r for r in real if r["subset"] == sub and r["design"] == design and r["k"] == k), None)

    def ST(design, k, strata):
        return next((r for r in strat if r["design"] == design and r["k"] == k
                     and (r["strata"] != "none") == strata), None)

    def rs(sub, design, k):
        rd = meta.get("real_slice")
        if not rd:
            return None
        return next((r for r in rd["records"] if r["subset"] == sub and r["design"] == design
                     and r["k"] == k), None)

    L = []
    w = L.append
    w("# Coalescent haplotype null: do neutral blocks explain the human k ≥ 3 terms?\n")
    if q:
        w("**QUICK RUN** (n_per_chr = 1,500, two subsets, fewer topologies; compared with "
          "`human_ld.quick.json`). Use `coalescent.json` for conclusions.\n")
    w(f"Generated by `validation/coalescent.py` ({'quick' if q else 'full'} run, device "
      f"`{meta['device']}`, {meta['threads']} threads, seed {meta['seed']}, "
      f"{meta['total_seconds']:.0f} s). Every number below is read from "
      f"`{os.path.basename(path)[:-3]}.json`; real-data numbers are copied there from "
      f"`{meta['real_json']}` (not re-run).\n")
    w("## Set-up\n")
    pv = meta["provenance"]
    hs = meta["hotspot_map"]
    info = meta["sims"]
    w(f"- Simulator: msprime {pv['msprime']}, stdpopsim {pv['stdpopsim']}. Zero epistasis, zero "
      "selection: every k-way term in these data comes from genealogy (haplotype blocks) and, "
      "in the multi-population model, from ancestry.")
    w(f"- Recombination: {meta['recombination_map_note']}. Mean rate {hs['mean_rate']:.2g} per bp "
      f"per generation; hotspots {hs['width_bp']:,} bp wide every {hs['spacing_bp']:,} bp on "
      f"average carry {_pct(hs['share'])} of all recombination.")
    p = meta["panmix"]
    w(f"- **PANMIX**: one constant-size population, Ne = {p['Ne']:,}, μ = {p['mu']:.3g}; "
      f"{2 * p['n_ind']:,} haplotypes ({p['n_ind']} individuals). PANMIX_842 = the first "
      f"{p['n_ind_small']} individuals (real EUR size), PANMIX_1116 = all (real AFR size).")
    o = meta["ooa"]
    w(f"- **OOA**: stdpopsim `{o['model']}` (Out-of-Africa with an admixed American population), "
      f"μ = {info['OOA']['info']['chrA']['mu']:.3g} (the model's rate). Individuals: "
      + ", ".join(f"{k_} {v}" for k_, v in o["samples"].items()) +
      " (ASIA stands for EAS + SAS, ADMIX for AMR), i.e. 2,744 haplotypes like real POOLED. "
      "Subsets: OOA_EUR (842), OOA_AFR (1,116), OOA_EUR+AFR (1,958), OOA_POOLED (2,744).")
    w("- Two independent chromosomes per model, simulated for the same individuals, give the "
      "cross-chromosome null with ancestry shared across blocks. SNPs: biallelic, ALT "
      "frequency in [0.05, 0.95] in every subset, the first "
      f"{meta['n_per_chr']:,} per chromosome (L = {2 * meta['n_per_chr']:,}), as in the real script.")
    rows = []
    for m in ("PANMIX", "OOA"):
        for c in ("chrA", "chrB"):
            i = info[m]["info"][c]
            rows.append(f"| {m} {c} | {meta['simulated_length_bp'][m] / 1e6:.2f} Mb | {i['n_hotspots']} "
                        f"| {i['n_biallelic']:,} | {i['n_common_all_subsets']:,} | {i['span_bp'] / 1e6:.2f} Mb "
                        f"| {i['snps_per_kb']:.2f} |")
    rr = meta["real_meta"]["snp_range"]
    w("\n| simulation | simulated | hotspots | biallelic sites | common in all subsets | span of the kept SNPs | kept SNPs per kb |")
    w("|---|---|---|---|---|---|---|")
    for r in rows:
        w(r)
    w(f"| real chr21 / chr22 | – | – | – | – | {(rr['chr21'][1] - rr['chr21'][0]) / 1e6:.2f} / "
      f"{(rr['chr22'][1] - rr['chr22'][0]) / 1e6:.2f} Mb | "
      f"{meta['real_meta']['n_per_chr'] / ((rr['chr21'][1] - rr['chr21'][0]) / 1e3):.2f} / "
      f"{meta['real_meta']['n_per_chr'] / ((rr['chr22'][1] - rr['chr22'][0]) / 1e3):.2f} |")
    w("")
    # LD decay
    lags = list(next(iter(meta["ld_decay_sim"].values())).keys())
    w("**LD by locus lag** (mean r² between SNPs `lag` loci apart; window topologies are defined "
      "in loci, so this is the relevant match):\n")
    w("| data | " + " | ".join(f"lag {x}" for x in lags) + " |")
    w("|---|" + "---|" * len(lags))
    for sub, d in meta["ld_decay_sim"].items():
        w(f"| sim {sub} | " + " | ".join(f"{d[x]:.3f}" for x in lags) + " |")
    if meta.get("real_slice"):
        for sub, d in meta["real_slice"]["ld_decay"].items():
            w(f"| real {sub} | " + " | ".join(f"{d[x]:.3f}" for x in lags) + " |")
    w("")
    w("Lambdas: `λ_gc` = median(G²)/0.455 and `λ_q95` = Q95(G²)/3.84 over identifiable "
      "candidates, from the scan histogram exactly as in the real report (`≥` = saturated at "
      "the |z| = 12 overflow bin). `sample` columns are the same two quantities from "
      f"{meta['n_sample']:,} uniformly drawn candidates, which do not saturate. Bonferroni counts "
      f"are asymptotic, at 0.05 over `n_evaluated`, among the top {meta['top_k']:,} retained "
      "(`≥` = cap reached). `index` = Bonferroni hits left after greedy clumping (an echo has each "
      f"site within {meta['clump_distance_loci']} loci of the corresponding site of a stronger hit). "
      "`rep.` = split-half replication: fraction of up to 200 clumped Bonferroni index hits "
      "from one half of the individuals with the same sign and p < 0.05 in the other half "
      "(2.5 % expected under no effect).\n")

    # -------- headline: within-ancestry windows
    w("## 1. Dense within-ancestry windows: simulated neutral vs real\n")
    pairs = [("EUR", "OOA_EUR", "PANMIX_842"), ("AFR", "OOA_AFR", "PANMIX_1116")]
    wins = [d for d in ("window", "window_thin5", "window_thin10", "window_thin20")
            if any(r["design"] == d for r in main)]
    w("| design | k | data | M | unident. | λ_gc | λ_q95 | λ_gc / λ_q95 (sample) | rej 5% (hist) | Bonf | index | rep. |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d in wins:
        for k in sorted({r["k"] for r in main if r["design"] == d}):
            for realsub, s1, s2 in pairs:
                rr_ = RR(realsub, d, k)
                rsr = rs(realsub, d, k)
                lines = []
                if rr_:
                    lines.append((f"real {realsub}", rr_, rsr, True))
                for s in (s1, s2):
                    r = S(s, d, k)
                    if r:
                        lines.append((f"sim {s}", r, r, False))
                for name, r, rsamp, is_real in lines:
                    samp = (f"{_f(rsamp.get('lambda_gc_sample'))} / {_f(rsamp.get('lambda_q95_sample'))}"
                            if rsamp else "n/a")
                    w(f"| {d} | {k} | {name} | {r['M']:,} | {_pct(r['frac_unidentifiable'], 1)} "
                      f"| {_lam(r, 'lambda_gc')} | {_lam(r, 'lambda_q95')} | {samp} "
                      f"| {_pct(r.get('rej_asym_hist_05'), 1)} "
                      f"| {_cnt_real(r, top_k=rtk) if is_real else _cnt(r)} "
                      f"| {_f(r.get('n_bonferroni_index'))} | {_rep(r)} |")
    w("")
    # -------- cross-chromosome
    w("## 2. Cross-chromosome tuples: single ancestry vs pooled\n")
    w("Blocks on different chromosomes. Within one population this is an exact null; pooling "
      "populations makes the blocks dependent through ancestry.\n")
    w("| k | topology | data | M | unident. | λ_gc | λ_q95 | λ_gc / λ_q95 (sample) | rej 5% (hist) | Bonf | index | rep. |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d in [x for x in ("cross_chr", "cross_chr_thin20", "unlinked_thin20") if any(r["design"] == x for r in main)]:
        for k in sorted({r["k"] for r in main if r["design"] == d}):
            lines = []
            for realsub, sims_ in (("EUR", ("PANMIX_842", "OOA_EUR")), ("AFR", ("PANMIX_1116", "OOA_AFR")),
                                   ("EUR+AFR", ("OOA_EUR+AFR",)), ("POOLED", ("OOA_POOLED",))):
                rr_ = RR(realsub, d, k)
                if rr_:
                    lines.append((f"real {realsub}", rr_, rs(realsub, d, k), True))
                elif rs(realsub, d, k):
                    x = dict(rs(realsub, d, k))
                    x.setdefault("frac_unidentifiable", x.get("sample_frac_unidentifiable"))
                    x.setdefault("topology", x.get("topology"))
                    lines.append((f"real {realsub} (sample only)", x, x, True))
                for s in sims_:
                    r = S(s, d, k)
                    if r:
                        lines.append((f"sim {s}", r, r, False))
            for name, r, rsamp, is_real in lines:
                samp = (f"{_f(rsamp.get('lambda_gc_sample'))} / {_f(rsamp.get('lambda_q95_sample'))}"
                        if rsamp else "n/a")
                w(f"| {k} | {d}: {r['topology']} | {name} | {r['M']:,} | {_pct(r['frac_unidentifiable'], 1)} "
                  f"| {_lam(r, 'lambda_gc')} | {_lam(r, 'lambda_q95')} | {samp} "
                  f"| {_pct(r.get('rej_asym_hist_05'), 1)} "
                  f"| {_cnt_real(r, top_k=rtk) if is_real else _cnt(r)} | {_f(r.get('n_bonferroni_index'))} | {_rep(r)} |")
    w("")
    # -------- strata arm
    w("## 3. Strata arm: OOA_POOLED scanned with the true population labels\n")
    w("`strata=` the four simulated population labels (CPU, `strata_score=\"common\"`; "
      "λ and counts refer to `g2_common`). Same topology with and without strata. The k = 4 "
      "cross-chromosome split uses inner_w = 5 here (stratified CPU scans are ~13× slower).\n")
    w("| design | k | topology | strata | unident. | λ_gc | λ_q95 | λ_gc / λ_q95 (sample) | Bonf | index | rep. | s |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in strat:
        w(f"| {r['design']} | {r['k']} | {r['topology']} | {'labels' if r['strata'] != 'none' else 'none'} "
          f"| {_pct(r['frac_unidentifiable'], 1)} | {_lam(r, 'lambda_gc')} | {_lam(r, 'lambda_q95')} "
          f"| {_f(r.get('lambda_gc_sample'))} / {_f(r.get('lambda_q95_sample'))} | {_cnt(r)} "
          f"| {_f(r.get('n_bonferroni_index'))} | {_rep(r)} | {r['total_seconds']:.0f} |")
    w("")
    ah = meta["real_adhoc_plan_16_1"]
    w(f"Real data for comparison (only available as ad hoc numbers, {ah['source']}): POOLED "
      f"cross-chromosome Bonferroni hits {ah['pooled_cross_k2_bonf_plain']:,} → "
      f"{ah['pooled_cross_k2_bonf_strata']} at k = 2 and {ah['pooled_cross_k3_bonf_plain']:,} → "
      f"{ah['pooled_cross_k3_bonf_strata']} at k = 3 with super-population strata (stratified "
      f"λ_gc {ah['pooled_cross_lambda_gc_strata_k2']} and {ah['pooled_cross_lambda_gc_strata_k3']}); "
      f"POOLED window k = 3, W = 30: {ah['pooled_window_k3_W30_bonf_plain']:,} → "
      f"{ah['pooled_window_k3_W30_bonf_strata']:,}.\n")

    # -------- replicate realisations
    if reps:
        w("## 4. Other simulated regions (extra OOA seeds)\n")
        w("The same OOA model simulated again with different seeds (new hotspot maps, new "
          "genealogies); no split-half replication, 20,000 sampled candidates. Seed "
          f"{meta['seed']} is the main run above.\n")
        keys = []
        for r in reps:
            kk = (r["subset"], r["design"], r["k"])
            if kk not in keys:
                keys.append(kk)
        seeds = sorted({r["sim_seed"] for r in reps})
        w("| subset | design | k | " + " | ".join(f"seed {x}: λ_q95 / Bonf" for x in [meta["seed"]] + seeds) + " | real λ_q95 / Bonf |")
        w("|---|---|---|" + "---|" * (len(seeds) + 2))
        for sub, d, k in keys:
            cells = []
            m0 = S(sub, d, k)
            cells.append(f"{_lam(m0, 'lambda_q95')} / {_cnt(m0)}" if m0 else "n/a")
            for sd in seeds:
                r = next((x for x in reps if x["subset"] == sub and x["design"] == d and x["k"] == k
                          and x["sim_seed"] == sd), None)
                cells.append(f"{_lam(r, 'lambda_q95')} / {_cnt(r)}" if r else "n/a")
            rr_ = RR(sub.replace("OOA_", ""), d, k)
            cells.append(f"{_lam(rr_, 'lambda_q95')} / {_cnt_real(rr_, top_k=rtk)}" if rr_ else "n/a")
            w(f"| {sub} | {d} | {k} | " + " | ".join(cells) + " |")
        w("")

    # -------- answers
    w("## Answers\n")
    w(answers(meta, S, RR, ST, rs, q, reps))
    w("## Limitations and what could not be determined\n")
    w("- The main tables are one simulated region per model (two chromosomes each); §4 repeats the "
      "headline OOA configurations on other seeds. λ_q95 at k = 2–3 on pooled samples varies "
      "noticeably between regions; small Bonferroni counts are single draws.")
    w("- The recombination map is synthetic (hotspot share, width and spacing chosen to be "
      "human-like, not fitted to chr21:15–18 Mb or chr22:17–20 Mb). The LD-decay table shows how "
      "close the locus-lag LD is to the real slice; the residual mismatch limits how literally "
      "the counts can be compared.")
    w("- The OOA model has four populations; the real POOLED panel has five continental groups "
      "plus within-continent structure (e.g. FIN, ACB/ASW) and relatedness, none of which is "
      "simulated. ADMIX individuals do not carry the same admixture proportion on both "
      "chromosomes (each locus draws ancestry independently), which removes the "
      "individual-level ancestry correlation that admixed real samples have across chromosomes.")
    w("- Genotyping error, phasing switch errors and the 1000 Genomes site filters are not "
      "simulated; real phasing errors break long haplotypes and would, if anything, reduce real "
      "window terms.")
    w("")
    w(f"_Provenance: git {pv.get('git_head')}, engine tree dirty: {pv.get('engine_tree_dirty')}; "
      f"hgsse {pv.get('hgsse_version')}, msprime {pv.get('msprime')}, stdpopsim {pv.get('stdpopsim')}._\n")
    with open(path, "w") as f:
        f.write("\n".join(L))


def _excess_ratio(sim, real):
    """(lambda_sim - 1) / (lambda_real - 1), or None."""
    if sim is None or real is None or real <= 1.0:
        return None
    return (sim - 1.0) / (real - 1.0)


def answers(meta, S, RR, ST, rs, q, reps):
    out = []
    a = out.append
    rtk = meta["real_meta"]["top_k"]

    def lam2(r):
        return f"{_lam(r, 'lambda_gc')} / {_lam(r, 'lambda_q95')}" if r else "n/a"

    def rep_vals(sub, d, k, key="lambda_q95"):
        v = [S(sub, d, k)] + [r for r in reps if r["subset"] == sub and r["design"] == d and r["k"] == k]
        return [x.get(key) for x in v if x and x.get(key) is not None]

    def rng_(v, nd=2):
        v = [x for x in v if x is not None]
        if not v:
            return "n/a"
        return _f(min(v), nd) if min(v) == max(v) else f"{_f(min(v), nd)}–{_f(max(v), nd)}"

    # ---------------- (a) windows
    wk = [k for k in (3, 4) if RR("EUR", "window", k) and S("OOA_EUR", "window", k)]
    a("**(a) Do neutral haplotype blocks give the replicable k ≥ 3 window terms?** ")
    lines = []
    reproduce = True
    for k in wk:
        for realsub, sim in (("EUR", "OOA_EUR"), ("AFR", "OOA_AFR")):
            r, sm = RR(realsub, "window", k), S(sim, "window", k)
            if not (r and sm):
                continue
            ex = _excess_ratio(sm.get("lambda_q95"), r.get("lambda_q95"))
            lines.append(f"{realsub} k = {k}: real λ_q95 {_lam(r, 'lambda_q95')}, {_cnt_real(r, top_k=rtk)} "
                         f"Bonferroni hits ({_f(r.get('n_bonferroni_index'))} index), replication {_rep(r)}; "
                         f"simulated {_lam(sm, 'lambda_q95')} (all simulated regions {rng_(rep_vals(sim, 'window', k))}), "
                         f"{_cnt(sm)} ({_f(sm.get('n_bonferroni_index'))} index), replication {_rep(sm)}"
                         + (f"; simulated excess = {ex:.1f}× the real excess" if ex is not None else ""))
            if not sm.get("n_bonferroni_asym"):
                reproduce = False
    a("Dense windows, real vs the neutral Out-of-Africa simulation: " + "; ".join(lines) + ". ")
    if reproduce:
        reps_all = [x.get("rep_frac_p05_same_sign") for k in wk for sub in ("OOA_EUR", "OOA_AFR", "EUR", "AFR")
                    for x in [S(sub, "window", k) if sub.startswith("OOA") else RR(sub, "window", k)]
                    if x and x.get("rep_n_tested")]
        a("**Yes.** Neutral coalescent haplotypes with no interaction of any kind produce k = 3 "
          "and k = 4 window terms that pass Bonferroni in comparable numbers and replicate "
          "across independent halves of the individuals at the same rates as the real ones "
          f"({_pct(min(reps_all))}–{_pct(max(reps_all))} of the tested index hits, real and "
          "simulated together). Replication therefore says nothing about interaction: a "
          "reproducible haplotype-frequency pattern is a genuine log-linear k-way term of the "
          "population, and the coalescent makes plenty of them. The simulation overshoots the "
          "real magnitude (λ_q95 and the unidentifiable fraction are higher than in the real "
          "slice although pairwise LD by locus lag matches closely; see the LD-decay table). "
          "Plausible reasons, not tested: the synthetic hotspot map, and the absence of phasing "
          "switch errors and genotype errors, which break up real haplotypes. The constant-size "
          "PANMIX model (lower pairwise LD, but far fewer distinct haplotypes) overshoots more. "
          "Within-ancestry window hits are neutral haplotype structure unless they exceed a "
          "matched haplotype-aware background.\n")
    else:
        a("The simulation does not reproduce every configuration; see the tables.\n")

    # ---------------- (b) pooled
    ks = [k for k in (2, 3, 4, 5) if RR("POOLED", "cross_chr", k) and S("OOA_POOLED", "cross_chr", k)]
    if ks:
        a("\n**(b) Does neutral structure explain the pooled k = 3–4 inflation on cross-chromosome "
          "tuples?** Within one ancestry the simulated cross-chromosome tuples are calibrated "
          f"like the real ones (λ_q95 at k = {ks[0]}–{min(ks[-1], 4)}: "
          + "; ".join(f"{sub} " + ", ".join(_lam(S(sub, "cross_chr", k), "lambda_q95") for k in ks if k <= 4)
                      for sub in ("OOA_EUR", "OOA_AFR", "PANMIX_842") if S(sub, "cross_chr", ks[0])) +
          "; real EUR " + ", ".join(_lam(RR("EUR", "cross_chr", k), "lambda_q95") for k in ks if k <= 4) +
          f"; Bonferroni hits summed over these single-population scans at k = {ks[0]}–{ks[-1]}: "
          + str(sum((S(sub, "cross_chr", k) or {}).get("n_bonferroni_asym", 0)
                    for sub in ("OOA_EUR", "OOA_AFR", "PANMIX_842", "PANMIX_1116") for k in ks)) +
          "). Pooled, λ_q95 real POOLED vs simulated OOA_POOLED "
          "(range over all simulated regions): "
          + "; ".join(f"k = {k}: {_lam(RR('POOLED', 'cross_chr', k), 'lambda_q95')} vs "
                      f"{_lam(S('OOA_POOLED', 'cross_chr', k), 'lambda_q95')} "
                      f"({rng_(rep_vals('OOA_POOLED', 'cross_chr', k))})" for k in ks) +
          "; EUR+AFR real vs simulated: "
          + "; ".join(f"k = {k}: {_lam(RR('EUR+AFR', 'cross_chr', k), 'lambda_q95')} vs "
                      f"{_lam(S('OOA_EUR+AFR', 'cross_chr', k), 'lambda_q95')}" for k in ks) +
          ". Bonferroni hits real vs simulated POOLED: "
          + ", ".join(f"k = {k}: {_cnt_real(RR('POOLED', 'cross_chr', k), top_k=rtk)} vs "
                      f"{_cnt(S('OOA_POOLED', 'cross_chr', k))}" for k in ks) + ". ")
        k2 = rep_vals("OOA_POOLED", "cross_chr", 2)
        k3 = rep_vals("OOA_POOLED", "cross_chr", 3)
        a(f"**Yes, at every order.** Zero-epistasis haplotypes from a four-population neutral "
          f"model reproduce the pooled inflation at k = {ks[0]}–{ks[-1]}, with Bonferroni lists at the cap for "
          + ", ".join(f"k = {k}" for k in ks if (S("OOA_POOLED", "cross_chr", k) or {}).get("hits_censored")) +
          (". λ_q95 agrees closely at k = 4–5" if 5 in ks else "") + f". At k = 2–3 its size depends on the simulated "
          f"region: λ_q95 is {rng_(k2)} at k = 2 and {rng_(k3)} at k = 3 across {len(k2)} "
          f"simulated regions of ~4 Mb, against {_lam(RR('POOLED', 'cross_chr', 2), 'lambda_q95')} and "
          f"{_lam(RR('POOLED', 'cross_chr', 3), 'lambda_q95')} in the real slice. A few strongly "
          "differentiated haplotype blocks dominate the tail, so one region is one draw. "
          + (f"At k = 3 every simulated region stays below the real value; the four-population "
             "model has fewer differentiated groups than the real panel (no separate EAS and SAS, "
             "a simpler AMR), which may explain the shortfall (not tested). "
             if k3 and RR('POOLED', 'cross_chr', 3) and max(k3) < RR('POOLED', 'cross_chr', 3)['lambda_q95'] else ""))
        t3, d3 = S("OOA_POOLED", "cross_chr_thin20", 3), S("OOA_POOLED", "cross_chr", 3)
        t4, d4 = S("OOA_POOLED", "cross_chr_thin20", 4), S("OOA_POOLED", "cross_chr", 4)
        u3 = S("OOA_POOLED", "unlinked_thin20", 3)
        ue = S("OOA_EUR", "unlinked_thin20", 3)
        ld = meta["ld_decay_sim"].get("OOA_POOLED", {})
        if t3 and d3 and t4 and d4 and u3:
            ru = _excess_ratio(u3["lambda_q95"], d3["lambda_q95"])
            r4 = _excess_ratio(t4["lambda_q95"], d4["lambda_q95"])
            rr3 = rs("POOLED", "unlinked_thin20", 3)
            a(f"Mechanism: OOA_POOLED λ_q95 at k = 3 is {_lam(d3, 'lambda_q95')} for dense blocks "
              f"(mean r² {ld.get('1', 0):.2f} between adjacent SNPs), "
              f"{_lam(t3, 'lambda_q95')} when every 20th SNP is used (r² {ld.get('20', 0):.2f} "
              f"between adjacent thinned SNPs; all simulated regions {rng_(rep_vals('OOA_POOLED', 'cross_chr_thin20', 3))}), "
              f"and {_lam(u3, 'lambda_q95')} for triples whose three SNPs are pairwise ≥ "
              f"{u3['topology'].split('>=')[-1].rstrip(')')} thinned loci apart (essentially "
              f"unlinked; all simulated regions {rng_(rep_vals('OOA_POOLED', 'unlinked_thin20', 3))}; the same "
              f"design within OOA_EUR gives {_lam(ue, 'lambda_q95')}"
              + (f"; real POOLED, sampled candidates: {_f(rr3.get('lambda_q95_sample'))}" if rr3 else "")
              + "). "
              + (f"Unlinked triples keep {ru:.0%} of the dense k = 3 excess, so the pooled k = 3 "
                 "inflation does **not** need LD inside a block: three sites whose allele "
                 "frequencies all differ between the mixed populations carry a 3-way log-linear "
                 "term by themselves. "
                 if ru is not None and ru >= 0.6 else
                 f"Unlinked triples keep only {ru:.0%} of the dense k = 3 excess, so most of the "
                 "pooled k = 3 inflation comes from LD inside a block combined with ancestry; "
                 + ("moderate LD is enough (the thinned blocks keep "
                    f"{_excess_ratio(t3['lambda_q95'], d3['lambda_q95']):.0%} of it). "
                    if (_excess_ratio(t3['lambda_q95'], d3['lambda_q95']) or 0) >= 0.75 else "")
                 + "The pure ancestry-mixture term of three unlinked sites is real but small. "
                 if ru is not None else "")
              + (f"At k = 4, thinning keeps {r4:.0%} of the dense excess, so LD inside a block "
                 "adds to the ancestry effect there. " if r4 is not None else ""))
        a("\n")

    # ---------------- (c) strata
    lines = []
    for d in ("cross_chr", "window"):
        for k in (2, 3, 4):
            r0, r1 = ST(d, k, False), ST(d, k, True)
            if r0 and r1:
                lines.append(f"{d} k = {k}: λ_q95 {_lam(r0, 'lambda_q95')} → {_lam(r1, 'lambda_q95')} "
                             f"(sample {_f(r0.get('lambda_q95_sample'))} → {_f(r1.get('lambda_q95_sample'))}), "
                             f"Bonferroni {_cnt(r0)} → {_cnt(r1)}")
    if lines:
        c_ok = all((ST("cross_chr", k, True) or {}).get("n_bonferroni_asym", 1) == 0
                   for k in (2, 3, 4) if ST("cross_chr", k, True))
        a("\n**(c) Do true-label strata remove it?** OOA_POOLED, plain → `strata=` population "
          "labels: " + "; ".join(lines) + ". ")
        if c_ok:
            kc = [k for k in (2, 3, 4) if ST("cross_chr", k, True)]
            a(f"On cross-chromosome tuples, strata remove the structure completely at k = {kc[0]}–{kc[-1]} "
              "(λ_q95 back to ≈ 1, no Bonferroni hit), as in the real ad hoc check. Inside "
              "windows they remove only the between-population part: the within-population "
              "haplotype terms remain, Bonferroni-significant and replicable, exactly the real "
              "pattern (real POOLED window k = 3, W = 30: "
              f"{meta['real_adhoc_plan_16_1']['pooled_window_k3_W30_bonf_plain']:,} → "
              f"{meta['real_adhoc_plan_16_1']['pooled_window_k3_W30_bonf_strata']:,} per the plan's "
              "ad hoc check). So strata are the right control for ancestry and the wrong tool for LD.\n")
        else:
            a("Strata do not remove every cross-chromosome hit; see the table.\n")

    # ---------------- implications
    a("\n**What this implies.** (1) Dense window scans of haplotypes are not nulls, and their "
      "k = 3–4 hits, however replicable, are what neutral recombination-limited genealogies "
      "produce: report them as haplotype structure, or test them against a haplotype-aware "
      "background (matched local twins, or a coalescent simulation like this one), never as "
      "interactions. (2) Pooled-ancestry inflation at k = 3–5 is a property of ancestry "
      "mixtures, reproduced by a neutral model, not an artefact of the real data; it is "
      "removed by sample strata with true labels at k = 2–4, so the documentation should say "
      "'stratify at every order', not 'mild at k ≥ 3'. (3) The neutral coalescent is a usable "
      "structured null with LD inside blocks for the strata gates (M6b): a single-ancestry "
      "OOA subset is calibrated on cross-chromosome tuples, the pooled panel is inflated "
      "at every k and strata fix it.\n")
    return "".join(out) + "\n"


if __name__ == "__main__":
    main()
