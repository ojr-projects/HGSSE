"""M4 calibration gates (spec §8): stratified histogram engine feature, p-value utilities,
global / local empirical nulls, synthetic-null calibration, mixture inflation, permutation
null.

Calibration numbers measured while building M4 (synthetic, seeded; rates over identifiable
random candidates of window topologies, binary_ld backgrounds):

=============================  ======  ======  ===========  ===========
setting (rejections at 5 %)    asym.   exact   local q=0.5  local q=.95
=============================  ======  ======  ===========  ===========
k=3 M=2000 MAF .2-.5 rho .3    4.9 %   4.3 %   4.7 %        4.7 %
k=4 M=2000 MAF .2-.5 rho .3    5.1 %   3.6 %   4.9 %        4.9 %
k=4 M=500  MAF .05-.5 rho .3   7.1 %   1.7 %   2.8 %        4.8 %
k=4 M=500  MAF .05-.2 rho .3   10.7 %  0.7 %   0.5 %        5.1 %
k=5 M=500  MAF .05-.5 rho .3   12.1 %  1.3 %   1.8 %        5.5 %
=============================  ======  ======  ===========  ===========

The sparse rows reproduce the earlier "7.8 % at nominal 5 % for k = 4, M = 500" finding.
"""

import math

import numpy as np
import pytest
from scipy import stats

import hgsse
from hgsse import calibrate as cal
from hgsse import reference as R
from hgsse import synth as S
from hgsse._native import core
from hgsse.scan import scan_bits
from hgsse.topology import Topology

pytestmark = pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")
MANY = max(2, min(8, core().omp_max_threads()))


def onehot_ds(M=250, L=40, seed=0):
    codes, _ = S.dna_background(M, L, maf=(0.1, 0.5), rho=0.2, third_allele_rate=0.15,
                                seed=seed)
    return hgsse.Dataset.from_numpy(codes, alphabet="DNA", reduction="onehot", min_maf=0.08,
                                    compact=False)


def ld_ds(M=300, L=80, seed=0, rho=0.5, maf=(0.05, 0.5)):
    X, _ = S.binary_ld(M, L, maf=maf, rho=rho, seed=seed)
    return hgsse.Dataset.from_numpy(X)


# ---------------------------------------------------------------------------
# Engine: opt-in stratified histogram
# ---------------------------------------------------------------------------
STRAT_CASES = [
    ("ld_w3", lambda: ld_ds(), Topology.window(3, 6), dict(region_size=13, span_edges=[2, 4])),
    ("ld_w5", lambda: ld_ds(M=200, L=30, seed=1), Topology.window(5, 7), dict(region_size=7)),
    ("onehot_w2", lambda: onehot_ds(), Topology.window(2, 5),
     dict(region_size=9, maf_edges=(0.15, 0.3))),
    ("onehot_split", lambda: onehot_ds(L=25, seed=2),
     Topology.split((2, 1), inner_w=3, gap_min=2, gap_max=8), dict(region_size=4)),
    ("ld_split3", lambda: ld_ds(M=150, L=30, seed=3),
     Topology.split((1, 2, 1), inner_w=2, gap_min=1, gap_max=5), dict(region_size=5,
                                                                    span_edges=[6])),
]


def brute_force_strata(ds, topo, strata):
    """Stratified histogram and unidentifiable counts from enumerate + annotate."""
    ranks, loci, cols = topo.enumerate(ds.L, ds.c)
    ok = ds.col_valid[cols].all(axis=1) if len(ranks) else np.zeros(0, bool)
    loci, cols = loci[ok], cols[ok]
    a = core().annotate_columns(ds.bits, np.ascontiguousarray(cols), False, 1)
    rs = strata["region_size"]
    n_reg = -(-ds.L // rs)
    nm, edges = strata["n_maf_bins"], np.asarray(strata["span_edges"], dtype=np.int64)
    hist = np.zeros((n_reg, nm, edges.size + 1, R.HIST_NBINS), dtype=np.int64)
    unid = np.zeros(hist.shape[:3], dtype=np.int64)
    reg = loci[:, 0] // rs
    mb = strata["col_maf_bin"][cols].min(axis=1)
    sb = np.searchsorted(edges, loci[:, -1] - loci[:, 0], side="right")
    hb = np.array([R.hist_bin(z) for z in a["z"]], dtype=np.int64)
    np.add.at(hist, (reg, mb, sb, hb), 1)
    np.add.at(unid, (reg, mb, sb), a["unidentifiable"].astype(np.int64))
    return hist, unid, int(ok.sum())


@pytest.mark.parametrize("name,make,topo,kw", STRAT_CASES, ids=[c[0] for c in STRAT_CASES])
def test_stratified_histogram_exact_and_deterministic(name, make, topo, kw):
    ds = make()
    spec = cal.StrataSpec(**kw)
    strata = spec.resolve(ds)
    exp_hist, exp_unid, n_valid = brute_force_strata(ds, topo, strata)
    # device="cpu": exact (oracle) histograms, both CPU paths and thread counts
    base = scan_bits(ds.bits, ds.c, ds.col_valid, topo, top_k=7, histogram=True, device="cpu")
    for path in ("fast", "simple"):
        for nt in (1, 3, MANY):
            r = scan_bits(ds.bits, ds.c, ds.col_valid, topo, top_k=7, histogram=True,
                          path=path, n_threads=nt, strata=strata, device="cpu")
            np.testing.assert_array_equal(r.extra["strat_histogram"], exp_hist)
            np.testing.assert_array_equal(r.extra["strat_unidentifiable"], exp_unid)
            np.testing.assert_array_equal(r.extra["strat_histogram"].sum(axis=(0, 1, 2)),
                                          r.histogram)
            assert r.extra["n_unidentifiable"] == int(exp_unid.sum())
            assert r.n_evaluated == n_valid
            # hits, scores and the global histogram are unaffected by the option
            np.testing.assert_array_equal(r.hits.rank, base.hits.rank)
            np.testing.assert_array_equal(r.hits.score, base.hits.score)
            np.testing.assert_array_equal(r.histogram, base.histogram)


def test_stratified_off_is_unchanged():
    ds = ld_ds(M=400, L=120, seed=4)
    topo = Topology.window(4, 6)
    for hist in (False, True):
        a = scan_bits(ds.bits, 1, ds.col_valid, topo, top_k=30, histogram=hist, device="cpu")
        assert "strat_histogram" not in a.extra
        d = core().scan_cpu(ds.bits, 1, ds.col_valid, topo.native, "g2", 30, None, hist, 0,
                            "fast", True)
        np.testing.assert_array_equal(a.hits.score, d["score"])
        assert "strat_histogram" not in d
    # M7.1: the unidentifiable counter is maintained in every g2 scan (before: only with a
    # histogram), and it is the same with or without one / with or without bound skipping
    n_u = a.extra["n_unidentifiable"]
    assert n_u > 0
    for kw in (dict(), dict(g2_bound_skip=False), dict(histogram=True), dict(path="simple")):
        assert scan_bits(ds.bits, 1, ds.col_valid, topo, top_k=3, **kw).extra[
            "n_unidentifiable"] == n_u


def test_stratified_errors():
    ds = ld_ds(M=100, L=20)
    topo = Topology.window(3, 4)
    good = cal.StrataSpec(region_size=5).resolve(ds)
    bad = dict(good, col_maf_bin=np.full(ds.n_cols, 9, dtype=np.uint8))
    with pytest.raises(ValueError):
        scan_bits(ds.bits, 1, ds.col_valid, topo, strata=bad)
    with pytest.raises(ValueError):
        scan_bits(ds.bits, 1, ds.col_valid, topo, strata=dict(good, span_edges=[3, 3]))
    with pytest.raises(ValueError):  # wrong col_maf_bin length
        core().scan_cpu(ds.bits, 1, ds.col_valid, topo.native, "g2", 1, None, True, 0, "fast",
                        True, 1, good["col_maf_bin"][:-1], 5, [])
    with pytest.raises(ValueError):
        cal.StrataSpec(region_size=0).resolve(ds)
    with pytest.raises(ValueError, match="metric='g2'"):
        hgsse.scan(ds, topo, metric="coinfo", local_null=True)


# ---------------------------------------------------------------------------
# p-value utilities
# ---------------------------------------------------------------------------
def test_log10_p_and_bonferroni():
    g = np.array([0.0, 0.5, 3.84, 30.0, 1e4])
    exp = [R.asymptotic_log10_p(x) for x in g]
    np.testing.assert_allclose(cal.log10_p_chi2_1(g), exp, rtol=1e-12)
    np.testing.assert_allclose(cal.log10_p_chi2_1(g), [core().asymptotic_log10_p(x) for x in g],
                               rtol=1e-9)
    assert cal.log10_p_chi2_1(1e6) < -2e5  # far below double underflow
    np.testing.assert_allclose(cal.bonferroni_log10([-10.0, -1.0], 1000), [-7.0, 0.0])


def test_bh_tail_properties_random():
    rng = np.random.default_rng(0)
    for trial in range(30):
        n = int(rng.integers(5, 400))
        p = np.sort(np.concatenate([rng.random(n - 3), 10.0 ** -rng.uniform(2, 8, 3)]))
        q_full = cal.bh_adjust(p)
        r = int(rng.integers(1, n + 1))
        lq, ex = cal.bh_log10_tail(np.log10(p[:r]), n)
        q = 10.0 ** lq
        assert np.all(q >= q_full[:r] * (1 - 1e-9))
        np.testing.assert_allclose(q[ex], q_full[:r][ex], rtol=1e-9)
        if r == n:
            assert ex.all()
        lq2, ex2 = cal.bh_log10_tail(np.log10(p[:r]), n, is_prefix=False)
        assert not ex2.any()
        np.testing.assert_allclose(lq2, lq)


def test_lambda_from_histogram_matches_sample_median():
    rng = np.random.default_rng(1)
    for scale in (1.0, 1.3, 2.0):
        z = rng.standard_normal(200_000) * math.sqrt(scale)
        h = np.zeros(R.HIST_NBINS, dtype=np.int64)
        np.add.at(h, [R.hist_bin(v) for v in z], 1)
        lam = float(cal.lambda_from_histogram(h))
        assert abs(lam - np.median(z ** 2) / cal.CHI2_1_MEDIAN) < 0.01
        assert abs(lam - scale) < 0.03
        lam95 = float(cal.lambda_from_histogram(h, quantile=0.95))
        assert abs(lam95 - scale) < 0.05
    folded = cal.abs_z_counts(h)
    assert folded.sum() == h.sum() and folded.shape == (291,)
    assert np.isnan(cal.lambda_from_histogram(np.zeros(R.HIST_NBINS, dtype=np.int64)))


def test_gc_adjust():
    g = np.array([1.0, 10.0, 40.0])
    np.testing.assert_allclose(cal.gc_adjust_log10_p(g, 2.0), cal.log10_p_chi2_1(g / 2.0))
    np.testing.assert_allclose(cal.gc_adjust_log10_p(g, 0.5), cal.log10_p_chi2_1(g))
    np.testing.assert_allclose(cal.gc_adjust_log10_p(g, 0.5, clamp=False),
                               cal.log10_p_chi2_1(g * 2.0))


# ---------------------------------------------------------------------------
# Local null object
# ---------------------------------------------------------------------------
def test_local_null_assignment_and_pooling():
    ds = ld_ds(M=500, L=400, seed=2)
    topo = Topology.window(3, 6)
    res = hgsse.scan(ds, topo, top_k=50, local_null=dict(max_regions=40, min_count=10))
    ln = res.local_null
    assert ln.n_regions == 40 and ln.region_size == 10 and ln.n_maf_bins == 5
    h = res.hits
    reg, mb, sb = ln.strata_of(h.loci, h.columns)
    np.testing.assert_array_equal(h.stratum_region, reg)
    np.testing.assert_array_equal(h.stratum_maf_bin, mb)
    maf = np.minimum(ds.col_freq, 1 - ds.col_freq)[h.columns].min(axis=1)
    np.testing.assert_array_equal(mb, np.searchsorted([0.1, 0.2, 0.3, 0.4], maf, side="right"))
    assert (h.stratum_level == 0).all() and (h.stratum_n >= 10).all()
    # identifiable-candidate counts: per-stratum sizes sum to the identifiable total
    tab = ln.stratum_table()
    assert tab["n"].sum() == res.n_evaluated - res.extra["n_unidentifiable"]
    # p-value = chi2 tail at g2 / max(lambda, 1)
    np.testing.assert_allclose(h.log10_p_local, cal.log10_p_chi2_1(
        h.g2 / np.maximum(h.lambda_local, 1.0)))
    # huge min_count: everything falls back to the global stratum
    big = hgsse.scan(ds, topo, top_k=50, local_null=dict(min_count=10**9))
    assert (big.hits.stratum_level == 3).all()
    np.testing.assert_allclose(big.hits.lambda_local, big.local_null.lambda_global)
    # intermediate: MAF-only pooling once regions are too small
    mid = hgsse.scan(ds, topo, top_k=50, local_null=dict(max_regions=200, min_count=600))
    assert set(np.unique(mid.hits.stratum_level)) <= {1, 2, 3}
    d = mid.local_null.describe()
    assert d["n_regions"] == -(-ds.L // d["region_size"]) and len(d["lambda_by_maf"]) == 5


# ---------------------------------------------------------------------------
# Synthetic-null calibration (gates)
# ---------------------------------------------------------------------------
def _fwer(n_rep, M, L, k, W, maf, rho, seed):
    rng = np.random.default_rng(seed)
    hits = {"asym": 0, "exact": 0, "local": 0}
    for _ in range(n_rep):
        X, _ = S.binary_ld(M, L, maf=maf, rho=rho, seed=rng)
        ds = hgsse.Dataset.from_numpy(X)
        res = hgsse.scan(ds, Topology.window(k, W), top_k=100, local_null=True)
        a = math.log10(0.05)
        hits["asym"] += bool((res.hits.log10_p_bonf <= a).any())
        hits["exact"] += bool((res.hits.log10_p_exact_bonf <= a).any())
        hits["local"] += bool((res.hits.log10_p_local_bonf <= a).any())
    return hits


def _binom_upper(n, p=0.05, q=0.999):
    return int(stats.binom.ppf(q, n, p))


@pytest.mark.parametrize("k,W", [(3, 10), (4, 8)])
def test_null_fwer_bonferroni_comfortable(k, W):
    n = 40
    hits = _fwer(n, M=1000, L=250, k=k, W=W, maf=(0.2, 0.5), rho=0.3, seed=100 + k)
    ub = _binom_upper(n)
    assert hits["asym"] <= ub and hits["exact"] <= ub and hits["local"] <= ub, hits


@pytest.mark.slow
@pytest.mark.parametrize("k,W,maf", [(3, 10, (0.05, 0.5)), (4, 8, (0.2, 0.5)),
                                     (3, 10, (0.2, 0.5))])
def test_null_fwer_bonferroni_comfortable_slow(k, W, maf):
    n = 200
    hits = _fwer(n, M=1000, L=300, k=k, W=W, maf=maf, rho=0.5, seed=200 + k)
    ub = _binom_upper(n)
    assert hits["asym"] <= ub and hits["exact"] <= ub and hits["local"] <= ub, hits


def _random_candidate_pvalues(M, L, k, W, maf, rho, n_rep, n_cand, seed):
    """(asym, exact, local q.5, local q.95) log10 p of random identifiable candidates."""
    rng = np.random.default_rng(seed)
    out = [[], [], [], []]
    for _ in range(n_rep):
        X, _ = S.binary_ld(M, L, maf=maf, rho=rho, seed=rng)
        ds = hgsse.Dataset.from_numpy(X)
        topo = Topology.window(k, W)
        r50 = hgsse.scan(ds, topo, top_k=0, local_null=dict(quantile=0.5))
        r95 = hgsse.scan(ds, topo, top_k=0, local_null=dict(quantile=0.95))
        _, loci, cols = topo.enumerate(ds.L, 1)
        sel = rng.choice(len(loci), size=min(n_cand, len(loci)), replace=False)
        a = core().annotate_columns(ds.bits, np.ascontiguousarray(cols[sel]), True, 0)
        ok = a["unidentifiable"] == 0
        out[0].append(a["log10_p"][ok])
        out[1].append(a["log10_p_exact"][ok])
        for j, r in ((2, r50), (3, r95)):
            asg = r.local_null.assign(loci[sel], cols[sel])
            out[j].append(r.local_null.adjust_log10_p(a["g2"], asg["lam"])[ok])
    return [10.0 ** np.concatenate(v) for v in out]


@pytest.mark.parametrize("k", [3, 4])
def test_random_candidate_pvalues_uniform(k):
    pa, pe, p50, p95 = _random_candidate_pvalues(2000, 400, k, 8, (0.2, 0.5), 0.3, n_rep=6,
                                                 n_cand=3000, seed=10 + k)
    assert pa.size > 10_000
    assert stats.kstest(pa, "uniform").pvalue > 0.01
    se = math.sqrt(0.05 * 0.95 / pa.size)
    for p in (pa, p50, p95):
        assert abs(np.mean(p <= 0.05) - 0.05) < 4 * se
    # binned chi-square on 20 bins as a second uniformity check
    counts = np.histogram(pa, bins=20, range=(0, 1))[0]
    assert stats.chisquare(counts).pvalue > 0.001
    # the exact conditional p-value is discrete and conservative
    assert np.mean(pe <= 0.05) <= 0.05 + 3 * se


@pytest.mark.parametrize("k,maf", [(4, (0.05, 0.5)), (5, (0.05, 0.5)), (4, (0.05, 0.2))])
def test_sparse_cells_anticonservative_and_fixes(k, maf):
    """Record (and pin down) the known sparse-cell miscalibration at M = 500 and what fixes
    it: the asymptotic χ²₁ p-value is anti-conservative; the exact conditional p-value is
    conservative; the local null with the default 95th-percentile lambda is ≈ nominal,
    whereas median (genomic-control style) rescaling over-corrects."""
    pa, pe, p50, p95 = _random_candidate_pvalues(500, 400, k, 8, maf, 0.3, n_rep=6,
                                                 n_cand=3000, seed=20 + k)
    rate = {name: float(np.mean(p <= 0.05)) for name, p in
            (("asym", pa), ("exact", pe), ("local_q50", p50), ("local_q95", p95))}
    se = math.sqrt(0.05 * 0.95 / pa.size)
    assert rate["asym"] > 0.05 + 4 * se, rate          # anti-conservative
    assert rate["exact"] <= 0.05, rate                   # conservative
    assert rate["local_q50"] < 0.05, rate                # over-corrects
    assert abs(rate["local_q95"] - 0.05) < 0.012, rate   # ≈ nominal


def test_sparse_cells_fwer():
    """Bonferroni-level behaviour at k = 4, M = 500 (sparse): asymptotic p-values give more
    family-wise false positives than nominal; exact and local-null p-values do not."""
    n = 40
    hits = _fwer(n, M=500, L=300, k=4, W=8, maf=(0.05, 0.5), rho=0.3, seed=7)
    ub = _binom_upper(n)
    assert hits["exact"] <= ub and hits["local"] <= ub, hits
    assert hits["asym"] >= hits["exact"], hits


# ---------------------------------------------------------------------------
# Mixture inflation (sample structure)
# ---------------------------------------------------------------------------
WIN = {2: 20, 3: 10, 4: 8, 5: 8, 6: 8}


def _mixture_lambda(k, fst, M=1000, L=300, seed=0, maf=(0.05, 0.5)):
    X, _ = S.binary_mixture(M, L, K=2, fst=fst, maf=maf, seed=seed)
    ds = hgsse.Dataset.from_numpy(X)
    topo = Topology.window(k, WIN[k])
    res = hgsse.scan(ds, topo, top_k=100, local_null=True)
    return ds, topo, res


def test_mixture_inflation_by_order():
    """Measured lambda_gc (M = 4000, MAF 0.2–0.5, 2 populations; mean of 2 datasets):

    ======  =====  =====  =====  =====  =====
    Fst     k=2    k=3    k=4    k=5    k=6
    ======  =====  =====  =====  =====  =====
    0       0.94   1.03   1.01   1.01   1.08
    0.05    2.31   1.00   1.01   1.03   1.15
    0.1     5.18   1.06   1.03   1.08   1.27
    0.2     16.2   1.30   1.13   1.21   1.48
    ======  =====  =====  =====  =====  =====

    Structure inflation is overwhelmingly a k = 2 phenomenon (pairwise association), mild
    at k = 3–4, and at k = 5–6 it is mixed with sparse-cell inflation (the Fst = 0 row).
    At M = 1000 with MAF 0.05–0.5 the sparse-cell baseline alone is 1.26 / 1.75 / 2.24 at
    k = 4 / 5 / 6, which masks the structure effect there.
    """
    lam = {}
    for k in (2, 3):
        for fst in (0.0, 0.1):
            lam[k, fst] = hgsse.scan(
                hgsse.Dataset.from_numpy(S.binary_mixture(2000, 300, K=2, fst=fst,
                                                          maf=(0.2, 0.5), seed=k)[0]),
                Topology.window(k, WIN[k]), top_k=0, histogram=True).lambda_gc
    assert lam[2, 0.1] > 2.0 and abs(lam[2, 0.0] - 1) < 0.15, lam
    assert lam[3, 0.1] < 1.2 and lam[3, 0.1] < lam[2, 0.1] / 2, lam


def test_mixture_local_null_rescales_bulk_but_not_tail():
    """Site-side stratification does not remove sample structure: inflation from a
    2-population mixture is uniform across regions, so the local null acts like a
    tail-quantile genomic control. It restores the 5 % rejection rate of random candidates
    (bulk), but tuples of strongly differentiated sites keep Bonferroni-level false
    positives at k = 2."""
    rng = np.random.default_rng(3)
    ds, topo, res = _mixture_lambda(2, 0.1, seed=rng)
    assert res.lambda_gc > 1.8
    _, loci, cols = topo.enumerate(ds.L, 1)
    sel = rng.choice(len(loci), size=4000, replace=False)
    a = core().annotate_columns(ds.bits, np.ascontiguousarray(cols[sel]), False, 0)
    asg = res.local_null.assign(loci[sel], cols[sel])
    p_loc = 10.0 ** res.local_null.adjust_log10_p(a["g2"], asg["lam"])
    p_asy = 10.0 ** a["log10_p"]
    assert np.mean(p_asy <= 0.05) > 0.15
    assert abs(np.mean(p_loc <= 0.05) - 0.05) < 0.02
    # ... but the Bonferroni tail is still full of structure-driven hits
    assert (res.hits.log10_p_local_bonf <= math.log10(0.05)).any()


@pytest.mark.slow
def test_mixture_inflation_table_slow():
    for fst in (0.0, 0.1, 0.2):
        for k in (2, 3, 4, 5, 6):
            _, _, res = _mixture_lambda(k, fst, M=4000, maf=(0.2, 0.5), seed=k)
            assert np.isfinite(res.lambda_gc)
            if k == 2 and fst >= 0.1:
                assert res.lambda_gc > 3


# ---------------------------------------------------------------------------
# Permutation null (multi-block only)
# ---------------------------------------------------------------------------
def test_block_permute_rejects_single_block():
    ds = ld_ds(M=200, L=50)
    with pytest.raises(ValueError, match="multi-block"):
        hgsse.scan(ds, Topology.window(3, 5), null="block_permute")
    with pytest.raises(ValueError, match="multi-block"):
        cal.block_permute_null(ds, Topology.window(3, 5))
    with pytest.raises(ValueError):
        hgsse.scan(ds, Topology.window(3, 5), null="shuffle")


def test_block_permute_null_and_efdr():
    X, _ = S.binary_ld(1000, 400, rho=0.4, maf=(0.3, 0.5), seed=11)
    plant = (100, 103, 260, 262)
    X, _ = S.plant_xor(X, plant, 0.35, rng=1, eps_mode="added")
    ds = hgsse.Dataset.from_numpy(X)
    topo = Topology.split((2, 2), inner_w=5, gap_min=60)
    res = hgsse.scan(ds, topo, top_k=200, null="block_permute", n_permutations=3, null_seed=4)
    pn = res.permutation_null
    assert pn.segment_length == 60 and pn.n_permutations == 3
    assert pn.n_evaluated == res.n_evaluated
    assert all(t.shape[0] == 200 for t in pn.tails)
    assert pn.frac_decoupled > 0.9
    h = res.hits
    assert tuple(h.loci[0]) == plant
    assert h.efdr[0] < 0.05 and not h.efdr_censored[0]
    assert np.all(np.diff(h.efdr) >= -1e-12)        # monotone in the score order
    assert np.all((h.efdr >= 0) & (h.efdr <= 1))
    np.testing.assert_allclose(h.efdr_null_mean[0], 0.0)
    # null data: retained hits are not FDR-significant (with only R = 3 replicates the very
    # top hit can still get eFDR 0 when it beats every null maximum; documented)
    X0, _ = S.binary_ld(1000, 400, rho=0.4, maf=(0.3, 0.5), seed=12)
    ds0 = hgsse.Dataset.from_numpy(X0)
    r0 = hgsse.scan(ds0, topo, top_k=200, null_permutations=3)
    assert np.median(r0.hits.efdr[:50]) > 0.5
    # permutation preserves per-column frequencies (so validity and counts)
    assert r0.permutation_null.n_evaluated == r0.n_evaluated
    assert r0.hits.meta["permutation_null"]["method"] == "block_permute"


def test_permutation_null_efdr_counts():
    pn = cal.PermutationNull(tails=[np.array([5.0, 3.0, 1.0]), np.array([4.0, 2.0])],
                             complete=[True, False], n_evaluated=3, histograms=None,
                             segment_length=1, n_permutations=2, seed=0, frac_decoupled=1.0,
                             metric="g2")
    c, cens = pn.null_counts([4.5, 2.0, 1.5])
    np.testing.assert_allclose(c, [0.5, 2.0, 2.0])
    np.testing.assert_array_equal(cens, [False, False, True])
    e, _ = pn.efdr(np.array([6.0, 4.5, 2.0]))
    np.testing.assert_allclose(e, [0.0, 0.25, 2.0 / 3.0])
    e2, _ = pn.efdr(np.array([6.0, 1.0, 0.5]))   # raw [0, 1 (capped), 5/6] -> monotone
    np.testing.assert_allclose(e2, [0.0, 5.0 / 6.0, 5.0 / 6.0])
