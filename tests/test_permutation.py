"""M19: Westfall-Young permutation threshold for contrast scans (hgsse.permutation).

API and errors, the (b+1)/(B+1) convention and threshold consistency, determinism (seed,
threads, device), within-strata permutation, unchanged default outputs, and a small FWER
check on null data. The full gates are in validation/wy_contrast.py.
"""

import math
import warnings

import numpy as np
import pytest
from scipy import stats

import hgsse
from hgsse import permutation as P
from hgsse.synth import _chain, plant_loglinear
from hgsse.topology import Topology


def _ds(X):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return hgsse.Dataset.from_numpy(np.asarray(X, np.uint8), min_maf=0.05, compact=False)


def _null(seed, M=400, L=14, rho=0.8):
    rng = np.random.default_rng(seed)
    X, _ = _chain(M, rng.uniform(0.15, 0.5, L), np.full(L - 1, rho), rng)
    y = rng.permutation(np.repeat([0, 1], M // 2))
    return X, y


@pytest.fixture(scope="module")
def small():
    X, y = _null(1)
    return _ds(X), y, Topology.window(2, X.shape[1] - 1)


def _scan(ds, topo, y, **kw):
    kw.setdefault("device", "cpu")
    kw.setdefault("n_threads", 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", P.WYDepthWarning)
        return hgsse.scan(ds, topo, contrast=y, top_k=kw.pop("top_k", 60), **kw)


# ---------------------------------------------------------------------------
# API and errors
# ---------------------------------------------------------------------------
def test_default_has_no_wy(small):
    ds, y, topo = small
    r = _scan(ds, topo, y)
    assert r.wy is None
    assert "log10_p_wy" not in r.hits.data and "wy" not in r.hits.meta
    with pytest.raises(ValueError, match="fwer='permutation'"):
        r.wy_threshold(0.05)


def test_errors(small):
    ds, y, topo = small
    with pytest.raises(ValueError, match="exchangeable"):
        hgsse.scan(ds, topo, fwer="permutation", n_perm=10, device="cpu")
    with pytest.raises(ValueError, match="exchangeable"):
        hgsse.scan(ds, topo, strata=y, fwer="permutation", n_perm=10, device="cpu")
    with pytest.raises(ValueError, match="fwer must be"):
        hgsse.scan(ds, topo, contrast=y, fwer="bh", device="cpu")
    with pytest.raises(ValueError, match="need fwer"):
        hgsse.scan(ds, topo, contrast=y, n_perm=10, device="cpu")
    with pytest.raises(ValueError, match="n_perm"):
        hgsse.scan(ds, topo, contrast=y, fwer="permutation", n_perm=0, device="cpu")
    with pytest.raises(ValueError, match="wy_depth"):
        hgsse.scan(ds, topo, contrast=y, fwer="permutation", n_perm=5, wy_depth=0,
                   device="cpu")
    with pytest.raises(ValueError, match="perm_seed"):
        hgsse.scan(ds, topo, contrast=y, fwer="permutation", n_perm=5, perm_seed=-1,
                   device="cpu")
    with pytest.raises(ValueError, match="tarone='full' is not available"):
        hgsse.scan(ds, topo, contrast=y, fwer="permutation", n_perm=5, tarone="full",
                   device="cpu")


def test_result_fields_and_convention(small):
    ds, y, topo = small
    B, depth = 39, 20
    r = _scan(ds, topo, y, fwer="permutation", n_perm=B, perm_seed=3, wy_depth=depth)
    w = r.wy
    assert w.n_perm == B and w.seed == 3 and w.depth == depth
    assert w.statistic == "exact_minP" and not w.within_strata
    assert w.min_log10_p.shape == (B,) and np.all(w.min_log10_p <= 0)
    lp = r.hits.log10_p_wy
    assert lp.shape == (len(r.hits),)
    assert np.all(np.isnan(lp[depth:])) and np.all(np.isfinite(lp[:depth]))
    # never 0: the smallest possible adjusted p is 1 / (B + 1)
    assert np.all(lp[:depth] >= math.log10(1 / (B + 1)) - 1e-12)
    assert np.all(lp[:depth] <= 0)
    # brute force (1 + #{m_b <= p}) / (B + 1) on the observed exact p
    st = np.asarray(r.hits.log10_p_exact)[:depth]
    np.testing.assert_array_equal(w.log10_p_stat[:depth], st)
    bf = [math.log10((1 + np.sum(w.min_log10_p <= s)) / (B + 1)) for s in st]
    np.testing.assert_allclose(lp[:depth], bf, rtol=0, atol=1e-12)
    # Bonferroni / BH columns are still there, meta records the run
    for c in ("log10_p_bonf", "log10_p_exact_testable_bonf", "log10_q_bh"):
        assert c in r.hits.data
    m = r.hits.meta["wy"]
    assert m["n_perm"] == B and m["seed"] == 3 and len(m["min_log10_p"]) == B
    r.hits.to_arrow()   # JSON-safe metadata


def test_threshold_consistent_with_adjusted_p():
    rng = np.random.default_rng(0)
    for B in (19, 99, 200, 999):
        mins = -np.abs(rng.normal(3, 1, B)).round(2)       # ties on purpose
        w = P.WYResult(n_perm=B, seed=0, depth=1, statistic="x", within_strata=False,
                       min_log10_p=mins, minimiser_rank=np.zeros(B, int),
                       exhausted=np.zeros(B, bool), log10_p_stat=np.zeros(0),
                       log10_p_wy=np.zeros(0), n_tests_bonf=100, n_groups=2,
                       certified_depth=False, device="cpu", device_reason=None, seconds=0,
                       seconds_per_perm_median=0, est_seconds_upfront=0)
        x = np.concatenate([mins, mins - 1e-9, mins + 1e-9, rng.uniform(-8, 0, 200)])
        adj = w.adjust(x)
        assert np.all(adj >= math.log10(1 / (B + 1)) - 1e-12)
        for a in (0.01, 0.05, 0.1, 0.5):
            t = w.threshold(a)
            np.testing.assert_array_equal(x <= t, adj <= math.log10(a) + 1e-12)
        # B = 19: alpha = 0.05 allows exactly #{m <= p} = 0, alpha < 1/(B+1) nothing
        assert w.threshold(0.5 / (B + 1)) == -math.inf
        assert w.threshold(1.0) == math.inf


def test_wy_threshold_method_and_monotone(small):
    ds, y, topo = small
    r = _scan(ds, topo, y, fwer="permutation", n_perm=49, wy_depth=10)
    assert r.wy_threshold(0.05) <= r.wy_threshold(0.2)
    assert r.wy_threshold(0.05) == r.wy.threshold(0.05)
    t = r.wy_threshold(0.1)
    lp = r.hits.log10_p_wy[:10]
    st = r.wy.log10_p_stat[:10]
    np.testing.assert_array_equal(st <= t, lp <= math.log10(0.1) + 1e-12)


def test_asymptotic_two_groups_certified(small):
    ds, y, topo = small
    r = _scan(ds, topo, y, fwer="permutation", n_perm=20, wy_depth=1, exact_p=False)
    assert r.wy.statistic == "asymptotic_minP" and r.wy.certified_depth
    assert np.all(r.wy.minimiser_rank == 0)
    # with depth 1 the family minimum is the top hit's asymptotic p
    np.testing.assert_array_equal(r.wy.log10_p_stat[:1], r.hits.log10_p[:1])
    # same minima at a larger depth (monotone in the score)
    r2 = _scan(ds, topo, y, fwer="permutation", n_perm=20, wy_depth=15, exact_p=False)
    np.testing.assert_array_equal(r.wy.min_log10_p, r2.wy.min_log10_p)


def test_exhausted_buffer():
    X, y = _null(5, M=200, L=6)
    ds = _ds(X)
    topo = Topology.window(2, 5)
    r = _scan(ds, topo, y, fwer="permutation", n_perm=10, wy_depth=100)
    assert np.all(r.wy.exhausted) and not r.wy.boundary["flagged"]


def test_boundary_check_unit():
    minima = np.array([-6.0, -5.0, -1.0, -1.0, -0.5] * 4)
    ranks = np.array([9, 0, 9, 1, 0] * 4)
    ex = np.zeros(20, bool)
    b = P._boundary_check(minima, ranks, ex, 10, certified=False)
    assert b["zone_start"] == 8 and b["n_near"] == 8 and b["n_near_low"] == 4
    assert b["flagged"]
    assert not P._boundary_check(minima, ranks, ex, 10, certified=True)["flagged"]
    assert not P._boundary_check(minima, ranks, np.ones(20, bool), 10, False)["flagged"]


def test_depth_warning_emitted_when_flagged(small, monkeypatch):
    ds, y, topo = small
    monkeypatch.setattr(P, "BOUNDARY_SHARE", 1.0)     # every rank is "near the boundary"
    with pytest.warns(P.WYDepthWarning):
        hgsse.scan(ds, topo, contrast=y, fwer="permutation", n_perm=10, wy_depth=3,
                   device="cpu", n_threads=1)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------
def test_permutations_depend_only_on_seed():
    a = [p.copy() for p in P.permutation_indices(50, 5, 7)]
    b = [p.copy() for p in P.permutation_indices(50, 5, 7)]
    c = [p.copy() for p in P.permutation_indices(50, 5, 8)]
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)
    assert any(not np.array_equal(u, v) for u, v in zip(a, c))
    # permutation b does not depend on how many are drawn
    d = [p.copy() for p in P.permutation_indices(50, 3, 7)]
    for u, v in zip(a[:3], d):
        np.testing.assert_array_equal(u, v)


def test_same_seed_identical_across_threads(small):
    ds, y, topo = small
    r1 = _scan(ds, topo, y, fwer="permutation", n_perm=25, perm_seed=11, wy_depth=20,
               n_threads=1)
    r3 = _scan(ds, topo, y, fwer="permutation", n_perm=25, perm_seed=11, wy_depth=20,
               n_threads=3)
    np.testing.assert_array_equal(r1.wy.min_log10_p, r3.wy.min_log10_p)
    np.testing.assert_array_equal(r1.wy.minimiser_rank, r3.wy.minimiser_rank)
    np.testing.assert_array_equal(r1.hits.log10_p_wy, r3.hits.log10_p_wy)
    r4 = _scan(ds, topo, y, fwer="permutation", n_perm=25, perm_seed=12, wy_depth=20)
    assert not np.array_equal(r1.wy.min_log10_p, r4.wy.min_log10_p)


@pytest.mark.gpu
def test_cpu_gpu_identical(small):
    ds, y, topo = small
    rc = _scan(ds, topo, y, fwer="permutation", n_perm=20, perm_seed=2, wy_depth=20)
    rg = _scan(ds, topo, y, fwer="permutation", n_perm=20, perm_seed=2, wy_depth=20,
               device="cuda")
    assert rg.wy.device == "cuda"
    np.testing.assert_array_equal(rc.wy.min_log10_p, rg.wy.min_log10_p)
    np.testing.assert_array_equal(rc.hits.log10_p_wy, rg.hits.log10_p_wy)


# ---------------------------------------------------------------------------
# Strata
# ---------------------------------------------------------------------------
def test_within_strata_permutation_preserves_strata():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 4, 300)
    y = (rng.random(300) < np.array([0.2, 0.5, 0.7, 0.9])[s]).astype(int)
    for idx in P.permutation_indices(300, 20, 1, s):
        np.testing.assert_array_equal(s[idx], s)
        yp = y[idx]
        for h in range(4):
            assert yp[s == h].sum() == y[s == h].sum()


def test_scan_with_strata_confounded():
    rng = np.random.default_rng(4)
    M, L = 400, 10
    pop = np.repeat([0, 1], M // 2)
    f = rng.uniform(0.15, 0.5, L)
    X = np.empty((M, L), np.uint8)
    for p in (0, 1):
        X[pop == p] = rng.random((M // 2, L)) < np.clip(f + rng.normal(0, 0.1, L), 0.05, 0.9)
    y = (rng.random(M) < np.where(pop == 0, 0.75, 0.25)).astype(int)
    ds = _ds(X)
    topo = Topology.window(2, L - 1)
    r = _scan(ds, topo, y, strata=pop, fwer="permutation", n_perm=20, wy_depth=10)
    assert r.wy.within_strata
    assert r.hits.meta["wy"]["method"].endswith("within strata")
    r0 = _scan(ds, topo, y, strata=pop, top_k=60)
    for c in r0.hits.data:
        np.testing.assert_array_equal(np.asarray(r0.hits.data[c]), np.asarray(r.hits.data[c]))


def test_three_groups_runs():
    X, _ = _null(9, M=450, L=8)
    y = np.repeat(["a", "b", "c"], 150)
    ds = _ds(X)
    r = _scan(ds, Topology.window(2, 7), y, fwer="permutation", n_perm=10, wy_depth=10)
    assert r.wy.n_groups == 3 and np.all(np.isfinite(r.wy.min_log10_p))


# ---------------------------------------------------------------------------
# Default outputs unchanged
# ---------------------------------------------------------------------------
def test_other_outputs_unchanged(small):
    ds, y, topo = small
    r0 = _scan(ds, topo, y)
    r1 = _scan(ds, topo, y, fwer="permutation", n_perm=5)
    np.testing.assert_array_equal(r0.hits.rank, r1.hits.rank)
    assert set(r1.hits.data) - set(r0.hits.data) == {"log10_p_wy"}
    for c in r0.hits.data:
        np.testing.assert_array_equal(np.asarray(r0.hits.data[c]), np.asarray(r1.hits.data[c]))
    assert r0.n_evaluated == r1.n_evaluated and r0.n_testable == r1.n_testable


# ---------------------------------------------------------------------------
# Small FWER check and a planted signal
# ---------------------------------------------------------------------------
def test_fwer_small_null():
    """60 linked null datasets, 49 permutations each: rejections at alpha = 0.05 within the
    one-sided 99.9 % binomial limit for a 5 % rate (the full gate: validation/wy_contrast.py)."""
    n, rej = 60, 0
    for s in range(n):
        X, y = _null(1000 + s, M=300, L=10)
        ds = _ds(X)
        r = _scan(ds, Topology.window(2, 9), y, fwer="permutation", n_perm=49, wy_depth=10,
                  n_threads=1, top_k=10)
        rej += bool(np.nanmin(r.hits.log10_p_wy) <= math.log10(0.05) + 1e-12)
    assert rej <= stats.binom.ppf(0.999, n, 0.05)


def test_planted_signal_detected():
    rng = np.random.default_rng(21)
    M, L = 600, 10
    X, _ = _chain(M, rng.uniform(0.25, 0.5, L), np.full(L - 1, 0.5), rng)
    y = rng.permutation(np.repeat([0, 1], M // 2))
    g1 = np.flatnonzero(y == 1)
    X[g1], _ = plant_loglinear(X[g1].copy(), [2, 7], 0.6, rng)
    ds = _ds(X)
    r = _scan(ds, Topology.window(2, L - 1), y, fwer="permutation", n_perm=99, wy_depth=10)
    top = r.hits.loci[0]
    assert sorted(int(v) for v in top) == [2, 7]
    assert r.hits.log10_p_wy[0] == pytest.approx(math.log10(1 / 100))
