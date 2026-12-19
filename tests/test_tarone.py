"""M12: opt-in full Tarone testability (``scan(..., tarone="full")``).

The scan bins a lower bound on every testable candidate's smallest attainable exact p
(p_min) and solves the full-Tarone denominator; ``hgsse.reference.brute_force_tarone``
computes p_min of every candidate from the exact-p functions themselves (extreme tables).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import hgsse
from hgsse import reference as ref
from hgsse import synth
from hgsse._native import core
from hgsse.scan import scan_bits


WIN = {2: 12, 3: 8, 4: 7, 5: 7, 6: 7}


def _ds(X, min_maf=0.0):
    return hgsse.Dataset.from_numpy(np.ascontiguousarray(X, dtype=np.uint8), alphabet="binary",
                                    min_maf=min_maf)


def _design(kind, M, L, seed):
    if kind == "rare":
        X, _ = synth.binary_ld(M, L, maf=(0.02, 0.1), rho=0.5, seed=seed)
    elif kind == "wide":
        X, _ = synth.binary_ld(M, L, maf=(0.05, 0.5), rho=0.5, seed=seed)
    else:
        X, _ = synth.binary_ld(M, L, maf=(0.2, 0.5), rho=0.3, seed=seed)
    return X


# ---------------------------------------------------------------------------
# p_min of one table
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6])
def test_log10_p_min_matches_reference(k):
    rng = np.random.default_rng(k)
    for _ in range(40):
        t = rng.integers(0, 6 if k >= 4 else 40, size=1 << k).astype(np.int64)
        got = float(core().tarone_log10_p_min(t[None, :])[0])
        want = ref.tarone_log10_p_min(t)
        assert got == pytest.approx(want, abs=1e-9)
        # p_min is the smallest p any table with these margins can have
        s = ref.sign_vector(k)
        ulo, uhi = -int(t[s < 0].min()), int(t[s > 0].min())
        ps = [ref.exact_log10_p(t - u * s) for u in range(ulo, uhi + 1)]
        assert got <= min(ps) + 1e-9
        assert got == pytest.approx(min(ps), abs=1e-9)


def test_log10_p_min_equals_engine_extreme_table():
    rng = np.random.default_rng(5)
    for k in (2, 3, 4):
        s = ref.sign_vector(k)
        for _ in range(30):
            t = rng.integers(0, 30, size=1 << k).astype(np.int64)
            a = t - (-int(t[s < 0].min())) * s
            b = t - int(t[s > 0].min()) * s
            want = min(core().exact_log10_p(a), core().exact_log10_p(b))
            assert float(core().tarone_log10_p_min(t[None, :])[0]) == want  # bit-identical


@pytest.mark.parametrize("k", [2, 3, 4])
def test_log10_p_min_stratified_matches_reference(k):
    rng = np.random.default_rng(10 + k)
    for _ in range(25):
        S = int(rng.integers(2, 5))
        t = rng.integers(0, 8, size=(S, 1 << k)).astype(np.int64)
        got = float(core().tarone_log10_p_min(t[None], 5)[0])
        want = ref.tarone_log10_p_min_stratified(t, 5)
        assert got <= want + 1e-9           # a lower bound always ...
        assert got == pytest.approx(want, abs=1e-8)   # ... and exact without interior ties


def test_bin_and_solve_match_reference():
    rng = np.random.default_rng(3)
    v = -rng.exponential(3.0, size=5000)
    v[:50] = -np.inf
    h = np.zeros(core().TARONE_NBINS, np.int64)
    for x in v:
        b = core().tarone_bin(float(x))
        assert b == ref.tarone_bin(float(x))
        h[b] += 1
    assert np.array_equal(h, ref.tarone_histogram(v))
    for a in (0.01, 0.05, 0.2, 0.5):
        j, fam = core().tarone_solve(h, a)
        assert (j, fam) == ref.tarone_solve_hist(h, a)
        je, me = ref.tarone_solve_exact(v, a)
        assert j >= je                       # binning only over-counts
        assert fam <= j and me <= je
        assert math.log10(j / je) <= 0.011   # at most one bin of 0.01 decade


# ---------------------------------------------------------------------------
# T1: scan count = brute force (binned) and >= the exact count
# ---------------------------------------------------------------------------
CASES = [(k, kind) for k in (2, 3, 4, 5, 6) for kind in ("rare", "wide", "dense")]


@pytest.mark.parametrize("k,kind", CASES)
def test_scan_count_matches_brute_force(k, kind):
    M = {"rare": 300, "wide": 150, "dense": 400}[kind]
    L = 30 if k <= 4 else 20
    X = _design(kind, M, L, seed=100 * k + len(kind))
    ds = _ds(X)
    topo = hgsse.Topology.window(k, WIN[k])
    res = hgsse.scan(ds, topo, top_k=5, tarone="full", device="cpu", n_threads=2,
                     annotate=False)
    bf = ref.brute_force_tarone(X, ref.window(k, WIN[k]), alpha=0.05)
    t = res.extra["tarone"]
    assert t["n_counted"] == res.n_testable == bf["n_testable"]
    assert t["n_bound"] == 0
    assert (res.n_testable_tarone, t["n_tarone_family"]) == bf["binned"]
    assert res.n_testable_tarone >= bf["exact"][0]
    assert res.n_testable_tarone <= max(res.n_testable, 1)
    # cumulative engine counts dominate the reference's at every bin (lower bounds)
    ce, cr = np.cumsum(t["histogram"]), np.cumsum(bf["hist"])
    assert np.all(ce >= cr)
    for a in (0.05, 0.1, 0.3):
        got = res.tarone_count(a)
        assert (got["n_testable_tarone"], got["n_tarone_family"]) == ref.tarone_solve_hist(
            bf["hist"], a)


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_scan_count_matches_brute_force_strata(k):
    M = 360
    X, tr = synth.binary_mixture(M, 24, K=3, fst=0.05, maf=(0.05, 0.5), rho=0.3, seed=7 + k)
    lab = tr.extra["labels"]
    ds = _ds(X)
    topo = hgsse.Topology.window(k, WIN[k])
    res = hgsse.scan(ds, topo, top_k=5, tarone="full", device="cpu", strata=lab,
                     min_stratum_size=20, n_threads=3, annotate=False)
    bf = ref.brute_force_tarone(X, ref.window(k, WIN[k]), alpha=0.05, labels=lab,
                                min_stratum_size=20)
    t = res.extra["tarone"]
    assert t["n_counted"] == res.n_testable == bf["n_testable"]
    assert res.n_testable_tarone == bf["binned"][0]
    assert res.n_testable_tarone >= bf["exact"][0]
    assert np.all(np.cumsum(t["histogram"]) >= np.cumsum(bf["hist"]))


def test_simple_path_threads_and_bound_skip_identical():
    X = _design("wide", 200, 40, seed=3)
    ds = _ds(X)
    for k in (3, 4):
        topo = hgsse.Topology.window(k, WIN[k])
        out = []
        for path, nt, skip in (("fast", 1, True), ("fast", 4, True), ("simple", 2, True),
                               ("fast", 3, False)):
            r = scan_bits(ds.bits, 1, ds.col_valid, topo, top_k=7, path=path, n_threads=nt,
                          g2_bound_skip=skip, device="cpu", tarone="full")
            out.append(r)
        for r in out[1:]:
            assert np.array_equal(r.extra["tarone"]["histogram"], out[0].extra["tarone"]["histogram"])
            assert r.n_testable_tarone == out[0].n_testable_tarone
            assert np.array_equal(r.hits.rank, out[0].hits.rank)


def test_strata_paths_and_threads_identical():
    X, tr = synth.binary_mixture(300, 30, K=4, fst=0.05, maf=(0.05, 0.5), rho=0.3, seed=2)
    ds = _ds(X)
    topo = hgsse.Topology.window(3, 8)
    hs = []
    for path, nt in (("fast", 1), ("fast", 4), ("simple", 2)):
        r = hgsse.scan(ds, topo, top_k=5, strata=tr.extra["labels"], tarone="full",
                       device="cpu", path=path, n_threads=nt, annotate=False)
        hs.append(r.extra["tarone"]["histogram"])
    assert all(np.array_equal(h, hs[0]) for h in hs)


def test_default_mode_unchanged():
    X = _design("rare", 300, 40, seed=11)
    ds = _ds(X)
    topo = hgsse.Topology.window(4, 7)
    a = hgsse.scan(ds, topo, top_k=20, device="cpu", n_threads=2)
    b = hgsse.scan(ds, topo, top_k=20, device="cpu", n_threads=2, tarone="full")
    assert "tarone" not in a.extra and a.n_testable_tarone is None
    assert "log10_p_min" not in a.hits.data
    assert "log10_p_exact_tarone_bonf" not in a.hits.data
    assert np.array_equal(a.hits.rank, b.hits.rank)
    assert np.array_equal(a.hits.score, b.hits.score)
    assert a.n_testable == b.n_testable and a.n_evaluated == b.n_evaluated
    for key in a.hits.data:
        va, vb = np.asarray(a.hits.data[key]), np.asarray(b.hits.data[key])
        if va.dtype.kind == "f":
            assert np.array_equal(va, vb, equal_nan=True), key
        else:
            assert np.array_equal(va, vb), key


def test_annotation_columns():
    X = _design("rare", 300, 40, seed=12)
    ds = _ds(X)
    topo = hgsse.Topology.window(3, 8)
    r = hgsse.scan(ds, topo, top_k=30, device="cpu", tarone="full", tarone_alpha=0.1)
    h = r.hits
    j = r.n_testable_tarone
    assert r.extra["tarone"]["alpha"] == 0.1
    assert 1 <= j <= r.n_testable
    lpm = np.asarray(h.log10_p_min)
    want = [ref.tarone_log10_p_min(t) for t in np.asarray(h.table)]
    assert np.allclose(lpm, want, atol=1e-9)
    lpe = np.asarray(h.log10_p_exact)
    assert np.all(lpm <= lpe + 1e-9)                   # p >= p_min
    assert np.allclose(h.log10_p_exact_tarone_bonf, np.minimum(0, lpe + math.log10(j)))
    mt = h.meta["multiple_testing"]
    assert mt["n_testable_tarone"] == j and mt["tarone_alpha"] == 0.1
    hist = np.zeros(h.meta["tarone"]["histogram_size"], np.int64)
    hist[h.meta["tarone"]["histogram_bins"]] = h.meta["tarone"]["histogram_counts"]
    assert hgsse.scan.tarone_solve(hist, 0.1)[0] == j
    assert r.hits.meta["scan_args"]["tarone"] == "full"


def test_annotation_columns_strata():
    X, tr = synth.binary_mixture(400, 30, K=4, fst=0.05, maf=(0.05, 0.5), rho=0.3, seed=21)
    ds = _ds(X)
    r = hgsse.scan(ds, hgsse.Topology.window(3, 6), top_k=15, device="cpu",
                   strata=tr.extra["labels"], tarone="full", strata_tables=True)
    h = r.hits
    for i in range(len(h)):
        want = ref.tarone_log10_p_min_stratified(np.asarray(h.strata_table[i]), 20)
        assert h.log10_p_min[i] == pytest.approx(want, abs=1e-8)
        assert h.log10_p_min[i] <= h.log10_p_exact[i] + 1e-8


def test_complete_case_counts():
    rng = np.random.default_rng(4)
    X, _ = synth.binary_ld(250, 24, maf=(0.05, 0.5), rho=0.4, seed=4)
    Xm = X.astype(np.int8)
    Xm[rng.random(Xm.shape) < 0.05] = -1
    ds = hgsse.Dataset.from_numpy(Xm, alphabet="binary", missing="complete_case", min_maf=0.0)
    topo = hgsse.Topology.window(3, 6)
    a = hgsse.scan(ds, topo, top_k=5, tarone="full", n_threads=1, annotate=False)
    b = hgsse.scan(ds, topo, top_k=5, tarone="full", n_threads=3, path="simple",
                   annotate=False)
    assert np.array_equal(a.extra["tarone"]["histogram"], b.extra["tarone"]["histogram"])
    assert a.extra["tarone"]["n_counted"] == a.n_testable
    assert 1 <= a.n_testable_tarone <= a.n_testable


def test_errors_and_devices():
    X = _design("wide", 120, 20, seed=1)
    ds = _ds(X)
    topo = hgsse.Topology.window(3, 6)
    with pytest.raises(ValueError, match="tarone must be"):
        hgsse.scan(ds, topo, tarone="yes", device="cpu")
    with pytest.raises(ValueError, match="tarone_alpha"):
        hgsse.scan(ds, topo, tarone="full", tarone_alpha=1.5, device="cpu")
    with pytest.raises(ValueError, match="metric"):
        hgsse.scan(ds, topo, tarone="full", metric="parity", device="cpu")
    groups = np.repeat([0, 1], 60)
    with pytest.raises(ValueError, match="contrast"):
        hgsse.scan(ds, topo, tarone="full", contrast=groups, device="cpu")
    with pytest.raises(NotImplementedError, match="CPU-only"):
        scan_bits(ds.bits, 1, ds.col_valid, topo, tarone="full", device="cuda")
    caps = hgsse.scan.device_capabilities()
    assert caps["tarone='full'"]["cuda"] is False
    r = hgsse.scan(ds, topo, tarone="full", device="auto", annotate=False)
    assert r.device == "cpu"
    with pytest.raises(ValueError):
        hgsse.scan(ds, topo, device="cpu", annotate=False).tarone_count(0.05)


def test_shift_direction_on_sparse_design():
    """Full Tarone loosens the exact-Bonferroni threshold where tables are sparse."""
    X = _design("rare", 1000, 120, seed=31)
    ds = _ds(X, 0.01)
    r = hgsse.scan(ds, hgsse.Topology.window(4, 10), top_k=5, tarone="full",
                   device="cpu", n_threads=4, annotate=False)
    assert r.n_testable_tarone < r.n_testable / 10      # > 1 decade here


# ---------------------------------------------------------------------------
# Q2: top_k buffer warning
# ---------------------------------------------------------------------------
def test_topk_buffer_warning():
    X, _ = synth.binary_iid(600, 40, maf=(0.3, 0.5), seed=5)
    rng = np.random.default_rng(0)
    for i in range(0, 36, 4):    # strong planted 3-way interactions
        X, _ = synth.plant_xor(X, (i, i + 1, i + 2), 0.6, rng, on_infeasible="clip")
    ds = _ds(X)
    topo = hgsse.Topology.window(3, 4)
    with pytest.warns(hgsse.hits.TopKBufferWarning, match="raise top_k|Raise top_k"):
        r = hgsse.scan(ds, topo, top_k=3, device="cpu")
    assert r.truncated
    with warnings.catch_warnings():
        warnings.simplefilter("error", hgsse.hits.TopKBufferWarning)
        hgsse.scan(ds, topo, top_k=100000, device="cpu")   # not truncated: no warning


# ---------------------------------------------------------------------------
# planning estimate (tuner)
# ---------------------------------------------------------------------------
def test_testable_fraction_tarone_estimate():
    X = _design("rare", 600, 80, seed=8)
    ds = _ds(X, 0.01)
    topo = hgsse.Topology.window(4, 8)
    est = hgsse.tuner.testable_fraction(ds, topo, n_samples=100000)   # enumerated
    r = hgsse.scan(ds, topo, top_k=5, tarone="full", device="cpu", annotate=False)
    assert est.exact
    assert est.tarone_alpha == 0.05
    # enumerated: exact p_min of every candidate -> the unbinned exact solve
    assert est.n_testable_tarone <= r.n_testable_tarone
    # binning counts p_min up to 0.01 decade above alpha / j: bounded by the exact solve at
    # alpha * 10^0.0101
    hi = hgsse.tuner.testable_fraction(ds, topo, n_samples=100000,
                                       tarone_alpha=0.05 * 10 ** 0.0101)
    assert r.n_testable_tarone <= hi.n_testable_tarone
    assert est.tarone_shift == pytest.approx(math.log10(est.n_testable / est.n_testable_tarone))
    est2 = hgsse.tuner.testable_fraction(ds, topo, n_samples=500, seed=1)
    assert not est2.exact and est2.n_testable_tarone > 0
    assert 0 <= est2.tarone_fraction <= 1
