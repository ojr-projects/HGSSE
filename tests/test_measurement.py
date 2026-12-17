"""M7.1 measurement fixes (docs/IMPLEMENTATION_PLAN.md §16.3).

* histogram layout with tail bins (oracle / CPU / GPU bin functions agree);
* GPU g2 histogram on adversarial tables (near-degenerate, one-sided zeros, tiny cells,
  huge M) matches the CPU's bins within the documented tolerance, global and stratified;
* censored (lower-bound) lambdas: lambda_gc / lambda_q95 / LocalNull / per-hit flags;
* n_unidentifiable in every g2 scan (bound skipping, GPU screening, sample strata) and the
  testable Bonferroni column;
* retention: max_log10_p_bonf and ScanResult.truncated on both devices.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

import hgsse
from hgsse import calibrate as cal
from hgsse import reference as R
from hgsse import synth as S
from hgsse._native import core
from hgsse.scan import HIST_EDGES, min_score_for_bonferroni, scan_bits
from hgsse.scan_cuda import cuda_usable
from hgsse.topology import Topology

needs_gpu = pytest.mark.skipif(not cuda_usable(), reason="no CUDA device")


# ---------------------------------------------------------------------------
# Histogram layout
# ---------------------------------------------------------------------------
def _edge_values():
    E = R.hist_edges()
    return np.concatenate([E, np.nextafter(E, -np.inf), np.nextafter(E, np.inf),
                           [0.0, -0.0, 1e300, -1e300, np.inf, -np.inf, 11.999999999999998,
                            -12.000000000000002, 65535.99999999999, -65535.99999999999]])


def test_hist_layout_constants():
    C = core()
    assert C.HIST_NBINS == R.HIST_NBINS == 582
    assert C.HIST_NBINS_TAIL == R.HIST_NBINS_TAIL == 50
    assert C.HIST_NBINS_INNER == R.HIST_NBINS_INNER == 480
    np.testing.assert_array_equal(HIST_EDGES, R.hist_edges())
    t = np.asarray(R.HIST_TAIL_EDGES)
    assert t[0] == 12.0 and t[-1] == 65536.0 and len(t) == 51
    r = t[1:] / t[:-1]
    assert r.min() >= 1.14 and r.max() <= 1.25          # 14-25 % wide in |z|
    np.testing.assert_array_equal(cal.ABS_Z_LO[240:], t)          # last: the overflow bin
    np.testing.assert_array_equal(cal.ABS_Z_HI[240:-1], t[1:])
    assert cal.ABS_Z_HI[-1] == np.inf and len(cal.ABS_Z_LO) == 291


def test_hist_bin_cpu_matches_oracle_and_edges():
    C = core()
    rng = np.random.default_rng(0)
    vals = np.concatenate([_edge_values(), rng.uniform(-30, 30, 20000),
                           np.exp(rng.uniform(0, 13, 20000)) * rng.choice([-1, 1], 20000)])
    E = R.hist_edges()
    for v in vals:
        b = R.hist_bin(v)
        assert C.hist_bin(float(v)) == b, v
        if math.isfinite(v) and (v >= 12.0 or v < -12.0):   # tails: exactly the edge intervals
            ref = np.searchsorted(E, v, side="left" if v < 0 else "right")
            assert b == ref, v
    # bins ascend with v
    s = np.sort(vals[np.isfinite(vals)])
    assert np.all(np.diff([R.hist_bin(v) for v in s]) >= 0)


@needs_gpu
def test_hist_bin_gpu_parity_values_in_tails():
    """parity / coinfo histograms are exact on the GPU; values stay < 12 there, so the tail
    code is exercised through g2 below; here: the whole layout via a k=2 parity scan."""
    from hgsse.scan_cuda import scan_bits_cuda
    X = (np.random.default_rng(1).random((300, 40)) < 0.4).astype(np.uint8)
    bits = core().BitMatrix(X)
    topo = Topology.window(2, 5)
    for metric in ("parity", "coinfo"):
        a = scan_bits(bits, 1, None, topo, metric=metric, histogram=True, device="cpu")
        b = scan_bits_cuda(bits, 1, None, topo, metric=metric, histogram=True)
        np.testing.assert_array_equal(a.histogram, b.histogram)


# ---------------------------------------------------------------------------
# GPU g2 histogram on adversarial tables
# ---------------------------------------------------------------------------
def _signs(k):
    return np.array([1 if (k - bin(x).count("1")) % 2 == 0 else -1 for x in range(1 << k)])


def _adversarial_tables(k, M, n, rng):
    N = 1 << k
    s = _signs(k)
    out = []
    while len(out) < n:
        kind = len(out) % 5
        if kind == 0:     # near-degenerate: one zero cell, lopsided rest (repro_gpu_hist)
            w = rng.exponential(1.0, N) ** 3 + 1e-3
        elif kind == 1:   # one-sided zeros
            w = rng.exponential(1.0, N) + 0.05
        elif kind == 2:   # tiny cells
            w = rng.exponential(1.0, N)
        elif kind == 3:   # near the null
            w = 1.0 + 0.05 * rng.standard_normal(N) ** 2
        else:             # strong interaction, cells over orders of magnitude
            w = np.exp(rng.normal(0, 3, N))
        t = rng.multinomial(M, w / w.sum()).astype(np.int64)
        if kind == 0:
            t[rng.integers(N)] = 0
        elif kind == 1:
            idx = np.flatnonzero(s == rng.choice([-1, 1]))
            t[rng.choice(idx, size=rng.integers(1, len(idx)), replace=False)] = 0
        elif kind == 2:
            idx = rng.choice(N, size=rng.integers(1, N // 2 + 1), replace=False)
            t[idx] = rng.integers(0, 3, len(idx))
        t[np.argmax(t)] += M - t.sum()
        if t.min() >= 0:
            out.append(t)
    return out


def _tables_matrix(tables, k, rng):
    """Samples x (k * n_tables) 0/1 matrix: block b of k columns realises tables[b] (rows
    shuffled independently, so candidates spanning blocks are further random tables)."""
    cols = []
    for t in tables:
        cells = np.repeat(np.arange(1 << k), t)
        rng.shuffle(cells)
        cols += [((cells >> j) & 1).astype(np.uint8) for j in range(k)]
    return np.ascontiguousarray(np.stack(cols, axis=1))


def _near_edge(z, tol):
    E = HIST_EDGES
    i = np.clip(np.searchsorted(E, z), 1, len(E) - 1)
    d = np.minimum(np.abs(z - E[i - 1]), np.abs(z - E[i]))
    return d <= tol


def _ztol(z):
    # documented GPU tolerance ~1e-4 (measured |dz| - 1e-6|z| <= 3e-6 for M <= 5000, <= 3e-5 at M = 1e6)
    return 1e-4 + 1e-6 * np.abs(z)


def _gpu_vs_cpu_bins(bits, topo, k):
    from hgsse.scan_cuda import scan_bits_cuda
    a = scan_bits(bits, 1, None, topo, top_k=3, histogram=True, device="cpu")
    b = scan_bits_cuda(bits, 1, None, topo, top_k=3, histogram=True, debug_verify=True,
                       debug_screen_all=True, debug_rows=True)
    d = np.asarray(b.extra["debug_rows"]).reshape(-1, 7)
    assert d.shape[0] == a.n_evaluated == b.n_evaluated
    z_cpu = d[:, 2]
    G = d[:, 5].astype(np.float32)
    delta = d[:, 6].astype(np.float32)
    z_gpu = np.where(delta != 0, np.copysign(np.sqrt(np.maximum(G, np.float32(0))), delta),
                     np.float32(0)).astype(np.float64)
    bc = np.array([R.hist_bin(v) for v in z_cpu])
    bg = np.array([R.hist_bin(v) for v in z_gpu])
    near = _near_edge(z_cpu, _ztol(z_cpu))
    bad = (bc != bg) & ~(near & (np.abs(bc - bg) == 1))
    assert not bad.any(), (z_cpu[bad][:5], z_gpu[bad][:5])
    # the histograms agree up to those near-edge moves
    moved = np.abs(a.histogram - b.histogram).sum() // 2
    assert moved <= int(near.sum())
    assert b.histogram.sum() == a.histogram.sum()
    return a, b, z_cpu


@needs_gpu
def test_gpu_hist_repro_table():
    table = [537, 2, 2, 0, 73, 87, 139, 2]
    rows = np.array([[(x >> j) & 1 for j in range(3)] for x, n in enumerate(table)
                     for _ in range(n)], dtype=np.uint8)
    ds = hgsse.Dataset.from_numpy(rows, min_maf=0.0)
    topo = Topology.window(3, 2)
    z = core().g2(np.asarray(table, dtype=np.int64))[2]
    assert abs(z - 0.01341) < 1e-4
    for dev in ("cpu", "cuda"):
        r = hgsse.scan(ds, topo, top_k=1, histogram=True, device=dev)
        assert int(np.flatnonzero(r.histogram)[0]) == R.hist_bin(z) == R.HIST_NBINS_TAIL + 241


@needs_gpu
@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("M", [200, 5000])
def test_gpu_hist_adversarial(k, M):
    rng = np.random.default_rng(100 * k + M % 97)
    tables = _adversarial_tables(k, M, 120, rng)
    bits = core().BitMatrix(_tables_matrix(tables, k, rng))
    _gpu_vs_cpu_bins(bits, Topology.window(k, k - 1), k)


@needs_gpu
@pytest.mark.parametrize("k", [2, 4, 6])
def test_gpu_hist_adversarial_huge_M(k):
    rng = np.random.default_rng(7 + k)
    tables = _adversarial_tables(k, 1 << 19, 10, rng)
    bits = core().BitMatrix(_tables_matrix(tables, k, rng))
    _gpu_vs_cpu_bins(bits, Topology.window(k, k - 1), k)


@needs_gpu
def test_gpu_stratified_hist_adversarial():
    """Site-side stratified histogram: same strata totals, bins moved only near edges."""
    k = 4
    rng = np.random.default_rng(5)
    tables = _adversarial_tables(k, 3000, 80, rng)
    ds = hgsse.Dataset.from_numpy(_tables_matrix(tables, k, rng), min_maf=0.0)
    topo = Topology.window(k, 5)
    strata = cal.StrataSpec(region_size=40, span_edges=[3]).resolve(ds)
    a, b, z = _gpu_vs_cpu_bins(ds.bits, topo, k)
    near = int(_near_edge(z, _ztol(z)).sum())
    ra = scan_bits(ds.bits, 1, ds.col_valid, topo, top_k=3, histogram=True, strata=strata,
                   device="cpu")
    rb = scan_bits(ds.bits, 1, ds.col_valid, topo, top_k=3, histogram=True, strata=strata,
                   device="cuda")
    ha, hb = ra.extra["strat_histogram"], rb.extra["strat_histogram"]
    np.testing.assert_array_equal(ha.sum(axis=-1), hb.sum(axis=-1))
    np.testing.assert_array_equal(ra.extra["strat_unidentifiable"],
                                  rb.extra["strat_unidentifiable"])
    assert np.abs(ha - hb).sum() // 2 <= near


# ---------------------------------------------------------------------------
# Censored lambdas
# ---------------------------------------------------------------------------
def _hist_from_z(z):
    h = np.zeros(R.HIST_NBINS, dtype=np.int64)
    np.add.at(h, [R.hist_bin(v) for v in z], 1)
    return h


def test_lambda_tail_bins_and_censoring():
    rng = np.random.default_rng(2)
    # inflated far beyond |z| = 12: lambda ~ 2000 is estimated, not saturated
    z = rng.standard_normal(50_000) * math.sqrt(2000.0)
    h = _hist_from_z(z)
    lam, cens = cal.lambda_from_histogram(h, return_censored=True)
    assert not cens and abs(lam / (np.median(z ** 2) / cal.CHI2_1_MEDIAN) - 1) < 0.05
    lam95, c95 = cal.lambda_from_histogram(h, 0.95, return_censored=True)
    assert not c95 and abs(lam95 / 2000 - 1) < 0.1
    # quantile in the overflow bin: lower bound, flagged
    h2 = _hist_from_z(np.concatenate([np.full(600, 70000.0), np.full(400, 0.3)]))
    lam2, c2 = cal.lambda_from_histogram(h2, return_censored=True)
    assert c2 and lam2 == pytest.approx(65536.0 ** 2 / cal.CHI2_1_MEDIAN)
    lam3, c3 = cal.lambda_from_histogram(h2, 0.3, return_censored=True)
    assert not c3 and lam3 < 1
    # plain call keeps its old return type
    assert isinstance(float(cal.lambda_from_histogram(h)), float)
    assert np.isnan(cal.lambda_from_histogram(np.zeros(R.HIST_NBINS, dtype=np.int64)))


def test_local_null_censoring_and_unclamped():
    nreg, nm, ns = 3, 2, 1
    hist = np.zeros((nreg, nm, ns, R.HIST_NBINS), dtype=np.int64)
    rng = np.random.default_rng(3)
    for r in range(nreg):
        for m in range(nm):
            if (r, m) == (0, 0):     # saturated stratum: every z beyond the overflow edge
                hist[r, m, 0] = _hist_from_z(np.full(2000, -80000.0))
            elif (r, m) == (1, 1):   # deflated stratum
                hist[r, m, 0] = _hist_from_z(rng.standard_normal(2000) * 0.5)
            else:
                hist[r, m, 0] = _hist_from_z(rng.standard_normal(2000))
    ln = cal.LocalNull(hist, 10, [0.25], [], cal.StrataSpec(min_count=100),
                       np.array([0, 1, 0, 1], dtype=np.uint8))
    t = ln.stratum_table()
    i00 = 0
    i11 = 1 * nm * ns + 1
    assert t["lambda_censored"][i00] and t["lambda_q95_censored"][i00]
    assert t["lambda"][i00] == pytest.approx(65536.0 ** 2 / stats.chi2.ppf(0.95, 1))
    assert t["lambda"][i11] < 0.5 and t["lambda_used"][i11] == 1.0   # unclamped vs used
    assert not t["lambda_censored"][1:].any()
    asg = ln.assign(np.array([[0, 1], [12, 13]]), np.array([[0, 2], [1, 3]]))
    assert asg["censored"].tolist() == [True, False]
    d = ln.describe()
    # pooled: 1/6 of all z beyond the overflow edge, so the global 95th percentile is too
    assert d["n_censored_strata"] == 1 and d["lambda_global_censored"] is True


def test_scan_lambda_fields_saturated_data():
    """repro_saturation-style data: the old layout saturated lambda_gc at 316.5; now it is
    estimated from the tail bins, not censored, and close to median(g2) / 0.4549."""
    rng = np.random.default_rng(0)
    M, L = 4000, 12
    base = rng.integers(0, 2, M)
    X = np.array([base ^ (rng.random(M) < 0.05) for _ in range(L)]).T.astype(np.uint8)
    ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native")
    r = hgsse.scan(ds, Topology.window(2, L - 1), top_k=1000, local_null=True)
    assert r.lambda_gc_censored is False and r.lambda_q95_censored is False
    true = np.median(r.hits.g2) / cal.CHI2_1_MEDIAN
    assert r.lambda_gc > 316.6 and abs(r.lambda_gc / true - 1) < 0.1
    assert r.lambda_q95 > 37.5
    assert not r.hits.lambda_local_censored.any()
    meta = r.hits.meta
    for key in ("lambda_gc_censored", "lambda_q95", "lambda_q95_censored", "n_unidentifiable",
                "n_testable", "truncated"):
        assert key in meta
    assert meta["lambda_q95"] == pytest.approx(r.lambda_q95)
    # no histogram: None
    r2 = hgsse.scan(ds, Topology.window(2, 3), top_k=5)
    assert r2.lambda_q95 is None and r2.lambda_gc_censored is None


# ---------------------------------------------------------------------------
# n_unidentifiable everywhere, testable count
# ---------------------------------------------------------------------------
def _sparse_ld(M=150, L=40, seed=0):
    X, _ = S.binary_ld(M, L, maf=(0.03, 0.2), rho=0.8, seed=seed)
    return hgsse.Dataset.from_numpy(X)


@pytest.mark.parametrize("k", [3, 4, 5])
def test_n_unidentifiable_every_scan_matches_oracle(k):
    ds = _sparse_ld(seed=k)
    topo = Topology.window(k, 6)
    ref = R.brute_force_scan(ds.unpack(), R.window(k, 6), "g2", top_k=1,
                             col_valid=ds.col_valid)
    n_u = ref.extra["n_unidentifiable"]
    assert n_u > 0
    hi = float(np.max([h.score for h in ref.hits]))
    for kw in (dict(), dict(histogram=True), dict(g2_bound_skip=False), dict(path="simple"),
               dict(min_score=hi * 0.5), dict(top_k=1), dict(n_threads=3)):
        r = scan_bits(ds.bits, 1, ds.col_valid, topo, device="cpu", **kw)   # CPU options
        assert r.n_unidentifiable == n_u, kw
        assert r.n_testable == r.n_evaluated - n_u
    if cuda_usable():
        for kw in (dict(), dict(histogram=True), dict(min_score=hi * 0.5), dict(top_k=1)):
            r = scan_bits(ds.bits, 1, ds.col_valid, topo, device="cuda", **kw)
            assert r.n_unidentifiable == n_u, kw
    for metric in ("coinfo", "parity"):
        assert scan_bits(ds.bits, 1, ds.col_valid, topo, metric=metric).n_unidentifiable == 0


def test_n_unidentifiable_sample_strata_bound_skipping():
    X, bg = S.binary_mixture(160, 30, K=2, fst=0.3, seed=4)
    X = X & (np.random.default_rng(0).random(X.shape) < 0.3)      # sparse: many zero cells
    ds = hgsse.Dataset.from_numpy(X.astype(np.uint8), min_maf=0.0)
    labels = bg.extra["labels"] * 3 + np.random.default_rng(1).integers(0, 3, 160)
    topo = Topology.window(3, 5)
    for score in ("common", "sum"):
        ref = R.brute_force_scan_stratified(ds.unpack(), R.window(3, 5), labels, top_k=1,
                                            col_valid=ds.col_valid, min_stratum_size=10,
                                            score=score)
        n_u = ref.extra["n_unidentifiable"]
        assert n_u > 0
        for kw in (dict(top_k=1), dict(top_k=1, histogram=True), dict(top_k=50),
                   dict(min_score=1.0), dict(path="simple")):
            r = hgsse.scan(ds, topo, strata=labels, strata_score=score, min_stratum_size=10,
                           annotate=False, **kw)
            assert r.n_unidentifiable == n_u, (score, kw)
        assert r.extra["n_bound_skipped"] >= 0


def test_testable_bonferroni_column():
    ds = _sparse_ld(seed=9)
    r = hgsse.scan(ds, Topology.window(4, 6), top_k=10)
    assert r.n_unidentifiable > 0
    h = r.hits
    np.testing.assert_allclose(h.log10_p_exact_testable_bonf,
                               cal.bonferroni_log10(h.log10_p_exact, r.n_testable))
    assert np.all(h.log10_p_exact_testable_bonf <= h.log10_p_exact_bonf)
    assert h.meta["n_testable"] == r.n_testable
    assert h.meta["multiple_testing"]["n_testable"] == r.n_testable


# ---------------------------------------------------------------------------
# Retention: max_log10_p_bonf, truncated
# ---------------------------------------------------------------------------
def test_min_score_for_bonferroni_conversion():
    for t in (0.0, math.log10(0.05), -10.0, -400.0):
        for n in (1, 1000, 10 ** 9):
            ms = min_score_for_bonferroni(t, n)
            lp = cal.log10_p_chi2_1(ms) + math.log10(n)
            assert lp == pytest.approx(t, abs=1e-6)
            assert cal.log10_p_chi2_1(ms * (1 + 1e-9)) + math.log10(n) <= t
    assert min_score_for_bonferroni(-3.0, 100, strata_score="sum") == pytest.approx(5.0)
    with pytest.raises(ValueError, match="no"):
        min_score_for_bonferroni(-1.0, 10, metric="coinfo")
    with pytest.raises(ValueError):
        min_score_for_bonferroni(0.5, 10)


def test_scan_max_log10_p_bonf():
    X, _ = S.binary_ld(400, 60, maf=(0.2, 0.5), rho=0.6, seed=3)
    ds = hgsse.Dataset.from_numpy(X)
    topo = Topology.window(2, 6)                # pairwise LD: many Bonferroni-significant pairs
    t = math.log10(0.05)
    r = hgsse.scan(ds, topo, top_k=10 ** 6, max_log10_p_bonf=t)
    full = hgsse.scan(ds, topo, top_k=10 ** 6)
    n = topo.count(ds.L, ds.c)
    keep = full.hits.log10_p + math.log10(n) <= t
    assert len(r.hits) == int(keep.sum()) > 0
    np.testing.assert_array_equal(r.hits.rank, full.hits.rank[keep])
    assert r.truncated is False
    assert np.all(r.hits.log10_p_bonf <= t + 1e-9)
    assert r.hits.meta["scan_args"]["max_log10_p_bonf"] == t
    with pytest.raises(ValueError, match="either"):
        hgsse.scan(ds, topo, min_score=1.0, max_log10_p_bonf=t)
    with pytest.raises(ValueError, match="p-value"):
        hgsse.scan(ds, topo, metric="parity", max_log10_p_bonf=t)
    # sample strata, both score rules
    labels = np.arange(ds.M) % 2
    for score in ("common", "sum"):
        rs = hgsse.scan(ds, topo, top_k=10 ** 6, max_log10_p_bonf=t, strata=labels,
                        strata_score=score, min_stratum_size=10)
        fs = hgsse.scan(ds, topo, top_k=10 ** 6, strata=labels, strata_score=score,
                        min_stratum_size=10, annotate=False)
        thr = min_score_for_bonferroni(t, n, strata_score=score)
        assert len(rs.hits) == int((fs.hits.score >= thr).sum())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_truncated_flag(device):
    if device == "cuda" and not cuda_usable():
        pytest.skip("no CUDA device")
    X, _ = S.binary_ld(300, 50, maf=(0.2, 0.5), rho=0.5, seed=5)
    ds = hgsse.Dataset.from_numpy(X)
    topo = Topology.window(3, 5)
    n = topo.count(ds.L, ds.c)
    for top_k, exp in ((0, True), (7, True), (n - 1, True), (n, False), (n + 5, False)):
        r = hgsse.scan(ds, topo, top_k=top_k, device=device, annotate=False)
        assert r.truncated is exp, top_k
        assert len(r.hits) == min(top_k, n)
        d = core().scan_cpu(ds.bits, 1, ds.col_valid, topo.native, "g2", top_k, None, False,
                            0, "fast", True)
        np.testing.assert_array_equal(r.hits.rank, d["rank"])
        np.testing.assert_array_equal(r.hits.score, d["score"])
    # with min_score: truncated only if more than top_k candidates reach it
    full = hgsse.scan(ds, topo, top_k=n, annotate=False)
    ms = float(full.hits.score[19])
    n_ge = int((full.hits.score >= ms).sum())
    assert hgsse.scan(ds, topo, top_k=n_ge, min_score=ms, device=device,
                      annotate=False).truncated is False
    assert hgsse.scan(ds, topo, top_k=n_ge - 1, min_score=ms, device=device,
                      annotate=False).truncated is True


@needs_gpu
def test_gpu_large_pattern_small_L_identity():
    """Item slicing of wide segments (M7.1 launch sizing): identical results to the CPU."""
    from hgsse.scan_cuda import scan_bits_cuda
    X = (np.random.default_rng(4).random((300, 70)) < 0.4).astype(np.uint8)
    bits = core().BitMatrix(X)
    topo = Topology.window(5, 30)          # 23 751 pattern rows, few anchors
    a = scan_bits(bits, 1, None, topo, top_k=50, device="cpu")
    for kw in (dict(), dict(initial_batch=2000, capacity=64, target_launch_seconds=1e-5)):
        b = scan_bits_cuda(bits, 1, None, topo, top_k=50, debug_verify=True, **kw)
        np.testing.assert_array_equal(a.hits.rank, b.hits.rank)
        np.testing.assert_array_equal(a.hits.score, b.hits.score)
        assert a.n_evaluated == b.n_evaluated
        assert a.n_unidentifiable == b.n_unidentifiable
