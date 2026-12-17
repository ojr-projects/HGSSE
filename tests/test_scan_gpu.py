"""M2 / M3 gates: the CUDA scan returns exactly the CPU scan's hits (ranks, loci, columns,
scores) and counters, for k = 2..6, every metric, c = 1 and onehot c = 4 with invalid
columns, single-block and split topologies; the overflow path never changes results; the
float32 g2 screen never falls below the CPU's double score; histograms (exact for coinfo /
parity, approximate for g2).

Every GPU scan here runs with debug_verify=True unless stated otherwise: the host then also
checks, for every survivor, that the GPU's integer cell table equals the CPU's and that the
GPU screen value is >= (g2) or == (coinfo, parity) the CPU score.
"""

import time

import numpy as np
import pytest

import hgsse
from hgsse import synth as S
from hgsse._native import core
from hgsse.scan import scan_bits
from hgsse.topology import Topology

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")]

METRICS = ("g2", "coinfo", "parity")
# Small launches and a tiny survivor buffer: many threshold updates, overflows and splits.
SMALL = dict(initial_batch=1500, capacity=1, block_threads=32, target_launch_seconds=1e-5)


def gpu(bits, c, cv, topo, metric, **kw):
    from hgsse.scan_cuda import scan_bits_cuda
    kw.setdefault("debug_verify", True)
    return scan_bits_cuda(bits, c, cv, topo, metric=metric, **kw)


def cpu(bits, c, cv, topo, metric, **kw):
    return scan_bits(bits, c, cv, topo, metric=metric, device="cpu", **kw)


def assert_same(a, b):
    np.testing.assert_array_equal(a.hits.rank, b.hits.rank)
    np.testing.assert_array_equal(a.hits.loci, b.hits.loci)
    np.testing.assert_array_equal(a.hits.columns, b.hits.columns)
    np.testing.assert_array_equal(a.hits.score, b.hits.score)  # bit-identical doubles
    assert a.n_evaluated == b.n_evaluated
    assert a.n_skipped_invalid == b.n_skipped_invalid
    assert a.k == b.k and a.metric == b.metric


def binary(M, L, seed, maf=(0.05, 0.5)):
    rng = np.random.default_rng(seed)
    f = rng.uniform(*maf, L)
    return (rng.random((M, L)) < f[None, :]).astype(np.uint8)


def onehot_like(M, L, c, seed):
    """c channels per locus (random 0/1, varied density) and ~35% invalid columns."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(0.05, 0.5, L * c)
    X = (rng.random((M, L * c)) < f[None, :]).astype(np.uint8)
    cv = (rng.random(L * c) > 0.35).astype(np.uint8)
    return X, cv


def run_pair(X, c, cv, topo, metric, gpu_kw=None, **kw):
    bits = core().BitMatrix(np.ascontiguousarray(X))
    a = cpu(bits, c, cv, topo, metric, **kw)
    b = gpu(bits, c, cv, topo, metric, **kw, **(gpu_kw or {}))
    assert_same(a, b)
    return a, b


# ---------------------------------------------------------------------------
# M2 identity gate: single-block topologies
# ---------------------------------------------------------------------------
WINDOW_W = {2: 9, 3: 8, 4: 7, 5: 7, 6: 7}


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("metric", METRICS)
def test_identity_window_binary(k, metric):
    for seed, (M, L) in enumerate([(257, 70), (1000, 50), (64, 60)]):
        X = binary(M, L, seed=100 * k + seed)
        topo = Topology.window(k, WINDOW_W[k])
        run_pair(X, 1, None, topo, metric, top_k=25)                       # defaults
        run_pair(X, 1, None, topo, metric, gpu_kw=SMALL, top_k=25)         # many launches
        run_pair(X, 1, None, topo, metric, gpu_kw=SMALL, top_k=1)


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("metric", METRICS)
def test_identity_window_onehot_invalid(k, metric):
    X, cv = onehot_like(200, 18 if k >= 5 else 30, 4, seed=7 + k)
    topo = Topology.window(k, {2: 5, 3: 5, 4: 5, 5: 5, 6: 6}[k])
    _, b = run_pair(X, 4, cv, topo, metric, gpu_kw=SMALL, top_k=40)
    assert b.n_skipped_invalid > 0
    run_pair(X, 4, cv, topo, metric, top_k=7)


@pytest.mark.parametrize("metric", METRICS)
def test_identity_top_k_sizes_and_min_score(metric):
    X = binary(300, 80, seed=3)
    topo = Topology.window(3, 8)
    n = topo.count(80, 1)
    ms = {"g2": 2.0, "coinfo": 0.005, "parity": 0.12}[metric]
    for top_k in (0, 1, 13, 400, n, n + 50):
        run_pair(X, 1, None, topo, metric, gpu_kw=SMALL, top_k=top_k)
        run_pair(X, 1, None, topo, metric, gpu_kw=SMALL, top_k=top_k, min_score=ms)
    run_pair(X, 1, None, topo, metric, top_k=50, min_score=1e9)    # nothing qualifies
    run_pair(X, 1, None, topo, metric, top_k=50, min_score=-1.0)   # everything qualifies


@pytest.mark.parametrize("metric", METRICS)
def test_identity_ties(metric):
    # Repeated column blocks: many candidates share exactly the same table and score, so
    # the K-th boundary cuts through tie groups (resolved by ascending rank).
    base = binary(160, 9, seed=11, maf=(0.2, 0.5))
    X = np.tile(base, (1, 7))
    for k, top_k in ((2, 17), (3, 31), (4, 9), (5, 4)):
        run_pair(X, 1, None, Topology.window(k, 10), metric, gpu_kw=SMALL, top_k=top_k)
        run_pair(X, 1, None, Topology.window(k, 10), metric, top_k=top_k)
    # every candidate tied
    Z = np.zeros((64, 30), np.uint8)
    Z[:20] = 1
    run_pair(Z, 1, None, Topology.window(3, 5), metric, gpu_kw=SMALL, top_k=10)


@pytest.mark.parametrize("M", [1, 2, 5, 31, 32, 33, 63, 64, 65, 127, 129, 4097])
def test_identity_odd_sample_counts(M):
    X = binary(M, 24, seed=M)
    for metric in METRICS:
        run_pair(X, 1, None, Topology.window(3, 6), metric, gpu_kw=SMALL, top_k=11)


def test_identity_dilated_and_from_patterns():
    X = binary(300, 120, seed=5)
    for topo in (Topology.dilated(3, 3, 10, 50),
                 Topology.from_patterns([np.array([[1, 5, 9], [2, 3, 40], [7, 8, 30]])], [])):
        for metric in METRICS:
            run_pair(X, 1, None, topo, metric, gpu_kw=SMALL, top_k=20)


def test_overflow_path_does_not_change_results():
    X = binary(512, 150, seed=21)
    topo = Topology.window(4, 8)
    bits = core().BitMatrix(X)
    for metric in METRICS:
        a = cpu(bits, 1, None, topo, metric, top_k=60)
        # capacity is raised to one work unit (block_threads x R = 32 x 8): top_k = 60 still
        # fits, but every early launch overflows.
        b = gpu(bits, 1, None, topo, metric, top_k=60, capacity=1, block_threads=32,
                initial_batch=10 ** 9)
        assert_same(a, b)
        st = b.extra["cuda_stats"]
        assert st["n_overflows"] > 0 and st["n_overflow_rescored"] > 0
        # top_k far beyond the buffer: tau cannot rise from an overflow, launches are split
        a = cpu(bits, 1, None, topo, metric, top_k=2000)
        b = gpu(bits, 1, None, topo, metric, top_k=2000, capacity=1, block_threads=32,
                initial_batch=10 ** 9)
        assert_same(a, b)
        assert b.extra["cuda_stats"]["n_splits"] > 0


def test_scan_api_device_cuda_and_kernel_variants():
    X = binary(400, 60, seed=9)
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.0)
    topo = hgsse.Topology.window(4, 6)
    a = hgsse.scan(ds, topo, top_k=12, device="cpu")
    b = hgsse.scan(ds, topo, top_k=12, device="cuda")
    assert_same(a, b)
    assert b.device == "cuda" and b.path == "gpu"
    bits = core().BitMatrix(X)
    for k in (2, 3, 4, 5):
        topo = Topology.window(k, 6)
        for metric in METRICS:
            ref = cpu(bits, 1, None, topo, metric, top_k=15)
            for variant in (1, 2, 3, 4, 5):
                assert_same(ref, gpu(bits, 1, None, topo, metric, top_k=15, variant=variant))
    with pytest.raises(ValueError):
        gpu(bits, 1, None, topo, "nope")
    with pytest.raises(ValueError):
        gpu(bits, 7, None, topo, "g2")             # n_cols (60) not a multiple of c


def _random_topology(rng, k):
    kind = rng.integers(0, 3)
    if kind == 0 or k == 1:
        W = int(rng.integers(k - 1, k + 6))
        g_max = None if rng.random() < 0.6 else int(rng.integers(1, 4))
        try:
            return Topology.window(k, W, g_max)
        except ValueError:
            return Topology.window(k, W)
    if kind == 1:
        return Topology.dilated(k, int(rng.integers(k - 1, k + 3)), int(rng.integers(3, 7)), 20)
    nb = int(rng.integers(2, min(3, k) + 1))
    cuts = sorted(rng.choice(np.arange(1, k), nb - 1, replace=False))
    blocks = tuple(int(b) for b in np.diff([0, *cuts, k]))
    gap_min = int(rng.integers(1, 4))
    gap_max = None if rng.random() < 0.5 else gap_min + int(rng.integers(0, 8))
    return Topology.split(blocks, inner_w=int(rng.integers(max(blocks), max(blocks) + 3)),
                          gap_min=gap_min, gap_max=gap_max)


def test_identity_randomized_fuzz():
    rng = np.random.default_rng(2024)
    n_cases = 0
    while n_cases < 400:
        k = int(rng.integers(2, 7))
        topo = _random_topology(rng, k)
        c = int(rng.choice([1, 1, 2, 4]))
        L = int(rng.integers(8, 40 if c == 1 else 16))
        try:
            if topo.count(L, c) == 0 or topo.count(L, c) > 400_000:
                continue
        except (ValueError, OverflowError):
            continue
        M = int(rng.integers(1, 700))
        X = (rng.random((M, L * c)) < rng.uniform(0.02, 0.6, L * c)).astype(np.uint8)
        cv = None if rng.random() < 0.5 else (rng.random(L * c) > 0.3).astype(np.uint8)
        metric = str(rng.choice(METRICS))
        top_k = int(rng.choice([0, 1, 3, 20, 150, 5000]))
        ms = None
        if rng.random() < 0.3:
            ms = float(rng.choice({"g2": [0.5, 4.0], "coinfo": [1e-3, 0.02],
                                   "parity": [0.05, 0.2]}[metric]))
        gkw = [dict(), SMALL, dict(capacity=1, block_threads=64, initial_batch=5000)][rng.integers(0, 3)]
        run_pair(X, c, cv, topo, metric, gpu_kw=gkw, top_k=top_k, min_score=ms)
        n_cases += 1


# ---------------------------------------------------------------------------
# Screen conservativeness (adversarial)
# ---------------------------------------------------------------------------
def _rows(X, topo, metric="g2", c=1, cv=None):
    from hgsse.scan_cuda import scan_bits_cuda
    bits = core().BitMatrix(np.ascontiguousarray(X))
    r = scan_bits_cuda(bits, c, cv, topo, metric=metric, top_k=5, debug_screen_all=True,
                       debug_rows=True)
    return r.extra["debug_rows"]


def _adversarial_datasets():
    rng = np.random.default_rng(99)
    out = []
    out.append(("tiny M", binary(3, 20, seed=1)))
    out.append(("M=7", binary(7, 20, seed=2)))
    # huge scores: perfect parity at large M
    M = 4096
    A = (rng.random((M, 3)) < 0.5).astype(np.uint8)
    xor = (A.sum(1) % 2).astype(np.uint8)
    out.append(("perfect XOR", np.column_stack([A, xor, 1 - xor, A[:, :1]])))
    # degenerate: constant, identical and complementary columns, very low MAF
    B = binary(500, 6, seed=3)
    out.append(("degenerate", np.column_stack([np.zeros(500, np.uint8), np.ones(500, np.uint8),
                                               B, B, 1 - B, (rng.random((500, 4)) < 0.003)])))
    # strong LD + plant (large but finite G2, unbalanced cells)
    X, _ = S.binary_ld(2000, 14, maf=(0.02, 0.5), rho=0.9, seed=4)
    out.append(("ld", X))
    out.append(("sparse k-tables", binary(40, 16, seed=5, maf=(0.02, 0.2))))
    return out


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_g2_screen_never_below_cpu_score(k):
    for name, X in _adversarial_datasets():
        L = X.shape[1]
        topo = Topology.window(k, min(L - 1, 9))
        R = _rows(X, topo)
        g, cheap, refined = R[:, 1], R[:, 3], R[:, 4]
        assert np.all(cheap >= g), name
        assert np.all(refined >= g), name
        # refined bound is tight (second order) where the table is well identified
        big = g > 10
        if big.any():
            assert np.max((refined[big] - g[big]) / g[big]) < 0.02, name


def test_exact_metric_screen_values_are_bit_identical():
    for name, X in _adversarial_datasets():
        topo = Topology.window(3, min(X.shape[1] - 1, 6))
        for metric in ("coinfo", "parity"):
            R = _rows(X, topo, metric)
            np.testing.assert_array_equal(R[:, 3], R[:, 1], err_msg=name)


def test_near_ties_at_the_kth_boundary():
    # Scores that differ only in the last bits around the K-th place: tables that are
    # permutations of each other (columns permuted within a tuple) and near-identical
    # columns. The GPU must reproduce the CPU's exact ordering.
    rng = np.random.default_rng(5)
    B = binary(1024, 6, seed=8, maf=(0.3, 0.5))
    flips = B.copy()
    idx = rng.integers(0, 1024, 6)
    flips[idx, np.arange(6)] ^= 1
    X = np.column_stack([B, B[:, ::-1], flips, B])
    bits = core().BitMatrix(np.ascontiguousarray(X))
    topo = Topology.window(3, 12)
    for metric in METRICS:
        full = cpu(bits, 1, None, topo, metric, top_k=10 ** 6)
        s = full.hits.score
        for K in range(1, len(s), max(1, len(s) // 40)):
            a = cpu(bits, 1, None, topo, metric, top_k=K)
            assert_same(a, gpu(bits, 1, None, topo, metric, top_k=K, **SMALL))


# ---------------------------------------------------------------------------
# Histograms
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_histograms(k):
    X = binary(700, 60, seed=40 + k)
    bits = core().BitMatrix(X)
    topo = Topology.window(k, 8)
    for metric in METRICS:
        a = cpu(bits, 1, None, topo, metric, top_k=10, histogram=True)
        b = gpu(bits, 1, None, topo, metric, top_k=10, histogram=True)
        assert_same(a, b)
        assert b.histogram.sum() == b.n_evaluated == a.histogram.sum()
        assert b.extra["histogram_fraction"] == 1.0
        if metric == "g2":
            assert not b.extra["histogram_exact"]
            # Approximate: only candidates within ~1e-4 of a bin edge (or with z ~ 0) can
            # move, and only to a neighbouring bin.
            moved = np.abs(a.histogram - b.histogram).sum() / 2
            assert moved <= 1e-3 * a.n_evaluated + 2
            ca, cb = np.cumsum(a.histogram), np.cumsum(b.histogram)
            assert np.max(np.abs(ca - cb)) <= moved
        else:
            assert b.extra["histogram_exact"]
            np.testing.assert_array_equal(a.histogram, b.histogram)


def test_histogram_with_onehot_and_split():
    X, cv = onehot_like(300, 20, 4, seed=77)
    bits = core().BitMatrix(X)
    topo = Topology.split((2, 1), inner_w=3, gap_min=1, gap_max=5)
    for metric in METRICS:
        a = cpu(bits, 4, cv, topo, metric, top_k=10, histogram=True)
        b = gpu(bits, 4, cv, topo, metric, top_k=10, histogram=True, **SMALL)
        assert_same(a, b)
        assert b.histogram.sum() == a.histogram.sum()
        if metric != "g2":
            np.testing.assert_array_equal(a.histogram, b.histogram)


def test_g2_histogram_statistically_matches_cpu():
    # Larger scan: the approximate GPU g2 histogram must agree with the CPU's to within a
    # vanishing fraction of moved candidates and identical summary statistics.
    X = binary(1024, 400, seed=123)
    bits = core().BitMatrix(X)
    topo = Topology.window(4, 9)
    a = cpu(bits, 1, None, topo, "g2", top_k=5, histogram=True)
    b = gpu(bits, 1, None, topo, "g2", top_k=5, histogram=True, debug_verify=False)
    assert_same(a, b)
    moved = np.abs(a.histogram - b.histogram).sum() / 2
    assert moved / a.n_evaluated < 1e-4
    from hgsse.scan import HIST_EDGES
    centers = np.concatenate([[HIST_EDGES[0]], 0.5 * (HIST_EDGES[1:] + HIST_EDGES[:-1]),
                              [HIST_EDGES[-1]]])
    for h0, h1 in ((a.histogram, b.histogram),):
        m0 = (h0 * centers).sum() / h0.sum()
        m1 = (h1 * centers).sum() / h1.sum()
        assert abs(m0 - m1) < 1e-4


# ---------------------------------------------------------------------------
# M3 identity gate: split topologies
# ---------------------------------------------------------------------------
SPLITS = [
    ((2, 2), dict(inner_w=4, gap_min=1, gap_max=None)),
    ((2, 2), dict(inner_w=3, gap_min=3, gap_max=9)),
    ((3, 1), dict(inner_w=4, gap_min=2, gap_max=None)),
    ((3, 1), dict(inner_w=5, gap_min=1, gap_max=6)),
    ((1, 3), dict(inner_w=4, gap_min=1, gap_max=None)),
    ((1, 3), dict(inner_w=4, gap_min=5, gap_max=12)),
    ((2, 2, 1), dict(inner_w=3, gap_min=1, gap_max=None)),
    ((2, 2, 1), dict(inner_w=3, gap_min=2, gap_max=5)),
]


@pytest.mark.parametrize("blocks,kw", SPLITS, ids=[f"{b}-{k.get('gap_max')}" for b, k in SPLITS])
@pytest.mark.parametrize("metric", METRICS)
def test_identity_split(blocks, kw, metric):
    topo = Topology.split(blocks, **kw)
    L = 26 if len(blocks) == 3 else 40
    X = binary(300, L, seed=sum(blocks) * 10 + kw["gap_min"])
    run_pair(X, 1, None, topo, metric, top_k=20)
    run_pair(X, 1, None, topo, metric, gpu_kw=SMALL, top_k=20)
    X4, cv = onehot_like(150, 12 if len(blocks) == 3 else 16, 4, seed=len(blocks) + kw["gap_min"])
    _, b = run_pair(X4, 4, cv, topo, metric, gpu_kw=SMALL, top_k=30)
    assert b.n_skipped_invalid > 0


def test_split_plant_recovered_small():
    M, L = 512, 300
    X, _ = S.binary_iid(M, L, maf=(0.25, 0.5), seed=31)
    loci = (20, 24, 250, 257)
    X, _ = S.plant_xor(X, loci, eps=0.5, rng=np.random.default_rng(1), eps_mode="added",
                       parity="auto", on_infeasible="clip")
    topo = Topology.split((2, 2), inner_w=8, gap_min=1, gap_max=None)
    a, b = run_pair(X, 1, None, topo, "g2", top_k=10, gpu_kw=dict(debug_verify=False))
    assert tuple(b.hits.loci[0]) == loci


# ---------------------------------------------------------------------------
# M3 recovery gate (slow): 2+2 XOR, L = 10 000, M = 1024, inner_w = 15, outer gap 6 000
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_m3_gate_2plus2_recovery():
    from hgsse.scan_cuda import scan_bits_cuda
    M, L = 1024, 10_000
    X, _ = S.binary_ld(M, L, maf=(0.25, 0.5), rho=0.4, seed=11)
    loci = (1000, 1007, 7007, 7019)            # anchor_2 - last_1 = 6000
    X, truth = S.plant_xor(X, loci, eps=0.5, rng=np.random.default_rng(3), eps_mode="added",
                           parity="auto", on_infeasible="clip")
    bits = core().BitMatrix(np.ascontiguousarray(X))
    topo = Topology.split((2, 2), inner_w=15, gap_min=1, gap_max=None)
    t0 = time.perf_counter()
    res = scan_bits_cuda(bits, 1, None, topo, metric="g2", top_k=10)
    dt = time.perf_counter() - t0
    n = topo.count(L, 1)
    print(f"\nM3 gate: {n} candidates, {dt:.2f} s wall, rank-1 {res.hits.to_list()[0]}, "
          f"stats {res.extra['cuda_stats']}")
    assert res.n_evaluated == n
    assert tuple(res.hits.loci[0]) == loci
    assert dt < 120.0


# ---------------------------------------------------------------------------
# Unidentifiable tables and the stratified histogram (local empirical null) on the GPU
# ---------------------------------------------------------------------------
def sparse_ld_dataset(M=300, L=120, seed=5):
    """LD background with low-MAF sites: unidentifiable tables are common at k >= 3."""
    X, _ = S.binary_ld(M, L, maf=(0.02, 0.5), rho=0.6, seed=seed)
    return hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=0.0)


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_n_unidentifiable_equals_cpu(k):
    ds = sparse_ld_dataset(seed=60 + k)
    topo = Topology.window(k, 8)
    a = cpu(ds.bits, 1, ds.col_valid, topo, "g2", top_k=10, histogram=True)
    for kw in ({}, SMALL):  # SMALL: overflowed launches must not be counted twice
        b = gpu(ds.bits, 1, ds.col_valid, topo, "g2", top_k=10, histogram=True, **kw)
        assert_same(a, b)
        assert b.extra["n_unidentifiable"] == a.extra["n_unidentifiable"]
        if k >= 4:
            assert a.extra["n_unidentifiable"] > 0.05 * a.n_evaluated
        # lambda_gc excludes them on both devices (GPU z is approximate: tiny tolerance)
        assert b.lambda_gc == pytest.approx(a.lambda_gc, rel=2e-3, nan_ok=True)
    # M7.1: counted in every g2 scan (before: only with a histogram), identical on both
    # devices with screening / bound skipping
    for kw in ({}, SMALL):
        b = gpu(ds.bits, 1, ds.col_valid, topo, "g2", top_k=10, **kw)
        assert b.extra["n_unidentifiable"] == a.extra["n_unidentifiable"]
    assert cpu(ds.bits, 1, ds.col_valid, topo, "g2",
               top_k=10).extra["n_unidentifiable"] == a.extra["n_unidentifiable"]


def _strata(ds, **kw):
    from hgsse.calibrate import StrataSpec
    return StrataSpec(**kw).resolve(ds)


def _check_strat(a, b, max_moved_frac):
    ha, hb = a.extra["strat_histogram"], b.extra["strat_histogram"]
    assert ha.shape == hb.shape
    # Stratum assignment is exact: per-stratum totals and unidentifiable counts are equal.
    np.testing.assert_array_equal(ha.sum(-1), hb.sum(-1))
    np.testing.assert_array_equal(a.extra["strat_unidentifiable"],
                                  b.extra["strat_unidentifiable"])
    # Bins within a stratum are the approximate float z (as for the global g2 histogram).
    moved = np.abs(ha - hb).sum() / 2
    assert moved <= max_moved_frac * a.n_evaluated + 2
    np.testing.assert_array_equal(hb.sum(axis=(0, 1, 2)), b.histogram)


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_stratified_histogram_matches_cpu(k):
    ds = sparse_ld_dataset(seed=70 + k)
    topo = Topology.window(k, 8)
    st = _strata(ds, max_regions=7, span_edges=(3, 6))
    a = cpu(ds.bits, 1, ds.col_valid, topo, "g2", top_k=10, histogram=True, strata=st)
    for kw in ({}, SMALL):
        b = gpu(ds.bits, 1, ds.col_valid, topo, "g2", top_k=10, histogram=True, strata=st,
                **kw)
        assert_same(a, b)
        _check_strat(a, b, 1e-3)


def test_stratified_histogram_split_onehot_invalid():
    X, cv = onehot_like(200, 30, 4, seed=91)
    bits = core().BitMatrix(X)
    rng = np.random.default_rng(3)
    st = dict(region_size=4, col_maf_bin=rng.integers(0, 3, X.shape[1]).astype(np.uint8),
              n_maf_bins=3, span_edges=[5, 9])
    for topo in (Topology.split((2, 1), inner_w=3, gap_min=1, gap_max=6),
                 Topology.split((1, 2), inner_w=3, gap_min=2, gap_max=None),
                 Topology.split((1, 1, 1), inner_w=1, gap_min=1, gap_max=4)):
        a = cpu(bits, 4, cv, topo, "g2", top_k=10, histogram=True, strata=st)
        b = gpu(bits, 4, cv, topo, "g2", top_k=10, histogram=True, strata=st, **SMALL)
        assert_same(a, b)
        assert b.extra["n_unidentifiable"] == a.extra["n_unidentifiable"]
        _check_strat(a, b, 1e-3)
    # Without the global histogram the stratified one is still returned (histogram None).
    b = gpu(bits, 4, cv, topo, "g2", top_k=10, strata=st)
    assert b.histogram is None and b.extra["strat_histogram"].sum() == b.n_evaluated


def test_stratified_histogram_statistically_matches_cpu():
    # Larger scan (same tolerance style as test_g2_histogram_statistically_matches_cpu).
    X = binary(1024, 400, seed=124)
    ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=0.0)
    topo = Topology.window(4, 9)
    st = _strata(ds, max_regions=20)
    a = cpu(ds.bits, 1, None, topo, "g2", top_k=5, histogram=True, strata=st)
    b = gpu(ds.bits, 1, None, topo, "g2", top_k=5, histogram=True, strata=st,
            debug_verify=False)
    assert_same(a, b)
    _check_strat(a, b, 1e-4)


def test_stratified_histogram_gpu_rejects_other_metrics():
    ds = sparse_ld_dataset()
    st = _strata(ds)
    with pytest.raises(ValueError, match="g2 only"):
        gpu(ds.bits, 1, ds.col_valid, Topology.window(3, 5), "coinfo", strata=st)
    st["span_edges"] = list(range(1, 40))
    with pytest.raises(ValueError, match="span edges"):
        gpu(ds.bits, 1, ds.col_valid, Topology.window(3, 5), "g2", strata=st)


def test_local_null_on_gpu_matches_cpu():
    X, _ = S.binary_ld(600, 500, maf=(0.05, 0.5), rho=0.4, seed=17)
    ds = hgsse.Dataset.from_numpy(X)
    topo = Topology.window(4, 8)
    ln = dict(max_regions=25, min_count=200)
    a = hgsse.scan(ds, topo, top_k=200, local_null=ln, device="cpu")
    b = hgsse.scan(ds, topo, top_k=200, local_null=ln, device="cuda")
    np.testing.assert_array_equal(a.hits.rank, b.hits.rank)
    np.testing.assert_array_equal(a.hits.score, b.hits.score)
    for col in ("stratum_region", "stratum_maf_bin", "stratum_span_bin", "stratum_level",
                "stratum_n"):
        np.testing.assert_array_equal(getattr(a.hits, col), getattr(b.hits, col))
    # Stated tolerance: per-hit lambdas within 1e-3 relative, adjusted log10 p within
    # 1e-3 relative (a few candidates per stratum can move to a neighbouring 0.05-wide bin).
    np.testing.assert_allclose(b.hits.lambda_local, a.hits.lambda_local, rtol=1e-3)
    np.testing.assert_allclose(b.hits.log10_p_local, a.hits.log10_p_local, rtol=1e-3)
    np.testing.assert_allclose(b.hits.log10_p_local_bonf, a.hits.log10_p_local_bonf,
                               rtol=1e-3, atol=1e-9)
    assert b.lambda_gc == pytest.approx(a.lambda_gc, rel=1e-3)
