"""M6b: sample strata on the CUDA engine (spec §15) against the CPU engine.

Identity gate: hits (ranks, loci, columns, bit-identical scores), n_evaluated,
n_skipped_invalid and n_unidentifiable (no informative stratum) equal the CPU's for k = 2..6,
1 / 2 / 4 / 8 / 32 strata (tiny, empty and below-min-size strata included), both strata
scores, window / split topologies, c = 1 and onehot with invalid columns, ties, min_score and
forced overflow. Every GPU scan runs with debug_verify unless stated otherwise: the host then
also checks every survivor's screen value against the CPU's g2_common / g2_sum and the
number of informative strata.

Histogram: the GPU bins a float32 common z (its own solve); a candidate may move one bin
only if its CPU z lies within the documented tolerance (1e-4 + 1e-6 |z|) of a bin edge,
exactly the standard of the unstratified GPU histogram (tests/test_measurement.py).
"""

import warnings

import numpy as np
import pytest

import hgsse
from hgsse import reference as R
from hgsse import synth as S
from hgsse._native import core
from hgsse.scan import HIST_EDGES, scan_bits
from hgsse.strata import SampleStrata
from hgsse.topology import Topology

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")]


def _cuda_ok():
    from hgsse.scan_cuda import cuda_usable
    return cuda_usable()


if not _cuda_ok():  # pragma: no cover
    pytestmark.append(pytest.mark.skip(reason="no CUDA device"))

# Small launches and a tiny survivor buffer: many threshold updates, overflows and splits.
SMALL = dict(initial_batch=1500, capacity=1, block_threads=32, target_launch_seconds=1e-5)


def gpu(bits, c, cv, topo, ss, score="common", **kw):
    from hgsse.scan_cuda import scan_bits_cuda
    kw.setdefault("debug_verify", True)
    return scan_bits_cuda(bits, c, cv, topo, sample_strata=ss, strata_score=score, **kw)


def cpu(bits, c, cv, topo, ss, score="common", **kw):
    return scan_bits(bits, c, cv, topo, sample_strata=ss, strata_score=score, device="cpu",
                     **kw)


def assert_same(a, b):
    np.testing.assert_array_equal(a.hits.rank, b.hits.rank)
    np.testing.assert_array_equal(a.hits.loci, b.hits.loci)
    np.testing.assert_array_equal(a.hits.columns, b.hits.columns)
    np.testing.assert_array_equal(a.hits.score, b.hits.score)  # bit-identical doubles
    assert a.n_evaluated == b.n_evaluated
    assert a.n_skipped_invalid == b.n_skipped_invalid
    assert a.extra["n_unidentifiable"] == b.extra["n_unidentifiable"]
    if b.truncated is not None:  # (scan_bits_cuda called directly leaves it None)
        assert a.truncated == b.truncated


def labels_for(M, S_, rng, *, tiny=True, empty=True):
    """S_ strata of uneven size; with tiny: one stratum below min size (5 samples); with
    empty: one label value unused (S_ >= 3)."""
    p = rng.dirichlet(np.full(S_, 2.0))
    lab = rng.choice(S_, size=M, p=p)
    if S_ >= 3 and empty:
        lab[lab == S_ - 1] = 0          # stratum S_-1 is empty
    if S_ >= 2 and tiny:
        lab[lab == 1] = 0
        lab[rng.choice(M, 5, replace=False)] = 1   # 5 samples: below min_stratum_size
    return lab


def make_ss(bits, labels, mss=10):
    return SampleStrata.from_labels(labels, bits, min_stratum_size=mss)


def mixture(M, L, seed, K=2, fst=0.15):
    X, bg = S.binary_mixture(M, L, K=K, fst=fst, seed=seed)
    return np.ascontiguousarray(X), bg.extra["labels"]


def run_pair(bits, c, cv, topo, ss, score="common", gpu_kw=None, **kw):
    a = cpu(bits, c, cv, topo, ss, score, **kw)
    b = gpu(bits, c, cv, topo, ss, score, **kw, **(gpu_kw or {}))
    assert_same(a, b)
    assert b.device == "cuda" and b.path == "gpu"
    return a, b


WINDOW_W = {2: 9, 3: 7, 4: 6, 5: 6, 6: 6}


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("S_", [1, 2, 4, 8, 32])
@pytest.mark.parametrize("score", ["common", "sum"])
def test_identity_window(k, S_, score):
    rng = np.random.default_rng(1000 * k + 10 * S_ + (score == "sum"))
    M = 900 if S_ == 32 else 500
    X, pop = mixture(M, 22, seed=k + S_)
    lab = (pop * 7 + labels_for(M, S_, rng)) % S_ if S_ > 1 else np.zeros(M, int)
    bits = core().BitMatrix(X)
    ss = make_ss(bits, lab)
    topo = Topology.window(k, WINDOW_W[k])
    for top_k in (1, 25):
        run_pair(bits, 1, None, topo, ss, score, top_k=top_k)
    # every candidate a survivor: the screen check covers all of them
    run_pair(bits, 1, None, topo, ss, score, top_k=10, gpu_kw=dict(debug_screen_all=True))


@pytest.mark.parametrize("score", ["common", "sum"])
@pytest.mark.parametrize("blocks,kw", [((2, 1), dict(inner_w=3, gap_min=2, gap_max=6)),
                                       ((1, 2), dict(inner_w=3, gap_min=1, gap_max=None)),
                                       ((2, 2), dict(inner_w=3, gap_min=1, gap_max=5)),
                                       ((1, 1, 1), dict(inner_w=1, gap_min=1, gap_max=4))])
def test_identity_split(blocks, kw, score):
    rng = np.random.default_rng(len(blocks) + sum(blocks))
    X, pop = mixture(400, 30, seed=7, K=3)
    bits = core().BitMatrix(X)
    ss = make_ss(bits, pop * 2 + rng.integers(0, 2, 400), mss=8)
    topo = Topology.split(blocks, **kw)
    run_pair(bits, 1, None, topo, ss, score, top_k=20)
    run_pair(bits, 1, None, topo, ss, score, top_k=20, gpu_kw=SMALL)


@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("score", ["common", "sum"])
def test_identity_onehot_invalid_columns(k, score):
    rng = np.random.default_rng(40 + k)
    codes = S.dna_background(300, 12, maf=(0.02, 0.5), seed=4)[0]
    ds = hgsse.Dataset.from_numpy(codes, alphabet="DNA", reduction="onehot", min_maf=0.05,
                                  compact=False)
    assert ds.c == 4 and not ds.col_valid.all()
    ss = make_ss(ds.bits, rng.integers(0, 4, 300), mss=5)
    topo = Topology.window(k, 4)
    a, b = run_pair(ds.bits, 4, ds.col_valid, topo, ss, score, top_k=15)
    assert a.n_skipped_invalid > 0
    run_pair(ds.bits, 4, ds.col_valid, topo, ss, score, top_k=15, gpu_kw=SMALL)


@pytest.mark.parametrize("score", ["common", "sum"])
def test_ties_min_score_and_overflow(score):
    # Duplicated and complementary columns tie exactly; min_score and a tiny survivor buffer.
    rng = np.random.default_rng(5)
    X, pop = mixture(600, 8, seed=3)
    X = np.ascontiguousarray(np.column_stack([X, X, 1 - X[:, ::-1], X]))
    bits = core().BitMatrix(X)
    ss = make_ss(bits, pop * 3 + rng.integers(0, 3, 600))
    topo = Topology.window(3, 12)
    for top_k in (1, 7, 50, 2000):
        for kw in ({}, SMALL):
            run_pair(bits, 1, None, topo, ss, score, top_k=top_k, gpu_kw=kw)
    ms = 3.0 if score == "common" else 1.5
    for kw in ({}, SMALL):
        a, b = run_pair(bits, 1, None, topo, ss, score, top_k=100000, min_score=ms, gpu_kw=kw)
        assert 0 < len(a.hits) < a.n_evaluated
        run_pair(bits, 1, None, topo, ss, score, top_k=5, min_score=ms, gpu_kw=kw)
    # top_k = 0: only counters
    run_pair(bits, 1, None, topo, ss, score, top_k=0)


def test_overflow_path_counts_and_survivors():
    X, pop = mixture(700, 40, seed=12)
    bits = core().BitMatrix(X)
    ss = make_ss(bits, pop * 4 + np.arange(700) % 4)
    topo = Topology.window(4, 8)
    a = cpu(bits, 1, None, topo, ss, top_k=400)
    b = gpu(bits, 1, None, topo, ss, top_k=400, **SMALL)
    assert_same(a, b)
    st = b.extra["cuda_stats"]
    assert st["n_overflows"] > 0 and st["n_splits"] > 0


@pytest.mark.parametrize("k,W", [(2, 8), (3, 6), (4, 5), (5, 5), (6, 6)])
def test_single_stratum_equals_unstratified_gpu(k, W):
    from hgsse.scan_cuda import scan_bits_cuda
    X, _ = S.binary_ld(300, 30, rho=0.4, seed=k)
    bits = core().BitMatrix(np.ascontiguousarray(X))
    topo = Topology.window(k, W)
    ss = make_ss(bits, np.full(300, 3), mss=0)
    for hist in (False, True):
        r0 = scan_bits_cuda(bits, 1, None, topo, top_k=25, histogram=hist)
        r1 = gpu(bits, 1, None, topo, ss, top_k=25, histogram=hist)
        np.testing.assert_array_equal(r0.hits.rank, r1.hits.rank)
        np.testing.assert_array_equal(r0.hits.score, r1.hits.score)
        assert r0.n_evaluated == r1.n_evaluated
        assert r0.extra["n_unidentifiable"] == r1.extra["n_unidentifiable"]
        if hist:  # one informative stratum: the same float solve, bin for bin
            np.testing.assert_array_equal(r0.histogram, r1.histogram)


def test_many_strata_top_k_and_histogram_limit():
    rng = np.random.default_rng(9)
    X, _ = mixture(3000, 14, seed=2)
    bits = core().BitMatrix(X)
    lab = rng.integers(0, 100, 3000)               # 100 counted strata of ~30
    ss = make_ss(bits, lab, mss=10)
    topo = Topology.window(3, 5)
    for score in ("common", "sum"):
        run_pair(bits, 1, None, topo, ss, score, top_k=20)
    a = cpu(bits, 1, None, topo, ss, top_k=20, histogram=True)
    with pytest.warns(UserWarning, match="64 counted"):
        b = gpu(bits, 1, None, topo, ss, top_k=20, histogram=True)
    assert b.path.startswith("cpu-fallback(histogram")
    assert_same(a, b)
    np.testing.assert_array_equal(a.histogram, b.histogram)
    # 64 counted strata are still histogrammed on the GPU
    ss64 = make_ss(bits, lab % 64, mss=10)
    a = cpu(bits, 1, None, topo, ss64, top_k=20, histogram=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b = gpu(bits, 1, None, topo, ss64, top_k=20, histogram=True)
    assert b.path == "gpu"
    assert_same(a, b)
    _check_hist(a, b)


def test_no_counted_stratum():
    X, _ = mixture(100, 10, seed=1)
    bits = core().BitMatrix(X)
    ss = make_ss(bits, np.arange(100) % 10, mss=20)       # every stratum below min size
    topo = Topology.window(3, 4)
    a = cpu(bits, 1, None, topo, ss, top_k=5, histogram=True)
    b = gpu(bits, 1, None, topo, ss, top_k=5, histogram=True)
    assert_same(a, b)
    assert a.extra["n_unidentifiable"] == a.n_evaluated
    np.testing.assert_array_equal(a.histogram, b.histogram)


# ---------------------------------------------------------------------------
# Histogram (signed common z) and the site-side stratified histogram
# ---------------------------------------------------------------------------
def _near_edge(z, tol):
    E = HIST_EDGES
    i = np.clip(np.searchsorted(E, z), 1, len(E) - 1)
    return np.minimum(np.abs(z - E[i - 1]), np.abs(z - E[i])) <= tol


def _ztol(z):
    return 1e-4 + 1e-6 * np.abs(z)


def _check_hist(a, b):
    """Histograms equal up to moves of candidates near a bin edge (count-level check)."""
    assert b.histogram.sum() == a.histogram.sum() == a.n_evaluated
    moved = np.abs(a.histogram - b.histogram).sum() // 2
    assert moved <= max(2, a.n_evaluated // 5000), moved


def _z_rows(bits, c, cv, topo, ss, **kw):
    """CPU z and GPU float z of every candidate (debug rows) and both scans."""
    a = cpu(bits, c, cv, topo, ss, top_k=3, histogram=True, **kw)
    b = gpu(bits, c, cv, topo, ss, top_k=3, histogram=True, debug_screen_all=True,
            debug_rows=True, **kw)
    d = np.asarray(b.extra["debug_rows"]).reshape(-1, 7)
    assert d.shape[0] == a.n_evaluated == b.n_evaluated
    assert_same(a, b)
    return a, b, d[:, 2], d[:, 5].astype(np.float32).astype(np.float64), d[:, 6]


def _check_z(a, b, z_cpu, z_gpu):
    bc = np.array([R.hist_bin(v) for v in z_cpu])
    bg = np.array([R.hist_bin(v) for v in z_gpu])
    near = _near_edge(z_cpu, _ztol(z_cpu))
    bad = (bc != bg) & ~(near & (np.abs(bc - bg) == 1))
    assert not bad.any(), (z_cpu[bad][:5], z_gpu[bad][:5])
    moved = np.abs(a.histogram - b.histogram).sum() // 2
    assert moved <= int(near.sum())
    assert b.histogram.sum() == a.histogram.sum()
    return near


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("S_", [2, 4, 8, 32])
def test_histogram_matches_cpu(k, S_):
    rng = np.random.default_rng(77 * k + S_)
    M = {2: 600, 3: 600, 4: 1500, 5: 4000, 6: 12000}[k] * (3 if S_ == 32 else 1)
    X, pop = mixture(M, 14, seed=30 + k, fst=0.05)
    lab = (pop * 5 + labels_for(M, S_, rng)) % S_
    bits = core().BitMatrix(X)
    ss = make_ss(bits, lab)
    a, b, zc, zg, ninf = _z_rows(bits, 1, None, Topology.window(k, 6), ss)
    _check_z(a, b, zc, zg)
    assert (ninf >= 2).sum() > 0.2 * len(ninf)   # the common solve is exercised
    # absolute accuracy of the float solve away from bin edges (documented ~1e-4)
    err = np.abs(zg - zc) - 1e-6 * np.abs(zc)
    assert np.quantile(err, 0.999) < 1e-4


def test_histogram_split_onehot_invalid_and_small_launches():
    rng = np.random.default_rng(3)
    codes = S.dna_background(400, 14, maf=(0.02, 0.5), seed=6)[0]
    ds = hgsse.Dataset.from_numpy(codes, alphabet="DNA", reduction="onehot", min_maf=0.05,
                                  compact=False)
    ss = make_ss(ds.bits, rng.integers(0, 5, 400), mss=5)
    for topo in (Topology.split((2, 1), inner_w=3, gap_min=1, gap_max=5),
                 Topology.window(3, 4)):
        a = cpu(ds.bits, 4, ds.col_valid, topo, ss, top_k=10, histogram=True)
        for kw in ({}, SMALL):
            b = gpu(ds.bits, 4, ds.col_valid, topo, ss, top_k=10, histogram=True, **kw)
            assert_same(a, b)
            _check_hist(a, b)


def _strata_tables_matrix(tables, k, rng):
    """Samples x (k * n_blocks) 0/1 matrix and sample labels: tables[h][b] (2^k counts) is
    realised by stratum h in column block b (rows shuffled within strata, so candidates that
    span blocks are further random tables)."""
    S_ = len(tables)
    nb = len(tables[0])
    sizes = [int(np.sum(tables[h][0])) for h in range(S_)]
    for h in range(S_):
        assert all(int(np.sum(t)) == sizes[h] for t in tables[h])
    M = sum(sizes)
    X = np.zeros((M, k * nb), dtype=np.uint8)
    lab = np.repeat(np.arange(S_), sizes)
    start = np.concatenate([[0], np.cumsum(sizes)])
    for h in range(S_):
        for b in range(nb):
            cells = np.repeat(np.arange(1 << k), tables[h][b])
            rng.shuffle(cells)
            for j in range(k):
                X[start[h]:start[h + 1], b * k + j] = (cells >> j) & 1
    perm = rng.permutation(M)
    return np.ascontiguousarray(X[perm]), lab[perm]


def _signs(k):
    return np.array([1 if (k - bin(x).count("1")) % 2 == 0 else -1 for x in range(1 << k)])


def _table(k, M, kind, rng):
    N = 1 << k
    s = _signs(k)
    while True:
        if kind == "near_degenerate":
            w = rng.exponential(1.0, N) ** 3 + 1e-3
        elif kind in ("one_sided_pos", "one_sided_neg", "separated"):
            w = rng.exponential(1.0, N) + 0.05
        elif kind == "null":
            w = 1.0 + 0.05 * rng.standard_normal(N) ** 2
        else:  # strong
            w = np.exp(rng.normal(0, 3, N))
        t = rng.multinomial(M, w / w.sum()).astype(np.int64)
        if kind == "near_degenerate":
            t[rng.integers(N)] = 0
        elif kind != "null" and kind != "strong":
            sign = {"one_sided_pos": -1, "one_sided_neg": 1}.get(kind, rng.choice([-1, 1]))
            idx = np.flatnonzero(s == sign)     # zero cells of one class only
            t[rng.choice(idx, size=rng.integers(1, len(idx)), replace=False)] = 0
        t[np.argmax(t)] += M - t.sum()
        if t.min() >= 0:
            return t


@pytest.mark.parametrize("k", [2, 3, 4, 5])
@pytest.mark.parametrize("case", ["one_sided_all", "separated_opposite", "near_degenerate",
                                  "mixed"])
def test_histogram_adversarial_per_stratum_tables(k, case):
    """Near-degenerate per-stratum tables: one-sided zeros in every stratum (theta_hat
    infinite), strata separated in opposite directions (finite theta_hat between infinite
    observed contrasts), near-degenerate (one zero cell, lopsided rest) and a mix."""
    rng = np.random.default_rng(hash((k, case)) % 2**32)
    S_ = 4
    nb = 12
    sizes = [int(x) for x in rng.integers(150, 900, S_)]
    tables = []
    for h in range(S_):
        row = []
        for b in range(nb):
            if case == "one_sided_all":
                kind = "one_sided_pos" if b % 2 == 0 else "one_sided_neg"
            elif case == "separated_opposite":
                kind = "one_sided_pos" if h % 2 == 0 else "one_sided_neg"
            elif case == "near_degenerate":
                kind = "near_degenerate"
            else:
                kind = ["near_degenerate", "one_sided_pos", "null", "strong",
                        "one_sided_neg"][(h + b) % 5]
            row.append(_table(k, sizes[h], kind, rng))
        tables.append(row)
    X, lab = _strata_tables_matrix(tables, k, rng)
    bits = core().BitMatrix(X)
    ss = make_ss(bits, lab, mss=10)
    a, b, zc, zg, ninf = _z_rows(bits, 1, None, Topology.window(k, k - 1), ss)
    _check_z(a, b, zc, zg)
    for score in ("common", "sum"):
        run_pair(bits, 1, None, Topology.window(k, k - 1), ss, score, top_k=10,
                 gpu_kw=dict(debug_screen_all=True))


@pytest.mark.parametrize("k", [2, 4])
def test_histogram_adversarial_huge_M(k):
    rng = np.random.default_rng(31 + k)
    S_ = 3
    sizes = [1 << 17, 1 << 16, 3 << 15]
    kinds = ["near_degenerate", "strong", "one_sided_pos", "null"]
    tables = [[_table(k, sizes[h], kinds[(h + b) % 4], rng) for b in range(4)]
              for h in range(S_)]
    X, lab = _strata_tables_matrix(tables, k, rng)
    bits = core().BitMatrix(X)
    ss = make_ss(bits, lab)
    a, b, zc, zg, _ = _z_rows(bits, 1, None, Topology.window(k, k - 1), ss)
    _check_z(a, b, zc, zg)


def test_local_null_and_annotated_hits_on_gpu():
    X, pop = mixture(800, 120, seed=17)
    ds = hgsse.Dataset.from_numpy(X)
    topo = Topology.window(3, 6)
    lab = pop * 2 + np.random.default_rng(0).integers(0, 2, 800)
    ln = dict(max_regions=6, min_count=200)
    kw = dict(top_k=40, strata=lab, min_stratum_size=10, local_null=ln)
    a = hgsse.scan(ds, topo, device="cpu", **kw)
    b = hgsse.scan(ds, topo, device="cuda", **kw)
    np.testing.assert_array_equal(a.hits.rank, b.hits.rank)
    np.testing.assert_array_equal(a.hits.score, b.hits.score)
    assert a.n_unidentifiable == b.n_unidentifiable and a.n_testable == b.n_testable
    ha, hb = a.extra["strat_histogram"], b.extra["strat_histogram"]
    np.testing.assert_array_equal(ha.sum(-1), hb.sum(-1))
    np.testing.assert_array_equal(a.extra["strat_unidentifiable"],
                                  b.extra["strat_unidentifiable"])
    assert np.abs(ha - hb).sum() // 2 <= max(2, a.n_evaluated // 5000)
    for col in ("n_informative", "g2_common", "g2_sum", "g2_het", "log10_p_exact",
                "stratum_region", "stratum_n"):
        np.testing.assert_array_equal(getattr(a.hits, col), getattr(b.hits, col))
    np.testing.assert_allclose(b.hits.lambda_local, a.hits.lambda_local, rtol=1e-3)
    assert b.lambda_gc == pytest.approx(a.lambda_gc, rel=1e-3)
    # sum score through the public API
    a = hgsse.scan(ds, topo, device="cpu", top_k=20, strata=lab, strata_score="sum",
                   annotate=False)
    b = hgsse.scan(ds, topo, device="cuda", top_k=20, strata=lab, strata_score="sum",
                   annotate=False)
    assert_same(a, b)


def test_block_permute_replicates_run_on_cpu():
    X, pop = mixture(300, 60, seed=5)
    ds = hgsse.Dataset.from_numpy(X)
    topo = Topology.split((2, 1), inner_w=3, gap_min=5, gap_max=10)
    kw = dict(top_k=20, strata=pop, null="block_permute", n_permutations=2, null_seed=3)
    a = hgsse.scan(ds, topo, device="cpu", **kw)
    b = hgsse.scan(ds, topo, device="cuda", **kw)
    np.testing.assert_array_equal(a.hits.rank, b.hits.rank)
    for ta, tb in zip(a.permutation_null.tails, b.permutation_null.tails):
        np.testing.assert_array_equal(ta, tb)
    np.testing.assert_array_equal(a.hits.efdr, b.hits.efdr)


def test_max_log10_p_bonf_and_truncated_with_strata():
    X, pop = mixture(500, 40, seed=8, fst=0.3)
    ds = hgsse.Dataset.from_numpy(X)
    topo = Topology.window(2, 6)
    for score in ("common", "sum"):
        for top_k in (3, 10000):
            kw = dict(top_k=top_k, strata=pop * 2 + np.arange(500) % 2, strata_score=score,
                      max_log10_p_bonf=0.0, annotate=False)
            a = hgsse.scan(ds, topo, device="cpu", **kw)
            b = hgsse.scan(ds, topo, device="cuda", **kw)
            assert_same(a, b)
