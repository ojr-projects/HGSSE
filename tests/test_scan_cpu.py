"""M1 gate: the CPU scan equals reference.brute_force_scan, both paths, any thread count;
planted XOR recovery; decoy gate."""

import numpy as np
import pytest

import hgsse
from hgsse import reference as R
from hgsse import synth as S
from hgsse._native import core
from hgsse.scan import scan_bits
from hgsse.topology import Topology

pytestmark = pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")

RTOL = 1e-9
MANY = max(2, min(16, core().omp_max_threads() if hgsse.core_available() else 2))

# Tolerated reorderings of near-tied scores (C++ vs numpy differ in the last bits for tables
# that are permutations of each other); counted so a regression to systematic disagreement
# would show up as a failure of the strict checks below.
NEAR_TIE_STATS = {"strict": 0, "near_tie": 0}


def _close(a, b, atol):
    return abs(a - b) <= atol + RTOL * max(abs(a), abs(b))


def assert_matches_reference(res, ref_all, top_k, min_score, M):
    """res: hgsse ScanResult; ref_all: reference result with every eligible hit."""
    atol = 1e-12 * max(1, M)
    exp = ref_all.hits[:top_k]
    got = res.hits.to_list()
    assert len(got) == len(exp)
    got_ranks = [g[0] for g in got]
    exp_ranks = [e.rank for e in exp]
    ref_by_rank = {h.rank: h for h in ref_all.hits}
    # each reported hit is a real candidate with the right loci/columns/score
    for r, l, c, s in got:
        h = ref_by_rank.get(r)
        assert h is not None, f"rank {r} not eligible in the reference"
        assert l == h.loci and c == h.columns
        assert _close(s, h.score, atol), (r, s, h.score)
    # own order is exactly (score desc, rank asc)
    keys = [(-g[3], g[0]) for g in got]
    assert keys == sorted(keys)
    if got_ranks == exp_ranks:
        NEAR_TIE_STATS["strict"] += 1
        return
    # Only near-ties may reorder: position-wise scores agree, and every reference hit that
    # is clearly above the cut is present.
    NEAR_TIE_STATS["near_tie"] += 1
    for g, e in zip(got, exp):
        assert _close(g[3], e.score, atol), (g, e)
    if exp:
        cut = exp[-1].score
        present = set(got_ranks)
        for h in ref_all.hits:
            if h.score > cut + atol + RTOL * abs(cut):
                assert h.rank in present, h
            else:
                break


def run_all(bits, c, col_valid, topo, metric, top_k, min_score, histogram):
    out = []
    for path in ("simple", "fast"):
        for nt in (1, MANY):
            out.append(scan_bits(bits, c, col_valid, topo, metric=metric, top_k=top_k,
                                 min_score=min_score, histogram=histogram, path=path,
                                 n_threads=nt, device="cpu"))
    return out


def assert_identical(results):
    a = results[0]
    for b in results[1:]:
        np.testing.assert_array_equal(a.hits.rank, b.hits.rank)
        np.testing.assert_array_equal(a.hits.loci, b.hits.loci)
        np.testing.assert_array_equal(a.hits.columns, b.hits.columns)
        np.testing.assert_array_equal(a.hits.score, b.hits.score)  # bit-identical
        assert a.n_evaluated == b.n_evaluated
        assert a.n_skipped_invalid == b.n_skipped_invalid
        if a.histogram is None:
            assert b.histogram is None
        else:
            np.testing.assert_array_equal(a.histogram, b.histogram)


def check_case(X, c, col_valid, topo_ref, metric, top_k, min_score=None, histogram=True):
    X = np.ascontiguousarray(X, dtype=np.uint8)
    M = X.shape[0]
    bits = core().BitMatrix(X)
    topo = Topology.from_reference(topo_ref)
    L = X.shape[1] // c
    ref_all = R.brute_force_scan(X, topo_ref, metric, top_k=topo_ref.count(L, c) + 1,
                                 min_score=min_score, c=c, col_valid=col_valid,
                                 histogram=histogram)
    results = run_all(bits, c, col_valid, topo, metric, top_k, min_score, histogram)
    assert_identical(results)
    res = results[0]
    assert res.n_evaluated == ref_all.n_evaluated
    assert res.n_skipped_invalid == ref_all.n_skipped_invalid
    if histogram:
        np.testing.assert_array_equal(res.histogram, ref_all.histogram)
    assert_matches_reference(res, ref_all, top_k, min_score, M)
    # The bound-skip optimisation (active without histogram) must not change anything.
    if histogram and metric == "g2":
        no_hist = [scan_bits(bits, c, col_valid, topo, metric=metric, top_k=top_k,
                             min_score=min_score, histogram=False, path=p, n_threads=nt,
                             device="cpu")
                   for p, nt in (("fast", MANY), ("fast", 1), ("simple", 1))]
        assert_identical(no_hist)
        np.testing.assert_array_equal(no_hist[0].hits.rank, res.hits.rank)
        np.testing.assert_array_equal(no_hist[0].hits.score, res.hits.score)
    return res, ref_all


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

def binary_data(M, L, seed, ties=False):
    rng = np.random.default_rng(seed)
    X = (rng.random((M, L)) < rng.uniform(0.15, 0.85, L)).astype(np.uint8)
    if ties:  # duplicated columns -> exactly tied scores
        X[:, 5] = X[:, 1]
        X[:, 9 % L] = X[:, 2]
    return X


def onehot_data(M, L, seed):
    """DNA onehot (c = 4) through hgsse.Dataset, with invalid (rare / absent) channels."""
    codes, _ = S.dna_background(M, L, maf=(0.1, 0.5), rho=0.2, third_allele_rate=0.15, seed=seed)
    ds = hgsse.Dataset.from_numpy(codes, alphabet="DNA", reduction="onehot", min_maf=0.08,
                                  compact=False)
    assert ds.c == 4
    assert 0 < ds.col_valid.sum() < ds.n_cols
    return ds


SINGLE = [
    ("w2", lambda: R.window(2, 5)),
    ("w3", lambda: R.window(3, 4)),
    ("w3g", lambda: R.window(3, 6, g_max=2)),
    ("w4", lambda: R.window(4, 5)),
    ("w5", lambda: R.window(5, 5, g_max=2)),
    ("w6", lambda: R.window(6, 6)),
    ("dil", lambda: R.dilated(3, 2, 3, 9)),
]
MULTI = [
    ("s22", lambda: R.split((2, 2), inner_w=2, gap_min=1, gap_max=4)),
    ("s22u", lambda: R.split((2, 2), inner_w=1, gap_min=3)),
    ("s31", lambda: R.split((3, 1), inner_w=2, gap_min=2)),
    ("s13", lambda: R.split((1, 3), inner_w=3, gap_min=1, gap_max=2)),
    ("s221", lambda: R.split((2, 2, 1), inner_w=1, gap_min=1, gap_max=3)),
]
METRICS = ("g2", "coinfo", "parity")


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("name,make", SINGLE + MULTI, ids=[n for n, _ in SINGLE + MULTI])
def test_scan_binary_matches_bruteforce(name, make, metric):
    topo = make()
    L = 60 if topo.k <= 3 else (40 if topo.k <= 4 else 30)
    X = binary_data(60, L, seed=sum(map(ord, name)))
    # also exercise invalid columns with c = 1
    col_valid = np.ones(L, dtype=np.uint8)
    col_valid[[3]] = 0
    check_case(X, 1, col_valid, topo, metric, top_k=15)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("name,make", [
    ("w2", lambda: R.window(2, 3)),
    ("w3", lambda: R.window(3, 3)),
    ("w4", lambda: R.window(4, 4, g_max=2)),
    ("s22", lambda: R.split((2, 2), inner_w=1, gap_min=1, gap_max=2)),
    ("s31", lambda: R.split((3, 1), inner_w=2, gap_min=1, gap_max=2)),
    ("s13", lambda: R.split((1, 3), inner_w=2, gap_min=2)),
], ids=["w2", "w3", "w4", "s22", "s31", "s13"])
def test_scan_onehot_matches_bruteforce(name, make, metric):
    topo = make()
    L = 9 if topo.k <= 3 else 6
    ds = onehot_data(80, L, seed=7)
    X = ds.unpack()
    res, ref = check_case(X, 4, ds.col_valid, topo, metric, top_k=25)
    assert ref.n_skipped_invalid > 0
    # through the public Dataset front end too
    r2 = hgsse.scan(ds, Topology.from_reference(topo), metric=metric, top_k=25)
    np.testing.assert_array_equal(r2.hits.rank, res.hits.rank)
    np.testing.assert_array_equal(r2.hits.score, res.hits.score)


@pytest.mark.parametrize("metric", METRICS)
def test_scan_ties_and_min_score(metric):
    """Tiny M so many scores collide exactly; duplicated columns; min_score cut."""
    X = binary_data(12, 30, seed=3, ties=True)
    topo = R.window(3, 4)
    M = X.shape[0]
    full = R.brute_force_scan(X, topo, metric, top_k=10**6)
    scores = np.array([h.score for h in full.hits])
    assert len(scores) > len(np.unique(scores)) + 10  # plenty of exact ties
    # min_score between two distinct score levels (no boundary ambiguity)
    levels = np.unique(scores)[::-1]
    thr = 0.5 * (levels[len(levels) // 3] + levels[len(levels) // 3 + 1])
    for top_k in (1, 7, 40, 10**6):
        check_case(X, 1, None, topo, metric, top_k=top_k)
        check_case(X, 1, None, topo, metric, top_k=top_k, min_score=thr)
    # min_score above everything -> no hits; top_k = 0 -> no hits
    bits = core().BitMatrix(X)
    t = Topology.from_reference(topo)
    assert len(scan_bits(bits, 1, None, t, metric=metric, top_k=10,
                         min_score=float(levels[0]) + 1.0).hits) == 0
    r0 = scan_bits(bits, 1, None, t, metric=metric, top_k=0, histogram=True)
    assert len(r0.hits) == 0 and r0.histogram.sum() == r0.n_evaluated == full.n_evaluated
    assert M == 12


def test_scan_larger_random_g2_k3_k4():
    """Bigger M (several words per column, M not a multiple of 64) and more loci."""
    X = binary_data(333, 30, seed=11)
    check_case(X, 1, None, R.window(3, 5), "g2", top_k=20)
    X = binary_data(130, 16, seed=12)
    check_case(X, 1, None, R.window(4, 5, g_max=3), "g2", top_k=20)


@pytest.mark.parametrize("k", [5, 6])
def test_scan_larger_random_g2_k5_k6(k):
    X = binary_data(1000 + 37 * k, 12, seed=k)
    check_case(X, 1, None, R.window(k, 7), "g2", top_k=12)


def test_scan_counts_without_histogram_and_result_fields():
    X = binary_data(100, 20, seed=5)
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.0)
    topo = hgsse.Topology.window(3, 5)
    res = hgsse.scan(ds, topo, top_k=5, device="cpu")
    assert res.histogram is None
    assert res.n_evaluated == topo.count(ds.L, 1) == res.n_candidates
    assert res.hits.loci.shape == (5, 3) and res.hits.columns.shape == (5, 3)
    assert res.hits.rank.dtype == np.int64 and res.hits.score.dtype == np.float64
    assert res.device == "cpu" and res.path == "fast" and res.seconds >= 0
    with pytest.raises(ValueError):
        hgsse.scan(ds, topo, metric="nope")
    from hgsse.scan_cuda import cuda_usable
    if cuda_usable():  # M2: the GPU engine returns the CPU's hits
        np.testing.assert_array_equal(hgsse.scan(ds, topo, top_k=5, device="cuda").hits.rank,
                                      res.hits.rank)
    elif not hgsse.has_cuda():
        with pytest.raises(NotImplementedError):
            hgsse.scan(ds, topo, device="cuda")
    with pytest.raises(ValueError):
        hgsse.scan(ds, topo, path="turbo")
    with pytest.raises(ValueError):
        hgsse.scan(ds)
    # reference topologies are accepted
    res2 = hgsse.scan(ds, R.window(3, 5), top_k=5)
    np.testing.assert_array_equal(res.hits.rank, res2.hits.rank)


def test_rescore_rank_matches_scan_and_decode():
    X = binary_data(90, 12, seed=8)
    bits = core().BitMatrix(X)
    topo = Topology.split((2, 1), inner_w=2, gap_min=1, gap_max=3)
    res = scan_bits(bits, 1, None, topo, metric="g2", top_k=10)
    for r, s in zip(res.hits.rank, res.hits.score):
        d = core().rescore_rank(bits, 1, None, topo.native, "g2", int(r))
        assert d["score"] == s
        assert d["valid"]
        np.testing.assert_array_equal(d["cells"], R.cell_table(X, d["columns"]))
    total = topo.rank_space_size(12, 1)
    holes = [r for r in range(total) if topo.decode(r, 12, 1) is None]
    assert holes and core().rescore_rank(bits, 1, None, topo.native, "g2", holes[0]) is None


# ---------------------------------------------------------------------------
# Recovery and decoy gates
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [3, 4, 5])
@pytest.mark.parametrize("background", ["iid", "ld"])
def test_planted_xor_is_rank1(k, background):
    M, L = 2000, 80
    seed = 100 * k + (background == "ld")
    if background == "iid":
        X, _ = S.binary_iid(M, L, maf=(0.25, 0.5), seed=seed)
    else:
        X, _ = S.binary_ld(M, L, maf=(0.25, 0.5), rho=0.4, seed=seed)
    rng = np.random.default_rng(seed)
    a = int(rng.integers(5, L - 12))
    offs = np.sort(rng.choice(np.arange(1, 8), size=k - 1, replace=False))
    loci = tuple([a] + [a + int(o) for o in offs])
    X, truth = S.plant_xor(X, loci, eps=0.5, rng=rng, eps_mode="added", parity="auto",
                           on_infeasible="clip")
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.0)
    assert ds.L == L
    res = hgsse.scan(ds, hgsse.Topology.window(k, 8), metric="g2", top_k=10)
    assert tuple(res.hits.loci[0]) == truth.loci
    # the simple path agrees
    res_s = hgsse.scan(ds, hgsse.Topology.window(k, 8), metric="g2", top_k=10, path="simple")
    np.testing.assert_array_equal(res.hits.rank, res_s.hits.rank)


def test_decoy_gate():
    X, truth = S.make_benchmark(M=1000, L=60, plants=(3,), eps=0.5, plant_span=6,
                                n_decoys=3, decoy_size=5, rho=0.3, seed=11)
    plant = truth.plants[0].loci
    cliques = [set(d.loci) for d in truth.decoys]

    def is_decoy(loci):
        return any(set(loci) <= cl for cl in cliques)

    ds = hgsse.Dataset.from_numpy(X, min_maf=0.0, compact=False)
    topo = hgsse.Topology.window(3, 6)
    rg = hgsse.scan(ds, topo, metric="g2", top_k=10)
    loci = [tuple(map(int, l)) for l in rg.hits.loci]
    assert loci[0] == plant
    assert not any(is_decoy(l) for l in loci)
    rc = hgsse.scan(ds, topo, metric="coinfo", top_k=topo.count(ds.L))
    order = [tuple(map(int, l)) for l in rc.hits.loci]
    plant_pos = order.index(plant)
    assert all(is_decoy(l) for l in order[:10])
    assert plant_pos > 10
    # every decoy tuple ranks above the plant under coinfo
    decoy_pos = [i for i, l in enumerate(order) if is_decoy(l)]
    assert decoy_pos and max(decoy_pos) < plant_pos


@pytest.mark.parametrize("k", [4, 5])
def test_decoy_gate_higher_order(k):
    X, truth = S.make_benchmark(M=2000, L=70, plants=(k,), eps=0.4, plant_span=6,
                                n_decoys=3, decoy_size=6, rho=0.3, on_infeasible="clip",
                                seed=20 + k)
    plant = truth.plants[0].loci
    cliques = [set(d.loci) for d in truth.decoys]
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.0, compact=False)
    topo = hgsse.Topology.window(k, 6)
    rg = hgsse.scan(ds, topo, metric="g2", top_k=10)
    loci = [tuple(map(int, l)) for l in rg.hits.loci]
    assert loci[0] == plant
    assert not any(set(l) <= cl for l in loci for cl in cliques)


def test_near_tie_tolerance_is_rare():
    """Report-only guard: most comparisons above were strict rank-for-rank matches."""
    s = NEAR_TIE_STATS
    if s["strict"] + s["near_tie"] >= 20:
        assert s["near_tie"] <= 0.25 * (s["strict"] + s["near_tie"]), s


def test_hgsse_scan_export_is_callable_either_way():
    import subprocess
    import sys
    code = (
        "import hgsse, inspect\n"
        "assert inspect.isfunction(hgsse.scan)\n"
        "import hgsse.scan\n"
        "assert callable(hgsse.scan)\n"
        "from hgsse import scan, Topology\n"
        "assert callable(scan) and Topology.__name__ == 'Topology'\n"
    )
    import os
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(os.path.dirname(__file__), "..", "python")
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
