"""M1 gate: C++ topologies equal the reference (pattern tables, enumeration, ranks, holes,
counts, validation) for window / g_max / split / dilated with c = 1 and c = 4."""

import itertools

import numpy as np
import pytest

import hgsse
from hgsse import reference as R
from hgsse.topology import Topology

pytestmark = pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")


# (name, hgsse builder, reference builder)
CASES = [
    ("window_k2", lambda m: m.window(2, 4)),
    ("window_k3", lambda m: m.window(3, 5)),
    ("window_k3_gmax", lambda m: m.window(3, 9, g_max=3)),
    ("window_k4_gmax", lambda m: m.window(4, 7, g_max=2)),
    ("window_k5", lambda m: m.window(5, 6)),
    ("window_k6_gmax", lambda m: m.window(6, 7, g_max=3)),
    ("split22_bounded", lambda m: m.split((2, 2), inner_w=3, gap_min=2, gap_max=6)),
    ("split22_unbounded", lambda m: m.split((2, 2), inner_w=2, gap_min=3)),
    ("split31_unbounded", lambda m: m.split((3, 1), inner_w=3, inner_g_max=2, gap_min=4)),
    ("split31_bounded", lambda m: m.split((3, 1), inner_w=3, gap_min=1, gap_max=2)),
    ("split13", lambda m: m.split((1, 3), inner_w=4, gap_min=1, gap_max=3)),
    ("split13_unbounded", lambda m: m.split((1, 3), inner_w=3, gap_min=2)),
    ("split221", lambda m: m.split((2, 2, 1), inner_w=2, gap_min=1, gap_max=4)),
    ("split221_unbounded", lambda m: m.split((2, 2, 1), inner_w=2, gap_min=2)),
    ("split11", lambda m: m.split((1, 1), inner_w=1, gap_min=2, gap_max=5)),
    ("dilated", lambda m: m.dilated(3, 2, 4, 12)),
    ("dilated_k4", lambda m: m.dilated(4, 3, 5, 20)),
]
IDS = [c[0] for c in CASES]


class _HG:  # hgsse builders under the reference's names
    window = staticmethod(Topology.window)
    split = staticmethod(Topology.split)
    dilated = staticmethod(Topology.dilated)


def both(make):
    return make(_HG), make(R)


def assert_same_tables(t, r):
    assert t.k == r.k
    assert t.block_sizes == r.block_sizes
    assert t.n_blocks == r.n_blocks
    assert t.gaps == r.gaps
    assert len(t.patterns) == len(r.patterns)
    for P, Q in zip(t.patterns, r.patterns):
        assert P.dtype == np.int64
        assert P.shape == Q.shape
        np.testing.assert_array_equal(P, Q)


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_pattern_tables_identical(name, make):
    t, r = both(make)
    assert_same_tables(t, r)
    assert_same_tables(Topology.from_reference(r), r)
    rt = t.to_reference()
    assert all(np.array_equal(a, b) for a, b in zip(rt.patterns, r.patterns))


@pytest.mark.parametrize("k,W,g_max", [(2, 1, None), (2, 30, None), (3, 3, None), (3, 20, 4),
                                       (4, 12, None), (4, 15, 2), (5, 9, 3), (6, 10, None),
                                       (6, 8, 1), (3, 10, 10), (3, 10, 20)])
def test_window_tables_identical(k, W, g_max):
    assert_same_tables(Topology.window(k, W, g_max), R.window(k, W, g_max))


@pytest.mark.parametrize("args", [(3, 0, 1, 5), (3, 5, 3, 40), (4, 2, 7, 50), (2, 0, 10, 100),
                                  (5, 4, 2, 9), (3, 6, 4, 6), (6, 5, 10, 60)])
def test_dilated_tables_identical(args):
    assert_same_tables(Topology.dilated(*args), R.dilated(*args))


def test_from_patterns_identical_and_sorted():
    pats = [[(3, 4), (1, 2), (1, 2), (1, 5)], [()]]
    t = Topology.from_patterns(pats, gaps=[(2, None)])
    r = R.from_patterns(pats, gaps=[(2, None)])
    assert_same_tables(t, r)
    assert t.patterns[0].tolist() == [[1, 2], [1, 5], [3, 4]]
    t2 = Topology.from_patterns([[(1,)], [(2,), (1,)], [()]], gaps=[(1, 3), (2, 2)])
    r2 = R.from_patterns([[(1,)], [(2,), (1,)], [()]], gaps=[(1, 3), (2, 2)])
    assert_same_tables(t2, r2)
    assert t2.k == 5


def _raises_both(fn_t, fn_r, exc=ValueError):
    with pytest.raises(exc):
        fn_t()
    with pytest.raises(exc):
        fn_r()


def test_validation_matches_reference():
    _raises_both(lambda: Topology.window(7, 10), lambda: R.window(7, 10))
    _raises_both(lambda: Topology.window(1, 10), lambda: R.window(1, 10))
    _raises_both(lambda: Topology.window(3, 1), lambda: R.window(3, 1))      # no patterns
    _raises_both(lambda: Topology.window(3, 10, g_max=0), lambda: R.window(3, 10, g_max=0))
    _raises_both(lambda: Topology.window(4, 60, max_rows=1000), lambda: R.window(4, 60, max_rows=1000))
    _raises_both(lambda: Topology.split((2, 2, 1, 1)), lambda: R.split((2, 2, 1, 1)))
    _raises_both(lambda: Topology.split((4, 3)), lambda: R.split((4, 3)))      # k = 7
    _raises_both(lambda: Topology.split((2, 2), gap_min=0), lambda: R.split((2, 2), gap_min=0))
    _raises_both(lambda: Topology.split((2, 2), gap_min=5, gap_max=4),
                 lambda: R.split((2, 2), gap_min=5, gap_max=4))
    _raises_both(lambda: Topology.dilated(4, 1, 100, 50), lambda: R.dilated(4, 1, 100, 50))
    _raises_both(lambda: Topology.dilated(3, 50, 1, 2000, max_rows=10_000),
                 lambda: R.dilated(3, 50, 1, 2000, max_rows=10_000))
    _raises_both(lambda: Topology.from_patterns([[(2, 1)]]), lambda: R.from_patterns([[(2, 1)]]))
    _raises_both(lambda: Topology.from_patterns([[(0, 1)]]), lambda: R.from_patterns([[(0, 1)]]))
    _raises_both(lambda: Topology.from_patterns([[]]), lambda: R.from_patterns([[]]))
    _raises_both(lambda: Topology.from_patterns([[(1,), (1, 2)]]),
                 lambda: R.from_patterns([[(1,), (1, 2)]]))
    _raises_both(lambda: Topology.from_patterns([[(1,)], [(1,)]]),        # missing gap
                 lambda: R.from_patterns([[(1,)], [(1,)]]))
    _raises_both(lambda: Topology.from_patterns([[(1,)]], gaps=[(1, 2)]),  # extra gap
                 lambda: R.from_patterns([[(1,)]], gaps=[(1, 2)]))
    _raises_both(lambda: Topology.from_patterns([[(1, 2)], [(1, 2)], [(1,)]], gaps=[(1, 2), (1, 2)]),
                 lambda: R.from_patterns([[(1, 2)], [(1, 2)], [(1,)]], gaps=[(1, 2), (1, 2)]))
    _raises_both(lambda: Topology.from_patterns([[(1, 2)] * 3], max_rows=0),
                 lambda: R.from_patterns([[(1, 2)] * 3], max_rows=0))


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
@pytest.mark.parametrize("c", [1, 4])
def test_enumeration_ranks_and_count_identical(name, make, c):
    t, r = both(make)
    L = 16 if t.k <= 3 else (13 if t.k == 4 else 11)
    if c == 4 and t.k >= 5:
        L = 9
    ranks, loci, cols = t.enumerate(L, c)
    ref = list(r.iter_candidates(L, c))
    assert len(ref) == len(ranks) == t.count(L, c) == r.count(L, c)
    np.testing.assert_array_equal(ranks, np.array([cd.rank for cd in ref], dtype=np.int64))
    np.testing.assert_array_equal(loci, np.array([cd.loci for cd in ref], dtype=np.int64).reshape(-1, t.k))
    np.testing.assert_array_equal(cols, np.array([cd.columns for cd in ref], dtype=np.int64).reshape(-1, t.k))
    assert t.radices(L, c) == r.radices(L, c)
    total = t.rank_space_size(L, c)
    assert total == r.rank_space_size(L, c)
    # decode: every rank (or every c^k-th rank plus a random sample), holes included
    rng = np.random.default_rng(len(name) * 7 + c)
    nq = c ** t.k
    if total <= 40_000:
        sample = range(total)
    else:
        sample = sorted(set(range(0, total, nq)[:20_000]) | set(rng.integers(0, total, 3000).tolist()))
    for rk in sample:
        got = t.decode(rk, L, c)
        exp = r.decode(rk, L, c)
        if exp is None:
            assert got is None, rk
        else:
            assert got == (exp.loci, exp.columns), rk
    with pytest.raises(ValueError):
        t.decode(total, L, c)


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_count_identical_many_L(name, make):
    t, r = both(make)
    for L in [0, 1, 2, 3, 5, 8, 13, 40, 100, 1000]:
        for c in (1, 3):
            assert t.count(L, c) == r.count(L, c), (L, c)
    L = 60 if t.n_blocks == 1 else 25
    if t.count(L, 2) <= 2_000_000:
        assert t.count(L, 2) == len(t.enumerate(L, 2)[0])


def test_count_large_and_beyond_int64():
    t = Topology.window(3, 10)
    L = 1000
    exp = sum(max(0, L - int(row[-1])) for row in t.patterns[0])
    assert t.count(L, 3) == exp * 27
    t2 = Topology.split((2, 2), inner_w=5, gap_min=3, gap_max=40)
    r2 = R.split((2, 2), inner_w=5, gap_min=3, gap_max=40)
    assert t2.count(5000, 2) == r2.count(5000, 2)
    # 3 blocks, unbounded gaps, large L: the exact count exceeds 2^63 (rank space rejected)
    t3 = Topology.split((2, 2, 2), inner_w=30, gap_min=1)
    with pytest.raises(OverflowError):
        t3.rank_space_size(10**6, 4)
    n = t3.count(10**5, 4)
    assert n > 2**63
    # closed form check: block pattern count P=30 per block, choose 3 ordered anchors with
    # spans; compare with a direct small-L evaluation of the same DP via the reference
    r3 = R.split((2, 2, 2), inner_w=30, gap_min=1)
    assert t3.count(300, 4) == r3.count(300, 4)


def test_rank_overflow_detected():
    t = Topology.split((2, 2, 2), inner_w=30, gap_min=1)
    with pytest.raises(OverflowError):
        t.rank_space_size(10**6, 4)
    r = R.split((2, 2, 2), inner_w=30, gap_min=1)
    with pytest.raises(OverflowError):
        r.rank_space_size(10**6, 4)


def test_enumeration_matches_itertools_bruteforce():
    """Independent check (not via the reference enumeration): loci sets of a split
    topology equal an itertools filter."""
    t = Topology.split((2, 1, 2), inner_w=3, gap_min=2, gap_max=4)
    L = 18
    _, loci, _ = t.enumerate(L, 1)
    exp = []
    for tup in itertools.combinations(range(L), 5):
        b1, b2, b3 = tup[0:2], tup[2:3], tup[3:5]
        if b1[1] - b1[0] > 3 or b3[1] - b3[0] > 3:
            continue
        if not (2 <= b2[0] - b1[1] <= 4 and 2 <= b3[0] - b2[0] <= 4):
            continue
        exp.append(tup)
    assert sorted(map(tuple, loci.tolist())) == sorted(exp)
    assert len(loci) == len(exp)


def test_hgsse_exports_topology():
    assert hgsse.Topology is Topology
    t = hgsse.topology.window(3, 4)
    assert t.patterns[0].shape == (6, 2)
    assert not t.patterns[0].flags.writeable
    assert "window" in repr(t)
