"""Tests for the pure-Python reference oracle (hgsse.reference)."""

import itertools
import math

import numpy as np
import pytest
from scipy import stats

from hgsse import reference as R
from hgsse import synth as S


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6])
def test_cell_table_equals_mobius_of_and_monomials(k):
    rng = np.random.default_rng(100 + k)
    X = (rng.random((257, 9)) < rng.uniform(0.1, 0.9, 9)).astype(np.uint8)
    for _ in range(5):
        cols = sorted(rng.choice(9, size=k, replace=False).tolist())
        table = R.cell_table(X, cols)
        nT = R.and_monomials(X, cols)
        assert nT[0] == X.shape[0]
        assert table.sum() == X.shape[0]
        np.testing.assert_array_equal(R.mobius_superset(nT), table)
        np.testing.assert_array_equal(R.zeta_superset(table), nT)
        # bit j of the cell index is the value at site j
        x = int(np.flatnonzero(table)[0])
        row = np.all([X[:, cols[j]] == (x >> j & 1) for j in range(k)], axis=0)
        assert row.sum() == table[x]


def test_sign_vector():
    assert R.sign_vector(2).tolist() == [1, -1, -1, 1]
    assert R.sign_vector(3).tolist() == [-1, 1, 1, -1, 1, -1, -1, 1]
    for k in range(2, 7):
        s = R.sign_vector(k)
        assert s[-1] == 1 and s.sum() == 0


# ---------------------------------------------------------------------------
# g2
# ---------------------------------------------------------------------------

def _random_tables(rng, k, n):
    out = []
    for i in range(n):
        scale = [3, 20, 200, 5000][i % 4]
        t = rng.poisson(scale * rng.gamma(2.0, 1.0, size=1 << k))
        if i % 5 == 4:
            t[rng.integers(1 << k)] = 0  # one zero cell
        out.append(t)
    return out


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_g2_matches_ipf(k):
    rng = np.random.default_rng(7 * k)
    for t in _random_tables(rng, k, 12):
        r = R.g2(t)
        if r.unidentifiable:
            continue
        g_ipf, fit = R.g2_ipf(t)
        assert abs(r.g2 - g_ipf) <= 1e-8 * max(1.0, g_ipf), (t, r, g_ipf)
        s = R.sign_vector(k)
        m = t - r.delta * s
        np.testing.assert_allclose(m, fit, rtol=1e-6, atol=1e-6)
        # the fit has no k-way interaction
        assert abs(np.sum(s * np.log(m))) < 1e-8


def test_g2_k2_matches_scipy_gtest():
    rng = np.random.default_rng(3)
    for t in _random_tables(rng, 2, 40):
        if np.any(t[[0, 1]].sum() == 0) or np.any(t[[0, 2]].sum() == 0):
            continue
        tab = np.array([[t[0], t[2]], [t[1], t[3]]])  # rows: site0, cols: site1
        if np.any(tab.sum(0) == 0) or np.any(tab.sum(1) == 0):
            continue
        g, *_ = stats.chi2_contingency(tab, correction=False, lambda_="log-likelihood")
        assert R.g2(t).g2 == pytest.approx(g, rel=1e-9, abs=1e-10)


def test_g2_delta_sign_and_z():
    # excess in the all-ones parity class (s=+1) -> delta > 0
    k = 3
    s = R.sign_vector(k)
    t = np.full(8, 100) + 30 * s
    r = R.g2(t)
    assert r.delta > 0 and r.z > 0 and r.z == pytest.approx(math.sqrt(r.g2))
    r2 = R.g2(np.full(8, 100) - 30 * s)
    assert r2.delta < 0 and r2.z < 0
    assert R.g2(np.full(8, 50)).g2 == pytest.approx(0.0, abs=1e-12)


def test_g2_degenerate_tables():
    # zeros only on the + side: identifiable, finite, agrees with IPF
    t = np.array([0, 5, 7, 9])          # cell 00 has s=+1
    r = R.g2(t)
    assert not r.unidentifiable and np.isfinite(r.g2) and r.g2 > 0 and r.delta < 0
    assert r.g2 == pytest.approx(R.g2_ipf(t)[0], rel=1e-7)
    # zeros on both sides: unidentifiable
    for t in ([0, 0, 5, 5], [0, 4, 0, 0], [0, 0, 0, 10]):
        r = R.g2(t)
        assert r.unidentifiable and r.g2 == 0 and r.delta == 0 and r.z == 0
    # perfect k-XOR: all s=-1 cells zero (one side) -> identifiable, large
    for k in range(2, 7):
        s = R.sign_vector(k)
        t = np.where(s > 0, 40, 0)
        r = R.g2(t)
        assert not r.unidentifiable and r.g2 > 10 and r.delta > 0
        assert r.g2 == pytest.approx(R.g2_ipf(t)[0], rel=1e-6)
    # all mass in one cell -> unidentifiable
    t = np.zeros(16, dtype=int); t[5] = 100
    assert R.g2(t).unidentifiable


def test_g2_extreme_counts():
    t = np.array([10**9, 1, 1, 0])
    r = R.g2(t)
    assert np.isfinite(r.g2) and r.g2 >= 0
    t = np.array([10**8, 3 * 10**7, 2 * 10**7, 10**7 + 12345])
    r = R.g2(t)
    tab = np.array([[t[0], t[2]], [t[1], t[3]]])
    g, *_ = stats.chi2_contingency(tab, correction=False, lambda_="log-likelihood")
    assert r.g2 == pytest.approx(g, rel=1e-6)


# ---------------------------------------------------------------------------
# coinfo, parity, p-values
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_xor_table_coinfo(k):
    pc = np.array([bin(v).count("1") for v in range(1 << k)])
    for par in (0, 1):
        t = np.where(pc % 2 == par, 7, 0)
        assert R.coinfo(t) == pytest.approx((-1) ** k, abs=1e-12)
    assert R.coinfo(np.full(1 << k, 3)) == pytest.approx(0.0, abs=1e-12)


def test_coinfo_k2_is_mutual_information():
    t = np.array([30, 10, 5, 55])
    p = t / t.sum()
    px = np.array([p[0] + p[2], p[1] + p[3]])  # site0
    py = np.array([p[0] + p[1], p[2] + p[3]])  # site1
    mi = sum(p[x] * math.log2(p[x] / (px[x & 1] * py[x >> 1])) for x in range(4))
    assert R.coinfo(t) == pytest.approx(mi, rel=1e-12)


def test_parity_forms_agree():
    rng = np.random.default_rng(11)
    X = (rng.random((333, 8)) < 0.4).astype(np.uint8)
    for k in range(2, 7):
        cols = list(range(k))
        assert R.parity(R.cell_table(X, cols)) == pytest.approx(R.parity_xor(X, cols), abs=1e-15)


def test_exact_p_k2_matches_fisher():
    rng = np.random.default_rng(5)
    for i in range(60):
        t = rng.poisson(rng.uniform(0.5, 30, size=4))
        if t.sum() == 0:
            continue
        tab = np.array([[t[0], t[2]], [t[1], t[3]]])
        p = stats.fisher_exact(tab, alternative="two-sided").pvalue
        assert R.exact_log10_p(t) == pytest.approx(math.log10(p), rel=1e-9, abs=1e-12)


def test_exact_p_properties():
    rng = np.random.default_rng(6)
    for k in range(3, 7):
        s = R.sign_vector(k)
        t = rng.poisson(20, size=1 << k)
        lp = R.exact_log10_p(t)
        assert lp <= 0
        # support tables share all (k-1)-way margins
        u = 2
        if np.all(t - u * s >= 0):
            t2 = t - u * s
            for j in range(k):
                x = np.arange(1 << k) & ~(1 << j)
                np.testing.assert_array_equal(np.bincount(x, t, 1 << k),
                                              np.bincount(x, t2, 1 << k))
        strong = np.where(s > 0, 60, 5)
        assert R.exact_log10_p(strong) < -10
    assert R.exact_log10_p([0, 0, 5, 5]) == 0.0
    # exact and asymptotic agree roughly for a large table
    t = np.array([520, 480, 470, 530, 490, 510, 530, 470]) * 2
    assert R.exact_log10_p(t) == pytest.approx(R.asymptotic_log10_p(R.g2(t).g2), abs=0.15)


def test_asymptotic_p():
    for g in [0.0, 0.01, 0.5, 1, 3.84, 10, 50, 200, 600]:
        ref = stats.chi2.logsf(g, 1) / math.log(10)
        assert R.asymptotic_log10_p(g) == pytest.approx(ref, rel=1e-9, abs=1e-12)
    prev = 0.0
    for g in [1e3, 1e4, 1e5, 1e6, 1e7]:
        lp = R.asymptotic_log10_p(g)
        assert np.isfinite(lp) and lp < prev
        prev = lp
        x = math.sqrt(g)
        # 2*phi(x)/x * (1 - 1/x^2 + 3/x^4)
        approx = (math.log(2) - x * x / 2 - 0.5 * math.log(2 * math.pi) - math.log(x)
                  + math.log1p(-1 / x**2 + 3 / x**4)) / math.log(10)
        assert lp == pytest.approx(approx, rel=1e-10)


def test_ld_chain_triple_coinfo_nonzero_but_g2_null():
    """A 3-site Markov chain has no 3-way interaction: g2 ~ chi2_1, yet coinfo != 0."""
    rng = np.random.default_rng(2024)
    n_rep, M = 400, 1000
    g = np.empty(n_rep)
    ci = np.empty(n_rep)
    for i in range(n_rep):
        X, _ = S.binary_ld(M, 3, maf=0.3, rho=0.6, seed=rng)
        t = R.cell_table(X, [0, 1, 2])
        g[i] = R.g2(t).g2
        ci[i] = R.coinfo(t)
    assert ci.mean() > 0.05 and np.all(ci > 0)
    assert 0.8 < g.mean() < 1.25
    rej = np.mean(g > stats.chi2.ppf(0.95, 1))
    sd = math.sqrt(0.05 * 0.95 / n_rep)
    assert abs(rej - 0.05) < 3.5 * sd


# ---------------------------------------------------------------------------
# Histogram
# ---------------------------------------------------------------------------

def test_hist_bin_edges():
    # M7.1 layout: 50 tail bins per side (|v| edges 12, 14, 16, 20, ..., 65536) around the
    # unchanged 480 linear bins; the linear bins moved up by 50 (bin 1 -> 51, etc.).
    assert R.HIST_NBINS == 582
    T = R.HIST_NBINS_TAIL
    assert T == 50
    assert R.hist_bin(-1e300) == 0
    assert R.hist_bin(-65536.0) == 0
    assert R.hist_bin(-65535.9) == 1
    assert R.hist_bin(-14.0) == T - 1
    assert R.hist_bin(-13.99) == T
    assert R.hist_bin(-12.0001) == T
    assert R.hist_bin(-12.0) == T + 1
    assert R.hist_bin(-11.951) == T + 1
    assert R.hist_bin(0.0) == T + 241
    assert R.hist_bin(0.04) == T + 241
    assert R.hist_bin(-0.01) == T + 240
    assert R.hist_bin(11.99) == T + 480
    assert R.hist_bin(12.0) == T + 481
    assert R.hist_bin(13.99) == T + 481
    assert R.hist_bin(14.0) == T + 482
    assert R.hist_bin(65535.0) == R.HIST_NBINS - 2
    assert R.hist_bin(65536.0) == R.HIST_NBINS - 1
    assert R.hist_bin(1e300) == R.HIST_NBINS - 1
    assert R.hist_bin(float("inf")) == R.HIST_NBINS - 1
    assert R.hist_bin(float("-inf")) == 0
    E = R.hist_edges()
    assert E.shape == (R.HIST_NBINS - 1,) and np.all(np.diff(E) > 0)
    assert tuple(E[-T - 1:]) == R.HIST_TAIL_EDGES


# ---------------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------------

def _bf_window(L, k, W, g_max):
    out = []
    for t in itertools.combinations(range(L), k):
        if t[-1] - t[0] > W:
            continue
        if g_max is not None and any(b - a > g_max for a, b in zip(t, t[1:])):
            continue
        out.append(t)
    return out


def _bf_split(L, blocks, inner_w, inner_g_max, gap_min, gap_max):
    k = sum(blocks)
    out = []
    for t in itertools.combinations(range(L), k):
        ok = True
        pos = 0
        prev_last = None
        for kb in blocks:
            blk = t[pos:pos + kb]
            pos += kb
            if blk[-1] - blk[0] > inner_w:
                ok = False
            if inner_g_max is not None and any(b - a > inner_g_max for a, b in zip(blk, blk[1:])):
                ok = False
            if prev_last is not None:
                g = blk[0] - prev_last
                if g < gap_min or (gap_max is not None and g > gap_max):
                    ok = False
            prev_last = blk[-1]
        if ok:
            out.append(t)
    return out


def _bf_dilated(L, k, W_local, stride, W_far):
    Sset = set(range(1, W_local + 1)) | set(range(stride, W_far + 1, stride))
    return [t for t in itertools.combinations(range(L), k)
            if all(x - t[0] in Sset for x in t[1:])]


TOPO_CASES = [
    ("window", lambda: R.window(3, 5), lambda L: _bf_window(L, 3, 5, None)),
    ("window_gmax", lambda: R.window(4, 7, g_max=2), lambda L: _bf_window(L, 4, 7, 2)),
    ("window_k2", lambda: R.window(2, 4), lambda L: _bf_window(L, 2, 4, None)),
    ("window_k6", lambda: R.window(6, 7, g_max=3), lambda L: _bf_window(L, 6, 7, 3)),
    ("split22", lambda: R.split((2, 2), inner_w=3, gap_min=2, gap_max=6),
     lambda L: _bf_split(L, (2, 2), 3, None, 2, 6)),
    ("split31_unbounded", lambda: R.split((3, 1), inner_w=3, inner_g_max=2, gap_min=4),
     lambda L: _bf_split(L, (3, 1), 3, 2, 4, None)),
    ("split13", lambda: R.split((1, 3), inner_w=4, gap_min=1, gap_max=3),
     lambda L: _bf_split(L, (1, 3), 4, None, 1, 3)),
    ("split221", lambda: R.split((2, 2, 1), inner_w=2, gap_min=1, gap_max=4),
     lambda L: _bf_split(L, (2, 2, 1), 2, None, 1, 4)),
    ("dilated", lambda: R.dilated(3, 2, 4, 12), lambda L: _bf_dilated(L, 3, 2, 4, 12)),
]


@pytest.mark.parametrize("name,make,bf", TOPO_CASES, ids=[c[0] for c in TOPO_CASES])
@pytest.mark.parametrize("c", [1, 4])
def test_topology_matches_bruteforce(name, make, bf, c):
    topo = make()
    L = 16 if topo.k <= 4 else 12
    cands = list(topo.iter_candidates(L, c))
    ranks = [cd.rank for cd in cands]
    assert all(a < b for a, b in zip(ranks, ranks[1:])), "ranks must be strictly increasing"
    assert len(cands) == topo.count(L, c)
    expected = bf(L)
    loci_list = [cd.loci for cd in cands]
    # each locus set appears exactly c^k times (once per channel combo)
    assert sorted(set(loci_list)) == sorted(expected)
    assert len(loci_list) == len(expected) * c ** topo.k
    # columns: locus*c + channel, all channel combos, site 0 most significant digit
    for cd in cands[: 3 * c ** topo.k]:
        q = cd.rank % c ** topo.k
        for j, (l, col) in enumerate(zip(cd.loci, cd.columns)):
            assert col == l * c + (q // c ** (topo.k - 1 - j)) % c
    # decode round trip and holes
    for cd in cands[::7]:
        assert topo.decode(cd.rank, L, c) == cd
    total = topo.rank_space_size(L, c)
    if total <= 200_000:
        step = c ** topo.k
        n_in = sum(topo.decode(r, L, c) is not None for r in range(0, total, step))
        assert n_in * step == len(cands)


def test_canonical_order_is_lexicographic_in_anchor_pattern_tuple():
    topo = R.split((2, 2), inner_w=3, gap_min=2, gap_max=5)
    L = 20
    rows = [[tuple(r) for r in P.tolist()] for P in topo.patterns]
    keys = []
    for cd in topo.iter_candidates(L, 2):
        l = cd.loci
        p1 = rows[0].index((l[1] - l[0],))
        p2 = rows[1].index((l[3] - l[2],))
        q = cd.rank % 16
        keys.append((l[0], p1, l[2], p2, q))
    assert keys == sorted(keys)


def test_pattern_tables_sorted_and_validated():
    for topo in [R.window(4, 8), R.window(3, 9, g_max=3), R.dilated(4, 3, 5, 20)]:
        for P in topo.patterns:
            rows = [tuple(r) for r in P.tolist()]
            assert rows == sorted(rows) and len(set(rows)) == len(rows)
    t = R.from_patterns([[(3, 4), (1, 2), (1, 2)], [()]], gaps=[(2, None)])
    assert t.patterns[0].tolist() == [[1, 2], [3, 4]]
    assert t.block_sizes == (3, 1) and t.k == 4
    with pytest.raises(ValueError):
        R.Topology((np.array([[3, 4], [1, 2]]),))
    with pytest.raises(ValueError):
        R.Topology((np.array([[2, 1]]),))
    with pytest.raises(ValueError):
        R.window(7, 10)
    with pytest.raises(ValueError):
        R.window(4, 60, max_rows=1000)
    with pytest.raises(ValueError):
        R.split((2, 2, 1, 1))
    assert R.window(3, 4).patterns[0].shape == (6, 2)


def test_count_closed_form_large_L():
    topo = R.split((2, 2), inner_w=5, gap_min=3, gap_max=40)
    for L in [0, 1, 5, 9, 30, 64]:
        assert topo.count(L, 1) == sum(1 for _ in topo.iter_candidates(L, 1))
    w = R.window(3, 10)
    L = 1000
    exp = sum(max(0, L - int(r[-1])) for r in w.patterns[0])
    assert w.count(L, 3) == exp * 27


def test_rank_overflow_detected():
    topo = R.split((2, 2, 2), inner_w=30, gap_min=1)
    with pytest.raises(OverflowError):
        topo.rank_space_size(10**6, 4)


# ---------------------------------------------------------------------------
# Brute-force scan
# ---------------------------------------------------------------------------

def test_scan_topk_ties_minscore_invalid_histogram():
    rng = np.random.default_rng(9)
    M, L, c = 300, 10, 2
    X = (rng.random((M, L * c)) < 0.5).astype(np.uint8)
    X[:, 7] = X[:, 3]  # duplicate columns -> exact score ties
    X[:, 9] = X[:, 3]
    topo = R.window(2, 3)
    col_valid = np.ones(L * c, dtype=np.uint8)
    col_valid[[0, 11]] = 0
    res = R.brute_force_scan(X, topo, "coinfo", top_k=1000, c=c, col_valid=col_valid,
                             histogram=True)
    allc = list(topo.iter_candidates(L, c))
    n_bad = sum(1 for cd in allc if 0 in cd.columns or 11 in cd.columns)
    assert res.n_skipped_invalid == n_bad
    assert res.n_evaluated == len(allc) - n_bad
    assert res.histogram.sum() == res.n_evaluated
    keys = [(-h.score, h.rank) for h in res.hits]
    assert keys == sorted(keys)
    scores = [h.score for h in res.hits]
    assert len(scores) > len(set(scores))  # ties actually exercised
    small = R.brute_force_scan(X, topo, "coinfo", top_k=3, c=c, col_valid=col_valid)
    assert small.hits == res.hits[:3]
    thr = res.hits[10].score
    ms = R.brute_force_scan(X, topo, "coinfo", top_k=1000, c=c, col_valid=col_valid,
                            min_score=thr)
    assert all(h.score >= thr for h in ms.hits)
    assert len(ms.hits) == sum(h.score >= thr for h in res.hits)
    for metric in ("g2", "parity"):
        r = R.brute_force_scan(X, topo, metric, top_k=5, c=c, histogram=True)
        assert r.histogram.sum() == r.n_evaluated == len(allc)


def test_scan_g2_histogram_is_signed_z():
    rng = np.random.default_rng(10)
    X = (rng.random((500, 12)) < 0.5).astype(np.uint8)
    topo = R.window(3, 4)
    res = R.brute_force_scan(X, topo, "g2", top_k=5, histogram=True)
    h = np.zeros(R.HIST_NBINS, dtype=np.int64)
    for cd in topo.iter_candidates(12, 1):
        h[R.hist_bin(R.g2(R.cell_table(X, cd.columns)).z)] += 1
    np.testing.assert_array_equal(h, res.histogram)
    # both signs present under the null
    zero = R.HIST_NBINS_TAIL + 241                 # bin of [0, 0.05)
    assert h[:zero].sum() > 0 and h[zero:].sum() > 0


def test_decoy_demonstration():
    """g2 ranks the planted XOR first with no decoy in the top 10; coinfo ranks
    decoy tuples above the plant."""
    X, truth = S.make_benchmark(M=1000, L=60, plants=(3,), eps=0.5, plant_span=6,
                                n_decoys=3, decoy_size=5, rho=0.3, seed=11)
    plant = truth.plants[0].loci
    cliques = [set(d.loci) for d in truth.decoys]

    def is_decoy(loci):
        return any(set(loci) <= cl for cl in cliques)

    topo = R.window(3, 6)
    rg = R.brute_force_scan(X, topo, "g2", top_k=10)
    assert rg.hits[0].loci == plant
    assert not any(is_decoy(h.loci) for h in rg.hits)
    rc = R.brute_force_scan(X, topo, "coinfo", top_k=topo.count(60))
    order = [h.loci for h in rc.hits]
    plant_pos = order.index(plant)
    assert all(is_decoy(l) for l in order[:10])
    assert plant_pos > 10
