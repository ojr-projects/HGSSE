"""Tests for the synthetic data generators (hgsse.synth)."""

import itertools
import math

import numpy as np
import pytest

from hgsse import reference as R
from hgsse import synth as S


def _corr(a, b):
    return float(np.corrcoef(a.astype(float), b.astype(float))[0, 1])


def _lower_margins(table, k):
    x = np.arange(1 << k)
    return [np.bincount(x & ~(1 << j), table, 1 << k) for j in range(k)]


# ---------------------------------------------------------------------------
# Backgrounds
# ---------------------------------------------------------------------------

def test_seeded_and_deterministic():
    a, _ = S.binary_ld(200, 30, seed=5)
    b, _ = S.binary_ld(200, 30, seed=5)
    c, _ = S.binary_ld(200, 30, seed=6)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    x1, t1 = S.make_benchmark(M=300, L=60, seed=1)
    x2, t2 = S.make_benchmark(M=300, L=60, seed=1)
    assert np.array_equal(x1, x2) and t1.plants[0].loci == t2.plants[0].loci


def test_binary_iid_frequencies():
    X, bg = S.binary_iid(20000, 20, maf=(0.05, 0.5), seed=1)
    assert X.dtype == np.uint8 and X.shape == (20000, 20)
    assert np.all((bg.freq >= 0.05) & (bg.freq <= 0.5))
    np.testing.assert_allclose(X.mean(0), bg.freq, atol=0.015)
    X, bg = S.binary_iid(100, 4, maf=0.3, seed=1)
    assert np.all(bg.freq == 0.3)
    X, bg = S.binary_iid(100, 3, maf=np.array([0.1, 0.2, 0.3]), seed=1)
    assert bg.freq.tolist() == [0.1, 0.2, 0.3]


def test_binary_ld_marginals_and_decay():
    M = 40000
    X, bg = S.binary_ld(M, 6, maf=(0.2, 0.5), rho=0.6, seed=2)
    np.testing.assert_allclose(X.mean(0), bg.freq, atol=0.01)
    np.testing.assert_allclose(bg.rho, 0.6)
    for l in range(5):
        assert _corr(X[:, l], X[:, l + 1]) == pytest.approx(0.6, abs=0.02)
    assert _corr(X[:, 0], X[:, 2]) == pytest.approx(0.36, abs=0.02)
    assert _corr(X[:, 0], X[:, 3]) == pytest.approx(0.216, abs=0.02)
    # decay_length form
    _, bg2 = S.binary_ld(10, 3, maf=0.5, decay_length=2.0, seed=0)
    np.testing.assert_allclose(bg2.rho, math.exp(-0.5))


def test_binary_ld_frechet_clipping():
    # p=0.1 next to q=0.5 cannot reach correlation 0.99
    f = np.array([0.1, 0.5])
    X, bg = S.binary_ld(50000, 2, maf=f, rho=0.99, seed=3)
    rmax = math.sqrt(0.1 * 0.5 / (0.9 * 0.5))
    assert bg.rho[0] == pytest.approx(rmax)
    np.testing.assert_allclose(X.mean(0), f, atol=0.01)
    assert _corr(X[:, 0], X[:, 1]) == pytest.approx(rmax, abs=0.02)


def test_binary_mixture():
    X, bg = S.binary_mixture(4000, 50, K=3, fst=0.2, weights=[1, 1, 2], seed=4)
    lab = bg.extra["labels"]
    assert X.shape == (4000, 50) and set(np.unique(lab)) == {0, 1, 2}
    assert np.mean(lab == 2) == pytest.approx(0.5, abs=0.03)
    pf = bg.extra["pop_freq"]
    for k in range(3):
        np.testing.assert_allclose(X[lab == k].mean(0), pf[k], atol=0.07)
    assert np.abs(pf[0] - pf[1]).mean() > 0.05


def test_dna_background_codes_and_chars():
    codes, tr = S.dna_background(3000, 40, maf=(0.1, 0.5), rho=0.5, third_allele_rate=0.1,
                                 missing_rate=0.02, seed=7)
    assert codes.dtype == np.uint8 and codes.shape == (3000, 40)
    assert set(np.unique(codes)) <= {0, 1, 2, 3, 4}
    assert np.all(tr.major != tr.minor) and np.all(tr.third != tr.minor)
    assert tr.missing.mean() == pytest.approx(0.02, abs=0.005)
    assert np.all(codes[tr.missing] == 4)
    ok = ~tr.missing
    # skeleton: major where binary==0, minor or third where binary==1
    maj = np.broadcast_to(tr.major, codes.shape)
    assert np.all(codes[ok & (tr.binary == 0)] == maj[ok & (tr.binary == 0)])
    is_third = ok & (codes == np.broadcast_to(tr.third, codes.shape))
    assert is_third.sum() / max(1, (ok & (tr.binary == 1)).sum()) == pytest.approx(0.1, abs=0.02)
    np.testing.assert_allclose(tr.binary.mean(0), tr.background.freq, atol=0.04)
    chars, tr2 = S.dna_background(50, 5, missing_rate=0.1, output="chars",
                                  missing_symbol="-", seed=7)
    assert chars.dtype == np.dtype("S1")
    assert set(np.unique(chars).tolist()) <= {b"A", b"C", b"G", b"T", b"-"}
    assert np.all(chars[tr2.missing] == b"-")


# ---------------------------------------------------------------------------
# plant_xor
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_plant_xor_balanced_iid(k):
    M = 4000
    X, _ = S.binary_iid(M, 12, maf=0.5, seed=10 + k)
    loci = list(range(1, 1 + 2 * k, 2))[:k]
    Y, tr = S.plant_xor(X, loci, 0.4, rng=k, parity=1)
    assert not np.shares_memory(X, Y)
    before, after = R.cell_table(X, loci), R.cell_table(Y, loci)
    np.testing.assert_array_equal(before, tr.table_before)
    np.testing.assert_array_equal(after - before, tr.D * R.sign_vector(k))
    for a, b in zip(_lower_margins(before, k), _lower_margins(after, k)):
        np.testing.assert_array_equal(a, b)
    changed = np.flatnonzero(np.any(X != Y, axis=0))
    assert changed.tolist() == [tr.target]
    assert np.sum(X[:, tr.target] != Y[:, tr.target]) == tr.n_flipped == (1 << k - 1) * abs(tr.D)
    xor = np.bitwise_xor.reduce(Y[:, loci], axis=1)
    assert np.mean(xor == 1) == pytest.approx(0.7, abs=(1 << k - 1) / M + 1e-9)
    assert tr.realized == pytest.approx(0.4, abs=(1 << k) / M + 1e-9)
    assert R.g2(after).g2 > 300
    # lower-order structure stays null: every pair among the plant sites
    for i, j in itertools.combinations(loci, 2):
        t2 = R.cell_table(Y, [i, j])
        if k > 2:
            assert R.g2(t2).g2 < 15
            assert abs(R.coinfo(t2)) < 0.005


def test_plant_xor_lower_order_null_over_replicates():
    """Pairwise g2 among the sites of planted 3-XORs behaves like chi2_1."""
    rng = np.random.default_rng(77)
    g = []
    for _ in range(150):
        X, _ = S.binary_iid(800, 3, maf=0.5, seed=rng)
        Y, tr = S.plant_xor(X, [0, 1, 2], 0.6, rng)
        assert R.g2(tr.table_after).g2 > 100
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            g.append(R.g2(R.cell_table(Y, [i, j])).g2)
    g = np.array(g)
    assert 0.8 < g.mean() < 1.25


def test_plant_xor_ld_unequal_background_margins_exact():
    X, _ = S.binary_ld(3000, 12, maf=(0.3, 0.5), rho=0.4, seed=21)
    loci = (2, 5, 6, 9)
    for mode in ("absolute", "added"):
        Y, tr = S.plant_xor(X, loci, 0.2, rng=1, eps_mode=mode)
        b, a = tr.table_before, tr.table_after
        np.testing.assert_array_equal(a - b, tr.D * R.sign_vector(4))
        for m1, m2 in zip(_lower_margins(b, 4), _lower_margins(a, 4)):
            np.testing.assert_array_equal(m1, m2)
        np.testing.assert_array_equal(Y.mean(0)[list(loci)], X.mean(0)[list(loci)])
        # every proper sub-tuple's g2 unchanged
        for sub in itertools.combinations(loci, 3):
            assert R.g2(R.cell_table(Y, sub)).g2 == R.g2(R.cell_table(X, sub)).g2
        assert R.g2(a).g2 > 50
    _, tr_abs = S.plant_xor(X, loci, 0.2, rng=1, eps_mode="absolute")
    assert tr_abs.realized == pytest.approx(0.2, abs=8 / 3000 + 1e-9)
    # too strong for this background: raise, or clip to the strongest feasible plant
    with pytest.raises(ValueError, match="infeasible"):
        S.plant_xor(X, loci, 0.6, rng=1)
    Y, tr = S.plant_xor(X, loci, 0.6, rng=1, on_infeasible="clip")
    assert 0.0 < tr.realized < 0.6
    assert np.min(tr.table_after) == 0
    for m1, m2 in zip(_lower_margins(tr.table_before, 4), _lower_margins(tr.table_after, 4)):
        np.testing.assert_array_equal(m1, m2)


def test_plant_xor_infeasible_raises_and_inplace():
    X, _ = S.binary_iid(1000, 3, maf=0.05, seed=3)
    with pytest.raises(ValueError, match="infeasible"):
        S.plant_xor(X, [0, 1, 2], 1.0, rng=0)
    # a pure XOR (eps=1) needs all losing cells equal; build such a background
    base = np.array([[a, b, c_] for a in (0, 1) for b in (0, 1) for c_ in (0, 1)] * 60,
                    dtype=np.uint8)
    X = np.concatenate([base, np.zeros((480, 1), np.uint8)], axis=1)[:, [0, 1, 3, 2]]
    Y, tr = S.plant_xor(X, [0, 1, 3], 1.0, rng=0, inplace=True, target=3)
    assert Y is X and tr.target == 3
    assert np.all(np.bitwise_xor.reduce(X[:, [0, 1, 3]], axis=1) == 0)
    assert tr.realized == 1.0


# ---------------------------------------------------------------------------
# plant_loglinear
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,lam", [(3, 0.3), (3, -0.2), (4, 0.15), (5, 0.1)])
def test_plant_loglinear(k, lam):
    X, _ = S.binary_ld(20000, 8, maf=(0.3, 0.5), rho=0.3, seed=30 + k)
    loci = list(range(0, 2 * k, 2))[:k] if 2 * k <= 8 else list(range(k))
    Y, tr = S.plant_loglinear(X, loci, lam, rng=k)
    a, b = tr.table_after, tr.table_before
    np.testing.assert_array_equal(a, R.cell_table(Y, loci))
    for m1, m2 in zip(_lower_margins(b, k), _lower_margins(a, k)):
        np.testing.assert_array_equal(m1, m2)
    assert tr.realized == pytest.approx(lam, abs=0.01)
    r = R.g2(a)
    assert r.g2 > 30 and np.sign(r.delta) == np.sign(lam)


def _parity_class(p):
    k = len(p.loci)
    return np.array([bin(v).count("1") % 2 == p.parity for v in range(1 << k)])


# ---------------------------------------------------------------------------
# Decoys and benchmark
# ---------------------------------------------------------------------------

def test_insert_decoy_iid():
    X, _ = S.binary_iid(2000, 10, maf=0.4, seed=40)
    Y, d = S.insert_decoy(X, 2, 5, flip_rate=0.03, rng=1)
    assert d.loci == (2, 3, 4, 5, 6)
    assert np.array_equal(Y[:, :3], X[:, :3]) and np.array_equal(Y[:, 7:], X[:, 7:])
    t = R.cell_table(Y, [2, 4, 6])
    assert R.coinfo(t) > 0.4
    assert R.g2(t).g2 < 12


def test_benchmark_null_and_structure():
    X, tr = S.make_benchmark(M=2000, L=120, plants=(3, 4), eps=[0.5, 0.4], plant_span=6,
                             n_decoys=4, decoy_size=5, seed=8)
    assert X.shape == (2000, 120) and X.dtype == np.uint8
    assert len(tr.plants) == 2 and len(tr.decoys) == 4
    used = [set(p.loci) for p in tr.plants] + [set(d.loci) for d in tr.decoys]
    for a, b in itertools.combinations(used, 2):
        assert not a & b
    for d in tr.decoys:
        sub = list(d.loci[:3])
        assert R.coinfo(R.cell_table(X, sub)) > 0.3
        g = [R.g2(R.cell_table(X, list(t))).g2 for t in itertools.combinations(d.loci, 3)]
        assert max(g) < 15
    for p, e in zip(tr.plants, [0.5, 0.4]):
        assert R.g2(R.cell_table(X, p.loci)).g2 > 200
        # "added" mode on an LD background: the parity fraction rose by eps/2
        assert p.realized - (2 * p.table_before[_parity_class(p)].sum() / 2000 - 1) == \
            pytest.approx(e, abs=2 ** len(p.loci) / 2000)


@pytest.mark.parametrize("k,background", [(3, "iid"), (4, "ld"), (5, "ld"), (5, "iid")])
def test_planted_xor_is_rank1(k, background):
    rng = np.random.default_rng(50 + k)
    M, L = 2000, 30
    if background == "iid":
        X, _ = S.binary_iid(M, L, maf=0.5, seed=rng)
    else:
        X, _ = S.binary_ld(M, L, maf=(0.4, 0.5), rho=0.25, seed=rng)
    loci = tuple(sorted([12] + (12 + rng.choice(np.arange(1, 7), k - 1, replace=False)).tolist()))
    X, _ = S.plant_xor(X, loci, 0.5 if k < 5 else 0.3, rng, eps_mode="added", parity="auto")
    res = R.brute_force_scan(X, R.window(k, 6), "g2", top_k=3)
    assert res.hits[0].loci == loci
    assert res.hits[0].score > 3 * res.hits[1].score
