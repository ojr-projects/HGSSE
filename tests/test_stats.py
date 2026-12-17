"""M1 gate: C++ counting and statistics equal the pure-Python oracle.

Tables must be exactly equal; g2, delta, z, coinfo, parity, exact and asymptotic log10 p
must agree to 1e-9 relative (with a small absolute floor near zero), k = 2..6, on random
and degenerate tables.
"""

import math

import numpy as np
import pytest

from hgsse import reference as R
from hgsse._native import core

pytestmark = pytest.mark.skipif(
    not __import__("hgsse").core_available(), reason="hgsse._core not built")

RTOL = 1e-9


def close(a, b, rtol=RTOL, atol=1e-12):
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


def assert_close(a, b, rtol=RTOL, atol=1e-12, what=""):
    assert close(a, b, rtol, atol), f"{what}: C++ {a!r} vs oracle {b!r} (diff {a - b:.3g})"


# ---------------------------------------------------------------------------
# Table generators
# ---------------------------------------------------------------------------

def random_tables(k, rng, n=40):
    size = 1 << k
    out = []
    for i in range(n):
        kind = i % 6
        if kind == 0:
            t = rng.integers(0, 50, size)
        elif kind == 1:
            t = rng.poisson(rng.uniform(1, 2000), size)
        elif kind == 2:  # sparse: many zeros
            t = rng.integers(0, 4, size) * (rng.random(size) < 0.5)
        elif kind == 3:  # from data with a planted-ish parity excess
            X = (rng.random((500, k)) < rng.uniform(0.1, 0.9, k)).astype(np.int64)
            t = R.cell_table(X, list(range(k)))
            s = R.sign_vector(k)
            d = int(rng.integers(-3, 4))
            if np.all(t + d * s >= 0):
                t = t + d * s
        elif kind == 4:  # large counts
            t = rng.integers(10**6, 10**9, size)
        else:  # near-null: product of margins
            p = rng.uniform(0.1, 0.9, k)
            x = np.arange(size)
            probs = np.prod([np.where((x >> j) & 1, p[j], 1 - p[j]) for j in range(k)], axis=0)
            t = np.round(probs * rng.uniform(100, 10**5)).astype(np.int64)
        out.append(np.asarray(t, dtype=np.int64))
    return out


def degenerate_tables(k):
    size = 1 << k
    s = R.sign_vector(k)
    out = []
    base = np.arange(1, size + 1, dtype=np.int64) * 3
    t = base.copy(); t[s < 0] = 0; out.append(t)            # zeros on the whole -1 class
    t = base.copy(); t[s > 0] = 0; out.append(t)            # zeros on the whole +1 class
    t = base.copy(); t[np.flatnonzero(s < 0)[0]] = 0; out.append(t)   # one -cell zero
    t = base.copy(); t[np.flatnonzero(s > 0)[0]] = 0; out.append(t)   # one +cell zero
    t = base.copy(); t[np.flatnonzero(s < 0)[0]] = 0; t[np.flatnonzero(s > 0)[-1]] = 0
    out.append(t)                                           # zeros on both -> unidentifiable
    t = np.zeros(size, np.int64); t[size - 1] = 17; out.append(t)    # single non-zero cell
    t = np.zeros(size, np.int64); t[0] = 5; out.append(t)
    out.append(np.full(size, 7, np.int64))                  # perfectly null
    out.append(np.full(size, 10**12, np.int64) + np.arange(size))  # very large counts
    t = np.full(size, 10**11, np.int64); t[s > 0] += 10**9; out.append(t)  # huge, strong
    t = np.ones(size, np.int64); t[size - 1] = 1000; out.append(t)
    return out


def all_tables(k, seed):
    rng = np.random.default_rng(seed)
    return random_tables(k, rng) + degenerate_tables(k)


C = None


def setup_module(module):
    global C
    C = core()


# ---------------------------------------------------------------------------
# Counting
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("M", [1, 63, 64, 65, 500, 1000])
@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_cell_tables_and_monomials_exact(M, k):
    rng = np.random.default_rng(M * 10 + k)
    X = (rng.random((M, 9)) < rng.uniform(0.05, 0.95, 9)).astype(np.uint8)
    bm = C.BitMatrix(X)
    for _ in range(5):
        cols = np.sort(rng.choice(9, size=k, replace=False)).astype(np.int64)
        np.testing.assert_array_equal(C.and_monomials(bm, cols), R.and_monomials(X, cols))
        np.testing.assert_array_equal(C.cell_table(bm, cols), R.cell_table(X, cols))
        # unsorted / arbitrary column order is fine too (bit j = cols[j])
        perm = rng.permutation(cols)
        np.testing.assert_array_equal(C.cell_table(bm, perm), R.cell_table(X, perm))
        assert C.parity_xor(bm, cols) == R.parity_xor(X, cols)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6])
def test_mobius_superset_exact(k):
    rng = np.random.default_rng(k)
    for _ in range(10):
        n = rng.integers(-1000, 1000, 1 << k).astype(np.int64)
        np.testing.assert_array_equal(C.mobius_superset(n), R.mobius_superset(n))


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_g2_matches_oracle(k):
    for t in all_tables(k, 100 + k):
        got = C.g2(t)
        exp = R.g2(t)
        N = float(t.sum())
        lo, hi = -float(t[R.sign_vector(k) < 0].min()), float(t[R.sign_vector(k) > 0].min())
        width = hi - lo
        assert got[3] == exp.unidentifiable, t
        # g2 is a sum of non-negative terms each carrying ~N*eps rounding
        assert_close(got[0], exp.g2, atol=1e-12 * max(1.0, N), what=f"g2 {t}")
        assert_close(got[1], exp.delta, atol=1e-11 * max(1.0, width), what=f"delta {t}")
        assert_close(got[2], exp.z, atol=1e-6 * max(1.0, math.sqrt(N)) if exp.g2 < 1e-9 else
                     1e-12 * max(1.0, N), what=f"z {t}")
        if exp.g2 > 1e-6:
            assert math.copysign(1, got[2]) == math.copysign(1, exp.z)


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_coinfo_parity_match_oracle(k):
    for t in all_tables(k, 200 + k):
        if t.sum() == 0:
            continue
        assert_close(C.coinfo(t), R.coinfo(t), atol=1e-12, what=f"coinfo {t}")
        # parity is computed with the same integer arithmetic: bit-identical
        assert C.parity(t) == R.parity(t)
        for metric in ("g2", "coinfo", "parity"):
            s, hv = C.metric_score(t, metric)
            assert_close(s, R.metric_score(t, metric), atol=1e-12 * max(1.0, float(t.sum())))
            assert_close(hv, R.hist_value(t, metric), atol=1e-6 * max(1.0, float(t.sum())))


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_exact_log10_p_matches_oracle(k):
    rng = np.random.default_rng(300 + k)
    tables = [t for t in all_tables(k, 300 + k) if t.max() < 10**5 and t.sum() > 0]
    # strong signals: tiny p-values
    s = R.sign_vector(k)
    for _ in range(5):
        t = rng.integers(20, 200, 1 << k).astype(np.int64)
        t = t + int(rng.integers(5, 19)) * s
        tables.append(t)
    for t in tables:
        got, exp = C.exact_log10_p(t), R.exact_log10_p(t)
        assert_close(got, exp, atol=1e-12, what=f"exact p {t}")
        assert got <= 0.0


def test_exact_p_k2_is_fisher():
    from scipy import stats
    t = np.array([12, 5, 3, 15], dtype=np.int64)  # cells (x0,x1): 00, 10, 01, 11
    table = [[t[0], t[2]], [t[1], t[3]]]
    p = stats.fisher_exact(table).pvalue
    assert_close(C.exact_log10_p(t), math.log10(p), rtol=1e-9)


@pytest.mark.parametrize("g", [0.0, 1e-12, 1e-6, 0.4549, 1.0, 3.841458820694124, 10.0, 37.0,
                               100.0, 399.0, 400.0, 401.0, 1000.0, 1e4, 1e5, 1e7])
def test_asymptotic_log10_p_matches_oracle(g):
    assert_close(C.asymptotic_log10_p(g), R.asymptotic_log10_p(g), atol=1e-14)


def test_hist_bin_matches_oracle():
    rng = np.random.default_rng(5)
    vals = list(rng.normal(0, 6, 2000)) + list(-12 + 0.05 * np.arange(-3, 485))
    vals += [0.0, -0.0, 1e-300, -1e-300, 12.0, -12.0, 11.999999999999, 1e300, -1e300,
             float("nan")]
    for v in vals:
        assert C.hist_bin(v) == R.hist_bin(v), v
    assert C.HIST_NBINS == R.HIST_NBINS


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_g2_upper_bound_is_an_upper_bound(k):
    """The scan's skip bound (with the scan's safety margin, which absorbs the ~N*eps
    rounding of the computed g2) must never be below the computed statistic."""
    for t in all_tables(k, 400 + k):
        g = C.g2(t)[0]
        for bound in (C.g2_upper_bound, C.g2_upper_bound_refined):
            U = bound(t) * (1 + 1e-6) + 1e-9 + 1e-11 * float(t.sum())
            assert U >= g, (bound.__name__, t, U, g)
        # the refined bound is tight near the null (within a few % for non-sparse tables)
        if t.min() >= 20 and 1.0 < g < 100.0:
            assert C.g2_upper_bound_refined(t) <= 1.05 * g + 1e-6, t


def test_table_validation():
    with pytest.raises(ValueError):
        C.g2(np.array([1, 2, 3], dtype=np.int64))
    with pytest.raises(ValueError):
        C.g2(np.ones(128, dtype=np.int64))
    with pytest.raises(ValueError):
        C.metric_score(np.ones(8, dtype=np.int64), "nope")


def test_log_fast_accuracy():
    """g2's vectorisable log is within 1 ulp of the correctly rounded value."""
    rng = np.random.default_rng(1)
    xs = np.concatenate([rng.uniform(1e-3, 10, 20000), np.exp(rng.uniform(-700, 700, 20000)),
                         1 + rng.normal(0, 1e-8, 2000), np.arange(1, 5000, dtype=float),
                         [2.2250738585072014e-308, 1.7976931348623157e308, 1.0, 2.0, 0.5]])
    for x in xs:
        got = C.log_fast(float(x))
        exp = math.log(float(x))
        assert abs(got - exp) <= 1.0 * np.spacing(abs(exp)) + 1e-300, (x, got, exp)
    assert C.log_fast(0.0) == -math.inf
    assert math.isnan(C.log_fast(-1.0))
    assert C.log_fast(5e-324) == math.log(5e-324)  # subnormal -> libm fallback
