"""M6: sample-side stratified interaction test (spec §15).

Oracle (hgsse.reference.g2_stratified & co.) against independent fits (IRLS log-linear
models, IPF, logistic regression at k = 2, brute-force enumeration of the exact
distribution); C++ statistics and layout against the oracle; the stratified CPU scan against
the brute-force stratified scan; single-stratum identity with the unstratified engine;
invariances; Python API, annotation and export; the M6 mixture gate; power direction.
"""

import itertools
import math

import numpy as np
import pytest
from scipy import optimize, special, stats

import hgsse
from hgsse import reference as R
from hgsse import synth as S
from hgsse._native import core
from hgsse.strata import SampleStrata, encode_labels, permute_within
from hgsse.topology import Topology


def _close(a, b, rel=1e-9, abs_=1e-9):
    a, b = float(a), float(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))


def _rand_tables(rng, k, S_, scale=None, zero_frac=0.0):
    sc = rng.uniform(0.5, 300) if scale is None else scale
    t = rng.poisson(sc * rng.gamma(2.0, 1.0, size=(S_, 1 << k))).astype(np.int64)
    if zero_frac:
        t[rng.random(t.shape) < zero_frac] = 0
    return t


# ---------------------------------------------------------------------------
# Oracle: definitions and independent checks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_oracle_single_stratum_reduces_exactly(k):
    rng = np.random.default_rng(10 + k)
    for i in range(25):
        t = _rand_tables(rng, k, 1, scale=[0.7, 3, 40, 900][i % 4], zero_frac=0.1 * (i % 3 == 0))
        g = R.g2(t[0])
        r = R.g2_stratified(t, min_stratum_size=0)
        if g.unidentifiable:
            assert r.n_informative == 0 and r.g2_common == 0.0 and r.z == 0.0
            continue
        assert r.n_informative == 1
        assert r.g2_common == g.g2 and r.g2_sum == g.g2 and r.z == g.z and r.g2_het == 0.0
        assert math.copysign(1, r.theta) == math.copysign(1, g.delta) or g.delta == 0
        p = R.stratified_log10_p(r)
        assert p["common"] == R.asymptotic_log10_p(g.g2) == p["sum"] and p["het"] == 0.0
        if k <= 4:
            assert R.exact_log10_p_stratified(t, 0) == R.exact_log10_p(t[0])


@pytest.mark.parametrize("k", [2, 3, 4, 5])
@pytest.mark.parametrize("S_", [2, 3, 5])
def test_oracle_matches_loglinear_irls(k, S_):
    """g2_common, g2_sum, g2_het and theta against an IRLS fit of the three log-linear
    models on the (stratum x 2^k) table (strictly positive cells)."""
    rng = np.random.default_rng(100 * k + S_)
    S_ = min(S_, 4) if k == 5 else S_   # keep the dense IRLS design small
    for _ in range(3):
        t = _rand_tables(rng, k, S_, scale=rng.uniform(3, 300)) + 1
        r = R.g2_stratified(t, 1)
        ll = R.g2_stratified_loglinear(t, 1)
        for key in ("g2_common", "g2_sum", "g2_het"):
            assert _close(getattr(r, key), ll[key], 1e-7, 1e-7), (key, getattr(r, key), ll[key])
        assert _close(r.theta, ll["theta"], 1e-7, 1e-7)
        assert r.g2_common >= 0 and r.g2_het >= 0
        # g2_common is computed as 2 D(m1 || m0); the identity holds to solver precision
        assert _close(r.g2_common + r.g2_het, r.g2_sum, 1e-8, 1e-8)
        # theta_hat lies between the strata's observed contrasts
        assert np.nanmin(r.theta_obs) - 1e-9 <= r.theta <= np.nanmax(r.theta_obs) + 1e-9


@pytest.mark.parametrize("k", [2, 3, 4])
def test_oracle_matches_ipf_with_zero_cells(k):
    rng = np.random.default_rng(7 + k)
    n = 0
    for _ in range(60):
        t = _rand_tables(rng, k, int(rng.integers(2, 5)), scale=rng.uniform(0.5, 6))
        r = R.g2_stratified(t, 1)
        if r.n_informative < 2 or r.theta_infinite:
            continue
        ip = R.g2_stratified_ipf(t, 1)
        for key in ("g2_common", "g2_sum", "g2_het"):
            assert _close(getattr(r, key), ip[key], 1e-6, 1e-6), (key, t.tolist())
        n += 1
    assert n >= 20


def test_separation_limit_and_sign_change_claim():
    """The claim "a sign change of sum_h delta_h(theta) always exists when a stratum is
    informative" is false: when every informative stratum has a zero -cell (lo_h = 0),
    sum_h delta_h(theta) > 0 for all theta and theta_hat = +inf. The limit statistic is
    finite: m1 = c, g2_het = 0, g2_common = g2_sum (confirmed by IPF)."""
    t = np.array([[10, 0, 5, 20], [30, 0, 9, 25], [7, 0, 4, 3]])
    s = R.sign_vector(2)
    assert all(-t[h][s < 0].min() == 0 for h in range(3))
    r = R.g2_stratified(t, 1)
    assert r.theta == math.inf and r.theta_infinite and r.g2_het == 0.0
    assert r.g2_common == r.g2_sum > 0 and r.z > 0
    ip = R.g2_stratified_ipf(t, 1, max_iter=50_000)
    assert _close(ip["g2_common"], r.g2_common, 1e-6, 1e-6) and abs(ip["g2_het"]) < 1e-6
    # mirror image: zero +cells everywhere -> theta_hat = -inf
    r2 = R.g2_stratified(t[:, ::-1][:, [0, 1, 2, 3]][:, [1, 0, 3, 2]], 1)
    assert r2.theta == -math.inf and r2.z < 0 and r2.g2_het == 0.0
    # opposite separations (lo = 0 in one stratum, hi = 0 in another): finite root
    t3 = np.array([[10, 0, 5, 20], [0, 12, 9, 25]])
    r3 = R.g2_stratified(t3, 1)
    assert math.isfinite(r3.theta)
    assert _close(R.g2_stratified_ipf(t3, 1)["g2_common"], r3.g2_common, 1e-6, 1e-6)
    # one separated stratum next to ordinary ones: finite theta, far from 0
    t4 = np.array([[1000, 0, 1, 1000], [5, 7, 6, 4], [3, 3, 3, 3]])
    r4 = R.g2_stratified(t4, 1)
    assert math.isfinite(r4.theta) and r4.theta > 5
    assert _close(R.g2_stratified_ipf(t4, 1)["g2_common"], r4.g2_common, 1e-6, 1e-6)


def _logistic_common(tables):
    """k = 2 check: logistic regression of site 1 on stratum + site 0 (common slope);
    returns (slope, LRT for the slope)."""
    S_ = tables.shape[0]

    def nll(beta, with_slope):
        a = beta[:S_]
        b = beta[S_] if with_slope else 0.0
        v = 0.0
        for h in range(S_):
            for x0 in (0, 1):
                n1 = tables[h, x0 | 2]
                n0 = tables[h, x0]
                eta = a[h] + b * x0
                v -= n1 * eta - (n0 + n1) * np.logaddexp(0.0, eta)
        return v

    f1 = optimize.minimize(nll, np.zeros(S_ + 1), args=(True,), method="BFGS",
                           options=dict(gtol=1e-10))
    f0 = optimize.minimize(nll, np.zeros(S_), args=(False,), method="BFGS",
                           options=dict(gtol=1e-10))
    return f1.x[S_], 2.0 * (f0.fun - f1.fun)


def test_k2_against_logistic_regression_and_mantel_haenszel():
    rng = np.random.default_rng(42)
    for S_ in (2, 3, 6):
        t = _rand_tables(rng, 2, S_, scale=60) + 2
        r = R.g2_stratified(t, 1)
        slope, lrt = _logistic_common(t)
        assert _close(r.theta, slope, 1e-5, 1e-5)        # common log odds ratio
        assert _close(r.g2_common, lrt, 1e-5, 1e-5)
        # Mantel–Haenszel estimate is close to the MLE for large strata
        num = sum(t[h, 3] * t[h, 0] / t[h].sum() for h in range(S_))
        den = sum(t[h, 1] * t[h, 2] / t[h].sum() for h in range(S_))
        assert abs(math.log(num / den) - r.theta) < 0.1 + 0.1 * abs(r.theta)
        # CMH score statistic is close to the LRT under moderate effects
        E = sum(t[h, 2:].sum() * t[h, [1, 3]].sum() / t[h].sum() for h in range(S_))
        V = sum(t[h, 2:].sum() * t[h, :2].sum() * t[h, [1, 3]].sum() * t[h, [0, 2]].sum()
                / (t[h].sum() ** 2 * (t[h].sum() - 1)) for h in range(S_))
        cmh = (sum(t[h, 3] for h in range(S_)) - E) ** 2 / V
        assert abs(cmh - r.g2_common) < 0.15 * max(1.0, r.g2_common)


def _exact_brute(t):
    k = int(math.log2(t.shape[1]))
    s = R.sign_vector(k)
    sup = []
    for c in t:
        lo, hi = -int(c[s < 0].min()), int(c[s > 0].min())
        us = np.arange(lo, hi + 1)
        lp = np.array([-special.gammaln(c - u * s + 1).sum() for u in us])
        p = np.exp(lp - lp.max())
        sup.append((us, p / p.sum()))
    dist = {}
    for combo in itertools.product(*[range(len(u)) for u, _ in sup]):
        T = sum(int(sup[h][0][i]) for h, i in enumerate(combo))
        dist[T] = dist.get(T, 0.0) + float(np.prod([sup[h][1][i] for h, i in enumerate(combo)]))
    p0 = dist[0]
    return math.log10(sum(v for v in dist.values() if v <= p0 * (1 + 1e-7)))


@pytest.mark.parametrize("k", [2, 3])
def test_exact_stratified_against_enumeration(k):
    rng = np.random.default_rng(5 + k)
    for S_ in (2, 3):
        for _ in range(4):
            t = rng.poisson(3, size=(S_, 1 << k)) + (rng.random((S_, 1 << k)) < 0.6)
            if R.stratum_informative(t, 1).sum() < S_:
                continue
            assert _close(R.exact_log10_p_stratified(t, 1), _exact_brute(t), 1e-10, 1e-12)


def test_uninformative_strata_contribute_nothing():
    rng = np.random.default_rng(3)
    base = _rand_tables(rng, 3, 3, scale=40) + 1
    r0 = R.g2_stratified(base, 20)
    junk = np.array([[0] * 8,                       # empty
                     [5, 0, 4, 3, 0, 2, 1, 4],      # tiny (size < 20)
                     [0, 0, 30, 9, 5, 7, 8, 6]])    # unidentifiable (cell 0 is -, cell 1 is +)
    assert not R.stratum_informative(junk, 20).any()
    t = np.vstack([junk[:1], base[:1], junk[1:], base[1:]])
    r1 = R.g2_stratified(t, 20)
    assert r1.n_informative == 3
    for key in ("g2_common", "g2_sum", "g2_het", "theta", "z"):
        assert getattr(r1, key) == getattr(r0, key)
    assert R.exact_log10_p_stratified(t, 20) == R.exact_log10_p_stratified(base, 20)
    # all uninformative: zeros, counted unidentifiable by scans
    rz = R.g2_stratified(junk, 20)
    assert rz.n_informative == 0 and rz.g2_common == rz.g2_sum == rz.z == rz.theta == 0.0
    assert R.exact_log10_p_stratified(junk, 20) == 0.0
    assert R.stratified_score(rz, "sum") == 0.0
    # a one-sided zero is still informative
    assert R.stratum_informative(np.array([[10, 0, 5, 20]]), 1)[0]


def test_chi2_log10_sf_against_scipy():
    for df in (1, 2, 3, 5, 8, 17):
        for x in (0.0, 0.01, 0.5, 3.0, 25.0, 300.0, 1200.0):
            ref = stats.chi2.logsf(x, df) / math.log(10)
            got = R.chi2_log10_sf(x, df)
            assert _close(got, ref, 1e-11, 1e-13), (df, x, got, ref)
            assert _close(core().chi2_log10_sf(x, df), got, 1e-12, 1e-14)
    assert R.chi2_log10_sf(1e6, 4) < -2e5 and math.isfinite(R.chi2_log10_sf(1e6, 4))
    assert R.chi2_log10_sf(5.0, 0) == 0.0


# ---------------------------------------------------------------------------
# C++ statistics, layout and counting against the oracle
# ---------------------------------------------------------------------------
def _cpp_vs_oracle(t, mss):
    C = core()
    t = np.ascontiguousarray(t, dtype=np.int64)
    r = R.g2_stratified(t, mss)
    d = C.g2_stratified(t, mss)
    assert d["n_informative"] == r.n_informative
    assert d["theta_infinite"] == r.theta_infinite
    for key in ("g2_common", "g2_sum", "g2_het"):
        assert _close(d[key], getattr(r, key)), (key, d[key], getattr(r, key), t.tolist())
    # z = sign * sqrt(g2_common): an absolute error e in g2 near 0 is sqrt(e) in z
    assert _close(d["z"], r.z, 1e-9, 1e-6), (d["z"], r.z)
    assert _close(d["theta"], r.theta, 1e-8, 1e-8)
    np.testing.assert_array_equal(d["informative"].astype(bool), r.informative)
    np.testing.assert_allclose(d["g2_strata"], r.g2_strata, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(d["delta_null"], r.delta_null, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(d["delta_common"], r.delta_common, rtol=1e-7, atol=1e-7)
    ub = C.g2_stratified_upper_bound(t, mss, False)
    ubr = C.g2_stratified_upper_bound(t, mss, True)
    cb = C.g2_stratified_common_bound(t, mss)
    tol = 1e-9 * max(1.0, r.g2_sum)
    assert ub >= r.g2_sum - tol and ubr >= r.g2_sum - tol
    assert cb >= r.g2_common - tol and cb <= r.g2_sum + tol
    return t, r


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_cpp_stats_match_oracle(k):
    rng = np.random.default_rng(1000 + k)
    n_exact = 0
    for i in range(40):
        S_ = [1, 2, 3, 5, 8][i % 5]
        t = _rand_tables(rng, k, S_, scale=[0.3, 2, 20, 300][i % 4],
                         zero_frac=0.15 if i % 6 == 5 else 0.0)
        if i % 7 == 3:
            t[rng.integers(S_)] = 0                       # empty stratum
        mss = [0, 1, 20, 60][i % 4]
        t, r = _cpp_vs_oracle(t, mss)
        if k <= 4 and t.sum() <= 4000:
            e_ref = R.exact_log10_p_stratified(t, mss)
            e = core().exact_log10_p_stratified(t, mss)
            assert _close(e, e_ref, 1e-9, 1e-12), (e, e_ref)
            n_exact += 1
    assert n_exact > 5 or k > 4


def test_cpp_degenerate_tables():
    cases = [np.array([[10, 0, 5, 20], [30, 0, 9, 25]]),           # same-direction separation
             np.array([[0, 10, 20, 5], [0, 30, 25, 9]]),
             np.array([[10, 0, 5, 20], [0, 12, 9, 25]]),           # opposite separation
             np.array([[1000, 0, 1, 1000], [5, 7, 6, 4], [3, 3, 3, 3]]),
             np.array([[4, 4, 4, 4], [8, 8, 8, 8]]),               # theta_obs equal
             np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 5, 7, 0]]),  # all uninformative
             np.zeros((8, 8), dtype=np.int64)]
    for t in cases:
        for mss in (0, 1, 10):
            _cpp_vs_oracle(t, mss)


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_cpp_single_stratum_bit_identical(k):
    rng = np.random.default_rng(k)
    C = core()
    for i in range(30):
        t = _rand_tables(rng, k, 1, scale=[1, 10, 500][i % 3], zero_frac=0.1 * (i % 4 == 0))
        g = C.g2(np.ascontiguousarray(t[0]))
        d = C.g2_stratified(t, 0)
        if g[3]:
            assert d["n_informative"] == 0 and d["g2_common"] == 0.0
            continue
        assert d["g2_common"] == g[0] and d["g2_sum"] == g[0] and d["z"] == g[2]
        assert d["g2_het"] == 0.0
        if k <= 4:
            assert C.exact_log10_p_stratified(t, 0) == C.exact_log10_p(np.ascontiguousarray(t[0]))


def _labels(rng, M, S_, empty=()):
    lab = rng.integers(0, S_, M)
    for e in empty:
        lab[lab == e] = (e + 1) % S_
    return lab


@pytest.mark.parametrize("M", [1, 63, 64, 65, 300, 1000])
def test_stratify_bits_layout_and_padding(M):
    rng = np.random.default_rng(M)
    X = (rng.random((M, 7)) < 0.4).astype(np.uint8)
    bm = core().BitMatrix(X)
    S_ = 6
    lab = _labels(rng, M, S_, empty=(2,))
    sb = core().stratify_bits(bm, lab.astype(np.int32), S_, 0)
    sb.validate()
    sizes = np.bincount(lab, minlength=S_)
    np.testing.assert_array_equal(sb.sizes, sizes)
    np.testing.assert_array_equal(sb.n_words, (sizes + 63) // 64)
    np.testing.assert_array_equal(sb.word_off, np.concatenate([[0], np.cumsum(sb.n_words)[:-1]]))
    pos = sb.position
    # every original sample lands inside its stratum's range, in original order
    for h in range(S_):
        p = pos[lab == h]
        assert np.all(np.diff(p) == 1) or p.size <= 1
        if p.size:
            assert p[0] == 64 * sb.word_off[h]
    Y = sb.bits.unpack()
    np.testing.assert_array_equal(Y[pos], X)
    # padding-zero invariant: every bit not holding a sample is zero
    mask = np.ones(Y.shape[0], dtype=bool)
    mask[pos] = False
    assert not Y[mask].any()
    assert sb.bits.padding_is_zero()


def test_validate_rejects_dirty_padding():
    C = core()
    X = np.ones((70, 2), dtype=np.uint8)
    lab = np.zeros(70, dtype=np.int32)
    lab[:5] = 1                       # stratum 0: 65 samples (bits 0..64, padding 65..127)
    sb = C.stratify_bits(C.BitMatrix(X), lab, 2, 0)
    lay = (list(sb.word_off), list(sb.n_words), list(sb.sizes))
    C.validate_strata_layout(sb.bits, *lay)
    Y = sb.bits.unpack()
    Y[100, 1] = 1                     # a padding bit of stratum 0
    with pytest.raises(ValueError, match="padding"):
        C.validate_strata_layout(C.BitMatrix(Y), *lay)
    with pytest.raises(ValueError):
        C.validate_strata_layout(sb.bits, [0, 1], [2, 1], [65, 5])   # overlapping ranges
    with pytest.raises(ValueError):
        C.validate_strata_layout(sb.bits, [0, 2], [2, 2], [65, 5])   # n_words != ceil(size/64)


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_cpp_stratified_tables_match_oracle(k):
    rng = np.random.default_rng(50 + k)
    M = 333
    X = (rng.random((M, 10)) < rng.uniform(0.1, 0.9, 10)).astype(np.uint8)
    for S_ in (1, 3, 8):
        lab = _labels(rng, M, S_, empty=(1,) if S_ > 2 else ())
        sb = core().stratify_bits(core().BitMatrix(X), lab.astype(np.int32), S_, 30)
        for _ in range(4):
            cols = sorted(rng.choice(10, size=k, replace=False).tolist())
            ref = R.stratum_tables(X, cols, lab, S_)
            got = core().cell_tables_stratified(sb, np.array(cols, dtype=np.int64), True)
            np.testing.assert_array_equal(got, ref)
            part = core().cell_tables_stratified(sb, np.array(cols, dtype=np.int64), False)
            keep = ref.sum(axis=1) >= 30
            np.testing.assert_array_equal(part[keep], ref[keep])
            assert not part[~keep].any()


# ---------------------------------------------------------------------------
# Stratified scan vs the brute-force oracle scan
# ---------------------------------------------------------------------------
def _assert_hits_match(res, ref_all, top_k, rtol=1e-9, atol=1e-9):
    """Hits equal the reference's top-K; candidates whose scores tie mathematically (e.g.
    complementary onehot channels) may swap order because C++ and numpy differ in the last
    bits (as in tests/test_scan_cpu.py)."""
    exp = ref_all[:top_k]
    got = res.hits.to_list()
    assert len(got) == len(exp)
    by_rank = {h.rank: h for h in ref_all}
    for rk, l, c, sc in got:
        h = by_rank[rk]
        assert l == h.loci and c == h.columns
        assert _close(sc, h.score, rtol, atol)
    keys = [(-g[3], g[0]) for g in got]
    assert keys == sorted(keys)
    if [g[0] for g in got] == [e.rank for e in exp]:
        return
    for g, e in zip(got, exp):
        assert _close(g[3], e.score, rtol, atol), (g, e)
    cut = exp[-1].score
    present = {g[0] for g in got}
    for h in ref_all:
        if h.score > cut + atol + rtol * abs(cut):
            assert h.rank in present, h
        else:
            break


def _check_scan(ds, X01, topo_native, topo_ref, labels, c, *, top_k=15, mss=10,
                score="common", min_score=None, paths=("fast", "simple")):
    ref = R.brute_force_scan_stratified(X01, topo_ref, labels, top_k=10**9, c=c,
                                        col_valid=ds.col_valid, histogram=True,
                                        min_stratum_size=mss, score=score,
                                        min_score=min_score)
    ref_all = ref.hits
    ref.hits = ref_all[:top_k]
    outs = []
    for path in paths:
        for hist, nt in ((True, 1), (False, 3)):
            r = hgsse.scan(ds, topo_native, top_k=top_k, histogram=hist, strata=labels,
                           min_stratum_size=mss, strata_score=score, path=path,
                           n_threads=nt, annotate=False, min_score=min_score,
                           device="cpu")   # exact oracle histogram, CPU paths
            assert r.n_evaluated == ref.n_evaluated
            assert r.n_skipped_invalid == ref.n_skipped_invalid
            assert r.extra["n_unidentifiable"] == ref.extra["n_unidentifiable"]
            _assert_hits_match(r, ref_all, top_k)
            if hist:
                np.testing.assert_array_equal(r.histogram, ref.histogram)
            outs.append(r)
    for r in outs[1:]:   # identical across paths, thread counts and histogram on/off
        np.testing.assert_array_equal(r.hits.rank, outs[0].hits.rank)
        np.testing.assert_array_equal(r.hits.score, outs[0].hits.score)
    return outs[0]


@pytest.mark.parametrize("k,W", [(2, 6), (3, 5), (4, 5)])
@pytest.mark.parametrize("score", ["common", "sum"])
def test_scan_matches_oracle_window(k, W, score):
    X, bg = S.binary_mixture(240, 22, K=2, fst=0.15, seed=k)
    rng = np.random.default_rng(k)
    labels = bg.extra["labels"] * 2 + rng.integers(0, 2, 240)   # 4 strata
    labels[:6] = 4                                                # a tiny stratum
    ds = hgsse.Dataset.from_numpy(X)
    _check_scan(ds, ds.unpack(), Topology.window(k, W), R.window(k, W), labels, 1,
                score=score)


def test_scan_matches_oracle_split_and_min_score():
    X, bg = S.binary_mixture(200, 26, K=3, fst=0.2, seed=11)
    ds = hgsse.Dataset.from_numpy(X)
    labels = bg.extra["labels"]
    _check_scan(ds, ds.unpack(), Topology.split((2, 1), inner_w=3, gap_min=2, gap_max=6),
                R.split((2, 1), inner_w=3, gap_min=2, gap_max=6), labels, 1, mss=5)
    _check_scan(ds, ds.unpack(), Topology.window(3, 4), R.window(3, 4), labels, 1, mss=5,
                min_score=2.0, top_k=1000)


def test_scan_matches_oracle_onehot_invalid_columns():
    rng = np.random.default_rng(4)
    codes = S.dna_background(150, 9, maf=(0.02, 0.5), seed=4)[0]
    ds = hgsse.Dataset.from_numpy(codes, alphabet="DNA", reduction="onehot", min_maf=0.05,
                                  compact=False)
    assert ds.c == 4 and not ds.col_valid.all()
    labels = np.array(["a", "b", "c"])[rng.integers(0, 3, 150)]
    _, codes_int = np.unique(labels, return_inverse=True)
    for k, W in ((2, 3), (3, 3)):
        _check_scan(ds, ds.unpack(), Topology.window(k, W), R.window(k, W), codes_int,
                    4, mss=5, top_k=12)


@pytest.mark.parametrize("k,W", [(2, 8), (3, 6), (4, 5), (5, 5)])
def test_single_stratum_scan_bit_identical(k, W):
    X, _ = S.binary_ld(300, 40, rho=0.4, seed=k)
    ds = hgsse.Dataset.from_numpy(X)
    topo = Topology.window(k, W)
    for path in ("fast", "simple"):
        for hist in (False, True):
            r0 = hgsse.scan(ds, topo, top_k=25, histogram=hist, path=path, annotate=False,
                            local_null=dict(region_size=10) if hist else None, device="cpu")
            r1 = hgsse.scan(ds, topo, top_k=25, histogram=hist, path=path, annotate=False,
                            local_null=dict(region_size=10) if hist else None,
                            strata=np.full(300, 7), min_stratum_size=0, device="cpu")
            np.testing.assert_array_equal(r0.hits.rank, r1.hits.rank)
            np.testing.assert_array_equal(r0.hits.score, r1.hits.score)
            assert r0.n_evaluated == r1.n_evaluated
            if hist:
                np.testing.assert_array_equal(r0.histogram, r1.histogram)
                np.testing.assert_array_equal(r0.extra["strat_histogram"],
                                              r1.extra["strat_histogram"])
                assert r0.extra["n_unidentifiable"] == r1.extra["n_unidentifiable"]
                assert r0.lambda_gc == r1.lambda_gc


def test_label_and_sample_order_invariance():
    X, bg = S.binary_mixture(260, 30, K=3, fst=0.15, seed=21)
    labels = bg.extra["labels"]
    topo = Topology.window(3, 5)
    ds = hgsse.Dataset.from_numpy(X)
    r0 = hgsse.scan(ds, topo, top_k=30, histogram=True, strata=labels, min_stratum_size=5,
                    device="cpu")
    rng = np.random.default_rng(0)
    perm = rng.permutation(260)
    relabel = np.array(["z", "x", "y"])[labels]      # different codes and order of strata
    ds2 = hgsse.Dataset.from_numpy(X[perm])
    r1 = hgsse.scan(ds2, topo, top_k=30, histogram=True, strata=relabel[perm],
                    min_stratum_size=5, device="cpu")
    np.testing.assert_array_equal(r0.hits.rank, r1.hits.rank)
    np.testing.assert_allclose(r0.hits.score, r1.hits.score, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(r0.histogram, r1.histogram)
    np.testing.assert_allclose(r0.hits.log10_p_exact, r1.hits.log10_p_exact, rtol=1e-10)
    # sample order alone: tables identical, so results are bit-identical
    r2 = hgsse.scan(ds2, topo, top_k=30, histogram=True, strata=labels[perm],
                    min_stratum_size=5)
    np.testing.assert_array_equal(r0.hits.score, r2.hits.score)


def test_bound_skipping_is_exact_and_effective():
    X, bg = S.binary_mixture(500, 120, K=2, fst=0.1, seed=3)
    ds = hgsse.Dataset.from_numpy(X)
    labels = bg.extra["labels"] * 4 + np.random.default_rng(1).integers(0, 4, 500)
    topo = Topology.window(3, 8)
    for score in ("common", "sum"):
        # device="cpu": n_bound_skipped is the CPU engine's counter
        a = hgsse.scan(ds, topo, top_k=20, strata=labels, strata_score=score, annotate=False,
                       device="cpu")
        b = hgsse.scan(ds, topo, top_k=20, strata=labels, strata_score=score, annotate=False,
                       histogram=True, device="cpu")
        np.testing.assert_array_equal(a.hits.rank, b.hits.rank)
        np.testing.assert_array_equal(a.hits.score, b.hits.score)
        assert a.extra["n_bound_skipped"] > a.n_evaluated // 3


# ---------------------------------------------------------------------------
# Python API, annotation, export, nulls
# ---------------------------------------------------------------------------
def test_annotated_hits_and_parquet(tmp_path):
    X, bg = S.binary_mixture(300, 25, K=2, fst=0.1, seed=8)
    ds = hgsse.Dataset.from_numpy(X)
    labels = np.array(["pop_a", "pop_b"])[bg.extra["labels"]]
    topo = Topology.window(3, 4)
    plain = hgsse.scan(ds, topo, top_k=10, histogram=True)
    assert "g2_common" not in plain.hits.column_names and "delta" in plain.hits.column_names
    res = hgsse.scan(ds, topo, top_k=10, histogram=True, strata=labels, strata_tables=True,
                     min_stratum_size=10)
    h = res.hits
    for col in ("g2_common", "theta", "z", "g2_sum", "g2_het", "n_informative", "log10_p_sum",
                "log10_p_het", "log10_p_exact", "log10_p_bonf", "log10_q_bh", "g2_pooled",
                "delta_pooled", "z_pooled", "log10_p_pooled", "strata_table", "strata_g2"):
        assert col in h.column_names, col
    assert "delta" not in h.column_names
    np.testing.assert_array_equal(h.g2, h.g2_common)
    np.testing.assert_array_equal(h.score, h.g2_common)
    Xu = ds.unpack()
    codes = encode_labels(labels)[0]
    for i in range(len(h)):
        t = R.stratum_tables(Xu, h.columns[i], codes, 2)
        np.testing.assert_array_equal(h.strata_table[i], t)
        np.testing.assert_array_equal(h.table[i], t.sum(axis=0))
        r = R.g2_stratified(t, 10)
        assert _close(h.g2_common[i], r.g2_common) and _close(h.z[i], r.z)
        assert _close(h.log10_p[i], R.asymptotic_log10_p(r.g2_common))
        assert _close(h.log10_p_sum[i], R.chi2_log10_sf(r.g2_sum, r.n_informative))
        assert _close(h.log10_p_exact[i], R.exact_log10_p_stratified(t, 10), 1e-9, 1e-12)
        assert _close(h.g2_pooled[i], R.g2(t.sum(axis=0)).g2)
    assert h.meta["sample_strata"]["sizes"] == [int(x) for x in np.bincount(codes)]
    assert h.meta["sample_strata"]["names"] == ["pop_a", "pop_b"]
    assert h.meta["scan_args"]["strata_score"] == "common"
    p = tmp_path / "s.parquet"
    res.to_parquet(p)
    from hgsse.hits import read_parquet
    tbl, meta = read_parquet(p)
    assert meta["sample_strata"]["sizes"] == h.meta["sample_strata"]["sizes"]
    assert tbl.column("g2_common").to_pylist() == list(h.g2_common)
    assert len(tbl.column("strata_table")[0]) == 2 * 8
    # default: no per-stratum columns in the export
    res2 = hgsse.scan(ds, topo, top_k=10, strata=labels, min_stratum_size=10)
    assert "strata_table" not in res2.hits.column_names


def test_sum_score_ranking():
    X, bg = S.binary_mixture(300, 25, K=2, fst=0.1, seed=9)
    ds = hgsse.Dataset.from_numpy(X)
    res = hgsse.scan(ds, Topology.window(2, 6), top_k=8, strata=bg.extra["labels"],
                     strata_score="sum", min_stratum_size=10)
    np.testing.assert_allclose(res.hits.score, -res.hits.log10_p_sum, rtol=1e-12, atol=1e-12)
    assert np.all(np.diff(res.hits.score) <= 0)
    assert not res.hits.bh_exact.any()


def test_errors_and_labels():
    X, _ = S.binary_iid(100, 10, seed=1)
    ds = hgsse.Dataset.from_numpy(X)
    topo = Topology.window(2, 3)
    lab = np.arange(100) % 2
    with pytest.raises(ValueError):
        hgsse.scan(ds, topo, metric="coinfo", strata=lab)
    # M6b: sample strata run on the GPU too (identity: tests/test_strata_gpu.py); without a
    # usable device the GPU front end raises as for any scan.
    from hgsse.scan_cuda import cuda_usable
    if cuda_usable():
        g = hgsse.scan(ds, topo, top_k=5, device="cuda", strata=lab, annotate=False)
        np.testing.assert_array_equal(
            g.hits.score, hgsse.scan(ds, topo, top_k=5, strata=lab, annotate=False).hits.score)
    else:
        with pytest.raises((NotImplementedError, RuntimeError)):
            hgsse.scan(ds, topo, device="cuda", strata=lab)
    with pytest.raises(ValueError):
        hgsse.scan(ds, topo, strata=lab[:-1])
    with pytest.raises(ValueError):
        hgsse.scan(ds, topo, strata=np.where(lab == 0, np.nan, 1.0))
    with pytest.raises(ValueError):
        hgsse.scan(ds, topo, strata=lab, strata_score="max")
    with pytest.raises(ValueError):
        hgsse.scan(ds, topo, min_stratum_size=5)
    with pytest.raises(ValueError):
        encode_labels(np.arange(2000))
    with pytest.raises(ValueError):
        core().stratify_bits(ds.bits, np.full(100, 3, np.int32), 2, 0)
    # integer, float-integral, string and object labels encode alike
    a = hgsse.scan(ds, topo, top_k=5, strata=lab, annotate=False)
    for alt in (lab.astype(float), np.array(["p", "q"])[lab], np.array(["p", "q"], object)[lab]):
        b = hgsse.scan(ds, topo, top_k=5, strata=alt, annotate=False)
        np.testing.assert_array_equal(a.hits.score, b.hits.score)
    # a prebuilt SampleStrata is accepted
    ss = SampleStrata.from_labels(lab, ds.bits)
    c = hgsse.scan(ds, topo, top_k=5, strata=ss, annotate=False)
    np.testing.assert_array_equal(a.hits.score, c.hits.score)


def test_permute_within_strata():
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 4, 500)
    perm = permute_within(codes, rng)
    assert sorted(perm.tolist()) == list(range(500))
    np.testing.assert_array_equal(codes[perm], codes)
    assert (perm != np.arange(500)).mean() > 0.5


def test_block_permute_and_local_null_with_strata():
    X, bg = S.binary_mixture(300, 60, K=2, fst=0.1, seed=5)
    ds = hgsse.Dataset.from_numpy(X)
    labels = bg.extra["labels"]
    topo = Topology.split((2, 1), inner_w=3, gap_min=5, gap_max=10)
    res = hgsse.scan(ds, topo, top_k=20, strata=labels, null="block_permute",
                     n_permutations=2, local_null=dict(region_size=10, min_count=50))
    pn = res.permutation_null
    assert pn.n_evaluated == res.n_evaluated and len(pn.tails) == 2
    assert "efdr" in res.hits.column_names and "log10_p_local" in res.hits.column_names
    # the stratified histogram sums to the global histogram
    np.testing.assert_array_equal(res.extra["strat_histogram"].sum(axis=(0, 1, 2)),
                                  res.histogram)
    assert res.local_null.unidentifiable.sum() == res.extra["n_unidentifiable"]
    # the permutation replicates are stratified scans: scores are g2_common values
    from hgsse.calibrate import block_permute_null
    pn2 = block_permute_null(ds, topo, n_permutations=1, top_k=5, seed=1,
                             sample_strata=labels)
    pn3 = block_permute_null(ds, topo, n_permutations=1, top_k=5, seed=1,
                             sample_strata=labels)
    np.testing.assert_array_equal(pn2.tails[0], pn3.tails[0])


# ---------------------------------------------------------------------------
# M6 gate: 2-population mixture (the M4 settings of tests/test_calibrate.py)
# ---------------------------------------------------------------------------
WIN = {2: 20, 3: 10}


def _mixture_fwer(n, k, fst, seed, M=1000, L=300):
    rng = np.random.default_rng(seed)
    a = math.log10(0.05)
    cnt = dict(plain=0, local=0, asym=0, exact=0, sum=0)
    lam, lam0 = [], []
    for _ in range(n):
        X, bg = S.binary_mixture(M, L, K=2, fst=fst, maf=(0.05, 0.5), seed=rng)
        ds = hgsse.Dataset.from_numpy(X)
        topo = Topology.window(k, WIN[k])
        r0 = hgsse.scan(ds, topo, top_k=100, local_null=True, exact_p=False)
        r = hgsse.scan(ds, topo, top_k=100, histogram=True, strata=bg.extra["labels"])
        rs = hgsse.scan(ds, topo, top_k=100, strata=bg.extra["labels"], strata_score="sum",
                        exact_p=False)
        cnt["plain"] += bool((r0.hits.log10_p_bonf <= a).any())
        cnt["local"] += bool((r0.hits.log10_p_local_bonf <= a).any())
        cnt["asym"] += bool((r.hits.log10_p_bonf <= a).any())
        cnt["exact"] += bool((r.hits.log10_p_exact_bonf <= a).any())
        cnt["sum"] += bool((rs.hits.log10_p_sum + math.log10(rs.n_evaluated) <= a).any())
        lam.append(r.lambda_gc)
        lam0.append(r0.lambda_gc)
    return cnt, float(np.mean(lam)), float(np.mean(lam0))


def _binom_upper(n, p=0.05, q=0.999):
    return int(stats.binom.ppf(q, n, p))


@pytest.mark.parametrize("k", [2, 3])
def test_mixture_gate_true_labels_restore_fwer(k):
    """Site-side local null leaves Bonferroni false positives in most structured datasets;
    the true population labels as sample strata bring the family-wise rate back to ~5 %
    (asymptotic common p and exact p; also the sum rule), and lambda_gc back to ~1."""
    n = 30
    cnt, lam, lam0 = _mixture_fwer(n, k, 0.2, seed=600 + k)
    ub = _binom_upper(n)
    assert cnt["local"] >= n // 2, cnt                 # the M4 failure being fixed
    assert cnt["asym"] <= ub and cnt["exact"] <= ub and cnt["sum"] <= ub, cnt
    assert abs(lam - 1.0) < 0.15, (lam, lam0)
    assert lam0 > lam


@pytest.mark.slow
@pytest.mark.parametrize("k,fst", [(2, 0.1), (2, 0.2), (3, 0.1), (3, 0.2)])
def test_mixture_gate_slow(k, fst):
    """200 datasets per cell. Measured (seeds differ): k = 2: asymptotic common 5.0-5.5 %,
    exact 4.5-5.0 %, sum 6-8 % (site-side local null 86-88 %). k = 3: exact 2-3 %, sum
    5.5-8 %, but the asymptotic common p 5.5-10.5 % (Fst 0.1, MAF >= 0.05; the same scan
    without structure gives 5-7 %): within-stratum tables are sparser (M/2 samples, and
    population frequencies are clipped at 0.01), so χ²₁ is mildly anti-conservative there —
    use the exact p with strata at k >= 3 and low MAF."""
    n = 200
    cnt, lam, lam0 = _mixture_fwer(n, k, fst, seed=700 + k + int(100 * fst))
    ub = _binom_upper(n)
    assert cnt["exact"] <= ub and cnt["sum"] <= ub, cnt
    assert cnt["asym"] <= (ub if k == 2 else int(0.13 * n)), cnt
    assert cnt["local"] >= n // 2 or k == 3, cnt
    assert abs(lam - 1.0) < 0.12, (lam, lam0)


# ---------------------------------------------------------------------------
# Power (direction only; the full table is bench/power_strata.py)
# ---------------------------------------------------------------------------
def test_power_direction():
    """Random (uninformative) strata cost power under the common rule; when the signal is
    confined to one of 4 strata the sum rule beats the common rule."""
    rng = np.random.default_rng(12)
    M, k = 1200, 3
    X, _ = S.binary_iid(M, 12, maf=(0.3, 0.5), seed=rng)
    loci = [3, 5, 6]
    strata = rng.integers(0, 4, M)
    Xp, _ = S.plant_xor(X, loci, 0.12, rng=rng)
    cols = loci
    t_all = R.stratum_tables(Xp, cols, strata, 4)
    pooled = R.g2(t_all.sum(axis=0))
    r = R.g2_stratified(t_all, 20)
    assert r.g2_common < pooled.g2 * 1.05 and r.g2_common > 0.6 * pooled.g2
    # signal only in stratum 0
    Xo = X.copy()
    idx = np.flatnonzero(strata == 0)
    sub, _ = S.plant_xor(X[idx], loci, 0.3, rng=rng, on_infeasible="clip")
    Xo[idx] = sub
    t1 = R.stratum_tables(Xo, cols, strata, 4)
    r1 = R.g2_stratified(t1, 20)
    p = R.stratified_log10_p(r1)
    assert p["sum"] < p["common"]
    assert p["het"] < math.log10(0.05)
