"""M11: tilted exact stratified p; conditional score, mfc and the sparse-strata flag."""

import math
import warnings

import numpy as np
import pytest

import hgsse
from hgsse import reference as R
from hgsse import synth as S
from hgsse._native import core
from hgsse.strata import (SPARSE_MFC, SampleStrata, StrataWarning, sparse_strata_columns,
                          sparse_strata_message)
from hgsse.topology import Topology

C = core()


def _tables(rng, k=None, S_=None, Mh=None, base=None, effect=None):
    k = int(rng.integers(2, 7)) if k is None else k
    S_ = int(rng.choice([2, 3, 5, 10, 30])) if S_ is None else S_
    base = float(rng.choice([0.5, 0.2, 0.05])) if base is None else base
    Mh = int(rng.choice([25, 80, 300, 1000])) if Mh is None else Mh
    effect = str(rng.choice(["null", "null", "mid", "strong", "extreme"])) if effect is None else effect
    x = np.arange(1 << k)
    bits = (x[:, None] >> np.arange(k - 1, -1, -1)[None, :]) & 1
    s = R.sign_vector(k).astype(np.int64)
    out = []
    for _ in range(S_):
        n = max(5, int(Mh * rng.uniform(0.4, 1.6)))
        ph = np.clip(base * rng.uniform(0.6, 1.4, size=k), 0.005, 0.995)
        pr = np.prod(np.where(bits == 1, ph, 1 - ph), axis=1)
        t = rng.multinomial(n, pr).astype(np.int64)
        if effect != "null":
            frac = dict(mid=0.08, strong=0.3, extreme=1.0)[effect]
            u = min(int(t[s < 0].min()), int(round(frac * n / (1 << k) + 0.5)))
            t = t + u * s
        out.append(t)
    return np.stack(out)


# ---------------------------------------------------------------------------
# Part 1: tilted exact p
# ---------------------------------------------------------------------------
def test_tilted_matches_convolution_random():
    rng = np.random.default_rng(1)
    n = 0
    lps = []
    while n < 150:
        T = _tables(rng)
        d = C.exact_stratified_detail(T, 20, "auto")
        if d["method"] == "closed" or d["pair_terms"] > 3e6:
            continue
        n += 1
        a = C.exact_log10_p_stratified(T, 20, "convolution")
        b = C.exact_stratified_detail(T, 20, "tilted")
        assert b["method"] == "tilted" and not b["fallback"]
        assert 0.0 <= b["error_bound"] <= C.EXACT_TILTED_MAX_LN_ERROR
        assert abs(a - b["log10_p"]) <= 1e-9, (a, b, T.tolist())
        lps.append(a)
    assert min(lps) < -308       # the underflow regime is covered
    assert max(lps) > -0.5


def test_tilted_matches_reference_small():
    rng = np.random.default_rng(2)
    n = 0
    while n < 40:
        T = _tables(rng, S_=int(rng.choice([2, 3, 4])), Mh=int(rng.choice([25, 60, 150])))
        if R.stratum_informative(T, 20).sum() < 2:
            continue
        n += 1
        assert abs(C.exact_log10_p_stratified(T, 20, "tilted")
                   - R.exact_log10_p_stratified(T, 20)) <= 1e-9


@pytest.mark.parametrize("k,S_,Mh", [(2, 2, 8000), (2, 6, 4000), (3, 4, 12000), (4, 3, 40000)])
def test_auto_switch(k, S_, Mh):
    rng = np.random.default_rng(k * 10 + S_)
    T = _tables(rng, k=k, S_=S_, Mh=Mh, base=0.5, effect="mid")
    d = C.exact_stratified_detail(T, 20, "auto")
    assert d["pair_terms"] > C.EXACT_TILTED_SWITCH_PAIRS
    assert d["method"] == "tilted"
    assert C.exact_log10_p_stratified(T, 20) == d["log10_p"]
    # below the switch the automatic choice is the convolution, bit for bit
    small = _tables(rng, k=k, S_=2, Mh=60, base=0.3)
    ds = C.exact_stratified_detail(small, 20, "auto")
    if ds["method"] != "closed":
        assert ds["pair_terms"] <= C.EXACT_TILTED_SWITCH_PAIRS and ds["method"] == "convolution"
        assert ds["log10_p"] == C.exact_log10_p_stratified(small, 20, "convolution")
    # a lower switch sends the same table to the tilted computation
    lo = C.exact_stratified_detail(T, 20, "auto", switch_pairs=0.0)
    assert lo["method"] == "tilted" and lo["log10_p"] == d["log10_p"]


def test_tilted_large_against_linear_space():
    """M = 3e5 balanced (the convolution would take seconds): an independent numpy
    linear-space convolution of the per-stratum pmfs agrees."""
    rng = np.random.default_rng(3)
    T = _tables(rng, k=2, S_=3, Mh=100000, base=0.5, effect="null")
    s = R.sign_vector(2)
    t0 = 0
    dist = np.ones(1)
    for h in range(3):
        ulo, lp = R._log_pmf_stratum(T[h], s)
        lp = lp - lp.max()
        keep = np.flatnonzero(lp >= -120)
        dist = np.convolve(dist, np.exp(lp[keep[0]:keep[-1] + 1]))
        t0 += ulo + keep[0]
    i0 = -t0
    sel = dist <= dist[i0] * (1 + 1e-7)
    lin = math.log10(dist[sel].sum() / dist.sum())
    d = C.exact_stratified_detail(T, 20)
    assert d["method"] == "tilted"
    assert abs(d["log10_p"] - lin) < 1e-8


def test_tilted_many_strata():
    rng = np.random.default_rng(4)
    for k, Mh, eff in ((2, 20, "null"), (2, 20, "mid"), (3, 50, "null")):
        T = _tables(rng, k=k, S_=1500, Mh=Mh, base=0.4, effect=eff)
        a = C.exact_log10_p_stratified(T, 20, "convolution")
        b = C.exact_stratified_detail(T, 20, "tilted")
        assert not b["fallback"] and abs(a - b["log10_p"]) <= 1e-9


def test_tilted_edges():
    s2 = R.sign_vector(2).astype(np.int64)
    # observed point at the support end in every stratum (one-sided zeros): p = P(0)
    T = np.array([[0, 30, 30, 40], [0, 25, 35, 45], [0, 50, 40, 60]], np.int64)
    for t in T:
        assert (t[s2 > 0].min() == 0) or (t[s2 < 0].min() == 0)
    a = C.exact_log10_p_stratified(T, 20, "convolution")
    b = C.exact_log10_p_stratified(T, 20, "tilted")
    assert abs(a - b) <= 1e-9
    # p = 1 (the observed point is the mode) and uninformative strata are left out
    T = np.array([[25, 25, 25, 25], [10, 10, 10, 10], [0, 0, 0, 5], [30, 30, 30, 30]], np.int64)
    assert C.exact_log10_p_stratified(T, 20, "tilted") == C.exact_log10_p_stratified(T, 20) == 0.0
    # one informative stratum: the unstratified exact p (closed)
    T1 = np.array([[30, 10, 12, 40], [0, 0, 0, 3]], np.int64)
    d = C.exact_stratified_detail(T1, 20, "tilted")
    assert d["method"] == "closed" and d["log10_p"] == C.exact_log10_p(T1[0])
    with pytest.raises(ValueError):
        C.exact_log10_p_stratified(T, 20, "fast")


def test_exact_counters():
    C.reset_exact_stratified_counters()
    rng = np.random.default_rng(5)
    T = _tables(rng, k=2, S_=3, Mh=5000, base=0.5, effect="null")
    C.exact_log10_p_stratified(T, 20)
    C.exact_log10_p_stratified(T, 20, "convolution")
    c = C.exact_stratified_counters()
    assert c["tilted"] == 1 and c["convolution"] == 1 and c["fallback"] == 0


# ---------------------------------------------------------------------------
# Part 2: conditional score, mfc, sparse flag
# ---------------------------------------------------------------------------
def test_score_matches_reference():
    rng = np.random.default_rng(6)
    for _ in range(60):
        T = _tables(rng, k=int(rng.integers(2, 6)), S_=int(rng.choice([1, 2, 5, 12])),
                    Mh=int(rng.choice([25, 60, 200])))
        e = C.conditional_score_stratified(T, 20)
        r = R.conditional_score_stratified(T, 20)
        assert e["n_informative"] == r["n_informative"]
        assert abs(e["z"] - r["z"]) <= 1e-9 and abs(e["log10_p"] - r["log10_p"]) <= 1e-9
        assert abs(e["sum_var"] - r["sum_var"]) <= 1e-9 * max(1.0, r["sum_var"])


def test_score_is_cmh_at_k2():
    """At k = 2 the conditional score is the Cochran-Mantel-Haenszel statistic (no continuity
    correction): sum (a - E a) / sqrt(sum Var a) with hypergeometric moments of the cell
    with s = +1 that grows with u = -shift... sign: z > 0 for a positive log odds ratio."""
    rng = np.random.default_rng(7)
    for _ in range(20):
        T = _tables(rng, k=2, S_=4, Mh=80, base=0.4)
        num = var = 0.0
        for t in T:
            n00, n10, n01, n11 = (float(v) for v in t)   # cell index bit j = site j
            n = t.sum()
            if n < 20:
                continue
            r1, c1 = n11 + n10, n11 + n01                  # site 0 = 1 row, site 1 = 1 column
            e = r1 * c1 / n
            v = r1 * (n - r1) * c1 * (n - c1) / (n * n * (n - 1))
            num += n11 - e
            var += v
        z = C.conditional_score_stratified(T, 20)["z"]
        assert abs(z - num / math.sqrt(var)) <= 1e-9 * max(1.0, abs(z))
        th = C.g2_stratified(T, 20)["theta"]
        assert np.sign(z) == np.sign(th) or abs(z) < 1e-12


def test_mfc_matches_reference():
    rng = np.random.default_rng(8)
    for _ in range(30):
        T = _tables(rng, k=int(rng.integers(2, 5)), S_=5, Mh=40)
        g = C.g2_stratified(T, 20)
        sa_like = None  # noqa: F841
        mfc_ref = R.mean_min_fitted_cell(T, 20)
        inf = g["informative"].astype(bool)
        if not inf.any():
            assert mfc_ref == 0.0
            continue
        s = R.sign_vector(int(T.shape[1]).bit_length() - 1)
        fit = T[inf] - g["delta_null"][inf][:, None] * s[None, :]
        assert abs(fit.min(axis=1).mean() - mfc_ref) <= 1e-9


def _thin_scan(k, n_strata=8, M=400, seed=3, **kw):
    X, bg = S.binary_mixture(M, 30, K=n_strata, fst=0.1, seed=seed)
    ds = hgsse.Dataset.from_numpy(X)
    return ds, bg.extra["labels"], hgsse.scan(ds, Topology.window(k, 6), top_k=20,
                                              strata=bg.extra["labels"], min_stratum_size=10,
                                              strata_tables=True, **kw)


def test_hit_columns_and_warning():
    with pytest.warns(StrataWarning, match="sparse strata") as rec:
        ds, lab, res = _thin_scan(3)
    assert sum("sparse strata" in str(w.message) for w in rec) == 1   # one summary warning
    h = res.hits
    for col in ("z_score", "log10_p_score", "mfc", "sparse_strata"):
        assert col in h.column_names
    ninf = np.asarray(h.n_informative)
    for i in range(len(h)):
        t = h.strata_table[i]
        r = R.conditional_score_stratified(t, 10)
        assert abs(h.z_score[i] - r["z"]) <= 1e-9
        if ninf[i] >= 3:
            assert abs(h.log10_p_score[i] - r["log10_p"]) <= 1e-9
        elif ninf[i] > 0:
            assert np.isnan(h.log10_p_score[i])
        assert abs(h.mfc[i] - R.mean_min_fitted_cell(t, 10)) <= 1e-9
    np.testing.assert_array_equal(h.sparse_strata, (np.asarray(h.mfc) < SPARSE_MFC) & (ninf > 0))
    assert h.meta["sample_strata"]["n_sparse_strata"] == int(h.sparse_strata.sum())
    em = h.meta["sample_strata"]["exact_methods"]
    assert sum(em.values()) == len(h)
    # exported
    tbl = h.to_arrow()
    assert tbl.column("sparse_strata").to_pylist() == list(map(bool, h.sparse_strata))


def test_no_flag_at_k2_and_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", StrataWarning)
        ds, lab, res = _thin_scan(2)
    assert not res.hits.sparse_strata.any()


def test_sparse_columns_rules():
    sa = dict(n_informative=np.array([0, 1, 2, 3, 12]), z_score=np.array([0.0, 1.0, -2.0, 3.0, 0.5]),
              log10_p_score=np.array([0.0, -0.5, -1.3, -2.5, -0.2]),
              mfc=np.array([0.0, 0.5, 4.0, 2.9, 3.0]))
    c3 = sparse_strata_columns(sa, 3)
    assert c3["log10_p_score"][0] == 0.0 and np.isnan(c3["log10_p_score"][1:3]).all()
    assert c3["log10_p_score"][3] == -2.5
    np.testing.assert_array_equal(c3["sparse_strata"], [False, True, False, True, False])
    assert not sparse_strata_columns(sa, 2)["sparse_strata"].any()
    assert sparse_strata_message(0, 10, 3) is None
    assert sparse_strata_message(1, 100, 3) is None
    assert "10 of 100" in sparse_strata_message(10, 100, 3)


def test_existing_columns_unchanged_by_score():
    """The new columns are additive: every pre-M11 column equals a recomputation from the
    reference (as test_strata checks) and the exact p equals the convolution below the
    switch."""
    ds, lab, res = _thin_scan(3, n_strata=4, M=300, seed=9)
    h = res.hits
    for i in range(len(h)):
        t = h.strata_table[i]
        r = R.g2_stratified(t, 10)
        assert abs(h.g2_common[i] - r.g2_common) <= 1e-9 * max(1.0, r.g2_common)
        assert h.log10_p_exact[i] == C.exact_log10_p_stratified(t, 10, "convolution")


def test_tuner_sparse_fraction():
    X, bg = S.binary_mixture(400, 30, K=8, fst=0.1, seed=3)
    ds = hgsse.Dataset.from_numpy(X)
    lab = bg.extra["labels"]
    e3 = hgsse.tuner.testable_fraction(ds, Topology.window(3, 6), strata=lab, min_stratum_size=10)
    assert 0.0 <= e3.sparse_strata_fraction <= 1.0 and e3.sparse_strata_fraction > 0.5
    e2 = hgsse.tuner.testable_fraction(ds, Topology.window(2, 6), strata=lab, min_stratum_size=10)
    assert e2.sparse_strata_fraction == 0.0
    e0 = hgsse.tuner.testable_fraction(ds, Topology.window(3, 6))
    assert math.isnan(e0.sparse_strata_fraction)
    assert "sparse_strata_fraction" in e3.to_dict()
    ss = SampleStrata.from_labels(lab, ds.bits, min_stratum_size=10)
    assert ss.n_strata == 8
