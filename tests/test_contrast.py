"""M9: group contrast (plan §18): does a k-way term differ between groups of samples?

Oracle (hgsse.reference.g2_contrast) against independent fits (IRLS log-linear models of the
two nested models) and the strata heterogeneity statistic; the C++ statistic and exact p
against the oracle; the contrast CPU scan (both paths, strata, complete-case) against the
brute-force contrast scan; Python API, errors and annotation; invariances; and the synthetic
gates (calibration with shared k-way terms, power, differing lower-order structure,
confounded group x stratum design).
"""

import math

import numpy as np
import pytest
from scipy import stats

import hgsse
from hgsse import reference as R
from hgsse import synth as S
from hgsse._native import core
from hgsse.contrast import ContrastStrata, build_contrast
from hgsse.topology import Topology


def _close(a, b, rel=1e-8, abs_=1e-8):
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))


def _rand_tables(rng, k, n, scale=None, zero_frac=0.0):
    sc = rng.uniform(0.5, 300) if scale is None else scale
    t = rng.poisson(sc * rng.gamma(2.0, 1.0, size=(n, 1 << k))).astype(np.int64)
    if zero_frac:
        t[rng.random(t.shape) < zero_frac] = 0
    return t


# ---------------------------------------------------------------------------
# Oracle and C++ statistic
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("G,cells_per_group", [(2, 1), (2, 3), (3, 1), (3, 2)])
def test_oracle_matches_loglinear_irls(k, G, cells_per_group):
    """g2_contrast = dev(null) - dev(alt) of the two nested Poisson log-linear models."""
    rng = np.random.default_rng(100 * k + 10 * G + cells_per_group)
    groups = np.repeat(np.arange(G), cells_per_group)
    for _ in range(6):
        t = _rand_tables(rng, k, groups.size, scale=rng.uniform(5, 200)) + 1   # positive cells
        r = R.g2_contrast(t, groups, G, 0)
        ll = R.g2_contrast_loglinear(t, groups, G, 0)
        assert r.df == ll["df"] == G - 1
        assert _close(r.g2_contrast, ll["g2_contrast"], rel=1e-7, abs_=1e-7)
        np.testing.assert_allclose(r.theta, ll["theta"], rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("k", [2, 3, 5])
def test_unstratified_contrast_is_g2_het(k):
    rng = np.random.default_rng(k)
    for G in (2, 3, 5):
        for _ in range(5):
            t = _rand_tables(rng, k, G, zero_frac=0.05)
            r = R.g2_contrast(t, np.arange(G), G, 0)
            h = R.g2_stratified(t, 0)
            if h.n_informative >= 2:
                assert _close(r.g2_contrast, h.g2_het, rel=1e-12, abs_=1e-12)
                assert r.df == h.n_informative - 1
            else:
                assert r.g2_contrast == 0.0 and r.df == 0


@pytest.mark.parametrize("k", [2, 3, 4, 6])
def test_cpp_matches_oracle(k):
    """C++ ContrastSolver against the oracle: random groups/cells, left-out cells, zeros,
    small cells, separation (theta = +-inf)."""
    rng = np.random.default_rng(7 + k)
    for i in range(40):
        G = int(rng.integers(2, 5))
        n = int(rng.integers(G, 3 * G + 1))
        groups = np.concatenate([np.arange(G), rng.integers(-1, G, n - G)]).astype(np.int32)
        rng.shuffle(groups)
        t = _rand_tables(rng, k, n, scale=[0.8, 4, 30, 400][i % 4],
                         zero_frac=[0.0, 0.1, 0.3][i % 3])
        mins = int(rng.choice([0, 10, 30]))
        a = core().g2_contrast(t, groups, G, mins)
        r = R.g2_contrast(t, groups, G, mins)
        assert a["df"] == r.df and a["n_groups_informative"] == r.n_groups_informative
        assert _close(a["g2_contrast"], r.g2_contrast, rel=1e-7, abs_=1e-7), (a, r)
        assert _close(a["z"], r.z, rel=1e-6, abs_=1e-6)
        for g in range(G):
            assert _close(a["theta"][g], r.theta[g], rel=1e-7, abs_=1e-7)
            assert _close(a["g2"][g], r.g2[g], rel=1e-7, abs_=1e-7)
        np.testing.assert_array_equal(a["n_informative"], r.n_informative)
        if G == 2:
            assert _close(a["theta_diff"], r.theta_diff, rel=1e-7, abs_=1e-7)
        exp = t[groups >= 0]
        gt = np.stack([t[groups == g].sum(axis=0) for g in range(G)])
        np.testing.assert_array_equal(a["group_table"], gt)
        assert a["n_cells_informative"] == int(R.stratum_informative(exp, mins).sum())


def test_untestable_and_separation_conventions():
    k = 3
    s = R.sign_vector(k)
    good = np.array([30, 25, 20, 40, 22, 35, 28, 31])
    unid = good.copy()
    unid[np.flatnonzero(s > 0)[0]] = 0
    unid[np.flatnonzero(s < 0)[0]] = 0          # both sign classes have a zero
    r = R.g2_contrast(np.stack([good, unid]), [0, 1], 2, 0)
    assert r.df == 0 and r.g2_contrast == 0.0 and r.n_groups_informative == 1
    assert math.isnan(r.theta[1]) and math.isnan(r.theta_diff) and r.z == 0.0
    a = core().g2_contrast(np.stack([good, unid]), np.array([0, 1], np.int32), 2, 0)
    assert a["df"] == 0 and a["g2_contrast"] == 0.0
    # one-sided zeros in one group: theta_1 = +inf, finite contrast, positive z
    sep = good.copy()
    sep[np.flatnonzero(s < 0)[0]] = 0
    r = R.g2_contrast(np.stack([good, sep]), [0, 1], 2, 0)
    assert r.theta[1] == math.inf and r.theta_diff == math.inf and r.z > 0
    a = core().g2_contrast(np.stack([good, sep]), np.array([0, 1], np.int32), 2, 0)
    assert a["theta"][1] == math.inf and _close(a["g2_contrast"], r.g2_contrast)
    # both separated the same way: no contrast
    r = R.g2_contrast(np.stack([sep, sep]), [0, 1], 2, 0)
    assert r.g2_contrast == 0.0 and r.z == 0.0 and r.df == 1


@pytest.mark.parametrize("k", [2, 3, 4])
def test_exact_p_matches_oracle_and_convolution_pieces(k):
    """C++ exact == oracle; the oracle equals the pairing of the per-table conditional
    distributions used by the stratified convolution (u_0 = u, u_1 = -u)."""
    rng = np.random.default_rng(30 + k)
    s = R.sign_vector(k)
    for i in range(20):
        t = _rand_tables(rng, k, 2, scale=[2, 8, 25, 60][i % 4], zero_frac=0.05 * (i % 2))
        e = R.exact_log10_p_contrast(t[0], t[1], 0)
        assert _close(core().exact_log10_p_contrast2(t[0], t[1], 0), e, rel=1e-9, abs_=1e-12)
        inf = R.stratum_informative(t, 0)
        if not inf.all():
            assert e == 0.0
            continue
        lo0, lp0 = R._log_pmf_stratum(t[0], s)
        lo1, lp1 = R._log_pmf_stratum(t[1], s)
        hi0, hi1 = lo0 + lp0.size - 1, lo1 + lp1.size - 1
        us = np.arange(max(lo0, -hi1), min(hi0, -lo1) + 1)
        lp = lp0[us - lo0] + lp1[-us - lo1]
        ref = lp[us == 0][0]
        sel = lp <= ref + math.log1p(1e-7)
        from scipy import special
        p = (special.logsumexp(lp[sel]) - special.logsumexp(lp)) / math.log(10)
        assert _close(min(0.0, p), e, rel=1e-9, abs_=1e-12)


def test_exact_p_controls_size():
    """Under H0 (same k-way term, different margins and sizes, sparse) the exact test is
    not anti-conservative and the asymptotic p is roughly calibrated."""
    k = 3
    rng = np.random.default_rng(5)
    p0 = S.block_loglinear_probs(k, 1.0, [0.3, -0.8, 0.5], [[0, .4, -.2], [0, 0, .6], [0, 0, 0]])
    p1 = S.block_loglinear_probs(k, 1.0, [-0.5, 0.2, -1.0], [[0, -.3, .5], [0, 0, .1], [0, 0, 0]])
    ex, asy = [], []
    for _ in range(1500):
        t0 = rng.multinomial(300, p0)
        t1 = rng.multinomial(60, p1)
        ex.append(R.exact_log10_p_contrast(t0, t1, 0))
        asy.append(R.contrast_log10_p(R.g2_contrast(np.stack([t0, t1]), [0, 1], 2, 0)))
    ex, asy = 10 ** np.array(ex), 10 ** np.array(asy)
    for a in (0.05, 0.01):
        # binomial MC error at n = 1500: sd(0.05) ~ 0.0056
        assert np.mean(ex <= a) <= a + 3 * math.sqrt(a * (1 - a) / ex.size)
        assert np.mean(asy <= a) <= 2.0 * a + 0.01


# ---------------------------------------------------------------------------
# Scan against the brute-force oracle
# ---------------------------------------------------------------------------
def _assert_hits(r, ref_hits, top_k, rel=1e-7):
    got = list(zip(r.hits.rank.tolist(), r.hits.score.tolist()))
    exp = [(h.rank, h.score) for h in ref_hits[:top_k]]
    assert len(got) == len(exp)
    if [g[0] for g in got] == [e[0] for e in exp]:
        for g, e in zip(got, exp):
            assert _close(g[1], e[1], rel=rel, abs_=rel)
        return
    # ties / near-ties at the cut: scores must agree position by position
    for g, e in zip(got, exp):
        assert _close(g[1], e[1], rel=rel, abs_=rel), (got, exp)


def _check_scan(ds, X01, topo, topo_ref, groups, strata=None, *, top_k=12, mss=None,
                mgs=None, min_score=None, P=None, c=1, paths=("fast", "simple")):
    G = int(np.max(groups)) + 1
    min_size = (mss if strata is not None else mgs)
    min_size = 20 if min_size is None else min_size
    ref = R.brute_force_scan_contrast(X01, topo_ref, groups, strata, top_k=10 ** 9, c=c,
                                      col_valid=ds.col_valid, histogram=True,
                                      min_size=min_size, min_score=min_score, P=P,
                                      n_groups=G)
    outs = []
    for path in paths:
        for hist, nt in ((True, 1), (False, 3)):
            r = hgsse.scan(ds, topo, top_k=top_k, histogram=hist and G == 2, contrast=groups,
                           strata=strata, min_stratum_size=mss, min_group_size=mgs,
                           path=path, n_threads=nt, annotate=False, min_score=min_score,
                           device="cpu")
            assert r.n_evaluated == ref.n_evaluated
            assert r.n_skipped_invalid == ref.n_skipped_invalid
            assert r.n_unidentifiable == ref.extra["n_unidentifiable"]
            _assert_hits(r, ref.hits, top_k)
            if hist and G == 2:
                np.testing.assert_array_equal(r.histogram, ref.histogram)
            outs.append(r)
    for r in outs[1:]:
        np.testing.assert_array_equal(r.hits.rank, outs[0].hits.rank)
        np.testing.assert_array_equal(r.hits.score, outs[0].hits.score)
    return outs[0], ref


@pytest.mark.parametrize("k,W", [(2, 6), (3, 5), (4, 5)])
def test_scan_matches_oracle_two_groups(k, W):
    X, groups, _ = S.binary_groups_blocks([150, 90], 6, k, theta=[0.0, 1.5],
                                          pair_sd=0.4, group_maf_shift=0.3, seed=k)
    ds = hgsse.Dataset.from_numpy(X)
    _check_scan(ds, ds.unpack(), Topology.window(k, W), R.window(k, W), groups)


@pytest.mark.filterwarnings("ignore:contrast. 1 of 4 strata:UserWarning")
@pytest.mark.parametrize("k,W", [(2, 5), (3, 4)])
def test_scan_matches_oracle_strata_and_three_groups(k, W):
    rng = np.random.default_rng(40 + k)
    X, bg = S.binary_mixture(330, 18, K=3, fst=0.15, seed=k)
    groups = rng.integers(0, 3, 330)
    strata = bg.extra["labels"]
    strata = np.where(rng.random(330) < 0.04, 3, strata)       # a small stratum: left out
    ds = hgsse.Dataset.from_numpy(X)
    _check_scan(ds, ds.unpack(), Topology.window(k, W), R.window(k, W), groups,
                strata=strata, mss=10)
    _check_scan(ds, ds.unpack(), Topology.window(k, W), R.window(k, W), groups, mgs=30)
    two = (groups > 0).astype(np.int64)
    _check_scan(ds, ds.unpack(), Topology.window(k, W), R.window(k, W), two, strata=strata,
                mss=10, min_score=1.0, top_k=500)


def test_scan_matches_oracle_onehot_split():
    rng = np.random.default_rng(9)
    codes = S.dna_background(260, 10, maf=(0.05, 0.5), seed=9)[0]
    ds = hgsse.Dataset.from_numpy(codes, alphabet="DNA", reduction="onehot", min_maf=0.05,
                                  compact=False)
    groups = rng.integers(0, 2, 260)
    _check_scan(ds, ds.unpack(), Topology.split((1, 1), inner_w=1, gap_min=1, gap_max=4),
                R.split((1, 1), inner_w=1, gap_min=1, gap_max=4), groups, c=4, top_k=8)
    _check_scan(ds, ds.unpack(), Topology.window(3, 3), R.window(3, 3), groups, c=4, top_k=8)


@pytest.mark.parametrize("k", [2, 3])
def test_scan_complete_case_matches_oracle(k):
    rng = np.random.default_rng(60 + k)
    codes = S.dna_background(300, 9, maf=(0.1, 0.5), seed=60 + k)[0].astype(np.int64)
    miss = rng.random(codes.shape) < 0.12
    codes[miss] = -1
    ds = hgsse.Dataset.from_numpy(codes, alphabet="DNA", reduction="major_minor",
                                  missing="complete_case", min_maf=0.05)
    groups = rng.integers(0, 2, 300)
    strata = rng.integers(0, 2, 300)
    X01, P = ds.unpack(), ds.unpack_presence()
    _check_scan(ds, X01, Topology.window(k, 4), R.window(k, 4), groups, P=P)
    _check_scan(ds, X01, Topology.window(k, 4), R.window(k, 4), groups, strata=strata, mss=15,
                P=P)
    h = hgsse.scan(ds, Topology.window(k, 4), contrast=groups, top_k=5, device="cpu").hits
    for i in range(len(h)):
        cols = h.columns[i]
        t = R.complete_case_stratum_tables(X01, P, cols, groups, 1, 2)
        r = R.g2_contrast(t, [0, 1], 2, 20)
        assert _close(h.g2_contrast[i], r.g2_contrast, rel=1e-7)
        assert _close(h.log10_p_exact[i], R.exact_log10_p_contrast(t[0], t[1], 20), rel=1e-8,
                      abs_=1e-12)
    with pytest.raises(NotImplementedError):
        hgsse.scan(ds, Topology.window(k, 4), contrast=groups, device="cuda")


# ---------------------------------------------------------------------------
# Python API
# ---------------------------------------------------------------------------
def _ds_groups(seed=0, sizes=(300, 200), k=3, n_blocks=6, theta=(0.0, 2.0)):
    X, groups, tr = S.binary_groups_blocks(list(sizes), n_blocks, k,
                                           theta=np.array(theta), seed=seed)
    return hgsse.Dataset.from_numpy(X), groups, tr


def test_api_errors():
    ds, groups, _ = _ds_groups()
    topo = Topology.window(3, 3)
    lab = np.where(groups == 0, "input", "selected")
    with pytest.raises(ValueError, match="below min_group_size"):
        hgsse.scan(ds, topo, contrast=lab, min_group_size=250)
    with pytest.raises(ValueError, match="at least two groups"):
        hgsse.scan(ds, topo, contrast=np.zeros(ds.M, int))
    with pytest.raises(ValueError, match="reference"):
        hgsse.scan(ds, topo, contrast=lab, reference="other")
    with pytest.raises(ValueError, match="strata_score"):
        hgsse.scan(ds, topo, contrast=lab, strata_score="sum")
    with pytest.raises(ValueError, match="need contrast"):
        hgsse.scan(ds, topo, min_group_size=5)
    with pytest.raises(ValueError, match="need contrast"):
        hgsse.scan(ds, topo, reference="input")
    with pytest.raises(ValueError, match="min_stratum_size"):
        hgsse.scan(ds, topo, contrast=lab, min_stratum_size=5)
    with pytest.raises(ValueError, match="metric"):
        hgsse.scan(ds, topo, contrast=lab, metric="parity")
    with pytest.raises(NotImplementedError):
        hgsse.scan(ds, topo, contrast=lab, local_null=True)
    three = np.array(["a", "b", "c"])[np.arange(ds.M) % 3]
    with pytest.raises(ValueError, match="two groups"):
        hgsse.scan(ds, topo, contrast=three, histogram=True)
    with pytest.raises(ValueError, match="length"):
        hgsse.scan(ds, topo, contrast=lab[:-1])
    st = np.where(np.arange(ds.M) < 300, 0, 1)    # stratum 0 = all of group 0: no overlap
    with pytest.raises(ValueError, match="no stratum contains every group"):
        hgsse.scan(ds, topo, contrast=groups, strata=st)
    res = hgsse.scan(ds, topo, contrast=lab, top_k=3, device="cpu")
    with pytest.raises(NotImplementedError):
        res.twins()
    with pytest.raises(NotImplementedError):
        res.hits.twins(ds)


def test_left_out_strata_warn_and_are_reported():
    ds, groups, _ = _ds_groups(sizes=(300, 200))
    st = np.zeros(ds.M, np.int64)
    st[:40] = 1                         # stratum 1 holds only group-0 samples
    with pytest.warns(UserWarning, match="left out of the contrast"):
        res = hgsse.scan(ds, Topology.window(3, 3), contrast=groups, strata=st, top_k=3,
                         device="cpu")
    d = res.hits.meta["contrast"]
    assert d["n_strata_used"] == 1 and d["n_samples_skipped"] == 40
    assert d["strata_skipped"] == [1]


def test_annotation_columns_and_exact_availability():
    ds, groups, tr = _ds_groups(seed=3, sizes=(400, 250), theta=(0.0, 2.5))
    lab = np.where(groups == 0, "input", "selected")
    res = hgsse.scan(ds, Topology.window(3, 3), contrast=lab, top_k=10, device="cpu")
    h = res.hits
    for col in ("g2_contrast", "df", "z_contrast", "theta_diff", "n_informative_groups",
                "theta_input", "theta_selected", "g2_input", "g2_selected",
                "log10_p_input", "log10_p_selected", "theta_group", "g2_group",
                "group_table", "g2_pooled", "log10_p_exact"):
        assert col in h.data, col
    np.testing.assert_array_equal(h.g2, h.g2_contrast)
    np.testing.assert_array_equal(h.score, h.g2_contrast)
    assert np.all(h.df == 1)
    np.testing.assert_allclose(np.abs(h.z_contrast), np.sqrt(h.g2_contrast))
    np.testing.assert_array_equal(np.sign(h.z_contrast), np.sign(h.theta_diff))
    np.testing.assert_allclose(h.theta_diff, h.theta_selected - h.theta_input)
    assert np.all(np.isfinite(h.log10_p_exact))
    assert h.meta["contrast"]["reference"] == "input"
    assert h.meta["scan_args"]["contrast"] is True
    assert h.meta["n_testable"] == res.n_testable
    # the planted blocks (theta 2.5 in "selected" only) are the top hits
    planted = {tuple(l) for l in tr["block_loci"].tolist()}
    assert tuple(h.loci[0]) in planted
    assert h.theta_selected[0] > 1.0 and abs(h.theta_input[0]) < 1.0
    # group tables sum to the pooled table
    np.testing.assert_array_equal(h.group_table.sum(axis=1), h.table)
    # Parquet round trip
    tbl = h.to_arrow()
    assert "theta_selected" in tbl.column_names and "group_table" in tbl.column_names
    # three groups and strata: since M9c the exact conditional p exists for every design
    # (group totals; reference.exact_log10_p_contrast_cells), z_contrast stays two-group only
    from hgsse import reference as R
    three = np.array(["a", "b", "c"])[groups % 2 + (np.arange(ds.M) % 5 == 0)]
    h3 = hgsse.scan(ds, Topology.window(3, 3), contrast=three, top_k=5, device="cpu",
                    strata_tables=True).hits
    assert np.all(np.isfinite(h3.log10_p_exact)) and np.all(np.isnan(h3.z_contrast))
    assert not np.any(h3.exact_capped)
    assert set(np.unique(h3.df)) <= {1, 2}
    st = np.arange(ds.M) % 2
    hs = hgsse.scan(ds, Topology.window(3, 3), contrast=lab, strata=st, top_k=5,
                    device="cpu", strata_tables=True).hits
    assert np.all(np.isfinite(hs.log10_p_exact)) and np.all(np.isfinite(hs.z_contrast))
    for hh in (h3, hs):
        cs = hh.meta["contrast"]
        assert not cs.get("strata_skipped")   # every stratum used: cells g * S + h
        cg = np.repeat(np.arange(len(cs["groups"])), cs.get("n_strata", 1))
        for i in range(len(hh)):
            ref = R.exact_log10_p_contrast_cells(hh.cell_table[i], cg, len(cs["groups"]),
                                                 cs["min_stratum_size"])
            assert abs(ref - hh.log10_p_exact[i]) <= 1e-9


def test_unsafe_group_names_fall_back_to_array_columns():
    ds, groups, _ = _ds_groups()
    lab = np.where(groups == 0, "contrast", "my group")
    h = hgsse.scan(ds, Topology.window(3, 3), contrast=lab, top_k=3, device="cpu").hits
    assert "theta_group" in h.data and "theta_contrast" not in h.data


def test_bonferroni_retention_and_device_table():
    ds, groups, _ = _ds_groups(seed=5, theta=(0.0, 3.0))
    topo = Topology.window(3, 4)
    res = hgsse.scan(ds, topo, contrast=groups, max_log10_p_bonf=math.log10(0.05),
                     top_k=1000, device="cpu")
    assert len(res.hits) >= 1
    assert np.all(res.hits.log10_p_bonf <= math.log10(0.05) + 1e-9)
    from hgsse.scan import device_capabilities
    caps = device_capabilities()
    assert caps["contrast"]["cuda"] is True
    assert caps["contrast+histogram"]["cuda"] is False
    from hgsse.scan import _cpu_only_reason
    assert _cpu_only_reason(contrast=True, histogram=True) is not None
    assert _cpu_only_reason(contrast=True, histogram=False) is None


# ---------------------------------------------------------------------------
# Gate 5: invariances
# ---------------------------------------------------------------------------
def test_invariances():
    ds, groups, _ = _ds_groups(seed=11, sizes=(350, 220), theta=(0.5, 2.0))
    topo = Topology.window(3, 4)
    kw = dict(top_k=15, device="cpu")
    base = hgsse.scan(ds, topo, contrast=np.where(groups == 0, "a", "b"), **kw).hits
    # renaming the labels (same reference) changes nothing
    ren = hgsse.scan(ds, topo, contrast=np.where(groups == 0, 7, 3), reference=7, **kw).hits
    np.testing.assert_array_equal(ren.rank, base.rank)
    np.testing.assert_array_equal(ren.score, base.score)
    np.testing.assert_array_equal(ren.z_contrast, base.z_contrast)
    # swapping the reference flips the sign of z_contrast and theta_diff only
    sw = hgsse.scan(ds, topo, contrast=np.where(groups == 0, "a", "b"), reference="b", **kw).hits
    np.testing.assert_array_equal(sw.rank, base.rank)
    # (the cells are visited in another order, so the solver's last bits may differ)
    np.testing.assert_allclose(sw.score, base.score, rtol=1e-9)
    np.testing.assert_allclose(sw.z_contrast, -base.z_contrast, rtol=1e-9)
    np.testing.assert_allclose(sw.theta_diff, -base.theta_diff, rtol=1e-9)
    np.testing.assert_allclose(sw.log10_p_exact, base.log10_p_exact, rtol=1e-9)
    # sample order
    perm = np.random.default_rng(0).permutation(ds.M)
    dsp = hgsse.Dataset.from_numpy(ds.unpack()[perm])
    pm = hgsse.scan(dsp, topo, contrast=np.where(groups == 0, "a", "b")[perm], **kw).hits
    np.testing.assert_array_equal(pm.rank, base.rank)
    np.testing.assert_allclose(pm.score, base.score, rtol=1e-12)
    np.testing.assert_allclose(pm.log10_p_exact, base.log10_p_exact, rtol=1e-12)
    # stratified: renaming strata, permuting samples
    st = np.random.default_rng(1).integers(0, 3, ds.M)
    s0 = hgsse.scan(ds, topo, contrast=groups, strata=st, **kw).hits
    s1 = hgsse.scan(dsp, topo, contrast=groups[perm], strata=(st * 10 + 5)[perm], **kw).hits
    np.testing.assert_array_equal(s1.rank, s0.rank)
    np.testing.assert_allclose(s1.score, s0.score, rtol=1e-12)


# ---------------------------------------------------------------------------
# Gates 1-4 (synthetic)
# ---------------------------------------------------------------------------
def _null_pvalues(k, theta, sizes, n_rep, rng, pair_sd=0.4, shift=0.4, main_sd=0.8):
    """Replicate 2-group tables with the same k-way term and different lower-order terms."""
    lp, ex = [], []
    for _ in range(n_rep):
        main0 = rng.normal(0, main_sd, k)
        main1 = main0 + rng.normal(0, shift, k)
        pair0 = rng.normal(0, pair_sd, (k, k)) if k > 2 else None
        pair1 = rng.normal(0, pair_sd, (k, k)) if k > 2 else None
        t0 = rng.multinomial(sizes[0], S.block_loglinear_probs(k, theta, main0, pair0))
        t1 = rng.multinomial(sizes[1], S.block_loglinear_probs(k, theta, main1, pair1))
        a = core().g2_contrast(np.stack([t0, t1]).astype(np.int64),
                               np.array([0, 1], np.int32), 2, 20)
        if a["df"] == 0:
            continue
        lp.append(core().chi2_log10_sf(a["g2_contrast"], 1))
        ex.append(a["log10_p_exact"])
    return 10 ** np.array(lp), 10 ** np.array(ex)


@pytest.mark.parametrize("k,theta", [(2, 0.0), (2, 3.0), (3, 0.0), (3, 4.0), (4, 0.0),
                                     (4, 6.0)])
def test_gate1_calibration_shared_term(k, theta):
    """Gate 1: both groups carry the same (strong) k-way term, sizes 5000 vs 500, different
    margins and pairwise terms (per-site logits N(0, 0.8): sparse cells at k = 4).
    Tail lambda ~ 1 and the asymptotic test near nominal (sparse k = 4 tables inflate the
    median as for the plain g2, spec §13); the exact p is never anti-conservative; with
    dense cells the asymptotic p is uniform."""
    rng = np.random.default_rng(1000 + 10 * k + int(theta))
    p, pe = _null_pvalues(k, theta, (5000, 500), 600, rng)
    chi = stats.chi2.isf(p, 1)
    lam = float(np.median(chi) / stats.chi2.ppf(0.5, 1))
    q95 = float(np.quantile(chi, 0.95) / stats.chi2.ppf(0.95, 1))
    assert 0.75 < lam < (1.25 if k < 4 else 1.5), lam
    assert 0.8 < q95 < 1.3, q95
    for a in (0.05, 0.01):
        sd = math.sqrt(a * (1 - a) / p.size)
        assert np.mean(p <= a) <= 1.6 * a + 4 * sd
        assert np.mean(pe <= a) <= a + 4 * sd
    if k < 4:
        assert stats.kstest(p, "uniform").pvalue > 1e-3
    # dense cells (per-site logits N(0, 0.3)): uniform asymptotic p-values
    p2, _ = _null_pvalues(k, theta, (5000, 500), 400, rng, main_sd=0.3, pair_sd=0.2,
                          shift=0.3)
    assert stats.kstest(p2, "uniform").pvalue > 1e-3


def test_gate1_scan_lambda_shared_term():
    """Gate 1 at scan level: shared strong 3-way terms in every block, unequal groups:
    lambda_gc and lambda_q95 of the contrast histogram ~ 1; no Bonferroni hits."""
    X, groups, tr = S.binary_groups_blocks([5000, 500], 40, 3, theta=4.0, pair_sd=0.5,
                                           group_maf_shift=0.4, seed=21)
    ds = hgsse.Dataset.from_numpy(X)
    res = hgsse.scan(ds, Topology.window(3, 6), contrast=groups, histogram=True, top_k=20,
                     device="cpu")
    assert 0.85 < res.lambda_gc < 1.2 and 0.8 < res.lambda_q95 < 1.25
    assert np.all(res.hits.log10_p_bonf > math.log10(0.05))
    # the unstratified scan of the pooled samples finds the planted blocks
    pooled = hgsse.scan(ds, Topology.window(3, 6), top_k=5, device="cpu").hits
    assert pooled.log10_p_bonf[0] < -10


def test_gate2_power_one_group_term():
    """Gate 2: a k-way term in only one group is recovered at top rank; power against the
    within-group test (the selected group scanned alone)."""
    th = np.zeros((2, 30))
    th[1, 7] = 3.0                                    # block 7: selected group only
    X, groups, tr = S.binary_groups_blocks([2000, 600], 30, 3, theta=th, pair_sd=0.3,
                                           group_maf_shift=0.3, maf=(0.25, 0.5), seed=5)
    ds = hgsse.Dataset.from_numpy(X)
    res = hgsse.scan(ds, Topology.window(3, 5), contrast=np.where(groups == 0, "ref", "sel"),
                     top_k=5, device="cpu")
    assert tuple(res.hits.loci[0]) == tuple(tr["block_loci"][7])
    assert res.hits.log10_p_bonf[0] < math.log10(0.05)
    assert res.hits.z_contrast[0] > 0 and res.hits.theta_sel[0] > 1.5
    within = hgsse.scan(hgsse.Dataset.from_numpy(X[groups == 1]), Topology.window(3, 5),
                        top_k=5, device="cpu").hits
    assert tuple(within.loci[0]) == tuple(tr["block_loci"][7])
    # the contrast is less powerful than the within-group test (it also pays for the
    # reference group's sampling noise) but of the same order
    assert res.hits.log10_p[0] > within.log10_p[0]


def test_gate3_different_lower_order_structure_no_hits():
    """Gate 3: groups differ in margins and pairwise LD (strong), no k-way difference: no
    Bonferroni contrast hits at k = 3, 4 (k = 2: margins only)."""
    for k, pair_sd in ((2, 0.0), (3, 1.2), (4, 1.0)):
        X, groups, _ = S.binary_groups_blocks([3000, 800], 25, k, theta=1.0, pair_sd=pair_sd,
                                              group_maf_shift=1.0, seed=30 + k)
        ds = hgsse.Dataset.from_numpy(X)
        res = hgsse.scan(ds, Topology.window(k, 5), contrast=groups, top_k=5, device="cpu",
                         histogram=True)
        assert np.all(res.hits.log10_p_bonf > math.log10(0.05)), (k, res.hits.log10_p_bonf)
        assert res.lambda_q95 < 1.3, (k, res.lambda_q95)


def test_gate3_ld_chain_groups():
    """Markov chains with different LD per group have no 3-way terms: no 3-way hits."""
    Xa, _ = S.binary_ld(3000, 60, rho=0.7, seed=1)
    Xb, _ = S.binary_ld(800, 60, rho=0.1, seed=2)
    ds = hgsse.Dataset.from_numpy(np.vstack([Xa, Xb]))
    groups = np.repeat([0, 1], [3000, 800])
    res = hgsse.scan(ds, Topology.window(3, 4), contrast=groups, top_k=5, device="cpu",
                     histogram=True)
    assert np.all(res.hits.log10_p_bonf > math.log10(0.05))
    assert res.lambda_q95 < 1.3
    res2 = hgsse.scan(ds, Topology.window(2, 3), contrast=groups, top_k=5, device="cpu")
    assert res2.hits.log10_p_bonf[0] < -20          # k = 2: the LD difference IS the contrast


def test_gate4_confounded_strata_calibrated():
    """Gate 4: two populations (strata) with different allele frequencies, group membership
    confounded with population (80/20 vs 20/80), no k-way term anywhere. The pooled-within-
    group tables are mixtures with different weights, so the unstratified contrast is
    inflated; contrast within strata is calibrated."""
    rng = np.random.default_rng(8)
    X, bg = S.binary_mixture(4000, 60, K=2, fst=0.25, seed=8)
    pop = bg.extra["labels"]
    groups = np.where(pop == 0, rng.random(4000) < 0.2, rng.random(4000) < 0.8).astype(int)
    ds = hgsse.Dataset.from_numpy(X)
    topo = Topology.window(3, 5)
    raw = hgsse.scan(ds, topo, contrast=groups, histogram=True, top_k=5, device="cpu")
    strat = hgsse.scan(ds, topo, contrast=groups, strata=pop, histogram=True, top_k=5,
                       device="cpu")
    assert raw.lambda_q95 > strat.lambda_q95
    assert strat.lambda_q95 < 1.25 and 0.8 < strat.lambda_gc < 1.25
    assert np.all(strat.hits.log10_p_bonf > math.log10(0.05))
    k2r = hgsse.scan(ds, Topology.window(2, 4), contrast=groups, histogram=True, top_k=5,
                     device="cpu")
    k2s = hgsse.scan(ds, Topology.window(2, 4), contrast=groups, strata=pop, histogram=True,
                     top_k=5, device="cpu")
    assert k2r.lambda_q95 > 1.5 and k2s.lambda_q95 < 1.25
