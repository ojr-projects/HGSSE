"""M6b: twins scored with the stratified statistic, and the two-stage hook (hgsse.rescore).

Synthetic, seeded and fast.
"""

import math
import warnings

import numpy as np
import pytest
from scipy import special, stats

import hgsse
from hgsse import calibrate as cal
from hgsse import strata as hst
from hgsse import synth as S
from hgsse._native import core
from hgsse.rescore import RescoreBatch, logistic_kway, rescore


@pytest.fixture(scope="module")
def mixture():
    X, bg = S.binary_mixture(1500, 200, K=2, fst=0.15, seed=21)
    return hgsse.Dataset.from_numpy(X), bg.extra["labels"]


def _targets(ds, n=300, k=2, seed=0):
    topo = hgsse.Topology.split((1,) * k if k <= 3 else (2, 2), inner_w=1 if k <= 3 else 3,
                                gap_min=20)
    _, cols, _ = cal.sample_candidates(topo, ds.L, ds.c, ds.col_valid, n, seed=seed)
    return cols, topo


# ---------------------------------------------------------------------------
# twin_background(strata=...)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [2, 3])
def test_twins_scored_with_stratified_statistic(mixture, k):
    ds, lab = mixture
    cols, topo = _targets(ds, 200, k)
    tr = cal.twin_background(ds, cols, 4, strata=lab, blocks=topo.block_sizes,
                             block_shift="independent", exclude_targets=False,
                             n_permutations=0)
    ss = hst.SampleStrata.from_labels(lab, ds.bits)
    a = ss.annotate(cols, exact=False)
    assert np.allclose(tr.target_g2, a["g2_common"])
    assert np.allclose(tr.target_z, a["z"])
    assert np.array_equal(tr.target_unidentifiable, a["n_informative"] == 0)
    ok = tr.twin_columns[:, :, 0] >= 0
    tc = tr.twin_columns[ok]
    b = ss.annotate(tc, exact=False)
    assert np.allclose(tr.twin_g2[ok], b["g2_common"])
    assert tr.params["strata"]["n_strata"] == 2 and tr.params["strata"]["score"] == "common"
    # a SampleStrata object and helper results give the same answer
    tr2 = cal.twin_background(ds, cols, 4, strata=ss, blocks=topo.block_sizes,
                              block_shift="independent", exclude_targets=False,
                              n_permutations=0)
    tr3 = cal.twin_background(ds, cols, 4, strata=hst.strata_from_labels(lab),
                              blocks=topo.block_sizes, block_shift="independent",
                              exclude_targets=False, n_permutations=0)
    assert np.array_equal(tr.twin_columns, tr2.twin_columns)
    assert np.allclose(tr.twin_g2, tr3.twin_g2, equal_nan=True)


def test_stratified_twins_remove_structure_inflation(mixture):
    ds, lab = mixture
    cols, topo = _targets(ds, 400, 2, seed=1)
    kw = dict(blocks=topo.block_sizes, block_shift="independent", exclude_targets=False,
              n_permutations=0)
    plain = cal.twin_background(ds, cols, 8, **kw)
    strat = cal.twin_background(ds, cols, 8, strata=lab, **kw)
    assert plain.pooled["lambda_q95"] > 3.0
    assert 0.8 < strat.pooled["lambda_q95"] < 1.25
    # random targets are exchangeable with their twins: aggregate z near 0
    assert abs(strat.aggregate["z_perm"]) < 3.0


def test_twins_sum_score_is_chi2_1_equivalent(mixture):
    ds, lab = mixture
    cols, topo = _targets(ds, 100, 2, seed=2)
    tr = cal.twin_background(ds, cols, 2, strata=lab, strata_score="sum",
                             blocks=topo.block_sizes, block_shift="independent",
                             exclude_targets=False, n_permutations=0)
    ss = hst.SampleStrata.from_labels(lab, ds.bits)
    a = ss.annotate(cols, exact=False)
    lp = np.asarray(a["log10_p_sum"])
    # the chi2_1 value with the same p-value as g2_sum ~ chi2_{n_inf}
    ok = lp > -12
    assert np.allclose(stats.chi2.sf(tr.target_g2[ok], 1), 10.0 ** lp[ok], rtol=1e-6,
                       atol=1e-300)
    assert tr.params["strata"]["score"] == "sum"


def test_twins_strata_errors(mixture):
    ds, lab = mixture
    cols, _ = _targets(ds, 10, 2)
    with pytest.raises(ValueError):
        cal.twin_background(ds, cols, 2, strata_score="sum")
    with pytest.raises(ValueError):
        cal.twin_background(ds, cols, 2, strata=lab, strata_score="nope")
    with pytest.raises(ValueError):
        cal.twin_background(ds, cols, 2, strata=lab[:-1])


def test_scan_twins_inherit_strata(mixture):
    ds, lab = mixture
    topo = hgsse.Topology.split((1, 1), inner_w=1, gap_min=20)
    res = hgsse.scan(ds, topo, strata=lab, top_k=40, min_stratum_size=25)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cal.TwinSelectionWarning)
        tr = res.twins(4, max_shift=50)
    assert tr.params["strata"]["min_stratum_size"] == 25
    assert np.allclose(tr.target_g2, res.hits["g2_common"])
    assert "lambda_twin" in res.hits.column_names
    # opt out: unstratified twins of the same hits
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cal.TwinSelectionWarning)
        tr0 = res.hits.twins(ds, 4, max_shift=50, strata=False)
    assert "strata" not in tr0.params
    assert np.allclose(tr0.target_g2, res.hits["g2_pooled"])
    assert tr0.pooled["lambda_q95"] > 2 * tr.pooled["lambda_q95"]
    # raw (unannotated) scan results inherit too
    raw = hgsse.scan(ds, topo, strata=lab, top_k=10, annotate=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cal.TwinSelectionWarning)
        trr = raw.twins(2, max_shift=50)
    assert trr.params["strata"]["n_strata"] == 2
    # sum score inherited
    rs = hgsse.scan(ds, topo, strata=lab, top_k=10, strata_score="sum")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cal.TwinSelectionWarning)
        trs = rs.twins(2, max_shift=50)
    assert trs.params["strata"]["score"] == "sum"


# ---------------------------------------------------------------------------
# Two-stage hook
# ---------------------------------------------------------------------------
def test_rescore_plumbing(mixture):
    ds, lab = mixture
    res = hgsse.scan(ds, hgsse.Topology.window(2, 5), top_k=30)
    seen = {}

    def fn(batch):
        seen["n"] = len(batch)
        for i in range(len(batch)):
            v = batch.sample_values(i)
            assert np.array_equal(v, ds.unpack()[:, batch.columns[i]])
            # pooled table from the values (cell bit j = value at site j)
            idx = (v * (1 << np.arange(batch.k))).sum(1)
            assert np.array_equal(np.bincount(idx, minlength=4), batch.table[i])
        assert batch.data == {"x": 1} and batch.strata is None
        return {"log10_p": -np.arange(len(batch), dtype=float), "flag": np.ones(len(batch), bool)}

    rows = np.zeros(30, bool)
    rows[::3] = True
    add = res.hits.rescore(ds, fn, name="u", data={"x": 1}, rows=rows, batch_size=4)
    assert seen["n"] <= 4
    assert set(add) == {"u_log10_p", "u_flag", "u_log10_p_bonf"}
    assert np.all(np.isnan(add["u_log10_p"][~rows])) and not add["u_flag"][~rows].any()
    n_eval = res.n_evaluated
    lp = add["u_log10_p"][rows]
    assert np.allclose(add["u_log10_p_bonf"][rows], np.minimum(lp + math.log10(n_eval), 0))
    assert res.hits.meta["rescore"]["u"]["n_rescored"] == 10
    assert "u_log10_p" in res.to_arrow().column_names
    with pytest.raises(ValueError):
        res.rescore(lambda b: {"stat": np.zeros(len(b))})
    with pytest.raises(ValueError):
        res.rescore(lambda b: {"log10_p": np.zeros(len(b) + 1)})


def test_rescore_sees_scan_strata(mixture):
    ds, lab = mixture
    res = hgsse.scan(ds, hgsse.Topology.window(2, 3), strata=lab, top_k=5)
    got = {}

    def fn(b):
        got["s"] = b.strata
        return {"log10_p": np.zeros(len(b))}

    res.rescore(fn)
    assert np.array_equal(got["s"], hst.SampleStrata.from_labels(lab).codes)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_logistic_kway_without_covariates_is_the_kway_g2(k):
    X, _ = S.binary_ld(800, 60, rho=0.4, seed=30 + k)
    ds = hgsse.Dataset.from_numpy(X)
    topo = hgsse.Topology.window(k, k + 2)
    res = hgsse.scan(ds, topo, top_k=25)
    add = res.rescore(logistic_kway(None, ridge=0.0), name="lr")
    ok = ~res.hits["unidentifiable"] & np.all(res.hits["table"] > 0, axis=1)
    assert ok.sum() > 5
    # conditional logistic likelihood of the last site = the no-k-way log-linear LRT
    assert np.allclose(add["lr_g2"][ok], res.hits["g2"][ok], rtol=1e-6, atol=1e-6)
    assert np.all(np.sign(add["lr_theta"][ok]) == np.sign(res.hits["delta"][ok]) * -1) or \
        np.all(np.sign(add["lr_theta"][ok]) == np.sign(res.hits["z"][ok]))
    assert add["lr_converged"][ok].all()


def test_logistic_kway_with_stratum_indicators_tracks_stratified_g2(mixture):
    ds, lab = mixture
    res = hgsse.scan(ds, hgsse.Topology.split((1, 1), inner_w=1, gap_min=20), strata=lab,
                     top_k=20)
    add = res.rescore(logistic_kway(None, use_strata=True, ridge=1e-10), name="lr")
    # k = 2: logistic regression with a stratum main effect and stratum-specific
    # margins is the common-odds-ratio LRT, i.e. g2_common (tables with an empty cell in
    # one stratum differ slightly through the separation guard)
    assert np.allclose(add["lr_g2"], res.hits["g2_common"], rtol=1e-3, atol=1e-3)


def test_two_stage_calibrates_continuous_gradient_where_coarse_strata_do_not():
    X, bg = S.binary_gradient(3000, 160, fst=0.3, seed=40)
    ds = hgsse.Dataset.from_numpy(X)
    pca = hst.principal_components(ds, 2)
    topo = hgsse.Topology.split((1, 1), inner_w=1, gap_min=1)
    none = hgsse.scan(ds, topo, top_k=3000, max_log10_p_bonf=0.0, exact_p=False)
    coarse = hgsse.scan(ds, topo, top_k=3000, max_log10_p_bonf=0.0, exact_p=False,
                        strata=hst.strata_from_pcs(ds, 1, n_bins=2, pca=pca),
                        histogram=True)
    n_none = int(np.sum(none.hits["log10_p_bonf"] <= math.log10(0.05)))
    n_coarse = int(np.sum(coarse.hits["log10_p_bonf"] <= math.log10(0.05)))
    assert n_none > 100 and not none.truncated
    assert coarse.lambda_q95 > 1.15            # two PC bins leave part of the gradient
    add = none.rescore(logistic_kway(pca.scores[:, :1]), name="lr")
    assert int(np.nansum(add["lr_log10_p_bonf"] <= math.log10(0.05))) == 0
    # calibration on random candidates
    _, cols, _ = cal.sample_candidates(topo, ds.L, 1, ds.col_valid, 2000, seed=3)
    uniq, inv = np.unique(cols, return_inverse=True)
    b = RescoreBatch(cols, cols, np.arange(len(cols)), None, hst.unpack_columns(ds, uniq),
                     inv.reshape(cols.shape), None, None)
    o = logistic_kway(pca.scores[:, :1])(b)
    assert 0.03 < np.mean(o["log10_p"] <= math.log10(0.05)) < 0.07
    assert 0.85 < np.quantile(o["g2"], 0.95) / stats.chi2.ppf(0.95, 1) < 1.15
    ss = hst.SampleStrata.from_labels(hst.strata_from_pcs(ds, 1, n_bins=2, pca=pca), ds.bits)
    a = ss.annotate(cols, exact=False)
    assert np.mean(a["log10_p_common"] <= math.log10(0.05)) > 0.065
    del n_coarse


def test_logistic_kway_k3_null_calibration():
    X, bg = S.binary_gradient(2000, 120, fst=0.3, seed=41)
    ds = hgsse.Dataset.from_numpy(X)
    pca = hst.principal_components(ds, 2)
    topo = hgsse.Topology.split((1, 1, 1), inner_w=1, gap_min=1, gap_max=10)
    _, cols, _ = cal.sample_candidates(topo, ds.L, 1, ds.col_valid, 800, seed=4)
    uniq, inv = np.unique(cols, return_inverse=True)
    b = RescoreBatch(cols, cols, np.arange(len(cols)), None, hst.unpack_columns(ds, uniq),
                     inv.reshape(cols.shape), None, None)
    for deg in (1, 2):
        o = logistic_kway(pca.scores[:, :1], degree=deg)(b)
        assert 0.02 < np.mean(o["log10_p"] <= math.log10(0.05)) < 0.08
        assert o["n_params"][0] == (1 + 1 * deg) * 3 + 1
    with pytest.raises(ValueError):
        logistic_kway(np.zeros((5, 1)))(b)
