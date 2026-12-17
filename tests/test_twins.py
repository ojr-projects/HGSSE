"""Matched local background ("k-twins", target-side): hgsse.calibrate.twin_background.

Geometry, matching, validity, determinism and shortfall policies; null calibration of the
aggregate tests on LD data; power from summing many weak 1-vs-n contrasts and its growth
with n_twins; regional inflation; the selection-bias warning for scan hits; export.
"""

import json
import warnings

import numpy as np
import pytest
from scipy import stats

import hgsse
from hgsse import synth

pytestmark = pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")

if hgsse.core_available():
    from hgsse.calibrate import (TwinResult, TwinSelectionWarning, gc_adjust_log10_p,
                                 log10_p_chi2_1, twin_background)


def _random_targets(rng, lo, hi, n, k, max_off=6, step=1):
    a = rng.choice(np.arange(lo, hi, step), n, replace=False)
    offs = np.sort(np.stack([rng.choice(np.arange(1, max_off + 1), k - 1, replace=False)
                             for _ in range(n)]), axis=1)
    return np.concatenate([a[:, None], a[:, None] + offs], axis=1)


@pytest.fixture(scope="module")
def ld_ds():
    X, _ = synth.binary_ld(M=1000, L=4000, maf=(0.1, 0.5), rho=0.5, seed=3)
    return hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)


@pytest.fixture(scope="module")
def ld_targets():
    return _random_targets(np.random.default_rng(1), 50, 3900, 300, 3, step=7)


def _maf(ds):
    return np.minimum(ds.col_freq, 1 - ds.col_freq)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------
def test_joint_geometry_matching_and_validity(ld_ds, ld_targets):
    ds, T = ld_ds, ld_targets
    # 300 targets x 3 loci cover 22 % of the loci: exclude_targets="auto" would not exclude
    tr = twin_background(ds, T, n_twins=8, units="loci", max_shift=150, maf_tol=0.1,
                         exclude_targets=True, selected=False, widen=None)
    assert isinstance(tr, TwinResult) and len(tr) == len(T)
    assert tr.params["exclude_targets"] is True
    assert tr.n_found.mean() > 7.0
    maf = _maf(ds)
    all_target_loci = set(T.ravel().tolist())
    for i in range(len(T)):
        n = tr.n_found[i]
        assert np.all(tr.twin_columns[i, n:] == -1) and np.all(np.isnan(tr.twin_g2[i, n:]))
        seen = set()
        span = T[i].max() - T[i].min()
        for j in range(n):
            cols = tr.twin_columns[i, j]
            loci = cols // ds.c
            s = loci - T[i]
            assert np.all(s == s[0]) and s[0] == tr.twin_shift[i, j, 0]   # same geometry
            assert span + 1 <= abs(s[0]) <= 150                          # default min_shift
            assert not set(loci.tolist()) & all_target_loci               # exclude_targets
            assert np.all(ds.col_valid[cols] == 1)
            assert np.all(np.abs(maf[cols] - maf[T[i]]) <= 0.1 + 1e-6)
            seen.add(tuple(cols.tolist()))
        assert len(seen) == n                                             # distinct twins
    # Twin scores are the statistic of the twin tuples.
    i = int(np.flatnonzero(tr.n_found == 8)[0])
    from hgsse._native import core
    a = core().annotate_columns(ds.bits, np.ascontiguousarray(tr.twin_columns[i]), False, 1)
    np.testing.assert_array_equal(a["g2"], tr.twin_g2[i])
    np.testing.assert_array_equal(tr.twin_score[i], tr.twin_g2[i])


def test_min_shift_exclusion_and_maf_modes(ld_ds, ld_targets):
    ds, T = ld_ds, ld_targets[:100]
    maf = _maf(ds)
    tr = twin_background(ds, T, units="loci", min_shift=30, max_shift=120, exclusion=25,
                         exclude_targets=False, widen=None)
    for i in range(len(T)):
        for j in range(tr.n_found[i]):
            loci = tr.twin_columns[i, j] // ds.c
            assert 30 <= abs(tr.twin_shift[i, j, 0]) <= 120
            assert np.abs(loci[:, None] - T[i][None, :]).min() >= 25
    rel = twin_background(ds, T, units="loci", maf_match="rel", maf_tol=0.2, widen=None)
    edges = np.array([0.2, 0.3, 0.4])
    binm = twin_background(ds, T, units="loci", maf_match="bin", maf_edges=edges,
                           widen=None)
    for i in range(len(T)):
        for j in range(rel.n_found[i]):
            c = rel.twin_columns[i, j]
            assert np.all(np.abs(maf[c] - maf[T[i]]) <= 0.2 * maf[T[i]] + 1e-6)
        for j in range(binm.n_found[i]):
            c = binm.twin_columns[i, j]
            assert np.array_equal(np.searchsorted(edges, maf[c], side="right"),
                                  np.searchsorted(edges, maf[T[i]], side="right"))
    near = twin_background(ds, T, units="loci", prefer="nearest", maf_tol=0.2)
    rnd = twin_background(ds, T, units="loci", maf_tol=0.2)
    ok = near.n_found == 8
    assert np.abs(near.twin_shift[ok, :, 0]).mean() < np.abs(rnd.twin_shift[ok, :, 0]).mean()


def test_determinism_nesting_and_order_independence(ld_ds, ld_targets):
    ds, T = ld_ds, ld_targets
    a = twin_background(ds, T, units="loci", seed=5)
    b = twin_background(ds, T, units="loci", seed=5)
    c = twin_background(ds, T, units="loci", seed=6)
    np.testing.assert_array_equal(a.twin_columns, b.twin_columns)
    assert a.aggregate == b.aggregate
    assert not np.array_equal(a.twin_columns, c.twin_columns)
    # Twin sets are nested in n_twins (first n of a larger set).
    small = twin_background(ds, T, n_twins=3, units="loci", seed=5)
    # (a target widened at n_twins=8 but complete at 3 draws from a wider range there)
    full = (small.n_found == 3) & (a.widen_level == 0)
    np.testing.assert_array_equal(small.twin_columns[full], a.twin_columns[full, :3])
    # A target's twins do not depend on its position in the list.
    perm = np.random.default_rng(0).permutation(len(T))
    p = twin_background(ds, T[perm], units="loci", seed=5)
    np.testing.assert_array_equal(p.twin_columns, a.twin_columns[perm])


def test_shortfall_policies_and_widening(ld_ds, ld_targets):
    ds, T = ld_ds, ld_targets[:150]
    # widen=None: the k >= 3 default widens (M7.6b), this test needs the unwidened draw
    kw = dict(units="loci", max_shift=50, maf_tol=0.1, n_permutations=0, widen=None)
    keep = twin_background(ds, T, **kw)
    assert keep.shortfall.any() and np.all(keep.shortfall == (keep.n_found < 8))
    assert np.all(keep.used <= (keep.n_found > 0))
    assert keep.aggregate["n_sets"] == keep.used.sum()
    drop = twin_background(ds, T, shortfall="drop", **kw)
    assert not np.any(drop.used & drop.shortfall)
    with pytest.raises(ValueError, match="fewer than 8"):
        twin_background(ds, T, shortfall="raise", **kw)
    wid = twin_background(ds, T, **dict(kw, widen=[(2, 1), (4, 3)]))
    assert wid.shortfall.sum() < keep.shortfall.sum()
    assert set(np.unique(wid.widen_level)) >= {0, 1, 2}
    assert np.all(wid.widen_level[~keep.shortfall] == 0)
    lv2 = wid.widen_level == 2
    assert np.abs(wid.twin_shift[lv2, :, 0]).max() <= 200
    assert np.abs(wid.twin_shift[wid.widen_level == 1, :, 0]).max() <= 100
    d = wid.to_dict()
    assert d["params"]["widen"] == [[2.0, 1.0], [4.0, 3.0]]
    assert sum(d["widen_level_counts"]) == len(T)
    # No eligible twin at all: kept, flagged, not used.
    none = twin_background(ds, T[:5], units="loci", max_shift=3, n_permutations=0,
                           widen=None)
    assert np.all(none.n_found == 0) and not none.used.any()
    assert np.isnan(none.twin_mean).all() and none.aggregate["n_sets"] == 0


def test_onehot_channels_preserved_and_invalid_never_used():
    codes, _ = synth.dna_background(M=800, L=1500, maf=(0.05, 0.5), rho=0.3,
                                    third_allele_rate=0.2, seed=4)
    ds = hgsse.Dataset.from_numpy(codes, alphabet="DNA", reduction="onehot", min_maf=0.05)
    assert ds.c == 4 and ds.n_valid_cols < ds.n_cols
    rng = np.random.default_rng(2)
    valid_cols = np.flatnonzero(ds.col_valid)
    T = []
    for l0 in rng.choice(np.arange(50, ds.L - 60, 9), 120, replace=False):
        row = []
        for l in (l0, l0 + 2, l0 + 5):
            cs = valid_cols[valid_cols // ds.c == l]
            if cs.size == 0:
                break
            row.append(int(rng.choice(cs)))
        if len(row) == 3:
            T.append(row)
    T = np.array(T)
    tr = twin_background(ds, T, maf_tol=0.15)
    assert tr.n_found.mean() > 4
    found = tr.twin_columns[tr.twin_columns[:, :, 0] >= 0]            # (m, 3)
    assert np.all(ds.col_valid[found] == 1)
    rows = np.repeat(np.arange(len(T)), tr.n_found)
    np.testing.assert_array_equal(found % ds.c, T[rows] % ds.c)       # channel preserved
    # loci units need channels when c > 1
    with pytest.raises(ValueError, match="channels"):
        twin_background(ds, T // ds.c, units="loci")


def test_multiblock_joint_and_independent():
    X, _ = synth.binary_ld(M=800, L=3000, maf=(0.1, 0.5), rho=0.4, seed=8)
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
    rng = np.random.default_rng(3)
    a = rng.choice(np.arange(100, 1500, 10), 80, replace=False)
    gap = rng.integers(500, 1200, a.size)
    T = np.stack([a, a + 2, a + gap, a + gap + 3], axis=1)
    # 80 targets x 4 loci cover 10.7 % of the loci: "auto" would not exclude them
    joint = twin_background(ds, T, units="loci", blocks=(2, 2), maf_tol=0.15,
                            exclude_targets=True)
    ind = twin_background(ds, T, units="loci", blocks=(2, 2), block_shift="independent",
                          maf_tol=0.15, exclude_targets=True)
    assert joint.n_found.mean() > 6 and ind.n_found.mean() > 6
    for tr in (joint, ind):
        for i in range(len(T)):
            for j in range(tr.n_found[i]):
                loci = tr.twin_columns[i, j]
                s = loci - T[i]
                assert s[0] == s[1] and s[2] == s[3]                 # blocks keep shape
                assert np.array_equal(s[[0, 2]], tr.twin_shift[i, j])
                assert len(set(loci.tolist())) == 4
                assert not set(loci.tolist()) & set(T.ravel().tolist())
                assert abs(s[0]) >= 3 and abs(s[2]) >= 4             # block span + 1
    m = joint.n_found > 0
    assert np.all(joint.twin_shift[m, 0, 0] == joint.twin_shift[m, 0, 1])
    m = ind.n_found > 0
    assert np.mean(ind.twin_shift[m, 0, 0] != ind.twin_shift[m, 0, 1]) > 0.9
    with pytest.raises(ValueError, match="sum"):
        twin_background(ds, T, units="loci", blocks=(2, 1))


def test_input_validation(ld_ds):
    ds = ld_ds
    with pytest.raises(ValueError, match="same locus"):
        twin_background(ds, np.array([[5, 5, 9]]))
    with pytest.raises(ValueError, match="out of range"):
        twin_background(ds, np.array([[5, 7, ds.n_cols]]))
    with pytest.raises(ValueError, match="metric"):
        twin_background(ds, np.array([[5, 7, 9]]), metric="foo")
    with pytest.raises(ValueError, match="n_twins"):
        twin_background(ds, np.array([[5, 7, 9]]), n_twins=0)
    empty = twin_background(ds, np.zeros((0, 3), dtype=np.int64))
    assert len(empty) == 0 and empty.aggregate["n_sets"] == 0


def test_metrics_and_per_target_statistics(ld_ds, ld_targets):
    ds, T = ld_ds, ld_targets
    g = twin_background(ds, T, units="loci", n_permutations=0)
    z = twin_background(ds, T, units="loci", metric="z", n_permutations=0)
    np.testing.assert_array_equal(z.twin_g2, g.twin_g2)               # same twins
    np.testing.assert_array_equal(z.twin_score, z.twin_z)
    np.testing.assert_allclose(z.twin_score ** 2, g.twin_score, rtol=1e-9, atol=1e-12)
    i = int(np.flatnonzero(g.n_found == 8)[0])
    w = g.twin_score[i]
    assert g.twin_mean[i] == pytest.approx(w.mean())
    assert g.twin_median[i] == pytest.approx(np.median(w))
    assert g.twin_sd[i] == pytest.approx(w.std(ddof=1))
    assert g.contrast[i] == pytest.approx(g.target_score[i] - w.mean())
    assert g.ratio[i] == pytest.approx(g.target_score[i] / w.mean())
    assert g.rank[i] == (w < g.target_score[i]).sum()
    assert g.emp_p[i] == pytest.approx((1 + (w >= g.target_score[i]).sum()) / 9)
    assert np.nanmin(g.emp_p) >= 1 / 9 - 1e-12                         # 1/(n+1) floor
    assert g.log10_p_f[i] == pytest.approx(
        stats.f.logsf(g.target_g2[i] / w.mean(), 1, 8) / np.log(10))
    assert g.pooled["n"] == np.isfinite(g.twin_g2[g.used]).sum()
    assert g.pooled_lambda(0.5) == pytest.approx(g.pooled["lambda_median"])


# ---------------------------------------------------------------------------
# Null calibration: random targets on LD data
# ---------------------------------------------------------------------------
def test_null_aggregate_calibrated_and_ranks_uniform():
    R = 30
    zs = {"z_paired": [], "z_perm": [], "z_rank": []}
    p_mc = []
    ranks = []
    for r in range(R):
        X, _ = synth.binary_ld(M=1000, L=5000, maf=(0.1, 0.5), rho=0.5, seed=100 + r)
        ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
        T = _random_targets(np.random.default_rng(r), 50, 4900, 300, 3, step=8)
        tr = twin_background(ds, T, units="loci", n_permutations=199, seed=r)
        for key in zs:
            zs[key].append(tr.aggregate[key])
        p_mc.append(tr.aggregate["p_perm_mc"])
        full = tr.used & (tr.n_found == 8)
        ranks.append(tr.rank[full])
    rk = np.concatenate(ranks)
    counts = np.bincount(np.round(rk).astype(int), minlength=9)[:9]   # ties are rare
    print(f"\nnull calibration over {R} LD datasets x 300 random targets (k=3, 8 twins):")
    for key, v in zs.items():
        print(f"  {key}: mean {np.mean(v):+.3f}, sd {np.std(v, ddof=1):.3f}, "
              f"KS p {stats.kstest(v, 'norm').pvalue:.3f}")
    print(f"  p_perm_mc KS-uniform p {stats.kstest(p_mc, 'uniform').pvalue:.3f}; "
          f"target rank counts 0..8 {counts.tolist()} "
          f"(chi2 p {stats.chisquare(counts).pvalue:.3f})")
    for key, v in zs.items():
        v = np.array(v)
        assert abs(v.mean()) < 4 / np.sqrt(R), (key, v.mean())
        assert 0.6 < v.std(ddof=1) < 1.45, (key, v.std(ddof=1))
        assert stats.kstest(v, "norm").pvalue > 1e-3, key
    assert stats.kstest(p_mc, "uniform").pvalue > 1e-3
    assert stats.chisquare(counts).pvalue > 1e-3, counts


# ---------------------------------------------------------------------------
# Power: many weak pre-specified targets; growth with n_twins
# ---------------------------------------------------------------------------
NTWINS = (1, 2, 4, 8, 16)


def _planted(rep, n_targets=5000, spacing=10, M=2000, eps=0.012):
    L = n_targets * spacing + 200
    X, _ = synth.binary_ld(M=M, L=L, maf=(0.25, 0.5), rho=0.3, seed=10 + rep)
    rng = np.random.default_rng(rep)
    starts = np.arange(100, 100 + n_targets * spacing, spacing)
    T = np.stack([starts, starts + 1, starts + 3], axis=1)
    for t in T:
        synth.plant_xor(X, tuple(int(x) for x in t), eps, rng, eps_mode="added",
                        parity="auto", inplace=True, on_infeasible="clip")
    return hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False), T


def test_weak_targets_aggregate_power_grows_with_n_twins():
    curve = {n: [] for n in NTWINS}
    sds = {n: [] for n in NTWINS}
    found = {n: [] for n in NTWINS}
    for rep in range(2):
        ds, T = _planted(rep)
        # Each target is individually far below Bonferroni (even over the targets alone).
        lp = log10_p_chi2_1(
            twin_background(ds, T, n_twins=1, units="loci", n_permutations=0).target_g2)
        assert np.mean(lp < np.log10(0.05 / len(T))) < 0.002
        for n in NTWINS:
            tr = twin_background(ds, T, n_twins=n, units="loci", max_shift=120,
                                 n_permutations=0)
            curve[n].append(tr.aggregate["z_paired"])
            sds[n].append(tr.aggregate["sd_contrast"])
            found[n].append(tr.n_found.mean())
            if n == 8:
                assert tr.aggregate["p_paired"] < 1e-8 and tr.aggregate["valid"]
                assert tr.aggregate["z_perm"] > 5 and tr.aggregate["z_rank"] > 5
    z = {n: float(np.mean(v)) for n, v in curve.items()}
    print("\nn_twins power curve (mean aggregate z_paired over 2 replicates):")
    for n in NTWINS:
        print(f"  n_twins={n:2d}: z={z[n]:.2f}  sd(contrast)={np.mean(sds[n]):.3f}  "
              f"twins found={np.mean(found[n]):.2f}  per-replicate z={np.round(curve[n], 2)}")
    # Direction, robustly: the sd of the per-target contrast (Var(target) + Var(twin)/n)
    # shrinks monotonically in every replicate; z gains from 1 to 8 twins in every
    # replicate (by ~1.5-2.5 in 6/6 trial replicates; noise of the difference ~0.5); and
    # the returns diminish (z16 - z8 ~ 0.1-0.3 vs z2 - z1 ~ 0.6-2.4).
    for r in range(2):
        assert sds[1][r] > sds[2][r] > sds[4][r] > sds[8][r] > sds[16][r] - 0.01
        assert curve[8][r] > curve[1][r] + 0.5
    assert z[8] > z[4] > z[2] > z[1]
    assert (z[16] - z[8]) < (z[2] - z[1])


# ---------------------------------------------------------------------------
# Regionally varying inflation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1])
def test_regional_inflation_twins_beat_global_lambda(seed):
    LA, M = 2500, 2000
    XA, _ = synth.binary_ld(M=M, L=LA, maf=(0.1, 0.5), rho=0.3, seed=10 * seed + 1)
    XB, _ = synth.binary_mixture(M=M, L=LA, K=2, fst=0.2, maf=(0.1, 0.5), rho=0.3,
                                 seed=10 * seed + 2)          # region B: 2-population mixture
    ds = hgsse.Dataset.from_numpy(np.hstack([XA, XB]), min_maf=0.05, compact=False)
    lam = hgsse.scan(ds, hgsse.Topology.window(3, 6), top_k=0, histogram=True).lambda_gc
    rng = np.random.default_rng(seed)
    a = np.concatenate([rng.choice(np.arange(120, LA - 130, 3), 600, replace=False),
                        LA + rng.choice(np.arange(120, LA - 130, 3), 600, replace=False)])
    offs = np.sort(np.stack([rng.choice(np.arange(1, 7), 2, replace=False) for _ in a]), 1)
    T = np.concatenate([a[:, None], a[:, None] + offs], axis=1)
    tr = twin_background(ds, T, units="loci", max_shift=100, exclude_targets=False,
                         n_permutations=0)
    region = (a >= LA).astype(int)
    rate = {}
    for name, lp in (("global", gc_adjust_log10_p(tr.target_g2, lam)),
                     ("twin", tr.log10_p_f)):
        rate[name] = [float(np.mean(lp[(region == r) & tr.used] < np.log10(0.05)))
                      for r in (0, 1)]
    print(f"\nlambda_gc={lam:.3f}; rejection at 5 % (region A LD, region B mixture): {rate}")
    dev = {k: max(abs(x - 0.05) for x in v) for k, v in rate.items()}
    assert rate["global"][1] > 0.08                 # global lambda leaves region B inflated
    assert dev["twin"] < dev["global"]
    assert all(0.015 < x < 0.09 for x in rate["twin"])
    # The empirical rank among exchangeable twins is calibrated in both regions.
    for r in (0, 1):
        m = tr.used & (tr.n_found == 8) & (region == r)
        assert abs(np.mean(tr.emp_p[m] <= 1 / 9 + 1e-12) - 1 / 9) < 0.045


# ---------------------------------------------------------------------------
# Scan hits: selection bias, warning, columns and export
# ---------------------------------------------------------------------------
def test_scan_hits_selection_bias_warned_and_exported(tmp_path):
    X, _ = synth.binary_ld(M=1000, L=3000, maf=(0.1, 0.5), rho=0.4, seed=21)   # pure null
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
    res = hgsse.scan(ds, hgsse.Topology.window(3, 6), top_k=200, histogram=True)
    with pytest.warns(TwinSelectionWarning):
        tr = res.twins(n_twins=8)
    agg = tr.aggregate
    assert tr.selected and agg["valid"] is False
    assert agg["p_paired"] is None and agg["p_perm"] is None and agg["p_rank"] is None
    assert agg["p_perm_mc"] is None
    # Top hits of pure-null data beat their twins by construction: a huge "aggregate z".
    print(f"\nselection bias on null data: z_paired={agg['z_paired']:.1f}, "
          f"z_rank={agg['z_rank']:.1f}, pooled lambda_q95={tr.pooled['lambda_q95']:.3f}")
    assert agg["z_paired"] > 8 and agg["z_rank"] > 5
    assert "withheld" in tr.summary()
    # ... while the pooled twins remain a matched null near chi2_1.
    assert 0.7 < tr.pooled["lambda_median"] < 1.4
    h = res.hits
    for name in ("twin_n", "twin_mean", "twin_contrast", "twin_emp_p", "twin_g2",
                 "lambda_twin", "log10_p_twin", "log10_p_twin_bonf", "log10_p_twin_f"):
        assert name in h.column_names
    assert h["twin_g2"].shape == (len(h), 8)
    np.testing.assert_allclose(h["log10_p_twin"],
                               gc_adjust_log10_p(h.g2, tr.pooled["lambda_q95"]))
    assert h.meta["twins"]["aggregate"]["valid"] is False
    path = tmp_path / "hits.parquet"
    res.to_parquet(path)
    from hgsse.hits import read_parquet
    tbl, meta = read_parquet(path)
    assert "twin_g2" in tbl.column_names and meta["twins"]["n_twins"] == 8
    assert len(tbl.column("twin_g2")[0].as_py()) == 8
    # An explicit selected=False (targets from an independent discovery) is honoured.
    with warnings.catch_warnings():
        warnings.simplefilter("error", TwinSelectionWarning)
        tr2 = twin_background(ds, res.hits, selected=False, n_permutations=0)
    assert tr2.aggregate["p_paired"] is not None


def test_split_scan_hits_use_topology_blocks():
    X, _ = synth.binary_ld(M=600, L=800, maf=(0.1, 0.5), rho=0.3, seed=5)
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
    res = hgsse.scan(ds, hgsse.Topology.split((2, 2), inner_w=4, gap_min=100, gap_max=300),
                     top_k=30)
    with pytest.warns(TwinSelectionWarning):
        tr = res.twins(n_twins=4, block_shift="independent", maf_tol=0.15)
    assert tr.params["blocks"] == [2, 2] and tr.twin_shift.shape == (30, 4, 2)


def test_json_and_arrow_outputs(ld_ds, ld_targets):
    tr = twin_background(ld_ds, ld_targets, units="loci", n_permutations=99)
    d = tr.to_dict()
    json.dumps(d, allow_nan=False)
    assert d["format"] == "hgsse.twins/1" and d["n_targets"] == len(ld_targets)
    assert "lambda_q95" in d["pooled"] and "z_paired" in d["aggregate"]
    pa = pytest.importorskip("pyarrow")
    tbl = tr.to_arrow()
    assert tbl.num_rows == len(ld_targets)
    assert isinstance(tbl.schema.field("twin_g2").type, pa.ListType)
    meta = json.loads(tbl.schema.metadata[b"hgsse"])
    assert meta["n_twins"] == 8
    s = tr.summary()
    assert "z_paired" in s and "1/(n+1)" in s


@pytest.mark.slow
def test_timing_50k_targets_k4():
    rng = np.random.default_rng(0)
    M, L = 2000, 200_000
    X = (rng.random((M, L)) < rng.uniform(0.05, 0.5, L)).astype(np.uint8)
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
    T = _random_targets(rng, 0, L - 12, 50_000, 4, max_off=10)
    import time
    t0 = time.perf_counter()
    tr = twin_background(ds, T, units="loci", exclude_targets=False)
    dt = time.perf_counter() - t0
    print(f"\n50k targets x 8 twins, k=4: {dt:.2f} s, mean twins {tr.n_found.mean():.2f}")
    assert dt < 30
