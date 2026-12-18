"""M10 (plan §21): nearest-first twin search, ``twin_background(..., search="nearest")``.

One rule at every k and sequence length: the match criterion is never relaxed, eligible
shifts are taken in order of distance from ``min_shift`` outward to the sequence ends (no
default ``max_shift``, no automatic widening, no short-sequence test), ties broken by the
seeded hash, fewer than ``n_twins`` twins is a normal outcome (one summary warning per call).
The heavy calibration / power sweep is ``validation/repro/repro_twins_nearest.py``."""

import warnings

import numpy as np
import pytest
from scipy import stats

import hgsse
from hgsse import synth

pytestmark = pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")

if hgsse.core_available():
    from hgsse.calibrate import TwinShortfallWarning, twin_background

QUIET = dict(selected=False, n_permutations=0)
NEAR = dict(QUIET, search="nearest")


def _random_targets(rng, lo, hi, n, k, max_off=6, step=1):
    a = rng.choice(np.arange(lo, hi, step), n, replace=False)
    offs = np.sort(np.stack([rng.choice(np.arange(1, max_off + 1), k - 1, replace=False)
                             for _ in range(n)]), axis=1)
    return np.concatenate([a[:, None], a[:, None] + offs], axis=1)


@pytest.fixture(scope="module")
def ld_ds():
    X, _ = synth.binary_ld(M=800, L=2500, maf=(0.05, 0.5), rho=0.5, seed=3)
    return hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)


def _short_invalid(L, seed, M=600):
    X, _ = synth.binary_ld(M=M, L=L, maf=(0.05, 0.5), rho=0.2, seed=seed)
    rng = np.random.default_rng(seed + 7)
    X[:, rng.choice(L, L // 2, replace=False)] = 0
    return hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)


def _valid_targets(ds, k, n, seed):
    v = np.flatnonzero(np.asarray(ds.col_valid) != 0)
    rng = np.random.default_rng(seed)
    return np.array([np.sort(rng.choice(v, k, replace=False)) for _ in range(n)])


def _arrays(tr):
    return (tr.twin_columns, tr.twin_shift, tr.n_found, tr.widen_level, tr.n_eligible,
            tr.min_shift_used, tr.min_shift_level, tr.max_shift_used, tr.twin_g2,
            tr.target_g2, tr.used)


# ---------------------------------------------------------------------------
# Switch, determinism, staged identity
# ---------------------------------------------------------------------------
def test_staged_is_default_and_unchanged(ld_ds):
    T = _random_targets(np.random.default_rng(0), 20, 2400, 80, 3, step=7)
    a = twin_background(ld_ds, T, units="loci", seed=4, **QUIET)
    b = twin_background(ld_ds, T, units="loci", seed=4, search="staged", prefer="random",
                        **QUIET)
    for x, y in zip(_arrays(a), _arrays(b)):
        np.testing.assert_array_equal(x, y)
    assert a.params["search"] == "staged" and a.params["prefer"] == "random"
    # M7.12: staged reports twins per target and the eligible shifts; no distance summary
    assert "twin_distance" not in a.params and "eligible_shifts" in a.params
    assert a.params["twins_per_target"]["n_short"] == int(a.shortfall.sum())
    with pytest.raises(ValueError, match="search"):
        twin_background(ld_ds, T, units="loci", search="closest", **QUIET)


def test_nearest_deterministic_and_seeded_ties(ld_ds):
    T = _random_targets(np.random.default_rng(1), 20, 2400, 60, 2, step=7)
    a = twin_background(ld_ds, T, units="loci", seed=7, **NEAR)
    b = twin_background(ld_ds, T, units="loci", seed=7, **NEAR)
    for x, y in zip(_arrays(a), _arrays(b)):
        np.testing.assert_array_equal(x, y)
    c = twin_background(ld_ds, T, units="loci", seed=8, **NEAR)
    da = np.sort(np.abs(a.twin_shift[:, :, 0]), axis=1)
    dc = np.sort(np.abs(c.twin_shift[:, :, 0]), axis=1)
    # another seed only breaks left / right ties differently: same distances, except where
    # the tie at the farthest distance falls on the other side (a different twin there)
    assert np.mean(np.all(da == dc, axis=1)) > 0.9
    assert a.params["search"] == "nearest" and a.params["prefer"] == "nearest"


def test_nearest_takes_eligible_shifts_in_order_of_distance(ld_ds):
    """Brute force: with every candidate identifiable-agnostic (exclude_unidentifiable=False)
    the twins are exactly the eligible shifts (valid, MAF match, exclusion, min_shift) with
    the smallest |shift|, over the whole sequence (tight tolerance: beyond the first radius)."""
    T = _random_targets(np.random.default_rng(2), 10, 2480, 40, 2, step=13, max_off=4)
    tol = 0.01
    tr = twin_background(ld_ds, T, units="loci", maf_tol=tol, exclude_unidentifiable=False,
                         exclude_targets=False, **NEAR)
    maf = np.minimum(ld_ds.col_freq, 1 - ld_ds.col_freq)
    valid = np.asarray(ld_ds.col_valid) != 0
    L = ld_ds.L
    def eligible(t, ms):
        el = []
        for s in range(-(L - 1), L):
            u = t + s
            if abs(s) < ms or u.min() < 0 or u.max() >= L or not valid[u].all():
                continue
            if np.any(np.abs(maf[u] - maf[t]) > tol + 1e-6) or set(u) & set(t):
                continue
            el.append(abs(s))
        return np.sort(np.array(el, int))

    far = fell_back = 0
    for i, t in enumerate(T):
        el = eligible(t, t[1] - t[0] + 1)
        lev = 0
        if el.size < 8:                 # the overlap fallback: from 1, kept if it finds more
            el1 = eligible(t, 1)
            if min(8, el1.size) > el.size:
                el, lev = el1, 2
        got = np.sort(np.abs(tr.twin_shift[i, :tr.n_found[i], 0]))
        assert tr.n_found[i] == min(8, el.size)
        np.testing.assert_array_equal(got, el[:tr.n_found[i]])
        assert tr.min_shift_level[i] == lev
        far += int(got.size and got.max() > 200)
        fell_back += lev == 2
    assert far > 0                      # some twins lie beyond the staged max_shift (200)
    assert 0 < fell_back < len(T)
    assert np.all(tr.widen_level == 0)


# ---------------------------------------------------------------------------
# The match is never relaxed; variable twin counts; one summary warning
# ---------------------------------------------------------------------------
def test_match_never_relaxed_and_variable_counts(ld_ds):
    T = _random_targets(np.random.default_rng(3), 20, 2400, 120, 3, step=7)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        tr = twin_background(ld_ds, T, units="loci", maf_tol=0.03, **NEAR)
    maf = np.minimum(ld_ds.col_freq, 1 - ld_ds.col_freq)
    ok = tr.twin_columns[:, :, 0] >= 0
    d = np.abs(maf[tr.twin_columns] - maf[tr.target_columns][:, None, :])
    assert np.all(d[ok] <= 0.03 + 1e-6)
    assert np.all(np.asarray(ld_ds.col_valid)[tr.twin_columns[ok]] != 0)
    assert tr.params["widen"] == [] and tr.params["n_widen_tol"] == 0
    assert not tr.params["widen_tol_available"] and np.all(tr.widen_level == 0)
    # variable counts: some full, some short, some with none
    assert (tr.n_found == 8).any() and ((tr.n_found > 0) & (tr.n_found < 8)).any()
    assert (tr.n_found == 0).any()
    np.testing.assert_array_equal(tr.used, tr.target_valid & ~tr.target_unidentifiable
                                  & (tr.n_found > 0))
    assert np.isfinite(tr.aggregate["z_rank"])
    tp = tr.params["twins_per_target"]
    assert tp["n_no_twins"] == int((tr.n_found == 0).sum())
    assert tp["n_short"] == int(tr.shortfall.sum())
    assert tp["median"] == float(np.median(tr.n_found))
    dist = tr.params["twin_distance"]
    assert dist["n"] == int(ok.sum()) and dist["min"] >= 1
    # exactly one summary warning for the call
    sw = [w for w in rec if issubclass(w.category, TwinShortfallWarning)]
    assert len(sw) == 1 and "search='nearest'" in str(sw[0].message)
    d = tr.to_dict()
    assert d["params"]["twins_per_target"]["n_no_twins"] == tp["n_no_twins"]


def test_no_warning_when_every_target_complete(ld_ds):
    T = _random_targets(np.random.default_rng(4), 20, 2400, 40, 2, step=7)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        tr = twin_background(ld_ds, T, units="loci", **NEAR)
    assert np.all(tr.n_found == 8)
    assert not any(issubclass(w.category, TwinShortfallWarning) for w in rec)
    # a few short targets (under 10 %, none without twins) are not worth a warning
    v = np.flatnonzero(np.asarray(ld_ds.col_valid) != 0)
    T2 = np.concatenate([T, [[v[0], v[-2]]]])          # spans the sequence: few shifts
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        tr = twin_background(ld_ds, T2, units="loci", maf_tol=0.45, **NEAR)
    assert 0 < tr.shortfall.sum() < 0.1 * len(T2) and (tr.n_found > 0).all()
    assert not any(issubclass(w.category, TwinShortfallWarning) for w in rec)


# ---------------------------------------------------------------------------
# Parameter interactions
# ---------------------------------------------------------------------------
def test_parameter_interactions(ld_ds):
    T = _random_targets(np.random.default_rng(5), 20, 2400, 60, 2, step=7)
    with pytest.raises(ValueError, match="prefer"):
        twin_background(ld_ds, T, units="loci", prefer="random", **NEAR)
    # explicit max_shift: a hard cap on the distance
    tr = twin_background(ld_ds, T, units="loci", max_shift=12, maf_tol=0.05, **NEAR)
    ok = tr.twin_columns[:, :, 0] >= 0
    assert np.all(np.abs(tr.twin_shift[:, :, 0])[ok] <= 12)
    assert np.all(tr.max_shift_used <= 12) and tr.params["max_shift"] == 12
    # explicit min_shift: the search starts there, no fallback
    tr = twin_background(ld_ds, T, units="loci", min_shift=30, **NEAR)
    ok = tr.twin_columns[:, :, 0] >= 0
    assert np.all(np.abs(tr.twin_shift[:, :, 0])[ok] >= 30)
    assert np.all(tr.min_shift_level == -1) and np.all(tr.min_shift_used == 30)
    # default: no max_shift (the radius reached is reported), no widening levels
    tr = twin_background(ld_ds, T, units="loci", **NEAR)
    assert tr.params["max_shift"] is None and tr.params["widen"] == []
    assert np.all(tr.max_shift_used <= ld_ds.L - 1)
    # explicit widen levels are honoured: tolerance levels relax the match and mark it
    tight = dict(units="loci", maf_tol=0.004, max_shift=40)
    base = twin_background(ld_ds, T, widen=None, **tight, **NEAR)
    wid = twin_background(ld_ds, T, widen=((1, 4),), **tight, **NEAR)
    assert wid.params["widen_tol_available"] and wid.params["widen_tol_scope"] == "all"
    assert wid.params["n_widen_tol"] == int((wid.widen_level == 1).sum()) > 0
    assert wid.n_found.mean() > base.n_found.mean()
    np.testing.assert_array_equal(wid.twin_columns[wid.widen_level == 0],
                                  base.twin_columns[wid.widen_level == 0])


def test_min_shift_overlap_fallback_one_rule():
    """Targets spanning most of a short sequence: span + 1 leaves no room, so the search
    starts again from 1 (overlapping shifts; exclusion keeps the loci distinct). Targets with
    n_twins twins at span + 1 keep it. The same rule at k = 2 and 3."""
    X, _ = synth.binary_ld(M=800, L=200, maf=(0.1, 0.5), rho=0.2, seed=1)
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
    for k in (2, 3):
        wide = np.array([[10 + i, 150 + i] if k == 2 else [10 + i, 80, 150 + i]
                         for i in range(20)])
        narrow = np.array([[100 + i, 102 + i] if k == 2 else [100 + i, 101 + i, 103 + i]
                           for i in range(0, 40, 4)])
        tr = twin_background(ds, np.concatenate([wide, narrow]), units="loci", **NEAR)
        w = np.arange(len(tr)) < len(wide)
        assert np.all(tr.min_shift_level[w] == 2) and np.all(tr.min_shift_used[w] == 1)
        assert tr.n_found[w].mean() > 4
        assert np.all(tr.min_shift_level[~w] == 0)
        for i in np.flatnonzero(w):
            for j in range(tr.n_found[i]):
                twin = tr.twin_columns[i, j] // ds.c
                assert not set(twin.tolist()) & set(tr.target_loci[i].tolist())


# ---------------------------------------------------------------------------
# Every twins path
# ---------------------------------------------------------------------------
def test_paths_blocks_strata_ld_onehot_complete_case_hits(ld_ds):
    rng = np.random.default_rng(6)
    T = _random_targets(rng, 20, 2400, 50, 3, step=7)
    tr = twin_background(ld_ds, T, units="loci", blocks=(1, 2), block_shift="independent",
                         **NEAR)
    ok = tr.twin_columns[:, :, 0] >= 0
    assert tr.n_found.mean() > 7 and tr.twin_shift.shape[2] == 2
    tl = tr.twin_columns // ld_ds.c
    assert np.all(np.diff(np.sort(tl[ok], axis=1), axis=1) > 0)          # distinct loci
    lab = rng.integers(0, 2, ld_ds.M)
    tr = twin_background(ld_ds, T, units="loci", strata=lab, **NEAR)
    assert tr.params["strata"] and tr.n_found.mean() > 7
    tr = twin_background(ld_ds, T, units="loci", ld_match="r2", **NEAR)
    assert tr.ld_twin is not None and tr.params["ld_match"] == "r2"
    okl = tr.twin_columns[:, :, 0] >= 0
    assert np.all(np.abs(tr.ld_twin[okl] - np.repeat(tr.ld_target[:, None], 8, 1)[okl])
                  <= 0.05 + 1e-9)
    # onehot channels
    codes, _ = synth.dna_background(M=600, L=800, maf=(0.05, 0.5), rho=0.3,
                                    third_allele_rate=0.2, seed=4)
    dso = hgsse.Dataset.from_numpy(codes, alphabet="DNA", reduction="onehot", min_maf=0.05)
    vc = np.flatnonzero(dso.col_valid)
    To = []
    for l0 in rng.choice(np.arange(10, dso.L - 20, 9), 40, replace=False):
        row = [int(rng.choice(vc[vc // dso.c == l])) for l in (l0, l0 + 3)
               if (vc // dso.c == l).any()]
        if len(row) == 2:
            To.append(row)
    tr = twin_background(dso, np.array(To), maf_tol=0.15, **NEAR)
    okc = tr.twin_columns >= 0
    assert np.all((tr.twin_columns % dso.c)[okc]
                  == np.broadcast_to((np.array(To) % dso.c)[:, None, :], okc.shape)[okc])
    # complete-case data
    X, _ = synth.binary_ld(400, 600, maf=(0.25, 0.5), rho=0.4, seed=6)
    Xm = X.astype(np.int16)
    Xm[rng.random(X.shape) < 0.04] = -1
    dcc = hgsse.Dataset.from_numpy(Xm, alphabet="binary", missing="complete_case")
    Tc = _random_targets(rng, 10, 580, 30, 2, step=5)
    tr = twin_background(dcc, Tc, units="loci", **NEAR)
    assert tr.n_found.mean() > 7 and np.isfinite(tr.aggregate["z_rank"])
    # scan hits pass search= through Hits.twins
    res = hgsse.scan(ld_ds, hgsse.Topology.window(2, 3), top_k=20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        th = res.hits.twins(ld_ds, 4, search="nearest")
    assert th.params["search"] == "nearest" and res.hits.meta["twins"]["params"]["search"] \
        == "nearest"


# ---------------------------------------------------------------------------
# Fast null calibration (the full sweep: validation/repro/repro_twins_nearest.py)
# ---------------------------------------------------------------------------
def test_nearest_null_calibration_fast():
    z, p = [], []
    R = 60
    for r in range(R):
        k = 2 + r % 2
        if r % 3 == 2:
            ds = _short_invalid(200, seed=8000 + r)
            T = _valid_targets(ds, k, 40, seed=r)
        else:
            X, _ = synth.binary_ld(M=500, L=1500, maf=(0.1, 0.5), rho=0.5, seed=8100 + r)
            ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
            T = _random_targets(np.random.default_rng(r), 20, 1450, 100, k, step=7)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", TwinShortfallWarning)
            tr = twin_background(ds, T, units="loci", seed=r, **NEAR)
        z.append(tr.aggregate["z_rank"])
        p.append(tr.aggregate["p_rank"])
    z, p = np.array(z), np.array(p)
    print(f"\nnearest: z_rank mean {z.mean():+.3f} sd {z.std(ddof=1):.2f}, "
          f"5 % rejections {np.mean(p < 0.05):.3f}")
    assert abs(z.mean()) < 0.3 and 0.7 < z.std(ddof=1) < 1.3
    assert stats.binom.cdf((p < 0.05).sum(), R, 0.05) > 0.001
    assert stats.binom.sf((p < 0.05).sum() - 1, R, 0.05) > 0.001
