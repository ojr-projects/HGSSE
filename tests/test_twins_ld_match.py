"""M7.10: opt-in twins matched on the LD inside the tuple (``ld_match="r2"`` / ``"margins"``).
Synthetic data only; the primary gate on neutral coalescent data is
validation/twins_ld.py."""

import warnings

import numpy as np
import pytest

import hgsse
from hgsse import synth

pytestmark = pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")

if hgsse.core_available():
    from hgsse.calibrate import twin_background

QUIET = dict(selected=False, n_permutations=0)


@pytest.fixture(scope="module")
def ld_data():
    X, _ = synth.binary_ld(M=800, L=3000, maf=(0.1, 0.5), rho=0.6, seed=1)
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
    rng = np.random.default_rng(0)
    s = rng.integers(50, 2900, 200)
    return X, ds, np.stack([s, s + 2, s + 5], axis=1)


def _r(X, a, b):
    """Minor-allele-oriented correlation of columns a, b."""
    xa, xb = X[:, a].astype(float), X[:, b].astype(float)
    r = np.corrcoef(xa, xb)[0, 1]
    return r * (1 if xa.mean() <= 0.5 else -1) * (1 if xb.mean() <= 0.5 else -1)


def test_default_is_unchanged_by_ld_match_none(ld_data):
    _, ds, T = ld_data
    a = twin_background(ds, T, units="loci", **QUIET)
    b = twin_background(ds, T, units="loci", ld_match=None, **QUIET)
    assert np.array_equal(a.twin_columns, b.twin_columns)
    assert a.aggregate["z_rank"] == b.aggregate["z_rank"]
    assert a.ld_target is None and "target_ld_r2" not in a.target_table()
    assert a.params["ld_match"] is None and a.params["ld_tol"] is None


def test_ld_values_match_numpy(ld_data):
    X, ds, T = ld_data
    tr = twin_background(ds, T, units="loci", ld_match="r2", **QUIET)
    for i in (0, 7, 33):
        want = np.mean([_r(X, T[i, a], T[i, b]) ** 2 for a, b in ((0, 1), (0, 2), (1, 2))])
        assert tr.ld_target[i] == pytest.approx(want, abs=1e-9)
        tl = tr.twin_columns[i, 0]
        want = np.mean([_r(X, tl[a], tl[b]) ** 2 for a, b in ((0, 1), (0, 2), (1, 2))])
        assert tr.ld_twin[i, 0] == pytest.approx(want, abs=1e-9)


@pytest.mark.parametrize("mode,tol", [("r2", 0.02), ("margins", 0.1)])
def test_twins_satisfy_the_ld_tolerance(ld_data, mode, tol):
    X, ds, T = ld_data
    tr = twin_background(ds, T, units="loci", ld_match=mode, ld_tol=tol, **QUIET)
    assert tr.params["ld_match"] == mode and tr.params["ld_tol"] == tol
    assert tr.params["ld_pairs_per_target"] == 3
    ok = tr.twin_columns[:, :, 0] >= 0
    assert ok.mean() > 0.8
    if mode == "r2":
        d = np.abs(tr.ld_twin - tr.ld_target[:, None])[ok]
        assert np.all(d <= tol + 1e-9)
    else:
        for i in range(0, len(T), 17):
            for j in np.flatnonzero(ok[i]):
                tl = tr.twin_columns[i, j]
                for a, b in ((0, 1), (0, 2), (1, 2)):
                    assert abs(_r(X, tl[a], tl[b]) - _r(X, T[i, a], T[i, b])) <= tol + 1e-9
    # the matched twins are closer to the target's LD than unmatched ones
    off = twin_background(ds, T, units="loci", **QUIET)
    dm = np.nanmean(np.abs(np.nanmean(tr.ld_twin, 1) - tr.ld_target))
    r2_off = twin_background(ds, T, units="loci", ld_match="r2", ld_tol=10.0, **QUIET)
    assert np.array_equal(r2_off.twin_columns, off.twin_columns)   # tol 10 = no constraint
    d0 = np.nanmean(np.abs(np.nanmean(r2_off.ld_twin, 1) - r2_off.ld_target))
    assert dm < d0


def test_independent_blocks_use_within_block_pairs(ld_data):
    X, ds, T = ld_data
    T4 = np.stack([T[:, 0], T[:, 0] + 3, (T[:, 0] + 1500) % 2850 + 60,
                   (T[:, 0] + 1500) % 2850 + 62], axis=1)
    tr = twin_background(ds, T4, units="loci", blocks=(2, 2), block_shift="independent",
                         ld_match="margins", ld_tol=0.1, **QUIET)
    assert tr.params["ld_pairs_per_target"] == 2
    ok = tr.twin_columns[:, :, 0] >= 0
    i, j = np.argwhere(ok)[5]
    tl = tr.twin_columns[i, j]
    assert abs(_r(X, tl[0], tl[1]) - _r(X, T4[i, 0], T4[i, 1])) <= 0.1 + 1e-9
    assert abs(_r(X, tl[2], tl[3]) - _r(X, T4[i, 2], T4[i, 3])) <= 0.1 + 1e-9
    # singleton blocks have no pairs: no constraint, same twins as without ld_match
    T2 = T4[:, [0, 2]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = twin_background(ds, T2, units="loci", blocks=(1, 1), block_shift="independent",
                            ld_match="r2", **QUIET)
        b = twin_background(ds, T2, units="loci", blocks=(1, 1), block_shift="independent",
                            **QUIET)
    assert np.array_equal(a.twin_columns, b.twin_columns)


def test_ld_match_nested_and_deterministic(ld_data):
    _, ds, T = ld_data
    a = twin_background(ds, T, 4, units="loci", ld_match="margins", widen=None, **QUIET)
    b = twin_background(ds, T, 8, units="loci", ld_match="margins", widen=None, **QUIET)
    c = twin_background(ds, T, 8, units="loci", ld_match="margins", widen=None, **QUIET)
    assert np.array_equal(b.twin_columns, c.twin_columns)
    full = (a.n_found == 4) & (b.n_found >= 4)
    assert np.array_equal(a.twin_columns[full], b.twin_columns[full, :4])


def test_ld_match_validation(ld_data):
    _, ds, T = ld_data
    with pytest.raises(ValueError, match="ld_match"):
        twin_background(ds, T, units="loci", ld_match="d_prime", **QUIET)
    with pytest.raises(ValueError, match="ld_tol needs"):
        twin_background(ds, T, units="loci", ld_tol=0.1, **QUIET)
    with pytest.raises(ValueError, match="ld_tol"):
        twin_background(ds, T, units="loci", ld_match="r2", ld_tol=-1, **QUIET)
