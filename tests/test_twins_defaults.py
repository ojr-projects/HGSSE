"""M7.6b twins defaults (plan §16.15 / §16.17): z_rank primary, replacement pool drawn in
rounds (exact nestedness), widen at k >= 3, exclude_targets="auto", max_shift = max(200,
2 x span) capped at L - 1, a min_shift that degrades on short sequences (with the per-target
eligible-shift count and fallback level), and the warning for plain-array targets.
Synthetic data only."""

import warnings

import numpy as np
import pytest
from scipy import stats

import hgsse
from hgsse import synth

pytestmark = pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")

if hgsse.core_available():
    from hgsse.calibrate import (_AUTO_WIDEN, _AUTO_WIDEN_K2, _AUTO_WIDEN_K3, _DEFAULT_WIDEN,
                                 WIDEN_K2_TOLERANCE_TAIL, TwinSelectionWarning,
                                 TwinShortfallWarning, TwinTargetsWarning, twin_background)

QUIET = dict(selected=False, n_permutations=0)


def _random_targets(rng, lo, hi, n, k, max_off=6, step=1):
    a = rng.choice(np.arange(lo, hi, step), n, replace=False)
    offs = np.sort(np.stack([rng.choice(np.arange(1, max_off + 1), k - 1, replace=False)
                             for _ in range(n)]), axis=1)
    return np.concatenate([a[:, None], a[:, None] + offs], axis=1)


@pytest.fixture(scope="module")
def ld_ds():
    X, _ = synth.binary_ld(M=1000, L=4000, maf=(0.1, 0.5), rho=0.5, seed=3)
    return hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)


def _short(L, n=200, seed=1, frac=0.6):
    """A short sequence with triples spanning most of it (HIVdb-like Window(3, L-1))."""
    X, _ = synth.binary_ld(M=800, L=L, maf=(0.1, 0.5), rho=0.2, seed=seed)
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
    rng = np.random.default_rng(seed)
    T = []
    while len(T) < n:
        t = np.sort(rng.choice(L, 3, replace=False))
        if t[-1] - t[0] >= frac * L:
            T.append(t)
    return ds, np.array(T)


# ---------------------------------------------------------------------------
# 1. z_rank is the primary aggregate
# ---------------------------------------------------------------------------
def test_z_rank_is_primary(ld_ds):
    T = _random_targets(np.random.default_rng(1), 50, 3900, 100, 3, step=11)
    tr = twin_background(ld_ds, T, units="loci", selected=False, n_permutations=49)
    a = tr.aggregate
    assert a["primary"] == "rank"
    assert a["z"] == a["z_rank"] and a["p"] == a["p_rank"]
    assert a["log10_p"] == a["log10_p_rank"]
    for key in ("z_paired", "z_perm", "p_paired", "p_perm", "p_perm_mc"):   # kept
        assert key in a
    s = tr.summary()
    assert s.index("z_rank") < s.index("z_perm") < s.index("z_paired")
    assert "p_rank" in s and "(primary)" in s
    assert "z_rank" in repr(tr)
    assert tr.to_dict()["aggregate"]["primary"] == "rank"
    with pytest.warns(TwinSelectionWarning):
        sel = twin_background(ld_ds, T, units="loci", selected=True, n_permutations=0)
    assert sel.aggregate["p"] is None and sel.aggregate["log10_p"] is None
    assert sel.aggregate["z"] == sel.aggregate["z_rank"]


# ---------------------------------------------------------------------------
# 2. Replacement pool in rounds; widen default at k >= 3
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def unidentifiable_ds():
    """LD blocks copied from 2 founders: most 2+2 tuples are unidentifiable
    (validation/repro/repro_twin_pool_shortfall.py)."""
    rng = np.random.default_rng(0)
    M, Lc = 800, 600
    X = np.zeros((M, 2 * Lc), np.uint8)
    for b in range(0, 2 * Lc, 30):
        f = rng.integers(0, 2, (2, 30), dtype=np.uint8)
        X[:, b:b + 30] = f[rng.integers(0, 2, M)] ^ (rng.random((M, 30)) < 0.005)
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
    n = 3000
    s1, s2 = rng.integers(0, Lc - 6, n), rng.integers(Lc, 2 * Lc - 6, n)
    T = np.stack([s1, s1 + rng.integers(1, 6, n), s2, s2 + rng.integers(1, 6, n)], 1)
    T = T[np.asarray(ds.col_valid)[T].all(1)]
    from hgsse._native import core
    a = core().annotate_columns(ds.bits, np.ascontiguousarray(T), False, 0)
    return ds, T[a["unidentifiable"] == 0][:150], float(a["unidentifiable"].mean())


def test_pool_rounds_fill_unidentifiable_twins_and_stay_nested(unidentifiable_ds):
    ds, T, frac_unid = unidentifiable_ds
    assert frac_unid > 0.5
    kw = dict(blocks=(2, 2), block_shift="independent", max_shift=200, widen=None, **QUIET)
    tr8 = twin_background(ds, T, 8, **kw)
    # before M7.6b the fixed pool of 14 candidates gave ~1-3 twins per target here
    assert tr8.n_found.mean() > 7.9 and tr8.shortfall.mean() < 0.02
    assert not tr8.target_unidentifiable.any()
    from hgsse._native import core
    found = tr8.twin_columns[tr8.twin_columns[:, :, 0] >= 0]
    a = core().annotate_columns(ds.bits, np.ascontiguousarray(found), False, 0)
    assert not a["unidentifiable"].any()                       # every kept twin is a test
    # exact nestedness: the first m twins of n_twins=8 (or 32) are the n_twins=m twins
    for m in (1, 3):
        trm = twin_background(ds, T, m, **kw)
        full = trm.n_found == m
        assert full.mean() > 0.95
        np.testing.assert_array_equal(trm.twin_columns[full], tr8.twin_columns[full, :m])
    tr32 = twin_background(ds, T, 32, **kw)
    full = tr8.n_found == 8
    np.testing.assert_array_equal(tr32.twin_columns[full, :8], tr8.twin_columns[full])
    # joint shifts too
    kj = dict(kw, block_shift="joint")
    j8, j3 = twin_background(ds, T, 8, **kj), twin_background(ds, T, 3, **kj)
    full = j3.n_found == 3
    np.testing.assert_array_equal(j3.twin_columns[full], j8.twin_columns[full, :3])


def test_pool_rounds_stop_when_shifts_run_out(ld_ds):
    T = _random_targets(np.random.default_rng(2), 100, 3800, 20, 3, step=37)
    tr = twin_background(ld_ds, T, units="loci", max_shift=6, widen=None, **QUIET)
    # few eligible shifts: every eligible, identifiable shift is used, none invented
    assert np.all(tr.n_found <= tr.n_eligible)
    assert np.all(np.abs(tr.twin_shift[tr.twin_columns[:, :, 0] >= 0]) <= 6)


def test_widen_default_depends_on_k(ld_ds):
    rng = np.random.default_rng(3)
    T2 = _random_targets(rng, 50, 3900, 60, 2, step=13)
    T3 = _random_targets(rng, 50, 3900, 60, 3, step=13)
    t2 = twin_background(ld_ds, T2, units="loci", **QUIET)
    t3 = twin_background(ld_ds, T3, units="loci", **QUIET)
    # M7.6c: at k = 2 "auto" widens the shift range only, and only on short sequences
    # (M7.6e: the M7.6d tolerance tail is opt-in, WIDEN_K2_TOLERANCE_TAIL)
    assert t2.params["widen"] == [list(x) for x in _AUTO_WIDEN_K2]
    assert t2.params["widen_requested"] == "auto" and t2.params["widen_scope"] == "short_sequence"
    assert t3.params["widen_scope"] == "all"
    assert _AUTO_WIDEN_K2 == ((2.0, 1.0), (4.0, 1.0))
    assert not t2.params["widen_tol_available"] and t2.params["widen_tol_scope"] == "none"
    assert t2.params["n_widen_tol"] == 0
    assert np.all(t2.widen_level == 0)                  # L = 4000: never widened at k = 2
    # M7.10: "auto" widens the shift range first (tol factor 1; at k >= 4 only that), with
    # two tolerance levels last at k = 3; True keeps the old levels
    assert t3.params["widen"] == [list(x) for x in _AUTO_WIDEN_K3]
    assert all(b == 1.0 for _, b in _AUTO_WIDEN)
    T4 = _random_targets(rng, 50, 3900, 60, 4, step=13)
    assert twin_background(ld_ds, T4, units="loci", **QUIET).params["widen"] == \
        [list(x) for x in _AUTO_WIDEN]
    assert twin_background(ld_ds, T3, units="loci", widen=None, **QUIET).params["widen"] == []
    assert twin_background(ld_ds, T3, units="loci", widen=False, **QUIET).params["widen"] == []
    assert twin_background(ld_ds, T2, units="loci", widen=True, **QUIET).params["widen"] == \
        [list(x) for x in _DEFAULT_WIDEN]
    with pytest.raises(ValueError, match="widen"):
        twin_background(ld_ds, T2, units="loci", widen="always", **QUIET)


# ---------------------------------------------------------------------------
# 3. exclude_targets="auto"; 4. max_shift default
# ---------------------------------------------------------------------------
def test_exclude_targets_auto(ld_ds):
    rng = np.random.default_rng(4)
    sparse = _random_targets(rng, 50, 3900, 100, 3, step=31)    # 300 / 4000 = 7.5 %
    dense = _random_targets(rng, 50, 3900, 400, 3, step=9)      # 1200 / 4000 = 30 %
    ts = twin_background(ld_ds, sparse, units="loci", widen=None, **QUIET)
    td = twin_background(ld_ds, dense, units="loci", widen=None, **QUIET)
    assert ts.params["exclude_targets"] is True and ts.params["target_locus_cover"] < 0.1
    assert td.params["exclude_targets"] is False and td.params["target_locus_cover"] > 0.1
    assert ts.params["exclude_targets_requested"] == "auto"
    tl = set(sparse.ravel().tolist())
    used = ts.twin_columns[ts.twin_columns[:, :, 0] >= 0]
    assert not set(used.ravel().tolist()) & tl
    # dense targets: twins may sit on other targets' loci (more eligible shifts)
    used = td.twin_columns[td.twin_columns[:, :, 0] >= 0]
    assert set(used.ravel().tolist()) & set(dense.ravel().tolist())
    forced = twin_background(ld_ds, dense, units="loci", widen=None, exclude_targets=True,
                             **QUIET)
    assert forced.params["exclude_targets"] is True
    assert forced.n_eligible.mean() < td.n_eligible.mean()
    assert twin_background(ld_ds, sparse, units="loci", exclude_targets=False,
                           **QUIET).params["exclude_targets"] is False
    with pytest.raises(ValueError, match="exclude_targets"):
        twin_background(ld_ds, sparse, units="loci", exclude_targets="yes", **QUIET)


def test_max_shift_default_scales_with_span_and_caps_at_L(ld_ds):
    T = np.array([[100, 101, 103], [1000, 1060, 1150], [3000, 3100, 3300]])
    tr = twin_background(ld_ds, T, units="loci", widen=None, **QUIET)
    np.testing.assert_array_equal(tr.max_shift_used, [200, 300, 600])
    assert tr.params["max_shift"] is None
    ok = tr.twin_columns[:, :, 0] >= 0
    lim = np.broadcast_to(tr.max_shift_used[:, None], ok.shape)
    assert np.all(np.abs(tr.twin_shift[:, :, 0])[ok] <= lim[ok])
    fixed = twin_background(ld_ds, T, units="loci", max_shift=150, widen=None, **QUIET)
    np.testing.assert_array_equal(fixed.max_shift_used, [150, 150, 150])
    assert fixed.params["max_shift"] == 150
    ds, Ts = _short(100, n=20)
    sh = twin_background(ds, Ts, units="loci", widen=None, **QUIET)
    assert np.all(sh.max_shift_used == 99)                                   # L - 1
    assert np.all(twin_background(ds, Ts, units="loci", max_shift=500, widen=None,
                                  **QUIET).max_shift_used == 99)


# ---------------------------------------------------------------------------
# 6. Short sequences: min_shift fallback, eligible counts, warning
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("L", [100, 200, 300])
def test_short_sequence_defaults_produce_twins(L):
    ds, T = _short(L)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        tr = twin_background(ds, T, units="loci", **QUIET)
    print(f"\nL={L}: twins found {tr.n_found.mean():.2f}, short {tr.shortfall.mean():.1%}, "
          f"median eligible {np.median(tr.n_eligible)}, fallback levels "
          f"{np.unique(tr.min_shift_level, return_counts=True)}, widen levels "
          f"{np.bincount(tr.widen_level)}, exclude_targets {tr.params['exclude_targets']}")
    # without overrides (HIVdb needed min_shift, max_shift, exclude_targets and widen)
    assert tr.n_found.mean() > 7 and tr.used.mean() > 0.9
    assert np.all(tr.min_shift_level >= 1)              # span + 1 never fits here
    assert tr.params["exclude_targets"] is False         # targets cover most loci
    ok = tr.twin_columns[:, :, 0] >= 0
    s = np.abs(tr.twin_shift[:, :, 0])
    lim = np.broadcast_to(tr.min_shift_used[:, None], ok.shape)
    assert np.all(s[ok] >= lim[ok])
    for i in range(len(T)):                            # twins never share a target locus
        for j in range(tr.n_found[i]):
            assert not set((tr.twin_columns[i, j] // ds.c).tolist()) & set(T[i].tolist())
    sw = [w for w in rec if issubclass(w.category, TwinShortfallWarning)]
    # M7.12: one warning per call, only when the outcome is short (>= 10 % short or a target
    # with none); the eligible-shift numbers are in params
    assert len(sw) == int(tr.shortfall.mean() >= 0.1 or (tr.n_found == 0).any())
    es = tr.params["eligible_shifts"]
    assert es["median"] == np.median(tr.n_eligible) and es["threshold"] == 16
    assert es["n_below_threshold"] == int((tr.n_eligible < 16).sum())
    d = tr.to_dict()
    assert "median_n_eligible" in d and "min_shift_level_counts" in d
    t = tr.target_table()
    for key in ("twin_n_eligible", "twin_min_shift", "twin_min_shift_level", "twin_max_shift"):
        assert t[key].shape == (len(T),)
    # the pre-M7.6b defaults find nothing here
    old = twin_background(ds, T, units="loci", max_shift=200, exclude_targets=True,
                          widen=None, **QUIET)
    assert old.n_found.mean() < 1


def test_long_sequence_geometry_unchanged(ld_ds):
    T = _random_targets(np.random.default_rng(5), 50, 3900, 200, 3, step=17)
    with warnings.catch_warnings():
        warnings.simplefilter("error", TwinShortfallWarning)          # plenty of shifts
        tr = twin_background(ld_ds, T, units="loci", **QUIET)
    assert np.all(tr.min_shift_level == 0)
    span = T.max(axis=1) - T.min(axis=1)
    np.testing.assert_array_equal(tr.min_shift_used, span + 1)
    assert np.all(tr.max_shift_used[tr.widen_level == 0] == 200)
    # explicit min_shift: level -1, value as given
    ex = twin_background(ld_ds, T, units="loci", min_shift=30, **QUIET)
    assert np.all(ex.min_shift_level == -1) and np.all(ex.min_shift_used == 30)


def test_small_user_max_shift_does_not_trigger_fallback(ld_ds):
    T = _random_targets(np.random.default_rng(6), 50, 3900, 30, 3, step=97)
    with pytest.warns(TwinShortfallWarning):
        tr = twin_background(ld_ds, T, units="loci", max_shift=3, widen=None, **QUIET)
    assert np.all(tr.min_shift_level == 0) and np.all(tr.n_found == 0)


# ---------------------------------------------------------------------------
# 7. Plain-array targets: the aggregate assumes pre-specified targets
# ---------------------------------------------------------------------------
def test_plain_array_targets_warn_unless_declared(ld_ds):
    T = _random_targets(np.random.default_rng(7), 50, 3900, 50, 3, step=23)
    with pytest.warns(TwinTargetsWarning, match="pre-specified"):
        tr = twin_background(ld_ds, T, units="loci", n_permutations=0)
    assert tr.aggregate["p_rank"] is not None and tr.aggregate["valid"]
    assert tr.params["targets_prespecified"] == "assumed"
    assert "assume they were pre-specified" in tr.summary()
    with warnings.catch_warnings():
        warnings.simplefilter("error", TwinTargetsWarning)
        ok = twin_background(ld_ds, T, units="loci", selected=False, n_permutations=0)
    assert ok.params["targets_prespecified"] == "declared"
    with pytest.warns(TwinSelectionWarning):
        s = twin_background(ld_ds, T, units="loci", selected=True, n_permutations=0)
    assert s.aggregate["p_rank"] is None and s.params["targets_prespecified"] == "no"
    # Hits objects keep the selection guard (and no pre-specified warning)
    res = hgsse.scan(ld_ds, hgsse.Topology.window(3, 6), top_k=20)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        h = twin_background(ld_ds, res.hits, n_permutations=0)
    cats = {w.category for w in rec}
    assert TwinSelectionWarning in cats and TwinTargetsWarning not in cats
    assert h.aggregate["p_rank"] is None


# ---------------------------------------------------------------------------
# Calibration and power gates under the new defaults
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [2, 4])
def test_null_p_rank_uniform_new_defaults(k):
    R = 20
    p, z = [], []
    for r in range(R):
        X, _ = synth.binary_ld(M=600, L=3000, maf=(0.1, 0.5), rho=0.5, seed=500 + 10 * k + r)
        ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
        T = _random_targets(np.random.default_rng(r), 50, 2900, 200, k, step=7)
        tr = twin_background(ds, T, units="loci", seed=r, **QUIET)
        p.append(tr.aggregate["p"])
        z.append(tr.aggregate["z"])
    ks = stats.kstest(p, "uniform").pvalue
    print(f"\nk={k}: p_rank KS-uniform p {ks:.3f}; z_rank mean {np.mean(z):+.2f} "
          f"sd {np.std(z, ddof=1):.2f}; 5 % rejections {np.mean(np.array(p) < 0.05):.2f}")
    assert ks > 1e-3
    assert abs(np.mean(z)) < 4 / np.sqrt(R) and 0.55 < np.std(z, ddof=1) < 1.5


def test_power_not_worse_than_old_defaults():
    """Sparse planted targets (coverage < 10 %): the new defaults (pool rounds, widening
    at k = 3, auto exclusion, max(200, 2 span)) against the old explicit settings."""
    rows = []
    for rep in range(2):
        M, n_t, spacing = 1500, 400, 40
        L = n_t * spacing + 200
        X, _ = synth.binary_ld(M=M, L=L, maf=(0.2, 0.5), rho=0.3, seed=40 + rep)
        rng = np.random.default_rng(rep)
        starts = np.arange(100, 100 + n_t * spacing, spacing)
        T = np.stack([starts, starts + 1, starts + 3], axis=1)
        for t in T:
            synth.plant_xor(X, tuple(int(x) for x in t), 0.03, rng, eps_mode="added",
                            parity="auto", inplace=True, on_infeasible="clip")
        ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
        new = twin_background(ds, T, units="loci", **QUIET)
        old = twin_background(ds, T, units="loci", max_shift=200, exclude_targets=True,
                              widen=None, **QUIET)
        assert new.params["exclude_targets"] is True
        rows.append((new.aggregate["z_rank"], old.aggregate["z_rank"],
                     new.n_found.mean(), old.n_found.mean()))
    print("\npower (z_rank new, old, twins new, old):", np.round(rows, 2).tolist())
    for zn, zo, fn, fo in rows:
        assert zn > 3 and zn >= zo - 0.5 and fn >= fo - 1e-9


# ---------------------------------------------------------------------------
# M7.6c: the short-sequence fallback counts eligible shifts, not geometric ones
# ---------------------------------------------------------------------------
def _short_invalid(L, pattern, seed, M=800):
    """Short sequence with half the columns invalid (constant), at random or in runs."""
    X, _ = synth.binary_ld(M=M, L=L, maf=(0.05, 0.5), rho=0.2, seed=seed)
    rng = np.random.default_rng(seed + 7)
    bad = np.zeros(L, bool)
    if pattern == "random":
        bad[rng.choice(L, L // 2, replace=False)] = True
    else:
        while bad.sum() < L // 2:
            a = rng.integers(0, L)
            bad[a:a + rng.integers(3, 13)] = True
    X[:, bad] = 0
    return hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)


def _valid_targets(ds, k, n, seed):
    v = np.flatnonzero(np.asarray(ds.col_valid) != 0)
    rng = np.random.default_rng(seed)
    return np.array([np.sort(rng.choice(v, k, replace=False)) for _ in range(n)])


# Digests of the twins drawn by the M7.6b code (commit 2926d62) on the long ld_ds sequence:
# M7.6c must not change any of them (long sequences never take the eligible-count fallback).
_LONG_DIGESTS = {
    (2, "joint"): "3138b80cf3c21dee", (2, "indep"): "6ba50237b1fce8bc",
    (2, "tight"): "4a3800aea0c70c4c", (3, "joint"): "f5ccf32a1983ef39",
    (3, "indep"): "b55d78320761e6a7", (3, "tight"): "63cc2452950d72ac",
    (4, "joint"): "83d55790d2080694", (4, "indep"): "09df6dbea503ec7e",
    (4, "tight"): "bfe3cfa7733a10eb"}


@pytest.mark.parametrize("k", [2, 3, 4])
def test_long_sequence_twins_bit_identical_to_m76b(ld_ds, k):
    import hashlib
    T = _random_targets(np.random.default_rng(10 + k), 5, 3990, 150, k, step=7)
    for name, kw in (("joint", {}), ("indep", dict(block_shift="independent", blocks=(1, k - 1))),
                     ("tight", dict(maf_tol=0.02))):       # "tight": many targets short
        tr = twin_background(ld_ds, T, units="loci", seed=k, **QUIET, **kw)
        h = hashlib.sha256()
        for a in (tr.twin_columns, tr.twin_shift, tr.n_found, tr.widen_level, tr.n_eligible,
                  tr.min_shift_used, tr.min_shift_level, tr.max_shift_used):
            h.update(np.ascontiguousarray(a).astype(np.int64).tobytes())
        assert h.hexdigest()[:16] == _LONG_DIGESTS[(k, name)], (k, name)


@pytest.mark.parametrize("pattern", ["random", "runs"])
def test_short_sequence_fallback_counts_eligible_shifts(pattern):
    ds = _short_invalid(200, pattern, seed=3)
    for k in (2, 3):
        T = _valid_targets(ds, k, 60, seed=k)
        tr = twin_background(ds, T, units="loci", seed=1, **QUIET)
        # half the columns invalid: shifts fit geometrically (M7.6b level 0 for most targets)
        # but few are eligible, so the fallback escalates on the eligible count
        assert np.mean(tr.min_shift_level == 2) > 0.8
        # never escalated while enough eligible shifts remain
        ok = tr.twin_columns[:, :, 0] >= 0
        s = np.abs(tr.twin_shift[:, :, 0])
        lim = np.broadcast_to(tr.min_shift_used[:, None], ok.shape)
        assert np.all(s[ok] >= lim[ok])
        # without MAF relaxation nothing finds more twins than the defaults now do
        hand = twin_background(ds, T, units="loci", seed=1, min_shift=1, max_shift=10**6,
                               exclude_targets=False, widen=None if k == 2 else "auto",
                               **QUIET)
        assert tr.n_found.mean() >= hand.n_found.mean() - 1e-9
        if k == 3:
            assert tr.n_found.mean() > 6.5 and np.mean(tr.n_found >= 6) > 0.75
        else:
            assert tr.n_found.mean() > 4
        # diagnostics: the eligible count is the one of the kept draw
        assert np.all(tr.n_eligible[tr.shortfall] < 2 * 8)


def test_short_sequence_fallback_stops_when_enough_eligible():
    """A target with enough eligible shifts at span + 1 keeps level 0 on a short sequence."""
    X, _ = synth.binary_ld(M=800, L=300, maf=(0.3, 0.5), rho=0.2, seed=5)
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
    T = np.array([[140, 142], [100, 104], [150, 151]])
    tr = twin_background(ds, T, units="loci", **QUIET)
    assert np.all(tr.min_shift_level == 0) and np.all(tr.n_eligible >= 16)
    np.testing.assert_array_equal(tr.min_shift_used, T[:, 1] - T[:, 0] + 1)


def test_k2_shift_only_widening_on_short_sequences():
    ds = _short_invalid(600, "random", seed=8)
    T = _valid_targets(ds, 2, 80, seed=2)
    T = T[(T[:, 1] - T[:, 0] < 60) & ((T[:, 0] < 150) | (T[:, 1] > 450))]   # mx0 = 200 < reach
    tr = twin_background(ds, T, units="loci", seed=0, **QUIET)
    assert tr.params["widen_scope"] == "short_sequence"
    w = tr.widen_level > 0
    assert w.any()
    assert np.all(tr.max_shift_used[w] > 200)
    none = twin_background(ds, T, units="loci", seed=0, widen=None, **QUIET)
    assert tr.n_found.mean() > none.n_found.mean()
    np.testing.assert_array_equal(tr.twin_columns[~w], none.twin_columns[~w])
    # the MAF tolerance is never relaxed at k = 2 under "auto" (M7.6e: the tail is opt-in)
    assert all(b == 1.0 for _, b in tr.params["widen"])
    assert tr.params["n_widen_tol"] == 0 and not tr.params["widen_tol_available"]


@pytest.mark.parametrize("k", [2, 3])
def test_short_sequence_null_calibrated(k):
    """Gate (b) at reduced size (the full gate, 200 sets per design, is in the M7.6c log):
    random pre-specified targets on null short sequences with half the columns invalid;
    twins overlap their targets' spans (min_shift 1)."""
    R = 100
    z, p = [], []
    for r in range(R):
        ds = _short_invalid(200, "random" if r % 2 else "runs", seed=7000 + 10 * k + r)
        T = _valid_targets(ds, k, 40, seed=r)
        tr = twin_background(ds, T, units="loci", seed=r, **QUIET)
        z.append(tr.aggregate["z"])
        p.append(tr.aggregate["p"])
    z, p = np.array(z), np.array(p)
    print(f"\nk={k}: z_rank mean {z.mean():+.3f} sd {z.std(ddof=1):.2f}, "
          f"5 % rejections {np.mean(p < 0.05):.3f}")
    assert abs(z.mean()) < 0.25 and 0.75 < z.std(ddof=1) < 1.25
    assert stats.binom.cdf((p < 0.05).sum(), R, 0.05) > 0.001
    assert stats.binom.sf((p < 0.05).sum() - 1, R, 0.05) > 0.001


# ---------------------------------------------------------------------------
# M7.6d / M7.6e: k = 2 tolerance tail on short sequences. M7.6d made it the default (plan
# §20.3); on real short-sequence data (HIVdb, plan §20.4) it made the k = 2 aggregate
# anti-conservative, so since M7.6e it is opt-in: widen=WIDEN_K2_TOLERANCE_TAIL.
# ---------------------------------------------------------------------------
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_k2_short_sequence_tolerance_tail(ld_ds):
    """Defaults at k = 2 on short sequences with half the columns invalid use no tolerance
    level; the explicit opt-in finds >= 7 of 8 twins on average (the shift range alone found
    2.4-6.1, M7.6c log). Explicit levels apply to every target short of twins, also on long
    sequences, where "auto" never widens at k = 2."""
    assert WIDEN_K2_TOLERANCE_TAIL == ((2.0, 1.0), (4.0, 1.0), (16.0, 2.0), (16.0, 4.0))
    found_auto, found_tail = [], []
    for L in (100, 200, 300):
        for pattern in ("random", "runs"):
            ds = _short_invalid(L, pattern, seed=11 + L)
            T = _valid_targets(ds, 2, 40, seed=L)
            auto = twin_background(ds, T, units="loci", seed=2, **QUIET)
            assert auto.params["widen"] == [list(x) for x in _AUTO_WIDEN_K2]
            assert not auto.params["widen_tol_available"]
            assert auto.params["widen_tol_scope"] == "none"
            assert auto.params["n_widen_tol"] == 0 and np.all(auto.widen_level <= 2)
            tail = twin_background(ds, T, units="loci", seed=2,
                                   widen=WIDEN_K2_TOLERANCE_TAIL, **QUIET)
            assert tail.params["widen_requested"] == "levels"
            assert tail.params["widen_scope"] == "all"
            assert tail.params["widen_tol_available"]
            assert tail.params["widen_tol_scope"] == "all"
            assert tail.params["n_widen_tol"] == int((tail.widen_level >= 3).sum())
            assert tail.params["n_widen_tol"] > 0
            found_auto.append(auto.n_found.mean())
            found_tail.append(tail.n_found.mean())
    print("\nk=2 short-sequence twins / 8, defaults:", np.round(found_auto, 2).tolist(),
          "\nk=2 short-sequence twins / 8, opt-in tail:", np.round(found_tail, 2).tolist())
    assert np.mean(found_tail) >= 7
    assert np.mean(found_tail) > np.mean(found_auto) + 1
    # long sequence, tight tolerance (many targets short of twins): "auto" never widens at
    # k = 2; the explicit levels apply as written
    T = _random_targets(np.random.default_rng(12), 5, 3990, 150, 2, step=7)
    tr = twin_background(ld_ds, T, units="loci", seed=2, maf_tol=0.02, **QUIET)
    assert tr.shortfall.any()
    assert np.all(tr.widen_level == 0) and tr.params["n_widen_tol"] == 0
    tt = twin_background(ld_ds, T, units="loci", seed=2, maf_tol=0.02,
                         widen=WIDEN_K2_TOLERANCE_TAIL, **QUIET)
    assert np.any(tt.widen_level > 0)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_k2_short_sequence_tolerance_tail_null_calibrated():
    """Null calibration of the k = 2 defaults on short sequences (no tolerance level since
    M7.6e): random pre-specified targets on null short sequences (L = 100, 200, 300; half
    the columns invalid at random or in runs), 240 sets across the designs. The opt-in tail
    is run on the same sets for the record only: it looked calibrated on these synthetic
    chains (M7.6d log) but not on real short-sequence data (plan §20.4), so its aggregate p
    is not asserted."""
    z, p, zt, pt, wtol = [], [], [], [], []
    designs = [(L, pat) for L in (100, 200, 300) for pat in ("random", "runs")]
    R = 40
    for d, (L, pat) in enumerate(designs):
        for r in range(R):
            ds = _short_invalid(L, pat, seed=90000 + 1000 * d + r)
            T = _valid_targets(ds, 2, 40, seed=r)
            tr = twin_background(ds, T, units="loci", seed=r, **QUIET)
            assert tr.params["n_widen_tol"] == 0
            z.append(tr.aggregate["z_rank"])
            p.append(tr.aggregate["p"])
            tt = twin_background(ds, T, units="loci", seed=r, widen=WIDEN_K2_TOLERANCE_TAIL,
                                 **QUIET)
            zt.append(tt.aggregate["z_rank"])
            pt.append(tt.aggregate["p"])
            wtol.append(tt.params["n_widen_tol"] / len(T))
    z, p, zt, pt = np.array(z), np.array(p), np.array(zt), np.array(pt)
    n = z.size
    rej = int((p < 0.05).sum())
    print(f"\nk=2 defaults null: {n} sets, z_rank mean {z.mean():+.3f} sd "
          f"{z.std(ddof=1):.2f}, 5 % rejections {rej / n:.3f}"
          f"\nk=2 opt-in tail (record only): z_rank mean {zt.mean():+.3f} sd "
          f"{zt.std(ddof=1):.2f}, 5 % rejections {np.mean(pt < 0.05):.3f}, targets at a "
          f"tolerance level {np.mean(wtol):.2f}")
    assert n >= 200
    assert abs(z.mean()) < 0.15 and 0.75 < z.std(ddof=1) < 1.25
    lo, hi = stats.binom.ppf(0.001, n, 0.05), stats.binom.isf(0.001, n, 0.05)
    assert lo <= rej <= hi
    assert np.mean(wtol) > 0.3
