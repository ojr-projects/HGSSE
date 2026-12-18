"""M7.12 (plan, M7.12 progress log): under search="staged" the TwinShortfallWarning fires
once per call and only when the outcome is short (at least 10 % of the targets have fewer
than n_twins twins, or a target has none), the rule search="nearest" uses. It used to fire
whenever the median target had fewer than 2 x n_twins eligible shifts. Only the warning
changed: the digests below were computed with the pre-M7.12 code (commit 37bfcf5) on
designs where the old warning fired, and must not change. Synthetic data only."""

import hashlib
import warnings

import numpy as np
import pytest

import hgsse
from hgsse import synth

pytestmark = pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")

if hgsse.core_available():
    from hgsse.calibrate import TwinShortfallWarning, twin_background

QUIET = dict(selected=False, n_permutations=0)


def _span_targets(L, n=200, seed=1, frac=0.6):
    """Short sequence, triples spanning >= 60 % of it (tests/test_twins_defaults._short)."""
    X, _ = synth.binary_ld(M=800, L=L, maf=(0.1, 0.5), rho=0.2, seed=seed)
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
    rng = np.random.default_rng(seed)
    T = []
    while len(T) < n:
        t = np.sort(rng.choice(L, 3, replace=False))
        if t[-1] - t[0] >= frac * L:
            T.append(t)
    return ds, np.array(T)


def _half_invalid(L, k, n=60, seed=3):
    """Short sequence with half the columns constant (test_twins_defaults._short_invalid)."""
    X, _ = synth.binary_ld(M=800, L=L, maf=(0.05, 0.5), rho=0.2, seed=seed)
    bad = np.zeros(L, bool)
    bad[np.random.default_rng(seed + 7).choice(L, L // 2, replace=False)] = True
    X[:, bad] = 0
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
    v = np.flatnonzero(np.asarray(ds.col_valid) != 0)
    rng = np.random.default_rng(k)
    return ds, np.array([np.sort(rng.choice(v, k, replace=False)) for _ in range(n)])


def _run(ds, T, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        tr = twin_background(ds, T, units="loci", **QUIET, **kw)
    return tr, [w for w in rec if issubclass(w.category, TwinShortfallWarning)]


def _digest(tr):
    h = hashlib.sha256()
    for a in (tr.twin_columns, tr.twin_shift, tr.n_found, tr.widen_level, tr.n_eligible,
              tr.min_shift_used, tr.min_shift_level, tr.max_shift_used, tr.used):
        h.update(np.ascontiguousarray(a).astype(np.int64).tobytes())
    for a in (tr.twin_g2, tr.target_g2, tr.rank):
        h.update(np.round(np.nan_to_num(np.asarray(a, np.float64), nan=-1.0), 9).tobytes())
    a = tr.aggregate
    h.update(repr(tuple(round(float(a[x]), 9) for x in ("z_rank", "z_perm", "z_paired"))).encode())
    return h.hexdigest()[:16]


# (design, kwargs) -> digest of the pre-M7.12 code (37bfcf5): twins, eligible shifts, levels,
# scores and the aggregate. The old warning fired in each; the new one in four of seven.
_DESIGNS = {
    ("span", 100, 3, "default"): "a17c9279226f3ac1", ("span", 300, 3, "default"): "dd6cfb722655c8bb",
    ("half", 200, 2, "default"): "83e9c02ad8024de8", ("half", 300, 3, "default"): "6946b0d87d6a410f",
    ("half", 600, 4, "default"): "f814c2dc42409740", ("half", 300, 3, "nearest"): "c71b9e24d95a6449",
    ("half", 300, 2, "maf_tol 0.03"): "e1a18dd55bb5ac1a",
}
_KW = {"default": {}, "nearest": dict(search="nearest"), "maf_tol 0.03": dict(maf_tol=0.03)}


def _design(kind, L, k):
    return _span_targets(L) if kind == "span" else _half_invalid(L, k)


@pytest.mark.parametrize("key", list(_DESIGNS))
def test_warning_change_leaves_results_unchanged(key):
    kind, L, k, kw = key
    ds, T = _design(kind, L, k)
    tr, _ = _run(ds, T, seed=5, **_KW[kw])
    assert _digest(tr) == _DESIGNS[key], key


@pytest.mark.parametrize("L", [100, 300])
def test_no_warning_when_nearly_every_target_is_complete(L):
    ds, T = _span_targets(L)
    tr, sw = _run(ds, T)
    # the pre-M7.12 rule fired here (median eligible shifts below 2 x n_twins = 16) ...
    assert np.median(tr.n_eligible) < 16
    assert tr.params["eligible_shifts"]["median"] < 16
    assert tr.params["eligible_shifts"]["n_below_threshold"] > len(T) // 2
    # ... although under 10 % of the targets are short and none has no twin
    assert tr.shortfall.mean() < 0.1 and tr.n_found.min() > 0
    assert sw == []
    tp = tr.params["twins_per_target"]
    assert tp["n_short"] == int(tr.shortfall.sum()) and tp["n_no_twins"] == 0


def test_one_informative_warning_when_short():
    ds, T = _half_invalid(200, 2)
    tr, sw = _run(ds, T)
    assert tr.shortfall.mean() >= 0.1
    assert len(sw) == 1
    msg = str(sw[0].message)
    n_short, n_none = int(tr.shortfall.sum()), int((tr.n_found == 0).sum())
    assert f"{n_short} of {len(T)} targets ({n_short / len(T):.0%})" in msg
    assert f"{n_none} ({n_none / len(T):.0%}) have none" in msg
    assert f"median {np.median(tr.n_found):g}" in msg
    assert "max_shift" in msg and "maf_tol" in msg and "eligible_shifts" in msg


def test_warning_when_a_target_has_no_twin():
    # exclude_targets=False: a target's twins do not depend on the other targets
    ds, T = _half_invalid(300, 3, n=200)
    tr, _ = _run(ds, T, exclude_targets=False)
    full, none = T[tr.n_found == 8][:40], T[tr.n_found == 0][:1]
    assert len(full) == 40 and len(none) == 1
    a, sw = _run(ds, full, exclude_targets=False)
    assert a.n_found.min() == 8 and sw == []
    # one target with no twin (2 % of the targets) is enough: it is left out of the aggregate
    b, sw = _run(ds, np.concatenate([full, none]), exclude_targets=False)
    assert b.shortfall.mean() < 0.1 and (b.n_found == 0).sum() == 1
    assert len(sw) == 1 and "1 (2%) have none" in str(sw[0].message)
