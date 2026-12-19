"""M15: the two-group contrast exact p without the work cap.

The tilted computation (two group windows, certified error bound) agrees with the M9c
enumeration and with the pure-Python reference; below the switch the automatic choice is the
enumeration bit for bit; tables the enumeration caps get a certified exact p; three or more
groups are unchanged. Full gates: validation/contrast_m15.py.
"""

import math
import warnings

import numpy as np
import pytest

import hgsse
from hgsse import reference as R
from hgsse import synth as SY

pytestmark = pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")


def core():
    from hgsse._native import core as c
    return c()


def ex(T, g, G=2, min_size=20, **kw):
    return core().exact_log10_p_contrast(np.ascontiguousarray(T, dtype=np.int64),
                                         np.ascontiguousarray(g, dtype=np.int32), G, min_size, **kw)


def _bits(k):
    x = np.arange(1 << k)
    return (x[:, None] >> np.arange(k - 1, -1, -1)[None, :]) & 1


def cells(rng, k, n_cells, n, theta, beta_sd=0.5):
    s = R.sign_vector(k).astype(float)
    out = []
    for _ in range(n_cells):
        lm = _bits(k) @ rng.normal(0.0, beta_sd, k) + theta * s / (1 << k)
        p = np.exp(lm - lm.max())
        out.append(rng.multinomial(n, p / p.sum()))
    return np.asarray(out, dtype=np.int64)


def two_groups(rng, k, S, n, theta1, theta0=0.0):
    T = np.concatenate([cells(rng, k, S, n, theta0), cells(rng, k, S, n, theta1)])
    return T, np.repeat([0, 1], S)


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_tilted_matches_enumeration(k):
    rng = np.random.default_rng(10 + k)
    worst = 0.0
    for S in (1, 2, 5):
        for n in (80, 600):
            for th in (0.0, 1.0, 4.0, 12.0):
                T, g = two_groups(rng, k, S, n, th)
                e = ex(T, g, method="enumeration")
                t = ex(T, g, method="tilted")
                if t["method"] == "trivial":
                    continue
                assert t["method"] == "tilted" and not t["fallback"]
                assert t["error_bound"] <= core().EXACT_TILTED_MAX_LN_ERROR
                worst = max(worst, abs(t["log10_p"] - e["log10_p"]))
    assert worst <= 1e-9


def test_tilted_matches_reference_small():
    rng = np.random.default_rng(3)
    for _ in range(25):
        k = int(rng.integers(2, 4))
        S = int(rng.integers(1, 4))
        T, g = two_groups(rng, k, S, int(rng.integers(30, 120)), float(rng.choice([0, 2, 6])))
        t = ex(T, g, method="tilted")
        ref = R.exact_log10_p_contrast_cells(T, g, 2, 20)
        assert abs(t["log10_p"] - ref) <= 1e-9


def test_tiny_p_and_common_term():
    """p far below 1e-300, and a strong k-way term shared by both groups (0 deep in each
    group's own tail, no contrast)."""
    rng = np.random.default_rng(4)
    T, g = two_groups(rng, 2, 3, 3000, 8.0)
    e, t = ex(T, g, method="enumeration"), ex(T, g, method="tilted")
    assert e["log10_p"] < -300 and abs(t["log10_p"] - e["log10_p"]) <= 1e-9
    T, g = two_groups(rng, 3, 2, 2000, 6.0, theta0=6.0)
    e, t = ex(T, g, method="enumeration"), ex(T, g, method="tilted")
    assert t["method"] == "tilted" and abs(t["log10_p"] - e["log10_p"]) <= 1e-9


def test_ties_at_the_mode_give_one():
    # P(0) = P(1): the two-point mode contains the observed point, p = 1
    T = np.array([[2, 1, 10, 3], [6, 11, 4, 12]])
    t = ex(T, [0, 1], min_size=1, method="tilted")
    assert t["method"] == "tilted" and t["log10_p"] == 0.0
    assert ex(T, [0, 1], min_size=1, method="enumeration")["log10_p"] == 0.0


def test_auto_below_switch_is_enumeration_bitwise():
    rng = np.random.default_rng(5)
    for _ in range(40):
        k = int(rng.integers(2, 6))
        T, g = two_groups(rng, k, int(rng.integers(1, 6)), int(rng.integers(30, 400)),
                          float(rng.choice([0, 1, 5])))
        a, e = ex(T, g), ex(T, g, method="enumeration")
        if a["method"] == "trivial":
            continue
        assert a["method"] == "enumeration" and a["predicted_work"] <= 2e7
        assert np.float64(a["log10_p"]).tobytes() == np.float64(e["log10_p"]).tobytes()
        # a zero switch sends the same table to the tilted computation
        z = ex(T, g, switch_work=0)
        assert z["method"] == "tilted" and abs(z["log10_p"] - e["log10_p"]) <= 1e-9


def test_predicted_work_is_the_enumeration_prework():
    """The switch measure is the enumeration's work before its numerator walk: a cap just
    below it caps the enumeration, and an uncapped run counts at least as much."""
    rng = np.random.default_rng(6)
    for S in (1, 3):
        T, g = two_groups(rng, 3, S, 500, 2.0)
        pred = ex(T, g)["predicted_work"]
        e = ex(T, g, method="enumeration")
        assert not e["capped"] and e["work"] >= pred
        assert ex(T, g, method="enumeration", max_points=int(pred) - 1)["capped"]


def test_capped_before_now_certified():
    rng = np.random.default_rng(7)
    T, g = two_groups(rng, 2, 4, 25000, 0.3)        # 1e5 per group, dense
    before = ex(T, g, method="enumeration")
    assert before["capped"] and math.isnan(before["log10_p"])
    a = ex(T, g)
    assert a["method"] == "tilted" and not a["capped"] and math.isfinite(a["log10_p"])
    assert a["error_bound"] <= core().EXACT_TILTED_MAX_LN_ERROR
    big = ex(T, g, method="enumeration", max_points=2_000_000_000)
    assert not big["capped"] and abs(big["log10_p"] - a["log10_p"]) <= 1e-9


def test_three_groups_unchanged():
    rng = np.random.default_rng(8)
    T = cells(rng, 2, 3, 300, 0.5)
    a = ex(T, [0, 1, 2], G=3)
    assert a["method"] == "enumeration" and a["predicted_work"] == 0.0
    c = ex(T, [0, 1, 2], G=3, max_points=10)
    assert c["capped"] and math.isnan(c["log10_p"]) and c["method"] == "enumeration"
    with pytest.raises(ValueError):
        ex(T, [0, 1, 2], G=3, method="bogus")


def test_counters():
    C = core()
    C.reset_exact_contrast_counters()
    rng = np.random.default_rng(9)
    T, g = two_groups(rng, 2, 2, 200, 1.0)
    ex(T, g)
    ex(T, g, method="tilted")
    ex(T, g, max_points=1)
    c = C.exact_contrast_counters()
    assert c["enumeration"] == 1 and c["tilted"] == 2 and c["capped"] == 0


def _scan(max_points):
    X, groups, _ = SY.binary_groups_blocks([800, 600], 6, 2, theta=np.array([0.0, 1.5]), seed=3)
    ds = hgsse.Dataset.from_numpy(X)
    import hgsse.contrast as CC
    old = CC.EXACT_MAX_POINTS
    try:
        CC.EXACT_MAX_POINTS = max_points
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return hgsse.scan(ds, hgsse.Topology.window(2, 3), contrast=groups, top_k=10,
                              device="cpu").hits
    finally:
        CC.EXACT_MAX_POINTS = old


def test_scan_columns_and_meta():
    h = _scan(20_000_000)
    m = h.meta["contrast"]["exact_methods"]
    assert m["enumeration"] == len(h) and m["tilted"] == 0 and m["capped"] == 0
    assert "tilted" in h.meta["contrast"]["exact_computation"]
    # a tiny cap: two groups are no longer capped, the values agree with the enumeration
    h2 = _scan(10)
    assert not np.any(h2.exact_capped)
    assert h2.meta["contrast"]["exact_methods"]["tilted"] == len(h2)
    np.testing.assert_allclose(h2.log10_p_exact, h.log10_p_exact, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(h2.g2_contrast, h.g2_contrast)


def test_annotate_exact_method_codes():
    X, groups, _ = SY.binary_groups_blocks([500, 400], 4, 2, theta=np.array([0.0, 1.0]), seed=1)
    ds = hgsse.Dataset.from_numpy(X)
    cs = hgsse.contrast.build_contrast(groups, ds.bits)
    cols = np.array([[0, 1], [2, 3]])
    a = cs.annotate(cols)
    assert set(np.asarray(a["exact_method"]).tolist()) <= {0, 1}
    b = cs.annotate(cols, exact_method="tilted")
    assert set(np.asarray(b["exact_method"]).tolist()) <= {0, 2}
    np.testing.assert_allclose(a["log10_p_exact"], b["log10_p_exact"], rtol=0, atol=1e-9)
    c = cs.annotate(cols, exact=False)
    assert np.all(np.asarray(c["exact_method"]) == -1)
