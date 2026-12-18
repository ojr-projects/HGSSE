"""M7.11: tuner pre-flight estimate of the testable (identifiable) fraction per order.

Fast checks; the 36-design gate table is ``bench/preflight_testable.py``."""

import json
import math
import warnings

import numpy as np
import pytest

import hgsse
from hgsse import allocator as A
from hgsse import synth as S
from hgsse import tuner as T
from hgsse.topology import Topology

pytestmark = pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")


@pytest.fixture(scope="module")
def sparse_ds():
    X, _ = S.binary_ld(300, 300, maf=(0.02, 0.2), rho=0.9, seed=11)
    return hgsse.Dataset.from_numpy(X, min_maf=0.0)


def _scan_fraction(ds, topo, **kw):
    r = hgsse.scan(ds, topo, device="cpu", top_k=1, annotate=False, **kw)
    return r, r.n_testable / r.n_evaluated


def test_wilson_interval():
    lo, hi = T.wilson_interval(0, 100)
    assert lo == 0.0 and 0.03 < hi < 0.04
    lo, hi = T.wilson_interval(50, 100)
    assert lo < 0.5 < hi and abs((lo + hi) / 2 - 0.5) < 1e-12
    assert T.wilson_interval(0, 0) == (0.0, 1.0)


@pytest.mark.parametrize("topo", [Topology.window(4, 10), Topology.window(5, 8),
                                  Topology.split((1, 3), inner_w=6, gap_min=40)])
def test_estimate_covers_scan_fraction(sparse_ds, topo):
    est = T.testable_fraction(sparse_ds, topo, seed=3)
    r, frac = _scan_fraction(sparse_ds, topo)
    assert not est.exact and est.n_samples == T.DEFAULT_PREFLIGHT_SAMPLES
    assert est.fraction_lo <= frac <= est.fraction_hi, (est.fraction, frac)
    assert est.n_testable_lo <= r.n_testable <= est.n_testable_hi
    assert est.n_candidates == topo.count(sparse_ds.L, sparse_ds.c)
    assert est.fraction < 0.9                   # sparse: many tables are not tests
    assert est.seconds > 0 and est.min_cell_median >= 0


def test_exact_when_enumerated(sparse_ds):
    topo = Topology.window(3, 4)
    est = T.testable_fraction(sparse_ds, topo, n_samples=10_000)
    r, frac = _scan_fraction(sparse_ds, topo)
    assert est.exact and est.n_testable == r.n_testable and est.fraction == frac
    assert est.fraction_lo == est.fraction_hi == frac
    assert est.n_evaluated == r.n_evaluated


def test_estimate_with_strata_and_complete_case():
    X, bg = S.binary_mixture(400, 200, K=4, fst=0.2, rho=0.6, seed=2)
    ds = hgsse.Dataset.from_numpy(X)
    lab = bg.extra["labels"]
    topo = Topology.window(4, 8)
    est = T.testable_fraction(ds, topo, strata=lab, seed=1)
    _, frac = _scan_fraction(ds, topo, strata=lab)
    assert est.strata == 4 and est.fraction_lo <= frac <= est.fraction_hi
    # complete-case missingness
    codes, _ = S.dna_background(300, 200, maf=(0.05, 0.5), rho=0.5, seed=4)
    rng = np.random.default_rng(5)
    seq = codes.astype(np.int16)
    seq[rng.random(codes.shape) < 0.15] = -1
    dcc = hgsse.Dataset.from_numpy(seq, alphabet="DNA", reduction="major_minor",
                                   min_maf=0.02, missing="complete_case")
    est = T.testable_fraction(dcc, topo, seed=1)
    _, frac = _scan_fraction(dcc, topo)
    assert est.complete_case and est.fraction_lo <= frac <= est.fraction_hi


def test_deterministic_under_seed(sparse_ds):
    topo = Topology.window(4, 12)
    a = T.testable_fraction(sparse_ds, topo, seed=7).to_dict()
    b = T.testable_fraction(sparse_ds, topo, seed=7).to_dict()
    c = T.testable_fraction(sparse_ds, topo, seed=8).to_dict()
    for d in (a, b, c):
        d.pop("seconds")
    assert a == b and a != c


def test_allocator_power_sample_is_the_same_computation(sparse_ds):
    # one implementation: the allocator's power sample equals the shared pre-flight
    pl = A._Planner(sparse_ds, **A._planner_kwargs(
        (4,), ("window",), None, "cpu", 0.05, "union", None, 1.0, 0.0, "median", None,
        None, "common", None, None, None, 20000, 1500, False, None, 0, "testable",
        100.0, 0.1))
    cfg = pl.ladders[(4, "window", ())][3]
    ps = pl.power_sample(cfg)
    import zlib
    rng = np.random.default_rng(np.random.SeedSequence(
        T._seed_ints((0, cfg.k, zlib.crc32(cfg.name.encode())))))
    ps2 = T._sample_testable(sparse_ds, cfg.topo, None, 1500, rng, cfg.candidates,
                             cfg.rank_space, pl.nt_sample)
    for key in ("N", "N_eval", "testable_fraction", "valid_fraction", "V_med",
                "min_cell_median", "N_lo", "N_hi"):
        assert ps[key] == ps2[key], key


def test_auto_tune_power_over_testable_and_warning(sparse_ds):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pf = hgsse.auto_tune(sparse_ds, budget_minutes=0.05, ks=(2, 4, 5),
                             benchmark=False, device="cpu", require_power=False,
                             families=("window",))
    assert pf.count == "testable" and pf.preflight_seconds > 0
    assert set(pf.testable_by_order) == {2, 4, 5}
    r5 = pf.testable_by_order[5]
    assert r5["fraction"] < T.DEFAULT_TESTABLE_WARN
    msgs = [str(x.message) for x in w if issubclass(x.category, T.PowerWarning)]
    assert any("most candidates at k = 5 are not tests" in m for m in msgs), msgs
    assert any(n.startswith("testable: most candidates at k = 5") for n in pf.notes)
    assert not any("k = 2 are not tests" in m for m in msgs)
    for p in pf:
        assert p.count == "testable" and p.n_preflight > 0
        assert p.n_testable_lo <= p.n_testable <= p.n_testable_hi <= p.candidates
        assert p.n_tests == max(p.n_testable, 1.0)
        z = T.z_threshold(int(math.ceil(p.n_tests)), p.alpha)
        assert abs(p.z_threshold - z) < 1e-12
        assert abs(p.eps_detectable - z / math.sqrt(sparse_ds.M)) < 1e-12
        # the scan agrees with the estimate
        r, frac = _scan_fraction(sparse_ds, p.topology())
        assert p.testable_fraction_lo <= frac <= p.testable_fraction_hi, (p.name, frac)
    s = pf.summary()
    assert "testable candidates per order" in s and "k=5:" in s
    # JSON round trip keeps the pre-flight
    pf2 = T.Portfolio.from_json(pf.to_json())
    assert pf2.testable_by_order.keys() == pf.testable_by_order.keys()
    assert pf2.to_json() == pf.to_json()
    assert json.loads(pf.to_json())["count"] == "testable"


def test_auto_tune_count_options(sparse_ds):
    kw = dict(budget_minutes=0.05, ks=(4,), benchmark=False, device="cpu",
              require_power=False, families=("window",))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pt = hgsse.auto_tune(sparse_ds, **kw)
        pe = hgsse.auto_tune(sparse_ds, count="evaluated", **kw)
        pc = hgsse.auto_tune(sparse_ds, count="candidates", **kw)
        p0 = hgsse.auto_tune(sparse_ds, n_preflight=0, **kw)
    assert pc.count == p0.count == "candidates" and not pc.testable_by_order
    a, b, c = pt.profiles[0], pe[pt.profiles[0].name], pc[pt.profiles[0].name]
    assert a.n_tests < b.n_tests <= c.n_tests == c.candidates
    assert a.z_threshold < b.z_threshold <= c.z_threshold
    assert math.isnan(c.n_testable) and c.n_preflight == 0
    with pytest.raises(ValueError):
        hgsse.auto_tune(sparse_ds, count="nope", **kw)


def test_profile_from_old_json_has_nan_preflight():
    d = dict(name="window_k3_W5", family="window", k=3, params=dict(k=3, W=5, g_max=None),
             candidates=10, z_threshold=None)
    p = T.Profile.from_dict(d)
    assert p.count is None and math.isnan(p.n_testable) and math.isnan(p.z_threshold)
