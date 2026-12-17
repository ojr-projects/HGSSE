"""M8 budget allocator (spec §17): plan structure, joint threshold, power over testable
candidates, objectives, non-coverage, execution, marginal return, and the gates of §17.3
(cost accuracy per mode and device at two sizes; family-wise error of the joint threshold
on an LD null; allocation sanity: budget doubling and a planted interaction)."""

import json
import math
import warnings

import numpy as np
import pytest

import hgsse
from hgsse import allocator as A
from hgsse import synth as S
from hgsse import tuner as T
from hgsse.calibrate import StructureReport
from hgsse.scan import DeviceFallbackWarning

pytestmark = pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")

FAST = dict(benchmark=False, calibration=None, n_power_samples=300, device="cpu")


def ld_ds(M=400, L=300, seed=3, maf=(0.25, 0.5), rho=0.5):
    X, _ = S.binary_ld(M, L, maf=maf, rho=rho, seed=seed)
    return hgsse.Dataset.from_numpy(X), X


@pytest.fixture(scope="module")
def small():
    ds, X = ld_ds()
    plan = hgsse.allocate(ds, budget_minutes=0.01, orders=(2, 3, 4), **FAST)
    return ds, X, plan


# ---------------------------------------------------------------------------
# Plan structure and the joint threshold
# ---------------------------------------------------------------------------
def test_plan_structure_and_profiles(small):
    ds, _, plan = small
    assert len(plan) >= 4
    assert plan.est_seconds <= plan.budget_seconds + 1e-9
    assert abs(plan.budget_left - (plan.budget_seconds - plan.est_seconds)) < 1e-12
    cum = np.cumsum([s.est_seconds for s in plan.scans])
    np.testing.assert_allclose([s.cumulative_seconds for s in plan.scans], cum)
    keys = [s.key for s in plan.scans]
    assert len(set(keys)) == len(keys)                  # one scan per (order, shape)
    assert {s.k for s in plan.scans} == {2, 3, 4}
    assert plan.scans[0].stage == "secured" or any(s.stage == "secured" for s in plan.scans)
    for s in plan.scans:
        assert s.powered and s.eps_detectable_median <= plan.eps_cap
        assert s.profile.candidates == s.profile.topology().count(ds.L, ds.c)
        assert 0 < s.testable_est <= s.candidates
        assert s.min_cell_median >= 5
    # union Bonferroni: weights ∝ counts, one per-test level alpha / Σ N
    w = np.array([s.alpha_weight for s in plan.scans])
    assert abs(w.sum() - 1) < 1e-12
    lv = {round(s.log10_level, 9) for s in plan.scans}
    assert len(lv) == 1
    assert abs(lv.pop() - (math.log10(0.05) - math.log10(plan.n_tests_est))) < 1e-6
    # z at the joint threshold
    z = plan.scans[0].z_joint
    assert abs(z - T.z_threshold(int(round(plan.n_tests_est)), 0.05)) < 1e-3
    plan.print_summary()


def test_plan_json_round_trip(small):
    ds, _, plan = small
    s = plan.to_json()
    p2 = A.Plan.from_json(s)
    assert p2.names == plan.names
    assert p2.to_json() == s
    assert json.loads(s)["format"] == "hgsse.plan/1"
    r = p2.run(ds, stop_at_budget=False)
    assert sum(x["ran"] for x in r.scans) == len(plan)


@pytest.mark.parametrize("split", ["union", "equal", "weights"])
def test_alpha_split_weights_and_adjusted_p(small, split):
    ds, _, _ = small
    ow = {2: 1.0, 3: 2.0, 4: 4.0}
    plan = hgsse.allocate(ds, budget_minutes=0.01, orders=(2, 3, 4), alpha_split=split,
                          order_weights=ow, **FAST)
    w = np.array([s.alpha_weight for s in plan.scans])
    N = np.array([s.tests_est for s in plan.scans])
    assert abs(w.sum() - 1) < 1e-12
    if split == "union":
        np.testing.assert_allclose(w, N / N.sum())
    elif split == "equal":
        np.testing.assert_allclose(w, 1 / len(plan))
    else:
        raw = np.array([ow[s.k] for s in plan.scans])
        np.testing.assert_allclose(w, raw / raw.sum())
    np.testing.assert_allclose([s.log10_level for s in plan.scans],
                               math.log10(0.05) + np.log10(w) - np.log10(N))
    res = plan.run(ds, stop_at_budget=False)
    assert abs(sum(r["alpha_weight"] for r in res.scans) - 1) < 1e-12
    for r, sres in zip(res.scans, res.results):
        h = sres.hits
        expect = np.minimum(h.log10_p_exact + math.log10(r["n_tests"]) -
                            math.log10(r["alpha_weight"]), 0.0)
        np.testing.assert_allclose(h.log10_p_plan, expect)
        np.testing.assert_array_equal(h.significant, h.log10_p_plan <= math.log10(0.05))
        assert r["n_tests"] == sres.n_testable           # realised testable counts
        assert h.meta["plan"]["alpha_split"] == split


def test_count_evaluated_uses_valid_candidates(small):
    ds, _, _ = small
    plan = hgsse.allocate(ds, budget_minutes=0.01, orders=(3,), count="evaluated", **FAST)
    res = plan.run(ds, stop_at_budget=False)
    for r, sres in zip(res.scans, res.results):
        assert r["n_tests"] == sres.n_evaluated


# ---------------------------------------------------------------------------
# Power over testable candidates (item 3)
# ---------------------------------------------------------------------------
def test_testable_fraction_matches_scan():
    # sparse data at k = 4: many unidentifiable tables
    X, _ = S.binary_iid(200, 120, maf=(0.1, 0.3), seed=4)
    ds = hgsse.Dataset.from_numpy(X)
    pl = A._Planner(ds, **A._planner_kwargs(
        (4,), ("window",), None, "cpu", 0.05, "union", None, 1.0, 0.0, "median", None,
        None, "common", None, None, None, 20000, 3000, False, None, 0, "testable",
        100.0, 0.1))
    cfg = [c for c in pl.ladders[(4, "window", ())] if c.params["W"] == 30][0]
    ps = pl.power_sample(cfg)
    r = hgsse.scan(ds, cfg.topo, device="cpu", top_k=1)
    frac = r.n_testable / r.n_evaluated
    assert 0.2 < frac < 0.95
    assert abs(ps["testable_fraction"] - frac) < 0.03, (ps["testable_fraction"], frac)
    assert abs(ps["N"] / r.n_testable - 1) < 0.05


def test_detectable_eps_matches_balanced_rule():
    # balanced independent sites: eps from the Woolf variance ~ z / sqrt(M) (tuner rule)
    X, _ = S.binary_iid(4000, 200, maf=(0.5, 0.5), seed=1)
    ds = hgsse.Dataset.from_numpy(X)
    plan = hgsse.allocate(ds, budget_minutes=0.01, orders=(3,), families=("window",),
                          **FAST)
    s = plan.scans[0]
    rule = s.z_joint / math.sqrt(ds.M)
    assert abs(s.eps_detectable_median / rule - 1) < 0.05, (s.eps_detectable_median, rule)
    assert s.eps_detectable_p10 >= s.eps_detectable_median


# ---------------------------------------------------------------------------
# Objectives, non-coverage, shape-aware front
# ---------------------------------------------------------------------------
def test_objectives_equal_time_and_fixed(small):
    ds, _, _ = small
    B = 0.6
    eq = hgsse.allocate(ds, budget_minutes=B / 60, orders=(2, 3, 4),
                        objective="equal_time", **FAST)
    per = {}
    for s in eq.scans:
        per[s.k] = per.get(s.k, 0.0) + s.est_seconds
    assert set(per) == {2, 3, 4}
    assert all(v <= B / 3 + 1e-9 for v in per.values())
    fx = hgsse.allocate(ds, budget_minutes=B / 60, orders=(2, 3, 4),
                        objective={3: 0.8, 4: 0.2}, **FAST)
    per = {}
    for s in fx.scans:
        per[s.k] = per.get(s.k, 0.0) + s.est_seconds
    assert 2 not in per                                   # no share for k = 2
    assert per[3] <= 0.8 * B + 1e-9 and per.get(4, 0.0) <= 0.2 * B + 1e-9
    with pytest.raises(ValueError):
        hgsse.allocate(ds, budget_minutes=0.01, objective="nope", **FAST)


def test_order_weights_shift_the_spend(small):
    ds, _, _ = small
    B = 0.3 / 60

    def time_k(plan, k):
        return sum(s.est_seconds for s in plan.scans if s.k == k)
    base = hgsse.allocate(ds, budget_minutes=B, orders=(3, 4), **FAST)
    heavy = hgsse.allocate(ds, budget_minutes=B, orders=(3, 4), order_weights={3: 50.0},
                           **FAST)
    assert time_k(heavy, 3) >= time_k(base, 3)


def test_non_coverage_reasons(small):
    ds, _, _ = small
    plan = hgsse.allocate(ds, budget_minutes=0.0005, orders=(2, 3, 4, 5, 6), **FAST)
    reasons = {(nc["order"], nc["family"], tuple(nc["blocks"])): nc for nc in plan.not_covered}
    covered = set(plan.covered)
    assert covered.isdisjoint(reasons)
    assert set(plan.covered) | set(reasons) == {
        (k, f, b) for k, f, b in A._Planner(ds, **A._planner_kwargs(
            (2, 3, 4, 5, 6), ("window", "split", "dilated"), None, "cpu", 0.05, "union",
            None, 0.5, 5.0, "median", None, None, "common", None, None, None, 20000, 300,
            False, None, 0, "testable", 100.0, 0.1)).all_keys}
    kinds = {nc["reason"] for nc in plan.not_covered}
    assert "not supported" in kinds                     # dilated at k = 2 / short L
    assert "not powered" in kinds                       # k = 5, 6 at M = 400
    assert "not affordable" in kinds                    # 30 ms budget
    na = [nc for nc in plan.not_covered if nc["reason"] == "not affordable"]
    assert all(nc["budget_needed_seconds"] > 0 for nc in na if "budget_needed_seconds" in nc)
    npw = [nc for nc in plan.not_covered if nc["reason"] == "not powered"]
    assert all("min_cell_median" in nc for nc in npw)
    # a tight eps cap: nothing is powered
    tight = hgsse.allocate(ds, budget_minutes=0.01, orders=(3,), eps_cap=0.01, **FAST)
    assert len(tight) == 0 and all(nc["reason"] in ("not powered", "not supported")
                                   for nc in tight.not_covered)
    assert any("ε" in nc["detail"] for nc in tight.not_covered)


def test_shape_aware_front_keeps_2plus2():
    X, _ = S.binary_ld(500, 400, maf=(0.25, 0.5), rho=0.4, seed=3)
    ds = hgsse.Dataset.from_numpy(X)
    pf = hgsse.auto_tune(ds, budget_minutes=1, ks=(4,), families=("split",), benchmark=False)
    shapes = {tuple(p.params["blocks"]) for p in pf}
    assert shapes == {(2, 2), (1, 3), (3, 1)}            # before M8: 2+2 was dominated


def test_structure_report_input(small):
    ds, _, _ = small
    rows = [dict(k=k, labeling=n, lambda_q95=lq, n_counted_strata=S_)
            for k in (2, 3) for n, lq, S_ in (("none", 2.0, 1), ("pop", 1.05, 2),
                                              ("fine", 1.02, 8))]
    rep = StructureReport(rows=rows, twins=[], design={}, recommendation="",
                          treatments=["dedup", "strata", "twins"], findings=[],
                          params={"tol": 1.15})
    lab = {"pop": np.arange(ds.M) % 2, "fine": np.arange(ds.M) % 8}
    with pytest.warns(A.PlanWarning, match="de-duplication"):
        plan = hgsse.allocate(ds, budget_minutes=0.01, orders=(3,), structure=rep,
                              strata=lab, min_stratum_size=10, **FAST)
    assert plan.mode["strata"]["n_strata"] == 2             # fewest strata that pass
    assert any("twins" in n for n in plan.notes)
    res = plan.run(ds, stop_at_budget=False)
    assert all(sres.hits.meta.get("sample_strata") for sres in res.results)
    with pytest.warns(A.PlanWarning, match="recommends sample strata"):
        hgsse.allocate(ds, budget_minutes=0.01, orders=(3,),
                       structure=StructureReport([], [], {}, "", ["strata"], [], {}), **FAST)
    with pytest.raises(ValueError, match="structure"):
        hgsse.allocate(ds, budget_minutes=0.01, orders=(3,), strata=lab, **FAST)
    with pytest.raises(ValueError, match="common"):
        hgsse.allocate(ds, budget_minutes=0.01, strata=lab["pop"], strata_score="sum", **FAST)


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
def test_run_combined_table_and_export(small, tmp_path):
    ds, X, _ = small
    # plant a 3-way XOR so there is a significant hit, and include overlapping families
    Xp, _ = S.plant_xor(X, [100, 102, 140], 0.6, np.random.default_rng(1),
                        eps_mode="added", parity="auto", on_infeasible="clip")
    dsp = hgsse.Dataset.from_numpy(Xp)
    plan = hgsse.allocate(dsp, budget_minutes=0.01, orders=(3,), **FAST)
    res = plan.run(dsp, stop_at_budget=False)
    h = res.hits
    n = len(res)
    assert all(len(v) == n for v in h.values())
    assert np.all(np.diff(h["log10_p_plan"]) >= 0)
    assert len({tuple(c) for c in h["columns"]}) == n      # one row per tuple
    sig = res.significant()
    assert [100, 102, 140] in [list(x) for x in sig["loci"]]
    assert res.n_significant == len(sig["scan"])
    # the planted tuple is reachable by the window and the 2+1 split: the other is listed
    row = [i for i, c in enumerate(h["loci"]) if list(c) == [100, 102, 140]][0]
    assert len(h["also_in"][row]) >= 1
    try:
        import pandas  # noqa: F401
    except ImportError:
        pass
    else:
        df = res.to_pandas()
        assert len(df) == n and "log10_p_plan" in df
    path = tmp_path / "plan_hits.parquet"
    res.to_parquet(path)
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    assert t.num_rows == n
    meta = json.loads(t.schema.metadata[b"hgsse"])
    assert meta["format"] == "hgsse.plan_hits/1" and len(meta["scans"]) == len(plan)
    res.print_summary()


def test_run_stops_at_budget_and_keeps_alpha_shares(small):
    ds, _, plan = small
    res = plan.run(ds, budget_slack=1e-9)
    assert not any(r["ran"] for r in res.scans)
    assert len(res.not_reached) == len(plan) and len(res) == 0
    res = plan.run(ds, budget_slack=0.5)
    ran = [r for r in res.scans if r["ran"]]
    assert 0 < len(ran) < len(plan)
    # scans not reached keep their planned count in the joint level (conservative)
    N = [r["n_tests"] for r in res.scans]
    for r, s in zip(res.scans, plan.scans):
        if not r["ran"]:
            assert r["n_tests"] == pytest.approx(max(s.tests_est, 1.0))
    assert all(r["log10_level"] == pytest.approx(math.log10(0.05) - math.log10(sum(N)))
               for r in res.scans)


def test_retention_warning_when_counts_exceed_plan(small):
    ds, _, plan = small
    # a plan whose planned counts are far too large retains too strictly at run time
    p2 = A.Plan.from_json(plan.to_json())
    for s in p2.scans:
        s.tests_est *= 1e-12
    res = None
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = p2.run(ds, stop_at_budget=False, retain_factor=1.0)
    assert all(r["retention_ok"] for r in res.scans)      # looser retention: fine
    p3 = A.Plan.from_json(plan.to_json())
    for s in p3.scans:
        s.tests_est *= 1e6
    with pytest.warns(A.PlanWarning, match="retention"):
        res = p3.run(ds, stop_at_budget=False, retain_factor=1.0)
    assert not all(r["retention_ok"] for r in res.scans)
    del w


def test_complete_case_plan_runs_on_cpu():
    rng = np.random.default_rng(2)
    X, _ = S.binary_ld(400, 200, maf=(0.25, 0.5), rho=0.4, seed=6)
    Xm = X.astype(np.int16)
    Xm[rng.random(X.shape) < 0.04] = -1
    ds = hgsse.Dataset.from_numpy(Xm, alphabet="binary", missing="complete_case")
    plan = hgsse.allocate(ds, budget_minutes=0.01, orders=(3,), benchmark=False,
                          calibration="sample", n_calibration=2000, n_power_samples=300)
    assert plan.mode["complete_case"] and all(s.device == "cpu" for s in plan.scans)
    res = plan.run(ds, stop_at_budget=False)
    for sres in res.results:
        assert "complete_case" in sres.hits.meta
    assert all(r["lambda_q95"] is not None for r in res.scans)


# ---------------------------------------------------------------------------
# Marginal return (item 5) and gate 3: allocation sanity
# ---------------------------------------------------------------------------
def _axes(row):
    reach = sum(v["reach"] for v in row["keys"].values())
    return (len(row["keys"]), max(row["orders"], default=0), row["log10_tests"], reach)


def test_marginal_return_and_budget_doubling_never_worse_on_every_axis():
    ds, _ = ld_ds(M=500, L=400, seed=8)
    mr = A.marginal_return(ds, budget_minutes=0.4 / 60, factors=(0.25, 0.5, 1, 2, 4, 8, 16),
                           orders=(2, 3, 4, 5), **FAST)
    mr.print_summary()
    assert len(mr.rows) == 7 and len(mr.steps) == 6
    for a, b in zip(mr.rows, mr.rows[1:]):
        xa, xb = _axes(a), _axes(b)
        assert not all(vb < va for va, vb in zip(xa, xb)), (xa, xb)
        # stronger, and what the greedy guarantees here: coverage never shrinks
        assert xb[0] >= xa[0] and xb[2] >= xa[2] - 1e-9
    assert any(s["buys"] for s in mr.steps)
    assert mr.stops_paying_at is None or mr.stops_paying_at in mr.budgets
    json.dumps(mr.to_dict())


def test_planted_interaction_at_a_powered_order_and_reach_is_found():
    X, _ = S.binary_ld(600, 400, maf=(0.3, 0.5), rho=0.4, seed=11)
    ds = hgsse.Dataset.from_numpy(X)
    plan = hgsse.allocate(ds, budget_minutes=0.02, orders=(3, 4),
                          families=("window", "split"), benchmark=False, calibration=None,
                          n_power_samples=500, device="cpu")
    windows = [s for s in plan.scans if s.key[1] == "window"]
    assert {s.k for s in windows} == {3, 4}
    for s in windows:
        W = s.profile.params["W"]
        for rep in range(3):
            rng = np.random.default_rng(100 + rep + 10 * s.k)
            a = int(rng.integers(50, 300))
            loci = [a] + sorted(rng.choice(np.arange(a + 1, a + min(W, 60) + 1), s.k - 1,
                                           replace=False).tolist())
            eps = 1.5 * s.eps_detectable_median      # the plan claims power at 1x
            Xp, tr = S.plant_xor(X, loci, eps, rng, eps_mode="added", parity="auto",
                                 on_infeasible="clip")
            res = plan.run(hgsse.Dataset.from_numpy(Xp), stop_at_budget=False)
            sig = res.significant()
            assert any(sorted(x) == loci for x in sig["loci"]), (s.name, loci, tr.realized)


# ---------------------------------------------------------------------------
# Gate 2: family-wise error of the joint threshold on an LD null (exact p-value)
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_joint_threshold_family_wise_error_on_ld_null():
    # Markov-chain LD: no tuple of >= 3 sites has a k-way term, so every rejection at
    # k = 3, 4 is a false positive. alpha = 0.5 keeps the test sensitive (E[V] <= alpha
    # is what Bonferroni guarantees; FWER <= alpha follows).
    alpha, n = 0.5, 100
    V, Va = [], []
    for rep in range(n):
        X, _ = S.binary_ld(300, 120, maf=(0.15, 0.5), rho=0.6, seed=1000 + rep)
        ds = hgsse.Dataset.from_numpy(X)
        plan = hgsse.allocate(ds, budget_minutes=0.004, orders=(3, 4),
                              families=("window", "split"), alpha=alpha, eps_cap=0.9,
                              min_cell=1, **FAST)
        assert len(plan) >= 4
        res = plan.run(ds, stop_at_budget=False)
        h = res.hits
        V.append(int(np.sum(h["log10_p_plan"] <= math.log10(alpha))))
        Va.append(int(np.sum(h["log10_p_plan_asym"] <= math.log10(alpha))))
    V = np.array(V)
    fwer = float(np.mean(V > 0))
    ev = float(V.mean())
    print(f"exact: FWER {fwer:.3f}, E[V] {ev:.3f}; asymptotic: FWER "
          f"{np.mean(np.array(Va) > 0):.3f}, E[V] {np.mean(Va):.3f}")
    assert fwer <= alpha + 2.33 * math.sqrt(alpha * (1 - alpha) / n)
    assert ev <= alpha + 3 * math.sqrt(alpha / n)


# ---------------------------------------------------------------------------
# Gate 1: estimated vs actual time per mode, device and size
# ---------------------------------------------------------------------------
def _modes(M, cc_ok):
    labels = np.random.default_rng(0).integers(0, 4, M)
    out = {"topk": {}, "histogram": dict(calibration="histogram"),
           "strata": dict(strata=labels), "local_null": dict(local_null=True)}
    if cc_ok:
        out["complete_case"] = "cc"
    return out


def _check_times(device, M, L, mode, factor):
    X, _ = S.binary_ld(M, L, maf=(0.2, 0.5), rho=0.5, seed=5)
    modes = _modes(M, device == "cpu")
    kw = modes[mode]
    if kw == "cc":
        Xm = X.astype(np.int16)
        Xm[np.random.default_rng(1).random(X.shape) < 0.05] = -1
        ds = hgsse.Dataset.from_numpy(Xm, alphabet="binary", missing="complete_case")
        kw = {}
    else:
        ds = hgsse.Dataset.from_numpy(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeviceFallbackWarning)
        plan = hgsse.allocate(ds, budget_minutes=2.0 / 60, orders=(3,),
                              families=("window", "split"), device=device, **kw)
        res = plan.run(ds, stop_at_budget=False)
    out = []
    for r in res.scans:
        assert r["ran"], r
        est, act = r["est_seconds"], r["actual_seconds"]
        out.append((r["name"], round(est, 3), round(act, 3), round(act / est, 2)))
        # short scans: absolute tolerance (fixed costs and timing noise dominate; on the
        # GPU a 0.15-0.25 s scan has varied by +-0.08 s between runs)
        short, tol = (0.25, 0.1) if device == "cuda" else (0.1, 0.05)
        if est >= short:
            assert 1 / factor <= act / est <= factor, (device, M, L, mode, out)
        else:
            assert abs(act - est) <= tol, (device, M, L, mode, out)
    print(device, M, L, mode, out)
    assert sum(r["actual_seconds"] for r in res.scans) <= factor * plan.budget_seconds


@pytest.mark.parametrize("mode", ["topk", "strata"])
def test_time_estimates_cpu_fast(mode):
    _check_times("cpu", 500, 3000, mode, 2.0)


@pytest.mark.slow
@pytest.mark.parametrize("size", [(500, 3000), (2000, 6000)])
@pytest.mark.parametrize("mode", ["topk", "histogram", "strata", "local_null",
                                  "complete_case"])
def test_time_estimates_cpu_all_modes_two_sizes(mode, size):
    _check_times("cpu", *size, mode, 2.0)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("size", [(500, 3000), (2000, 6000)])
@pytest.mark.parametrize("mode", ["topk", "histogram", "strata", "local_null"])
def test_time_estimates_gpu_all_modes_two_sizes(mode, size):
    _check_times("cuda", *size, mode, 1.5)


def test_window_benchmark_leaves_the_fixed_cost_range():
    """The window benchmark must not stop while the fixed cost dominates. Fake timing with
    the GPU signature seen on real data with sample strata (validation/allocator.py): a
    fixed cost just below the target time and a higher marginal cost per candidate below
    saturation. Stopping at the first scan >= target fitted the slope from the ramp and
    overestimated large scans about 3x; the fit must now come from the linear range."""
    ds, _ = ld_ds(M=200, L=300)
    pl = A._Planner(ds, **A._planner_kwargs(
        (3,), ("window",), None, "cpu", 0.05, "union", None, 0.5, 5.0, "median", None,
        None, "common", None, None, None, 20000, 300, True, None, 0, "testable",
        100.0, 0.1))

    def truth(C):
        return 0.07 + C / 1e6 + 0.02 * min(1.0, C / 1e4)

    pl._time = lambda topo, device: truth(topo.count(pl.L, pl.c))
    pl._seed_cost = lambda device, k: dict(overhead=0.01, rate=1e3, source="test")
    cm = pl._measure_window("cpu", 3)
    big = max(c.candidates for c in pl.ladders[(3, "window", ())])
    pred = cm["overhead"] + big / cm["rate"]
    assert len(cm["points"]) >= 3
    assert cm["points"][-1][1] >= 2 * cm["points"][0][1]
    assert 0.8 <= pred / truth(big) <= 1.25, (pred, truth(big), cm)


def test_auto_device_and_capability_fallback(monkeypatch):
    from hgsse import scan_cuda
    ds, _ = ld_ds(M=300, L=200)
    monkeypatch.setattr(scan_cuda, "cuda_usable", lambda: False)
    plan = hgsse.allocate(ds, budget_minutes=0.01, orders=(3,), benchmark=False,
                          calibration=None, n_power_samples=200)
    assert all(s.device == "cpu" and s.device_reason == "cuda unavailable"
               for s in plan.scans)
    assert plan.gpu_warmup_seconds == 0.0
    with pytest.raises(RuntimeError):
        hgsse.allocate(ds, budget_minutes=0.01, orders=(3,), device="cuda", **{
            k: v for k, v in FAST.items() if k != "device"})


def test_argument_validation(small):
    ds, _, _ = small
    for bad in (dict(alpha_split="x"), dict(count="x"), dict(powered_at="x"),
                dict(calibration="x"), dict(alpha=1.5), dict(orders=(7,)),
                dict(order_weights={3: -1})):
        with pytest.raises(ValueError):
            hgsse.allocate(ds, budget_minutes=0.01, **{**FAST, **bad})


def test_key_rejected_at_joint_threshold_is_retried_after_extension():
    """Securing is greedy in order of cost: a key whose cheapest powered scan would leave an
    already chosen scan unpowered at the joint threshold was dropped for good, even when the
    extension stage then moved that scan to a better-powered configuration (on real
    haplotypes short k = 2 windows hold the most skewed LD tables, so ε falls with reach;
    validation/allocator.py: the EUR plan on the CPU lost its k = 3 window and spent 0.3 s of
    600 s). Stubbed power and cost: a1 (k = 2, ε near the cap) blocks b1 (k = 3, many tests)
    until a1 is extended to a2; b1 must then be secured."""
    ds, _ = ld_ds(M=200, L=300)
    pl = A._Planner(ds, **A._planner_kwargs(
        (2, 3), ("window",), None, "cpu", 0.05, "union", None, 0.5, 5.0, "median", None,
        None, "common", None, None, None, 20000, 300, False, None, 0, "testable",
        100.0, 0.1))
    ka, kb = (2, "window", ()), (3, "window", ())
    a1, a2 = sorted(pl.ladders[ka], key=lambda c: c.candidates)[:2]
    b1 = sorted(pl.ladders[kb], key=lambda c: c.candidates)[0]
    pl.ladders = {ka: [a1, a2], kb: [b1]}
    pl.all_keys = [ka, kb]
    prof = {id(a1): (1e4, 0.4 ** 2, 1.0), id(a2): (1e5, 0.25 ** 2, 2.0),
            id(b1): (1e9, 0.5 ** 2, 3.0)}

    def power_sample(cfg):
        N, V, _ = prof[id(cfg)]
        return dict(N=N, N_eval=N, V_med=V, V_p90=V, min_cell_median=20.0, min_cell_p10=10.0,
                    valid_fraction=1.0, testable_fraction=1.0, lambda_q95=1.0, n=300,
                    draw_seconds_per_candidate=0.0)

    pl.power_sample = power_sample
    pl.estimate = lambda cfg: ("cpu", prof[id(cfg)][2], 0.0, "requested")
    # the blocking situation: a1 alone powered, a1 + b1 not, a2 + b1 powered
    assert pl._plan_powered([a1])[0] and not pl._plan_powered([a1, b1])[0]
    assert pl._plan_powered([a2, b1])[0]
    plan = pl.allocate(10.0)
    assert sorted(plan.names) == sorted([a2.name, b1.name]), (plan.names, plan.not_covered)
    assert {s.name: s.stage for s in plan.scans}[b1.name] == "secured"
    assert all(nc["reason"] != "not powered at the joint threshold" for nc in plan.not_covered)
