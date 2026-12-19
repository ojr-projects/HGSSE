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


# ---------------------------------------------------------------------------
# M8b: prefix-aware long-window cost model; split gap from within-stratum LD
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("topo", [
    hgsse.Topology.window(2, 7), hgsse.Topology.window(3, 6), hgsse.Topology.window(4, 5),
    hgsse.Topology.split((1, 1), inner_w=1, gap_min=5, gap_max=9),
    hgsse.Topology.split((1, 2), inner_w=3, gap_min=4),
    hgsse.Topology.split((2, 1), inner_w=3, gap_min=4, gap_max=8),
    hgsse.Topology.split((2, 2), inner_w=3, gap_min=2),
    hgsse.Topology.dilated(3, 2, 4, 12)])
@pytest.mark.parametrize("c", [1, 2])
def test_prefix_count_matches_the_engine_grouping(topo, c):
    """prefix_count = the number of groups of consecutive placements sharing their first
    k - 1 loci (per anchor, in rank order), times the c^(k-1) prefix channel combos."""
    L = 30
    _, loci, _ = topo.enumerate(L, 1)
    loci = np.asarray(loci)
    groups = 0
    prev = None
    for row in loci:
        key = tuple(row[:-1])
        if key != prev:
            groups += 1
            prev = key
    assert A.prefix_count(topo, L, c) == groups * c ** (topo.k - 1)


def test_thin_window_keeps_whole_prefix_groups_then_strides_completions():
    full = hgsse.Topology.window(3, 400)
    pt = np.asarray(full.patterns[0])
    # mild thinning: whole prefix groups (every kept prefix keeps all its completions)
    thin = A._thin_window(full, 0.1)
    tp = np.asarray(thin.patterns[0])
    assert set(map(tuple, tp)) <= set(map(tuple, pt))
    for o1 in np.unique(tp[:, 0]):
        assert np.sum(tp[:, 0] == o1) == np.sum(pt[:, 0] == o1)
    assert 0.05 <= tp.shape[0] / pt.shape[0] <= 0.2
    # strong thinning: at least _THIN_PREFIX_ROWS prefix rows, completions strided
    thin = A._thin_window(full, 1e-3)
    tp = np.asarray(thin.patterns[0])
    assert np.unique(tp[:, 0]).size >= A._THIN_PREFIX_ROWS - 1
    assert tp.shape[0] < 0.05 * pt.shape[0]
    assert A._thin_window(full, 0.6) is None
    # k = 2: one prefix (the anchor); completions strided, at least _THIN_MIN_GROUP kept
    tp = np.asarray(A._thin_window(hgsse.Topology.window(2, 2000), 1e-3).patterns[0])
    assert A._THIN_MIN_GROUP <= tp.shape[0] <= 0.05 * 2000


def _fake_cpu_seconds(pl, topo, top_k=A.DEFAULT_TOP_K):
    """Fake CPU timing with the long-window signature of real data: the cost per candidate
    is flat over the short benchmark windows (so the ladder's slope settles) and falls like
    1 / W beyond W = 200 (the share of near candidates, scored in full), plus a small cost
    per (k-1)-prefix group and a fixed cost."""
    C = topo.count(pl.L, pl.c)
    P = A.prefix_count(topo, pl.L, pl.c)
    W = int(np.asarray(topo.patterns[0]).max())
    return 0.004 + C * 2e-9 * (1.0 + 4.0 * min(1.0, 200.0 / W)) + P * 1e-9


def test_long_window_curve_corrects_the_falling_cpu_cost():
    """M8b: the M8 affine fit on short windows overestimated long CPU windows 2.5-4x
    (validation/allocator.py); the long-window curve (thinned windows, top_k scaled) must
    predict them within 15 % under a fake timing with that signature."""
    ds, _ = ld_ds(M=200, L=3000)
    pl = A._Planner(ds, **A._planner_kwargs(
        (3,), ("window",), None, "cpu", 0.05, "union", None, 0.5, 5.0, "median", None,
        None, "common", None, None, None, 20000, 300, True, None, 0, "testable",
        100.0, 0.1))
    pl._time = lambda topo, device: _fake_cpu_seconds(pl, topo)
    pl._time_engine = lambda topo, device, top_k=A.DEFAULT_TOP_K: (
        _fake_cpu_seconds(pl, topo, top_k), 100)
    pl._run_bench_scan = lambda topo, device, top_k=A.DEFAULT_TOP_K, annotate=True, \
        with_hits=False: ((_fake_cpu_seconds(pl, topo, top_k), 100) if with_hits
                          else _fake_cpu_seconds(pl, topo, top_k))
    cm = pl.cost("cpu", (3, "window", ()))
    lad = sorted(pl.ladders[(3, "window", ())], key=lambda c: c.candidates)
    assert len(cm["curve"]) >= 2 and cm["W_ladder"] < lad[-1].params["W"]
    for cfg in lad:
        truth = _fake_cpu_seconds(pl, cfg.topo)
        new = pl._seconds(cm, cfg)
        if truth >= 0.1:
            assert 0.85 <= new / truth <= 1.15, (cfg.name, new, truth)
    big = lad[-1]
    old = cm["overhead"] + big.candidates / cm["rate"]
    assert old / _fake_cpu_seconds(pl, big.topo) >= 2.0     # the M8 model's error
    # the M8 model is kept behind the planner flag
    pl2 = A._Planner(ds, **A._planner_kwargs(
        (3,), ("window",), None, "cpu", 0.05, "union", None, 0.5, 5.0, "median", None,
        None, "common", None, None, None, 20000, 300, True, None, 0, "testable",
        100.0, 0.1))
    pl2.long_windows = False
    pl2._time = pl._time
    A._BENCH_CACHE.clear()
    cm2 = pl2.cost("cpu", (3, "window", ()))
    assert "curve" not in cm2 and pl2._seconds(cm2, big) == pytest.approx(old, rel=1e-9)


def test_cost_model_reports_the_long_window_curve():
    ds, _ = ld_ds(M=300, L=2000, rho=0.7)
    A._BENCH_CACHE.clear()
    plan = hgsse.allocate(ds, budget_minutes=0.05, orders=(3,), families=("window",),
                          device="cpu", calibration=None, n_power_samples=200,
                          bench_seconds=0.02)
    ent = plan.cost_model["cpu"]["k=3 window"]
    lw = ent.get("long_windows")
    assert lw is not None and len(lw["curve"]) >= 2, ent
    assert all(c["seconds_per_candidate"] > 0 for c in lw["curve"])
    # more prefixes per candidate (shorter windows) never cost less per candidate here
    xs = [c["x"] for c in lw["curve"]]
    assert xs == sorted(xs, reverse=True)
    res = plan.run(ds, stop_at_budget=False)
    for r in res.scans:                       # loose: CI machines are noisy
        if max(r["est_seconds"], r["actual_seconds"]) >= 0.2:
            assert 1 / 3 <= r["actual_seconds"] / r["est_seconds"] <= 3, r


def _two_decay(sizes=(400, 400), blocks=(4, 40), L=1500, seed=4, n_founders=6):
    """Two strata with different LD reach: samples copy one of a few stratum-specific
    founder haplotypes per block (LD over about one block); founder frequencies drift
    between strata (Fst 0.1), so the pooled data carry LD at every distance."""
    rng = np.random.default_rng(seed)
    p = S.draw_freqs(L, (0.2, 0.5), rng)
    a, b = p * 9.0, (1 - p) * 9.0
    parts, lab = [], []
    for i, (m, B) in enumerate(zip(sizes, blocks)):
        f = np.clip(rng.beta(a, b), 0.05, 0.95)
        F = (rng.random((n_founders, L)) < f).astype(np.uint8)
        Xi = np.empty((m, L), dtype=np.uint8)
        edges = [0] + list(range(int(rng.integers(0, B)), L, B)) + [L]
        for lo, hi in zip(edges[:-1], edges[1:]):
            if hi > lo:
                Xi[:, lo:hi] = F[rng.integers(0, n_founders, m), lo:hi]
        Xi ^= (rng.random((m, L)) < 0.02).astype(np.uint8)
        parts.append(Xi)
        lab += [i] * m
    return np.vstack(parts), np.array(lab)


def test_ld_decay_within_strata():
    X, lab = _two_decay()
    ds = hgsse.Dataset.from_numpy(X)
    pooled = T.ld_decay(ds)
    w = T.ld_decay_within_strata(ds, lab, min_stratum_size=20)
    per = {p["name"]: p["decay_length"] for p in w["per_stratum"]}
    # between-stratum frequency differences: pooled "LD" at every distance
    assert pooled["decay_length"] >= 5 * w["decay_length"], (pooled["decay_length"], w)
    assert per["0"] < per["1"] and w["max_stratum_decay"] == per["1"]
    assert per["0"] <= w["decay_length"] <= per["1"]
    # one stratum = the pooled rule
    one = T.ld_decay_within_strata(ds, np.zeros(ds.M, int))
    assert one["decay_length"] == pooled["decay_length"] or \
        abs(one["decay_length"] - pooled["decay_length"]) <= 0.2 * pooled["decay_length"]
    X1, _ = S.binary_ld(400, 1500, maf=(0.15, 0.5), rho=0.8, seed=2)
    d1 = hgsse.Dataset.from_numpy(X1)
    assert T.ld_decay_within_strata(d1, np.zeros(400, int))["decay_length"] == \
        T.ld_decay(d1)["decay_length"]


def test_plan_split_gap_from_within_stratum_decay():
    X, lab = _two_decay()
    ds = hgsse.Dataset.from_numpy(X)
    kw = dict(budget_minutes=0.02, orders=(2, 3), families=("window", "split"), **FAST)
    p_auto = hgsse.allocate(ds, strata=lab, **kw)
    p_pool = hgsse.allocate(ds, strata=lab, split_gap="pooled", **kw)
    p_none = hgsse.allocate(ds, **kw)
    s = p_auto.dataset_summary
    assert s["linkage_decay_length_pooled"] == p_none.dataset_summary["linkage_decay_length"]
    assert s["linkage_decay_length"] == s["linkage_decay_length_within_strata"]
    assert s["linkage_decay_length_within_strata"] < s["linkage_decay_length_pooled"]
    assert any("split gap: LD decay" in n for n in p_auto.notes)

    def gaps(plan):
        return {sc.profile.params["gap_min"] for sc in plan.scans if sc.key[1] == "split"}
    assert gaps(p_auto) <= {s["linkage_decay_length_within_strata"] + 1}
    assert gaps(p_pool) <= {s["linkage_decay_length_pooled"] + 1}
    assert p_pool.dataset_summary["linkage_decay_length"] == s["linkage_decay_length_pooled"]
    # without strata: unchanged (pooled), no within-strata entry
    assert "linkage_decay_length_within_strata" not in p_none.dataset_summary
    assert gaps(p_none) <= {p_none.dataset_summary["linkage_decay_length"] + 1}
    with pytest.raises(ValueError):
        hgsse.allocate(ds, split_gap="max", **kw)


def test_large_split_configurations_priced_from_scaled_top_k():
    """M8b: the CPU cost per candidate also falls with the scan size (the top-K cut rises),
    so a split key priced from a small benchmark scan overestimated its large
    configurations (about 2x on the coalescent design of validation/allocator_cost.py).
    Fake timing whose cost per candidate is flat up to 3e7 candidates and then falls like
    C^-1/2, in the scan size the top-K cut emulates (C · top_k_default / top_k): the
    scaled-top_k re-runs must price the key's largest
    configuration within 15 %."""
    ds, _ = ld_ds(M=200, L=3000)
    pl = A._Planner(ds, **A._planner_kwargs(
        (3,), ("window", "split"), [(1, 2)], "cpu", 0.05, "union", None, 0.5, 5.0, "median",
        None, None, "common", None, None, None, 20000, 300, True, None, 0, "testable",
        100.0, 0.1))
    K = A.DEFAULT_TOP_K

    def fake(topo, top_k=K):
        C = topo.count(pl.L, pl.c)
        C_eq = C * K / top_k
        return 0.004 + C * 2e-9 * (1.0 + 10.0 * min(1.0, (3e7 / max(C_eq, 1.0)) ** 0.5))

    pl._time = lambda topo, device, top_k=K: fake(topo, top_k)
    pl._time_engine = lambda topo, device, top_k=K: (fake(topo, top_k), 50)
    pl._run_bench_scan = lambda topo, device, top_k=K, annotate=True, with_hits=False: (
        (fake(topo, top_k), 50) if with_hits else fake(topo, top_k))
    A._BENCH_CACHE.clear()
    key = (3, "split", (1, 2))
    cm = pl.cost("cpu", key)
    assert cm.get("size_curve"), cm
    big = max(pl.ladders[key], key=lambda c: c.candidates)
    truth = fake(big.topo)
    assert 0.85 <= pl._seconds(cm, big) / truth <= 1.15, (pl._seconds(cm, big), truth)
    assert (cm["overhead"] + big.candidates / cm["rate"]) / truth >= 1.5
    A._BENCH_CACHE.clear()


# ---------------------------------------------------------------------------
# M8c: planning time (same cost model, less benchmark work)
# ---------------------------------------------------------------------------
def _unique_groups(a):
    """The np.unique reference that _row_groups replaces."""
    _, first, inv = np.unique(a, axis=0, return_index=True, return_inverse=True)
    return inv.ravel(), first.size, first


@pytest.mark.parametrize("topo", [
    hgsse.Topology.window(2, 50), hgsse.Topology.window(3, 60), hgsse.Topology.window(4, 25),
    hgsse.Topology.window(6, 12), hgsse.Topology.dilated(4, 5, 20, 200),
    hgsse.Topology.split((2, 2), inner_w=6, gap_min=10),
    hgsse.Topology.split((1, 3), inner_w=5, gap_min=3)])
def test_row_groups_match_np_unique(topo):
    """M8c: pattern rows are sorted, so prefix groups are runs (O(n), no row sort); the
    groups, their order and first rows equal np.unique's."""
    for P in topo.patterns:
        if P.shape[1] < 1:
            continue
        a = np.asarray(P)[:, :-1]
        inv, n, first = A._row_groups(a)
        inv0, n0, first0 = _unique_groups(a)
        assert n == n0
        np.testing.assert_array_equal(inv, inv0)
        np.testing.assert_array_equal(first, first0)
    rng = np.random.default_rng(5)                 # unsorted input: the np.unique fallback
    for shape in [(300, 3), (50, 1), (7, 2)]:
        a = rng.integers(0, 4, shape)
        inv, n, first = A._row_groups(a)
        inv0, n0, first0 = _unique_groups(a)
        assert n == n0
        np.testing.assert_array_equal(inv, inv0)
        np.testing.assert_array_equal(first, first0)
    inv, n, first = A._row_groups(np.ones((5, 2), dtype=np.int64))
    assert n == 1 and list(inv) == [0] * 5 and list(first) == [0]


def _thin_window_unique(topo, fraction):
    """_thin_window as of M8b (np.unique on the prefix rows): the reference."""
    pt = np.asarray(topo.patterns[0])
    n = pt.shape[0]
    if fraction >= 0.5 or n < 4:
        return None
    if pt.shape[1] >= 2:
        pre, inv = np.unique(pt[:, :-1], axis=0, return_inverse=True)
        inv = inv.ravel()
        n_pre = pre.shape[0]
    else:
        inv = np.zeros(n, dtype=np.int64)
        n_pre = 1
    keep_pre = max(1, min(n_pre, int(round(n_pre * fraction))))
    keep_pre = min(n_pre, max(keep_pre, min(n_pre, A._THIN_PREFIX_ROWS)))
    sel = np.unique(((np.arange(keep_pre) + 0.5) * n_pre / keep_pre).astype(np.int64))
    rows = np.isin(inv, sel)
    kept = int(rows.sum())
    want = max(1, int(round(n * fraction)))
    if kept > want:
        s = max(1, int(round(kept / want)))
        gsize = np.bincount(inv[rows], minlength=n_pre)[sel]
        s = int(max(1, min(s, max(1, int(np.median(gsize)) // A._THIN_MIN_GROUP))))
        pos = np.zeros(n, dtype=np.int64)
        idx = np.flatnonzero(rows)
        starts = np.r_[0, np.flatnonzero(np.diff(inv[idx]) != 0) + 1]
        run = np.arange(idx.size) - np.repeat(starts, np.diff(np.r_[starts, idx.size]))
        pos[idx] = run
        rows &= (pos % s) == (s // 2) if s > 1 else True
    if rows.sum() == 0 or rows.sum() >= 0.5 * n:
        return None
    return pt[rows]


@pytest.mark.parametrize("k,W", [(2, 2000), (3, 400), (4, 60), (5, 30)])
@pytest.mark.parametrize("fraction", [0.2, 0.03, 1e-3])
def test_thin_window_and_prefix_count_unchanged_by_row_groups(k, W, fraction):
    full = hgsse.Topology.window(k, W)
    ref = _thin_window_unique(full, fraction)
    thin = A._thin_window(full, fraction)
    if ref is None:
        assert thin is None
    else:
        np.testing.assert_array_equal(np.asarray(thin.patterns[0]), ref)
    last = np.asarray(full.patterns[0])
    _, idx = np.unique(last[:, :-1], axis=0, return_index=True)
    ref_P = A._native_topology([last[np.sort(idx)]], []).count(500, 1)
    assert A.prefix_count(full, 500, 1) == ref_P


def test_benchmark_annotates_each_scan_once_and_reuses_the_parts():
    """M8c: a benchmark point runs the engine twice and the annotation once (M8b: two
    annotated scans), and the long-window curve and the large-scan pricing reuse the
    engine / annotation split of the ladder's last window and of the shape's benchmark
    scan instead of re-running them without the annotation."""
    ds, _ = ld_ds(M=300, L=2000, rho=0.7)
    pl = A._Planner(ds, **A._planner_kwargs(
        (3,), ("window", "split"), [(1, 2)], "cpu", 0.05, "union", None, 0.5, 5.0, "median",
        None, None, "common", None, None, None, 20000, 200, True, None, 0, "testable",
        100.0, 0.02))
    calls = []
    orig = pl._run_bench_scan

    def counted(topo, device, top_k=A.DEFAULT_TOP_K, annotate=True, with_hits=False):
        calls.append((topo.k, int(np.asarray(topo.patterns[0]).shape[0]), int(top_k),
                      bool(annotate), id(topo)))
        return orig(topo, device, top_k, annotate, with_hits)

    pl._run_bench_scan = counted
    A._BENCH_CACHE.clear()
    t = pl._time(hgsse.Topology.window(3, 10), "cpu")
    assert [c[3] for c in calls] == [False, True]           # engine, engine + annotation
    topo = hgsse.Topology.window(3, 10)
    pl._time(topo, "cpu")
    e, a, H = pl._parts_of(topo)
    assert t > 0 and e > 0 and a >= 0 and H >= 0
    calls.clear()
    cm = pl.cost("cpu", (3, "window", ()))
    assert cm.get("parts_last") is not None and len(cm.get("curve", [])) >= 2, cm
    n_pts = len(cm["points"])
    n_long = len(cm["curve"]) - 1
    # ladder: 2 scans per point, 1 annotated; long windows: one annotated scan each and no
    # engine-only re-run of the ladder's last window
    assert sum(c[3] for c in calls) == n_pts + n_long, calls
    lad_rows = {c[1] for c in calls[:2 * n_pts]}
    assert not any(c[1] in lad_rows and not c[3] for c in calls[2 * n_pts:]), calls
    lad = [c for c in cm["curve"] if c["source"] == "ladder (engine)"]
    assert len(lad) == 1
    e_b, a_b, H_b = cm["parts_last"]
    assert lad[0]["m"] == pytest.approx(e_b / cm["points"][-1][0])
    assert lad[0]["h"] == pytest.approx(a_b / max(H_b, 1))
    calls.clear()
    key = (3, "split", (1, 2))
    cs = pl.cost("cpu", key)
    if cs.get("size_curve"):
        assert cs.get("parts_hi") is not None
        # no engine-only re-run of the benchmark scan at the default top_k: one per point
        assert sum(1 for c in calls if c[2] == A.DEFAULT_TOP_K and not c[3]) == len(
            cs["points"]), calls
        assert cs["size_h"] == pytest.approx(cs["parts_hi"][1] / max(cs["parts_hi"][2], 1))
        # the scaled-top_k re-runs are of the shape's benchmark scan
        assert all(c[4] == id(cs["_hi"][0]) and c[2] < A.DEFAULT_TOP_K
                   for c in calls[2 * len(cs["points"]):]), calls
    A._BENCH_CACHE.clear()


def _draw_candidates_loop(topo, L, c, col_valid, n, rng, candidates, rank_space):
    """T._draw_candidates as of M8b (rank by rank): the reference."""
    cv = np.ones(L * c, bool) if col_valid is None else np.asarray(col_valid) != 0
    k = topo.k
    if candidates <= n:
        _, _, cols = topo.enumerate(L, c)
        ok = cv[cols].all(axis=1)
        return np.ascontiguousarray(cols[ok]), int(cols.shape[0]), int(ok.sum())
    cl = []
    n_in = n_valid = 0
    tries = 0
    while len(cl) < n and tries < 200 * n:
        for r in rng.integers(0, rank_space, size=2 * n):
            tries += 1
            d = topo.decode(int(r), L, c)
            if d is None:
                continue
            n_in += 1
            cc = d[1]
            if not cv[list(cc)].all():
                continue
            n_valid += 1
            cl.append(cc)
            if len(cl) >= n:
                break
    return np.asarray(cl, dtype=np.int64).reshape(-1, k), n_in, n_valid


@pytest.mark.parametrize("topo", [
    hgsse.Topology.window(2, 40), hgsse.Topology.window(3, 30), hgsse.Topology.window(5, 12),
    hgsse.Topology.split((1, 2), inner_w=4, gap_min=50),
    hgsse.Topology.split((2, 2), inner_w=3, gap_min=5, gap_max=40),
    hgsse.Topology.dilated(4, 3, 10, 120)])
@pytest.mark.parametrize("valid", [1.0, 0.7, 0.05])
def test_draw_candidates_vectorised_is_the_same_draw(topo, valid):
    """M8c: the chunked validity test draws the same candidates with the same counts as
    the rank-by-rank loop (same RNG stream, same stopping rank)."""
    L, c = 400, 2
    rng0 = np.random.default_rng(11)
    col_valid = (rng0.random(L * c) < valid).astype(np.uint8)
    C, rs = topo.count(L, c), topo.rank_space_size(L, c)
    for n in (1, 37, 500):
        a = T._draw_candidates(topo, L, c, col_valid, n, np.random.default_rng(3), C, rs)
        b = _draw_candidates_loop(topo, L, c, col_valid, n, np.random.default_rng(3), C, rs)
        np.testing.assert_array_equal(a[0], b[0])
        assert a[1:] == b[1:]


def test_planning_time_guard_warns_when_planning_is_a_large_part_of_the_budget():
    """M8c: the benchmark is a fixed cost of planning; a plan whose planning took more than
    PLAN_TIME_WARN_FRACTION of its budget says so (note + PlanWarning), a plan within it
    does not."""
    ds, _ = ld_ds(M=200, L=300)
    A._BENCH_CACHE.clear()
    with pytest.warns(A.PlanWarning, match="planning took"):
        p = hgsse.allocate(ds, budget_minutes=0.002, orders=(2, 3), device="cpu",
                           calibration=None, n_power_samples=100, bench_seconds=0.02)
    assert any(n.startswith("planning took") for n in p.notes)
    assert p.plan_seconds > A.PLAN_TIME_WARN_FRACTION * p.budget_seconds
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always", A.PlanWarning)
        p2 = hgsse.allocate(ds, budget_minutes=30.0, orders=(2, 3), **FAST)
    assert not any("planning took" in str(w.message) for w in wl)
    assert not any(n.startswith("planning took") for n in p2.notes)
    A._BENCH_CACHE.clear()


def test_bench_seconds_auto_scales_the_cpu_benchmark_with_the_budget():
    assert A._auto_bench_seconds(30.0) == pytest.approx(0.025)
    assert A._auto_bench_seconds(60.0) == pytest.approx(0.05)
    assert A._auto_bench_seconds(120.0) == pytest.approx(0.1)
    assert A._auto_bench_seconds(3600.0) == pytest.approx(0.1)
    assert A._auto_bench_seconds(1.0) == pytest.approx(0.025)
    assert A._resolve_bench(0.3, 30.0) == (0.3, None)
    assert A._resolve_bench("auto", 30.0) == (pytest.approx(0.025), A._AUTO_BENCH_MAX)
    with pytest.raises(ValueError):
        A._resolve_bench("fast", 30.0)
    ds, _ = ld_ds(M=200, L=300)
    A._BENCH_CACHE.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", A.PlanWarning)
        p = hgsse.allocate(ds, budget_minutes=0.5, orders=(2, 3), device="cpu",
                           calibration=None, n_power_samples=100, bench_seconds="auto")
    assert any("bench_seconds='auto'" in n and "0.025" in n for n in p.notes)
    # the GPU target keeps its floor; the CPU target is the scaled one
    pl = A._Planner(ds, **A._planner_kwargs(
        (3,), ("window",), None, "cpu", 0.05, "union", None, 0.5, 5.0, "median", None,
        None, "common", None, None, None, 20000, 100, True, None, 0, "testable", 100.0,
        0.025))
    A._apply_auto_bench(pl, A._AUTO_BENCH_MAX)
    assert pl._target("cpu") == pytest.approx(0.025)
    assert pl._target("cuda") == pytest.approx(0.3)
    mr = A.marginal_return(ds, 0.5, factors=(1, 4), orders=(2,), device="cpu",
                           calibration=None, n_power_samples=100, bench_seconds="auto")
    assert any("CPU benchmark target 0.1 s" in n for n in mr.plans[0].notes)
    A._BENCH_CACHE.clear()
