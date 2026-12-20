"""M8 budget allocator (spec §17): spend a compute budget on a *set* of scans.

"Here's the compute I'm willing to pay to discover the next few things visible that we're
powered for." :func:`allocate` chooses scans that together fit ``budget_minutes``, pushes
their reach up to the budget, and tests all of them at one family-wise level;
:meth:`Plan.run` executes the plan and returns one combined, annotated hit table.

>>> plan = hgsse.allocate(ds, budget_minutes=15)
>>> plan.print_summary()             # scans, est. time, joint threshold, power, non-coverage
>>> res = plan.run(ds)               # runs the scans in order with the joint threshold
>>> res.significant()                # hits with plan-level adjusted p <= alpha
>>> curve = hgsse.allocator.marginal_return(ds, 15)   # what each doubling of budget buys

Objective (owner, 2026-12-17)
-----------------------------
The user states which orders matter (``orders``; default all orders 2..6 that are
powered) and a cap on detectable ε (``eps_cap``). Every (order, family, block shape) is a
*key* with a ladder of configurations (the tuner's grid, :func:`hgsse.tuner.auto_tune`).
The allocator

1. **secures**, in order of cost, the cheapest powered configuration of every key that fits
   the remaining budget, then
2. **spends** the rest greedily by the largest marginal gain ``w_k · Δ ln(testable
   candidates) / Δ seconds`` (``order_weights`` ``w_k``, default 1), each step moving one
   key up its ladder,

and never takes a step that would leave any chosen scan unpowered at the plan's joint
threshold (a key blocked that way tries its next configurations and is retried after each
extension round).``objective="equal_time"`` gives every covered order the same share of the
budget; a dict ``{k: fraction}`` fixes the split.

Joint multiple testing
----------------------
One family-wise level ``alpha`` over the whole plan, weighted Bonferroni: scan ``s`` gets
the weight ``w_s`` (``Σ w_s = 1``) and its tests the per-test level ``alpha · w_s / N_s``
with ``N_s`` its testable count (``count="testable"``, the scan's ``n_testable``;
``"evaluated"`` uses ``n_evaluated``). ``alpha_split``:

* ``"union"`` (default): ``w_s = N_s / Σ N`` — a single Bonferroni threshold
  ``alpha / Σ N`` over the summed testable counts of all scans;
* ``"equal"``: ``w_s = 1 / S``;
* ``"weights"``: ``w_s ∝`` the order weight of the scan's k.

Every hit carries ``log10_p_plan = min(0, log10_p_exact + log10(N_s / w_s))`` (exact
conditional p-value; ``log10_p_plan_asym`` from the χ²₁ p) and ``significant``
(``log10_p_plan <= log10(alpha)``). Candidates reachable by two scans (e.g. a window and a
dilated scan of one order) are counted in both (conservative); the combined table keeps one
row per column tuple (the smallest ``log10_p_plan``) and lists the other scans in
``also_in``.

Power over testable candidates
------------------------------
For each configuration ``n_power_samples`` random candidates are drawn and scored (with the
scan's strata / complete-case mode): the valid and unidentifiable fractions give the
testable count ``N ≈ C · f_valid · (1 − f_unid)``; the testable tables give the smallest
cell and the information of the k-way log contrast ``θ`` (``Var θ̂ ≈ Σ_c 1 / n_c``; with
strata ``1 / Σ_s (1 / V_s)``). Detectable θ at the joint threshold ``z_s`` (50 % power) is
``z_s · sqrt(V)``; it is reported on the parity-ε scale ``ε = tanh(θ / 2^k)`` (equal to the
tuner's ``z / √M`` for balanced tables) at the median and the 10th-percentile (90th
percentile of ``V``) testable profile. A configuration is *powered* when the ε at
``powered_at`` ("median" default, or "p10") is at most ``eps_cap`` and the median
smallest cell of the testable sample (pooled table) is at least ``min_cell``.
Identifiability depends only on the (k − 1)-way margins, so counting testable candidates
is selection-safe for the exact conditional p-value.

Mode-aware cost
---------------
Seconds per scan = fixed cost + candidates / rate, measured on the dataset itself with
window scans of growing size in the plan's mode (top-K with the plan's retention
threshold, histogram, sample strata and score, complete-case, local null) on each device
that can run it; the fixed cost and rate come from the two largest benchmark scans
("measured scaling"). Without a benchmark (``benchmark=False``) the rates are the
RTX 4070 / 24-thread figures of ``bench/RESULTS.md`` (:data:`SEED_RATES`).

On the CPU (M8b) the time per candidate keeps falling with the window length and with the
scan size (the top-K cut rises, far-apart candidates are skipped after the cheap g2 bound),
so the affine fit on short benchmark windows overestimated long windows 2.5-4x. Windows
longer than the ladder's last benchmark window are priced from a long-window curve (thinned
windows run with ``top_k`` scaled by the thinned fraction, interpolated in the prefixes per
candidate x = P / C, :func:`prefix_count`), and split / dilated configurations far larger
than their benchmark scan from the same scan re-run with ``top_k`` scaled to their size;
both add the annotation cost of the retained hits. The GPU keeps the affine fit (its time
per candidate is constant beyond the fixed-cost range). Calibration is
priced too: ``calibration="sample"`` (default) scores ``n_calibration`` random candidates
per scan for ``lambda_gc`` / ``lambda_q95`` (a subsampled pass, not a second full scan);
``"histogram"`` runs every scan in histogram mode; None skips it.
"""

from __future__ import annotations

import json
import math
import time
import warnings
import zlib
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy import special, stats

from .tuner import (DEFAULT_MIN_CELL, Profile, _candidate_configs, _draw_candidates,
                    _finite, _profile_name, _sample_testable, _score_tables, _seed_ints,
                    ld_decay)

__all__ = ["allocate", "Plan", "PlanScan", "PlanResult", "marginal_return", "MarginalReturn",
           "CostModel", "PlanWarning", "ALPHA_SPLITS", "SEED_RATES", "DEFAULT_EPS_CAP"]

ALPHA_SPLITS = ("union", "equal", "weights")
#: Default cap on the detectable parity strength ε (median testable profile, joint
#: threshold): parity holding with probability 0.75 instead of 0.5.
DEFAULT_EPS_CAP = 0.5
#: Rates (evaluations/s) at M = 1024 from bench/RESULTS.md (RTX 4070 vs 24 CPU threads),
#: used when ``benchmark=False``: (device, mode) -> {k: rate}. ``mode`` is "topk" or
#: "hist"; sample strata divide by the measured slowdown at S strata (``_STRATA_SLOWDOWN``),
#: complete-case halves the CPU rate. Scaled by 1024 / M.
SEED_RATES = {
    ("cpu", "topk"): {2: 2.5e8, 3: 1.96e8, 4: 1.45e8, 5: 7.36e7, 6: 3.5e7},
    ("cpu", "hist"): {2: 1.0e8, 3: 8.14e7, 4: 5.96e7, 5: 3.96e7, 6: 2.0e7},
    ("cuda", "topk"): {2: 8.0e9, 3: 8.08e9, 4: 3.7e9, 5: 1.05e9, 6: 4.0e8},
    ("cuda", "hist"): {2: 4.0e9, 3: 4.12e9, 4: 1.04e9, 5: 1.97e8, 6: 8.0e7},
}
#: Slowdown of a stratified scan relative to the unstratified one (bench/RESULTS.md M6b,
#: k = 3-4, M = 1024): (device, mode) -> {S: factor}; interpolated in log S.
_STRATA_SLOWDOWN = {
    ("cpu", "topk"): {1: 1.0, 2: 2.6, 4: 6.1, 8: 17.0, 32: 150.0},
    ("cpu", "hist"): {1: 1.0, 2: 7.9, 4: 17.0, 8: 30.0, 32: 140.0},
    ("cuda", "topk"): {1: 1.0, 2: 1.7, 4: 2.4, 8: 4.0, 32: 60.0},
    ("cuda", "hist"): {1: 1.0, 2: 3.7, 4: 9.0, 8: 31.0, 32: 400.0},
}
_SEED_OVERHEAD = {"cpu": 0.005, "cuda": 0.015}
#: M18: floor on the alive (unpruned) share in the CPU cost model's pruning factor.
_PRUNE_ALIVE_FLOOR = 0.03

#: GPU warm-up before the first GPU scan of a run (seconds; priced in the plan).
GPU_WARMUP_SECONDS = 0.3
#: M8c budget guard: a plan whose planning time (benchmark included) exceeds this fraction
#: of its budget carries a note and a :class:`PlanWarning`.
PLAN_TIME_WARN_FRACTION = 0.25
#: M8c ``bench_seconds="auto"``: the CPU benchmark target scales with the budget,
#: budget / ``_AUTO_BENCH_RATIO`` clipped to [``_AUTO_BENCH_MIN``, ``_AUTO_BENCH_MAX``]; the
#: GPU target keeps ``_AUTO_BENCH_MAX`` (its fixed cost makes shorter GPU benchmarks
#: unrepresentative: M8b, validation/allocator_cost.py at 0.25x).
_AUTO_BENCH_RATIO = 1200.0
_AUTO_BENCH_MIN = 0.025
_AUTO_BENCH_MAX = 0.1


def _auto_bench_seconds(budget_seconds: float) -> float:
    return float(min(_AUTO_BENCH_MAX, max(_AUTO_BENCH_MIN,
                                          float(budget_seconds) / _AUTO_BENCH_RATIO)))


def _resolve_bench(bench_seconds, budget_seconds: float) -> tuple:
    """(CPU benchmark target, GPU floor or None) for ``bench_seconds`` (a number or
    "auto")."""
    if isinstance(bench_seconds, str):
        if bench_seconds != "auto":
            raise ValueError("bench_seconds must be a positive number or 'auto'")
        return _auto_bench_seconds(budget_seconds), _AUTO_BENCH_MAX
    return float(bench_seconds), None
#: Upper limit on the retained hits per scan by default (``truncated`` flags more).
DEFAULT_TOP_K = 10_000
#: Retention slack: a scan keeps candidates whose asymptotic p is within this factor of
#: the plan-level per-test threshold (the decision uses the exact p).
DEFAULT_RETAIN_FACTOR = 100.0


class PlanWarning(UserWarning):
    """A plan or its execution departs from what was asked (structure treatment not
    applied, retention possibly too strict, budget exceeded)."""


# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------
def _shape_label(family: str, blocks) -> str:
    if family == "split":
        return "split " + "+".join(str(b) for b in blocks)
    return family


@dataclass
class _Config:
    family: str
    k: int
    blocks: tuple
    params: dict
    reach: int
    candidates: int
    rank_space: int
    #: the :class:`hgsse.Topology`, or a zero-argument callable that builds it (M8d: window
    #: and dilated topologies are built on first use; their candidate counts come from
    #: :func:`_offset_set_counts`)
    _topo: object = field(repr=False)

    @property
    def topo(self):
        if callable(self._topo):
            self._topo = self._topo()
        return self._topo

    @property
    def topo_built(self) -> bool:
        return not callable(self._topo)

    @property
    def key(self) -> tuple:
        return (self.k, self.family, self.blocks)

    @property
    def name(self) -> str:
        p = dict(self.params)
        if "blocks" in p:
            p["blocks"] = list(p["blocks"])
        return _profile_name(self.family, self.k, p)


def _key_label(key) -> str:
    k, fam, blocks = key
    return f"k={k} {_shape_label(fam, blocks)}"


# ---------------------------------------------------------------------------
# Joint threshold
# ---------------------------------------------------------------------------
def _alpha_weights(Ns, ks, alpha_split: str, order_weights: dict) -> np.ndarray:
    Ns = np.asarray(Ns, dtype=np.float64)
    if Ns.size == 0:
        return Ns
    if alpha_split == "union":
        tot = float(Ns.sum())
        return Ns / tot if tot > 0 else np.full(Ns.size, 1.0 / Ns.size)
    if alpha_split == "equal":
        return np.full(Ns.size, 1.0 / Ns.size)
    w = np.array([float(order_weights.get(int(k), 1.0)) for k in ks])
    return w / w.sum()


def _per_test_log10(alpha: float, Ns, ws) -> np.ndarray:
    """log10 of the per-test level alpha · w_s / N_s."""
    Ns = np.maximum(np.asarray(Ns, dtype=np.float64), 1.0)
    return math.log10(alpha) + np.log10(np.asarray(ws, dtype=np.float64)) - np.log10(Ns)


def _z_from_log10_level(lp: float) -> float:
    """Two-sided z with 2 Φ(−z) = 10**lp (valid far below 1e-308)."""
    return float(max(-special.ndtri_exp(lp * math.log(10.0) - math.log(2.0)), 0.0))


# ---------------------------------------------------------------------------
# Plan objects
# ---------------------------------------------------------------------------
_SCAN_FLOAT_FIELDS = ("testable_est", "tests_est", "valid_fraction", "testable_fraction",
                      "est_seconds", "est_scan_seconds", "est_calibration_seconds",
                      "alpha_weight", "log10_level", "z_joint", "theta_detectable_median",
                      "theta_detectable_p10", "eps_detectable_median", "eps_detectable_p10",
                      "min_cell_median", "min_cell_p10", "lambda_q95_sample")


@dataclass
class PlanScan:
    """One scan of a :class:`Plan`. ``profile`` is a :class:`hgsse.tuner.Profile`
    (``hgsse.scan(ds, profile=scan.profile)`` runs the topology); the other fields are the
    plan's estimates: ``testable_est`` (testable candidates), ``tests_est`` (its
    Bonferroni count: testable or valid, per ``Plan.count``), ``est_seconds`` (scan +
    calibration on ``device``), ``alpha_weight`` (w_s), ``log10_level`` (per-test level
    ``log10(alpha · w_s / N_s)``), ``z_joint``, detectable θ / ε at the median and the
    10th-percentile testable profile, ``min_cell_*`` (smallest cell of the sampled
    testable tables), ``stage`` ("secured" or "extended") and ``cumulative_seconds``."""

    profile: Profile
    key: tuple
    shape: str
    candidates: int
    testable_est: float
    tests_est: float
    valid_fraction: float
    testable_fraction: float
    est_seconds: float
    est_scan_seconds: float
    est_calibration_seconds: float
    device: str
    device_reason: str
    alpha_weight: float = float("nan")
    log10_level: float = float("nan")
    z_joint: float = float("nan")
    theta_detectable_median: float = float("nan")
    theta_detectable_p10: float = float("nan")
    eps_detectable_median: float = float("nan")
    eps_detectable_p10: float = float("nan")
    min_cell_median: float = float("nan")
    min_cell_p10: float = float("nan")
    lambda_q95_sample: float = float("nan")
    powered: bool = True
    stage: str = "secured"
    cumulative_seconds: float = 0.0

    @property
    def name(self) -> str:
        return self.profile.name

    @property
    def k(self) -> int:
        return int(self.profile.k)

    @property
    def span_reach(self) -> int:
        return int(self.profile.span_reach)

    def to_dict(self) -> dict:
        d = {f: getattr(self, f) for f in (
            "key", "shape", "candidates", "device", "device_reason", "powered", "stage",
            "cumulative_seconds") + _SCAN_FLOAT_FIELDS}
        d["key"] = [d["key"][0], d["key"][1], list(d["key"][2])]
        d["profile"] = self.profile.to_dict()
        return _finite(d)

    @classmethod
    def from_dict(cls, d: dict) -> "PlanScan":
        kw = {f: (float("nan") if d.get(f) is None else d[f]) for f in _SCAN_FLOAT_FIELDS
              if f in d}
        key = d["key"]
        return cls(profile=Profile.from_dict(d["profile"]),
                   key=(int(key[0]), key[1], tuple(int(b) for b in key[2])),
                   shape=d["shape"], candidates=int(d["candidates"]), device=d["device"],
                   device_reason=d["device_reason"], powered=bool(d["powered"]),
                   stage=d["stage"], cumulative_seconds=float(d["cumulative_seconds"]), **kw)


@dataclass
class Plan:
    """Output of :func:`allocate`: ordered ``scans`` (:class:`PlanScan`, cheapest first)
    with estimated and cumulative time, ``budget_seconds``, ``est_seconds`` (sum),
    ``budget_left``, the joint-testing settings (``alpha``, ``alpha_split``, ``count``,
    ``n_tests_est`` = Σ testable estimates), ``not_covered`` (every (order, shape) left
    out, with the reason: "not affordable", "not powered", "not powered at the joint
    threshold" or "not supported"), ``mode`` (strata, complete-case, calibration, local
    null, device), ``cost_model`` (fixed cost and rate per device / order / family),
    ``notes`` and ``plan_seconds`` (time spent planning). :meth:`run` executes it."""

    scans: list
    budget_seconds: float
    alpha: float
    alpha_split: str
    count: str
    objective: object
    orders: list
    eps_cap: float
    powered_at: str
    not_covered: list
    mode: dict
    cost_model: dict
    order_weights: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    plan_seconds: float = 0.0
    dataset_summary: dict = field(default_factory=dict)
    gpu_warmup_seconds: float = 0.0
    _strata: object = field(default=None, repr=False, compare=False)
    _local_null: object = field(default=None, repr=False, compare=False)
    _costs: object = field(default=None, repr=False, compare=False)

    @property
    def costs(self) -> "CostModel | None":
        """The measured :class:`CostModel` behind this plan (M8d): pass it (or the plan)
        as ``allocate(..., cost_model=...)`` to plan again on the same data without the
        benchmark. None for a plan read from JSON."""
        return self._costs

    @property
    def est_seconds(self) -> float:
        """Σ scan estimates + the GPU warm-up (``gpu_warmup_seconds``) if any scan runs on
        the GPU."""
        return float(sum(s.est_seconds for s in self.scans) + self.gpu_warmup_seconds)

    @property
    def budget_left(self) -> float:
        return float(self.budget_seconds - self.est_seconds)

    @property
    def n_tests_est(self) -> float:
        """Σ of the scans' planned Bonferroni counts (``count``: testable or valid)."""
        return float(sum(s.tests_est for s in self.scans))

    @property
    def names(self) -> list:
        return [s.name for s in self.scans]

    @property
    def covered(self) -> list:
        """Keys (k, family, blocks) in the plan."""
        return [s.key for s in self.scans]

    def __len__(self) -> int:
        return len(self.scans)

    def __iter__(self):
        return iter(self.scans)

    def __getitem__(self, name):
        for s in self.scans:
            if s.name == name:
                return s
        raise KeyError(f"no scan {name!r}; available: {self.names}")

    # -- serialisation ------------------------------------------------------
    def to_dict(self) -> dict:
        return _finite(dict(
            format="hgsse.plan/1", scans=[s.to_dict() for s in self.scans],
            budget_seconds=self.budget_seconds, est_seconds=self.est_seconds,
            budget_left=self.budget_left, alpha=self.alpha, alpha_split=self.alpha_split,
            count=self.count, n_tests_est=self.n_tests_est,
            objective=(self.objective if isinstance(self.objective, str)
                       else {str(k): v for k, v in self.objective.items()}),
            orders=list(self.orders), eps_cap=self.eps_cap, powered_at=self.powered_at,
            order_weights={str(k): v for k, v in self.order_weights.items()},
            not_covered=self.not_covered, mode=self.mode, cost_model=self.cost_model,
            notes=list(self.notes), plan_seconds=self.plan_seconds,
            gpu_warmup_seconds=self.gpu_warmup_seconds,
            dataset_summary=self.dataset_summary))

    def to_json(self, **kwargs) -> str:
        kwargs.setdefault("indent", 2)
        return json.dumps(self.to_dict(), default=_json_default, **kwargs)

    @classmethod
    def from_json(cls, s: str) -> "Plan":
        d = json.loads(s)
        obj = d["objective"]
        if isinstance(obj, dict):
            obj = {int(k): float(v) for k, v in obj.items()}
        return cls(scans=[PlanScan.from_dict(x) for x in d["scans"]],
                   budget_seconds=d["budget_seconds"], alpha=d["alpha"],
                   alpha_split=d["alpha_split"], count=d["count"], objective=obj,
                   orders=d["orders"], eps_cap=d["eps_cap"], powered_at=d["powered_at"],
                   not_covered=d["not_covered"], mode=d["mode"], cost_model=d["cost_model"],
                   order_weights={int(k): v for k, v in d.get("order_weights", {}).items()},
                   notes=d.get("notes", []), plan_seconds=d.get("plan_seconds", 0.0),
                   gpu_warmup_seconds=d.get("gpu_warmup_seconds", 0.0),
                   dataset_summary=d.get("dataset_summary", {}))

    # -- text ----------------------------------------------------------------
    def summary(self) -> str:
        m = self.mode
        lines = [
            f"HGSSE plan: {len(self.scans)} scans, est. {self.est_seconds:.3g} s of "
            f"{self.budget_seconds:.3g} s budget (left {self.budget_left:.3g} s); "
            f"planned in {self.plan_seconds:.2f} s",
            f"  joint test: alpha={self.alpha:g} ({self.alpha_split} Bonferroni over "
            f"{self.count} counts, Σ N_est = {self.n_tests_est:.3g}); powered: ε at the "
            f"{self.powered_at} testable profile <= {self.eps_cap:g}",
            f"  mode: strata={m.get('strata')}, complete_case={m.get('complete_case')}, "
            f"calibration={m.get('calibration')}, local_null={m.get('local_null')}, "
            f"device={m.get('device')}",
            f"    {'scan':34s} {'stage':8s} {'k':>2s} {'candidates':>13s} {'testable':>10s} "
            f"{'reach':>6s} {'z':>5s} {'eps50':>6s} {'eps10':>6s} {'cell50':>6s} "
            f"{'est s':>7s} {'cum s':>7s} {'dev':>4s}",
        ]
        for s in self.scans:
            lines.append(
                f"    {s.name:34s} {s.stage:8s} {s.k:2d} {s.candidates:13,d} "
                f"{s.testable_est:10.3g} {s.span_reach:6d} {s.z_joint:5.2f} "
                f"{s.eps_detectable_median:6.3f} {s.eps_detectable_p10:6.3f} "
                f"{s.min_cell_median:6.1f} {s.est_seconds:7.3g} {s.cumulative_seconds:7.3g} "
                f"{s.device:>4s}")
        if self.not_covered:
            lines.append("  not covered:")
            for nc in self.not_covered:
                lines.append(f"    {nc['label']:22s} {nc['reason']}: {nc['detail']}")
        for n in self.notes:
            lines.append(f"  note: {n}")
        return "\n".join(lines)

    def print_summary(self) -> None:
        print(self.summary())

    def __repr__(self) -> str:
        return (f"Plan(scans={self.names}, est_seconds={self.est_seconds:.3g}, "
                f"budget_seconds={self.budget_seconds:.3g})")

    # -- execution -----------------------------------------------------------
    def run(self, ds, *, strata=None, stop_at_budget: bool = True,
            budget_slack: float = 1.0, top_k: int = DEFAULT_TOP_K,
            retain_factor: float = DEFAULT_RETAIN_FACTOR, n_threads: int | None = None,
            seed=0) -> "PlanResult":
        """Run the scans in plan order with the joint threshold.

        Each scan keeps the candidates whose asymptotic p is within ``retain_factor`` of
        its planned per-test level (at most ``top_k``; ``truncated`` is reported), and its
        hits get the exact conditional p-value. After the last scan the per-test levels are
        recomputed from the realised counts (``n_testable`` or ``n_evaluated`` of the scans
        that ran; the planned estimate for scans that did not) and every hit gets
        ``log10_p_plan`` / ``significant``. A scan whose realised level is looser than the
        retention level used is flagged (``retention_ok=False``, :class:`PlanWarning`).

        ``stop_at_budget``: a scan is not started when the elapsed time plus its estimate
        exceeds ``budget_slack · budget_seconds``; it is reported in ``not_reached`` and
        keeps its planned share of alpha (conservative). ``strata`` overrides the plan's
        sample strata (needed for a plan read back from JSON with strata).
        """
        from .scan import min_score_for_bonferroni
        from .scan import scan as _scan

        if self.mode.get("strata") is not None:
            ss = self._strata if strata is None else strata
            if ss is None:
                raise ValueError("this plan uses sample strata: pass strata=")
        else:
            if strata is not None:
                raise ValueError("the plan was made without strata; re-plan with strata=")
            ss = None
        if (int(ds.M), int(ds.L), int(ds.c)) != tuple(self.dataset_summary.get(x) for x in
                                                       ("M", "L", "c")):
            warnings.warn("plan.run: the dataset differs from the one the plan was made for "
                          "(M, L or c)", PlanWarning, stacklevel=2)
        cal = self.mode.get("calibration")
        hist = cal == "histogram"
        ln = self._local_null if self._local_null is not None else self.mode.get("local_null")
        planned_N = np.array([max(s.tests_est, 1.0) for s in self.scans])
        ks = [s.k for s in self.scans]
        w_plan = _alpha_weights(planned_N, ks, self.alpha_split, self.order_weights)
        lvl_plan = _per_test_log10(self.alpha, planned_N, w_plan)
        t_start = time.perf_counter()
        rows, results, not_reached = [], [], []
        warmup = 0.0
        for i, s in enumerate(self.scans):
            elapsed = time.perf_counter() - t_start
            if stop_at_budget and elapsed + s.est_seconds > budget_slack * self.budget_seconds:
                not_reached.append(dict(name=s.name, key=list(s.key), est_seconds=s.est_seconds,
                                        elapsed_seconds=elapsed,
                                        reason="budget reached before this scan"))
                rows.append(dict(name=s.name, ran=False, est_seconds=s.est_seconds))
                results.append(None)
                continue
            # retention: the planned level, loosened by retain_factor and by a factor 4 on
            # the count (realised testable counts can be smaller than estimated)
            retain_lp = min(0.0, float(lvl_plan[i]) + math.log10(retain_factor * 4.0))
            ms = min_score_for_bonferroni(retain_lp, 1)
            if s.device == "cuda":       # timed separately (the plan prices it once)
                from . import tuner as _tuner
                tw0 = time.perf_counter()
                _tuner._gpu_warm_up(GPU_WARMUP_SECONDS)
                warmup += time.perf_counter() - tw0
            t0 = time.perf_counter()
            res = _scan(ds, profile=s.profile, device=s.device, min_score=ms, top_k=top_k,
                        histogram=hist or ln is not None, n_threads=n_threads,
                        **({"strata": ss} if ss is not None else {}),
                        **({"local_null": ln} if ln is not None else {}))
            t_scan = time.perf_counter() - t0
            if res.device == "cuda":
                from . import tuner as _tuner
                _tuner._GPU_WARM = time.monotonic()
            lam = dict(lambda_gc=res.lambda_gc, lambda_q95=res.lambda_q95,
                       calibration="histogram" if res.histogram is not None else None)
            t_cal = 0.0
            if cal == "sample":
                t1 = time.perf_counter()
                lam = _sample_lambdas(ds, s.profile.topology(), ss,
                                      int(self.mode.get("n_calibration", 20000)),
                                      n_threads, seed=(seed, i),
                                      candidates=s.profile.candidates,
                                      rank_space=s.profile.rank_space)
                t_cal = time.perf_counter() - t1
            actual = t_scan + t_cal
            rows.append(dict(
                name=s.name, ran=True, k=s.k, family=s.key[1], shape=s.shape,
                device=res.device, est_seconds=s.est_seconds, actual_seconds=actual,
                est_scan_seconds=s.est_scan_seconds, actual_scan_seconds=t_scan,
                est_calibration_seconds=s.est_calibration_seconds,
                actual_calibration_seconds=t_cal, ratio=actual / max(s.est_seconds, 1e-9),
                n_evaluated=int(res.n_evaluated), n_testable=int(res.n_testable),
                testable_est=s.testable_est, n_retained=len(res.hits),
                truncated=res.truncated, retain_log10_level=retain_lp, **lam))
            results.append(res)
        total = time.perf_counter() - t_start
        # realised joint levels
        N = np.array([(r["n_testable"] if self.count == "testable" else r["n_evaluated"])
                      if r["ran"] else max(s.tests_est, 1.0)
                      for r, s in zip(rows, self.scans)],
                     dtype=np.float64)
        if self.alpha_split == "union":
            w = N / N.sum() if N.sum() > 0 else w_plan
        else:
            w = w_plan
        lvl = _per_test_log10(self.alpha, N, w)
        adj = np.log10(np.maximum(N, 1.0)) - np.log10(w)       # log10(N_s / w_s)
        for i, r in enumerate(rows):
            r["alpha_weight"] = float(w[i])
            r["log10_level"] = float(lvl[i])
            r["n_tests"] = float(N[i])
            if r["ran"]:
                r["retention_ok"] = bool(r["retain_log10_level"] >= lvl[i] - 1e-12
                                         or r["retain_log10_level"] >= 0.0)
                if not r["retention_ok"]:
                    warnings.warn(f"plan.run: scan {r['name']}: realised per-test level "
                                  f"{lvl[i]:.3g} is looser than the retention level "
                                  f"{r['retain_log10_level']:.3g}; hits between them were "
                                  "not kept (raise retain_factor)", PlanWarning, stacklevel=2)
        thr = math.log10(self.alpha)
        for i, res in enumerate(results):
            if res is None:
                continue
            h = res.hits
            lp_e = np.asarray(h.data["log10_p_exact"], dtype=np.float64)
            lp_a = np.asarray(h.data["log10_p"], dtype=np.float64)
            h.data["log10_p_plan"] = np.minimum(lp_e + adj[i], 0.0)
            h.data["log10_p_plan_asym"] = np.minimum(lp_a + adj[i], 0.0)
            h.data["significant"] = h.data["log10_p_plan"] <= thr
            h.meta["plan"] = _finite(dict(
                scan=self.scans[i].name, alpha=self.alpha, alpha_split=self.alpha_split,
                count=self.count, alpha_weight=float(w[i]), n_tests=float(N[i]),
                log10_level=float(lvl[i]), n_tests_plan=float(N.sum())))
            rows[i]["n_significant"] = int(np.sum(h.data["significant"]))
        return PlanResult(plan=self, scans=rows, results=results, not_reached=not_reached,
                          seconds=total, alpha=self.alpha, gpu_warmup_seconds=warmup)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o).__name__)


def _sample_lambdas(ds, topo, ss, n: int, n_threads, seed, candidates=None,
                    rank_space=None) -> dict:
    """λ_gc / λ_q95 from ``n`` random candidates of ``topo`` (identifiable ones)."""
    from .calibrate import CHI2_1_MEDIAN
    if n <= 0:
        return dict(lambda_gc=None, lambda_q95=None, calibration="sample", n_calibration=0)
    L, c = int(ds.L), int(ds.c)
    if candidates is None:
        candidates = topo.count(L, c)
    if rank_space is None:
        rank_space = topo.rank_space_size(L, c)
    rng = np.random.default_rng(np.random.SeedSequence(_seed_ints(seed)))
    cols, _, _ = _draw_candidates(topo, L, c, ds.col_valid, n, rng, candidates, rank_space)
    sc = _score_tables(ds, cols, ss, n_threads, tables=False)
    g = sc["g2"][~sc["unid"]]
    if g.size == 0:
        return dict(lambda_gc=None, lambda_q95=None, calibration="sample",
                    n_calibration=int(cols.shape[0]))
    return dict(lambda_gc=float(np.median(g) / CHI2_1_MEDIAN),
                lambda_q95=float(np.quantile(g, 0.95) / stats.chi2.ppf(0.95, 1)),
                calibration="sample", n_calibration=int(cols.shape[0]))


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
@dataclass
class PlanResult:
    """Output of :meth:`Plan.run`: per-scan ``scans`` rows (estimated vs actual seconds,
    ``ratio``, counts, retained / significant hits, λ's, joint level), ``results`` (the
    :class:`hgsse.scan.ScanResult` of each scan, None if not run; their hits carry
    ``log10_p_plan`` and ``significant``), ``not_reached``, ``seconds`` and the combined
    table :attr:`hits` (one row per column tuple)."""

    plan: Plan
    scans: list
    results: list
    not_reached: list
    seconds: float
    alpha: float
    gpu_warmup_seconds: float = 0.0
    _table: dict | None = field(default=None, repr=False)

    @property
    def hits(self) -> dict:
        """Combined hit table (dict of equal-length columns): ``scan``, ``k``, ``family``,
        ``shape``, ``loci``, ``columns``, ``orig_pos``, ``label`` (lists per row),
        ``score``, ``g2``, ``z``, ``log10_p``, ``log10_p_exact``, ``log10_p_plan``,
        ``log10_p_plan_asym``, ``significant``, ``unidentifiable``, ``also_in``; sorted by
        ``log10_p_plan`` then ``log10_p``. Duplicate column tuples across scans keep the
        row with the smallest ``log10_p_plan``."""
        if self._table is None:
            self._table = self._combine()
        return self._table

    def _combine(self) -> dict:
        names = ("scan", "k", "family", "shape", "loci", "columns", "orig_pos", "label",
                 "score", "g2", "z", "log10_p", "log10_p_exact", "log10_p_plan",
                 "log10_p_plan_asym", "significant", "unidentifiable")
        rows = []
        for res, srow in zip(self.results, self.scans):
            if res is None:
                continue
            h = res.hits
            d = h.data
            for j in range(len(h)):
                rows.append(dict(
                    scan=srow["name"], k=int(srow["k"]), family=srow["family"],
                    shape=srow["shape"], loci=[int(x) for x in h.loci[j]],
                    columns=[int(x) for x in h.columns[j]],
                    orig_pos=[int(x) for x in d["orig_pos"][j]] if "orig_pos" in d else None,
                    label=[str(x) for x in d["label"][j]] if "label" in d else None,
                    score=float(h.score[j]), g2=float(d["g2"][j]), z=float(d["z"][j]),
                    log10_p=float(d["log10_p"][j]), log10_p_exact=float(d["log10_p_exact"][j]),
                    log10_p_plan=float(d["log10_p_plan"][j]),
                    log10_p_plan_asym=float(d["log10_p_plan_asym"][j]),
                    significant=bool(d["significant"][j]),
                    unidentifiable=bool(d["unidentifiable"][j])))
        rows.sort(key=lambda r: (r["log10_p_plan"], r["log10_p"]))
        seen: dict = {}
        out = []
        for r in rows:
            t = tuple(r["columns"])
            if t in seen:
                seen[t]["also_in"].append(r["scan"])
                continue
            r["also_in"] = []
            seen[t] = r
            out.append(r)
        cols = {n: [r[n] for r in out] for n in names + ("also_in",)}
        for n in ("score", "g2", "z", "log10_p", "log10_p_exact", "log10_p_plan",
                  "log10_p_plan_asym"):
            cols[n] = np.asarray(cols[n], dtype=np.float64)
        for n in ("significant", "unidentifiable"):
            cols[n] = np.asarray(cols[n], dtype=bool)
        cols["k"] = np.asarray(cols["k"], dtype=np.int64)
        return cols

    def __len__(self) -> int:
        return len(self.hits["scan"])

    def significant(self) -> dict:
        """Rows of :attr:`hits` with ``significant`` (plan-level adjusted p <= alpha)."""
        h = self.hits
        m = np.asarray(h["significant"], dtype=bool)
        return {n: (v[m] if isinstance(v, np.ndarray) else [x for x, ok in zip(v, m) if ok])
                for n, v in h.items()}

    @property
    def n_significant(self) -> int:
        return int(np.sum(self.hits["significant"]))

    def to_pandas(self):
        import pandas as pd
        return pd.DataFrame({n: (list(v) if isinstance(v, np.ndarray) else v)
                             for n, v in self.hits.items()})

    def to_arrow(self):
        import pyarrow as pa
        h = self.hits
        tbl = pa.table({n: (pa.array(v) if not isinstance(v, np.ndarray) else pa.array(v))
                        for n, v in h.items()})
        meta = json.dumps(_finite(dict(format="hgsse.plan_hits/1", alpha=self.alpha,
                                       scans=self.scans, not_reached=self.not_reached,
                                       seconds=self.seconds,
                                       plan=self.plan.to_dict())), default=_json_default)
        return tbl.replace_schema_metadata({b"hgsse": meta.encode()})

    def to_parquet(self, path, **kwargs) -> None:
        import pyarrow.parquet as pq
        pq.write_table(self.to_arrow(), path, **kwargs)

    def summary(self) -> str:
        lines = [f"HGSSE plan run: {sum(r['ran'] for r in self.scans)} of {len(self.scans)} "
                 f"scans in {self.seconds:.3g} s (budget {self.plan.budget_seconds:.3g} s); "
                 f"{self.n_significant} significant at alpha={self.alpha:g}",
                 f"    {'scan':34s} {'est s':>8s} {'actual s':>9s} {'ratio':>6s} "
                 f"{'testable':>11s} {'level':>7s} {'kept':>6s} {'sig':>5s} {'λ_q95':>6s}"]
        for r in self.scans:
            if not r["ran"]:
                lines.append(f"    {r['name']:34s} {r['est_seconds']:8.3g}  not reached")
                continue
            lq = r.get("lambda_q95")
            lines.append(
                f"    {r['name']:34s} {r['est_seconds']:8.3g} {r['actual_seconds']:9.3g} "
                f"{r['ratio']:6.2f} {r['n_testable']:11,d} {r['log10_level']:7.2f} "
                f"{r['n_retained']:6d}{'+' if r['truncated'] else ' '}"
                f"{r.get('n_significant', 0):5d} "
                f"{'n/a' if lq is None else format(lq, '.2f'):>6s}")
        return "\n".join(lines)

    def print_summary(self) -> None:
        print(self.summary())


# ---------------------------------------------------------------------------
# Reusable cost model (M8d)
# ---------------------------------------------------------------------------
#: what a cost model depends on besides the entries' own (device, order, family, shape)
_COST_FINGERPRINT_KEYS = ("M", "L", "c", "data", "complete_case", "strata", "histogram",
                          "local_null", "n_threads", "split_decay", "bench_seconds",
                          "gpu_bench_floor", "long_windows")


def _cm_public(cm: dict) -> dict:
    """A cost-model entry without its benchmark objects (topologies), JSON-friendly."""
    out = {}
    for k, v in cm.items():
        if k == "_hi":
            continue
        if isinstance(v, tuple):
            v = list(v)
        out[k] = v
    return out


@dataclass
class CostModel:
    """The benchmark-measured cost model of a planner (M8d): one entry per (device, k,
    family, block shape), as priced by the plan (``Plan.cost_model`` is its summary).

    Obtain it from ``plan.costs`` (or ``marginal_return(...).costs``) and pass it back as
    ``allocate(ds, ..., cost_model=plan.costs)`` (a :class:`Plan` or
    :class:`MarginalReturn` is accepted too): a re-plan on the same data then costs the set-up
    and the power samples only. It is used only when its ``fingerprint`` matches the new
    planner's: the dataset (shape and a digest of its bits, complete-case), the sample strata,
    histogram / local-null mode, ``n_threads``, the split decay length, ``bench_seconds``
    (and its GPU floor) and the long-window model; otherwise it is ignored with a note and a
    :class:`PlanWarning` saying which field differed, and the planner benchmarks afresh.
    Entries for a device, order or shape the model does not have are measured and added (to
    the new plan's model, not this one). A long-window entry measured for a smaller budget
    (``budget_seconds``) is measured again, further, when the new budget is larger.
    ``to_dict`` / ``from_dict`` (and ``to_json`` / ``from_json``) keep it across sessions;
    a model read back prices plans as the original did."""

    fingerprint: dict
    entries: dict
    budget_seconds: float | None = None
    bench_seconds_spent: float = 0.0
    #: candidates per second of the calibration-sample scoring (None: not measured)
    cal_rate: float | None = None
    #: seconds per drawn candidate of each configuration's random draw (by name; part of
    #: the calibration price)
    draw_seconds: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.entries)

    def matches(self, fingerprint: dict) -> tuple:
        """(True, "") or (False, "<field>: this model <a>, planner <b>")."""
        for k in _COST_FINGERPRINT_KEYS:
            a, b = self.fingerprint.get(k), fingerprint.get(k)
            if a != b:
                return False, f"{k}: cost model {a!r}, planner {b!r}"
        return True, ""

    def summary(self) -> str:
        fp = self.fingerprint
        lines = [f"HGSSE cost model: {len(self.entries)} entries, M={fp.get('M')} "
                 f"L={fp.get('L')} c={fp.get('c')} strata={fp.get('strata_desc')} "
                 f"n_threads={fp.get('n_threads')} bench_seconds={fp.get('bench_seconds')}; "
                 f"measured for budgets up to {self.budget_seconds} s in "
                 f"{self.bench_seconds_spent:.3g} s of benchmark"]
        for (d, k, fam, blocks), cm in sorted(self.entries.items(), key=lambda kv: str(kv[0])):
            extra = []
            if cm.get("curve"):
                extra.append(f"long windows to W={max(c['W'] for c in cm['curve'])}")
            if cm.get("truncated"):
                extra.append(f"stopped at W={cm['truncated']['W_measured']} "
                             f"(budget {cm['truncated']['budget_seconds']:.3g} s)")
            if cm.get("size_curve"):
                extra.append(f"large scans to C={max(c['C'] for c in cm['size_curve']):.3g}")
            lines.append(f"  {d:4s} {_key_label((k, fam, blocks)):16s} fixed "
                         f"{cm['overhead']:.3g} s, rate {cm['rate']:.3g}/s ({cm['source']})"
                         + ("; " + ", ".join(extra) if extra else ""))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return dict(format="hgsse.cost_model/1", fingerprint=dict(self.fingerprint),
                    budget_seconds=self.budget_seconds, cal_rate=self.cal_rate,
                    draw_seconds=dict(self.draw_seconds),
                    bench_seconds_spent=self.bench_seconds_spent,
                    entries=[dict(device=d, k=k, family=f, blocks=list(b), model=_cm_public(cm))
                             for (d, k, f, b), cm in self.entries.items()])

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), default=_json_default, **kwargs)

    @classmethod
    def from_dict(cls, d: dict) -> "CostModel":
        if d.get("format") != "hgsse.cost_model/1":
            raise ValueError("not an hgsse cost model (format hgsse.cost_model/1)")
        ent = {}
        for e in d["entries"]:
            cm = dict(e["model"])
            for key in ("parts_last", "parts_hi"):
                if cm.get(key) is not None:
                    cm[key] = tuple(cm[key])
            if cm.get("points") is not None:
                cm["points"] = [tuple(p) for p in cm["points"]]
            ent[(e["device"], int(e["k"]), e["family"], tuple(int(b) for b in e["blocks"]))] = cm
        fp = dict(d["fingerprint"])
        return cls(fingerprint=fp, entries=ent, budget_seconds=d.get("budget_seconds"),
                   bench_seconds_spent=float(d.get("bench_seconds_spent", 0.0)),
                   cal_rate=d.get("cal_rate"), draw_seconds=dict(d.get("draw_seconds", {})))

    @classmethod
    def from_json(cls, s: str) -> "CostModel":
        return cls.from_dict(json.loads(s))


def _as_cost_model(obj):
    if obj is None or isinstance(obj, CostModel):
        return obj
    c = getattr(obj, "costs", None)
    if isinstance(c, CostModel):
        return c
    if isinstance(obj, dict):
        return CostModel.from_dict(obj)
    raise TypeError("cost_model: a CostModel, a Plan or MarginalReturn with .costs, or a "
                    "CostModel.to_dict() dict")


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------
_BENCH_CACHE: dict = {}
_W_BENCH = (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500,
            750, 1000, 1500, 2000, 3000, 4000)
#: Long-window benchmark (CPU): at most this many window lengths beyond the full-data
#: ladder, consecutive measured lengths at most this ratio apart.
_LONG_MAX_POINTS = 3
_LONG_W_RATIO = 4.0
#: Thinned long windows keep about this many (k-1)-prefix rows (evenly spaced) and, after
#: completion thinning, about this many completions per kept prefix (so that the per-prefix
#: cost stays amortised as in the full window).
_THIN_PREFIX_ROWS = 8
_THIN_MIN_GROUP = 8
#: M8c: a benchmark scan with more than 2x this many retained hits times the annotation of
#: this many of them (every (H / n)-th by score) and, when that projects to at least
#: ``_ANNOT_PROJECT_MIN`` seconds for all H, prices the annotation by the projection
#: (exact p with sample strata: 0.4-0.7 ms per hit, 4-7 s for 10,000 hits on the 1000
#: Genomes founders; projection within 0-3 % of the full annotation there). Below that the
#: hits are annotated in full, as before (the per-call overhead of a few ms would bias a
#: projection of a cheap annotation upward).
_ANNOT_SAMPLE = 1000
_ANNOT_PROJECT_MIN = 0.5
#: M8d: the planner counts window / dilated configurations in closed form and builds their
#: topologies on first use (False: built up front, as before M8d)
_LAZY_TOPOLOGIES = True
#: M8d: a benchmark point whose first engine-only run takes at least max(this, 2 x
#: ``bench_seconds``) seconds is timed once (no best-of-two repeat; on either device the
#: two runs of such a scan agreed within 1-3 % on the 1000 Genomes founders); its hits are
#: annotated directly
_SINGLE_RUN_MIN = 0.25
#: M8d: GPU window ladder cap (target times) on the predicted time of the next point
_GPU_LADDER_CAP = 10.0
#: M8d: floor on the GPU benchmark's bench_seconds (target 3x): validation/allocator_cost.py
#: at 0.25x (GPU target 0.075 s) priced long k = 3 windows 3x over (M8b), the target sat
#: inside the GPU's fixed-cost range
_GPU_BENCH_FLOOR = 0.1
#: M8d: an annotation whose projection from ``_ANNOT_SAMPLE_SMALL`` evenly spaced hits
#: reaches ``_ANNOT_SMALL_MIN`` seconds is priced by that projection (founders, five
#: strata, k = 2, 3.1-6.4 s for 10,000 hits: projection / full 1.01-1.12 from 300 hits,
#: 0.96-1.04 from 1,000; cheap annotations project 1.2-1.8x over from 300 hits, hence the
#: floor); below it the ``_ANNOT_SAMPLE`` rule of M8c applies
_ANNOT_SAMPLE_SMALL = 300
_ANNOT_SMALL_MIN = 2.0


def _offset_set(family: str, params: dict) -> list | None:
    """The sorted offsets a one-block window / dilated topology draws its (k-1)-subsets
    from (window: 1..W; dilated: 1..W_local and the multiples of stride up to W_far), or
    None for other families / a window with ``g_max``."""
    if family == "window" and params.get("g_max") is None:
        return list(range(1, int(params["W"]) + 1))
    if family == "dilated":
        wl, st, wf = int(params["W_local"]), int(params["stride"]), int(params["W_far"])
        return sorted(set(range(1, wl + 1)) | set(range(st, wf + 1, st)))
    return None


def _offset_set_counts(offsets, k: int, L: int, c: int) -> tuple:
    """(candidates, rank-space size) of the one-block topology whose pattern rows are all
    (k-1)-subsets of ``offsets`` (sorted, positive), for ``L`` loci and ``c`` channels,
    without building it (M8d; :meth:`Topology.count` / :meth:`Topology.rank_space_size`
    build the pattern table, up to millions of rows for long windows). A row whose largest
    offset is the j-th smallest (1-based) can be completed in C(j-1, k-2) ways and placed at
    L - o_j anchors; the rank space is L · C(n, k-1) · c^k (radices [L, P, c^k]).
    Raises OverflowError when the rank space reaches 2^63, as the native method does."""
    n = len(offsets)
    ck = int(c) ** int(k)
    C = sum(math.comb(j, k - 2) * max(0, int(L) - int(o))
            for j, o in enumerate(offsets)) * ck
    rs = int(L) * math.comb(n, k - 1) * ck
    if rs >= 2 ** 63:
        raise OverflowError("rank space too large")
    return int(C), int(rs)


def _offset_set_prefix_count(offsets, k: int, L: int, c: int) -> int:
    """:func:`prefix_count` of the one-block topology whose pattern rows are all
    (k-1)-subsets of ``offsets`` (sorted), in closed form (M8d): a (k-1)-prefix row is a
    (k-2)-subset whose largest offset o_j is not the last one, its shortest completion is
    o_(j+1), and it can be placed at L - o_(j+1) anchors."""
    n = len(offsets)
    if k == 2:
        return int(c) * max(0, int(L) - int(offsets[0])) if n else 0
    P = sum(math.comb(j, k - 3) * max(0, int(L) - int(offsets[j + 1]))
            for j in range(k - 3, n - 1))
    return int(P) * int(c) ** (k - 1)


def _native_topology(patterns, gaps):
    from ._native import core
    from .topology import DEFAULT_MAX_PATTERN_ROWS, Topology
    arrs = [np.ascontiguousarray(np.asarray(p, dtype=np.int64)) for p in patterns]
    return Topology(core().Topology.from_patterns(arrs, list(gaps), DEFAULT_MAX_PATTERN_ROWS))


def _row_groups(a: np.ndarray) -> tuple:
    """(group index per row, number of groups, first row of each group) of the distinct
    rows of ``a``, groups numbered in lexicographic order: what ``np.unique(a, axis=0,
    return_index=True, return_inverse=True)`` gives. M8c: a topology's pattern rows are in
    lexicographic order (:class:`hgsse.Topology`), so equal rows are adjacent and the groups
    are runs, found in O(n) (``np.unique`` on rows sorts a void view: 15 s of the founders'
    planning). Unsorted input falls back to ``np.unique``."""
    a = np.asarray(a)
    n = a.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64), 0, np.zeros(0, dtype=np.int64)
    if a.ndim == 1:
        a = a[:, None]
    if a.shape[1] == 0:
        return np.zeros(n, dtype=np.int64), 1, np.zeros(1, dtype=np.int64)
    d = a[1:] != a[:-1]
    new = d.any(axis=1)
    # sorted: at the first differing column of each adjacent pair the value increases
    j = np.argmax(d[new], axis=1)
    if np.all(a[1:][new, j] > a[:-1][new, j]):
        inv = np.concatenate(([0], np.cumsum(new))).astype(np.int64)
        first = np.concatenate(([0], np.flatnonzero(new) + 1)).astype(np.int64)
        return inv, int(first.size), first
    _, first, inv = np.unique(a, axis=0, return_index=True, return_inverse=True)
    return inv.ravel().astype(np.int64), int(first.size), first.astype(np.int64)


def prefix_count(topo, L: int, c: int = 1) -> int:
    """Number of (k-1)-prefix groups the CPU engine forms for ``topo`` on ``L`` loci with
    ``c`` channels: consecutive placements that share their first k-1 loci, times the c^(k-1)
    prefix channel combinations (the engine computes the prefix AND-monomials once per
    group and reuses them for every last site of the group). Exact: the count of in-bounds
    placements of the topology whose last block keeps, per distinct prefix row, only its
    shortest completion (a 1-site last block: only its smallest gap)."""
    pats = [np.asarray(p) for p in topo.patterns]
    gaps = list(topo.gaps)
    last = pats[-1]
    if last.shape[1] == 0:
        if not gaps:
            raise ValueError("a topology has k >= 2")
        gaps[-1] = (gaps[-1][0], gaps[-1][0])
    else:
        _, _, idx = _row_groups(last[:, :-1])
        pats[-1] = last[np.sort(idx)]
    return int(_native_topology(pats, gaps).count(int(L), int(c))) // int(c)


def _thin_window(topo, fraction: float):
    """A window topology thinned to about ``fraction`` of its pattern rows for the long-
    window benchmark: evenly spaced (k-1)-prefix rows first (whole prefix groups, so the
    distance mix and the prefix reuse of the full window are kept), down to about
    ``_THIN_PREFIX_ROWS`` of them; beyond that every s-th completion within each kept group
    (at least ``_THIN_MIN_GROUP`` per group where the group has them). Returns the thinned
    topology or None when no thinning is needed."""
    pt = np.asarray(topo.patterns[0])
    n = pt.shape[0]
    if fraction >= 0.5 or n < 4:
        return None
    if pt.shape[1] >= 2:
        inv, n_pre, _ = _row_groups(pt[:, :-1])
    else:                                  # k = 2: one prefix (the anchor)
        inv = np.zeros(n, dtype=np.int64)
        n_pre = 1
    keep_pre = max(1, min(n_pre, int(round(n_pre * fraction))))
    keep_pre = min(n_pre, max(keep_pre, min(n_pre, _THIN_PREFIX_ROWS)))
    # the middle row of each of keep_pre equal runs of prefix rows (not the first: in a
    # window the first prefix row is the nearest pair, the most expensive to score)
    sel = np.unique(((np.arange(keep_pre) + 0.5) * n_pre / keep_pre).astype(np.int64))
    rows = np.isin(inv, sel)
    kept = int(rows.sum())
    want = max(1, int(round(n * fraction)))
    if kept > want:
        # completions: every s-th row of each kept group (groups are contiguous runs)
        s = max(1, int(round(kept / want)))
        gsize = np.bincount(inv[rows], minlength=n_pre)[sel]
        s = int(max(1, min(s, max(1, int(np.median(gsize)) // _THIN_MIN_GROUP))))
        pos = np.zeros(n, dtype=np.int64)
        idx = np.flatnonzero(rows)
        starts = np.r_[0, np.flatnonzero(np.diff(inv[idx]) != 0) + 1]
        run = np.arange(idx.size) - np.repeat(starts, np.diff(np.r_[starts, idx.size]))
        pos[idx] = run
        rows &= (pos % s) == (s // 2) if s > 1 else True
    if rows.sum() == 0 or rows.sum() >= 0.5 * n:
        return None
    return _native_topology([pt[rows]], [])


def _slope_settled(pts, drop: float = 0.8) -> bool:
    """True when the time per candidate of the last benchmark segment is at least ``drop``
    times that of the previous one (needs three points; two points cannot tell)."""
    if len(pts) < 3:
        return False
    (c0, t0), (c1, t1), (c2, t2) = pts[-3:]
    s_prev = (t1 - t0) / max(c1 - c0, 1)
    s_last = (t2 - t1) / max(c2 - c1, 1)
    if s_prev <= 0:
        return s_last > 0
    return s_last >= drop * s_prev


def _ds_fingerprint(ds) -> tuple:
    w = np.asarray(ds.words)
    step = max(1, w.shape[0] // 64)
    return (int(ds.M), int(ds.L), int(ds.c), hash(np.ascontiguousarray(w[::step]).tobytes()),
            getattr(ds, "presence", None) is not None)


def _digest(a) -> str:
    import hashlib
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _interp_log(table: dict, x: float) -> float:
    xs = sorted(table)
    if x <= xs[0]:
        return float(table[xs[0]])
    if x >= xs[-1]:
        return float(table[xs[-1]] * (x / xs[-1]))
    for a, b in zip(xs, xs[1:]):
        if a <= x <= b:
            t = (math.log(x) - math.log(a)) / (math.log(b) - math.log(a))
            return float(math.exp((1 - t) * math.log(table[a]) + t * math.log(table[b])))
    return float(table[xs[-1]])


class _Planner:
    def __init__(self, ds, *, orders, families, split_shapes, device, alpha, alpha_split,
                 order_weights, eps_cap, min_cell, powered_at, strata, min_stratum_size,
                 strata_score, structure, local_null, calibration, n_calibration,
                 n_power_samples, benchmark, n_threads, seed, count, retain_factor,
                 bench_seconds, split_gap="auto", cost_model=None):
        from .hits import dataset_summary
        from .scan import DEVICES
        from . import scan_cuda

        t0 = time.perf_counter()
        if device not in DEVICES:
            raise ValueError(f"unknown device {device!r}; expected one of {DEVICES}")
        if alpha_split not in ALPHA_SPLITS:
            raise ValueError(f"alpha_split must be one of {ALPHA_SPLITS}")
        if count not in ("testable", "evaluated"):
            raise ValueError("count must be 'testable' or 'evaluated'")
        if powered_at not in ("median", "p10"):
            raise ValueError("powered_at must be 'median' or 'p10'")
        if calibration not in ("sample", "histogram", None):
            raise ValueError("calibration must be 'sample', 'histogram' or None")
        if strata_score != "common":
            raise ValueError("a plan tests the common k-way effect (strata_score='common'); "
                             "'sum' has no exact p-value for the joint threshold")
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        self.ds = ds
        self.alpha = float(alpha)
        self.alpha_split = alpha_split
        self.count = count
        self.eps_cap = float(eps_cap)
        self.min_cell = float(min_cell)
        self.powered_at = powered_at
        self.order_weights = {int(k): float(v) for k, v in (order_weights or {}).items()}
        if any(v <= 0 for v in self.order_weights.values()):
            raise ValueError("order_weights must be positive")
        self.n_threads = n_threads
        self.seed = seed
        self.n_power = int(n_power_samples)
        # M18: rescale CPU costs by the estimated pruned share. Off: the cost model is
        # measured on this dataset with the pruning engine, so the pruned share is already
        # in it; the extra factor made estimates worse (1000 Genomes rare k = 3: actual /
        # estimate 1.03-1.11 without, 0.63-0.79 with; validation/investigations/
        # distinct_and_pruning/results/allocator_prune.md). Kept for experiments.
        self.prune_costs = False
        self.benchmark = bool(benchmark)
        self.retain_factor = float(retain_factor)
        self.bench_seconds = float(bench_seconds)
        #: CPU long-window benchmark (M8b); False reproduces the M8 affine cost model
        self.long_windows = True
        #: the GPU benchmark target is at least 3x this (M8c: bench_seconds="auto" only;
        #: M8d: always, so an explicit bench_seconds below it no longer puts the GPU
        #: target inside the GPU's fixed-cost range)
        self.gpu_bench_floor = _GPU_BENCH_FLOOR
        self.notes: list = []
        ks_all = (2, 3, 4, 5, 6) if orders is None else tuple(int(k) for k in orders)
        if any(k < 2 or k > 6 for k in ks_all):
            raise ValueError("orders must be in [2, 6]")
        self.orders_requested = orders is not None
        self.ks = ks_all
        M, L, c = int(ds.M), int(ds.L), int(ds.c)
        self.M, self.L, self.c = M, L, c
        summ = dataset_summary(ds)
        self.summary = summ

        # structure_report treatment (spec §17.2)
        strata = self._structure_input(structure, strata)
        self.cc = getattr(ds, "presence", None) is not None
        self.ss = None
        self.strata_desc = None
        self.S = None
        if strata is not None:
            from .calibrate import _resolve_sample_strata
            self.ss = _resolve_sample_strata(ds, strata, min_stratum_size, n_threads)
            self.strata_desc = self.ss.describe()
            self.S = int(self.ss.n_counted)
            if self.S == 0:
                raise ValueError("strata: no stratum reaches min_stratum_size")
        self.local_null = None
        self.ln_edges = None
        if local_null not in (None, False):
            from .calibrate import StrataSpec
            self.local_null = StrataSpec.coerce(local_null)
            self.ln_edges = len(tuple(self.local_null.span_edges))
        self.calibration = calibration
        self.n_calibration = int(n_calibration)
        self.hist = calibration == "histogram" or self.local_null is not None

        if split_gap not in ("auto", "pooled"):
            raise ValueError("split_gap must be 'auto' or 'pooled'")
        ld = ld_decay(ds, seed=seed)
        self.decay_pooled = int(ld["decay_length"])
        self.decay_within = None
        self.ld_within = None
        if self.ss is not None:
            # M8b: with sample strata the far-split gap comes from the LD decay within
            # strata (pooled LD includes the between-stratum frequency differences the
            # stratified statistic removes)
            from .tuner import ld_decay_within_strata
            lw = ld_decay_within_strata(ds, self.ss, seed=seed)
            self.decay_within = int(lw["decay_length"])
            self.ld_within = dict(decay_length=self.decay_within, reached=lw["reached"],
                                  rule=lw["rule"], per_stratum=lw["per_stratum"],
                                  max_stratum_decay=lw["max_stratum_decay"])
        self.split_gap = split_gap
        use_within = self.decay_within is not None and split_gap == "auto"
        #: the decay length behind the split gap_min (pooled without strata)
        self.decay = self.decay_within if use_within else self.decay_pooled
        summ["linkage_decay_length"] = self.decay
        summ["linkage_decay_length_pooled"] = self.decay_pooled
        if self.decay_within is not None:
            summ["linkage_decay_length_within_strata"] = self.decay_within
            summ["linkage_decay_within_strata"] = self.ld_within
            self.notes.append(
                f"split gap: LD decay {self.decay_within} loci within strata (size-weighted)"
                f" vs {self.decay_pooled} pooled; far-split gap_min = "
                f"{(self.decay if use_within else self.decay_pooled) + 1}"
                + ("" if use_within else " (split_gap='pooled')"))

        # devices
        self.device = device
        self.cuda_ok = device != "cpu" and bool(scan_cuda.cuda_usable())
        from .scan import _cpu_only_reason
        self.gpu_block = _cpu_only_reason(
            complete_case=self.cc, sample_strata_counted=self.S, histogram=self.hist,
            local_null_span_edges=self.ln_edges)
        if device == "cuda" and not self.cuda_ok:
            raise RuntimeError("device='cuda' but CUDA is not usable")
        if device == "cuda" and self.gpu_block is not None:
            raise NotImplementedError(f"device='cuda': {self.gpu_block}")

        # configurations per key
        if split_shapes is not None:
            split_shapes = [tuple(int(b) for b in s) for s in split_shapes]
        from .topology import Topology
        builders = {"window": Topology.window, "split": Topology.split,
                    "dilated": Topology.dilated}
        self.families = tuple(families)
        #: M8d: window / dilated topologies of the grid built on first use
        self.lazy_topologies = _LAZY_TOPOLOGIES
        self.ladders: dict = {}
        for family, k, params, reach in _candidate_configs(
                L, ks_all, self.decay, set(families), split_shapes,
                dilated_decay=self.decay_pooled):
            offs = _offset_set(family, params)
            try:
                if offs is not None and self.lazy_topologies:
                    # M8d: counted in closed form, built on first use (building every
                    # window and dilated table of the grid took 1-1.8 s per planner)
                    C, rs = _offset_set_counts(offs, k, L, c)
                    topo = (lambda f=builders[family], p=dict(params): f(**p))
                else:
                    topo = builders[family](**params)
                    C = topo.count(L, c)
                    rs = topo.rank_space_size(L, c)
            except (ValueError, OverflowError):
                continue
            if C == 0:
                continue
            blocks = tuple(params.get("blocks", ()))
            cfg = _Config(family, k, blocks, dict(params), int(reach), int(C), int(rs), topo)
            self.ladders.setdefault(cfg.key, []).append(cfg)
        # keys that exist on the grid in principle, for the non-coverage list
        self.all_keys = []
        from .tuner import _SPLIT_SHAPES
        for k in ks_all:
            for fam in families:
                if fam == "split":
                    shapes = (_SPLIT_SHAPES.get(k, []) if split_shapes is None
                              else [s for s in split_shapes if sum(s) == k])
                    self.all_keys += [(k, "split", tuple(s)) for s in shapes]
                else:
                    self.all_keys.append((k, fam, ()))
        self.unsupported = {}
        for key in self.all_keys:
            if key not in self.ladders:
                k, fam, blocks = key
                if fam == "dilated" and k < 3:
                    why = "the dilated family needs k >= 3"
                else:
                    why = (f"no configuration of the grid fits L={L} (LD decay "
                           f"{self.decay}{' within strata' if use_within else ''})")
                self.unsupported[key] = why
        # cost of the run-time calibration sample (per candidate)
        self._bench: dict = {}
        self._power: dict = {}
        self._fp = _ds_fingerprint(ds)
        self._cal_rate = None
        self._gpu_k: dict = {}
        #: M8c: (topology, engine s, annotation s, hits) of each benchmark scan _time ran
        self._time_parts: dict = {}
        self._prune_obs = None   # M18: (n_evaluated, pruned share) of the largest CPU bench
        self._scan_parts = None
        self._last_res = None
        self._topos: dict = {}
        #: M8d: long engine-only benchmark runs are not repeated (False: always best of two)
        self.single_long_runs = True
        #: M8d: dear annotations projected from _ANNOT_SAMPLE_SMALL hits (False: M8c rule)
        self.small_annotation_sample = True
        #: M8d: GPU window ladder points predicted above _GPU_LADDER_CAP x the target are
        #: not taken (False: 20x, as before)
        self.gpu_ladder_cap = True
        #: M8d: the GPU window ladder annotates the hits of its first point and of the two
        #: points the fit uses, not of every point (False: every point, as before)
        self.gpu_deferred_annotation = True
        #: M8d: the long-window benchmark of an order stops at the first measured length
        #: priced above this many seconds (the largest budget planned for; None: no bound)
        self.budget_hint = None
        #: M8d: bound the long-window benchmark by budget_hint (False: always the whole grid)
        self.budget_bounded = True
        #: M8d: a CostModel to reuse (checked against the fingerprint at allocate)
        self._reuse = _as_cost_model(cost_model)
        self._reuse_checked = False
        #: M8d: seconds spent measuring cost-model entries (the benchmark)
        self.bench_spent = 0.0
        self._cost_depth = 0
        self._draw_rates: dict = {}
        # small batches: a few threads are much faster than spinning up all of them
        self.nt_sample = 4 if n_threads is None else int(n_threads)
        self.setup_seconds = time.perf_counter() - t0

    # -- structure ----------------------------------------------------------
    def _structure_input(self, structure, strata):
        if structure is None:
            if isinstance(strata, dict):
                raise ValueError("strata as a dict of named labelings needs structure= to "
                                 "choose one (or pass one labeling)")
            return strata
        treat = list(getattr(structure, "treatments", None) or structure.get("treatments", []))
        if "dedup" in treat:
            msg = ("structure_report recommends de-duplication / one sample per family: "
                   "collapse the samples and rebuild the dataset before planning (the plan "
                   "cannot do it)")
            self.notes.append(msg)
            warnings.warn(msg, PlanWarning, stacklevel=4)
        if "strata" in treat:
            if strata is None:
                msg = ("structure_report recommends sample strata but none were passed: "
                       "the plan's costs and power are for unstratified scans")
                self.notes.append(msg)
                warnings.warn(msg, PlanWarning, stacklevel=4)
            elif isinstance(strata, dict):
                rows = getattr(structure, "rows", None) or structure.get("rows", [])
                params = getattr(structure, "params", None) or structure.get("params", {})
                tol = float(params.get("tol", 1.15))
                best = None
                for name in strata:
                    rr = [r for r in rows if r.get("labeling") == name]
                    if not rr:
                        continue
                    lv = [r.get("lambda_q95") or float("inf") for r in rr]
                    S = rr[0].get("n_counted_strata", 1)
                    score = (0 if max(lv) <= tol else 1, S if max(lv) <= tol else max(lv))
                    if best is None or score < best[0]:
                        best = (score, name)
                if best is None:
                    raise ValueError("strata dict: no labeling matches the structure report")
                self.notes.append(f"strata: labeling {best[1]!r} chosen from the structure "
                                  "report")
                strata = strata[best[1]]
        elif isinstance(strata, dict):
            raise ValueError("strata as a dict of labelings needs structure= to choose one")
        if "twins" in treat:
            self.notes.append("structure_report also recommends twins / local rescaling: "
                              "plan-level p-values are unadjusted; check the λ's per scan")
        return strata

    # -- cost model -----------------------------------------------------------
    def _mode_key(self) -> tuple:
        return (self.hist, self.S, self.cc, self.local_null is not None)

    def _gpu_possible(self) -> bool:
        return self.cuda_ok and self.gpu_block is None

    def _gpu_wanted(self, k: int) -> bool:
        """device="auto": benchmark / consider the GPU at order k only when the order's
        largest affordable-looking configuration is near the GPU size rule and would take
        at least 50 ms on the CPU (below that the GPU's fixed cost cannot pay)."""
        if not self._gpu_possible():
            return False
        if k not in self._gpu_k:
            from .scan import _auto_threshold
            cfgs = [c for key, lad in self.ladders.items() if key[0] == k for c in lad]
            bigc = max(cfgs, key=lambda c: c.candidates, default=None)
            big = 0 if bigc is None else bigc.candidates
            ok = big >= 0.25 * _auto_threshold(k, self.hist, self.S)
            if ok:
                cm = self.cost("cpu", bigc.key)
                ok = self._seconds(cm, bigc) >= 0.05
            self._gpu_k[k] = bool(ok)
        return self._gpu_k[k]

    def _bench_min_score(self) -> float:
        from .scan import min_score_for_bonferroni
        return min_score_for_bonferroni(
            min(0.0, math.log10(self.alpha * self.retain_factor * 4.0) - 9.0), 1)

    def _run_bench_scan(self, topo, device, top_k: int = DEFAULT_TOP_K,
                        annotate: bool = True, with_hits: bool = False):
        """One benchmark scan: seconds (and retained hits). M8c: the engine and the hit
        annotation are timed separately (the scan, then :func:`hgsse.hits.annotate` on its
        hits: the same work as ``scan(annotate=True)``); the parts (engine seconds,
        annotation seconds, hits) are left in ``self._scan_parts`` for the callers that
        reuse them."""
        from .hits import annotate as _annotate
        from .scan import scan as _scan
        t0 = time.perf_counter()
        res = _scan(self.ds, topo, device=device, min_score=self._bench_min_score(),
                    top_k=int(top_k), histogram=self.hist, n_threads=self.n_threads,
                    annotate=False,
                    **({"strata": self.ss} if self.ss is not None else {}),
                    **({"local_null": self.local_null} if self.local_null is not None
                       else {}))
        if device == "cuda":
            from . import tuner as _tuner
            _tuner._GPU_WARM = time.monotonic()
        te = time.perf_counter() - t0
        if device == "cpu" and res.n_evaluated > 0:  # M18: the benchmark's pruned share
            n_e = int(res.n_evaluated)
            if self._prune_obs is None or n_e >= self._prune_obs[0]:
                self._prune_obs = (n_e, float(res.extra.get("n_pruned", 0)) / n_e)
        ta = 0.0
        if annotate:
            ta = self._time_annotation(res)
        self._scan_parts = (te, ta, len(res.hits))
        # M8d: the result of an engine-only run, for _time to annotate without a re-run
        self._last_res = None if annotate else res
        return (te + ta, len(res.hits)) if with_hits else te + ta

    def _time_annotation(self, res) -> float:
        """Seconds of :func:`hgsse.hits.annotate` (exact p) on the scan's hits; projected
        from an evenly spaced sample of ``_ANNOT_SAMPLE`` of them when there are many and
        the projection reaches ``_ANNOT_PROJECT_MIN`` seconds (M8c)."""
        import dataclasses

        from .hits import annotate as _annotate
        from .scan import HitArrays

        def run(r):
            t1 = time.perf_counter()
            _annotate(r, self.ds, exact=True, local_null=r.local_null,
                      n_threads=self.n_threads)
            return time.perf_counter() - t1

        H = len(res.hits)

        def projected(n):
            idx = np.unique(((np.arange(n) + 0.5) * H / n).astype(np.int64))
            h = res.hits
            sub = dataclasses.replace(res, hits=HitArrays(
                np.asarray(h.rank)[idx], np.asarray(h.loci)[idx],
                np.asarray(h.columns)[idx], np.asarray(h.score)[idx]))
            return run(sub) * H / idx.size

        if self.small_annotation_sample and H > 2 * _ANNOT_SAMPLE_SMALL:
            # M8d: a dear annotation (exact p with sample strata, k = 2: 3-6 s for 10,000
            # hits on the founders) is projected from fewer hits
            proj = projected(_ANNOT_SAMPLE_SMALL)
            if proj >= _ANNOT_SMALL_MIN:
                return float(proj)
        if H > 2 * _ANNOT_SAMPLE:
            proj = projected(_ANNOT_SAMPLE)
            if proj >= _ANNOT_PROJECT_MIN:
                return float(proj)
        return float(run(res))

    def _scan_split(self, run) -> tuple:
        """Run ``run()`` (a :meth:`_run_bench_scan` call): (its result, the (engine
        seconds, annotation seconds, hits) it recorded or None when the timing hook does
        not record them, e.g. a replaced ``_run_bench_scan``)."""
        self._scan_parts = None
        out = run()
        parts, self._scan_parts = self._scan_parts, None
        return out, parts

    def _time_engine(self, topo, device, top_k: int = DEFAULT_TOP_K) -> tuple:
        """(best-of-two seconds without the hit annotation, retained hits)."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = self._run_bench_scan(topo, device, top_k, annotate=False, with_hits=True)
            b = self._run_bench_scan(topo, device, top_k, annotate=False, with_hits=True)
        return min(a[0], b[0]), a[1]

    def cost(self, device: str, key: tuple) -> dict:
        """{"overhead": s, "rate": evals/s, "source": ...} for ``device`` and a key
        (k, family, blocks) in the plan's mode. Per (device, k) a window benchmark of
        growing size gives the fixed cost and the rate (affine fit); every other family /
        shape gets its own rate from one scan of its own kind sized to about the target
        time (the GPU rate of a 3+1 split is half that of a 1+3 split of the same size)."""
        k = int(key[0])
        bkey = (device, k, key[1], tuple(key[2]))
        if bkey in self._bench and self._covers(self._bench[bkey]):
            return self._bench[bkey]
        tb = time.perf_counter()
        self._cost_depth += 1
        try:
            out = self._cost_entry(device, key, k, bkey)
        finally:
            self._cost_depth -= 1
        self._bench[bkey] = out
        if self._cost_depth == 0:          # nested calls (a shape's window rate) count once
            self.bench_spent += time.perf_counter() - tb
        return out

    def _cost_entry(self, device, key, k, bkey) -> dict:
        if not self.benchmark:
            out = self._seed_cost(device, k)
        elif self._reuse is not None and bkey in self._reuse.entries \
                and self._covers(self._reuse.entries[bkey]):
            out = self._reuse.entries[bkey]          # M8d: a reused cost model
        else:
            ck = (self._fp, bkey, self._mode_key(), self.n_threads, self.decay,
                  self.bench_seconds, self.gpu_bench_floor, self.long_windows,
                  None if self.ss is None else hash(self.ss.codes.tobytes()))
            if ck in _BENCH_CACHE and self._covers(_BENCH_CACHE[ck]):
                out = _BENCH_CACHE[ck]
            else:
                self._prune_obs = None
                if key[1] == "window":
                    out = self._measure_window(device, k)
                    if device == "cpu" and self.long_windows:
                        out = self._measure_long_windows(device, k, out)
                else:
                    out = self._measure_key(device, bkey)
                if device == "cpu" and self._prune_obs is not None:
                    # M18: share of the largest benchmark scan's candidates the engine
                    # pruned; _seconds rescales the per-candidate cost of a configuration
                    # by its own estimated alive share (power sample) over this one
                    out = dict(out, prune_share=float(self._prune_obs[1]))
                _BENCH_CACHE[ck] = out
        return out

    def _ladder_cap(self, device) -> float:
        """The window ladder takes no point predicted to exceed this many target times
        (M8d: 10 on the GPU, whose target is 3x the CPU one; 20 before M8d and on the CPU).
        With sample strata the GPU's time per candidate settles only beyond about 1 s, and
        the rule let the k = 3 ladder of the 1000 Genomes founders take a 3-3.4-s point
        (W = 1,000) in some runs and stop at W = 500 in others; the slope of the two is the
        same within 4 %."""
        return _GPU_LADDER_CAP if (device == "cuda" and self.gpu_ladder_cap) else 20.0

    def _budget_seconds_hint(self):
        """The largest budget the planner has been asked to plan for (None: not known,
        e.g. a cost model requested directly): bounds the long-window benchmark (M8d)."""
        return self.budget_hint

    def _window_topo(self, k: int, W: int):
        """``Topology.window(k, W)``, built once per planner (M8d: the ladder's own
        configuration when it is on the grid; the benchmark used to rebuild it)."""
        key = (int(k), int(W))
        t = self._topos.get(key)
        if t is None:
            from .topology import Topology
            cfg = next((c for c in self.ladders.get((int(k), "window", ()), [])
                        if c.params["W"] == W and c.params.get("g_max") is None), None)
            t = cfg.topo if cfg is not None else Topology.window(int(k), int(W))
            self._topos[key] = t
        return t

    def _window_prefixes(self, k: int, W: int) -> int:
        """:func:`prefix_count` of ``window(k, W)`` (closed form, M8d)."""
        return _offset_set_prefix_count(list(range(1, int(W) + 1)), int(k), self.L, self.c)

    def fingerprint(self) -> dict:
        """What the measured cost model depends on (M8d, :class:`CostModel`)."""
        w = np.asarray(self.ds.words)
        step = max(1, w.shape[0] // 64)
        return dict(M=self.M, L=self.L, c=self.c, data=_digest(w[::step]),
                    complete_case=bool(self.cc),
                    strata=None if self.ss is None else _digest(self.ss.codes),
                    strata_desc=None if self.strata_desc is None else str(self.strata_desc),
                    histogram=bool(self.hist),
                    local_null=None if self.local_null is None else json.dumps(
                        self.local_null.to_dict(), sort_keys=True, default=_json_default),
                    n_threads=self.n_threads, split_decay=int(self.decay),
                    bench_seconds=float(self.bench_seconds),
                    gpu_bench_floor=self.gpu_bench_floor, long_windows=bool(self.long_windows))

    def cost_model_object(self) -> CostModel:
        """The entries measured (or reused) so far, as a :class:`CostModel`."""
        ent = dict(self._reuse.entries) if self._reuse is not None else {}
        ent.update(self._bench)
        return CostModel(fingerprint=self.fingerprint(), entries=ent,
                         budget_seconds=self.budget_hint, cal_rate=self._cal_rate,
                         draw_seconds=dict(self._draw_rates),
                         bench_seconds_spent=float(self.bench_spent + (
                             self._reuse.bench_seconds_spent if self._reuse is not None
                             else 0.0)))

    def _check_reuse(self) -> None:
        if self._reuse is None or self._reuse_checked:
            return
        self._reuse_checked = True
        if not self.benchmark:
            self.notes.append("cost_model ignored: benchmark=False prices from SEED_RATES")
            self._reuse = None
            return
        ok, why = self._reuse.matches(self.fingerprint())
        if ok:
            if self._reuse.cal_rate is not None and self._cal_rate is None:
                self._cal_rate = float(self._reuse.cal_rate)
            self.notes.append(f"cost model reused ({len(self._reuse)} entries, measured for "
                              f"budgets up to {self._reuse.budget_seconds} s): no benchmark "
                              "for those keys")
        else:
            msg = (f"cost_model not used ({why}): the cost model was measured on other data "
                   "or settings; benchmarked afresh")
            self.notes.append(msg)
            warnings.warn(msg, PlanWarning, stacklevel=4)
            self._reuse = None

    def _covers(self, cm: dict) -> bool:
        """True unless ``cm``'s long-window benchmark stopped below the budget now
        planned for (M8d): then it is measured again, further."""
        tr = cm.get("truncated")
        if tr is None:
            return True
        hint = self._budget_seconds_hint()
        return hint is not None and hint <= tr["budget_seconds"]

    def _seed_cost(self, device, k) -> dict:
        mode = "hist" if self.hist else "topk"
        r = SEED_RATES[(device, mode)][int(k)] * 1024.0 / max(self.M, 1)
        if self.S is not None:
            r /= _interp_log(_STRATA_SLOWDOWN[(device, mode)], float(self.S))
        if self.cc:
            r *= 0.5
        return dict(overhead=_SEED_OVERHEAD[device], rate=float(r), source="bench/RESULTS.md")

    def _target(self, device) -> float:
        if device == "cuda":
            return 3.0 * max(self.bench_seconds, self.gpu_bench_floor or 0.0)
        return self.bench_seconds

    def _time(self, topo, device, top_k: int = DEFAULT_TOP_K) -> float:
        """Seconds of a benchmark scan with the hit annotation: the engine best of two (the
        first call of a size pays one-off set-up; timing noise) plus the annotation timed
        once, on the second scan's hits (M8c; M8b ran the annotated scan twice: the same
        hits annotated twice, the dearest part with sample strata). The parts are kept in
        ``self._time_parts[id(topo)]`` for :meth:`_measure_long_windows` /
        :meth:`_measure_large_key`, which used to re-run the scan without the annotation."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._last_res = None
            e1 = self._run_bench_scan(topo, device, top_k, annotate=False)
            res1, self._last_res = self._last_res, None
            if res1 is not None and e1 >= self._single_run_seconds(device):
                # M8d: a long engine run is not repeated (the repeat guards against the
                # one-off set-up and timing noise of short scans; at >= 0.25 s and 2x
                # bench_seconds both are small): its own hits are annotated
                a = self._time_annotation(res1)
                self._time_parts[id(topo)] = (topo, float(e1), float(a), len(res1.hits))
                return e1 + a
            t2, parts = self._scan_split(lambda: self._run_bench_scan(topo, device, top_k))
            if parts is None:     # a replaced timing hook: best of two annotated scans
                return min(t2, self._run_bench_scan(topo, device, top_k))
        e2, a, H = parts
        e = min(e1, e2)
        self._time_parts[id(topo)] = (topo, float(e), float(a), int(H))
        return e + a

    def _hooks_replaced(self) -> bool:
        """True when a timing hook was replaced on the instance (tests with fake timing):
        the M8d deferred paths then fall back to the hooks."""
        return any(n in self.__dict__ for n in ("_time", "_time_engine", "_run_bench_scan"))

    def _time_engine_res(self, topo, device, top_k: int = DEFAULT_TOP_K) -> tuple:
        """(engine seconds, the scan result) of a benchmark point without annotation: best
        of two engine runs, or one when it is long (``_single_run_seconds``)."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._last_res = None
            e = self._run_bench_scan(topo, device, top_k, annotate=False)
            res, self._last_res = self._last_res, None
            if e < self._single_run_seconds(device):
                e = min(e, self._run_bench_scan(topo, device, top_k, annotate=False))
                self._last_res = None
        return float(e), res

    def _single_run_seconds(self, device) -> float:
        """M8d: an engine-only benchmark run at least this long is not repeated (not with a
        replaced timing hook: the M8c sequence is kept, whatever the run's length)."""
        if not self.single_long_runs or self._hooks_replaced():
            return float("inf")
        return max(_SINGLE_RUN_MIN, 2.0 * self.bench_seconds)

    def _parts_of(self, topo) -> tuple | None:
        """(engine seconds, annotation seconds, hits) that :meth:`_time` measured for
        ``topo`` (None if it did not, e.g. a replaced timing hook)."""
        p = self._time_parts.get(id(topo))
        return None if p is None or p[0] is not topo else p[1:]

    def _fit(self, pts, device, k, label) -> dict:
        seed = self._seed_cost(device, k)["rate"]
        if not pts:
            return self._seed_cost(device, k)
        (C2, t2) = pts[-1]
        if len(pts) >= 2:
            (C1, t1) = pts[-2]
            if t2 - t1 > 0.1 * t2:
                rate = (C2 - C1) / (t2 - t1)
                over = max(0.0, min(t1, t2 - C2 / rate))
                return dict(overhead=float(over), rate=float(rate), source=label,
                            points=pts)
        # slope not resolved (fixed cost dominates): the seed rate for the slope, the
        # measured point for the intercept
        rate = max(seed, C2 / max(t2, 1e-9))
        return dict(overhead=float(max(0.0, t2 - C2 / rate)), rate=float(rate),
                    source=label + " (fixed-cost dominated)", points=pts)

    def _measure_window(self, device: str, k: int) -> dict:
        """Window scans of order k on the dataset, growing until one takes the target time
        (``bench_seconds``; GPU 3x); affine fit t = a + C / r on the two largest."""
        from .topology import DEFAULT_MAX_PATTERN_ROWS as LIM
        from .topology import Topology
        if device == "cuda":
            from .tuner import _gpu_warm_up
            _gpu_warm_up(GPU_WARMUP_SECONDS)
        target = self._target(device)
        min_C = self._seed_cost(device, k)["rate"] * target / 30.0
        Ws = [W for W in _W_BENCH if k - 1 <= W <= self.L - 1 and math.comb(W, k - 1) <= LIM]
        pts = []
        last = None
        W_last = None
        deferred = (device == "cuda" and self.gpu_deferred_annotation
                    and not self._hooks_replaced())
        h_ref = None
        kept: list = []          # deferred: (topology, engine s, scan result) per point
        done: set = set()        # deferred: points whose annotation was measured
        for i, W in enumerate(Ws):
            # candidates of window(k, W) without building it: L·C(W, k-1) minus the tail
            approx = self.L * self.c ** k * math.comb(W, k - 1)
            if approx < min_C and i < len(Ws) - 1:
                continue
            if pts:
                C0, t0 = pts[-1]
                if approx < 2.5 * C0:
                    continue
                if t0 * approx / C0 > self._ladder_cap(device) * target:
                    break
            topo = self._window_topo(k, W)
            C = topo.count(self.L, self.c)
            if C == 0:
                continue
            if deferred:
                # M8d (GPU): the engine time now, the annotation of the retained hits
                # measured at the first point and at the two points the fit uses (after
                # the ladder stops); between them it is priced at the last measured
                # seconds per hit, for the stop rule only
                e, res = self._time_engine_res(topo, device)
                H = len(res.hits)
                if h_ref is None:
                    a = self._time_annotation(res)
                    h_ref = a / max(H, 1)
                    done.add(len(pts))
                else:
                    a = h_ref * H
                kept.append((topo, e, res))
                pts.append((C, e + a))
            else:
                pts.append((C, self._time(topo, device)))
                last = self._parts_of(topo)
            W_last = W
            # stop at the target time, but not while the fixed cost still dominates (the
            # largest point must take at least twice the smallest) and not while the time
            # per candidate is still falling (> 20 % between the last two segments): the
            # affine fit extrapolates the last slope, and on real data the per-candidate
            # cost of small windows is several times that of large ones (GPU occupancy,
            # CPU top-K pruning, sample strata; validation/allocator.py). M8b: on the GPU
            # one point is not enough even when it reaches the target: with sample strata
            # the fixed cost (annotation of the retained hits) can reach it alone, and the
            # fit then fell back to the seed rate, 2x over for long windows (quick
            # founders, k = 3)
            if pts[-1][1] >= target and ((len(pts) == 1 and device != "cuda") or (
                    pts[-1][1] >= 2.0 * pts[0][1] and _slope_settled(pts))):
                break
        if deferred and pts:
            for j in range(max(0, len(pts) - 2), len(pts)):
                topo_j, e_j, res_j = kept[j]
                a_j = (pts[j][1] - e_j) if j in done else self._time_annotation(res_j)
                pts[j] = (pts[j][0], e_j + a_j)
                last = (float(e_j), float(a_j), len(res_j.hits))
                self._time_parts[id(topo_j)] = (topo_j,) + last
            kept.clear()
        out = self._fit(pts, device, k, "measured")
        if pts and last is not None:
            out["parts_last"] = last       # (engine s, annotation s, hits) of the last point
        if pts:
            out["W_last"] = int(W_last)    # M8d: the last point's window length
        return out

    def _measure_long_windows(self, device: str, k: int, cm: dict) -> dict:
        """Per-candidate cost of the plan's long windows (CPU), beyond the full-data ladder.

        The CPU time per candidate keeps falling with the window length: in a long window
        most candidates are far apart, their g2 bound falls below the retention score and
        below the running top-K cut, so they are skipped after the cheap bound (the share
        scored in full falls roughly like the share of near candidates, i.e. like the
        prefixes per candidate x = P / C), and the per-prefix work is amortised over longer
        groups. An affine fit on short windows therefore overestimates long ones 2.5-4x.

        For window lengths between the ladder's last point and the longest window of the
        order's ladder (at most ``_LONG_MAX_POINTS`` lengths, ratio <= ``_LONG_W_RATIO``)
        the window is *thinned* (:func:`_thin_window`: evenly spaced prefix groups, then
        every s-th completion) and run with ``top_k`` scaled by the thinned fraction, which
        keeps the top-K cut at the same quantile of the score distribution as in the full
        scan. Two thinned sizes (about a third of and the full target time) give the
        marginal cost per candidate m by difference (fixed costs cancel). The result keeps
        ``overhead`` / ``rate`` (the ladder fit, used up to the ladder's last window) and adds
        ``curve``: [(W, x = P / C, m)] from the ladder's last segment to the longest window;
        :meth:`_seconds` interpolates m in log x - log m (flat beyond the measured range)."""
        from .topology import Topology
        pts = cm.get("points") or []
        lad = self.ladders.get((k, "window", ()), [])
        if not pts or not lad or not np.isfinite(cm.get("rate", np.nan)) or cm["rate"] <= 0:
            return cm
        C_b = pts[-1][0]
        W_b = cm.get("W_last")
        if W_b is None:
            W_b = next((W for W in _W_BENCH if k - 1 <= W <= self.L - 1
                        and Topology.window(k, W).count(self.L, self.c) == C_b), None)
        if W_b is None:
            return cm
        W_max = max(cfg.params["W"] for cfg in lad)
        if W_max <= W_b:
            return dict(cm, curve=[], W_ladder=int(W_b))
        Ws_lad = sorted({cfg.params["W"] for cfg in lad if cfg.params["W"] > W_b})
        n = min(_LONG_MAX_POINTS, max(1, math.ceil(math.log(W_max / W_b)
                                                   / math.log(_LONG_W_RATIO))))
        want = [W_max * (W_b / W_max) ** (j / n) for j in range(n)]
        Ws = sorted({min(Ws_lad, key=lambda W: abs(math.log(W / w))) for w in want})
        target = self._target(device)
        m_ref = 1.0 / cm["rate"]

        def x_of(W, C):
            return self._window_prefixes(k, W) / max(C, 1)

        # the ladder's last window without the hit annotation: the engine's cost per
        # candidate there, and the annotation cost per retained hit (exact p; with sample
        # strata 0.3-0.6 ms per hit at k = 2), which a scan pays for at most top_k hits
        topo_b = self._window_topo(k, W_b)
        if cm.get("parts_last") is not None:
            # M8c: the ladder's last scan was timed in parts (engine, annotation): no re-run
            e_b, _, H_b = cm["parts_last"]
            spent = 0.0
        else:
            e_b, H_b = self._time_engine(topo_b, device)
            spent = 2 * e_b
        curve = [dict(W=int(W_b), x=float(x_of(W_b, C_b)), m=float(e_b / C_b),
                      h=float(max(0.0, pts[-1][1] - e_b) / max(H_b, 1)),
                      hits=float(max(H_b, 1)), source="ladder (engine)")]
        truncated = None
        for W in Ws:
            full = self._window_topo(k, W)
            C_full = full.count(self.L, self.c)
            thin = _thin_window(full, min(1.0, target / max(C_full * m_ref, 1e-12)))
            if thin is None:
                continue
            C = thin.count(self.L, self.c)
            if C <= 0 or C * m_ref > 10.0 * target:  # the thinning floor: too dear
                continue
            frac = C / C_full
            tk = max(1, int(round(DEFAULT_TOP_K * frac)))
            # annotation cost per hit and retained hits from a scan keeping at least 300
            # hits (top_k ka). M8c: when the thinned scan keeps fewer hits than its top_k
            # (the cut does not bind) a scan at ka keeps the same hits, so the second of the
            # two engine runs at tk is annotated (timed in parts) instead of a third scan
            ka = max(tk, 300)
            ann = None
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                e1, H1 = self._run_bench_scan(thin, device, tk, annotate=False,
                                              with_hits=True)
                if ka == tk or H1 < tk:
                    (t2, H2), parts = self._scan_split(
                        lambda: self._run_bench_scan(thin, device, tk, with_hits=True))
                    if parts is not None:
                        ann = (parts[1], parts[2])
                        t2 = parts[0]
                else:
                    t2, _ = self._run_bench_scan(thin, device, tk, annotate=False,
                                                 with_hits=True)
            t = min(e1, t2)
            spent += e1 + t2 + (0.0 if ann is None else ann[0])
            m = t / C
            # a third of the size, top_k scaled likewise: the difference removes the
            # scan's fixed cost (a few ms) from the cost per candidate
            small = _thin_window(full, frac / 3.0)
            pts_w = [(int(C), float(t))]
            if small is not None:
                C1 = small.count(self.L, self.c)
                if 0 < C1 <= C / 1.5:
                    t1, _ = self._time_engine(small, device,
                                              max(1, int(round(DEFAULT_TOP_K * C1 / C_full))))
                    spent += 2 * t1
                    pts_w.insert(0, (int(C1), float(t1)))
                    if t - t1 > 0.1 * t:
                        m = (t - t1) / (C - C1)
            if ann is not None:
                te, ta, Ha = 0.0, ann[0], ann[1]
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    # M8c: one annotated scan timed in parts gives the annotation seconds
                    # per hit (M8b: a plain and an annotated scan, by difference)
                    (ta, Ha), parts = self._scan_split(
                        lambda: self._run_bench_scan(thin, device, ka, with_hits=True))
                    if parts is not None:
                        te = ta - parts[1]
                    else:
                        te = (t if ka == tk else
                              self._run_bench_scan(thin, device, ka, annotate=False,
                                                   with_hits=True)[0])
                        spent += 0.0 if ka == tk else te
                spent += ta
            curve.append(dict(W=int(W), x=float(x_of(W, C_full)), m=float(m),
                              h=float(max(0.0, ta - te) / max(Ha, 1)),
                              hits=float(max(1.0, min(DEFAULT_TOP_K, Ha / frac))),
                              source="thinned", candidates=int(C), fraction=float(frac),
                              points=pts_w, top_k=int(tk)))
            m_ref = m          # size the next (longer) window from this one
            cap = self._budget_seconds_hint() if self.budget_bounded else None
            if cap is not None and W < Ws[-1]:
                # M8d: a scan's time does not fall when its window grows (a longer window
                # does all of a shorter one's work and more), so once a measured length is
                # priced above the largest budget planned for, every longer window is
                # unaffordable too: its price (the last m, flat) stays above the budget, and
                # the longer lengths are not benchmarked
                d = curve[-1]
                if d["h"] * d["hits"] + C_full * m > cap:
                    truncated = dict(budget_seconds=float(cap), W_measured=int(W),
                                     W_skipped=[int(w) for w in Ws if w > W])
                    break
        curve.sort(key=lambda d: -d["x"])
        out = dict(cm, curve=curve, W_ladder=int(W_b), long_bench_seconds=spent)
        if truncated is not None:
            out["truncated"] = truncated
        return out

    def _seconds(self, cm: dict, cfg) -> float:
        """Estimated scan seconds of configuration ``cfg`` under cost model ``cm``: the
        affine ladder fit, and for a window longer than the ladder's last benchmark window
        (CPU) ``h · H + C · m(x)``: m (engine seconds per candidate) interpolated on the
        long-window curve, H the retained hits (the ladder's hits scaled by the candidates,
        at most top_k) and h the annotation seconds per hit."""
        f = self._prune_factor(cm, cfg)
        t = cm["overhead"] + f * cfg.candidates / cm["rate"]
        sc = cm.get("size_curve")
        if sc and cfg.candidates > sc[0]["C"]:
            lc = np.log([d["C"] for d in sc])
            lm = np.log([max(d["m"], 1e-15) for d in sc])
            m = float(np.exp(np.interp(math.log(cfg.candidates), lc, lm)))
            H = min(float(DEFAULT_TOP_K), cm["size_hits"] * cfg.candidates / sc[0]["C"])
            return float(cm["size_h"] * H + f * cfg.candidates * m)
        curve = cm.get("curve")
        if not curve or cfg.family != "window" or len(curve) < 2 \
                or cfg.params["W"] <= cm.get("W_ladder", 0):
            return float(t)
        x = getattr(cfg, "_x", None)
        if x is None:
            offs = _offset_set(cfg.family, cfg.params)
            P = (_offset_set_prefix_count(offs, cfg.k, self.L, self.c) if offs is not None
                 else prefix_count(cfg.topo, self.L, self.c))
            x = P / max(cfg.candidates, 1)
            cfg._x = x
        xs = np.log([d["x"] for d in curve][::-1])        # ascending
        lx = math.log(max(x, 1e-300))

        def at(f, log=True):
            v = np.array([d[f] for d in curve][::-1], dtype=np.float64)
            if log:
                return float(np.exp(np.interp(lx, xs, np.log(np.maximum(v, 1e-15)))))
            return float(np.interp(lx, xs, v))

        return float(at("h", False) * at("hits", False) + f * cfg.candidates * at("m"))

    def _prune_factor(self, cm: dict, cfg) -> float:
        """M18: CPU cost-per-candidate factor of ``cfg`` relative to the benchmark the cost
        model ``cm`` was measured on: (1 - f_cfg) / (1 - f_bench), each alive share floored
        at :data:`_PRUNE_ALIVE_FLOOR` (pruned candidates are not free: enumeration and bulk
        counting). f_bench is the pruned share of the largest benchmark scan
        (``cm["prune_share"]``, CPU only), f_cfg the configuration's estimated prunable share
        from its power sample. 1 when either is unknown (GPU, reused older cost models)."""
        fb = cm.get("prune_share")
        if fb is None or not self.prune_costs:
            return 1.0
        try:
            fc = float(self.power_sample(cfg).get("prune_fraction", fb))
        except Exception:          # no sample (e.g. no candidates): no correction
            return 1.0
        return (max(_PRUNE_ALIVE_FLOOR, 1.0 - fc) / max(_PRUNE_ALIVE_FLOOR, 1.0 - float(fb)))

    def _measure_key(self, device: str, bkey: tuple) -> dict:
        """The affine fit of :meth:`_measure_key_affine`, and on the CPU (M8b) the per-
        candidate cost at the key's larger configurations (:meth:`_measure_large_key`)."""
        cm = self._measure_key_affine(device, bkey)
        if device == "cpu" and self.long_windows and cm.get("_hi") is not None:
            cm = self._measure_large_key(device, bkey, cm)
        return cm

    def _measure_large_key(self, device: str, bkey: tuple, cm: dict) -> dict:
        """CPU cost per candidate of a key's configurations far larger than its benchmark
        scan. The top-K cut of a scan rises with its size (more candidates above any given
        score), so more candidates are skipped after the cheap g2 bound and the time per
        candidate falls with the scan size, as for long windows. The benchmark scan of the
        key's own shape is re-run without the hit annotation with ``top_k`` scaled by
        C_bench / C_target, which puts its top-K cut at the quantile a scan of C_target
        candidates reaches: the engine seconds per candidate m(C) at C_target = the largest
        configuration of the key's ladder and the geometric midpoint (when more than 100x
        apart). With the annotation cost per retained hit h and the retained hits H (at
        most top_k) a configuration of C candidates above the benchmark is priced
        ``h · H + C · m(C)``, m interpolated in log C (flat beyond)."""
        topo, C_hi = cm["_hi"]
        lad = self.ladders.get((bkey[1], bkey[2], bkey[3]), [])
        C_max = max((c.candidates for c in lad), default=0)
        if C_max <= 3 * C_hi:
            return cm
        targets = [C_max]
        if C_max > 100 * C_hi:
            targets.insert(0, int(math.sqrt(C_max * C_hi)))
        if cm.get("parts_hi") is not None:
            # M8c: the shape's benchmark scan was timed in parts: no engine-only re-run
            e_hi, _, H_hi = cm["parts_hi"]
            spent = 0.0
        else:
            e_hi, H_hi = self._time_engine(topo, device)
            spent = 2 * e_hi
        t_hi = cm["points"][-1][1]
        curve = [dict(C=int(C_hi), m=float(e_hi / C_hi), top_k=DEFAULT_TOP_K)]
        for C_t in targets:
            tk = max(1, int(round(DEFAULT_TOP_K * C_hi / C_t)))
            if cm.get("parts_hi") is not None and H_hi <= tk:
                # M8c: the benchmark scan kept at most tk hits, so its top-K cut never
                # bound and a re-run at top_k = tk does the same work: no re-run
                e = e_hi
            else:
                e, _ = self._time_engine(topo, device, tk)
                spent += 2 * e
            curve.append(dict(C=int(C_t), m=float(e / C_hi), top_k=tk))
        return dict(cm, size_curve=curve, size_h=float(max(0.0, t_hi - e_hi) / max(H_hi, 1)),
                    size_hits=int(H_hi), long_bench_seconds=spent)

    def _measure_key_affine(self, device: str, bkey: tuple) -> dict:
        """Two scans of the key's own family and shape, sized to about a quarter of and
        the full target time (from the window rate), each best of two; affine fit (the
        window's fixed cost when the slope is not resolved)."""
        _, k, family, blocks = bkey
        base = self.cost(device, (k, "window", ()))
        target = self._target(device)
        want = base["rate"] * target
        sizes = list(self._bench_topologies(k, family, blocks))
        if not sizes:
            return dict(base, source="window rate (no benchmark topology)")
        hi = next((x for x in sizes if x[1] >= want), sizes[-1])
        lo = None
        for x in sizes:
            if x[1] <= hi[1] / 3.0:
                lo = x
            if x[1] >= want / 4.0 and lo is not None:
                break
        pts = []
        for topo, C in ([lo] if lo is not None else []) + [hi]:
            pts.append((C, self._time(topo, device)))
        # M8c: (engine s, annotation s, hits) of the larger scan, for _measure_large_key
        ph = {} if self._parts_of(hi[0]) is None else {"parts_hi": self._parts_of(hi[0])}
        if len(pts) == 2:
            (C1, t1), (C2, t2) = pts
            if t2 - t1 > 0.1 * t2:
                rate = (C2 - C1) / (t2 - t1)
                over = max(0.0, min(t1, t2 - C2 / rate))
                return dict(overhead=float(over), rate=float(rate),
                            source="measured (shape)", points=pts, _hi=hi, **ph)
        C, t = pts[-1]
        a = base["overhead"]
        if t - a > 0.3 * t:
            return dict(overhead=a, rate=float(C / (t - a)), source="measured (shape, 1 point)",
                        points=pts, _hi=hi, **ph)
        # fixed cost dominated: keep the larger of the window rate and the point's bound,
        # but never more than the measured time (the window's fixed cost can include work
        # this shape does not do, e.g. annotating the 10,000 retained hits of a dense
        # k = 2 window, which no sparse split pays)
        return dict(overhead=float(min(t, max(a, t - C / base["rate"]))), rate=base["rate"],
                    source="window rate (shape point fixed-cost dominated)", points=pts)

    def _bench_topologies(self, k: int, family: str, blocks: tuple):
        """(topology, candidates) of growing size in the key's family and shape (lazy)."""
        from .topology import Topology
        L, c, Lm = self.L, self.c, self.L - 1

        def sized(t):
            try:
                C = t.count(L, c)
            except (ValueError, OverflowError):
                return None
            return (t, C) if C > 0 else None

        if family == "split":
            lad = self.ladders.get((k, family, blocks), [])
            ws = sorted({cfg.params["inner_w"] for cfg in lad}) or [max(blocks) - 1]
            w = min(ws, key=lambda x: abs(x - 10))
            g = lad[0].params["gap_min"] if lad else max(1, self.decay + 1)
            D = 0
            while g + D <= Lm:
                try:
                    x = sized(Topology.split(blocks, inner_w=w, gap_min=g, gap_max=g + D))
                except ValueError:
                    break
                if x:
                    yield x
                D = 1 if D == 0 else 2 * D
        elif family == "dilated":
            lad = self.ladders.get((k, family, blocks), [])
            if lad:
                p0 = min(lad, key=lambda cfg: cfg.candidates).params
                wl, st = p0["W_local"], p0["stride"]
                m = 1
                while st * m <= Lm:
                    try:
                        x = sized(Topology.dilated(k, wl, st, st * m))
                    except ValueError:
                        x = None
                    if x:
                        yield x
                    m *= 2

    def cal_seconds(self) -> float:
        if self.calibration != "sample" or self.n_calibration <= 0:
            return 0.0
        if self._cal_rate is None:
            # scoring cost of the calibration sample (the drawing cost is per topology,
            # measured by power_sample)
            n = min(self.n_calibration, 20000)
            rng = np.random.default_rng(_seed_ints((self.seed, 99)))
            valid = np.flatnonzero(np.asarray(self.ds.col_valid) != 0)
            k = min(3, max(valid.size, 1))
            cols = np.sort(rng.choice(valid, size=(n, k)), axis=1) if valid.size else None
            t0 = time.perf_counter()
            if cols is not None:
                _score_tables(self.ds, cols, self.ss, self.n_threads, tables=False)
            self._cal_rate = n / max(time.perf_counter() - t0, 1e-9)
        return self.n_calibration / self._cal_rate

    def estimate(self, cfg: _Config) -> tuple:
        """(device, est scan seconds, est calibration seconds, reason)."""
        cal = self.cal_seconds()
        if cal > 0:   # drawing random candidates of this topology (rejection sampling)
            cal += self.n_calibration * self._draw_rate(cfg)
        devs = []
        if self.device in ("cpu", "auto"):
            devs.append("cpu")
        if self.device == "cuda":
            devs.append("cuda")
        elif self.device == "auto" and self._gpu_wanted(cfg.k):
            devs.append("cuda")
        best = None
        for d in devs:
            t = self._seconds(self.cost(d, cfg.key), cfg)
            if best is None or t < best[1]:
                best = (d, t)
        d, t = best
        if self.device != "auto":
            reason = "requested"
        elif len(devs) == 1:
            reason = ("cuda unavailable" if not self.cuda_ok else
                      self.gpu_block or "scan too small for GPU (not benchmarked)")
        else:
            other = [x for x in devs if x != d][0]
            reason = (f"planned: est. {t:.3g} s on {d} vs "
                      f"{self._seconds(self.cost(other, cfg.key), cfg):.3g} s on {other}")
        return d, float(t), float(cal), reason

    def _draw_rate(self, cfg) -> float:
        """Seconds per candidate of drawing ``cfg``'s random calibration candidates (from
        its power sample; M8d: from a reused cost model when it has it)."""
        nm = cfg.name
        if nm not in self._draw_rates:
            if self._reuse is not None and nm in self._reuse.draw_seconds:
                self._draw_rates[nm] = float(self._reuse.draw_seconds[nm])
            else:
                self._draw_rates[nm] = float(
                    self.power_sample(cfg)["draw_seconds_per_candidate"])
        return self._draw_rates[nm]

    # -- power -----------------------------------------------------------------
    def power_sample(self, cfg: _Config) -> dict:
        key = (cfg.family, cfg.k, cfg.name)
        if key in self._power:
            return self._power[key]
        # one implementation with the tuner's pre-flight (hgsse.tuner.testable_fraction)
        rng = np.random.default_rng(np.random.SeedSequence(
            _seed_ints((self.seed, cfg.k, zlib.crc32(cfg.name.encode())))))
        out = _sample_testable(self.ds, cfg.topo, self.ss, self.n_power, rng,
                               cfg.candidates, cfg.rank_space, self.nt_sample)
        self._power[key] = out
        return out

    def _detect(self, cfg, lp_level) -> dict:
        ps = self.power_sample(cfg)
        z = _z_from_log10_level(lp_level)
        th_m = z * math.sqrt(ps["V_med"]) if np.isfinite(ps["V_med"]) else float("inf")
        th_p = z * math.sqrt(ps["V_p90"]) if np.isfinite(ps["V_p90"]) else float("inf")
        scale = 2.0 ** cfg.k
        return dict(z=z, theta_med=th_m, theta_p10=th_p,
                    eps_med=float(math.tanh(th_m / scale)) if np.isfinite(th_m) else 1.0,
                    eps_p10=float(math.tanh(th_p / scale)) if np.isfinite(th_p) else 1.0)

    def _static_ok(self, cfg) -> tuple:
        ps = self.power_sample(cfg)
        if ps["N"] < 1:
            return False, "no testable candidate in the sample"
        if not ps["min_cell_median"] >= self.min_cell:
            return False, (f"median smallest cell {ps['min_cell_median']:.3g} < "
                           f"{self.min_cell:g} (testable fraction "
                           f"{ps['testable_fraction']:.2f})")
        return True, ""

    def _tests(self, cfg) -> float:
        """The Bonferroni count of a configuration (testable or valid candidates)."""
        ps = self.power_sample(cfg)
        return max(ps["N"] if self.count == "testable" else ps["N_eval"], 1.0)

    def _levels(self, cfgs) -> np.ndarray:
        Ns = [self._tests(c) for c in cfgs]
        ws = _alpha_weights(Ns, [c.k for c in cfgs], self.alpha_split, self.order_weights)
        return _per_test_log10(self.alpha, Ns, ws)

    def _eps(self, d) -> float:
        return d["eps_med"] if self.powered_at == "median" else d["eps_p10"]

    def _plan_powered(self, cfgs) -> tuple:
        """(all powered, first failing config, its eps)."""
        if not cfgs:
            return True, None, None
        lv = self._levels(cfgs)
        for c, l in zip(cfgs, lv):
            e = self._eps(self._detect(c, float(l)))
            if not e <= self.eps_cap:
                return False, c, e
        return True, None, None

    # -- allocation -------------------------------------------------------------
    def allocate(self, budget_seconds: float, objective="marginal") -> Plan:
        t0 = time.perf_counter()
        budget = float(budget_seconds)
        if self.budget_hint is None or budget > self.budget_hint:
            self.budget_hint = budget
        self._check_reuse()
        bench0 = self.bench_spent
        if isinstance(objective, dict):
            fixed = {int(k): float(v) for k, v in objective.items()}
            if any(v < 0 for v in fixed.values()) or sum(fixed.values()) <= 0:
                raise ValueError("objective dict: non-negative fractions with a positive sum")
            tot = sum(fixed.values())
            fixed = {k: v / tot for k, v in fixed.items()}
        elif objective in ("marginal", "equal_time"):
            fixed = None
        else:
            raise ValueError("objective must be 'marginal', 'equal_time' or a dict "
                             "{k: fraction}")
        est: dict = {}

        def E(cfg):
            if id(cfg) not in est:
                est[id(cfg)] = self.estimate(cfg)
            d, ts, tc, why = est[id(cfg)]
            return ts + tc

        keys = sorted(self.ladders)
        # ladders by candidate count (the estimated time is increasing in it on either
        # device), so power is checked before any order is benchmarked
        ladders = {key: sorted(self.ladders[key], key=lambda c: (c.candidates, c.name))
                   for key in keys}
        # cheapest statically powered config per key, powered alone
        first: dict = {}
        why_not: dict = {}
        for key in keys:
            reason = None
            for cfg in ladders[key]:
                ok, why = self._static_ok(cfg)
                if not ok:
                    reason = ("not powered", why, cfg)
                    continue
                pw_ok, _, e = self._plan_powered([cfg])
                if not pw_ok:
                    reason = ("not powered", f"detectable ε {e:.3g} > cap {self.eps_cap:g} "
                              f"even alone", cfg)
                    continue
                first[key] = cfg
                break
            if key not in first:
                why_not[key] = reason
        # a GPU warm-up (clocks ramp up from idle) is priced once if the GPU may be used
        gpu_may = self.device == "cuda" or (self.device == "auto" and any(
            self._gpu_wanted(key[0]) for key in first))
        warm = GPU_WARMUP_SECONDS if gpu_may else 0.0
        budget_all = budget
        budget = max(budget - warm, 0.0)
        # affordable part of each ladder (alone), now with the cost model
        for key in first:      # (keys without a powered configuration are not priced)
            lad = [c for c in ladders[key] if E(c) <= budget]
            ladders[key] = sorted(lad or ladders[key][:1], key=lambda c: (E(c), c.candidates))
        covered_orders = sorted({key[0] for key in first})
        if fixed is not None:
            caps = {k: budget * fixed.get(k, 0.0) for k in covered_orders}
        elif objective == "equal_time" and covered_orders:
            caps = {k: budget / len(covered_orders) for k in covered_orders}
        else:
            caps = None
        chosen: dict = {}
        stage: dict = {}
        spent = 0.0
        spent_k = {k: 0.0 for k in self.ks}
        order = sorted(first, key=lambda key: (E(first[key]), key))
        jointly = "not powered at the joint threshold"

        def try_add(key) -> bool:
            """Secure ``key``: its cheapest powered configuration, or (when that one leaves a
            chosen scan unpowered at the joint threshold) the next affordable one of its
            ladder that does not: detectable ε is not monotone in reach (short windows hold
            the most skewed LD tables)."""
            nonlocal spent
            cfg0 = first[key]
            t0_ = E(cfg0)
            cap_ok = caps is None or spent_k[key[0]] + t0_ <= caps.get(key[0], 0.0) + 1e-12
            if spent + t0_ > budget or not cap_ok:
                why_not[key] = ("not affordable",
                                f"cheapest powered configuration {cfg0.name} needs "
                                f"{t0_:.3g} s; {max(budget - spent, 0):.3g} s left"
                                + ("" if caps is None else
                                   f" (order share {caps.get(key[0], 0.0):.3g} s)"), cfg0)
                return False
            fail = None
            for cfg in [cfg0] + [c for c in ladders[key] if c is not cfg0 and E(c) >= t0_]:
                t = E(cfg)
                if spent + t > budget + 1e-12 or (
                        caps is not None
                        and spent_k[key[0]] + t > caps.get(key[0], 0.0) + 1e-12):
                    continue
                if cfg is not cfg0 and not self._static_ok(cfg)[0]:
                    continue
                ok, bad, e = self._plan_powered(list(chosen.values()) + [cfg])
                if not ok:
                    if fail is None:
                        fail = (bad, e)
                    continue
                chosen[key] = cfg
                stage[key] = "secured"
                spent += t
                spent_k[key[0]] += t
                why_not.pop(key, None)
                return True
            bad, e = fail
            why_not[key] = (jointly, f"adding {cfg0.name} leaves {bad.name} at ε {e:.3g} > cap "
                            f"{self.eps_cap:g}", cfg0)
            return False

        for key in order:
            try_add(key)
        # spend the rest by marginal gain in ln(testable) per second
        rejected = set()

        def extend():
            nonlocal spent
            while True:
                opts = []
                for key, cur in chosen.items():
                    n_cur = max(self.power_sample(cur)["N"], 1.0)
                    t_cur = E(cur)
                    w = self.order_weights.get(key[0], 1.0)
                    for cfg in ladders[key]:
                        if cfg.candidates <= cur.candidates or (key, id(cfg)) in rejected:
                            continue
                        dt = E(cfg) - t_cur
                        if spent + dt > budget + 1e-12:
                            continue
                        if caps is not None and \
                                spent_k[key[0]] + dt > caps.get(key[0], 0.0) + 1e-12:
                            continue
                        if not self._static_ok(cfg)[0]:
                            continue
                        dn = math.log(max(self.power_sample(cfg)["N"], 1.0)) - math.log(n_cur)
                        if dn <= 0:
                            continue
                        gain = w * dn / dt if dt > 0 else float("inf")
                        opts.append((gain, key, cfg, dt))
                if not opts:
                    return
                opts.sort(key=lambda o: (-o[0], o[1], o[2].candidates))
                applied = False
                for gain, key, cfg, dt in opts:
                    trial = [cfg if kk == key else cc for kk, cc in chosen.items()]
                    if self._plan_powered(trial)[0]:
                        chosen[key] = cfg
                        stage[key] = "extended"
                        spent += dt
                        spent_k[key[0]] += dt
                        applied = True
                        break
                    rejected.add((key, id(cfg)))
                if not applied:
                    return

        # extending can make a key rejected at the joint threshold affordable in power (the
        # scan it would have left unpowered moved to a better-powered configuration): retry
        # those keys after each extension until nothing changes
        while True:
            extend()
            retry = [key for key in order if key not in chosen
                     and why_not.get(key, ("",))[0] == jointly]
            if not any([try_add(key) for key in retry]):
                break
        # build the plan
        # run order: GPU scans first (one warm-up, kept warm), then CPU; cheapest first
        cfgs = sorted(chosen.values(),
                      key=lambda c: (est[id(c)][0] != "cuda", E(c), c.key))
        first_gpu = next((id(c) for c in cfgs if est[id(c)][0] == "cuda"), None)
        lv = self._levels(cfgs)
        Ns = [self._tests(c) for c in cfgs]
        ws = _alpha_weights(Ns, [c.k for c in cfgs], self.alpha_split, self.order_weights)
        scans = []
        cum = 0.0
        maf = np.minimum(self.ds.col_freq, 1.0 - self.ds.col_freq)[self.ds.col_valid != 0]
        for cfg, l, w in zip(cfgs, lv, ws):
            d, ts, tc, why = est[id(cfg)]
            det = self._detect(cfg, float(l))
            ps = self.power_sample(cfg)
            params = dict(cfg.params)
            if "blocks" in params:
                params["blocks"] = list(params["blocks"])
            prof = Profile(
                name=cfg.name, family=cfg.family, k=cfg.k, params=params, metric="g2",
                histogram=self.hist, reduction=self.ds.reduction, candidates=cfg.candidates,
                rank_space=cfg.rank_space, span_reach=cfg.reach, z_threshold=det["z"],
                eps_detectable=det["eps_med"],
                maf_median=float(np.median(maf)) if maf.size else float("nan"),
                maf_p10=float(np.percentile(maf, 10)) if maf.size else float("nan"),
                min_cell_median=ps["min_cell_median"], min_cell_p10=ps["min_cell_p10"],
                underpowered=False, underpowered_p10=bool(det["eps_p10"] > self.eps_cap),
                est_seconds=ts + tc, alpha=self.alpha, L=self.L, c=self.c, M=self.M,
                device=d, device_reason=why)
            tw = warm if id(cfg) == first_gpu else 0.0
            cum += ts + tc + tw     # the GPU warm-up before the first GPU scan
            scans.append(PlanScan(
                profile=prof, key=cfg.key, shape=_shape_label(cfg.family, cfg.blocks),
                candidates=cfg.candidates, testable_est=float(ps["N"]),
                tests_est=float(self._tests(cfg)),
                valid_fraction=ps["valid_fraction"], testable_fraction=ps["testable_fraction"],
                est_seconds=ts + tc, est_scan_seconds=ts, est_calibration_seconds=tc,
                device=d, device_reason=why, alpha_weight=float(w), log10_level=float(l),
                z_joint=det["z"], theta_detectable_median=det["theta_med"],
                theta_detectable_p10=det["theta_p10"], eps_detectable_median=det["eps_med"],
                eps_detectable_p10=det["eps_p10"], min_cell_median=ps["min_cell_median"],
                min_cell_p10=ps["min_cell_p10"], lambda_q95_sample=ps["lambda_q95"],
                powered=True, stage=stage[cfg.key], cumulative_seconds=cum))
        # non-coverage
        not_cov = []
        for key in self.all_keys:
            if key in chosen:
                continue
            base = dict(order=key[0], family=key[1], blocks=list(key[2]),
                        label=_key_label(key))
            if key in self.unsupported:
                not_cov.append(dict(base, reason="not supported",
                                    detail=self.unsupported[key]))
                continue
            r = why_not.get(key)
            if r is None:
                not_cov.append(dict(base, reason="not affordable", detail="no budget left"))
                continue
            reason, detail, cfg = r
            item = dict(base, reason=reason, detail=detail, config=cfg.name)
            if cfg is not None:
                ps = self.power_sample(cfg)
                if reason != "not powered":       # unpowered keys are never priced
                    item["budget_needed_seconds"] = E(cfg)
                item.update(
                            testable_fraction=ps["testable_fraction"],
                            min_cell_median=ps["min_cell_median"])
                trial = cfgs + [cfg]
                l = self._levels(trial)[-1]
                item["eps_detectable_at_joint"] = self._detect(cfg, float(l))["eps_med"]
            not_cov.append(item)
        if self.orders_requested:
            for k in self.ks:
                if k not in {s.k for s in scans}:
                    self.notes.append(f"requested order k={k} is not in the plan (see "
                                      "not_covered)")
        cost = {}
        for (d, k, fam, blocks), cm in sorted(self._bench.items()):
            ent = dict(overhead=cm["overhead"], rate=cm["rate"], source=cm["source"])
            if cm.get("size_curve"):
                ent["large_scans"] = dict(
                    bench_seconds=cm.get("long_bench_seconds", 0.0),
                    annotate_seconds_per_hit=cm["size_h"], hits_bench=cm["size_hits"],
                    curve=[dict(candidates=c["C"], seconds_per_candidate=c["m"],
                                top_k=c["top_k"]) for c in cm["size_curve"]])
            if cm.get("curve"):
                ent["long_windows"] = dict(
                    W_ladder=cm.get("W_ladder"),
                    bench_seconds=cm.get("long_bench_seconds", 0.0),
                    curve=[dict(W=c["W"], x=c["x"], seconds_per_candidate=c["m"],
                                source=c["source"]) for c in cm["curve"]])
            cost.setdefault(d, {})[_key_label((k, fam, blocks))] = ent
        mode = dict(strata=self.strata_desc, strata_score="common", complete_case=self.cc,
                    calibration=self.calibration, n_calibration=self.n_calibration,
                    local_null=None if self.local_null is None else self.local_null.to_dict(),
                    histogram=self.hist, device=self.device,
                    cal_seconds_per_scan=self.cal_seconds())
        summ = dict(self.summary)
        plan_s = self.setup_seconds + time.perf_counter() - t0
        notes = list(self.notes)
        bench_s = self.bench_spent - bench0
        if budget_all > 0 and plan_s > PLAN_TIME_WARN_FRACTION * budget_all:
            # M8c budget guard: the cost-model benchmark is a fixed cost of the planner
            # (every order and shape, whatever the budget); say so when it is a large part
            # of a small budget. M8d: with the smallest budget planning fits and what to do
            msg = (f"planning took {plan_s:.3g} s, {100.0 * plan_s / budget_all:.0f} % of the "
                   f"{budget_all:.3g}-s budget (more than "
                   f"{100.0 * PLAN_TIME_WARN_FRACTION:.0f} %), {bench_s:.3g} s of it the "
                   f"benchmark (bench_seconds={self.bench_seconds:g}), which this data and "
                   "mode need for accurate estimates whatever the budget: planning is within "
                   f"{100.0 * PLAN_TIME_WARN_FRACTION:.0f} % from budgets of about "
                   f"{plan_s / PLAN_TIME_WARN_FRACTION:.3g} s. To plan again on this data "
                   f"pass cost_model=plan (about {max(plan_s - bench_s, 0.0):.3g} s, no "
                   "benchmark); for several budgets use marginal_return (one benchmark); "
                   "lower bench_seconds or benchmark=False plan faster but less accurately")
            notes.append(msg)
            warnings.warn(msg, PlanWarning, stacklevel=3)
        return Plan(scans=scans, budget_seconds=budget_all, alpha=self.alpha,
                    gpu_warmup_seconds=warm if first_gpu is not None else 0.0,
                    alpha_split=self.alpha_split, count=self.count, objective=objective,
                    orders=list(self.ks), eps_cap=self.eps_cap, powered_at=self.powered_at,
                    not_covered=not_cov, mode=mode, cost_model=cost,
                    order_weights=dict(self.order_weights), notes=notes,
                    plan_seconds=plan_s,
                    dataset_summary=summ, _strata=self.ss, _local_null=self.local_null,
                    _costs=self.cost_model_object())


def _planner_kwargs(orders, families, split_shapes, device, alpha, alpha_split,
                    order_weights, eps_cap, min_cell, powered_at, strata, min_stratum_size,
                    strata_score, structure, local_null, calibration, n_calibration,
                    n_power_samples, benchmark, n_threads, seed, count, retain_factor,
                    bench_seconds, split_gap="auto", cost_model=None) -> dict:
    return dict(orders=orders, families=families, split_shapes=split_shapes, device=device,
                alpha=alpha, alpha_split=alpha_split, order_weights=order_weights,
                eps_cap=eps_cap, min_cell=min_cell, powered_at=powered_at, strata=strata,
                min_stratum_size=min_stratum_size, strata_score=strata_score,
                structure=structure, local_null=local_null, calibration=calibration,
                n_calibration=n_calibration, n_power_samples=n_power_samples,
                benchmark=benchmark, n_threads=n_threads, seed=seed, count=count,
                retain_factor=retain_factor, bench_seconds=bench_seconds,
                split_gap=split_gap, cost_model=cost_model)


def allocate(ds, budget_minutes: float = 15.0, *, orders: Sequence[int] | None = None,
             eps_cap: float = DEFAULT_EPS_CAP, objective="marginal",
             order_weights: dict | None = None, alpha: float = 0.05,
             alpha_split: str = "union", count: str = "testable",
             powered_at: str = "median", min_cell: float = DEFAULT_MIN_CELL,
             families: Sequence[str] = ("window", "split", "dilated"),
             split_shapes: Sequence[Sequence[int]] | None = None, device: str = "auto",
             strata=None, min_stratum_size: int | None = None, strata_score: str = "common",
             structure=None, local_null=None, calibration: str | None = "sample",
             n_calibration: int = 20000, n_power_samples: int = 1000,
             benchmark: bool = True, bench_seconds: float | str = 0.1,
             retain_factor: float = DEFAULT_RETAIN_FACTOR, n_threads: int | None = None,
             seed=0, split_gap: str = "auto", cost_model=None) -> Plan:
    """Budget allocator (spec §17): a :class:`Plan` of scans that together fit
    ``budget_minutes``, tested at one family-wise ``alpha`` (see the module docstring for
    the objective, the joint threshold and the power model).

    Parameters
    ----------
    orders : the orders that matter (default: every order 2..6 that is powered)
    eps_cap : cap on the detectable parity strength ε at the joint threshold
        (``powered_at`` testable profile); configurations above it are not powered
    objective : "marginal" (default: secure the cheapest powered scan of every key, then
        spend by marginal gain in ln testable candidates per second, weighted by
        ``order_weights``), "equal_time" (each covered order gets the same share of the
        budget) or a dict ``{k: fraction}`` (a fixed split)
    alpha, alpha_split, count : the joint test: weighted Bonferroni with weights "union"
        (∝ testable count: one threshold alpha / Σ N; default), "equal" or "weights" (∝
        ``order_weights``); ``count`` "testable" (default) or "evaluated"
    min_cell : the median smallest cell of the sampled testable tables must reach it
    families, split_shapes : the tuner's grid (window, split shapes, dilated)
    device : "auto" (default: each scan on the device with the smaller estimate, within the
        capability table), "cpu" or "cuda"
    strata, min_stratum_size : sample strata for every scan (common-effect statistic); a dict
        of named labelings is accepted with ``structure``
    structure : a :class:`hgsse.calibrate.StructureReport`: its treatment is taken as input
        (strata: the labeling it recommends from a dict; dedup and twins: notes and a
        :class:`PlanWarning` — the plan cannot de-duplicate)
    local_null : run every scan with the site-side local null (implies histogram mode)
    calibration : "sample" (default; λ from ``n_calibration`` random candidates per scan),
        "histogram" (every scan in histogram mode) or None
    n_power_samples : random candidates per configuration for the testable fraction, the
        cell profile and power
    benchmark, bench_seconds : measure the cost model on the dataset (window scans growing
        until one takes ``bench_seconds``; GPU 3x); False: the bench/RESULTS.md rates.
        ``bench_seconds="auto"`` (M8c, opt-in) scales the CPU target with the budget:
        budget / 1200 within [0.025, 0.1] s (0.025 s for a 30-s budget, 0.1 s from 2 min);
        the GPU target stays 0.3 s. The benchmark is a fixed cost of planning (every order
        and shape, whatever the budget): a plan whose planning took more than
        ``PLAN_TIME_WARN_FRACTION`` (25 %) of its budget carries a note and a
        :class:`PlanWarning`
    retain_factor : run-time retention slack (see :meth:`Plan.run`)
    split_gap : "auto" (default): the far-split ``gap_min`` is one past the LD decay length
        measured *within* the sample strata when ``strata`` are given
        (:func:`hgsse.tuner.ld_decay_within_strata`, size-weighted), else the pooled one;
        "pooled": always the pooled decay (the M8 behaviour). Both decay lengths are in
        ``plan.dataset_summary`` and a note

    Missing values: complete-case datasets are planned and run in complete-case mode (CPU).
    """
    bench, floor = _resolve_bench(bench_seconds, float(budget_minutes) * 60.0)
    kw = _planner_kwargs(orders, families, split_shapes, device, alpha, alpha_split,
                         order_weights, eps_cap, min_cell, powered_at, strata,
                         min_stratum_size, strata_score, structure, local_null, calibration,
                         n_calibration, n_power_samples, benchmark, n_threads, seed, count,
                         retain_factor, bench, split_gap, cost_model)
    pl = _Planner(ds, **kw)
    _apply_auto_bench(pl, floor)
    return pl.allocate(float(budget_minutes) * 60.0, objective)


def _apply_auto_bench(pl, floor) -> None:
    if floor is None:
        return
    pl.gpu_bench_floor = floor
    if pl.benchmark:
        pl.notes.append(f"bench_seconds='auto': CPU benchmark target {pl.bench_seconds:g} s "
                        f"(budget / {_AUTO_BENCH_RATIO:g}, within [{_AUTO_BENCH_MIN:g}, "
                        f"{_AUTO_BENCH_MAX:g}]); GPU target {3 * floor:g} s")


# ---------------------------------------------------------------------------
# Marginal return
# ---------------------------------------------------------------------------
@dataclass
class MarginalReturn:
    """Output of :func:`marginal_return`: ``plans`` (one :class:`Plan` per budget),
    ``rows`` (per budget: scans, orders, keys, log10 Σ testable, reach and best ε per key /
    order) and ``steps`` (per step up the ladder: what it bought — new orders, new shapes,
    longer reach, lower ε at the same order — or nothing), ``stops_paying_at`` (the first
    budget whose step buys nothing new and adds less than ``min_gain`` in log10 Σ
    testable; None if every step pays)."""

    budgets: list
    plans: list
    rows: list
    steps: list
    stops_paying_at: float | None

    @property
    def costs(self) -> "CostModel | None":
        """The cost model of the ladder's planner (the largest plan's, M8d)."""
        return self.plans[-1].costs if self.plans else None

    def summary(self) -> str:
        lines = ["budget (s)  scans  orders        log10 ΣN  buys"]
        for r, s in zip(self.rows, [None] + self.steps):
            buys = "-" if s is None else ("; ".join(s["buys"]) or "nothing")
            lines.append(f"{r['budget_seconds']:10.3g}  {r['n_scans']:5d}  "
                         f"{str(r['orders']):12s}  {r['log10_tests']:8.3f}  {buys}")
        lines.append(f"stops paying at: {self.stops_paying_at}")
        return "\n".join(lines)

    def print_summary(self) -> None:
        print(self.summary())

    def to_dict(self) -> dict:
        return _finite(dict(budgets=self.budgets, rows=self.rows, steps=self.steps,
                            stops_paying_at=self.stops_paying_at,
                            plans=[p.to_dict() for p in self.plans]))


def _plan_row(p: Plan) -> dict:
    keys = {}
    for s in p.scans:
        keys[_key_label(s.key)] = dict(reach=s.span_reach, candidates=s.candidates,
                                       testable=s.testable_est, eps=s.eps_detectable_median)
    by_k: dict = {}
    for s in p.scans:
        by_k.setdefault(s.k, []).append(s.eps_detectable_median)
    return dict(budget_seconds=p.budget_seconds, n_scans=len(p.scans),
                orders=sorted(by_k), keys=keys,
                eps_by_order={k: min(v) for k, v in sorted(by_k.items())},
                log10_tests=math.log10(max(p.n_tests_est, 1.0)),
                est_seconds=p.est_seconds)


def marginal_return(ds, budget_minutes: float = 15.0, *,
                    factors: Sequence[float] = (0.25, 0.5, 1, 2, 4, 8, 16),
                    min_gain: float = 0.05, **kwargs) -> MarginalReturn:
    """Depth-versus-compute curve (spec §17.1 item 5): :func:`allocate` on a ladder of
    budgets ``budget_minutes × factors`` (default ÷4 … ×16), reusing one cost model and power
    sample. Each step reports what the larger budget buys — a new order, a new shape, a
    longer reach (more candidates) for a key, a lower detectable ε at the same order — and
    ``stops_paying_at`` is the first budget whose step buys none of these and raises
    log10 Σ testable by less than ``min_gain``. ``kwargs`` are those of :func:`allocate`
    (``objective`` included)."""
    objective = kwargs.pop("objective", "marginal")
    sig = dict(orders=None, eps_cap=DEFAULT_EPS_CAP, order_weights=None, alpha=0.05,
               alpha_split="union", count="testable", powered_at="median",
               min_cell=DEFAULT_MIN_CELL, families=("window", "split", "dilated"),
               split_shapes=None, device="auto", strata=None, min_stratum_size=None,
               strata_score="common", structure=None, local_null=None,
               calibration="sample", n_calibration=20000, n_power_samples=1000,
               benchmark=True, bench_seconds=0.1, retain_factor=DEFAULT_RETAIN_FACTOR,
               n_threads=None, seed=0, split_gap="auto", cost_model=None)
    unknown = set(kwargs) - set(sig)
    if unknown:
        raise TypeError(f"unknown arguments {sorted(unknown)}")
    sig.update(kwargs)
    budgets = sorted(float(budget_minutes) * 60.0 * float(f) for f in factors)
    # bench_seconds="auto": one planner for the ladder, sized for its largest budget
    sig["bench_seconds"], floor = _resolve_bench(sig["bench_seconds"], max(budgets))
    pl = _Planner(ds, **sig)
    _apply_auto_bench(pl, floor)
    # M8d: the benchmark is bounded by the largest budget of the ladder (measured once)
    pl.budget_hint = max(budgets)
    plans = [pl.allocate(b, objective) for b in budgets]
    rows = [_plan_row(p) for p in plans]
    steps = []
    stop = None
    for a, b in zip(rows, rows[1:]):
        buys = []
        new_k = sorted(set(b["orders"]) - set(a["orders"]))
        if new_k:
            buys.append("new order " + ", ".join(f"k={k}" for k in new_k))
        new_keys = sorted(set(b["keys"]) - set(a["keys"]))
        new_keys = [x for x in new_keys if int(x.split()[0][2:]) not in new_k]
        if new_keys:
            buys.append("new shape " + ", ".join(new_keys))
        for x in sorted(set(a["keys"]) & set(b["keys"])):
            if b["keys"][x]["candidates"] > a["keys"][x]["candidates"]:
                ra, rb = a["keys"][x]["reach"], b["keys"][x]["reach"]
                buys.append(f"{x}: reach {ra} -> {rb}" if rb > ra else
                            f"{x}: candidates {a['keys'][x]['candidates']:.3g} -> "
                            f"{b['keys'][x]['candidates']:.3g}")
        for k in sorted(set(a["eps_by_order"]) & set(b["eps_by_order"])):
            if b["eps_by_order"][k] < a["eps_by_order"][k] - 1e-6:
                buys.append(f"k={k}: lower detectable ε {a['eps_by_order'][k]:.3f} -> "
                            f"{b['eps_by_order'][k]:.3f}")
        gain = b["log10_tests"] - a["log10_tests"]
        steps.append(dict(from_seconds=a["budget_seconds"], to_seconds=b["budget_seconds"],
                          buys=buys, log10_tests_gain=gain))
        if stop is None and not new_k and not new_keys and gain < min_gain:
            stop = b["budget_seconds"]
    return MarginalReturn(budgets=budgets, plans=plans, rows=rows, steps=steps,
                          stops_paying_at=stop)
