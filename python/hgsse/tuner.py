"""Pre-flight auto-tuner (spec §7): dataset summary, LD decay, power, throughput, portfolio.

>>> portfolio = hgsse.tuner.auto_tune(ds, budget_minutes=15)
>>> portfolio.print_summary()
>>> res = hgsse.scan(ds, profile=portfolio[portfolio.names[0]])

Pieces
------
* :func:`choose_reduction` — the ``reduction="auto"`` rule (hook used by
  ``Dataset.from_numpy``).
* :func:`ld_decay` — mean r² by lag from popcounts on the packed matrix, and the decay
  length (first lag whose smoothed mean r² is within 2 SE of the 1/M background).
* :func:`power` — Bonferroni z threshold, detectable parity strength ε ≈ z_C/√M, expected
  minimum cell ``M·Π min(f, 1−f)`` at the median and 10th-percentile MAF.
* :func:`testable_fraction` — pre-flight estimate (M7.11) of the testable (identifiable)
  fraction and count of a configuration from seeded random candidates, with a Wilson
  interval and the cell profile of the testable tables (the same computation as the
  allocator's power sample). ``auto_tune`` uses it for the Bonferroni count of its power.
* :func:`throughput` — cached micro-benchmark of the actual device per (k, metric, M).
* :func:`auto_tune` → :class:`Portfolio` of named :class:`Profile` s (Pareto front over
  order k, span reach and detectable ε, within the time budget and passing the power check).
"""

from __future__ import annotations

import json
import math
import time
import warnings
import zlib
from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np
from scipy import stats

__all__ = [
    "choose_reduction", "expected_min_cell", "ld_decay", "power", "throughput",
    "Profile", "Portfolio", "auto_tune", "PowerWarning", "DEFAULT_MIN_CELL",
    "testable_fraction", "TestableEstimate", "wilson_interval", "DEFAULT_PREFLIGHT_SAMPLES",
    "DEFAULT_TESTABLE_WARN",
]

DEFAULT_MIN_CELL = 5.0
#: A symbol counts as "present" at a site for the native-table power test when its
#: frequency is at least this (avoids single error calls making every site sparse).
PRESENT_FRAC = 0.01
#: "Effectively biallelic": second allele >= this share of non-major observations ...
BIALLELIC_SHARE = 0.9
#: ... at more than this fraction of polymorphic sites.
BIALLELIC_SITE_FRAC = 0.5
#: major_minor is lossless when at least this fraction of polymorphic sites has <= 2
#: present symbols.
LOSSLESS_SITE_FRAC = 0.99


class PowerWarning(UserWarning):
    """The chosen encoding is expected to be underpowered at the requested order."""


# ---------------------------------------------------------------------------
# Power helpers
# ---------------------------------------------------------------------------
def expected_min_cell(M: int, maf, k: int) -> np.ndarray:
    """Expected smallest cell of a k-way table of independent sites with minor-allele
    frequency ``maf``: ``M · maf^k`` (the all-minor cell)."""
    return float(M) * np.asarray(maf, dtype=np.float64) ** int(k)


def z_threshold(n_tests: int, alpha: float = 0.05) -> float:
    """Two-sided Bonferroni z threshold ``z_C`` with ``2 Φ(−z_C) = alpha / C``."""
    n = max(int(n_tests), 1)
    return float(stats.norm.isf(alpha / (2.0 * n)))


def power(M: int, maf_values, k: int, n_tests: int, *, alpha: float = 0.05,
          min_cell: float = DEFAULT_MIN_CELL) -> dict:
    """Power summary of a profile (spec §7)."""
    maf = np.asarray(maf_values, dtype=np.float64)
    med = float(np.median(maf)) if maf.size else float("nan")
    p10 = float(np.percentile(maf, 10)) if maf.size else float("nan")
    z = z_threshold(n_tests, alpha)
    mc_med = float(expected_min_cell(M, med, k))
    mc_p10 = float(expected_min_cell(M, p10, k))
    return dict(z_threshold=z, eps_detectable=z / math.sqrt(M), maf_median=med, maf_p10=p10,
                min_cell_median=mc_med, min_cell_p10=mc_p10,
                underpowered=bool(not mc_med >= min_cell),
                underpowered_p10=bool(not mc_p10 >= min_cell))


# ---------------------------------------------------------------------------
# Pre-flight testable fraction (M7.11; shared with the M8 allocator's power sample)
# ---------------------------------------------------------------------------
#: Default number of random candidates per configuration of the pre-flight estimate.
DEFAULT_PREFLIGHT_SAMPLES = 2000
#: auto_tune warns (PowerWarning) when the estimated testable fraction of an order's
#: profile is below this.
DEFAULT_TESTABLE_WARN = 0.10


def _seed_ints(seed) -> list:
    out = []

    def walk(x):
        if isinstance(x, (tuple, list)):
            for y in x:
                walk(y)
        elif x is None:
            out.append(0)
        else:
            out.append(int(x) & 0xFFFFFFFF)
    walk(seed)
    return out or [0]


def _draw_candidates(topo, L: int, c: int, col_valid, n: int, rng, candidates: int,
                     rank_space: int):
    """Up to ``n`` uniform random valid candidates (columns) of ``topo``: all of them when
    there are at most ``n`` in-bounds candidates, else rejection sampling of ranks (holes
    and invalid columns rejected; with replacement). Returns (cols, n_in_bounds_drawn,
    n_valid_drawn)."""
    cv = np.ones(L * c, bool) if col_valid is None else np.asarray(col_valid) != 0
    k = topo.k
    if candidates <= n:
        _, _, cols = topo.enumerate(L, c)
        ok = cv[cols].all(axis=1)
        return np.ascontiguousarray(cols[ok]), int(cols.shape[0]), int(ok.sum())
    # M8c: the same draws, ranks and counts as the rank-by-rank loop (each batch of 2n
    # ranks is processed in order until n valid candidates are reached), with the validity
    # test vectorised over chunks of the batch
    cl = []
    n_in = n_valid = 0
    tries = 0
    dec = topo.decode
    while len(cl) < n and tries < 200 * n:
        batch = rng.integers(0, rank_space, size=2 * n)
        pos = 0
        while pos < batch.size and len(cl) < n:
            chunk = batch[pos:pos + (n - len(cl))]
            ds_ = [dec(int(r), L, c) for r in chunk]
            inb = np.fromiter((d is not None for d in ds_), dtype=bool, count=len(ds_))
            cols = np.asarray([d[1] for d in ds_ if d is not None],
                              dtype=np.int64).reshape(-1, k)
            ok_in = cv[cols].all(axis=1) if cols.size else np.zeros(0, dtype=bool)
            ok = np.zeros(len(ds_), dtype=bool)
            ok[inb] = ok_in
            need = n - len(cl)
            csum = np.cumsum(ok)
            if csum.size and csum[-1] >= need:      # stop at the need-th valid one
                stop = int(np.searchsorted(csum, need)) + 1
            else:
                stop = len(ds_)
            tries += stop
            n_in += int(inb[:stop].sum())
            sel = ok[:stop]
            n_valid += int(sel.sum())
            cl.extend(cols[np.flatnonzero(sel[inb[:stop]])])
            pos += stop
    return np.asarray(cl, dtype=np.int64).reshape(-1, k), n_in, n_valid


def _score_tables(ds, cols, ss, n_threads, *, tables: bool = True, pmin=None) -> dict:
    """g2, unidentifiable and (``tables``) the Woolf variance of θ̂ and the smallest pooled
    cell for candidate columns, in the scan's mode (sample strata / complete-case)."""
    from . import complete_case as _cc
    cols = np.ascontiguousarray(np.asarray(cols, dtype=np.int64))
    nt = None if n_threads is None else int(n_threads)
    pooled = _cc.annotate_columns(ds, cols, exact=False, n_threads=nt)
    out = {}
    if ss is None:
        out["g2"] = np.asarray(pooled["g2"], dtype=np.float64)
        out["unid"] = np.asarray(pooled["unidentifiable"]).astype(bool)
        if tables:
            t = np.asarray(pooled["table"], dtype=np.float64)
            out["V"] = np.sum(1.0 / (t + 0.5), axis=1)
    else:
        sa = _cc.annotate_strata(ss, ds, cols, exact=False, n_threads=nt)
        out["g2"] = np.asarray(sa["g2_common"], dtype=np.float64)
        inf = np.asarray(sa["strata_informative"]).astype(bool)
        out["unid"] = ~inf.any(axis=1)
        if tables:
            st = np.asarray(sa["strata_table"], dtype=np.float64)
            Vs = np.sum(1.0 / (st + 0.5), axis=2)
            info = np.where(inf, 1.0 / Vs, 0.0).sum(axis=1)
            out["V"] = np.where(info > 0, 1.0 / np.maximum(info, 1e-300), np.inf)
        out["mfc"] = np.asarray(sa["mfc"], dtype=np.float64)  # M11 sparse strata
    if tables:
        out["min_cell"] = np.asarray(pooled["table"]).min(axis=1).astype(np.float64)
        out["prunable"] = prunable_tables(pooled["table"])  # M18
    if pmin is not None:  # M12: lower bound on log10 p_min, -inf below 10^pmin (planning)
        from ._native import core
        if ss is None:
            t, mss = pooled["table"], 0
        else:
            t, mss = sa["strata_table"], int(ss.min_stratum_size)
        t = np.ascontiguousarray(np.asarray(t, dtype=np.int64))
        out["l10pmin"] = (np.asarray(core().tarone_log10_p_min(t, mss, 0 if nt is None else nt,
                                                               float(pmin)))
                          if t.shape[0] else np.zeros(0))
    return out


def prunable_tables(tables) -> np.ndarray:
    """M18: per (pooled) 2^k table, whether the CPU engine's pruning rules apply to it: the
    margin of its first k - 1 sites has an empty cell, or (k >= 3) the margin of a pair of
    its sites has one (cell index bit j = site j). Exact for the plain scan with the pair rule
    on; with strata / a contrast a pooled empty cell is empty in every stratum, so it is a
    lower bound there; with complete-case data an approximation. A planning statistic for
    the CPU cost model only."""
    t = np.asarray(tables, dtype=np.int64)
    if t.ndim != 2 or t.shape[0] == 0:
        return np.zeros(t.shape[0] if t.ndim == 2 else 0, dtype=bool)
    k = int(round(math.log2(t.shape[1])))
    a = t.reshape((t.shape[0],) + (2,) * k)   # axis 1 + (k - 1 - j) is site j
    def ax(j):
        return 1 + (k - 1 - j)
    dead = (a.sum(axis=ax(k - 1)) == 0).reshape(t.shape[0], -1).any(axis=1)
    if k >= 3:
        for i in range(k):
            for j in range(i + 1, k):
                other = tuple(ax(m) for m in range(k) if m not in (i, j))
                dead |= (a.sum(axis=other) == 0).reshape(t.shape[0], -1).any(axis=1)
    return dead


def wilson_interval(x: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``x / n`` ((0, 1) when n = 0)."""
    if n <= 0:
        return 0.0, 1.0
    z = float(stats.norm.isf((1.0 - confidence) / 2.0))
    p = x / n
    den = 1.0 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo = 0.0 if x <= 0 else max(0.0, mid - half)
    hi = 1.0 if x >= n else min(1.0, mid + half)
    return lo, hi


def _sample_testable(ds, topo, ss, n: int, rng, candidates: int, rank_space: int,
                     n_threads, confidence: float = 0.95, tarone_alpha=None) -> dict:
    """The one pre-flight sample behind :func:`testable_fraction` and the allocator's power
    sample: draw ``n`` uniform random in-bounds candidates (all of them when there are at
    most ``n``), score them in the scan's mode and summarise.

    Keys: ``valid_fraction`` (valid / in-bounds drawn), ``testable_fraction`` (testable /
    valid drawn: the estimate of ``scan().n_testable / n_evaluated``) with its Wilson
    interval ``testable_fraction_lo`` / ``_hi``, ``N`` (estimated ``n_testable`` =
    candidates · testable / in-bounds drawn) with ``N_lo`` / ``N_hi`` (Wilson interval of the
    testable share of in-bounds candidates, times ``candidates``), ``N_eval`` (estimated
    ``n_evaluated``), ``exact`` (enumerated: the numbers are exact), ``V_med`` / ``V_p90``
    (Woolf variance of θ̂ of the testable tables), ``min_cell_median`` / ``min_cell_p10``
    (smallest pooled cell of the testable tables), ``lambda_q95``, ``n`` (valid drawn),
    ``n_in``, ``n_testable_drawn``, ``draw_seconds_per_candidate``, ``seconds``,
    ``prune_fraction`` (M18: share of the valid drawn candidates whose table has an empty
    prefix margin, or for k >= 3 an empty pair margin: the candidates the CPU scan skips
    when the pair rule is on; see :func:`prunable_tables`).
    """
    t0 = time.perf_counter()
    L, c = int(ds.L), int(ds.c)
    cols, n_in, n_valid = _draw_candidates(topo, L, c, ds.col_valid, n, rng, candidates,
                                           rank_space)
    draw_seconds = time.perf_counter() - t0
    exact = candidates <= n
    f_valid = n_valid / n_in if n_in else 0.0
    n_test = 0
    if cols.shape[0] == 0:
        out = dict(valid_fraction=f_valid, testable_fraction=0.0, N=0.0, N_eval=0.0,
                   V_med=np.inf, V_p90=np.inf, min_cell_median=0.0, min_cell_p10=0.0,
                   lambda_q95=float("nan"), n=0, prune_fraction=0.0)
    else:
        sc = _score_tables(ds, cols, ss, n_threads,
                           pmin=(None if tarone_alpha is None else
                                 math.log10(float(tarone_alpha) / max(candidates, 1))))
        ok = ~sc["unid"] & np.isfinite(sc["V"])
        n_test = int(ok.sum())
        f_prune = float(np.mean(sc["prunable"]))  # M18: CPU cost model
        if tarone_alpha is not None:
            out_pmin = sc["l10pmin"][ok]
        f_test = float(ok.mean())
        if ok.any():
            V = sc["V"][ok]
            mc = sc["min_cell"][ok]
            g = sc["g2"][ok]
            out = dict(V_med=float(np.median(V)), V_p90=float(np.quantile(V, 0.9)),
                       min_cell_median=float(np.median(mc)),
                       min_cell_p10=float(np.quantile(mc, 0.1)),
                       lambda_q95=float(np.quantile(g, 0.95) / stats.chi2.ppf(0.95, 1)))
        else:
            out = dict(V_med=np.inf, V_p90=np.inf, min_cell_median=0.0, min_cell_p10=0.0,
                       lambda_q95=float("nan"))
        # M11: share of the testable candidates whose strata are sparse (k >= 3, mfc < 3)
        if "mfc" in sc:
            from .strata import SPARSE_MFC, SPARSE_MIN_K
            out["sparse_strata_fraction"] = (
                float(np.mean(sc["mfc"][ok] < SPARSE_MFC))
                if ok.any() and int(topo.k) >= SPARSE_MIN_K else 0.0)
        N = candidates * f_valid * f_test
        if exact:
            N = float(n_test)
        N_eval = float(cols.shape[0]) if exact else candidates * f_valid
        out.update(valid_fraction=f_valid, testable_fraction=f_test, N=float(N),
                   N_eval=N_eval, n=int(cols.shape[0]), prune_fraction=f_prune)
    if exact:
        lo = hi = out["testable_fraction"]
        out.update(N_lo=out["N"], N_hi=out["N"])
    else:
        lo, hi = wilson_interval(n_test, int(cols.shape[0]), confidence)
        a, b = wilson_interval(n_test, n_in, confidence)
        out.update(N_lo=float(candidates * a), N_hi=float(candidates * b))
    out.update(testable_fraction_lo=float(lo), testable_fraction_hi=float(hi),
               exact=bool(exact), n_in=int(n_in), n_testable_drawn=n_test,
               confidence=float(confidence))
    out["draw_seconds_per_candidate"] = (draw_seconds / cols.shape[0]
                                         if cols.shape[0] and not exact else 0.0)
    if tarone_alpha is not None:  # M12 planning estimate of the full-Tarone denominator
        pm = out_pmin if cols.shape[0] else np.zeros(0)
        out.update(_tarone_estimate(pm, int(cols.shape[0]), out["N_eval"], out["N"],
                                    float(tarone_alpha), exact))
    out["seconds"] = time.perf_counter() - t0
    return out


def _tarone_estimate(l10pmin, n_drawn: int, n_eval: float, n_testable: float, alpha: float,
                     exact: bool) -> dict:
    """Full-Tarone denominator estimated from the p_min of the sampled testable candidates:
    m(d) ~ n_evaluated x share of the drawn candidates with p_min <= d, j = min{j >= 1 :
    m(alpha / j) <= j}. A planning estimate (it can undercount m): never a Bonferroni
    denominator; scan(..., tarone="full") counts exactly."""
    v = np.sort(np.asarray(l10pmin, dtype=np.float64))
    scale = 1.0 if exact else (n_eval / n_drawn if n_drawn else 0.0)
    la = math.log10(alpha)

    def m(j: float) -> float:
        return scale * float(np.searchsorted(v, la - math.log10(j), side="right"))

    lo, hi = 1, max(1, int(math.ceil(max(n_testable, 1.0))))
    while lo < hi:
        mid = (lo + hi) // 2
        if m(mid) <= mid:
            hi = mid
        else:
            lo = mid + 1
    fam = m(lo)
    return dict(tarone_alpha=alpha, tarone_j=float(lo), tarone_family=fam,
                tarone_fraction=fam / n_testable if n_testable > 0 else 0.0,
                tarone_shift=math.log10(max(n_testable, 1.0) / lo))


@dataclass
class TestableEstimate:
    """Pre-flight estimate of the testable (identifiable) candidates of one configuration
    (:func:`testable_fraction`). ``fraction`` estimates ``scan().n_testable /
    scan().n_evaluated`` (``fraction_lo`` / ``fraction_hi``: Wilson interval at
    ``confidence``); ``n_testable`` estimates ``scan().n_testable`` (``n_testable_lo`` /
    ``n_testable_hi``); ``n_evaluated`` estimates ``scan().n_evaluated``. ``exact``: the
    configuration has at most ``n_samples`` candidates and all were scored. Power
    summaries over the sampled testable tables: ``min_cell_median`` / ``min_cell_p10``
    (smallest pooled cell), ``var_theta_median`` / ``var_theta_p90`` (Woolf variance of
    the k-way log contrast θ̂, ``Σ 1/(n_c + ½)``; with strata the inverse of the summed
    informative-stratum information). ``seconds``: cost of the estimate."""

    __test__ = False  # not a pytest class

    k: int
    topology: str
    n_candidates: int
    n_samples: int
    exact: bool
    valid_fraction: float
    fraction: float
    fraction_lo: float
    fraction_hi: float
    n_evaluated: float
    n_testable: float
    n_testable_lo: float
    n_testable_hi: float
    min_cell_median: float
    min_cell_p10: float
    var_theta_median: float
    var_theta_p90: float
    confidence: float
    seconds: float
    strata: int | None = None
    complete_case: bool = False
    # M12 planning estimate of full Tarone (only with tarone_alpha; an ESTIMATE for
    # planning, never a Bonferroni denominator: scan(..., tarone="full") counts exactly).
    # n_testable_tarone: estimated denominator j at tarone_alpha; tarone_fraction: share of
    # the testable candidates whose p_min can reach alpha / j; tarone_shift: implied
    # loosening of the exact-Bonferroni threshold, log10(n_testable / j) decades.
    tarone_alpha: float | None = None
    n_testable_tarone: float | None = None
    tarone_fraction: float | None = None
    tarone_shift: float | None = None
    #: M11: estimated share of the testable candidates with sparse strata (k >= 3 and
    #: mfc < 3; see hgsse.strata.sparse_strata_columns); NaN without strata.
    sparse_strata_fraction: float = float("nan")
    #: M18: estimated share of the valid candidates the CPU engine prunes (a prefix or,
    #: k >= 3, a pair margin of the pooled table has an empty cell; see
    #: :func:`prunable_tables`); the CPU cost of a scan scales with 1 - prune_fraction.
    prune_fraction: float = 0.0

    def to_dict(self) -> dict:
        return _finite(asdict(self))

    @classmethod
    def _from_sample(cls, ps: dict, topo, candidates: int, S, cc: bool) -> "TestableEstimate":
        return cls(k=int(topo.k), topology=repr(topo), n_candidates=int(candidates),
                   n_samples=int(ps["n"]), exact=bool(ps["exact"]),
                   valid_fraction=float(ps["valid_fraction"]),
                   fraction=float(ps["testable_fraction"]),
                   fraction_lo=float(ps["testable_fraction_lo"]),
                   fraction_hi=float(ps["testable_fraction_hi"]),
                   n_evaluated=float(ps["N_eval"]), n_testable=float(ps["N"]),
                   n_testable_lo=float(ps["N_lo"]), n_testable_hi=float(ps["N_hi"]),
                   min_cell_median=float(ps["min_cell_median"]),
                   min_cell_p10=float(ps["min_cell_p10"]),
                   var_theta_median=float(ps["V_med"]), var_theta_p90=float(ps["V_p90"]),
                   confidence=float(ps["confidence"]), seconds=float(ps["seconds"]),
                   strata=S, complete_case=bool(cc),
                   **({"tarone_alpha": ps["tarone_alpha"],
                       "n_testable_tarone": ps["tarone_j"],
                       "tarone_fraction": ps["tarone_fraction"],
                       "tarone_shift": ps["tarone_shift"]} if "tarone_j" in ps else {}),
                   sparse_strata_fraction=float(ps.get("sparse_strata_fraction", float("nan"))),
                   prune_fraction=float(ps.get("prune_fraction", 0.0)))


def testable_fraction(ds, topology, *, strata=None, min_stratum_size: int | None = None,
                      n_samples: int = DEFAULT_PREFLIGHT_SAMPLES, seed=0,
                      confidence: float = 0.95, n_threads: int | None = 4,
                      tarone_alpha: float | None = 0.05) -> TestableEstimate:
    """Pre-flight estimate of the testable fraction of ``topology`` on ``ds`` (M7.11).

    Draws ``n_samples`` uniform random in-bounds candidates (rejection sampling of ranks,
    seeded: the same ``seed`` gives the same estimate; all candidates when there are at
    most ``n_samples``), drops those touching an invalid column, and scores their tables
    in the scan's mode — complete-case counting when ``ds`` is complete-case data, sample
    ``strata`` (labels, a :class:`hgsse.strata.SampleStrata` or a helper result, as
    ``scan(strata=...)``) when given — with the same unidentifiability rule the scan uses
    for ``n_unidentifiable``. Identifiability depends only on the (k − 1)-way margins, so
    the estimate is selection-safe. ``n_threads`` (default 4: small batches) is passed to
    the scoring call. The allocator's power sample (:func:`hgsse.allocate`) is the same
    computation.

    M12: with ``tarone_alpha`` (default 0.05; None skips it) the estimate also reports the
    sampled full-Tarone denominator ``n_testable_tarone``, ``tarone_fraction`` (share of
    testable candidates whose smallest attainable exact p can reach ``alpha / j``) and
    ``tarone_shift`` (``log10(n_testable / j)``: how many decades the exact-Bonferroni
    threshold would loosen with ``scan(..., tarone="full")``). These are **estimates for
    planning only**: a sample can undercount, so they must never be used as a Bonferroni
    denominator (the scan's own count is exact or a proven upper bound).
    """
    L, c = int(ds.L), int(ds.c)
    C = topology.count(L, c)
    rs = topology.rank_space_size(L, c)
    ss = None
    if strata is not None:
        from .calibrate import _resolve_sample_strata
        ss = _resolve_sample_strata(ds, strata, min_stratum_size, n_threads)
    rng = np.random.default_rng(np.random.SeedSequence(_seed_ints((seed, topology.k))))
    ps = _sample_testable(ds, topology, ss, int(n_samples), rng, C, rs, n_threads,
                          confidence, tarone_alpha=tarone_alpha)
    return TestableEstimate._from_sample(ps, topology, C,
                                         None if ss is None else int(ss.n_counted),
                                         getattr(ds, "presence", None) is not None)


# ---------------------------------------------------------------------------
# reduction="auto"
# ---------------------------------------------------------------------------
def choose_reduction(*, alphabet, counts, n_missing, M: int, k: int | None,
                     min_cell: float = DEFAULT_MIN_CELL) -> str:
    """Spec §7 alphabet rule for ``reduction="auto"`` (hook of ``Dataset.from_numpy``).

    ``counts``: (N, |Σ|) per-site symbol counts (missing excluded); ``k``: the requested
    order (``auto_k``; the rule uses 3 when None, and then issues no PowerWarning).

    * 2-symbol alphabets: ``"native"`` (a binary site is already its own collapse; a
      :class:`PowerWarning` is issued when the power test fails).
    * Strictly biallelic data (at least ``LOSSLESS_SITE_FRAC`` of polymorphic sites have at
      most two present symbols): ``"major_minor"``, which is lossless there — one-hot would
      only add complement channels (duplicate tests). *Refinement of spec §7*, which would
      keep one-hot for such data when M is ample.
    * Otherwise the native (one-hot) encoding is kept when its expected minimum cell passes
      at order k: at the median polymorphic site, ``M · f_min^k >= min_cell`` where
      ``f_min`` is the frequency of the site's rarest *present* symbol (frequency
      >= ``PRESENT_FRAC``) — the smallest margin of the native |Σ_site|^k table.
    * If it fails: ``"major_minor"`` if sites are effectively biallelic (second allele
      >= 90 % of non-major observations at more than half of the polymorphic sites), else
      ``"onehot"`` with a :class:`PowerWarning`.
    """
    del n_missing
    kk = 3 if k is None else int(k)
    counts = np.asarray(counts, dtype=np.int64)
    S = counts.shape[1] if counts.ndim == 2 else 0
    if S == 2:
        if counts.size:
            maf = np.minimum(counts[:, 0], counts[:, 1]) / max(M, 1)
            poly = maf > 0
            if (k is not None and poly.any()
                    and float(expected_min_cell(M, np.median(maf[poly]), kk)) < min_cell):
                warnings.warn(f"binary data: expected minimum cell at the median MAF is "
                              f"below {min_cell} at k={kk}", PowerWarning, stacklevel=3)
        return "native"
    if counts.size == 0:
        return "major_minor"
    freq = counts / max(M, 1)
    present = freq >= PRESENT_FRAC
    n_present = present.sum(axis=1)
    poly = n_present >= 2
    if not poly.any():
        return "major_minor"
    if np.mean(n_present[poly] <= 2) >= LOSSLESS_SITE_FRAC:
        return "major_minor"
    fmin = np.where(present, freq, np.inf).min(axis=1)[poly]
    native_cell = float(expected_min_cell(M, np.median(fmin), kk))
    if native_cell >= min_cell:
        return "onehot"
    srt = np.sort(counts, axis=1)[:, ::-1]
    non_major = srt[:, 1:].sum(axis=1)
    pm = non_major > 0
    share = srt[pm, 1] / non_major[pm]
    if np.mean(share >= BIALLELIC_SHARE) > BIALLELIC_SITE_FRAC:
        return "major_minor"
    if k is not None:
        warnings.warn(f"multi-allelic data with expected native minimum cell "
                      f"{native_cell:.3g} < {min_cell} at k={kk}: keeping 'onehot' "
                      f"(underpowered)", PowerWarning, stacklevel=3)
    return "onehot"


# ---------------------------------------------------------------------------
# LD decay
# ---------------------------------------------------------------------------
def _locus_columns(ds) -> tuple[np.ndarray, np.ndarray]:
    """One representative column per locus (the valid channel with the largest MAF) and a
    mask of loci that have one."""
    c = ds.c
    maf = np.minimum(ds.col_freq, 1.0 - ds.col_freq).reshape(ds.L, c)
    valid = ds.col_valid.reshape(ds.L, c).astype(bool)
    score = np.where(valid, maf, -1.0)
    ch = np.argmax(score, axis=1)
    ok = valid.any(axis=1)
    return np.arange(ds.L) * c + ch, ok


def _lag_grid(max_lag: int, n_dense: int = 20, n_log: int = 40) -> np.ndarray:
    if max_lag < 1:
        return np.zeros(0, dtype=np.int64)
    dense = np.arange(1, min(n_dense, max_lag) + 1)
    if max_lag > n_dense:
        lg = np.unique(np.round(np.geomspace(n_dense + 1, max_lag, n_log)).astype(np.int64))
        dense = np.concatenate([dense, lg])
    return np.unique(dense).astype(np.int64)


def ld_decay(ds, *, max_lag: int | None = None, n_anchors: int = 400, seed=0) -> dict:
    """Mean r² by lag on the packed matrix (popcounts of ANDed words).

    Anchors are ``n_anchors`` random loci with a valid column; lags on a grid (every lag up
    to 20, then ~40 log-spaced lags) up to ``min(2000, L − 1)``. The background is the
    independence expectation ``1/M``. ``decay_length`` is the first lag at which the
    3-point moving average of mean r² is within 2 standard errors of the background (or
    ``max_lag`` with ``reached=False``).
    """
    L, M = int(ds.L), int(ds.M)
    max_lag = min(2000, L - 1) if max_lag is None else min(int(max_lag), L - 1)
    lags = _lag_grid(max_lag)
    bg = 1.0 / M
    if lags.size == 0:
        return dict(lags=[], r2=[], se=[], n_pairs=[], background=bg, decay_length=0,
                    reached=False)
    col, ok = _locus_columns(ds)
    words = np.asarray(ds.words)[:, : (M + 63) // 64]
    p = np.asarray(ds.col_freq, dtype=np.float64)
    pres = None
    if getattr(ds, "presence", None) is not None:
        # M7.3 complete-case data: r² over the samples present at both loci of each pair
        pres = np.asarray(ds.presence.words)[:, : (M + 63) // 64]
        npres = np.asarray(ds.n_present, dtype=np.float64)
        bg = 1.0 / max(float(np.median(npres[npres > 0])) if np.any(npres > 0) else 1.0, 1.0)
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(ok)
    anchors = np.sort(rng.choice(cand, size=min(n_anchors, cand.size), replace=False))
    r2m, se, npair = [], [], []
    for d in lags:
        a = anchors[anchors + d < L]
        a = a[ok[a + d]]
        if a.size == 0:
            r2m.append(np.nan), se.append(np.nan), npair.append(0)
            continue
        ca, cb = col[a], col[a + d]
        n11 = np.bitwise_count(words[ca] & words[cb]).sum(axis=1).astype(np.float64)
        if pres is None:
            pa, pb = p[ca], p[cb]
            D = n11 / M - pa * pb
        else:
            pab = pres[a] & pres[a + d]
            nn = np.maximum(np.bitwise_count(pab).sum(axis=1).astype(np.float64), 1.0)
            pa = np.bitwise_count(words[ca] & pab).sum(axis=1) / nn
            pb = np.bitwise_count(words[cb] & pab).sum(axis=1) / nn
            D = n11 / nn - pa * pb
        den = pa * (1 - pa) * pb * (1 - pb)
        r2 = np.where(den > 0, D * D / np.where(den > 0, den, 1.0), 0.0)
        r2m.append(float(r2.mean()))
        se.append(float(r2.std(ddof=1) / math.sqrt(r2.size)) if r2.size > 1 else np.nan)
        npair.append(int(r2.size))
    r2m = np.asarray(r2m)
    se = np.asarray(se)
    sm = np.convolve(np.nan_to_num(r2m, nan=bg), np.ones(3) / 3, mode="same")
    sm[0] = np.nan_to_num(r2m[0], nan=bg) if r2m.size else bg
    if r2m.size > 1:
        sm[-1] = np.nanmean(r2m[-2:])
    thr = bg + 2.0 * np.nan_to_num(se, nan=0.0)
    within = np.flatnonzero(sm <= thr)
    reached = within.size > 0
    decay = int(lags[within[0]]) if reached else int(max_lag)
    return dict(lags=lags.tolist(), r2=r2m.tolist(), se=se.tolist(), n_pairs=npair,
                background=bg, decay_length=decay, reached=bool(reached))


def _decay_point(lags, r2m, se, bg, max_lag) -> tuple[int, bool]:
    """The detection rule of :func:`ld_decay` (3-point moving average within background +
    2 SE) for a curve with a per-lag background ``bg`` (scalar or array)."""
    r2m = np.asarray(r2m, dtype=np.float64)
    se = np.asarray(se, dtype=np.float64)
    bg = np.broadcast_to(np.asarray(bg, dtype=np.float64), r2m.shape)
    if r2m.size == 0:
        return 0, False
    fill = np.where(np.isfinite(r2m), r2m, bg)
    sm = np.convolve(fill, np.ones(3) / 3, mode="same")
    sm[0] = fill[0]
    if r2m.size > 1:
        sm[-1] = np.nanmean(fill[-2:])
    thr = bg + 2.0 * np.nan_to_num(se, nan=0.0)
    within = np.flatnonzero(sm <= thr)
    if within.size:
        return int(lags[within[0]]), True
    return int(max_lag), False


def _sample_mask_words(mask: np.ndarray, n_words: int) -> np.ndarray:
    """Packed uint64 words (bit i = sample i) of a boolean sample mask."""
    b = np.packbits(np.asarray(mask, dtype=bool), bitorder="little")
    out = np.zeros(n_words * 8, dtype=np.uint8)
    out[: b.size] = b
    return out.view(np.uint64)


def ld_decay_within_strata(ds, strata, *, min_stratum_size: int | None = None,
                           max_lag: int | None = None, n_anchors: int = 400,
                           seed=0) -> dict:
    """LD decay *within* sample strata (M8b): the decay length that matters for scans run
    with ``strata=`` (the common-effect statistic compares samples only within a stratum, so
    allele-frequency differences between strata no longer look like LD, but LD within each
    stratum does).

    Same anchors, lags and detection rule as :func:`ld_decay`. Per counted stratum ``s``
    (``M_s >= min_stratum_size``), r² at each anchor pair is computed from the stratum's
    own haplotype and allele frequencies over the pairs polymorphic in ``s`` (background
    ``1 / M_s``). Strata are combined with weights ``M_s`` per informative pair: the
    combined curve is ``Σ_s M_s Σ_pairs r²_s / Σ_s M_s n_s`` with background
    ``Σ_s n_s / Σ_s M_s n_s`` and the SE of that weighted mean; ``decay_length`` is where it
    reaches its background. Size weights mirror the common-effect statistic, whose
    per-stratum contributions carry information in proportion to the stratum's size, so a
    residual association between two sites reaches the stratified test as the size-weighted
    within-stratum association. Each stratum's own decay is reported too
    (``per_stratum``; ``max_stratum_decay`` is the conservative alternative).

    ``strata``: per-sample labels or a :class:`hgsse.strata.SampleStrata`.
    """
    from .strata import DEFAULT_MIN_STRATUM_SIZE, SampleStrata, encode_labels

    L, M = int(ds.L), int(ds.M)
    if isinstance(strata, SampleStrata):
        codes, names = np.asarray(strata.codes), np.asarray(strata.names)
        mss = strata.min_stratum_size if min_stratum_size is None else int(min_stratum_size)
    else:
        codes, names = encode_labels(strata, M)
        mss = DEFAULT_MIN_STRATUM_SIZE if min_stratum_size is None else int(min_stratum_size)
    codes = np.asarray(codes)
    if codes.shape[0] != M:
        raise ValueError(f"strata have {codes.shape[0]} samples, the dataset has M = {M}")
    max_lag = min(2000, L - 1) if max_lag is None else min(int(max_lag), L - 1)
    lags = _lag_grid(max_lag)
    sizes = np.bincount(codes, minlength=len(names))
    counted = [s for s in range(len(names)) if sizes[s] > 0 and sizes[s] >= mss]
    nw = (M + 63) // 64
    base = dict(lags=lags.tolist(), rule="size-weighted (M_s per informative pair)",
                min_stratum_size=int(mss), n_counted=len(counted))
    if lags.size == 0 or not counted:
        return dict(base, r2=[], se=[], background=[], decay_length=0, reached=False,
                    per_stratum=[], max_stratum_decay=0)
    col, ok = _locus_columns(ds)
    words = np.asarray(ds.words)[:, :nw]
    pres = None
    if getattr(ds, "presence", None) is not None:
        pres = np.asarray(ds.presence.words)[:, :nw]
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(ok)
    anchors = np.sort(rng.choice(cand, size=min(n_anchors, cand.size), replace=False))
    masks = {s: _sample_mask_words(codes == s, nw) for s in counted}
    per = {s: dict(r2=[], se=[], n=[]) for s in counted}
    comb_r2, comb_se, comb_bg, comb_n = [], [], [], []
    pc = lambda x: np.bitwise_count(x).sum(axis=1).astype(np.float64)  # noqa: E731
    for d in lags:
        a = anchors[anchors + d < L]
        a = a[ok[a + d]]
        vals, wts, bgs = [], [], []
        for s in counted:
            if a.size == 0:
                per[s]["r2"].append(np.nan), per[s]["se"].append(np.nan), per[s]["n"].append(0)
                continue
            ca, cb = col[a], col[a + d]
            m = masks[s][None, :]
            if pres is not None:
                m = m & pres[a] & pres[a + d]
            nn = pc(np.broadcast_to(m, (a.size, nw)))
            wa, wb = words[ca] & m, words[cb] & m
            nns = np.maximum(nn, 1.0)
            pa, pb = pc(wa) / nns, pc(wb) / nns
            D = pc(wa & wb) / nns - pa * pb
            den = pa * (1 - pa) * pb * (1 - pb)
            inf = (den > 0) & (nn >= 2)
            r2 = D[inf] ** 2 / den[inf]
            n_s = int(inf.sum())
            per[s]["n"].append(n_s)
            per[s]["r2"].append(float(r2.mean()) if n_s else np.nan)
            per[s]["se"].append(float(r2.std(ddof=1) / math.sqrt(n_s)) if n_s > 1 else np.nan)
            if n_s:
                Ms = float(np.median(nn[inf]))
                vals.append(r2)
                wts.append(np.full(n_s, Ms))
                bgs.append(np.full(n_s, 1.0 / Ms))
        if vals:
            v, w, b = np.concatenate(vals), np.concatenate(wts), np.concatenate(bgs)
            W = w.sum()
            mu = float((w * v).sum() / W)
            comb_r2.append(mu)
            comb_bg.append(float((w * b).sum() / W))
            comb_se.append(float(math.sqrt((w ** 2 * (v - mu) ** 2).sum()) / W)
                           if v.size > 1 else np.nan)
            comb_n.append(int(v.size))
        else:
            comb_r2.append(np.nan), comb_bg.append(np.nan), comb_se.append(np.nan)
            comb_n.append(0)
    bg = np.asarray(comb_bg, dtype=np.float64)
    bg = np.where(np.isfinite(bg), bg, np.nanmean(bg) if np.isfinite(bg).any() else 1.0 / M)
    decay, reached = _decay_point(lags, comb_r2, comb_se, bg, max_lag)
    per_out = []
    for s in counted:
        ds_, rs_ = _decay_point(lags, per[s]["r2"], per[s]["se"], 1.0 / sizes[s], max_lag)
        per_out.append(dict(name=str(names[s]), size=int(sizes[s]), decay_length=ds_,
                            reached=rs_))
    return dict(base, r2=comb_r2, se=comb_se, background=bg.tolist(), n_pairs=comb_n,
                decay_length=int(decay), reached=bool(reached), per_stratum=per_out,
                max_stratum_decay=int(max(p["decay_length"] for p in per_out)))


# ---------------------------------------------------------------------------
# Throughput micro-benchmark
# ---------------------------------------------------------------------------
_THROUGHPUT_CACHE: dict = {}
_GPU_WARM = None       # time.monotonic() of the last GPU warm-up or benchmark scan
_GPU_COOL_SECONDS = 5.0  # GPU idle longer than this: clocks may have dropped, warm again

#: GPU calibration geometry per k: window widths with many patterns per anchor (so a scan
#: of ~1e9 candidates needs few loci) and partly filled last-site groups like real windows.
_GPU_W = {2: 4000, 3: 92, 4: 31, 5: 20, 6: 16}
#: Dense staging matrix limit (bytes) of the GPU calibration data.
_GPU_MAX_CELLS = 250_000_000


def _random_bits(M: int, L: int, seed: int):
    """Packed random binary matrix (frequency 0.5 or 0.25 by column), cheap to generate."""
    from ._native import core
    rng = np.random.default_rng(seed)
    nb = (L + 7) // 8
    X = np.unpackbits(rng.integers(0, 256, size=(M, nb), dtype=np.uint8), axis=1)[:, :L]
    Y = np.unpackbits(rng.integers(0, 256, size=(M, nb), dtype=np.uint8), axis=1)[:, :L]
    X[:, 1::2] &= Y[:, 1::2]
    del Y
    return core().BitMatrix(np.ascontiguousarray(X))


def _gpu_warm_up(seconds: float = 1.0) -> None:
    """Run small GPU scans for ``seconds`` unless the GPU was busy benchmarking within the
    last ``_GPU_COOL_SECONDS`` (GPU clocks ramp up from idle; an unwarmed first scan is
    several times slower, and clocks drop again after a few idle seconds)."""
    global _GPU_WARM
    if _GPU_WARM is not None and time.monotonic() - _GPU_WARM < _GPU_COOL_SECONDS:
        return
    from .scan_cuda import scan_bits_cuda
    from .topology import Topology
    bits = _random_bits(1024, 20_000, seed=99)
    topo = Topology.window(4, 12)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        scan_bits_cuda(bits, 1, None, topo, metric="g2", top_k=10)
    _GPU_WARM = time.monotonic()


def _throughput_cuda(k: int, M: int, metric: str, n_threads, histogram: bool,
                     target_seconds: float) -> float:
    from .scan import scan_bits
    from .topology import Topology

    _gpu_warm_up()
    W = _GPU_W[k]
    topo = Topology.window(k, W)
    per_anchor = max(1, topo.count(W + 1, 1))
    L_max = max(W + 2, _GPU_MAX_CELLS // max(M, 1))

    def run(L):
        bits = _random_bits(M, L, seed=12345 + L)
        r = scan_bits(bits, 1, None, topo, metric=metric, top_k=100, histogram=histogram,
                      device="cuda", n_threads=n_threads)
        return r.n_evaluated, r.seconds

    # Grow from a pilot of ~1e8 candidates until one scan takes about target_seconds (or
    # the staging limit is reached). The rate is end-to-end (upload, all launches, host
    # rescoring), as for a real scan.
    L = int(min(L_max, max(W + 2, 1e8 / per_anchor)))
    global _GPU_WARM
    while True:
        n, dt = run(L)
        _GPU_WARM = time.monotonic()
        if dt >= 0.5 * target_seconds or L >= L_max:
            return n / max(dt, 1e-9)
        L = int(min(L_max, L * min(16.0, max(2.0, target_seconds / max(dt, 1e-4)))))


def throughput(k: int, *, M: int, metric: str = "g2", device: str = "cpu",
               n_threads: int | None = None, histogram: bool = True,
               min_seconds: float = 0.05, target_seconds: float = 0.5,
               complete_case: bool = False) -> float:
    """Candidate evaluations per second for order ``k`` at sample size ``M`` on ``device``,
    measured with a window scan on random data (cached per (device, k, metric, M, threads,
    histogram)). Multiply by M for sample-tuples/s.

    CPU: scans growing in size until one takes ``min_seconds`` (the CPU rate is steady
    after a few milliseconds). CUDA: a one-off warm-up of about 1 s per process, a pilot
    scan, then one scan sized to take about ``target_seconds`` (at least ~1e8 candidates;
    short GPU scans are dominated by launch ramp-up and threshold settling and under-report
    the rate). The CUDA figure is the end-to-end rate of a large window scan; scans with
    narrow windows (few patterns per anchor) or very few candidates run slower.

    ``complete_case=True`` (M7.3, CPU only) measures complete-case counting (a presence
    matrix with 10 % missing entries) instead.
    """
    from ._native import core
    from .scan import scan_bits
    from .topology import Topology

    key = (device, int(k), metric, int(M), n_threads, bool(histogram))
    if complete_case:
        key = key + ("complete_case",)
    if key in _THROUGHPUT_CACHE:
        return _THROUGHPUT_CACHE[key]
    if device == "cuda":
        rate = _throughput_cuda(int(k), int(M), metric, n_threads, bool(histogram),
                                float(target_seconds))
        _THROUGHPUT_CACHE[key] = float(rate)
        return float(rate)
    rng = np.random.default_rng(12345)
    W = {2: 40, 3: 16, 4: 12, 5: 10, 6: 10}[int(k)]
    topo = Topology.window(int(k), W)
    per_anchor = max(1, topo.count(W + 1, 1))
    L = max(64, W + 2)
    rate = None
    for _ in range(12):
        X = (rng.random((int(M), L)) < 0.3).astype(np.uint8)
        cc_kw = {}
        if complete_case:
            P = (rng.random((int(M), L)) < 0.9).astype(np.uint8)
            X &= P
            cc_kw = dict(presence=core().BitMatrix(P))
        bits = core().BitMatrix(X)
        t0 = time.perf_counter()
        r = scan_bits(bits, 1, None, topo, metric=metric, top_k=10, histogram=histogram,
                      device=device, n_threads=n_threads, **cc_kw)
        dt = time.perf_counter() - t0
        rate = r.n_evaluated / max(dt, 1e-9)
        if dt >= min_seconds or L * per_anchor > 5e7:
            break
        L = int(L * min(8.0, max(2.0, 1.5 * min_seconds / max(dt, 1e-4))))
    _THROUGHPUT_CACHE[key] = float(rate)
    return float(rate)


# ---------------------------------------------------------------------------
# Profiles and portfolio
# ---------------------------------------------------------------------------
_PROFILE_FIELDS = ("name", "family", "k", "params", "metric", "histogram", "reduction",
                   "candidates", "rank_space", "span_reach", "z_threshold", "eps_detectable",
                   "maf_median", "maf_p10", "min_cell_median", "min_cell_p10", "underpowered",
                   "underpowered_p10", "est_seconds", "alpha", "L", "c", "M", "device",
                   "device_reason", "count", "n_tests", "n_testable", "n_testable_lo",
                   "n_testable_hi", "testable_fraction", "testable_fraction_lo",
                   "testable_fraction_hi", "n_preflight", "min_cell_sampled_median",
                   "min_cell_sampled_p10")
_PROFILE_NAN_FIELDS = ("z_threshold", "eps_detectable", "maf_median", "maf_p10",
                       "min_cell_median", "min_cell_p10", "est_seconds", "n_tests",
                       "n_testable", "n_testable_lo", "n_testable_hi", "testable_fraction",
                       "testable_fraction_lo", "testable_fraction_hi",
                       "min_cell_sampled_median", "min_cell_sampled_p10")
_PROFILE_FIELDS += ("sparse_strata_fraction",)  # M11
_PROFILE_NAN_FIELDS += ("sparse_strata_fraction",)


@dataclass
class Profile:
    """One scan configuration. ``params`` are the keyword arguments of the
    ``Topology.<family>`` builder. ``candidates`` is ``Topology.count(L, c)`` — exactly
    ``scan().n_evaluated + scan().n_skipped_invalid`` (in-bounds candidates; holes of the
    rank space excluded, ``rank_space`` includes them). The Bonferroni threshold
    ``z_threshold`` and ``eps_detectable`` use ``n_tests``: the pre-flight estimate of the
    testable count (``count="testable"``, default; ``n_testable`` with its interval
    ``n_testable_lo`` / ``_hi``, and ``testable_fraction`` = estimated ``n_testable /
    n_evaluated`` with its interval), the estimated ``n_evaluated``
    (``count="evaluated"``) or ``candidates`` (``count="candidates"``: no pre-flight, the
    rule before M7.11). ``min_cell_sampled_*``: smallest cell of the sampled testable
    tables (median, 10th percentile); ``n_preflight``: candidates scored by the pre-flight.
    ``device`` is the device the profile was calibrated for (``est_seconds`` is on it);
    ``hgsse.scan(ds, profile=p)`` with the default ``device="auto"`` runs it there (an
    explicit ``device=`` overrides it). None (profiles from older JSON): the auto rule."""

    name: str
    family: str
    k: int
    params: dict
    metric: str = "g2"
    histogram: bool = True
    reduction: str | None = None
    candidates: int = 0
    rank_space: int = 0
    span_reach: int = 0
    z_threshold: float = float("nan")
    eps_detectable: float = float("nan")
    maf_median: float = float("nan")
    maf_p10: float = float("nan")
    min_cell_median: float = float("nan")
    min_cell_p10: float = float("nan")
    underpowered: bool = False
    underpowered_p10: bool = False
    est_seconds: float = float("nan")
    alpha: float = 0.05
    L: int = 0
    c: int = 1
    M: int = 0
    device: str | None = None
    device_reason: str | None = None
    count: str | None = None
    n_tests: float = float("nan")
    n_testable: float = float("nan")
    n_testable_lo: float = float("nan")
    n_testable_hi: float = float("nan")
    testable_fraction: float = float("nan")
    testable_fraction_lo: float = float("nan")
    testable_fraction_hi: float = float("nan")
    n_preflight: int = 0
    min_cell_sampled_median: float = float("nan")
    min_cell_sampled_p10: float = float("nan")
    sparse_strata_fraction: float = float("nan")  # M11: pre-flight share, strata only

    def topology(self):
        from .topology import Topology
        builder = {"window": Topology.window, "split": Topology.split,
                   "dilated": Topology.dilated}[self.family]
        kw = dict(self.params)
        if "blocks" in kw:
            kw["blocks"] = tuple(kw["blocks"])
        return builder(**kw)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["params"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.params.items()}
        return {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                for k, v in d.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "Profile":
        kw = {k: d[k] for k in _PROFILE_FIELDS if k in d}
        for f in _PROFILE_NAN_FIELDS:
            if f in kw and kw[f] is None:
                kw[f] = float("nan")
        return cls(**kw)

    @classmethod
    def coerce(cls, obj) -> "Profile":
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, dict):
            return cls.from_dict(obj)
        if isinstance(obj, str):
            return cls.from_dict(json.loads(obj))
        raise TypeError("profile must be a Profile, its dict or JSON form")


@dataclass
class Portfolio:
    """Output of :func:`auto_tune`: ``dataset_summary``, ``ld`` (decay curve),
    ``throughput`` (evaluations/s per k), and named ``profiles``. ``portfolio[name]``
    returns a :class:`Profile`, accepted by ``hgsse.scan(ds, profile=...)``.
    ``testable_by_order`` (M7.11): per order k, the pre-flight of the order's largest
    affordable configuration (``config``, ``n_candidates``, ``n_testable`` with
    ``n_testable_lo`` / ``_hi``, ``fraction`` with ``fraction_lo`` / ``_hi``,
    ``min_cell_median``, ...); ``count``: the Bonferroni count of the power figures;
    ``preflight_seconds``: total cost of the pre-flight samples."""

    dataset_summary: dict
    ld: dict
    profiles: list
    budget_seconds: float
    device: str
    metric: str
    throughput: dict
    n_considered: int = 0
    notes: list = field(default_factory=list)
    tune_seconds: float = 0.0
    throughput_by_device: dict = field(default_factory=dict)
    testable_by_order: dict = field(default_factory=dict)
    count: str = "candidates"
    preflight_seconds: float = 0.0

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.profiles]

    def __getitem__(self, name: str) -> Profile:
        for p in self.profiles:
            if p.name == name:
                return p
        raise KeyError(f"no profile {name!r}; available: {self.names}")

    def __contains__(self, name) -> bool:
        return name in self.names

    def __iter__(self):
        return iter(self.profiles)

    def __len__(self) -> int:
        return len(self.profiles)

    def to_dict(self) -> dict:
        return dict(dataset_summary=self.dataset_summary, ld=self.ld,
                    recommended_profiles=[p.to_dict() for p in self.profiles],
                    budget_seconds=self.budget_seconds, device=self.device,
                    metric=self.metric,
                    throughput={str(k): v for k, v in self.throughput.items()},
                    n_considered=self.n_considered, notes=list(self.notes),
                    tune_seconds=self.tune_seconds,
                    throughput_by_device={d: {str(k): v for k, v in r.items()}
                                          for d, r in self.throughput_by_device.items()},
                    testable_by_order={str(k): v for k, v in self.testable_by_order.items()},
                    count=self.count, preflight_seconds=self.preflight_seconds)

    def to_json(self, **kwargs) -> str:
        kwargs.setdefault("indent", 2)
        return json.dumps(_finite(self.to_dict()), **kwargs)

    @classmethod
    def from_json(cls, s: str) -> "Portfolio":
        d = json.loads(s)
        return cls(dataset_summary=d["dataset_summary"], ld=d["ld"],
                   profiles=[Profile.from_dict(p) for p in d["recommended_profiles"]],
                   budget_seconds=d["budget_seconds"], device=d["device"], metric=d["metric"],
                   throughput={int(k): v for k, v in d["throughput"].items()},
                   n_considered=d.get("n_considered", 0), notes=d.get("notes", []),
                   tune_seconds=d.get("tune_seconds", 0.0),
                   throughput_by_device={dv: {int(k): v for k, v in r.items()} for dv, r in
                                         d.get("throughput_by_device", {}).items()},
                   testable_by_order={int(k): v for k, v in
                                      d.get("testable_by_order", {}).items()},
                   count=d.get("count", "candidates"),
                   preflight_seconds=d.get("preflight_seconds", 0.0))

    def summary(self) -> str:
        ds = self.dataset_summary
        lines = [
            f"HGSSE portfolio ({self.device}, metric={self.metric}, budget "
            f"{self.budget_seconds / 60:.3g} min, tuned in {self.tune_seconds:.2f} s)",
            f"  dataset: M={ds['M']} L={ds['L']} c={ds['c']} valid cols={ds['n_valid_cols']} "
            f"alphabet={ds['alphabet']} reduction={ds['reduction']} "
            f"MAF median={ds['maf_median']:.3f} p10={ds['maf_p10']:.3f} "
            f"missing={ds['missing_rate']:.3g}",
            f"  LD decay length: {self.ld['decay_length']}"
            f"{'' if self.ld.get('reached') else ' (background not reached)'}",
            *([f"  throughput (evals/s): " + ", ".join(
                f"k={k}: {v:.3g}" for k, v in sorted(self.throughput.items()))]
              if not self.throughput_by_device else
              [f"  throughput on {dv} (evals/s): " + ", ".join(
                  f"k={k}: {v:.3g}" for k, v in sorted(r.items()))
               for dv, r in self.throughput_by_device.items()]),
        ]
        if self.testable_by_order:
            lines.append(f"  testable candidates per order (pre-flight, "
                         f"{self.preflight_seconds:.2f} s; power counts {self.count}):")
            for k, r in sorted(self.testable_by_order.items()):
                ci = (" (exact)" if r.get("exact") else
                      f" [{_fmt(r['n_testable_lo'])}, {_fmt(r['n_testable_hi'])}]")
                lines.append(
                    f"    k={k}: {r['n_candidates']:,d} candidates, testable "
                    f"{_fmt(r['n_testable'])}{ci}, fraction {r['fraction']:.3f} "
                    f"[{r['fraction_lo']:.3f}, {r['fraction_hi']:.3f}], median smallest "
                    f"testable cell {r['min_cell_median']:.3g} ({r['config']})")
        lines += [
            f"  {len(self.profiles)} profiles (Pareto front of {self.n_considered} "
            f"configurations considered):",
            f"    {'name':34s} {'k':>2s} {'candidates':>14s} {'testable':>10s} {'frac':>5s} "
            f"{'reach':>6s} {'z_C':>6s} "
            f"{'eps':>6s} {'mincell':>8s} {'p10cell':>8s} {'est s':>8s} {'device':>6s}",
        ]
        for p in self.profiles:
            lines.append(
                f"    {p.name:34s} {p.k:2d} {p.candidates:14,d} {_fmt(p.n_testable):>10s} "
                f"{p.testable_fraction:5.2f} {p.span_reach:6d} "
                f"{p.z_threshold:6.2f} {p.eps_detectable:6.3f} {p.min_cell_median:8.1f} "
                f"{p.min_cell_p10:8.1f}{'*' if p.underpowered_p10 else ' '}"
                f"{p.est_seconds:8.3g} {p.device or '-':>6s}")
        if any(p.underpowered_p10 for p in self.profiles):
            lines.append("    * expected minimum cell < min_cell at the 10th-percentile MAF")
        for n in self.notes:
            lines.append(f"  note: {n}")
        return "\n".join(lines)

    def print_summary(self) -> None:
        print(self.summary())


def _fmt(x) -> str:
    """Compact count: 1.23e+09 above 10^7, else with thousands separators; '-' for NaN."""
    if x is None or not math.isfinite(float(x)):
        return "-"
    return f"{x:.3g}" if abs(x) >= 1e7 else f"{int(round(x)):,d}"


def _finite(x):
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, np.generic):
        return _finite(x.item())
    return x


# ---------------------------------------------------------------------------
# auto_tune
# ---------------------------------------------------------------------------
_W_GRID = (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500,
           750, 1000, 1500, 2000)
_SPLIT_SHAPES = {2: [(1, 1)], 3: [(2, 1), (1, 2)], 4: [(2, 2), (3, 1), (1, 3)],
                 5: [(3, 2), (2, 3)], 6: [(3, 3)]}
_INNER_W = (3, 5, 10, 15, 20, 30, 40)


def _candidate_configs(L: int, ks, decay: int, families,
                       split_shapes=None, dilated_decay: int | None = None
                       ) -> list[tuple[str, int, dict, int]]:
    """(family, k, params, span_reach) on the grid, filtered by the pattern-row limit.
    ``split_shapes``: block shapes for the split family (default: all of _SPLIT_SHAPES).
    ``decay`` sets the split ``gap_min``; ``dilated_decay`` (default ``decay``) the
    dilated stride option ``decay + 1``."""
    if dilated_decay is None:
        dilated_decay = decay
    from .topology import DEFAULT_MAX_PATTERN_ROWS as LIM
    out = []
    Lm = max(L - 1, 1)
    for k in ks:
        if "window" in families:
            for W in _W_GRID:
                if W < k - 1 or W > Lm:
                    continue
                if math.comb(W, k - 1) > LIM:
                    continue
                out.append(("window", k, dict(k=k, W=W, g_max=None), W))
        if "split" in families:
            gmin = max(1, int(decay) + 1)
            if gmin < Lm:
                shapes = _SPLIT_SHAPES.get(k, []) if split_shapes is None else \
                    [s for s in split_shapes if sum(s) == k]
                for shape in shapes:
                    for w in _INNER_W:
                        if w < max(shape) - 1 or w > Lm:
                            continue
                        if max(math.comb(w, b - 1) for b in shape) > LIM:
                            continue
                        out.append(("split", k, dict(blocks=tuple(shape), inner_w=w,
                                                     inner_g_max=None, gap_min=gmin,
                                                     gap_max=None), Lm))
        if "dilated" in families and k >= 3:
            for wl in (5, 10):
                for stride in sorted({max(wl + 1, int(dilated_decay) + 1), 50, 100}):
                    for wf in (500, 1000, 2000):
                        if wf > Lm or stride >= wf or stride <= wl:
                            continue
                        n_off = wl + len([m for m in range(stride, wf + 1, stride) if m > wl])
                        if math.comb(n_off, k - 1) > LIM:
                            continue
                        out.append(("dilated", k, dict(k=k, W_local=wl, stride=stride,
                                                       W_far=wf), wf))
    return out


def _profile_name(family: str, k: int, params: dict) -> str:
    if family == "window":
        return f"window_k{k}_W{params['W']}"
    if family == "split":
        b = "plus".join(str(x) for x in params["blocks"])
        return f"split_{b}_w{params['inner_w']}_gap{params['gap_min']}"
    return f"dilated_k{k}_W{params['W_local']}_s{params['stride']}_far{params['W_far']}"


def _pareto(profiles: list) -> list:
    """Non-dominated set: maximise k and span_reach, minimise eps_detectable."""
    keep = []
    for p in profiles:
        dominated = False
        for q in profiles:
            if q is p:
                continue
            ge = (q.k >= p.k and q.span_reach >= p.span_reach and
                  q.eps_detectable <= p.eps_detectable)
            gt = (q.k > p.k or q.span_reach > p.span_reach or
                  q.eps_detectable < p.eps_detectable)
            if ge and gt:
                dominated = True
                break
        if not dominated:
            keep.append(p)
    return keep


def auto_tune(ds, budget_minutes: float = 15.0, device: str = "auto",
              ks: Sequence[int] = (2, 3, 4, 5, 6), *, metric: str = "g2",
              alpha: float = 0.05, min_cell: float = DEFAULT_MIN_CELL,
              families: Sequence[str] = ("window", "split", "dilated"),
              max_lag: int | None = None, n_threads: int | None = None,
              benchmark: bool = True, seed=0, gpu_budget_minutes: float | None = None,
              histogram: bool = True, require_power: bool = True,
              split_shapes: Sequence[Sequence[int]] | None = None,
              duplicates: bool = True, count: str = "testable",
              n_preflight: int = DEFAULT_PREFLIGHT_SAMPLES,
              testable_warn: float = DEFAULT_TESTABLE_WARN, strata=None,
              min_stratum_size: int | None = None) -> Portfolio:
    """Pre-flight auto-tuner (spec §7).

    1. Dataset summary (M, L, c, valid columns, MAF distribution of valid columns, missing).
    2. LD decay (:func:`ld_decay`).
    3. Throughput per k on ``device`` (:func:`throughput`, cached; ``benchmark=False`` uses
       a fixed nominal 2·10⁷ evaluations/s on the CPU and 10⁹ on the GPU, scaled by
       1024/M). ``device="auto"`` (default) calibrates each profile on the device it will
       run on: the CPU rate is always measured; the GPU rate (when CUDA is usable and the
       data are not complete-case) only for orders whose largest configuration is within
       a factor 4 of the size rule :data:`hgsse.scan.AUTO_GPU_MIN_CANDIDATES`; each
       profile then takes the device with the smaller estimate (GPU estimate + 15 ms fixed
       cost; without a benchmark: the size rule) and stores it in ``Profile.device``
       (``hgsse.scan(ds, profile=p)`` runs it there). Complete-case data: CPU only.
    4. Grid of configurations (window W; split shapes with inner_w and ``gap_min`` beyond
       the LD decay length; dilated) for every ``k`` in ``ks``; exact candidate counts via
       ``Topology.count``; power per :func:`power`; estimated seconds = candidates / rate.
    5. Keep configurations within ``budget_minutes`` (per profile) that pass the power
       check (median-MAF expected minimum cell >= ``min_cell``; ``require_power=False``
       keeps them anyway, flagged); per (family, k, block shape) keep the one with the
       largest reach, then the most candidates (coverage); return, per family and block
       shape, the Pareto front over (k ↑, span reach ↑, detectable ε ↓). (Per family
       because a sparse dilated profile would otherwise dominate every dense window of
       smaller reach; per block shape (M8) because 2+2, 1+3 and 3+1 splits look for
       different interactions — before M8 a 2+2 profile was always dominated by the
       1+3 / 3+1 profiles of equal reach, which have fewer candidates.)

    ``split_shapes`` restricts the split family to the given block shapes (e.g.
    ``[(2, 2)]``); by default every shape on the grid is considered.

    To spend the budget on a *set* of scans tested at one family-wise level, use the
    budget allocator :func:`hgsse.allocator.allocate` (M8).

    ``gpu_budget_minutes`` is accepted as an alias of ``budget_minutes``.

    Pre-flight testable fraction (M7.11): for the deepest affordable configuration of every
    (family, k, block shape) — the candidates for the front — :func:`testable_fraction`
    scores ``n_preflight`` seeded random candidates (complete-case and ``strata`` as the
    scan would count them) and estimates ``n_testable`` with a Wilson interval. The
    Bonferroni count of the power figures (``z_threshold``, ``eps_detectable``) is
    ``count``: ``"testable"`` (default; the estimated ``n_testable``, the count of the
    scan's ``log10_p_exact_testable_bonf`` and of the allocator's default
    ``count="testable"``), ``"evaluated"`` (estimated ``n_evaluated``, the count of the
    scan's ``log10_p_bonf`` / ``log10_p_exact_bonf``) or ``"candidates"``
    (``Topology.count``, no pre-flight: the rule before M7.11). ``n_preflight=0`` also
    skips the pre-flight (then ``count`` falls back to ``"candidates"``). Per order the
    largest such configuration goes into ``Portfolio.testable_by_order``; an order whose
    estimated testable fraction is below ``testable_warn`` (default 0.10) gets a note and a
    :class:`PowerWarning` ("most candidates at k = 5 are not tests"). ``strata`` /
    ``min_stratum_size`` only change the pre-flight (an unidentifiable candidate is one
    with no informative stratum); throughput is measured unstratified (the allocator
    prices strata).

    Pre-flight lines in ``dataset_summary`` (and ``notes`` when they warn): the alphabet
    report (:meth:`hgsse.Dataset.alphabet_report`) and, with ``duplicates`` (default), the
    exact duplicate-row fraction (:meth:`hgsse.Dataset.duplicate_report`; one pass over the
    packed matrix), which warns above 5 % and more strongly above 20 % and names
    :func:`hgsse.samples.collapse_duplicates`.
    """
    from .hits import dataset_summary
    from .topology import Topology

    from . import scan_cuda
    from .scan import (AUTO_GPU_OVERHEAD_SECONDS, DEVICES, _auto_threshold,
                       gpu_expected_faster)

    t_start = time.perf_counter()
    if device not in DEVICES:
        raise ValueError(f"unknown device {device!r}; expected one of {DEVICES}")
    if count not in ("testable", "evaluated", "candidates"):
        raise ValueError("count must be 'testable', 'evaluated' or 'candidates'")
    n_preflight = int(n_preflight)
    if n_preflight <= 0:
        count = "candidates"
    if gpu_budget_minutes is not None:
        budget_minutes = gpu_budget_minutes
    budget = float(budget_minutes) * 60.0
    ks = [int(k) for k in ks]
    if any(k < 2 or k > 6 for k in ks):
        raise ValueError("ks must be in [2, 6]")
    M, L, c = int(ds.M), int(ds.L), int(ds.c)
    summ = dataset_summary(ds)
    valid = ds.col_valid.astype(bool)
    maf = np.minimum(ds.col_freq, 1.0 - ds.col_freq)[valid]
    summ["maf_p10"] = float(np.percentile(maf, 10)) if maf.size else float("nan")
    summ["maf_quartiles"] = ([float(x) for x in np.percentile(maf, [25, 50, 75])]
                             if maf.size else [])
    notes = []
    if getattr(ds, "symbol_counts", None) is not None and getattr(ds, "channel_map", None) is not None:
        arep = ds.alphabet_report()           # M7.4 pre-flight alphabet report
        summ["alphabet_report"] = arep.to_dict()
        if arep.warn:
            notes.append("alphabet: " + arep.message)
    if duplicates and hasattr(ds, "duplicate_report"):
        drep = ds.duplicate_report()          # M7.4b pre-flight duplicate-row line
        summ["duplicate_report"] = drep.to_dict()
        if drep.warn:
            notes.append(("duplicates (STRONG WARNING): " if drep.level == "strong"
                          else "duplicates: ") + drep.message)

    ld = ld_decay(ds, max_lag=max_lag, seed=seed)
    summ["linkage_decay_length"] = ld["decay_length"]
    decay = int(ld["decay_length"])

    cc = getattr(ds, "presence", None) is not None
    M_pow = M
    if cc:  # M7.3: complete-case data (CPU only); power from the per-locus present counts
        npres = np.asarray(ds.n_present)[valid.reshape(ds.L, c).any(axis=1)]
        M_pow = int(np.median(npres)) if npres.size else 0
        summ["complete_case"] = True
        summ["n_present_median"] = M_pow
        notes.append("complete-case data: power uses the median per-locus present count "
                     f"({M_pow}), an upper bound on a candidate's complete count; "
                     "throughput is the complete-case CPU rate")
        if device in ("cuda", "auto"):
            notes.append("complete-case counting runs on the CPU only: rates and scans use "
                         "device='cpu'")
            device = "cpu" if device == "cuda" else device
    requested = device
    cuda_ok = requested != "cpu" and not cc and bool(scan_cuda.cuda_usable())
    if requested == "auto" and not cuda_ok:
        auto_reason = "complete_case is CPU-only" if cc else "cuda unavailable"
    else:
        auto_reason = None
    rate_cache: dict = {}

    def rate(dev: str, k: int) -> float:
        key = (dev, k)
        if key not in rate_cache:
            if benchmark:
                rate_cache[key] = throughput(k, M=M, metric=metric, device=dev,
                                             n_threads=n_threads, histogram=histogram,
                                             complete_case=cc and dev == "cpu")
            elif dev == "cuda":
                rate_cache[key] = 1e9 * 1024.0 / max(M, 1)
            else:
                rate_cache[key] = (0.5 if cc else 1.0) * 2e7 * 1024.0 / max(M, 1)
        return rate_cache[key]

    primary = "cpu" if requested == "auto" else requested
    rates = {k: rate(primary, k) for k in ks}

    if split_shapes is not None:
        split_shapes = [tuple(int(b) for b in s) for s in split_shapes]
        if any(len(s) < 2 or len(s) > 3 or min(s) < 1 or sum(s) > 6 for s in split_shapes):
            raise ValueError("split_shapes: 2 or 3 blocks of size >= 1, total order <= 6")
    configs = _candidate_configs(L, ks, decay, set(families), split_shapes)
    counted = []
    for family, k, params, reach in configs:
        try:
            topo = {"window": Topology.window, "split": Topology.split,
                    "dilated": Topology.dilated}[family](**params)
        except ValueError:
            continue
        C = topo.count(L, c)
        if C == 0:
            continue
        try:
            rs = topo.rank_space_size(L, c)
        except OverflowError:
            continue
        counted.append((family, k, params, reach, C, rs))
    # device="auto": measure the GPU only for orders where it can matter
    gpu_ks = set()
    if requested == "auto" and cuda_ok:
        for k in ks:
            cmax = max((x[4] for x in counted if x[1] == k), default=0)
            if cmax >= 0.25 * _auto_threshold(k, histogram):
                gpu_ks.add(k)

    def choose(k: int, C: int) -> tuple[str, float, str]:
        if requested != "auto":
            return requested, C / rate(requested, k), "requested"
        if auto_reason is not None:
            return "cpu", C / rate("cpu", k), auto_reason
        t_cpu = C / rate("cpu", k)
        if benchmark:
            if k not in gpu_ks:
                return "cpu", t_cpu, (f"scan too small for GPU ({C:.3g} candidates; GPU not "
                                      "benchmarked at this order)")
            t_gpu = C / rate("cuda", k) + AUTO_GPU_OVERHEAD_SECONDS
            dev = "cuda" if t_gpu < t_cpu else "cpu"
            return dev, min(t_cpu, t_gpu), (f"tuned: est. {t_gpu:.3g} s on cuda vs "
                                            f"{t_cpu:.3g} s on cpu")
        faster, why = gpu_expected_faster(C, k, M=M, metric=metric, histogram=histogram,
                                          n_threads=n_threads)
        if faster:
            return "cuda", C / rate("cuda", k) + AUTO_GPU_OVERHEAD_SECONDS, why
        return "cpu", t_cpu, why

    feasible = []
    n_considered = 0
    for family, k, params, reach, C, rs in counted:
        n_considered += 1
        pw = power(M_pow, maf, k, C, alpha=alpha, min_cell=min_cell)
        dev, est, dev_reason = choose(k, C)
        if est > budget:
            continue
        if require_power and pw["underpowered"]:
            continue
        params = dict(params)
        if "blocks" in params:
            params["blocks"] = list(params["blocks"])
        feasible.append(Profile(
            name=_profile_name(family, k, params), family=family, k=k, params=params,
            metric=metric, histogram=histogram, reduction=ds.reduction, candidates=int(C),
            rank_space=int(rs), span_reach=int(reach), z_threshold=pw["z_threshold"],
            eps_detectable=pw["eps_detectable"], maf_median=pw["maf_median"],
            maf_p10=pw["maf_p10"], min_cell_median=pw["min_cell_median"],
            min_cell_p10=pw["min_cell_p10"], underpowered=pw["underpowered"],
            underpowered_p10=pw["underpowered_p10"], est_seconds=float(est), alpha=alpha,
            L=L, c=c, M=M, device=dev, device_reason=dev_reason))

    # Deepest affordable configuration per (family, k, block shape).
    best: dict = {}
    for p in feasible:
        key = (p.family, p.k, tuple(p.params.get("blocks", ())))
        cur = best.get(key)
        if cur is None or (p.span_reach, p.candidates) > (cur.span_reach, cur.candidates):
            best[key] = p

    # M7.11 pre-flight: testable fraction of each candidate for the front; power over the
    # Bonferroni count ``count`` (selection by depth above does not depend on it)
    testable_by_order: dict = {}
    preflight_seconds = 0.0
    ss = None
    if strata is not None and count != "candidates":
        from .calibrate import _resolve_sample_strata
        ss = _resolve_sample_strata(ds, strata, min_stratum_size, n_threads)
    for p in best.values():
        p.count = count
        if count == "candidates":
            p.n_tests = float(p.candidates)
            continue
        topo = p.topology()
        rng = np.random.default_rng(np.random.SeedSequence(
            _seed_ints((seed, p.k, zlib.crc32(p.name.encode())))))
        ps = _sample_testable(ds, topo, ss, n_preflight, rng, p.candidates, p.rank_space,
                              4 if n_threads is None else n_threads)
        preflight_seconds += ps["seconds"]
        est = TestableEstimate._from_sample(ps, topo, p.candidates,
                                            None if ss is None else int(ss.n_counted), cc)
        p.n_testable, p.n_testable_lo, p.n_testable_hi = (est.n_testable, est.n_testable_lo,
                                                          est.n_testable_hi)
        p.testable_fraction = est.fraction
        p.testable_fraction_lo, p.testable_fraction_hi = est.fraction_lo, est.fraction_hi
        p.n_preflight = est.n_samples
        p.min_cell_sampled_median = est.min_cell_median
        p.min_cell_sampled_p10 = est.min_cell_p10
        p.sparse_strata_fraction = est.sparse_strata_fraction
        p.n_tests = float(max(est.n_testable if count == "testable" else est.n_evaluated,
                              1.0))
        pw = power(M_pow, maf, p.k, int(math.ceil(p.n_tests)), alpha=alpha,
                   min_cell=min_cell)
        p.z_threshold, p.eps_detectable = pw["z_threshold"], pw["eps_detectable"]
        row = testable_by_order.get(p.k)
        if row is None or p.candidates > row["n_candidates"]:
            d = est.to_dict()
            d.update(config=p.name)
            d.pop("topology", None)
            testable_by_order[p.k] = d
    for k, r in sorted(testable_by_order.items()):
        if r["fraction"] < testable_warn:
            msg = (f"most candidates at k = {k} are not tests: estimated testable fraction "
                   f"{r['fraction']:.3f} ({100 * r['confidence']:.0f}% CI "
                   f"{r['fraction_lo']:.3f}-{r['fraction_hi']:.3f}; {r['config']}) is below "
                   f"{testable_warn:g}")
            notes.append("testable: " + msg)
            warnings.warn(msg, PowerWarning, stacklevel=2)
    # M8 (spec §17.1 item 6): dominance is judged within (family, block shape): 2+2, 1+3
    # and 3+1 splits look for different interactions and no longer eliminate one another
    front = []
    groups: dict = {}
    for p in best.values():
        groups.setdefault((p.family, tuple(p.params.get("blocks", ()))), []).append(p)
    for fam in families:
        for key in sorted(g for g in groups if g[0] == fam):
            front += _pareto(groups[key])
    front.sort(key=lambda p: (-p.k, p.family, -p.span_reach, p.name))

    if not front:
        notes.append("no configuration passes the power check within the budget; "
                     "consider a smaller k, a larger budget or require_power=False")
    under_k = [k for k in ks if expected_min_cell(M_pow, summ["maf_median"] or 0.0, k) < min_cell]
    if under_k:
        notes.append(f"orders {under_k} are underpowered at the median MAF "
                     f"(expected minimum cell < {min_cell})")
    if c > 1 and ds.alphabet.size > 2:
        notes.append("multi-channel (onehot) encoding: complement channels of biallelic "
                     "sites duplicate tests; reduction='major_minor' is lossless there")
    by_dev: dict = {}
    for (dv, k), r in sorted(rate_cache.items()):
        by_dev.setdefault(dv, {})[k] = r
    if requested == "auto" and auto_reason is not None:
        notes.append(f"device='auto': {auto_reason}; every profile runs on the CPU")
    return Portfolio(dataset_summary=summ, ld=ld, profiles=front, budget_seconds=budget,
                     device=requested, metric=metric, throughput=rates,
                     n_considered=n_considered, notes=notes,
                     tune_seconds=time.perf_counter() - t_start,
                     throughput_by_device=by_dev, testable_by_order=testable_by_order,
                     count=count, preflight_seconds=preflight_seconds)
