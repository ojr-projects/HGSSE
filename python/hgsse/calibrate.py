"""Calibration (spec §8): p-values, multiple testing, empirical and permutation nulls.

Contents
--------
* p-value utilities: :func:`log10_p_chi2_1` (vectorised χ²₁ survival in log10, stable for
  huge G²), :func:`bonferroni_log10`, :func:`bh_log10_tail` (Benjamini–Hochberg over a
  retained top tail with a known total count), :func:`bh_adjust` (plain BH on full arrays).
* Global empirical null from the scan histogram: :func:`lambda_from_histogram`
  (``lambda_gc = median(g2) / 0.4549``) and :func:`gc_adjust_log10_p`.
* Local empirical null ("k-twins", site-side): :class:`StrataSpec` and :class:`LocalNull`
  built from the engine's opt-in stratified histogram (region × MAF bin × span bin).
* Permutation null for multi-block topologies: :func:`block_permute_null` /
  :class:`PermutationNull` (eFDR for retained hits).
* Matched local background ("k-twins", target-side): :func:`twin_background` /
  :class:`TwinResult` — for each target tuple, ``n_twins`` shifted, frequency-matched
  control tuples scored with the same statistic; per-target and aggregate contrasts.

All p-values are carried as ``log10 p`` so values far below 1e-308 stay representable.

Histogram conventions (spec §12, :func:`hgsse.reference.hist_bin`): 582 bins ascending in
the value — underflow (``v <= -65536``), 50 negative tail bins, 480 linear bins of width
0.05 over ``[-12, 12)``, 50 positive tail bins with ``|v|`` edges 12, 14, 16, 20, 24, 28,
32, 40, ..., 65536, overflow (``v >= 65536``). For metric ``g2`` the value is the signed
score ``z = sign(delta) * sqrt(g2)``, so ``g2 = z**2`` and every quantile of g2 is the
square of the same quantile of ``|z|``. A quantile that falls in the overflow bin is only
known to be ``>= 65536`` (g2 ``>= 4.3e9``): lambdas computed from it are lower bounds and
are flagged ``censored``.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np
from scipy import special, stats

__all__ = [
    "CHI2_1_MEDIAN", "log10_p_chi2_1", "bonferroni_log10", "bh_log10_tail", "bh_adjust",
    "abs_z_counts", "hist_abs_z_quantile", "lambda_from_histogram", "gc_adjust_log10_p",
    "remove_unidentifiable",
    "StrataSpec", "LocalNull", "PermutationNull", "block_permute_null",
    "default_segment_length", "twin_background", "WIDEN_K2_TOLERANCE_TAIL", "TwinResult",
    "TwinSelectionWarning",
    "TwinTargetsWarning", "TwinShortfallWarning",
    "structure_report", "StructureReport", "sample_candidates", "relatedness_check",
]

#: Median of the χ²₁ distribution (``scipy.stats.chi2.ppf(0.5, 1)``), the "0.4549" of
#: genomic control.
CHI2_1_MEDIAN = float(stats.chi2.ppf(0.5, 1))
_LN10 = math.log(10.0)

_N_INNER = 480
_N_TAIL = 50
_N_BINS = _N_INNER + 2 * _N_TAIL + 2   # 582
_WIDTH = 0.05
_HALF = _N_INNER // 2  # inner bin index (0-based) of [0, 0.05)
#: Tail edges in |z| (12 .. 65536), as hgsse.reference.HIST_TAIL_EDGES.
_TAIL_EDGES = np.array([12.0, 14.0] + [float(n * 2 ** p) for p in range(2, 14)
                                       for n in range(4, 8)] + [65536.0])
#: Lower / upper |z| edges of the folded bins of :func:`abs_z_counts` (the last bin,
#: ``|z| >= 65536``, has no upper edge).
ABS_Z_LO = np.concatenate([_WIDTH * np.arange(_HALF), _TAIL_EDGES])
ABS_Z_HI = np.concatenate([_WIDTH * np.arange(1, _HALF + 1), _TAIL_EDGES[1:], [np.inf]])
#: |z| above which a quantile is censored (overflow bin).
HIST_Z_MAX = float(_TAIL_EDGES[-1])


# ---------------------------------------------------------------------------
# p-values and multiple testing
# ---------------------------------------------------------------------------
def log10_p_chi2_1(g2) -> np.ndarray:
    """``log10 P(χ²₁ >= g2)`` (vectorised), via ``p = 2 Φ(-sqrt(g2))`` and ``log_ndtr`` —
    the same formula as ``hgsse.reference.asymptotic_log10_p`` / the C++ function."""
    g = np.maximum(np.asarray(g2, dtype=np.float64), 0.0)
    lp = (math.log(2.0) + special.log_ndtr(-np.sqrt(g))) / _LN10
    return np.minimum(lp, 0.0)


def bonferroni_log10(log10_p, n_tests: int) -> np.ndarray:
    """Bonferroni-adjusted ``log10 p``: ``min(0, log10 p + log10 n)``."""
    if n_tests < 1:
        return np.zeros_like(np.asarray(log10_p, dtype=np.float64))
    return np.minimum(np.asarray(log10_p, dtype=np.float64) + math.log10(n_tests), 0.0)


def bh_log10_tail(log10_p, n_total: int, *, is_prefix: bool = True):
    """Benjamini–Hochberg adjusted values for a *retained tail* of ``n_total`` tests.

    Only the retained hits' p-values are known (the scan keeps its top-K); the other
    ``n_total - r`` candidates are known only by count.

    Let the retained p-values sorted ascending be ``p[1..r]`` (ranks ``i`` among
    themselves) and ``q~_i = min_{i<=l<=r} n p[l] / l`` (the BH step-up formula applied to
    the retained values with the true total ``n``).

    * ``q~_i`` is always a valid **upper bound** on the true BH adjusted value: every
      retained hit's true rank among all ``n`` candidates is ``>= i``, and BH's adjusted
      value is a minimum over terms ``n p_(j) / j`` that the retained terms dominate.
      Decisions ``q~ <= alpha`` are therefore always valid BH rejections.
    * If the retained set holds **every** candidate whose p-value is below the largest
      retained one (``is_prefix``; true for a ``g2`` scan with the asymptotic p-value,
      which is monotone in the scan score, ties included), the retained ranks are the true
      ranks and the true value is ``min(q~_i, T)`` with ``T = min_{j>r} n p_(j)/j >=
      p_(r+1) >= p[r]``. Hence ``q~_i`` is **exact** whenever ``q~_i <= p[r]``.
      Otherwise it is an upper bound (the true value lies in ``[p[r], q~_i]``).
    * For a scan by another metric (coinfo, parity) or for the exact conditional p-value
      (not monotone in g2) the prefix condition fails: pass ``is_prefix=False`` and treat
      every value as an upper bound.

    Returns ``(log10_q, exact)`` in the input order; ``exact`` is a bool array.
    """
    lp = np.asarray(log10_p, dtype=np.float64)
    r = lp.shape[0]
    if r == 0:
        return np.zeros(0), np.zeros(0, dtype=bool)
    if n_total < r:
        raise ValueError("n_total must be >= the number of retained p-values")
    order = np.argsort(lp, kind="stable")
    s = lp[order]
    ranks = np.arange(1, r + 1, dtype=np.float64)
    terms = s + math.log10(n_total) - np.log10(ranks)
    q_sorted = np.minimum.accumulate(terms[::-1])[::-1]
    q_sorted = np.minimum(q_sorted, 0.0)
    exact_sorted = (q_sorted <= s[-1]) if is_prefix else np.zeros(r, dtype=bool)
    if is_prefix and r == n_total:
        exact_sorted[:] = True
    q = np.empty(r)
    q[order] = q_sorted
    ex = np.empty(r, dtype=bool)
    ex[order] = exact_sorted
    return q, ex


def bh_adjust(p) -> np.ndarray:
    """Plain Benjamini–Hochberg adjusted p-values for a complete array of p-values."""
    p = np.asarray(p, dtype=np.float64)
    n = p.shape[0]
    if n == 0:
        return p.copy()
    order = np.argsort(p, kind="stable")
    s = p[order] * n / np.arange(1, n + 1)
    q_sorted = np.minimum(np.minimum.accumulate(s[::-1])[::-1], 1.0)
    q = np.empty(n)
    q[order] = q_sorted
    return q


# ---------------------------------------------------------------------------
# Histogram-based (global) empirical null
# ---------------------------------------------------------------------------
#: Histogram bin holding z = 0 (and every unidentifiable table).
ZERO_BIN = _N_TAIL + _HALF + 1


def remove_unidentifiable(hist, n_unidentifiable) -> np.ndarray:
    """Subtract unidentifiable-table counts (g2 = z = 0 by convention, not tests) from the
    z = 0 bin. ``n_unidentifiable`` broadcasts against ``hist[..., 0]``."""
    h = np.array(hist, dtype=np.int64, copy=True)
    u = np.asarray(n_unidentifiable, dtype=np.int64)
    if np.any(u > h[..., ZERO_BIN]):
        raise ValueError("more unidentifiable tables than entries in the z = 0 bin")
    h[..., ZERO_BIN] -= u
    return h


def abs_z_counts(hist) -> np.ndarray:
    """Fold signed-z histograms (last axis 582) into ``|z|`` counts: last axis 291 with
    entry ``j`` = ``|z| in [ABS_Z_LO[j], ABS_Z_HI[j])``: entries 0..239 the linear bins
    ``[0.05 j, 0.05 (j + 1))``, 240..289 the tail bins (12, 14, 16, 20, ..., 65536) and 290
    ``|z| >= 65536`` (under- plus overflow)."""
    h = np.asarray(hist, dtype=np.int64)
    if h.shape[-1] != _N_BINS:
        raise ValueError(f"expected {_N_BINS}-bin histograms on the last axis")
    inner = h[..., 1 + _N_TAIL:1 + _N_TAIL + _N_INNER]
    pos = inner[..., _HALF:]                 # z in [0.05 j, 0.05 (j+1))
    neg = inner[..., :_HALF][..., ::-1]      # z in [-0.05 (j+1), -0.05 j)
    tpos = h[..., 1 + _N_TAIL + _N_INNER:-1]  # tail j: z in [e_j, e_{j+1})
    tneg = h[..., 1:1 + _N_TAIL][..., ::-1]  # tail j: z in (-e_{j+1}, -e_j]
    out = np.empty(h.shape[:-1] + (_HALF + _N_TAIL + 1,), dtype=np.int64)
    out[..., :_HALF] = pos + neg
    out[..., _HALF:_HALF + _N_TAIL] = tpos + tneg
    out[..., -1] = h[..., 0] + h[..., -1]
    return out


def _quantile_from_abs_counts(a: np.ndarray, q: float):
    """|z| quantile(s) by linear interpolation inside the bin (last axis 291). Returns
    ``(values, censored)``; ``censored`` marks quantiles in the ``|z| >= 65536`` bin, whose
    value is reported as 65536 (a lower bound). Empty histograms give NaN (not censored)."""
    a = np.asarray(a, dtype=np.float64)
    n = a.sum(axis=-1)
    cum = np.cumsum(a, axis=-1)
    target = q * n
    nb = a.shape[-1]
    flat_cum = cum.reshape(-1, nb)
    flat_a = a.reshape(-1, nb)
    flat_t = np.atleast_1d(target).reshape(-1)
    out = np.full(flat_t.shape, np.nan)
    cens = np.zeros(flat_t.shape, dtype=bool)
    for i in range(flat_t.shape[0]):
        if flat_cum[i, -1] <= 0:
            continue
        j = int(np.searchsorted(flat_cum[i], flat_t[i], side="left"))
        if j >= nb - 1:           # in the overflow bin: only a lower bound is known
            out[i] = HIST_Z_MAX
            cens[i] = True
            continue
        before = flat_cum[i, j - 1] if j > 0 else 0.0
        frac = (flat_t[i] - before) / flat_a[i, j] if flat_a[i, j] > 0 else 0.0
        lo, hi = ABS_Z_LO[j], ABS_Z_HI[j]
        out[i] = lo + (hi - lo) * min(max(frac, 0.0), 1.0)
    return out.reshape(np.shape(target)), cens.reshape(np.shape(target))


def hist_abs_z_quantile(hist, q: float = 0.5, *, return_censored: bool = False):
    """Quantile ``q`` of ``|z|`` from signed-z histogram(s) (interpolated in the bin).
    With ``return_censored``, returns ``(value, censored)``: ``censored`` is True where the
    quantile lies in the overflow bin (value 65536 is then a lower bound)."""
    if not 0.0 < q < 1.0:
        raise ValueError("q must be in (0, 1)")
    v, c = _quantile_from_abs_counts(abs_z_counts(hist), q)
    return (v, c) if return_censored else v


def lambda_from_histogram(hist, quantile: float = 0.5, *, return_censored: bool = False):
    """Inflation factor from a signed-z (``g2``) histogram:
    ``lambda = Q_q(g2) / Q_q(χ²₁)``; at the default ``q = 0.5`` this is genomic control's
    ``median(g2) / 0.4549``. Higher ``q`` (e.g. 0.9, 0.99) measures inflation further into
    the tail. The quantile of ``g2`` is the square of the quantile of ``|z|``, interpolated
    linearly in ``|z|`` within its bin (0.05 wide below |z| = 12, 14–25 % wide in the tail
    bins up to 65536). Returns NaN for an empty histogram. With ``return_censored`` returns
    ``(lambda, censored)``; ``censored`` (the quantile lies at ``|z| >= 65536``) means the
    value is only a lower bound."""
    zq, cens = hist_abs_z_quantile(hist, quantile, return_censored=True)
    lam = zq ** 2 / float(stats.chi2.ppf(quantile, 1))
    return (lam, cens) if return_censored else lam


def gc_adjust_log10_p(g2, lam: float, *, clamp: bool = True) -> np.ndarray:
    """Genomic-control adjusted asymptotic ``log10 p``: ``χ²₁ survival of g2 / lambda``.
    With ``clamp`` (default) ``lambda < 1`` is treated as 1 (never makes p smaller)."""
    lam = float(lam)
    if not np.isfinite(lam) or lam <= 0:
        return log10_p_chi2_1(g2)
    if clamp:
        lam = max(lam, 1.0)
    return log10_p_chi2_1(np.asarray(g2, dtype=np.float64) / lam)


# ---------------------------------------------------------------------------
# Local empirical null ("k-twins", site-side)
# ---------------------------------------------------------------------------
@dataclass
class StrataSpec:
    """Stratification of candidates for the local empirical null.

    region_size : loci per region (bins of the first-block anchor locus). ``None``:
        ``ceil(L / max_regions)`` so there are at most ``max_regions`` regions.
    max_regions : used when ``region_size`` is None (default 200).
    maf_edges : inner edges of the MAF bins applied to each column's
        ``min(freq, 1 - freq)``; the candidate's bin is that of its minimum-MAF column.
        Default ``(0.1, 0.2, 0.3, 0.4)`` → 5 bins.
    span_edges : inner edges of span bins (``last locus - first locus``; geometry class).
        Default ``()`` (one span bin). Span is cheap (no extra counting) but for split
        topologies it mostly measures the outer gap.
    min_count : a stratum with fewer candidates is widened hierarchically:
        region×MAF×span → MAF×span (all regions) → MAF → global (default 1000).
    quantile : quantile of g2 used for each stratum's inflation factor (default 0.95; 0.5
        gives the genomic-control median, see :func:`lambda_from_histogram`). The default
        is a tail quantile because sparse-cell miscalibration of χ²₁ is not a pure scale
        change: on synthetic LD nulls with k = 4–5, M = 500 the median of g2 is inflated
        far more (lambda ≈ 1.4–2.4) than the 95th percentile, so median rescaling
        over-corrects (≈ 2–3 % rejections at nominal 5 %) while 95th-percentile rescaling
        lands at ≈ 5 % (see tests/test_calibrate.py).
    allow_deflation : if False (default) stratum lambdas below 1 are clamped to 1 when
        adjusting p-values (never makes a p-value smaller than the χ²₁ one).
    """

    region_size: int | None = None
    max_regions: int = 200
    maf_edges: Sequence[float] = (0.1, 0.2, 0.3, 0.4)
    span_edges: Sequence[int] = ()
    min_count: int = 1000
    quantile: float = 0.95
    allow_deflation: bool = False

    @classmethod
    def coerce(cls, obj) -> "StrataSpec":
        if obj is None or obj is True:
            return cls()
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, dict):
            return cls(**obj)
        raise TypeError("local_null must be True, a StrataSpec or a dict of its fields")

    def resolve(self, ds) -> dict:
        """Engine arguments for dataset ``ds``: region size, per-column MAF bins, etc."""
        L = int(ds.L)
        if self.region_size is None:
            rs = max(1, math.ceil(L / max(1, int(self.max_regions))))
        else:
            rs = int(self.region_size)
            if rs < 1:
                raise ValueError("region_size must be >= 1")
        edges = np.asarray(sorted(float(e) for e in self.maf_edges), dtype=np.float64)
        if edges.size > 254:
            raise ValueError("too many MAF bins")
        maf = np.minimum(ds.col_freq, 1.0 - ds.col_freq)
        col_bin = np.searchsorted(edges, maf, side="right").astype(np.uint8)
        span = [int(e) for e in self.span_edges]
        if any(b <= a for a, b in zip(span, span[1:])):
            raise ValueError("span_edges must be strictly ascending")
        return dict(region_size=rs, col_maf_bin=np.ascontiguousarray(col_bin),
                    n_maf_bins=int(edges.size + 1), span_edges=span,
                    maf_edges=edges.tolist())

    def to_dict(self) -> dict:
        d = asdict(self)
        d["maf_edges"] = [float(x) for x in self.maf_edges]
        d["span_edges"] = [int(x) for x in self.span_edges]
        return d


_LEVELS = ("region_maf_span", "maf_span", "maf", "global")


@dataclass
class LocalNull:
    """Stratified empirical null built from the engine's stratified histogram.

    **What it does.** Every evaluated candidate is counted in the signed-z histogram of its
    stratum: (region of its first-block anchor locus, MAF bin of its minimum-MAF column,
    span bin). Matched candidates in the same stratum are the "k-twins" — same geometry
    class, nearby loci, similar MAF — and the scan evaluates them anyway, so the null is
    nearly free. For each stratum an inflation factor ``lambda = Q_q(g2) / Q_q(χ²₁)`` is
    estimated (default ``q = 0.95``, see :class:`StrataSpec`; ``q = 0.5`` would be genomic
    control per stratum), widening hierarchically
    (region×MAF×span → MAF×span → MAF → global) while the stratum holds fewer than
    ``min_count`` candidates. A hit's local-null p-value is the χ²₁ tail at
    ``g2 / lambda_stratum``.

    **What it calibrates — and what it does not.** It calibrates the *spread* of regional
    or MAF-specific inflation (e.g. sparse-cell behaviour at low MAF, regional structure):
    the stratum's distribution is rescaled so its ``quantile`` matches χ²₁. Sample
    structure that inflates every region alike is rescaled too, but only in the bulk:
    tuples whose sites differ strongly between subpopulations keep an excess far in the
    tail (on synthetic 2-population mixtures the rescaled 5 % rejection rate is ≈ 5 % yet
    Bonferroni-level false positives remain at k = 2–3). Removing that needs sample-side
    control, which this module does not do. It does **not**
    estimate the bias of one particular tuple: a candidate whose own table is distorted
    (e.g. by a confounder affecting only those sites) is not corrected. An empirical tail
    estimate cannot place a hit at z ≈ 7 directly either — a stratum of 10⁴–10⁶ twins has
    essentially no mass that far out — hence the lambda-rescaling of the asymptotic
    p-value rather than an empirical tail probability.

    **Multi-block topologies.** The region is that of the *first* block's anchor; later
    blocks may lie anywhere, so the stratum does not match the background of the far
    blocks. Treat the local null of split topologies as first-block-regional only.

    **Unidentifiable tables** (both a +cell and a −cell empty; g2 = 0 by convention) are
    not tests: they are removed from every stratum before lambdas are estimated and are not
    counted in stratum sizes (``unidentifiable`` holds their per-stratum counts). Under
    strong LD with unequal frequencies (structural zeros) they can be the majority at
    k >= 4.

    **Clamp and censoring.** Stratum lambdas are kept unclamped (``stratum_table()``,
    per-hit ``lambda_local``); p-values use ``max(lambda, 1)`` unless
    ``spec.allow_deflation``, so deflation (lambda < 1) is visible but never makes a
    p-value smaller. A lambda whose quantile lies in the overflow bin (``|z| >= 65536``) is
    a lower bound and is flagged (``lambda_censored``, per-hit ``lambda_local_censored``).

    Attributes: ``hist`` (n_regions, n_maf, n_span, 582) int64 (as counted by the engine),
    ``unidentifiable`` (n_regions, n_maf, n_span), ``region_size``, ``maf_edges``,
    ``span_edges``, ``spec`` (:class:`StrataSpec`).
    """

    hist: np.ndarray
    region_size: int
    maf_edges: list
    span_edges: list
    spec: StrataSpec
    col_maf_bin: np.ndarray = field(repr=False, default=None)
    unidentifiable: np.ndarray | None = field(repr=False, default=None)

    def __post_init__(self):
        self.hist = np.asarray(self.hist, dtype=np.int64)
        if self.unidentifiable is None:
            self.unidentifiable = np.zeros(self.hist.shape[:3], dtype=np.int64)
        self.unidentifiable = np.asarray(self.unidentifiable, dtype=np.int64)
        h = remove_unidentifiable(self.hist, self.unidentifiable)
        q = float(self.spec.quantile)
        a = abs_z_counts(h)                              # (R, m, s, 241)
        lv = [a, a.sum(axis=0), a.sum(axis=(0, 2)), a.sum(axis=(0, 1, 2))]
        self._counts = [x.sum(axis=-1) for x in lv]
        chi_q = float(stats.chi2.ppf(q, 1))
        self._levels = lv
        qc = [_quantile_from_abs_counts(x, q) for x in lv]
        self._lams = [v ** 2 / chi_q for v, _ in qc]
        self._cens = [c for _, c in qc]

    # -- summaries -----------------------------------------------------------
    @property
    def n_regions(self) -> int:
        return int(self.hist.shape[0])

    @property
    def n_maf_bins(self) -> int:
        return int(self.hist.shape[1])

    @property
    def n_span_bins(self) -> int:
        return int(self.hist.shape[2])

    @property
    def lambda_global(self) -> float:
        return float(self._lams[3])

    @property
    def lambda_global_censored(self) -> bool:
        """True if :attr:`lambda_global` is only a lower bound (its quantile lies in the
        ``|z| >= 65536`` overflow bin)."""
        return bool(self._cens[3])

    def stratum_lambdas(self, quantile: float | None = None):
        """Per-stratum ``(lambda, censored)`` arrays of shape (n_regions, n_maf, n_span) at
        ``quantile`` (default ``spec.quantile``); lambda unclamped, NaN for empty strata."""
        q = float(self.spec.quantile if quantile is None else quantile)
        v, c = _quantile_from_abs_counts(self._levels[0], q)
        return v ** 2 / float(stats.chi2.ppf(q, 1)), c

    def clamp_lambda(self, lam) -> np.ndarray:
        """Lambda as used for p-values: non-finite or non-positive → 1, and clamped to
        >= 1 unless ``spec.allow_deflation``."""
        lam = np.asarray(lam, dtype=np.float64)
        lam = np.where(np.isfinite(lam) & (lam > 0), lam, 1.0)
        return lam if self.spec.allow_deflation else np.maximum(lam, 1.0)

    def stratum_table(self) -> dict:
        """Per (region, maf, span) stratum, as flat arrays: ``region``, ``maf_bin``,
        ``span_bin``, ``n`` (identifiable candidates), ``lambda`` (at ``spec.quantile``,
        **unclamped**: values below 1 show deflation; NaN when empty), ``lambda_censored``
        (lower bound: quantile in the overflow bin), ``lambda_used`` (as applied to p-values
        of hits whose stratum level is region×MAF×span: clamped to >= 1 unless
        ``spec.allow_deflation``), and ``lambda_q95`` / ``lambda_q95_censored`` (95th
        percentile, whatever ``spec.quantile`` is)."""
        R, m, s = self.hist.shape[:3]
        r_i, m_i, s_i = np.meshgrid(np.arange(R), np.arange(m), np.arange(s), indexing="ij")
        l95, c95 = self.stratum_lambdas(0.95)
        return dict(region=r_i.ravel(), maf_bin=m_i.ravel(), span_bin=s_i.ravel(),
                    n=self._counts[0].ravel(), **{"lambda": self._lams[0].ravel()},
                    lambda_censored=np.asarray(self._cens[0]).ravel(),
                    lambda_used=self.clamp_lambda(self._lams[0]).ravel(),
                    lambda_q95=l95.ravel(), lambda_q95_censored=c95.ravel())

    def lambda_by_maf(self) -> np.ndarray:
        """Inflation factor per MAF bin (pooled over regions and spans)."""
        return np.asarray(self._lams[2], dtype=np.float64)

    def count_by_maf(self) -> np.ndarray:
        return np.asarray(self._counts[2], dtype=np.int64)

    # -- assignment ------------------------------------------------------------
    def strata_of(self, loci, columns):
        """(region, maf_bin, span_bin) of candidates given (n, k) loci / columns."""
        loci = np.asarray(loci, dtype=np.int64)
        columns = np.asarray(columns, dtype=np.int64)
        region = loci[:, 0] // self.region_size
        mb = self.col_maf_bin[columns].min(axis=1).astype(np.int64)
        span = loci[:, -1] - loci[:, 0]
        sb = np.searchsorted(np.asarray(self.span_edges, dtype=np.int64), span, side="right")
        return region, mb, sb.astype(np.int64)

    def assign(self, loci, columns) -> dict:
        """Stratum, pooling level, stratum size and lambda of each candidate.

        ``level``: 0 = region×MAF×span, 1 = MAF×span, 2 = MAF, 3 = global (the first level
        holding at least ``min_count`` candidates; global is used regardless). ``lam`` is
        unclamped; ``censored`` marks lambdas that are lower bounds (overflow bin)."""
        region, mb, sb = self.strata_of(loci, columns)
        n = region.shape[0]
        lam = np.full(n, np.nan)
        cens = np.zeros(n, dtype=bool)
        cnt = np.zeros(n, dtype=np.int64)
        level = np.full(n, 3, dtype=np.int8)
        done = np.zeros(n, dtype=bool)
        idx = [(region, mb, sb), (mb, sb), (mb,), ()]
        mc = int(self.spec.min_count)
        for li in range(4):
            c_l = np.asarray(self._counts[li])[idx[li]] if li < 3 else np.full(n, int(self._counts[3]))
            l_l = np.asarray(self._lams[li])[idx[li]] if li < 3 else np.full(n, float(self._lams[3]))
            z_l = np.asarray(self._cens[li])[idx[li]] if li < 3 else np.full(n, bool(self._cens[3]))
            ok = (~done) & ((c_l >= mc) | (li == 3)) & np.isfinite(l_l)
            if li == 3:
                ok = ~done
            lam[ok] = l_l[ok]
            cens[ok] = z_l[ok]
            cnt[ok] = c_l[ok]
            level[ok] = li
            done |= ok
        return dict(region=region, maf_bin=mb, span_bin=sb, level=level, n=cnt, lam=lam,
                    censored=cens)

    def adjust_log10_p(self, g2, lam) -> np.ndarray:
        """Local-null ``log10 p``: χ²₁ tail at ``g2 / lambda`` (lambda clamped to >= 1
        unless ``spec.allow_deflation``)."""
        return log10_p_chi2_1(np.asarray(g2, dtype=np.float64) / self.clamp_lambda(lam))

    def describe(self) -> dict:
        """JSON-friendly summary (stored in Parquet metadata)."""
        lam_m = self.lambda_by_maf()
        return dict(spec=self.spec.to_dict(), region_size=int(self.region_size),
                    n_unidentifiable=int(self.unidentifiable.sum()),
                    n_regions=self.n_regions, n_maf_bins=self.n_maf_bins,
                    n_span_bins=self.n_span_bins, maf_edges=list(self.maf_edges),
                    span_edges=list(self.span_edges), lambda_global=_jnum(self.lambda_global),
                    lambda_global_censored=self.lambda_global_censored,
                    n_censored_strata=int(np.count_nonzero(self._cens[0])),
                    lambda_by_maf=[_jnum(x) for x in lam_m],
                    lambda_by_maf_censored=[bool(x) for x in np.ravel(self._cens[2])],
                    count_by_maf=[int(x) for x in self.count_by_maf()])


def _jnum(x):
    x = float(x)
    return x if math.isfinite(x) else None


# ---------------------------------------------------------------------------
# Permutation null (multi-block topologies only)
# ---------------------------------------------------------------------------
def default_segment_length(topology) -> int:
    """Segment length for :func:`block_permute_null`: the smallest outer ``gap_min`` of the
    topology, but at least ``max inner block span + 1`` so most blocks fit in one segment."""
    max_span = max(int(P[:, -1].max()) if P.shape[1] else 0 for P in topology.patterns)
    gmin = min(int(g[0]) for g in topology.gaps)
    return max(gmin, max_span + 1)


@dataclass
class PermutationNull:
    """Result of :func:`block_permute_null`.

    tails : list of descending score arrays, one per replicate (the null top tail)
    complete : per replicate, True if the tail holds *every* null candidate (top_k >= n)
    n_evaluated : candidates evaluated per replicate (same as the observed scan)
    histograms : per-replicate global histograms (or None)
    segment_length, n_permutations, seed, frac_decoupled (estimated fraction of candidates
    whose blocks fall in pairwise different segments)
    """

    tails: list
    complete: list
    n_evaluated: int
    histograms: list | None
    segment_length: int
    n_permutations: int
    seed: object
    frac_decoupled: float
    metric: str

    def null_counts(self, scores) -> tuple[np.ndarray, np.ndarray]:
        """Mean over replicates of ``#{null score >= s}`` for each ``s``; and a bool array
        that is True where some replicate's tail is too short to count exactly (censored:
        the mean is then a lower bound)."""
        s = np.asarray(scores, dtype=np.float64)
        tot = np.zeros(s.shape[0])
        cens = np.zeros(s.shape[0], dtype=bool)
        for t, comp in zip(self.tails, self.complete):
            asc = t[::-1]
            cnt = asc.shape[0] - np.searchsorted(asc, s, side="left")
            tot += cnt
            if not comp and asc.shape[0] > 0:
                cens |= s < asc[0]
            elif not comp:
                cens[:] = True
        return tot / max(1, len(self.tails)), cens

    def efdr(self, scores) -> tuple[np.ndarray, np.ndarray]:
        """Empirical FDR of retained hits (``scores`` sorted descending, as in a scan):
        ``eFDR(s) = mean_r #{null_r >= s} / #{observed >= s}``, made monotone (q-value
        style running minimum from the bottom), capped at 1. Returns (efdr, censored).

        With few replicates the estimate is coarse at the very top: a hit scoring above
        every null replicate's maximum gets eFDR 0 (no null count), which happens to the top
        hit of pure-null data with probability about ``1/(R+1)``. Use more permutations for
        the top of the list, or read the null count (``null_counts``) alongside."""
        s = np.asarray(scores, dtype=np.float64)
        n = s.shape[0]
        if n == 0:
            return np.zeros(0), np.zeros(0, dtype=bool)
        null_c, cens = self.null_counts(s)
        asc = s[::-1]
        obs = n - np.searchsorted(asc, s, side="left")  # retained hits with score >= s
        raw = np.minimum(null_c / np.maximum(obs, 1), 1.0)
        order = np.argsort(-s, kind="stable")
        r_sorted = raw[order]
        mono = np.minimum.accumulate(r_sorted[::-1])[::-1]
        out = np.empty(n)
        out[order] = mono
        return out, cens

    def describe(self) -> dict:
        return dict(method="block_permute", n_permutations=int(self.n_permutations),
                    segment_length=int(self.segment_length), seed=_jseed(self.seed),
                    frac_decoupled=_jnum(self.frac_decoupled),
                    tail_lengths=[int(t.shape[0]) for t in self.tails],
                    complete=[bool(c) for c in self.complete],
                    null_hypothesis="blocks mutually independent (within-block structure "
                                    "and per-site frequencies preserved)")


def _jseed(seed):
    return seed if isinstance(seed, (int, type(None))) else str(seed)


def _segment_ids(L: int, S: int, phase: int) -> np.ndarray:
    return (np.arange(L, dtype=np.int64) + phase) // S


def block_permute_null(ds, topology, *, metric: str = "g2", n_permutations: int = 5,
                       segment_length: int | None = None, top_k: int = 1000,
                       min_score: float | None = None, histogram: bool = False, seed=0,
                       n_threads: int | None = None, path: str = "fast",
                       sample_strata=None, strata_score: str = "common") -> PermutationNull:
    """Permutation null for multi-block (split) topologies (spec §8, ``null="block_permute"``).

    The locus axis is cut into consecutive segments of ``segment_length`` loci (random phase
    per replicate); within each segment the samples are permuted with an independent
    permutation (all channels of a locus move together). Per-site frequencies, and all
    structure inside a segment, are preserved exactly; association between different
    segments is destroyed. A candidate whose blocks lie in different segments therefore has
    mutually independent blocks under the permuted data: the null tested is **"the blocks
    are independent"** (not "no k-way interaction"). Blocks are decoupled only where
    possible — candidates with two blocks in one segment (outer gap < segment length)
    keep their between-block structure, and a block straddling a segment boundary loses
    some of its internal LD. ``frac_decoupled`` estimates the decoupled fraction from
    random candidates.

    The default ``segment_length`` (:func:`default_segment_length`) is the smallest outer
    ``gap_min`` (so every candidate with gap >= that is decoupled) but at least one block
    span. Each replicate is scanned exactly like the observed data (same topology, metric,
    ``top_k``), and its top tail kept, so an empirical FDR can be computed for retained hits
    (:meth:`PermutationNull.efdr`).

    Raises ``ValueError`` for single-block topologies: no segment permutation keeps a
    block's pairwise structure while breaking its higher-order structure.

    ``sample_strata`` (M6): a :class:`hgsse.strata.SampleStrata` (or labels). Samples are
    then permuted *within* strata only (every segment's permutation maps each sample to one
    of the same stratum) and every replicate is scanned with the same strata and
    ``strata_score`` as the observed scan.
    """
    from ._native import core
    from .scan import _as_topology, scan_bits

    topo = _as_topology(topology)
    if getattr(ds, "presence", None) is not None:  # M7.3
        raise ValueError("block_permute_null does not support complete-case datasets "
                         "(missing='complete_case')")
    if topo.n_blocks < 2:
        raise ValueError(
            "null='block_permute' needs a multi-block (split) topology: for a single block "
            "no sample permutation preserves the within-block pairwise structure while "
            "breaking only the k-way interaction. Use the analytic / exact p-values, the "
            "histogram lambda_gc or local_null=True instead.")
    n_permutations = int(n_permutations)
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1")
    S = int(segment_length) if segment_length is not None else default_segment_length(topo)
    if S < 1:
        raise ValueError("segment_length must be >= 1")
    rng = np.random.default_rng(seed)
    L, c, M = int(ds.L), int(ds.c), int(ds.M)
    dense = ds.unpack()  # (M, n_cols)

    # Estimate the fraction of candidates whose blocks are in pairwise distinct segments.
    frac = _frac_decoupled(topo, L, c, S, rng)

    ss = None
    if sample_strata is not None:  # M6: permute within strata
        from .strata import SampleStrata, permute_within
        ss = SampleStrata.from_labels(sample_strata, M=M) if not isinstance(
            sample_strata, SampleStrata) else sample_strata

    tails, complete, hists = [], [], []
    n_eval = None
    for _ in range(n_permutations):
        phase = int(rng.integers(0, S))
        seg = _segment_ids(L, S, phase)
        out = np.empty_like(dense)
        for sid in np.unique(seg):
            loci = np.flatnonzero(seg == sid)
            cols = (loci[:, None] * c + np.arange(c)[None, :]).ravel()
            perm = rng.permutation(M) if ss is None else permute_within(ss.codes, rng)
            out[:, cols] = dense[perm][:, cols]
        bits = core().BitMatrix(out)
        ss_kw = {}
        if ss is not None:
            rep = SampleStrata(ss.codes, ss.names, ss.min_stratum_size)
            rep.build(bits, n_threads=n_threads)
            ss_kw = dict(sample_strata=rep, strata_score=strata_score)
        res = scan_bits(bits, c, ds.col_valid, topo, metric=metric, top_k=top_k,
                        min_score=min_score, histogram=histogram, n_threads=n_threads,
                        path=path, device="cpu", **ss_kw)   # replicates run on the CPU
        n_eval = res.n_evaluated
        tails.append(np.asarray(res.hits.score, dtype=np.float64).copy())
        complete.append(min_score is None and len(res.hits) >= res.n_evaluated)
        hists.append(res.histogram)
    return PermutationNull(tails, complete, int(n_eval), hists if histogram else None, S,
                           n_permutations, seed, frac, metric)


def _frac_decoupled(topo, L, c, S, rng, n_samples: int = 2000) -> float:
    try:
        size = topo.rank_space_size(L, c)
    except OverflowError:
        return float("nan")
    if size == 0:
        return float("nan")
    nb = topo.n_blocks
    starts = np.cumsum([0] + list(topo.block_sizes))[:-1]
    hits = tot = 0
    for _ in range(n_samples * 4):
        if tot >= n_samples:
            break
        d = topo.decode(int(rng.integers(0, size)), L, c)
        if d is None:
            continue
        loci = d[0]
        tot += 1
        phase = int(rng.integers(0, S))
        segs_first = [(loci[starts[b]] + phase) // S for b in range(nb)]
        segs_last = [(loci[starts[b] + topo.block_sizes[b] - 1] + phase) // S for b in range(nb)]
        ok = all(segs_first[b] > segs_last[b - 1] for b in range(1, nb))
        hits += ok
    return hits / tot if tot else float("nan")


# ---------------------------------------------------------------------------
# Matched local background ("k-twins", target-side)
# ---------------------------------------------------------------------------
class TwinSelectionWarning(UserWarning):
    """The targets were selected by the statistic on the same data (e.g. scan hits): they
    beat their twins by construction, so the aggregate p-values are withheld."""


class TwinTargetsWarning(UserWarning):
    """Targets were given as a plain array without ``selected=``: the aggregate p-values
    assume they were pre-specified (chosen independently of this data)."""


class TwinShortfallWarning(UserWarning):
    """Targets short of twins: at least 10 % of the targets have fewer than ``n_twins``
    twins, or a target has none (one warning per call, both searches; M7.12)."""


_EXCLUDE_TARGETS_MAX_COVER = 0.10
_PRESPECIFIED_NOTE = (
    "twin_background got the targets as a plain array with selected=None: the aggregate "
    "p-values assume the targets were pre-specified (chosen independently of the statistic "
    "on this data). If they are hits of a scan of this data, pass selected=True (or the Hits "
    "object): selected targets beat their twins by construction. Pass selected=False to "
    "declare them pre-specified and silence this warning.")
_TWIN_METRICS = ("g2", "z", "abs_z", "coinfo", "parity")
_U64_MAX = np.uint64(np.iinfo(np.uint64).max)
_DEFAULT_WIDEN = ((2.0, 1.0), (2.0, 2.0), (4.0, 4.0))          # widen=True (opt-in)
# widen="auto" at k >= 3 (M7.10 Task 1): widen the shift range only, never the MAF tolerance.
# Relaxing the tolerance for the targets that are short of twins (sparse, rare-site tuples)
# compares them with less sparse twins, and the null g2 of sparse k >= 4 tables depends
# strongly on the site frequencies: z_rank +0.25 on real EUR k = 4 nulls (twins.md Q1).
# At k = 3 two tolerance levels follow as a last resort for every target still short after
# x16 (in practice short sequences, where the shift range is capped at L - 1). This exception
# is empirical (owner decisions 2026-12-18 and 2026-12-19, plan §21.6, §21.8, §21.9): the
# same loosening was anti-conservative at k = 2 (HIVdb, Neisseria MLST, chrMT; it moved
# z_rank down on Pfam WW and phylogeny nulls) and at k = 4 (1000 Genomes EUR). At k = 3 it
# moves z_rank both ways (-0.20 to +0.15) but inside the gate: no anti-conservative failure
# in 68 gated null designs. It stays because it keeps twins and power: without the two
# tolerance levels k = 3 targets on short, rare-variant and phylogeny data keep 0.6-3.2
# twins of 8 and power falls from 0.61 to 0.45 (validation/results/twins_unify_confirm.md).
# The order-specific rules have separate causes (sample dependence at k = 2, table
# sparseness at k >= 4, supply decaying as q^k), so they are not unified (plan §21.9).
# Evidence: STATISTICS.md, validation/results/twins_k3_exception.md, twins_external*.md.
_AUTO_WIDEN = ((2.0, 1.0), (4.0, 1.0), (8.0, 1.0), (16.0, 1.0))
_AUTO_WIDEN_K3 = _AUTO_WIDEN + ((16.0, 2.0), (16.0, 4.0))
# widen="auto" at k = 2 (M7.6c): shift range only, applied only to short-sequence targets
# whose unwidened range does not reach both ends; long-sequence k = 2 targets are never
# widened. M7.6d added two tolerance levels here; M7.6e (owner decision 2026-12-18, plan
# §20.4-20.5) took them out again: on real short-sequence data (HIVdb) they made the k = 2
# aggregate anti-conservative (z_rank mean +0.14 to +0.66, 5 % rejection up to 18 %); the
# same upward bias was later reproduced on Neisseria MLST and chrMT nulls (plan §21.8).
_AUTO_WIDEN_K2_SHIFT = ((2.0, 1.0), (4.0, 1.0))
_AUTO_WIDEN_K2 = _AUTO_WIDEN_K2_SHIFT
#: Opt-in ``widen=`` levels for k = 2 twins on short sequences (M7.6d, opt-in since M7.6e):
#: the ``"auto"`` shift-only levels ``(2, 1), (4, 1)`` followed by two MAF-tolerance levels
#: ``(16, 2), (16, 4)``. On short sequences with many invalid columns they find 7.5-8 twins
#: of 8 where the shift range alone finds 2-6, but on real short-sequence data (HIVdb,
#: plan §20.4; also Neisseria MLST and chrMT nulls, plan §21.8) the aggregate p of
#: pre-specified k = 2 targets was anti-conservative with them. Use them for lambda-style rescaling (pooled lambda, ``log10_p_twin``), not for the
#: aggregate p. Passed explicitly they apply to every target that is short of twins (as any
#: explicit sequence, ``params["widen_scope"] = "all"``), not only to short-sequence ones.
WIDEN_K2_TOLERANCE_TAIL = _AUTO_WIDEN_K2_SHIFT + ((16.0, 2.0), (16.0, 4.0))
# M7.6c: "short sequence" for a target = both sequence ends within this many default shift
# radii (max_shift before widening); long sequences never take the eligible-count fallback.
_SHORT_SEQ_FACTOR = 4
# M10 search="nearest", default min_shift: span + 1; a target with fewer than n_twins twins
# there is searched again from 1 (one rule for every k and sequence length; plan §21.2 item 3).
_NEAREST_OVERLAP_FALLBACK = True
# M10 / M7.12: the one TwinShortfallWarning per call (both searches) fires when at least this
# fraction of the targets is short of n_twins, or when a target has no twin at all (it is left
# out of the aggregate).
_NEAREST_WARN_SHORT = 0.10
_SELECTION_NOTE = (
    "targets were selected by the statistic on the same data (scan hits): they beat their "
    "twins by construction, so the aggregate contrast is not a test. Use the twins only for "
    "lambda-style rescaling (pooled lambda, log10_p_twin). Pass selected=False only if the "
    "targets were chosen independently of this data (e.g. discovered in another cohort).")


def _splitmix(x) -> np.ndarray:
    """SplitMix64 finaliser (vectorised, wrapping uint64 arithmetic)."""
    z = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _seed64(seed) -> np.uint64:
    if seed is None:
        seed = 0
    return np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF)


def _metric_values(a: dict, metric: str) -> np.ndarray:
    if metric == "g2":
        return np.asarray(a["g2"], dtype=np.float64)
    if metric == "z":
        return np.asarray(a["z"], dtype=np.float64)
    if metric == "abs_z":
        return np.abs(np.asarray(a["z"], dtype=np.float64))
    if metric in ("coinfo", "parity"):
        return np.abs(np.asarray(a[metric], dtype=np.float64))
    raise ValueError(f"unknown twin metric {metric!r}; expected one of {_TWIN_METRICS}")


def _coerce_targets(ds, targets, units: str, channels):
    """(n, k) int64 columns from hits / scan results / arrays; plus 'is a hit list'."""
    from .scan import HitArrays, ScanResult

    is_hits = False
    if isinstance(targets, ScanResult):
        targets = targets.hits
    if isinstance(targets, HitArrays):
        is_hits = True
        cols = np.asarray(targets.columns, dtype=np.int64)
        if cols.ndim != 2:
            k0 = int(np.asarray(targets.loci).shape[-1]) if np.ndim(targets.loci) == 2 else 0
            cols = cols.reshape(len(targets), k0) if len(targets) else np.zeros((0, k0), np.int64)
    else:
        arr = np.asarray(targets, dtype=np.int64)
        if arr.ndim != 2:
            raise ValueError("targets must be an (n, k) array of tuples, Hits or a ScanResult")
        if units == "columns":
            cols = arr
        elif units == "loci":
            if channels is None:
                if ds.c != 1:
                    raise ValueError("units='loci' with c > 1 needs channels=")
                ch = np.zeros_like(arr)
            else:
                ch = np.broadcast_to(np.asarray(channels, dtype=np.int64), arr.shape)
                if np.any((ch < 0) | (ch >= ds.c)):
                    raise ValueError("channel out of range")
            if np.any((arr < 0) | (arr >= ds.L)):
                raise ValueError("locus out of range")
            cols = arr * ds.c + ch
        else:
            raise ValueError("units must be 'columns' or 'loci'")
    cols = np.ascontiguousarray(cols, dtype=np.int64)
    if cols.shape[0] and (cols.shape[1] < 1 or cols.shape[1] > 6):
        raise ValueError("tuples must have 1..6 sites")
    if np.any((cols < 0) | (cols >= ds.n_cols)):
        raise ValueError("column index out of range")
    loci = cols // ds.c
    if cols.shape[1] > 1:
        s = np.sort(loci, axis=1)
        if np.any(s[:, 1:] == s[:, :-1]):
            raise ValueError("a target tuple uses the same locus twice")
    return cols, is_hits


def _maf_feature(mode: str, maf: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Per-column quantity compared by the MAF matcher: the MAF, or its bin index."""
    if mode in ("abs", "rel"):
        return maf.astype(np.float32)
    if mode == "bin":
        return np.searchsorted(edges, maf, side="right").astype(np.float32)
    raise ValueError("maf_match must be 'abs', 'rel' or 'bin'")


# M7.12 screening hook (validation/repro/repro_twins_maf_match.py; never set by the library):
# when not None, the product of the MAFs of a shifted unit must match the target's within
# this log tolerance (|log prod twin - log prod target| <= tol), on top of maf_match.
_MAF_PRODUCT_TOL = None


def _maf_matcher(mode: str, tol: float, ft: float = 1.0):
    """Function (twin feature, target feature) -> bool, for one widening level. ``tol`` is
    already multiplied by the level's tolerance factor ``ft``; ``ft`` itself is passed for
    the screening rules of validation/repro/repro_twins_maf_match.py (M7.12)."""
    if mode == "abs":
        t = np.float32(tol + 1e-6)
        return lambda m, x: np.abs(m - x) <= t
    if mode == "rel":
        t = np.float32(tol)
        return lambda m, x: np.abs(m - x) <= t * x + np.float32(1e-6)
    if mode == "bin":
        slack = np.float32(max(0, int(round(tol)) - 1))  # tol is the widening factor here
        return lambda m, x: np.abs(m - x) <= slack
    raise ValueError("maf_match must be 'abs', 'rel' or 'bin'")


_LD_MATCH_MODES = ("r2", "margins")
_LD_TOL_DEFAULT = {"r2": 0.05, "margins": 0.1}


def _pair_r_tables(ds, lag_ch, sgn):
    """Signed correlation, oriented to the minor allele of each column, between column
    ``(l, ch_a)`` and column ``(l + d, ch_b)`` for every locus ``l`` and every row
    ``(d, ch_a, ch_b)`` of ``lag_ch``: array (n_rows, L), NaN where a column is invalid or
    ``l + d`` is outside the sequence. Popcounts of ANDed packed words (O(L · M / 64) per
    row). Complete-case data: approximated on all M samples (missing values read as 0)."""
    L, c, M = int(ds.L), int(ds.c), int(ds.M)
    words = np.asarray(ds.words)[:, : (M + 63) // 64]
    p = np.asarray(ds.col_freq, dtype=np.float64)
    valid = np.asarray(ds.col_valid) != 0
    sd = np.sqrt(np.maximum(p * (1.0 - p), 0.0))
    out = np.full((len(lag_ch), L), np.nan)
    for i, (d, ca, cb) in enumerate(lag_ch):
        d, ca, cb = int(d), int(ca), int(cb)
        if d >= L or d < 1:
            continue
        la = np.arange(L - d)
        cola, colb = la * c + ca, (la + d) * c + cb
        n11 = np.bitwise_count(words[cola] & words[colb]).sum(axis=1).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (n11 / M - p[cola] * p[colb]) / (sd[cola] * sd[colb])
        r = r * sgn[cola] * sgn[colb]
        r[~(valid[cola] & valid[colb]) | ~np.isfinite(r)] = np.nan
        out[i, : L - d] = r
    return out


def _ld_units(ds, loci, ch, units, mode):
    """Per shifted unit, the LD-matching tables (M7.10): pairs of sites inside the unit
    (their lags are preserved by every shift), the row of each pair in a shared table of
    minor-allele-oriented r by locus, and the target's own values. None for a unit with
    fewer than two sites. Returns ``(list per unit, table (n_rows, L))``."""
    n, k = loci.shape
    maf_sgn = np.where(np.asarray(ds.col_freq) <= 0.5, 1.0, -1.0)
    per, keys = [], []
    for sl, *_ in units:
        sites = list(range(sl.start, sl.stop))
        pairs = [(a, b) for i, a in enumerate(sites) for b in sites[i + 1:]]
        if not pairs or n == 0:
            per.append(None)
            continue
        pa = np.array([a for a, _ in pairs]); pb = np.array([b for _, b in pairs])
        # orient each pair so that the lag is positive
        la, lb = loci[:, pa], loci[:, pb]
        sw = la > lb
        a_idx = np.where(sw, pb[None, :], pa[None, :])
        b_idx = np.where(sw, pa[None, :], pb[None, :])
        d = np.abs(lb - la)
        cha = np.take_along_axis(ch, a_idx, 1)
        chb = np.take_along_axis(ch, b_idx, 1)
        keys.append(np.stack([d, cha, chb], axis=2).reshape(-1, 3))
        per.append(dict(a_idx=a_idx, d=d, cha=cha, chb=chb))
    if not keys:
        return per, np.zeros((0, int(ds.L)))
    uk, inv = np.unique(np.concatenate(keys), axis=0, return_inverse=True)
    inv = inv.ravel()
    table = _pair_r_tables(ds, uk, maf_sgn)
    o = 0
    for u in per:
        if u is None:
            continue
        m = u["d"].size
        u["row"] = inv[o:o + m].reshape(u["d"].shape)
        o += m
        la = np.take_along_axis(loci, u["a_idx"], 1)
        u["la"] = la
        u["target"] = table[u["row"], la]                              # (n, n_pairs)
        u["target_stat"] = _ld_stat(mode, u["target"])
    return per, table


def _ld_summaries(units, table, loci, twin_loci):
    """Mean r² over the within-unit site pairs of each target (n,) and of each twin
    (n, n_twins; NaN where there is no twin or no pair)."""
    n, nt = twin_loci.shape[:2]
    if table.shape[0] == 0:
        return np.full(n, np.nan), np.full((n, nt), np.nan)
    tv, wv = [], []
    L = table.shape[1]
    for u in units:
        if u is None:
            continue
        tv.append(u["target"] ** 2)
        tl = np.take_along_axis(twin_loci, u["a_idx"][:, None, :].repeat(nt, 1), 2)
        ok = (tl >= 0) & (tl < L)
        v = table[u["row"][:, None, :].repeat(nt, 1), np.clip(tl, 0, L - 1)]
        wv.append(np.where(ok, v * v, np.nan))
    if not tv:
        return np.full(n, np.nan), np.full((n, nt), np.nan)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return (np.mean(np.concatenate(tv, 1), axis=1),
                np.mean(np.concatenate(wv, 2), axis=2))


def _ld_stat(mode, vals):
    """Scalar LD summary of a tuple from its pairs' oriented r (last axis): mean r²."""
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.mean(vals * vals, axis=-1)


def _ld_rows(ld, rows):
    """The LD-matching spec restricted to the targets ``rows`` (pool rounds)."""
    if ld is None:
        return None
    units = [None if u is None else {key: v[rows] for key, v in u.items()}
             for u in ld["units"]]
    return dict(ld, units=units)


def _eligible_shifts(loci_b, ch_b, tfeat_b, all_loci, min_shift, max_shift, *, okpad, featpad,
                     Lp, P, matcher, exclusion, h, block_index, prefer, n_pool, ld=None):
    """Shift the sites ``loci_b`` (n, kb) of each target by every s with
    ``min_shift_i <= |s| <= max_shift_i`` and keep the ``n_pool`` eligible shifts with the
    smallest keys. Returns ``(shifts, ok, n_eligible)``: (n, n_pool) sorted by key (the
    eligible shifts form a prefix of every row) and the number of eligible shifts per target.

    ``okpad`` / ``featpad`` are per-(channel, locus) lookup tables padded with ``P``
    ineligible loci on both sides (row length ``Lp``), so no bounds checks are needed;
    ``P >= max(max_shift)``. A shift's key depends only on the seed, the target's columns
    and the shift, so the order of eligible shifts does not depend on ``n_pool``,
    ``max_shift`` or the other targets (nestedness)."""
    n, kb = loci_b.shape
    k = all_loci.shape[1]
    out_s = np.zeros((n, n_pool), dtype=np.int64)
    out_ok = np.zeros((n, n_pool), dtype=bool)
    out_n = np.zeros(n, dtype=np.int64)
    g = np.concatenate([np.arange(-P, 0), np.arange(1, P + 1)]).astype(np.int64)
    S = g.size
    if S == 0 or n == 0:
        return out_s, out_ok, out_n
    ag = np.abs(g)
    gh = _splitmix((np.uint64(block_index) << np.uint64(40))
                   ^ (g + (1 << 31)).astype(np.uint64))
    if prefer == "nearest":
        gnear = ag.astype(np.uint64) << np.uint64(32)
    m = min(n_pool, S)
    base = ch_b * Lp + loci_b + P                                    # (n, kb)
    B = max(1, (1 << 20) // S)
    for a in range(0, n, B):
        sl = slice(a, min(n, a + B))
        ok = (ag[None, :] >= min_shift[sl][:, None]) & (ag[None, :] <= max_shift[sl][:, None])
        lprod = None
        for j in range(kb):
            idx = base[sl, j][:, None] + g[None, :]
            ok &= okpad[idx]
            ok &= matcher(featpad[idx], tfeat_b[sl, j][:, None])
            if _MAF_PRODUCT_TOL is not None:      # M7.12 screening: unit MAF product
                with np.errstate(divide="ignore", invalid="ignore"):
                    d_ = (np.log(featpad[idx].astype(np.float64))
                          - np.log(tfeat_b[sl, j].astype(np.float64))[:, None])
                lprod = d_ if lprod is None else lprod + d_
        if lprod is not None:
            with np.errstate(invalid="ignore"):
                ok &= np.abs(lprod) <= _MAF_PRODUCT_TOL + 1e-9
        # Exclusion zone around the target's own loci: a shifted site l_a + s is too close
        # to target locus l_b iff |s - (l_b - l_a)| < exclusion. Skipped when min_shift
        # already rules it out for every target of the chunk.
        ms = min_shift[sl]
        for ja in range(kb):
            for jb in range(k):
                d = all_loci[sl, jb] - loci_b[sl, ja]
                if np.any(np.abs(d) + exclusion > ms):
                    ok &= np.abs(g[None, :] - d[:, None]) >= exclusion
        if ld is not None:          # M7.10: match the LD pattern inside the tuple
            ok &= _ld_ok(ld, sl, g)
        out_n[sl] = ok.sum(axis=1)
        key = _splitmix(h[sl][:, None] ^ gh[None, :])
        if prefer == "nearest":
            key = gnear[None, :] | (key >> np.uint64(32))
        key[~ok] = _U64_MAX
        if m < S:
            idx = np.argpartition(key, m - 1, axis=1)[:, :m]
        else:
            idx = np.broadcast_to(np.arange(S), key.shape)
        o = np.argsort(np.take_along_axis(key, idx, 1), axis=1, kind="stable")
        idx = np.take_along_axis(idx, o, 1)
        out_s[sl, :m] = g[idx]
        out_ok[sl, :m] = np.take_along_axis(ok, idx, 1)
    return out_s, out_ok, out_n


def _ld_ok(ld, sl, g):
    """(chunk, S) mask: the shifted tuple's within-unit LD matches the target's.
    ``"r2"``: |mean r² (twin) − mean r² (target)| <= tol; ``"margins"``: every pair's
    minor-allele-oriented r within tol of the target's (Chebyshev distance on the pairwise
    tables, given the per-site MAF match). NaN (invalid column) never matches."""
    u, tab, Lp, P = ld["unit"], ld["pad"], ld["Lp"], ld["P"]
    row, la, tv = u["row"][sl], u["la"][sl], u["target"][sl]
    tol = ld["tol"]
    npair = row.shape[1]
    if ld["mode"] == "r2":
        acc = np.zeros((row.shape[0], g.size))
        for j in range(npair):
            v = tab[(row[:, j] * Lp + la[:, j] + P)[:, None] + g[None, :]]
            acc += v * v
        with np.errstate(invalid="ignore"):
            return np.abs(acc / npair - u["target_stat"][sl][:, None]) <= tol + 1e-9
    worst = np.zeros((row.shape[0], g.size))
    for j in range(npair):
        v = tab[(row[:, j] * Lp + la[:, j] + P)[:, None] + g[None, :]]
        with np.errstate(invalid="ignore"):
            worst = np.maximum(worst, np.abs(v - tv[:, j][:, None]))   # NaN propagates
    with np.errstate(invalid="ignore"):
        return worst <= tol + 1e-9


def _shift_units(loci, blocks, block_shift):
    """The independently shifted units of each target: list of (slice of sites, span used
    for the default min_shift, lowest locus, highest locus), each (n,)."""
    starts = np.cumsum([0] + list(blocks))
    spans = []
    for b in range(len(blocks)):
        blk = loci[:, starts[b]:starts[b + 1]]
        spans.append(blk.max(axis=1) - blk.min(axis=1))
    if block_shift == "joint":
        return [(slice(0, loci.shape[1]), np.max(np.stack(spans), axis=0),
                 loci.min(axis=1), loci.max(axis=1))]
    out = []
    for b in range(len(blocks)):
        blk = loci[:, starts[b]:starts[b + 1]]
        out.append((slice(starts[b], starts[b + 1]), spans[b], blk.min(axis=1),
                    blk.max(axis=1)))
    return out


def _n_geometric_shifts(lo, hi, L, ms, mx):
    """Number of shifts s with ``ms <= |s| <= mx`` that keep loci ``lo..hi`` inside [0, L)
    (geometry only: no MAF matching, validity or exclusion)."""
    pos = np.maximum(0, np.minimum(mx, L - 1 - hi) - ms + 1)
    neg = np.maximum(0, np.minimum(mx, lo) - ms + 1)
    return pos + neg


def _min_shift_table(lo, hi, span, L, need):
    """The default ``min_shift`` levels per target of one shifted unit: ``(ms, geo)`` with
    ``ms`` (3, n) the value at level 0 (``span + 1``: the shifted block is disjoint from the
    original), 1 (``min(span + 1, max(1, (L - extent) // 4))``: overlapping shifts, still a
    quarter of the free room away) and 2 (1: any shift; ``exclusion`` keeps the loci
    distinct), and ``geo`` (n,) the geometric floor (M7.6b): the first level at which at
    least ``need`` shifts fit in the sequence (geometry only, whatever ``max_shift``)."""
    mx = max(1, L - 1)
    ms0 = span + 1
    ms1 = np.minimum(ms0, np.maximum(1, (L - (hi - lo)) // 4))
    g0 = _n_geometric_shifts(lo, hi, L, ms0, mx)
    g1 = _n_geometric_shifts(lo, hi, L, ms1, mx)
    geo = np.where(g0 >= need, 0, np.where(g1 >= need, 1, 2)).astype(np.int8)
    ms = np.stack([ms0, ms1, np.ones_like(ms0)]).astype(np.int64)
    return ms, geo


def _default_min_shift(lo, hi, span, L, need):
    """Geometric default ``min_shift`` per target and unit (M7.6b; the floor of the M7.6c
    rule in :func:`_default_min_shift_levels`). Returns ``(ms, level)``."""
    ms, geo = _min_shift_table(lo, hi, span, L, need)
    return ms[geo, np.arange(geo.size)], geo


def _default_min_shift_levels(units, rows, L, mx, need, count, short):
    """Default ``min_shift`` per target (rows ``rows`` of the units) at one widening level
    with ``max_shift`` ``mx`` (M7.6c): the fallback level follows the number of **eligible**
    shifts, not only the geometric ones.

    Each target starts at the geometric floor of every unit (:func:`_min_shift_table`). A
    target on a **short sequence** (``short``, (n_rows,): both sequence ends within
    ``_SHORT_SEQ_FACTOR`` default shift radii) whose shift range is **saturated** (``mx``
    reaches both sequence ends for every unit, so a wider range adds nothing) and that has
    fewer than ``need``
    eligible shifts (validity, MAF match, exclusion, LD match: ``count(sub_rows, msu)``)
    escalates to the next level (span + 1 -> a quarter of the free room -> 1), until it
    has ``need`` eligible shifts or the levels run out. Targets with enough eligible shifts,
    and every target whose range is not saturated (long sequences), keep their geometric
    level, so their twins are unchanged. Returns ``(msu, level)``: list of (n,) per unit,
    and the level per target (the largest over its units)."""
    n = rows.size
    tabs = [_min_shift_table(lo[rows], hi[rows], span[rows], L, need)
            for _sl, span, lo, hi in units]
    ar = np.arange(n)
    e = np.zeros(n, dtype=np.int8)

    def _msu(e_):
        return [ms[np.maximum(geo, e_), ar] for ms, geo in tabs]

    def _lev(e_):
        return np.max(np.stack([np.maximum(geo, e_) for _ms, geo in tabs]), axis=0)

    sat = np.asarray(short, dtype=bool) & np.logical_and.reduce(
        [mx >= np.maximum(lo[rows], L - 1 - hi[rows]) for _sl, _sp, lo, hi in units])
    lev = _lev(e)
    for _ in range(2):
        cand = np.flatnonzero(sat & (lev < 2))
        if cand.size == 0:
            break
        nel = count(cand, [m[cand] for m in _msu(e)])
        short = cand[nel < need]
        if short.size == 0:
            break
        e[short] = lev[short] + 1
        lev = _lev(e)
    return _msu(e), lev.astype(np.int8)


def _draw_twins(loci, ch, tfeat, h, *, blocks, block_shift, min_shift, max_shift, L, c,
                colok, feat, matcher, exclusion, prefer, n_pool, ld=None):
    """Candidate twins (key order): columns (n, n_pool, k), shifts (n, n_pool, n_blocks),
    ok (n, n_pool; the eligible candidates are a prefix of each row), the number of
    eligible candidates per target (``n_eligible``; independent blocks: the smallest
    per-block count) and ``exhausted`` (every eligible candidate is in the pool).

    ``min_shift``: list of (n,) arrays, one per shifted unit (one unit for joint shifts, one
    per block otherwise); ``max_shift``: (n,) array."""
    n, k = loci.shape
    P = int(max_shift.max()) if n else 1
    Lp = L + 2 * P
    okpad = np.zeros((c, Lp), dtype=bool)
    okpad[:, P:P + L] = colok.reshape(L, c).T
    featpad = np.zeros((c, Lp), dtype=np.float32)
    featpad[:, P:P + L] = feat.reshape(L, c).T
    okpad, featpad = okpad.ravel(), featpad.ravel()
    kw = dict(okpad=okpad, featpad=featpad, Lp=Lp, P=P, matcher=matcher, exclusion=exclusion,
              h=h, prefer=prefer, n_pool=n_pool)
    ldu = [None] * (1 if block_shift == "joint" else len(blocks))
    if ld is not None and ld["table"].shape[0]:
        tpad = np.full((ld["table"].shape[0], Lp), np.nan)
        tpad[:, P:P + L] = ld["table"]
        tpad = tpad.ravel()
        ldu = [None if u is None else dict(unit=u, pad=tpad, Lp=Lp, P=P, mode=ld["mode"],
                                           tol=ld["tol"]) for u in ld["units"]]
    starts = np.cumsum([0] + list(blocks))
    if block_shift == "joint":
        s, ok, nel = _eligible_shifts(loci, ch, tfeat, loci, min_shift[0], max_shift,
                                      block_index=0, ld=ldu[0], **kw)
        shifts = np.repeat(s[:, :, None], len(blocks), axis=2)
    else:
        per_s, per_ok, per_n = [], [], []
        for b in range(len(blocks)):
            sl = slice(starts[b], starts[b + 1])
            s, okb, nb = _eligible_shifts(loci[:, sl], ch[:, sl], tfeat[:, sl], loci,
                                          min_shift[b], max_shift, block_index=b + 1,
                                          ld=ldu[b], **kw)
            per_s.append(s)
            per_ok.append(okb)
            per_n.append(nb)
        shifts = np.stack(per_s, axis=2)
        ok = np.logical_and.reduce(per_ok)
        nel = np.min(np.stack(per_n), axis=0)
    exhausted = nel <= n_pool
    site_block = np.repeat(np.arange(len(blocks)), blocks)
    tl = loci[:, None, :] + shifts[:, :, site_block]                 # (n, n_pool, k)
    refilter = False
    if block_shift == "independent" and k > 1:                       # blocks may collide
        st = np.sort(tl, axis=2)
        ok &= ~(st[:, :, 1:] == st[:, :, :-1]).any(axis=2)
        refilter = True
    if refilter:
        order = np.argsort(~ok, axis=1, kind="stable")               # eligible first
        ok = np.take_along_axis(ok, order, 1)
        shifts = np.take_along_axis(shifts, order[:, :, None], 1)
        tl = np.take_along_axis(tl, order[:, :, None], 1)
    cols = np.where(ok[:, :, None], np.clip(tl, 0, L - 1) * c + ch[:, None, :], -1)
    return cols, shifts, ok, nel, exhausted


def _twin_pool_rounds(loci, ch, tfeat, h, score_cols, metric, *, n_pool, n_twins,
                      exclude_unidentifiable, **draw_kw):
    """Draw and score candidate twins in rounds (M7.6b): start with ``n_pool`` candidates
    per target; targets that still have fewer than ``n_twins`` usable (identifiable) twins
    and more eligible shifts get a pool twice as large, until they are complete or their
    eligible shifts run out. Shifts are taken in key order, which does not depend on the
    pool size, so earlier candidates (and their scores) are kept and only the new ones are
    scored: the result is the first ``n_twins`` usable candidates in key order, the same
    for every pool schedule (nestedness in ``n_twins`` is exact).

    Returns ``(cols, shifts, ok, n_eligible, unidentifiable, scores)`` for the final width."""
    m = loci.shape[0]
    P = int(n_pool)
    cc, ss, ok, nel, exh = _draw_twins(loci, ch, tfeat, h, n_pool=P, **draw_kw)
    k = loci.shape[1]
    nb = ss.shape[2]
    sc = {key: np.full((m, P), np.nan) for key in ("score", "g2", "z")}
    unid = np.zeros((m, P), dtype=bool)

    def _score(mask):
        flat = np.ascontiguousarray(cc[mask])
        if flat.shape[0]:
            a = score_cols(flat)
            sc["score"][mask] = _metric_values(a, metric)
            sc["g2"][mask] = a["g2"]
            sc["z"][mask] = a["z"]
            unid[mask] = a["unidentifiable"].astype(bool)

    _score(ok)
    if not exclude_unidentifiable:
        return cc, ss, ok, nel, unid, sc
    p_max = 2 * int(draw_kw["max_shift"].max()) if m else 0
    while True:
        nu = (ok & ~unid).sum(axis=1)
        need = (nu < n_twins) & ~exh
        if not need.any() or P >= p_max:
            break
        P2 = min(2 * P, p_max)
        rows = np.flatnonzero(need)
        sub_kw = dict(draw_kw, min_shift=[u[rows] for u in draw_kw["min_shift"]],
                      max_shift=draw_kw["max_shift"][rows],
                      ld=_ld_rows(draw_kw.get("ld"), rows))
        c2, s2, o2, n2, e2 = _draw_twins(loci[rows], ch[rows], tfeat[rows], h[rows],
                                         n_pool=P2, **sub_kw)
        # widen every array to P2; the eligible prefix of the old pool is unchanged
        pad = P2 - P
        cc = np.concatenate([cc, np.full((m, pad, k), -1, np.int64)], axis=1)
        ss = np.concatenate([ss, np.zeros((m, pad, nb), np.int64)], axis=1)
        ok = np.concatenate([ok, np.zeros((m, pad), bool)], axis=1)
        unid = np.concatenate([unid, np.zeros((m, pad), bool)], axis=1)
        for key in sc:
            sc[key] = np.concatenate([sc[key], np.full((m, pad), np.nan)], axis=1)
        n_old = ok[rows].sum(axis=1)
        new = o2 & (np.arange(P2)[None, :] >= n_old[:, None])
        cc[rows], ss[rows], ok[rows] = c2, s2, o2
        nel[rows], exh[rows] = n2, e2
        todo_mask = np.zeros((m, P2), dtype=bool)
        todo_mask[rows] = new
        _score(todo_mask)
        P = P2
    return cc, ss, ok, nel, unid, sc



def _nearest_pool_rounds(loci, ch, tfeat, h, score_cols, metric, *, r0, n_pool, n_twins,
                         exclude_unidentifiable, **draw_kw):
    """M10 ``search="nearest"``: the pool rounds of :func:`_twin_pool_rounds` with the
    eligible shifts in order of distance (``prefer="nearest"`` keys: ``|shift|`` first, the
    seeded hash breaks left / right ties), over a search radius that starts at ``r0`` and
    doubles until every target has ``n_twins`` usable twins or its radius reaches its cap
    (``draw_kw["max_shift"]``). Because the keys order shifts by distance, the eligible
    shifts within a radius are the nearest ones overall: the result is the one a single
    search over the whole cap would give (the radius only saves work on long sequences).

    Returns ``(cols, shifts, ok, n_eligible, unidentifiable, scores, radius)`` reduced to the
    kept twins (width ``n_twins``; ``ok`` marks them, a prefix of each row, and
    ``unidentifiable`` is all False), ``n_eligible`` the eligible shifts within the final
    radius, and ``radius`` (n,) the radius searched."""
    m, k = loci.shape
    cap = np.asarray(draw_kw["max_shift"], dtype=np.int64)
    R = np.minimum(np.asarray(r0, dtype=np.int64), cap)
    nb = len(draw_kw["blocks"])
    cc = np.full((m, n_twins, k), -1, dtype=np.int64)
    ss = np.zeros((m, n_twins, nb), dtype=np.int64)
    ok = np.zeros((m, n_twins), dtype=bool)
    nel = np.zeros(m, dtype=np.int64)
    sc = {key: np.full((m, n_twins), np.nan) for key in ("score", "g2", "z")}
    rows = np.arange(m)
    while rows.size:
        sub_kw = dict(draw_kw, min_shift=[u[rows] for u in draw_kw["min_shift"]],
                      max_shift=R[rows], ld=_ld_rows(draw_kw.get("ld"), rows))
        c2, s2, o2, n2, u2, sc2 = _twin_pool_rounds(
            loci[rows], ch[rows], tfeat[rows], h[rows], score_cols, metric, n_pool=n_pool,
            n_twins=n_twins, exclude_unidentifiable=exclude_unidentifiable, **sub_kw)
        usable = o2 & ~u2 if exclude_unidentifiable else o2
        keep = usable & (np.cumsum(usable, axis=1) <= n_twins)
        order = np.argsort(~keep, axis=1, kind="stable")[:, :n_twins]
        kp = np.take_along_axis(keep, order, 1)
        done = (kp.sum(axis=1) >= n_twins) | (R[rows] >= cap[rows])
        d, kd, od = rows[done], kp[done], order[done]
        cc[d] = np.where(kd[:, :, None], np.take_along_axis(c2[done], od[:, :, None], 1), -1)
        ss[d] = np.where(kd[:, :, None], np.take_along_axis(s2[done], od[:, :, None], 1), 0)
        ok[d] = kd
        nel[d] = n2[done]
        for key in sc:
            sc[key][d] = np.where(kd, np.take_along_axis(sc2[key][done], od, 1), np.nan)
        rows = rows[~done]
        R[rows] = np.minimum(2 * R[rows], cap[rows])
    return cc, ss, ok, nel, np.zeros((m, n_twins), dtype=bool), sc, R


def _quantile_summary(x) -> dict:
    """mean, min, 10/25/50/75/90 % quantiles and max of a 1-D sample (empty: n = 0 only)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    out = dict(n=int(x.size))
    if x.size:
        q = np.quantile(x, (0.1, 0.25, 0.5, 0.75, 0.9))
        out.update(mean=float(x.mean()), min=float(x.min()), q10=float(q[0]), q25=float(q[1]),
                   median=float(q[2]), q75=float(q[3]), q90=float(q[4]), max=float(x.max()))
    return out

@dataclass
class TwinResult:
    """Result of :func:`twin_background`: targets, their twins and the contrasts.

    Per target (arrays of length ``n``): ``target_columns`` / ``target_loci`` (n, k),
    ``target_score`` (the requested ``metric``), ``target_g2``, ``target_z``,
    ``target_valid`` (no invalid column), ``target_unidentifiable``; ``twin_columns``
    (n, n_twins, k; -1 where no twin), ``twin_shift`` (n, n_twins, n_blocks),
    ``twin_score`` / ``twin_g2`` / ``twin_z`` (n, n_twins; NaN where no twin), ``n_found``,
    ``shortfall`` (``n_found < n_twins``), ``widen_level`` (level whose draw was kept;
    0 = base), ``used``
    (included in the aggregate), and the statistics ``twin_mean``, ``twin_median``,
    ``twin_sd``, ``contrast`` (score − twin mean), ``ratio`` (score / twin mean),
    ``rank`` (twins below the target, ties counted ½; uniform on 0..n under
    exchangeability), ``emp_p`` (``(1 + #twins >= score) / (n + 1)``; never below
    ``1/(n+1)``), ``twin_lambda`` (mean twin g2 = local inflation with ``n`` twins of
    smoothing) and ``log10_p_f`` (target g2 / twin mean g2 against F(1, n): the local
    lambda test, exact when target and twins are i.i.d. scaled χ²₁).
    Twin geometry per target (M7.6b): ``n_eligible`` (eligible shifts at the kept widening
    level: geometry, MAF match, validity, exclusion; independent blocks: the smallest
    per-block count), ``min_shift_used`` / ``max_shift_used`` (the shift range applied; for
    independent blocks the smallest per-block ``min_shift``) and ``min_shift_level`` (default
    ``min_shift`` fallback: 0 = block span + 1, 1 = a quarter of the free room, 2 = 1; -1
    when ``min_shift`` was given). With ``ld_match`` (M7.10): ``ld_target`` (n,) and
    ``ld_twin`` (n, n_twins), the mean pairwise r² inside the shifted units of each target
    and twin (target-table columns ``target_ld_r2`` / ``twin_ld_r2``); None otherwise.

    ``aggregate`` (dict): over the used targets, the **primary** test ``z_rank`` (sum of the
    targets' ranks among their twins: a generalised sign test; also under ``z`` / ``p`` /
    ``log10_p``, with ``primary="rank"``) and the secondary ``z_perm`` (randomisation test:
    within every set the target label is exchangeable; CLT with the exact conditional
    variance; ``p_perm_mc`` its Monte Carlo version) and ``z_paired`` (mean contrast / SE;
    biased low by right-skewed contrasts on real nulls), with their p-values (None when
    ``selected``). ``pooled`` (dict): the pooled twin g2 distribution, ``lambda_median``,
    ``lambda_q95``. See :func:`twin_background` for the meaning and limits of each.
    """

    n_twins: int
    metric: str
    params: dict
    selected: bool
    target_columns: np.ndarray
    target_loci: np.ndarray
    target_score: np.ndarray
    target_g2: np.ndarray
    target_z: np.ndarray
    target_valid: np.ndarray
    target_unidentifiable: np.ndarray
    twin_columns: np.ndarray
    twin_shift: np.ndarray
    twin_score: np.ndarray
    twin_g2: np.ndarray
    twin_z: np.ndarray
    n_found: np.ndarray
    shortfall: np.ndarray
    widen_level: np.ndarray
    used: np.ndarray
    twin_mean: np.ndarray
    twin_median: np.ndarray
    twin_sd: np.ndarray
    contrast: np.ndarray
    ratio: np.ndarray
    rank: np.ndarray
    emp_p: np.ndarray
    twin_lambda: np.ndarray
    log10_p_f: np.ndarray
    aggregate: dict
    pooled: dict
    seconds: float = 0.0
    n_eligible: np.ndarray | None = None
    min_shift_used: np.ndarray | None = None
    min_shift_level: np.ndarray | None = None
    max_shift_used: np.ndarray | None = None
    ld_target: np.ndarray | None = None
    ld_twin: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.target_score.shape[0])

    # -- pooled matched null ----------------------------------------------------
    def pooled_twin_g2(self) -> np.ndarray:
        """All used targets' twin g2 values (the pooled matched null), flattened."""
        tw = self.twin_g2[self.used]
        return tw[np.isfinite(tw)]

    def pooled_lambda(self, quantile: float = 0.95) -> float:
        """``Q_q(pooled twin g2) / Q_q(χ²₁)`` (q = 0.5: genomic-control median)."""
        tw = self.pooled_twin_g2()
        if tw.size == 0:
            return float("nan")
        return float(np.quantile(tw, quantile) / stats.chi2.ppf(quantile, 1))

    def rescaled_log10_p(self, g2=None, quantile: float = 0.95, *, clamp: bool = True):
        """χ²₁ tail at ``g2 / pooled_lambda(quantile)`` (default: the targets' g2); lambda
        below 1 is treated as 1 when ``clamp``. Valid for scan hits (the selection does not
        enter the twins' distribution), unlike the aggregate test."""
        g = self.target_g2 if g2 is None else np.asarray(g2, dtype=np.float64)
        return gc_adjust_log10_p(g, self.pooled_lambda(quantile), clamp=clamp)

    def pooled_empirical_log10_p(self, g2=None) -> np.ndarray:
        """``log10 (1 + #{pooled twin g2 >= g2}) / (n_pool + 1)``: an empirical tail
        probability against the pooled matched null (resolution ``1 / (n_pool + 1)``)."""
        g = self.target_g2 if g2 is None else np.asarray(g2, dtype=np.float64)
        tw = np.sort(self.pooled_twin_g2())
        ge = tw.size - np.searchsorted(tw, g, side="left")
        return np.log10((1.0 + ge) / (tw.size + 1.0))

    # -- export -----------------------------------------------------------------
    def target_table(self) -> dict:
        """Per-target columns as a dict of arrays (2-D arrays are per-twin / per-site)."""
        n = len(self)
        return dict(
            target_columns=self.target_columns, target_loci=self.target_loci,
            target_score=self.target_score, target_g2=self.target_g2,
            target_z=self.target_z, target_valid=self.target_valid,
            target_unidentifiable=self.target_unidentifiable,
            twin_n=self.n_found, twin_shortfall=self.shortfall,
            twin_widen_level=self.widen_level, twin_used=self.used,
            **({} if self.n_eligible is None else dict(
                twin_n_eligible=self.n_eligible, twin_min_shift=self.min_shift_used,
                twin_min_shift_level=self.min_shift_level,
                twin_max_shift=self.max_shift_used)),
            **({} if self.ld_target is None else dict(
                target_ld_r2=self.ld_target, twin_ld_r2=self.ld_twin)),
            twin_mean=self.twin_mean, twin_median=self.twin_median, twin_sd=self.twin_sd,
            twin_contrast=self.contrast, twin_ratio=self.ratio, twin_rank=self.rank,
            twin_emp_p=self.emp_p, twin_lambda=self.twin_lambda,
            log10_p_twin_f=self.log10_p_f,
            twin_score=self.twin_score, twin_g2=self.twin_g2, twin_z=self.twin_z,
            twin_columns=self.twin_columns.reshape(n, -1),
            twin_shift=self.twin_shift.reshape(n, -1))

    def hit_columns(self, n_evaluated: int | None = None, quantile: float = 0.95) -> dict:
        """Columns added to a :class:`hgsse.hits.Hits` table by ``Hits.twins``."""
        t = self.target_table()
        out = {k: v for k, v in t.items()
               if (k.startswith("twin_") or k == "log10_p_twin_f") and k != "twin_ld_r2"}
        lam = self.pooled_lambda(quantile)
        out["lambda_twin"] = np.full(len(self), lam)
        lp = self.rescaled_log10_p(quantile=quantile)
        out["log10_p_twin"] = lp
        if n_evaluated:
            out["log10_p_twin_bonf"] = bonferroni_log10(lp, int(n_evaluated))
        return out

    def to_dict(self) -> dict:
        """JSON-friendly summary: parameters, counts, aggregate and pooled statistics."""
        return _clean_json(dict(
            format="hgsse.twins/1", n_targets=len(self), n_twins=self.n_twins,
            metric=self.metric, selected=self.selected, params=self.params,
            n_used=int(self.used.sum()), n_shortfall=int(self.shortfall.sum()),
            n_no_twins=int((self.n_found == 0).sum()),
            n_widened=int((self.widen_level > 0).sum()),
            widen_level_counts=np.bincount(self.widen_level.astype(np.int64)).tolist()
            if len(self) else [],
            **self._geometry_summary(),
            aggregate=self.aggregate, pooled=self.pooled, seconds=self.seconds))

    def to_arrow(self):
        """``pyarrow.Table`` with one row per target (per-site / per-twin values as list
        columns) and :meth:`to_dict` as JSON in the schema metadata (key ``hgsse``)."""
        import json

        import pyarrow as pa

        from .hits import META_KEY, _to_arrow_array

        t = self.target_table()
        tbl = pa.table([_to_arrow_array(pa, v, np.ndim(v) == 2) for v in t.values()],
                       names=list(t))
        return tbl.replace_schema_metadata({META_KEY: json.dumps(self.to_dict()).encode()})

    def to_parquet(self, path, **kwargs) -> None:
        import pyarrow.parquet as pq

        pq.write_table(self.to_arrow(), path, **kwargs)

    def _geometry_summary(self) -> dict:
        if self.n_eligible is None or not len(self):
            return {}
        lv = self.min_shift_level
        return dict(
            median_n_eligible=float(np.median(self.n_eligible)),
            min_shift_level_counts={str(int(v)): int(n) for v, n in
                                    zip(*np.unique(lv, return_counts=True))},
            min_shift_range=[int(self.min_shift_used.min()), int(self.min_shift_used.max())],
            max_shift_range=[int(self.max_shift_used.min()), int(self.max_shift_used.max())])

    def summary(self) -> str:
        """Human-readable summary of the aggregate and pooled statistics."""
        a, p, prm = self.aggregate, self.pooled, self.params
        g = self._geometry_summary()
        if g:
            r1, r2 = g["min_shift_range"], g["max_shift_range"]
            shift_txt = (f"|shift| {r1[0] if r1[0] == r1[1] else f'{r1[0]}-{r1[1]}'}.."
                         f"{r2[0] if r2[0] == r2[1] else f'{r2[0]}-{r2[1]}'}")
        else:
            shift_txt = f"|shift| {prm.get('min_shift') or 'span+1'}..{prm.get('max_shift')}"

        def f(x, fmt=".3g"):
            return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) \
                else format(x, fmt)

        lines = [
            f"k-twins: {len(self)} targets, n_twins={self.n_twins}, metric={self.metric}, "
            f"block_shift={prm.get('block_shift')}, "
            f"{'search=nearest, ' if prm.get('search') == 'nearest' else ''}{shift_txt}, "
            f"maf {prm.get('maf_match')} tol {prm.get('maf_tol')}, "
            f"exclude_targets={prm.get('exclude_targets')}",
            f"  twins found: mean {f(float(np.mean(self.n_found)) if len(self) else None)}; "
            f"{int(self.shortfall.sum())} targets short, {int((self.n_found == 0).sum())} "
            f"with none, {int((self.widen_level > 0).sum())} widened"
            + (f" ({int(prm.get('n_widen_tol') or 0)} with a loosened MAF tolerance)"
               if int(prm.get('n_widen_tol') or 0) > 0 else "")
            + f"; {int(self.used.sum())} used in the aggregate"
            + (f"; median eligible shifts {f(g['median_n_eligible'])}, min_shift fallback "
               f"levels {g['min_shift_level_counts']}" if g else ""),
            f"  aggregate ({a.get('alternative')}): z_rank {f(a.get('z_rank'), '.2f')} "
            f"(primary; mean rank fraction {f(a.get('mean_rank_frac'))}); secondary z_perm "
            f"{f(a.get('z_perm'), '.2f')}, z_paired {f(a.get('z_paired'), '.2f')} (mean "
            f"contrast {f(a.get('mean_contrast'))} ± {f(a.get('se'))})",
        ]
        if self.selected:
            lines.append("  aggregate p-values withheld: " + _SELECTION_NOTE)
        else:
            lines.append(
                f"  p_rank {f(a.get('p_rank'))} (primary); p_perm {f(a.get('p_perm'))}, "
                f"p_perm_mc {f(a.get('p_perm_mc'))} ({a.get('n_permutations')} perms), "
                f"p_paired {f(a.get('p_paired'))}")
            if self.params.get("targets_prespecified") == "assumed":
                lines.append("  (targets given as an array without selected=: the "
                             "p-values assume they were pre-specified)")
        lines.append(
            f"  pooled twins: n={p.get('n')}, lambda median {f(p.get('lambda_median'))}, "
            f"lambda q95 {f(p.get('lambda_q95'))}; min attainable per-target empirical p "
            f"= 1/(n+1) = {f(1.0 / (self.n_twins + 1))}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"TwinResult(n_targets={len(self)}, n_twins={self.n_twins}, "
                f"metric={self.metric!r}, used={int(self.used.sum())}, "
                f"z_rank={self.aggregate.get('z_rank')}, selected={self.selected})")


def _clean_json(x):
    if isinstance(x, dict):
        return {str(k): _clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean_json(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return _jnum(x)
    if isinstance(x, np.ndarray):
        return _clean_json(x.tolist())
    return x


def _p_from_z(z: float, alternative: str) -> float:
    if not math.isfinite(z):
        return float("nan")
    if alternative == "greater":
        return float(stats.norm.sf(z))
    if alternative == "less":
        return float(stats.norm.cdf(z))
    return float(min(1.0, 2.0 * stats.norm.sf(abs(z))))


def _twin_aggregate(t, tw, used, *, alternative, n_permutations, seed, selected) -> dict:
    """Aggregate paired / randomisation / rank tests over the used target sets."""
    tu = t[used]
    W = tw[used]
    nf = np.isfinite(W).sum(axis=1).astype(np.float64)
    N = int(tu.shape[0])
    out = dict(alternative=alternative, n_sets=N, n_permutations=0)
    if N == 0:
        return out
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_tw = np.nanmean(W, axis=1)
    d = tu - mean_tw
    out["sum_contrast"] = float(d.sum())
    out["mean_contrast"] = float(d.mean())
    out["mean_target"] = float(tu.mean())
    out["mean_twin"] = float(mean_tw.mean())
    sd = float(d.std(ddof=1)) if N > 1 else float("nan")
    se = sd / math.sqrt(N) if N > 1 else float("nan")
    out["sd_contrast"] = sd
    out["se"] = se
    out["z_paired"] = float(d.mean() / se) if se and math.isfinite(se) and se > 0 else float("nan")
    # Randomisation test: within each set {target, twins} the target label is uniform under
    # exchangeability; d(pi) = v_pi (1 + 1/n) - S/n has conditional mean 0 and variance
    # (1 + 1/n)^2 var_pop(v). CLT over the independent sets.
    V = np.concatenate([tu[:, None], W], axis=1)
    var_pop = np.nanvar(V, axis=1)
    var_i = (1.0 + 1.0 / nf) ** 2 * var_pop
    vs = float(var_i.sum())
    T = float(d.sum())
    out["z_perm"] = T / math.sqrt(vs) if vs > 0 else float("nan")
    # Rank (generalised sign) test: the target's mid-rank among its n twins is uniform on
    # {0..n} under exchangeability (mean n/2, variance n(n+2)/12).
    with np.errstate(invalid="ignore"):
        r = (W < tu[:, None]).sum(axis=1) + 0.5 * (W == tu[:, None]).sum(axis=1)
    vr = float((nf * (nf + 2.0) / 12.0).sum())
    out["mean_rank_frac"] = float((r / nf).mean())
    out["z_rank"] = float((r.sum() - nf.sum() / 2.0) / math.sqrt(vr)) if vr > 0 else float("nan")
    # Monte Carlo randomisation p-value (same statistic T, target label re-drawn per set).
    B = int(n_permutations)
    if B > 0 and N * B <= 200_000_000:
        rng = np.random.default_rng(seed)
        S = np.nansum(V, axis=1)
        fac = 1.0 + 1.0 / nf
        ge = le = absge = 0
        rows = np.arange(N)
        bb = max(1, 2_000_000 // N)
        for a in range(0, B, bb):
            m = min(bb, B - a)
            idx = np.floor(rng.random((m, N)) * (nf + 1.0)).astype(np.int64)
            vals = V[rows[None, :], idx]
            Ts = (vals * fac - S / nf).sum(axis=1)
            tol = 1e-9 * max(1.0, abs(T))
            ge += int((Ts >= T - tol).sum())
            le += int((Ts <= T + tol).sum())
            absge += int((np.abs(Ts) >= abs(T) - tol).sum())
        cnt = {"greater": ge, "less": le}.get(alternative, absge)
        out["p_perm_mc"] = (1.0 + cnt) / (B + 1.0)
        out["n_permutations"] = B
    for key in ("paired", "perm", "rank"):
        p = _p_from_z(out[f"z_{key}"], alternative)
        out[f"p_{key}"] = p
        out[f"log10_p_{key}"] = float(stats.norm.logsf(out[f"z_{key}"]) / _LN10) \
            if alternative == "greater" and math.isfinite(out[f"z_{key}"]) else (
            math.log10(p) if p > 0 and math.isfinite(p) else float("nan"))
    # Primary test (M7.6b): the rank test, calibrated on real nulls where the paired z is
    # biased low by right-skewed contrasts (validation/results/twins.md).
    out["primary"] = "rank"
    out["z"] = out["z_rank"]
    out["p"] = out["p_rank"]
    out["log10_p"] = out["log10_p_rank"]
    out["valid"] = not selected
    if selected:
        for key in list(out):
            if key in ("p", "log10_p") or key.startswith("p_") or key.startswith("log10_p_"):
                out[key] = None
        out["note"] = _SELECTION_NOTE
    return out


def _annotate_cols(ds, cols, nt, min_complete=None):
    """annotate_columns without the exact p (complete-case tables for complete-case data)."""
    from .complete_case import annotate_columns
    return annotate_columns(ds, cols, exact=False, n_threads=nt, min_complete=min_complete)


def _resolve_sample_strata(ds, strata, min_stratum_size, n_threads=None):
    """A built :class:`hgsse.strata.SampleStrata` for ``ds`` from labels / helper results /
    a SampleStrata (reused when it is built and its sizes match)."""
    from .strata import DEFAULT_MIN_STRATUM_SIZE, SampleStrata

    if isinstance(strata, SampleStrata):
        if strata.codes.shape[0] != ds.M:
            raise ValueError(f"strata have {strata.codes.shape[0]} samples, the dataset "
                             f"has M = {ds.M}")
        if min_stratum_size is not None and int(min_stratum_size) != strata.min_stratum_size:
            strata = SampleStrata.from_labels(strata.codes, ds.bits,
                                              min_stratum_size=int(min_stratum_size),
                                              n_threads=n_threads)
        elif strata.native is None:
            strata.build(ds.bits, n_threads=n_threads)
        return strata
    mss = DEFAULT_MIN_STRATUM_SIZE if min_stratum_size is None else int(min_stratum_size)
    return SampleStrata.from_labels(strata, ds.bits, min_stratum_size=mss, n_threads=n_threads)


def _twin_scorer(ds, strata, min_stratum_size, strata_score, metric, nt, min_complete=None):
    """``(score(cols) -> dict with g2, z, unidentifiable, coinfo, parity; strata summary)``.
    Without strata the plain batched annotation; with strata the stratified statistic (the
    integration rule of ``hits.annotate``: g2 holds g2_common)."""
    from ._native import core

    if strata is None:
        if min_stratum_size is not None or strata_score != "common":
            raise ValueError("min_stratum_size / strata_score need strata=...")
        return (lambda c: _annotate_cols(ds, c, nt, min_complete)), None
    from .complete_case import DEFAULT_MIN_COMPLETE, annotate_strata, is_complete_case
    cc = is_complete_case(ds)
    if cc and min_complete is not None and int(min_complete) != DEFAULT_MIN_COMPLETE:
        # as in scan: with strata the per-stratum complete counts are compared with
        # min_stratum_size
        raise ValueError("with strata=, complete counts are compared with min_stratum_size; "
                         "min_complete is for unstratified twins")
    if strata_score not in ("common", "sum"):
        raise ValueError("strata_score must be 'common' or 'sum'")
    ss = _resolve_sample_strata(ds, strata, min_stratum_size, n_threads=nt or None)

    def score(c):
        c = np.ascontiguousarray(c, dtype=np.int64)
        # complete-case data: per-stratum complete-case tables (as the stratified scan)
        sa = annotate_strata(ss, ds, c, exact=False, n_threads=nt or None)
        out = {}
        if strata_score == "common":
            out["g2"] = np.asarray(sa["g2_common"], dtype=np.float64)
            out["z"] = np.asarray(sa["z"], dtype=np.float64)
        else:   # chi2_1-equivalent of g2_sum ~ chi2_{n_informative}
            lp = np.asarray(sa["log10_p_sum"], dtype=np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                z = -special.ndtri_exp(np.minimum(lp, 0.0) * _LN10 - math.log(2.0))
            z = np.where(np.isfinite(z) & (z > 0), z, 0.0)
            out["g2"] = z * z
            out["z"] = np.sign(np.asarray(sa["z"], dtype=np.float64)) * z
        out["unidentifiable"] = (np.asarray(sa["n_informative"]) == 0).astype(np.uint8)
        if metric in ("coinfo", "parity"):
            pooled = _annotate_cols(ds, c, nt) if cc else core().annotate_columns(
                ds.bits, c, False, nt)
            out["coinfo"], out["parity"] = pooled["coinfo"], pooled["parity"]
        return out

    info = dict(ss.describe(), score=strata_score)
    if cc:
        info["complete_case"] = True
    return score, info


def twin_background(ds, targets, n_twins: int = 8, *, metric: str = "g2", blocks=None,
                    block_shift: str = "joint", min_shift: int | None = None,
                    max_shift: int | None = None, exclusion: int = 1, maf_match: str = "abs",
                    maf_tol: float = 0.1, maf_edges: Sequence[float] = (0.1, 0.2, 0.3, 0.4),
                    exclude_targets="auto", exclude_unidentifiable: bool = True,
                    prefer: str | None = None, widen="auto", shortfall: str = "keep",
                    alternative: str = "greater", n_permutations: int = 999, seed=0,
                    selected: bool | None = None, units: str = "columns", channels=None,
                    n_threads: int | None = None, stacklevel: int = 2, strata=None,
                    min_stratum_size: int | None = None,
                    strata_score: str = "common",
                    min_complete: int | None = None, ld_match: str | None = None,
                    ld_tol: float | None = None, search: str = "staged") -> TwinResult:
    """Matched local background ("k-twins"): ``n_twins`` control tuples per target.

    For every target tuple (scan hits, or any list of locus/column tuples, e.g. a
    downstream tool's event-anchored tuples) this draws up to ``n_twins`` **twins**: tuples
    with the target's exact geometry (offset pattern), shifted along the locus axis by a
    nearby offset, and frequency-matched column by column. Targets and twins are scored
    with the same statistic (one batched C++ call), and the result reports per-target and
    aggregate contrasts. It is the general, tunable form of comparing each event with a
    matched local background sampled nearby: far enough not to overlap, close enough to
    share regional effects (LD, frequency spectrum, data quality, local structure).

    **Two uses.**

    1. *Aggregate test of a pre-specified target set* (``aggregate``). Each target is
       compared with the mean of its own twins (paired design), and the contrasts are
       summed over the set. A single 1-vs-n comparison is noisy; the power comes from
       summing many of them, and from averaging n twins per target: the variance of a
       contrast is ``Var(target) + Var(twin)/n``, so going from 1 to 8 twins removes most of
       the background noise, with diminishing returns beyond. This is valid only if the
       target set was chosen **independently of the statistic on this data**. The primary
       test is ``z_rank`` (calibrated on real nulls in 18 of 20 gated rows of
       ``validation/results/twins.md``, against 16 for ``z_perm`` and 11 for ``z_paired``,
       which right-skewed contrasts bias low).
    2. *Local calibration of individual scan hits* (``pooled``,
       :meth:`TwinResult.rescaled_log10_p`).
       The pooled twins of all hits form a matched empirical null; its ``lambda_q95`` /
       ``lambda_median`` rescale hit p-values like the stratified local null, but matched
       on each hit's own geometry, neighbourhood and per-column MAF. Hits are selected
       because they scored high in this data, so they beat their twins by construction:
       for them the aggregate contrast is **not** a test. When ``targets`` is a hit list
       (``Hits``, ``HitArrays`` or ``ScanResult``; ``selected=None`` detects this) a
       :class:`TwinSelectionWarning` is emitted and the aggregate p-values are None. The
       provenance of a plain array cannot be detected: with ``selected=None`` a
       :class:`TwinTargetsWarning` says that the aggregate p-values assume pre-specified
       targets; pass ``selected=False`` (pre-specified) or ``True`` (hits) explicitly.

    **What twins are for.** Twins calibrate *regional site effects* (LD level, frequency
    spectrum, data quality along the sequence) for **pre-specified** targets. They are not
    a null for hits found inside LD: on neutral coalescent data 5–352 clumped k = 3 window
    hits survive pooled twin rescaling (``validation/results/twins.md`` Q3), because twins
    match geometry and per-site MAF, not the LD pattern inside the tuple. They do not fix
    pooled ancestry either (pooled-twin λ_q95 19.2 at k = 2 on pooled founders, 1.06 with
    super-population strata): structure inflates every tuple of differentiated sites, so
    use sample strata for it.

    **Limits.** With n twins the smallest attainable per-target empirical p-value is
    ``1/(n+1)`` (1/9 for n = 8), and the F(1, n) local-lambda p-value has a heavy tail, so
    twins can never certify a single extreme hit; they calibrate the bulk and the aggregate.
    Twins are not independent of their target when they lie within the LD range (raise
    ``min_shift`` or ``exclusion`` beyond the LD decay length if that matters).

    Twin construction
    -----------------
    search : ``"staged"`` (default; the rules below: ``max_shift`` default, widening levels
        per k, the short-sequence ``min_shift`` fallback) or ``"nearest"`` (M10, plan §21:
        one rule for every k and sequence length). With ``"nearest"`` the match criterion
        (``maf_tol``, validity, exclusion, identifiability, ``ld_match``) is never relaxed
        automatically, and each target's eligible shifts are taken in order of distance,
        from ``min_shift`` outward to the sequence ends, until ``n_twins`` are found; ties
        (left / right) are broken by the seeded hash, so results are deterministic. There is
        no default ``max_shift``, no automatic widening and no short-sequence test. Default
        ``min_shift``: block span + 1; a target with fewer than ``n_twins`` twins there is
        searched again from 1 (overlapping shifts; ``exclusion`` keeps the loci distinct)
        and the search with more twins is kept (``min_shift_level`` 0 or 2). Fewer than
        ``n_twins`` twins is a normal outcome: targets keep the twins they have, targets
        with none are left out of the aggregate, and one ``TwinShortfallWarning`` per call
        summarises it (when at least 10 % of the targets are short or one has no twin).
        ``params["twins_per_target"]`` and ``params["twin_distance"]`` hold the
        distributions (mean, quantiles) of twins per target and of ``|shift|`` (largest
        over blocks); ``max_shift_used`` is the search radius reached and ``n_eligible`` the
        eligible shifts within it. Interactions: an explicit ``min_shift`` is the start
        distance (no fallback); an explicit ``max_shift`` caps the distance; ``widen="auto"``
        means no levels, explicit ``widen`` levels apply as written (shift factors multiply
        an explicit ``max_shift``, tolerance factors relax ``maf_tol`` and are marked by
        ``params["n_widen_tol"]``); ``prefer`` must be unset or ``"nearest"``
        (``"random"`` raises). Every other option (blocks, strata, complete-case data,
        units, ``ld_match``, ``exclude_targets``, ``shortfall``) works as for ``"staged"``.
        Twins are nested in ``n_twins`` at the same ``min_shift_level`` (a larger
        ``n_twins`` can send a target to the overlap fallback). Without ``max_shift`` the
        search may cross the padding between concatenated chromosomes: set ``max_shift``
        below the padding for such layouts.
    blocks : block sizes of the tuples (e.g. ``(2, 2)``; default one block of k sites).
        Inferred from the topology for hit lists.
    block_shift : ``"joint"`` (default; all blocks move by the same shift, the full offset
        pattern is preserved) or ``"independent"`` (each block gets its own nearby shift:
        within-block patterns are preserved, between-block gaps change).
    min_shift, max_shift : ``min_shift <= |shift| <= max_shift`` loci.
        ``min_shift=None`` (default): the block span + 1 (the shifted block is disjoint from
        the original); on short sequences it falls back per target to
        ``min(span + 1, max(1, (L - extent) // 4))`` and then to 1 (overlapping shifts;
        ``exclusion`` keeps the loci distinct) when fewer than ``2 * n_twins`` such shifts
        fit in the sequence (M7.6b) or — on a short sequence (both ends within
        4 x the unwidened ``max_shift``) whose shift range reaches both ends — fewer than
        ``2 * n_twins`` shifts are *eligible* (valid columns, MAF match, exclusion, LD
        match; M7.6c: many constant or filtered columns). Targets with enough eligible
        shifts, and long sequences, keep ``span + 1``. The level used is
        ``min_shift_level``.
        ``max_shift`` is the "regional" radius; ``None`` (default): ``max(200, 2 * span)``
        per target. Both shift limits are capped at ``L - 1`` (also after widening).
        ``n_eligible`` records the eligible shifts per target (summary in
        ``params["eligible_shifts"]``: quantiles, ``threshold`` = ``2 * n_twins``,
        ``n_below_threshold``, ``min_shift_level_counts``).
    exclusion : every twin locus is at least this many loci from every locus of its own
        target (default 1: no shared locus). Set it to the LD decay length for twins that
        are approximately independent of the target.
    maf_match, maf_tol : per-column frequency matching against the corresponding target
        column (MAF = min(f, 1-f)): ``"abs"`` |Δ| <= tol (default 0.1), ``"rel"``
        |Δ| <= tol · MAF, ``"bin"`` same bin of ``maf_edges``. Channels are preserved
        (onehot data); invalid columns are never used.
    exclude_targets : ``"auto"`` (default): twin loci never coincide with any target's
        loci when the targets cover under 10 % of the valid loci, and may otherwise (dense
        target sets would leave few shifts); True / False force it. The resolved value is
        ``params["exclude_targets"]``.
    exclude_unidentifiable : twins whose table is unidentifiable (g2 = 0 by convention,
        not a test) are replaced by the next eligible shift, and unidentifiable targets are
        left out of the aggregate (default True; otherwise the two sides would be treated
        differently and the contrast biased).
    prefer : ``"random"`` (default with ``search="staged"``; uniform among eligible shifts)
        or ``"nearest"`` (the default, and the only value, with ``search="nearest"``).
        Eligible shifts are taken in a key order hashed from ``seed``, the target's columns
        and the shift. Unidentifiable candidates are replaced in rounds (pool doubled until
        ``n_twins`` identifiable twins are found or the eligible shifts run out), so the
        twins are the first ``n_twins`` identifiable eligible shifts in key order: nested in
        ``n_twins`` (the first n twins are the same for every larger n, at the same
        ``widen_level``) and deterministic.
    widen : ``"auto"`` (default: at k >= 4 the shift-only levels
        ``((2, 1), (4, 1), (8, 1), (16, 1))``; at k = 3 the same followed by ``(16, 2)``,
        ``(16, 4)`` as a last resort for targets still short of twins (in practice short
        sequences, where the shift range is capped at ``L - 1``); this k = 3 exception is
        empirical, not derived (the same loosening was anti-conservative at k = 2 and k = 4;
        at k = 3 it moves z_rank both ways inside the calibration gate and keeps twins and
        power on short, rare-variant and phylogeny data; evidence table in STATISTICS.md, "The k = 3 tolerance exception is empirical", and
        ``validation/results/twins_k3_exception.md``, plan §21.6); at k = 2
        ``((2, 1), (4, 1))``, shift range only and only for targets on a short sequence
        whose unwidened range does not reach both ends,
        ``params["widen_scope"] = "short_sequence"``; long-sequence k = 2 targets are never
        widened), None / False (none), True
        (``((2, 1), (2, 2), (4, 4))``) or a sequence of ``(shift_factor, tol_factor)``
        levels. An explicit sequence applies as written to every target that is short of
        twins, at any k and on any sequence length (``params["widen_scope"] = "all"``).
        **k = 2 tolerance tail (opt-in):** ``widen=hgsse.calibrate.WIDEN_K2_TOLERANCE_TAIL``
        (``((2, 1), (4, 1), (16, 2), (16, 4))``) adds two MAF-tolerance levels and finds
        7.5-8 twins of 8 on short sequences with many invalid columns (the shift range alone:
        2-6). It is not the default because on real short-sequence data (HIVdb, plan §20.4;
        also Neisseria MLST and chrMT nulls, plan §21.8) it made the aggregate p of pre-specified k = 2 targets anti-conservative (z_rank mean
        +0.14 to +0.66, 5 % rejection up to 18 %); with it, read the twins for lambda-style
        rescaling (pooled lambda, ``log10_p_twin``), not the aggregate p.
        ``params["widen_tol_available"]``, ``params["widen_tol_scope"]`` (``"all"`` or
        ``"none"``) and ``params["n_widen_tol"]`` (targets whose kept draw came from a
        tolerance level) record whether a tolerance level was available and used.
        Targets with fewer than ``n_twins`` twins are redrawn at the next level
        (``max_shift`` and ``maf_tol`` multiplied; in ``"bin"`` mode a tol factor of 2 allows
        adjacent bins); the level used is ``widen_level``. At k >= 4 the default never
        relaxes the MAF tolerance: the targets that are short of twins are the sparse ones
        (rare sites), and relaxing their tolerance pairs them with less sparse twins, whose
        null g2 is smaller (z_rank +0.27 on real EUR k = 4 nulls with ``True``'s levels,
        +0.06 to +0.11 with the shift-only levels;
        ``validation/repro/repro_twins_k4_widen.py``). Levels with a tol factor > 1
        (``True``) find more twins but bias the aggregate test at k >= 4.
    ld_match, ld_tol : opt-in matching on the LD inside the tuple (M7.10; default None,
        off). The site pairs inside each shifted unit (all pairs for ``block_shift="joint"``,
        within-block pairs otherwise) keep their lags under a shift, so a twin's LD is
        compared pair by pair with the target's: ``"r2"`` requires the mean pairwise r² to
        be within ``ld_tol`` (default 0.05) of the target's; ``"margins"`` requires every
        pair's correlation, oriented to the minor alleles, within ``ld_tol`` (default 0.1),
        which with the per-site MAF match matches the pairwise tables (the (k−1)-way
        margins of a k = 3 test). ``ld_tol`` is not relaxed by widening. Correlations come
        from popcounts of the packed columns (complete-case data: approximated over all
        samples). The result then carries ``ld_target`` (mean r² inside each target) and
        ``ld_twin`` (per twin). Stricter matching leaves fewer eligible shifts: check
        ``shortfall``. Measured in ``validation/results/twins_ld.md``.
    shortfall : policy for targets that still have fewer than ``n_twins`` twins:
        ``"keep"`` (use what exists, flagged; targets with no twin are not used),
        ``"drop"`` (only complete targets enter the aggregate) or ``"raise"``. Under both
        searches one :class:`TwinShortfallWarning` per call reports a short outcome (at
        least 10 % of the targets short of ``n_twins``, or a target with none): the shares
        of short targets and of targets with none, the median twins found and what to
        change (M7.12; before, the staged search warned whenever the median target had
        fewer than ``2 * n_twins`` eligible shifts). ``params["twins_per_target"]`` holds
        the distribution of twins per target (``n_short``, ``n_no_twins``).

    Scoring and tests
    -----------------
    metric : ``"g2"`` (default), ``"z"`` (signed), ``"abs_z"``, ``"coinfo"`` or
        ``"parity"`` (absolute values, as scan scores). g2 and z of every twin are
        always kept.
    alternative : ``"greater"`` (default; targets exceed their background),
        ``"two-sided"`` or ``"less"``, for the aggregate p-values.
    n_permutations : Monte Carlo randomisation replicates for ``p_perm_mc`` (0 to skip).
    selected : True if the targets were selected by the statistic on this data (hits),
        False if they were pre-specified. None (default): True for Hits / HitArrays /
        ScanResult; for arrays False, with a :class:`TwinTargetsWarning`
        (``params["targets_prespecified"] = "assumed"``).
    units : ``"columns"`` (default; targets are column indices) or ``"loci"`` (with
        ``channels`` when ``ds.c > 1``).
    n_threads : threads for the batched scoring; stacklevel : of the selection warning.
    min_complete : complete-case datasets (M7.3): targets and twins are scored on their
        complete-case tables, and a tuple with fewer than ``min_complete`` complete samples
        (default 1) counts as unidentifiable, as in the scan.

    Sample strata (M6b)
    -------------------
    strata : None (default), per-sample labels (as for ``scan(..., strata=)``), a
        :class:`hgsse.strata.SampleStrata` or a helper result
        (:func:`hgsse.strata.strata_from_labels`, ``strata_from_pcs``, ...). Targets and
        twins are then scored with the **stratified** statistic, exactly as a stratified
        scan annotates its hits: ``g2`` holds ``g2_common`` (``strata_score="common"``,
        default) and ``z`` its signed root; with ``strata_score="sum"`` ``g2`` holds the
        χ²₁-equivalent of ``g2_sum`` (the χ²₁ value with the same p-value as
        ``g2_sum ~ χ²_{n_informative}``), so the pooled lambda and the rescaled p-values stay
        on the χ²₁ scale. "Unidentifiable" means no informative stratum. ``coinfo`` and
        ``parity`` stay pooled. ``min_stratum_size`` as in ``scan`` (default 20).
        ``ScanResult.twins()`` / ``Hits.twins()`` pass the scan's strata automatically.

    Aggregate statistics (``TwinResult.aggregate``): ``z_rank`` (**primary**, also as
    ``z`` / ``p`` / ``log10_p``) = sum of the targets' ranks among their twins (a
    generalised sign test, robust to outliers and to right-skewed contrasts); secondary:
    ``z_perm`` = randomisation test valid under exchangeability of target and twins within
    each set (the target label is re-drawn uniformly per set; normal approximation with the
    exact conditional variance), ``p_perm_mc`` its Monte Carlo version; ``z_paired`` = mean
    contrast / standard error (contrast = target − mean of its twins).
    """
    import time
    import warnings

    from ._native import core

    t0 = time.perf_counter()
    n_twins = int(n_twins)
    if n_twins < 1:
        raise ValueError("n_twins must be >= 1")
    if metric not in _TWIN_METRICS:
        raise ValueError(f"unknown twin metric {metric!r}; expected one of {_TWIN_METRICS}")
    if block_shift not in ("joint", "independent"):
        raise ValueError("block_shift must be 'joint' or 'independent'")
    if search not in ("staged", "nearest"):
        raise ValueError("search must be 'staged' or 'nearest'")
    if prefer is None:
        prefer = "nearest" if search == "nearest" else "random"
    if prefer not in ("random", "nearest"):
        raise ValueError("prefer must be 'random' or 'nearest'")
    nearest = search == "nearest"
    if nearest and prefer != "nearest":
        raise ValueError("search='nearest' takes eligible shifts in order of distance; "
                         "prefer='random' contradicts it (leave prefer unset)")
    if shortfall not in ("keep", "drop", "raise"):
        raise ValueError("shortfall must be 'keep', 'drop' or 'raise'")
    if alternative not in ("greater", "less", "two-sided"):
        raise ValueError("alternative must be 'greater', 'less' or 'two-sided'")
    if max_shift is not None and int(max_shift) < 1:
        raise ValueError("max_shift must be >= 1")
    if min_shift is not None and int(min_shift) < 1:
        raise ValueError("min_shift must be >= 1")
    exclusion = int(exclusion)
    if exclusion < 1:
        raise ValueError("exclusion must be >= 1")
    _maf_matcher(maf_match, float(maf_tol))  # validate mode
    if not (exclude_targets == "auto" or isinstance(exclude_targets, (bool, np.bool_))):
        raise ValueError("exclude_targets must be 'auto', True or False")
    if ld_match is not None and ld_match not in _LD_MATCH_MODES:
        raise ValueError(f"ld_match must be None or one of {_LD_MATCH_MODES}")
    if ld_tol is not None and ld_match is None:
        raise ValueError("ld_tol needs ld_match=")
    if ld_match is not None:
        ld_tol = _LD_TOL_DEFAULT[ld_match] if ld_tol is None else float(ld_tol)
        if not ld_tol >= 0:
            raise ValueError("ld_tol must be >= 0")

    cols, is_hits = _coerce_targets(ds, targets, units, channels)
    nt = 0 if n_threads is None else int(n_threads)
    score_cols, strata_info = _twin_scorer(ds, strata, min_stratum_size, strata_score, metric,
                                           nt,
                                           min_complete=min_complete)
    prespecified = "declared"
    if selected is None:
        selected = is_hits
        if not is_hits and cols.shape[0]:
            prespecified = "assumed"
            warnings.warn(_PRESPECIFIED_NOTE, TwinTargetsWarning, stacklevel=int(stacklevel))
    selected = bool(selected)
    if selected:
        prespecified = "no"
        warnings.warn(_SELECTION_NOTE, TwinSelectionWarning, stacklevel=int(stacklevel))
    n, k = cols.shape
    if blocks is None or len(tuple(blocks)) == 0:
        blocks = (k,)
    blocks = tuple(int(b) for b in blocks)
    if n and (sum(blocks) != k or min(blocks) < 1):
        raise ValueError(f"blocks {blocks} do not sum to the tuple size k = {k}")
    widen_req = widen
    widen_short_only = False
    if isinstance(widen, str):
        if widen != "auto":
            raise ValueError("widen must be 'auto', None, True or a sequence of levels")
        if nearest:     # M10: one search over the whole range, no automatic levels
            widen = None
        else:
            widen = _AUTO_WIDEN if k >= 4 else _AUTO_WIDEN_K3 if k == 3 else _AUTO_WIDEN_K2
            widen_short_only = k <= 2
    if widen is True:
        widen = _DEFAULT_WIDEN
    levels = [(1.0, 1.0)] + [(float(a), float(b)) for a, b in (widen or ())]

    L, c = int(ds.L), int(ds.c)
    valid = np.asarray(ds.col_valid) != 0
    maf = np.minimum(ds.col_freq, 1.0 - ds.col_freq).astype(np.float64)
    edges = np.asarray(sorted(float(e) for e in maf_edges), dtype=np.float64)
    feat = _maf_feature(maf_match, maf, edges)
    loci = cols // c
    ch = cols % c
    tfeat = feat[cols]
    colok = valid.copy()
    # exclude_targets="auto": exclude target loci from twin positions only when the targets
    # cover under 10 % of the (valid) loci; denser target sets would leave few shifts.
    n_valid_loci = int(valid.reshape(L, c).any(axis=1).sum()) if L else 0
    target_cover = (np.unique(loci).size / max(n_valid_loci, 1)) if n else 0.0
    if exclude_targets == "auto":
        excl = bool(target_cover < _EXCLUDE_TARGETS_MAX_COVER)
    else:
        excl = bool(exclude_targets)
    if excl and n:
        tmask = np.zeros(L, dtype=bool)
        tmask[loci.ravel()] = True
        colok &= np.repeat(~tmask, c)
    h = np.full(n, _splitmix(_seed64(seed)), dtype=np.uint64)
    for j in range(k):
        h = _splitmix(h ^ cols[:, j].astype(np.uint64))
    base_pool = n_twins + (n_twins // 2 + 2 if exclude_unidentifiable else 0)
    nb = len(blocks)
    units_ = _shift_units(loci, blocks, block_shift) if n else []
    Lcap = max(1, L - 1)
    span_t = (np.max(np.stack([u[1] for u in units_]), axis=0) if n
              else np.zeros(0, np.int64))
    r_start = np.minimum(np.maximum(200, 2 * span_t), Lcap).astype(np.int64)
    if max_shift is not None:
        mx0 = np.full(n, min(int(max_shift), Lcap), dtype=np.int64)
    elif nearest:           # M10: no default max_shift, the search runs to the sequence ends
        mx0 = np.full(n, Lcap, dtype=np.int64)
    else:                   # max(200, 2 x span), capped at L - 1
        mx0 = r_start
    need_geo = 2 * n_twins
    # M7.6c: a target is on a short sequence when both sequence ends lie within
    # _SHORT_SEQ_FACTOR default shift radii (mx0). Only there does the min_shift fallback
    # follow the eligible shifts, and only there does k = 2 "auto" widen.
    reach = (np.maximum(loci.min(axis=1), L - 1 - loci.max(axis=1)) if n
             else np.zeros(0, np.int64))
    short_seq = reach <= _SHORT_SEQ_FACTOR * mx0
    # k = 2 "auto": per-level gates. Shift-only levels: short-sequence targets whose unwidened
    # range does not reach both ends (a wider range adds nothing otherwise). A tolerance level
    # would gate on every short-sequence target (M7.6d), but since M7.6e the k = 2 "auto"
    # levels have none (the tail is opt-in via explicit levels, which are not gated).
    # Long sequences: never widened.
    widen_gates = None
    if widen_short_only and n:
        shift_gate = short_seq & (mx0 < reach)
        widen_gates = [None] + [short_seq if ft > 1.0 else shift_gate
                                for _, ft in levels[1:]]
    ld_units = ld_table = None
    if ld_match is not None and n:
        ld_units, ld_table = _ld_units(ds, loci, ch, units_, ld_match)

    tw_cols = np.full((n, n_twins, k), -1, dtype=np.int64)
    tw_shift = np.zeros((n, n_twins, nb), dtype=np.int64)
    tw = {key: np.full((n, n_twins), np.nan) for key in ("score", "g2", "z")}
    n_found = np.zeros(n, dtype=np.int64)
    wl = np.zeros(n, dtype=np.int8)
    n_elig = np.zeros(n, dtype=np.int64)
    ms_used = np.zeros(n, dtype=np.int64)
    ms_level = np.full(n, -1, dtype=np.int8)
    mx_used = mx0.copy()
    pending = np.arange(n)
    for lvl, (fs, ft) in enumerate(levels):
        if pending.size == 0:
            break
        todo = pending
        if lvl > 0 and widen_gates is not None:     # k = 2 "auto": short sequences only
            todo = pending[widen_gates[lvl][pending]]
            if todo.size == 0:
                continue
        mx_l = np.minimum(np.maximum(1, np.round(mx0[todo] * fs)), Lcap).astype(np.int64)
        matcher = _maf_matcher(maf_match, float(maf_tol) * ft, ft)
        ld_l = None
        if ld_units is not None:
            ld_l = _ld_rows(dict(mode=ld_match, tol=ld_tol, table=ld_table,
                                 units=ld_units), todo)
        if min_shift is None and nearest:     # M10: span + 1 per shifted unit, fixed
            msu = [np.asarray(u[1][todo] + 1, dtype=np.int64) for u in units_]
            lev = np.zeros(todo.size, dtype=np.int8)
        elif min_shift is None:
            def _count(sub, msu_sub, _todo=todo, _mx=mx_l, _m=matcher, _ld=ld_l):
                r = _todo[sub]
                return _draw_twins(
                    loci[r], ch[r], tfeat[r], h[r], blocks=blocks, block_shift=block_shift,
                    min_shift=msu_sub, max_shift=_mx[sub], L=L, c=c, colok=colok, feat=feat,
                    matcher=_m, exclusion=exclusion, prefer=prefer, n_pool=1,
                    ld=_ld_rows(_ld, sub))[3]
            msu, lev = _default_min_shift_levels(units_, todo, L, mx_l, need_geo, _count,
                                                 short_seq[todo])
        else:
            msu = [np.full(todo.size, int(min_shift), dtype=np.int64) for _ in units_]
            lev = np.full(todo.size, -1, dtype=np.int8)
        draw_kw = dict(blocks=blocks, block_shift=block_shift, min_shift=msu, max_shift=mx_l,
                       L=L, c=c, colok=colok, feat=feat, matcher=matcher, exclusion=exclusion,
                       prefer=prefer, n_pool=base_pool, n_twins=n_twins,
                       exclude_unidentifiable=exclude_unidentifiable, ld=ld_l)
        if nearest:
            cc, ss, ok, nel, unid, sc, mx_l = _nearest_pool_rounds(
                loci[todo], ch[todo], tfeat[todo], h[todo], score_cols, metric,
                r0=r_start[todo], **draw_kw)
            if min_shift is None and _NEAREST_OVERLAP_FALLBACK:
                # M10: a target short of twins at span + 1 is searched again from 1
                # (overlapping shifts; exclusion keeps the loci distinct); the search with
                # more twins is kept
                sh = np.flatnonzero(ok.sum(axis=1) < n_twins)
                if sh.size:
                    msu1 = [np.ones(sh.size, dtype=np.int64) for _ in units_]
                    kw1 = dict(draw_kw, min_shift=msu1, max_shift=mx0[todo][sh],
                               ld=_ld_rows(ld_l, sh))
                    c1, s1, o1, n1, _u1, sc1, r1 = _nearest_pool_rounds(
                        loci[todo[sh]], ch[todo[sh]], tfeat[todo[sh]], h[todo[sh]],
                        score_cols, metric, r0=r_start[todo[sh]], **kw1)
                    bt = o1.sum(axis=1) > ok[sh].sum(axis=1)
                    w = sh[bt]
                    cc[w], ss[w], ok[w], nel[w], mx_l[w] = c1[bt], s1[bt], o1[bt], n1[bt], r1[bt]
                    for key in sc:
                        sc[key][w] = sc1[key][bt]
                    for u in msu:
                        u[w] = 1
                    lev[w] = 2
        else:
            cc, ss, ok, nel, unid, sc = _twin_pool_rounds(
                loci[todo], ch[todo], tfeat[todo], h[todo], score_cols, metric, **draw_kw)
        usable = ok & ~unid if exclude_unidentifiable else ok
        keep = usable & (np.cumsum(usable, axis=1) <= n_twins)
        order = np.argsort(~keep, axis=1, kind="stable")[:, :n_twins]
        kp = np.take_along_axis(keep, order, 1)
        nf = kp.sum(axis=1)
        better = (nf > n_found[todo]) | (lvl == 0)     # a wider level never loses twins
        upd, kp, order = todo[better], kp[better], order[better]
        tw_cols[upd] = np.where(kp[:, :, None],
                                np.take_along_axis(cc[better], order[:, :, None], 1), -1)
        tw_shift[upd] = np.where(kp[:, :, None],
                                 np.take_along_axis(ss[better], order[:, :, None], 1), 0)
        for key in sc:
            tw[key][upd] = np.where(kp, np.take_along_axis(sc[key][better], order, 1), np.nan)
        n_found[upd] = nf[better]
        wl[upd] = lvl
        n_elig[upd] = nel[better]
        ms_used[upd] = np.min(np.stack(msu), axis=0)[better]
        ms_level[upd] = lev[better]
        mx_used[upd] = mx_l[better]
        pending = pending[n_found[pending] < n_twins]
    short = n_found < n_twins
    tw_dist = None
    if nearest:
        # M10: fewer than n_twins is a normal outcome; one summary warning per call
        found = tw_cols[:, :, 0] >= 0
        tw_dist = np.abs(tw_shift).max(axis=2)[found] if n else np.zeros(0, np.int64)
        if n and (short.mean() >= _NEAREST_WARN_SHORT or (n_found == 0).any()):
            q = np.quantile(n_found, (0.1, 0.5))
            warnings.warn(
                f"search='nearest': {int(short.sum())} of {n} targets have fewer than "
                f"{n_twins} matched twins (twins per target: median {q[1]:g}, 10 % quantile "
                f"{q[0]:g}; {int((n_found == 0).sum())} with none, left out of the "
                "aggregate). The match criterion is never relaxed, so this is the number of "
                "matched twins the data hold; see params['twins_per_target']",
                TwinShortfallWarning, stacklevel=int(stacklevel))
    elif n and (short.mean() >= _NEAREST_WARN_SHORT or (n_found == 0).any()):
        # M7.12: one warning per call, only when the outcome is short (the same rule as
        # search="nearest"); it used to fire whenever the median target had fewer than
        # 2 x n_twins eligible shifts, even when nearly every target had all its twins.
        # The eligible-shift numbers stay in params["eligible_shifts"].
        q = np.quantile(n_found, (0.1, 0.5))
        n_none = int((n_found == 0).sum())
        warnings.warn(
            f"{int(short.sum())} of {n} targets ({short.mean():.0%}) have fewer than "
            f"{n_twins} matched twins and {n_none} ({n_none / n:.0%}) have none, left out of "
            f"the aggregate (twins per target: median {q[1]:g}, 10 % quantile {q[0]:g}; "
            f"eligible shifts per target: median {float(np.median(n_elig)):g}). The rank "
            "test is valid with fewer twins but has less power. For more twins: a larger "
            "max_shift or widen= shift levels, exclude_targets=False when targets are dense, "
            "or fewer n_twins; loosening maf_tol (or widen= tolerance levels) finds more "
            "twins but can bias the aggregate p. See params['twins_per_target'] and "
            "params['eligible_shifts']",
            TwinShortfallWarning, stacklevel=int(stacklevel))
    if shortfall == "raise" and short.any():
        raise ValueError(f"{int(short.sum())} of {n} targets have fewer than {n_twins} "
                         f"eligible twins (widen the shift range or MAF tolerance, or use "
                         f"shortfall='keep')")

    # Score the targets.
    if n:
        a = score_cols(cols)
        t_score = _metric_values(a, metric)
        t_g2, t_z = np.asarray(a["g2"], float), np.asarray(a["z"], float)
        t_unid = a["unidentifiable"].astype(bool)
    else:
        t_score = t_g2 = t_z = np.zeros(0)
        t_unid = np.zeros(0, dtype=bool)
    t_valid = valid[cols].all(axis=1) if n else np.zeros(0, dtype=bool)
    used = t_valid & (n_found > 0)
    if exclude_unidentifiable:     # not tests (g2 = 0 by convention); twins exclude them too
        used &= ~t_unid
    if shortfall == "drop":
        used &= ~short

    # Per-target statistics.
    W = tw["score"]
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        t_mean = np.nanmean(W, axis=1)
        t_med = np.nanmedian(W, axis=1)
        t_sd = np.where(n_found > 1, np.nanstd(W, axis=1, ddof=1), np.nan)
        contrast = t_score - t_mean
        ratio = t_score / t_mean
        nfz = np.maximum(n_found, 1)
        below = (W < t_score[:, None]).sum(axis=1) + 0.5 * (W == t_score[:, None]).sum(axis=1)
        rank = np.where(n_found > 0, below, np.nan)
        geq = (W >= t_score[:, None]).sum(axis=1)
        emp_p = np.where(n_found > 0, (1.0 + geq) / (n_found + 1.0), np.nan)
        lam_i = np.nanmean(tw["g2"], axis=1)
        fr = t_g2 / lam_i
        lpf = np.where(n_found > 0, stats.f.logsf(fr, 1, nfz) / _LN10, np.nan)
    ld_target = ld_twin = None
    if ld_units is not None:
        ld_target, ld_twin = _ld_summaries(ld_units, ld_table, loci, tw_cols // c)
    agg = _twin_aggregate(t_score, W, used, alternative=alternative,
                          n_permutations=n_permutations, seed=seed, selected=selected)
    pool = tw["g2"][used]
    pool = pool[np.isfinite(pool)]
    pooled = dict(n=int(pool.size))
    if pool.size:
        pooled.update(
            mean=float(pool.mean()), median=float(np.median(pool)),
            q95=float(np.quantile(pool, 0.95)),
            lambda_median=float(np.median(pool) / CHI2_1_MEDIAN),
            lambda_q95=float(np.quantile(pool, 0.95) / stats.chi2.ppf(0.95, 1)),
            lambda_mean=float(pool.mean()))
    params = dict(blocks=list(blocks), block_shift=block_shift,
                  min_shift=None if min_shift is None else int(min_shift),
                  max_shift=None if max_shift is None else int(max_shift),
                  exclusion=exclusion, maf_match=maf_match,
                  maf_tol=float(maf_tol), maf_edges=edges.tolist(),
                  exclude_targets=excl,
                  exclude_targets_requested=(exclude_targets if isinstance(exclude_targets, str)
                                             else bool(exclude_targets)),
                  target_locus_cover=float(target_cover),
                  exclude_unidentifiable=bool(exclude_unidentifiable), prefer=prefer,
                  widen=[list(x) for x in levels[1:]],
                  widen_scope="short_sequence" if widen_short_only else "all",
                  # M7.6d: whether a level relaxes the MAF tolerance, where, and for how many
                  # targets the kept draw came from such a level
                  widen_tol_available=bool(any(ft > 1.0 for _, ft in levels[1:])),
                  widen_tol_scope=("short_sequence" if widen_short_only else "all")
                  if any(ft > 1.0 for _, ft in levels[1:]) else "none",
                  n_widen_tol=int((np.array([ft for _, ft in levels])[wl.astype(np.int64)]
                                   > 1.0).sum()),
                  widen_requested=(widen_req if isinstance(widen_req, str) or widen_req is None
                                   else bool(widen_req) if isinstance(widen_req, bool)
                                   else "levels"),
                  targets_prespecified=prespecified, shortfall=shortfall,
                  alternative=alternative, n_permutations=int(n_permutations),
                  seed=_jseed(seed), units=units, ld_match=ld_match,
                  ld_tol=None if ld_match is None else float(ld_tol), search=search)
    params["twins_per_target"] = dict(_quantile_summary(n_found), n_short=int(short.sum()),
                                      n_no_twins=int((n_found == 0).sum()))
    if nearest:
        params["twin_distance"] = _quantile_summary(tw_dist)
    else:
        # M7.12: what the pre-M7.12 shortfall warning reported (median eligible shifts
        # against 2 x n_twins), kept as numbers rather than as a warning
        params["eligible_shifts"] = dict(
            _quantile_summary(n_elig), threshold=need_geo,
            n_below_threshold=int((n_elig < need_geo).sum()),
            min_shift_level_counts={str(int(v)): int(c_) for v, c_ in
                                    zip(*np.unique(ms_level, return_counts=True))})
    if ld_units is not None:
        params["ld_pairs_per_target"] = int(sum(u["row"].shape[1] for u in ld_units
                                                if u is not None))
    if strata_info is not None:
        params["strata"] = strata_info
    return TwinResult(
        n_twins=n_twins, metric=metric, params=params, selected=selected,
        target_columns=cols, target_loci=loci, target_score=t_score, target_g2=t_g2,
        target_z=t_z, target_valid=t_valid, target_unidentifiable=t_unid,
        twin_columns=tw_cols, twin_shift=tw_shift, twin_score=W, twin_g2=tw["g2"],
        twin_z=tw["z"], n_found=n_found, shortfall=short, widen_level=wl, used=used,
        twin_mean=t_mean, twin_median=t_med, twin_sd=t_sd, contrast=contrast, ratio=ratio,
        rank=rank, emp_p=emp_p, twin_lambda=lam_i, log10_p_f=lpf, aggregate=agg,
        pooled=pooled, seconds=time.perf_counter() - t0, n_eligible=n_elig,
        min_shift_used=ms_used, min_shift_level=ms_level, max_shift_used=mx_used,
        ld_target=ld_target, ld_twin=ld_twin)


# =======================================================================================
# M6b: inflation by order with and without sample strata, next to the twins contrast
# =======================================================================================
_SR_ALPHAS = (0.05, 0.01, 0.001)
_SR_KEYS = ("05", "01", "001")


def sample_candidates(topology, L: int, c: int, col_valid, n: int, seed=0):
    """Uniform random sample of ``n`` valid candidates of ``topology`` (with replacement,
    by rejection sampling of ranks; holes and candidates with an invalid column are
    rejected). If the topology has at most ``n`` candidates all valid ones are returned.
    Returns ``(loci (n, k), columns (n, k), kind)`` with kind ``"all"`` or
    ``"random_with_replacement"``."""
    rng = np.random.default_rng(seed)
    total = topology.count(L, c)
    cv = np.ones(L * c, bool) if col_valid is None else np.asarray(col_valid) != 0
    if total <= n:
        _, loci, cols = topology.enumerate(L, c)
        ok = cv[cols].all(axis=1)
        return np.ascontiguousarray(loci[ok]), np.ascontiguousarray(cols[ok]), "all"
    size = topology.rank_space_size(L, c)
    loci, cols = [], []
    guard = 0
    while len(loci) < n:
        guard += 1
        if guard > 200:
            raise RuntimeError("could not sample valid candidates (too sparse rank space)")
        for r in rng.integers(0, size, size=4 * n):
            d = topology.decode(int(r), L, c)
            if d is None or not cv[list(d[1])].all():
                continue
            loci.append(d[0])
            cols.append(d[1])
            if len(loci) >= n:
                break
    return (np.asarray(loci, dtype=np.int64), np.asarray(cols, dtype=np.int64),
            "random_with_replacement")


def _default_design(ds, k: int, target: float = 2e6, seed=0):
    """Unlinked tuples: consecutive sites at least the LD decay length ``g`` apart and at
    most ``g + w``, ``w`` chosen for about ``target`` candidates (up to 3 blocks, as the
    engine allows; sites inside a block are spaced like the blocks)."""
    from .topology import Topology
    from .tuner import ld_decay

    L = int(ds.L)
    dec = int(ld_decay(ds, seed=seed).get("decay_length", 1) or 1)
    g = max(1, min(dec + 1, (L - 1) // max(k, 2)))
    w = max(1, int(round((target / max(L, 1)) ** (1.0 / max(k - 1, 1)))))
    if k == 1:
        return Topology.window(1, 1)
    from itertools import product
    nb = min(k, 3)                       # the engine supports at most 3 blocks
    sizes = [k // nb + (1 if i < k % nb else 0) for i in range(nb)]
    diffs = range(g, g + w + 1)
    pats = []
    for b in sizes:                      # within a block: consecutive sites g..g+w apart
        if b == 1:
            pats.append([()])
        else:
            pats.append([tuple(np.cumsum(d).tolist()) for d in product(diffs, repeat=b - 1)])
    return Topology.from_patterns(pats, gaps=[(g, g + w)] * (nb - 1))


def _norm_labelings(strata) -> dict:
    if strata is None:
        return {}
    if isinstance(strata, dict):
        return {str(k): v for k, v in strata.items()}
    return {"strata": strata}


def _sample_stats(g2, lp, lpe, unid) -> dict:
    keep = ~unid
    n = int(g2.size)
    out = dict(n_sample=n, sample_testable_fraction=float(keep.mean()) if n else None)
    if keep.any():
        g = g2[keep]
        out["sample_lambda_gc"] = float(np.median(g) / CHI2_1_MEDIAN)
        out["sample_lambda_q95"] = float(np.quantile(g, 0.95) / stats.chi2.ppf(0.95, 1))
        for al, key in zip(_SR_ALPHAS, _SR_KEYS):
            t = math.log10(al)
            out[f"rej_{key}"] = float(np.mean(lp[keep] <= t))
            if lpe is not None:
                out[f"rej_exact_{key}"] = float(np.mean(lpe[keep] <= t))
    return out


@dataclass
class StructureReport:
    """Result of :func:`structure_report` (``to_dict()`` is JSON-friendly; ``print()``)."""

    rows: list
    twins: list
    design: dict
    recommendation: str
    treatments: list
    findings: list
    params: dict
    seconds: float = 0.0
    relatedness: dict | None = None

    def to_dict(self) -> dict:
        return _clean_json(dict(format="hgsse.structure_report/1", rows=self.rows,
                                twins=self.twins, design=self.design,
                                recommendation=self.recommendation,
                                treatments=self.treatments, findings=self.findings,
                                params=self.params, seconds=self.seconds,
                                relatedness=self.relatedness))

    def table(self) -> str:
        def f(x, nd=2):
            if x is None or (isinstance(x, float) and not math.isfinite(x)):
                return "n/a"
            return format(x, f".{nd}f")

        def pct(x):
            return "n/a" if x is None else f"{100 * x:.2f}%"

        lines = ["k  labeling          strata  λ_gc     λ_q95    testable  rej5%   rej1%   "
                 "rej0.1%  Bonf    twin λ_q95"]
        tw = {(t["k"], t["labeling"]): t for t in self.twins}
        for r in self.rows:
            lg = ("≥" if r.get("lambda_gc_censored") else "") + f(r.get("lambda_gc"))
            lq = ("≥" if r.get("lambda_q95_censored") else "") + f(r.get("lambda_q95"))
            t = tw.get((r["k"], r["labeling"]))
            nb = r.get("n_bonferroni")
            nbs = "n/a" if nb is None else (("≥" if r.get("bonferroni_truncated") else "")
                                             + str(nb))
            lines.append(
                f"{r['k']:<2d} {r['labeling'][:17]:<17s} {r.get('n_counted_strata', 1):>6} "
                f"{lg:>8s} {lq:>8s} {pct(r.get('testable_fraction')):>9s} "
                f"{pct(r.get('rej_05')):>7s} {pct(r.get('rej_01')):>7s} "
                f"{pct(r.get('rej_001')):>8s} {nbs:>5s}   "
                f"{f(t['lambda_q95']) if t else '-':>8s}")
        return "\n".join(lines)

    def summary(self) -> str:
        out = [f"structure report: {len(self.rows)} rows, design "
               + "; ".join(f"k={k}: {v}" for k, v in self.design.items()),
               self.table(), "", "Findings:"]
        out += [f"  - {x}" for x in self.findings]
        out += ["", f"Recommendation ({', '.join(self.treatments)}): {self.recommendation}"]
        return "\n".join(out)

    def print(self, file=None) -> None:
        import sys
        print(self.summary(), file=file or sys.stdout)

    def __repr__(self) -> str:
        return f"StructureReport(rows={len(self.rows)}, treatments={self.treatments})"


def structure_report(ds, topology=None, ks=(2, 3, 4), *, strata=None, twins: bool = True,
                     n_candidates: int = 20000, n_twin_targets: int = 2000, n_twins: int = 8,
                     scan: bool = True, max_scan_candidates: float = 5e7,
                     bonferroni_top_k: int = 10000, exact: bool = False,
                     min_stratum_size: int | None = None, tol: float = 1.15,
                     twin_kwargs: dict | None = None, seed=0,
                     n_threads: int | None = None, device: str = "auto",
                     groups=None, relatedness: bool = True,
                     relatedness_samples: int = 600, relatedness_markers: int = 3000,
                     expected_freq: float | None = None) -> StructureReport:
    """Inflation by order k, without and with sample strata, next to the twins contrast.

    For each order in ``ks`` and each labeling (``"none"`` plus every entry of ``strata``:
    labels, a helper result such as :func:`hgsse.strata.strata_from_pcs`, or a dict of
    named labelings) it reports

    * from a scan of the design (when ``scan`` and the design has at most
      ``max_scan_candidates`` candidates): ``lambda_gc`` and ``lambda_q95`` with their
      censoring flags (``ScanResult``), the testable fraction (``n_testable /
      n_evaluated``) and the Bonferroni count at 0.05 (``n_bonferroni``, retained up to
      ``bonferroni_top_k``; ``bonferroni_truncated`` marks a lower bound);
    * from ``n_candidates`` random candidates of the design (always): the sample λ's, the
      testable fraction and the asymptotic 5 % / 1 % / 0.1 % rejection rates (``exact``:
      also exact-p rates) of the stratified statistic (``g2_common``);
    * with ``twins``: twins (:func:`twin_background`, ``selected=False``, random targets
      from the sample, ``n_twin_targets`` of them) scored with the same statistic; the
      pooled-twin λ_q95 next to the targets' own λ_q95 says whether the inflation is
      regional (twins differ from the global value: local rescaling helps) or uniform
      along the sequence (sample-side structure: needs strata or another sample-side
      control).  Twins are drawn with ``block_shift="independent"`` and
      ``exclude_targets=False`` (random targets cover most loci); override with
      ``twin_kwargs``.

    ``topology``: None (a default "unlinked" design per k: consecutive sites at least the
    LD decay length apart, about 2·10⁶ candidates), a dict ``{k: Topology}`` or a
    callable ``k -> Topology``.  Use a design that is a null for your data (sites beyond LD,
    e.g. different chromosomes); window designs inside LD carry real haplotype terms.

    **Relatedness** (``relatedness=True``; :func:`relatedness_check`): with ``groups``
    (family / pedigree / sibling-group labels, one per sample) the related samples are
    counted from the labels; without them pairwise identity-by-state
    (:func:`hgsse.samples.relatedness`) on up to ``relatedness_samples`` random samples
    and ``relatedness_markers`` evenly spaced valid columns flags an excess of
    high-identity pairs (close relatives, duplicates) or of low-identity pairs
    (complementary siblings, e.g. tetrad spores) beyond a normal fit to the bulk, and,
    with ``expected_freq`` (crosses: 0.5), an allele-frequency dispersion away from the
    binomial one. A flag adds ``dedup`` ("one per family") to the recommendation.
    ``device`` is passed to the design scans (λ from the histogram: GPU histograms agree
    with the CPU's to the documented tolerance).

    The ``recommendation`` (a heuristic, stated with its numbers in ``findings``) is one or
    more of ``none`` (λ_q95 within ``tol`` at every order and 5 % rate ≤ 7 %), ``dedup``
    (duplicate samples, related samples (labels or identity-by-state), or the relatedness
    signature: λ_gc inflated at even orders and deflated at odd orders), ``strata`` (a labeling brings λ_q95 within ``tol`` at every
    order; the one with fewest strata is named) and ``twins`` (regional inflation, or
    inflation that no labeling removes: twins rescale the bulk; consider finer or PC
    strata, or a two-stage rescoring with covariates, :mod:`hgsse.rescore`).
    """
    import time

    from ._native import core
    from .scan import scan as _scan
    from .strata import SampleStrata

    t0 = time.perf_counter()
    ks = tuple(int(k) for k in ks)
    labelings = _norm_labelings(strata)
    nt = None if n_threads is None else int(n_threads)
    built = {}
    from .strata import DEFAULT_MIN_STRATUM_SIZE
    mss = DEFAULT_MIN_STRATUM_SIZE if min_stratum_size is None else int(min_stratum_size)
    from .strata import LabelStrata, remainder_heterogeneity
    rem_checks = {}
    for name, lab in labelings.items():
        if isinstance(lab, LabelStrata) and lab.small == "merge":
            rem_checks[name] = remainder_heterogeneity(lab, ds, stacklevel=3)   # M7.2b
        built[name] = (lab if isinstance(lab, SampleStrata) and lab.native is not None
                       else SampleStrata.from_labels(lab, ds.bits, min_stratum_size=mss,
                                                     n_threads=nt))
    rows, twin_rows, design = [], [], {}
    for ki, k in enumerate(ks):
        if topology is None:
            topo = _default_design(ds, k, seed=seed)
        elif isinstance(topology, dict):
            topo = topology[k]
        elif callable(topology) and not hasattr(topology, "count"):
            topo = topology(k)
        else:
            topo = topology
        if topo.k != k:
            raise ValueError(f"topology for k={k} has k={topo.k}")
        design[k] = repr(topo)
        n_total = topo.count(ds.L, ds.c)
        loci, cols, kind = sample_candidates(topo, ds.L, ds.c, ds.col_valid, n_candidates,
                                             seed=[int(seed) & 0xFFFFFFFF, ki])
        tsel = np.random.default_rng([int(seed) & 0xFFFFFFFF, ki, 1]).choice(
            cols.shape[0], size=min(n_twin_targets, cols.shape[0]), replace=False)
        do_scan = bool(scan) and n_total <= max_scan_candidates
        for name in ["none"] + list(labelings):
            ss = built.get(name)
            row = dict(k=k, labeling=name, n_candidates_design=int(n_total),
                       sample_kind=kind,
                       n_counted_strata=1 if ss is None else int(ss.n_counted),
                       n_strata=1 if ss is None else int(ss.n_strata))
            if ss is None:
                a = core().annotate_columns(ds.bits, np.ascontiguousarray(cols), bool(exact),
                                            0 if nt is None else nt)
                g2, lp = np.asarray(a["g2"], float), np.asarray(a["log10_p"], float)
                lpe = np.asarray(a["log10_p_exact"], float) if exact else None
                unid = np.asarray(a["unidentifiable"]).astype(bool)
            else:
                a = ss.annotate(cols, exact=bool(exact), n_threads=nt)
                g2 = np.asarray(a["g2_common"], float)
                lp = np.asarray(a["log10_p_common"], float)
                lpe = np.asarray(a["log10_p_exact"], float) if exact else None
                unid = np.asarray(a["n_informative"]) == 0
                ninf = np.asarray(a["n_informative"])
                row["sample_mean_n_informative"] = float(ninf.mean()) if ninf.size else None
            row.update(_sample_stats(g2, lp, lpe, unid))
            if do_scan:
                kw = {} if ss is None else dict(strata=ss.codes, min_stratum_size=mss)
                r = _scan(ds, topo, top_k=int(bonferroni_top_k), histogram=True,
                          max_log10_p_bonf=math.log10(0.05), exact_p=False,
                          n_threads=nt, device=device, **kw)
                row.update(n_evaluated=int(r.n_evaluated), n_testable=int(r.n_testable),
                           testable_fraction=r.n_testable / r.n_evaluated
                           if r.n_evaluated else None,
                           lambda_gc=r.lambda_gc, lambda_gc_censored=r.lambda_gc_censored,
                           lambda_q95=r.lambda_q95,
                           lambda_q95_censored=r.lambda_q95_censored,
                           n_bonferroni=int(np.sum(np.asarray(r.hits["log10_p_bonf"])
                                                   <= math.log10(0.05))),
                           bonferroni_truncated=bool(r.truncated), scan_seconds=r.seconds)
            else:
                row.update(testable_fraction=row.get("sample_testable_fraction"),
                           lambda_gc=row.get("sample_lambda_gc"), lambda_gc_censored=False,
                           lambda_q95=row.get("sample_lambda_q95"),
                           lambda_q95_censored=False, lambda_source="sample")
            rows.append(row)
            if twins and tsel.size:
                tk = dict(n_permutations=0, seed=seed, selected=False,
                          block_shift="independent", exclude_targets=False)
                tk.update(twin_kwargs or {})
                tk.setdefault("blocks", topo.block_sizes)
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", TwinSelectionWarning)
                    tr = twin_background(ds, cols[tsel], n_twins, n_threads=nt,
                                         **({} if ss is None else dict(strata=ss)), **tk)
                tg = tr.target_g2[tr.used]
                twin_rows.append(dict(
                    k=k, labeling=name, n_targets=int(tsel.size), n_used=int(tr.used.sum()),
                    lambda_q95=tr.pooled.get("lambda_q95"),
                    lambda_median=tr.pooled.get("lambda_median"),
                    target_lambda_q95=float(np.quantile(tg, 0.95) / stats.chi2.ppf(0.95, 1))
                    if tg.size else None,
                    z_rank=tr.aggregate.get("z_rank"),
                    z_paired=tr.aggregate.get("z_paired")))
    rel = (relatedness_check(ds, groups=groups, n_samples=relatedness_samples,
                             n_markers=relatedness_markers, expected_freq=expected_freq,
                             seed=seed) if relatedness else None)
    rec, treat, findings = _recommend(rows, twin_rows, ks, list(labelings), tol, ds, rel)
    for name, chk in rem_checks.items():
        if chk.get("flag"):
            findings.append(f"strata {name!r}: {chk['message']}")
    params = dict(ks=list(ks), n_candidates=int(n_candidates),
                  n_twin_targets=int(n_twin_targets), n_twins=int(n_twins), scan=bool(scan),
                  max_scan_candidates=float(max_scan_candidates), exact=bool(exact),
                  min_stratum_size=mss, tol=float(tol), seed=_jseed(seed),
                  labelings={n: built[n].describe() for n in built},
                  remainder_checks=rem_checks)
    return StructureReport(rows=rows, twins=twin_rows, design=design, recommendation=rec,
                           treatments=treat, findings=findings, params=params,
                           seconds=time.perf_counter() - t0, relatedness=rel)


def relatedness_check(ds, *, groups=None, n_samples: int = 600, n_markers: int = 3000,
                      expected_freq: float | None = None, high_sd: float = 6.0,
                      excess: float = 10.0, min_pairs: int = 3,
                      min_related_fraction: float = 0.01, seed=0) -> dict:
    """Relatedness check for :func:`structure_report` (spec §16.14).

    ``groups`` (one label per sample: family, pedigree or sibling group; samples sharing a
    label are related): ``n_related`` = samples beyond one per group; flagged when at least
    ``min_related_fraction`` of the samples.

    Otherwise, identity-by-state on a random subsample of ``n_samples`` samples and
    ``n_markers`` evenly spaced valid columns (:func:`hgsse.samples.relatedness`; missing
    entries of complete-case data ignored). The bulk of pairwise IBS is fitted by a normal
    (median, IQR / 1.349); pairs above ``median + high_sd`` robust SDs (close relatives,
    duplicates) or below ``median - high_sd`` SDs (complementary siblings) are counted
    against the normal expectation, and flagged when at least ``min_pairs`` and more than
    ``excess`` times the expectation. With ``expected_freq`` (crosses: 0.5) the SD of
    allele frequencies across markers against the binomial SD is reported and flagged
    outside [0.7, 1.5] (tetrads pin frequencies at 0.5: ratio well below 1). Unrelated
    samples from a structured population widen the bulk but do not create a separate tail.
    Returns a JSON-friendly dict with ``flag`` and ``finding``.
    """
    from math import erf, sqrt

    from .samples import relatedness as _rel
    from .strata import unpack_columns

    M = int(ds.M)
    if groups is not None:
        g = np.asarray(groups).reshape(-1)
        if g.shape[0] != M:
            raise ValueError(f"groups has {g.shape[0]} labels, the dataset has M = {M}")
        _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
        n_groups = int(cnt.size)
        n_related = M - n_groups
        multi = int(np.sum(cnt >= 2))
        frac = n_related / max(M, 1)
        flag = frac >= min_related_fraction
        finding = (f"group labels: {n_related} of {M} samples ({100 * frac:.1f} %) share a "
                   f"family / group with another sample ({multi} groups of size >= 2, "
                   f"largest {int(cnt.max())}): keep one sample per family "
                   "(hgsse.samples.one_per_group); strata do not address relatedness"
                   if flag else f"group labels: {n_related} related samples "
                   f"({100 * frac:.1f} %), below {100 * min_related_fraction:g} %")
        return dict(source="groups", n_samples=M, n_groups=n_groups, n_related=n_related,
                    related_fraction=frac, n_multi_groups=multi, flag=bool(flag),
                    finding=finding)
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(M, size=min(int(n_samples), M), replace=False))
    valid = np.flatnonzero(np.asarray(ds.col_valid) != 0)
    if valid.size == 0 or rows.size < 3:
        return dict(source="ibs", flag=False, finding="relatedness: too few samples or "
                    "valid columns to check")
    sel = valid[np.unique(np.linspace(0, valid.size - 1, min(int(n_markers), valid.size))
                          .round().astype(np.int64))]
    X = unpack_columns(ds, sel)[rows].astype(np.int16)
    if getattr(ds, "presence", None) is not None:
        P = unpack_columns(ds.presence, sel // ds.c)[rows]
        X = np.where(P != 0, X, -1)
    r0 = _rel(X, expected_freq=expected_freq, seed=seed)
    med = r0.quantiles[0.5]
    rsd = max((r0.quantiles[0.75] - r0.quantiles[0.25]) / 1.349, 1e-6)
    hi_t = min(med + high_sd * rsd, 0.999999)
    lo_t = max(med - high_sd * rsd, 1e-6)
    r = _rel(X, low=lo_t, high=hi_t, expected_freq=expected_freq, seed=seed)

    def tail(x):
        return 0.5 * (1 - erf(x / sqrt(2)))

    e_hi = r.n_pairs * tail(high_sd)
    e_lo = r.n_pairs * tail(high_sd)
    hi_flag = r.n_pairs_high >= min_pairs and r.n_pairs_high > excess * max(e_hi, 0.1)
    lo_flag = r.n_pairs_low >= min_pairs and r.n_pairs_low > excess * max(e_lo, 0.1)
    ratio = r.freq_sd_ratio if expected_freq is not None else None
    disp_flag = ratio is not None and not (0.7 <= ratio <= 1.5)
    flag = bool(hi_flag or lo_flag or disp_flag)
    parts = [f"identity-by-state on {rows.size} samples x {sel.size} columns: median "
             f"{med:.3f}, robust SD {rsd:.4f}; {r.n_pairs_high} pairs above {hi_t:.3f} and "
             f"{r.n_pairs_low} below {lo_t:.3f} (normal bulk expects {e_hi:.2g} each)"]
    if ratio is not None:
        parts.append(f"allele-frequency SD {r.freq_sd_observed:.4f} vs binomial "
                     f"{r.freq_sd_binomial:.4f} (ratio {ratio:.2f})")
    if flag:
        why = []
        if hi_flag:
            why.append("an excess of high-identity pairs (close relatives or duplicates)")
        if lo_flag:
            why.append("an excess of low-identity pairs (complementary siblings, e.g. "
                       "tetrad spores)")
        if disp_flag:
            why.append("allele-frequency dispersion away from binomial (family structure "
                       "in a cross)")
        parts.append("relatedness: " + " and ".join(why) + ": de-duplicate and keep one "
                     "sample per family (hgsse.samples.relatedness(..., group='both') -> "
                     "hgsse.samples.one_per_group); strata do not address relatedness")
    else:
        parts.append("no relatedness tail")
    return dict(source="ibs", n_samples=int(rows.size), n_markers=int(sel.size),
                ibs_median=float(med), ibs_robust_sd=float(rsd), high=float(hi_t),
                low=float(lo_t), n_pairs=int(r.n_pairs),
                n_pairs_high=int(r.n_pairs_high), n_pairs_low=int(r.n_pairs_low),
                n_pairs_expected_each=float(e_hi), freq_sd_ratio=ratio,
                high_flag=bool(hi_flag), low_flag=bool(lo_flag),
                dispersion_flag=bool(disp_flag), flag=flag, finding="; ".join(parts))


def _dup_fraction(ds) -> float:
    """Exact share of samples that duplicate another sample on every column
    (:meth:`hgsse.Dataset.duplicate_report`)."""
    if hasattr(ds, "duplicate_report"):
        return float(ds.duplicate_report().duplicate_fraction)
    from .dataset import packed_row_hashes
    h = packed_row_hashes(ds.bits, getattr(ds, "presence", None))
    return float(1.0 - np.unique(h, axis=0).shape[0] / max(int(ds.M), 1))


def _recommend(rows, twin_rows, ks, names, tol, ds, rel=None):
    def lam(r):
        v = r.get("lambda_q95")
        return float("nan") if v is None else float(v)

    by = {(r["k"], r["labeling"]): r for r in rows}
    tw = {(t["k"], t["labeling"]): t for t in twin_rows}
    findings, treat = [], []
    dup = _dup_fraction(ds)
    if dup >= 0.01:
        findings.append(f"{100 * dup:.1f} % of samples are extra copies of another row "
                        "(identical on every column): collapse duplicates first "
                        "(hgsse.samples.collapse_duplicates)")
        treat.append("dedup")
    if rel is not None:
        findings.append(rel["finding"])
        if rel.get("flag") and "dedup" not in treat:
            treat.append("dedup")
    base = {k: by[(k, "none")] for k in ks}
    infl = [k for k in ks if lam(base[k]) > tol or (base[k].get("rej_05") or 0) > 0.07]
    findings.append("without strata λ_q95 = " + ", ".join(
        f"{lam(base[k]):.2f} (k={k})" for k in ks) + "; 5 % rejection = " + ", ".join(
        f"{100 * (base[k].get('rej_05') or 0):.1f} %" for k in ks))
    ev = [k for k in ks if k % 2 == 0]
    od = [k for k in ks if k % 2 == 1]
    lg = {k: base[k].get("lambda_gc") for k in ks}
    if ev and od and all(lg[k] is not None for k in ks):
        if min(lg[k] for k in ev) > tol and min(lg[k] for k in od) < 0.95:
            findings.append("relatedness signature: λ_gc inflated at even orders ("
                            + ", ".join(f"{lg[k]:.2f}" for k in ev) + ") and deflated at odd "
                            "orders (" + ", ".join(f"{lg[k]:.2f}" for k in od) + "): keep one "
                            "sample per related group (hgsse.samples.one_per_group); strata "
                            "do not address relatedness")
            if "dedup" not in treat:
                treat.append("dedup")
    if not infl:
        findings.append(f"no order exceeds λ_q95 {tol} or a 7 % rejection rate: no "
                        "sample-side treatment needed")
        if not treat:
            treat.append("none")
        return ("No structure inflation at these orders." if treat == ["none"] else
                "Treat the samples as indicated; no inflation otherwise."), treat, findings
    passing = []
    for n in names:
        lv = [lam(by[(k, n)]) for k in ks]
        findings.append(f"strata {n!r} ({by[(ks[0], n)]['n_counted_strata']} counted): λ_q95 = "
                        + ", ".join(f"{v:.2f}" for v in lv) + "; testable "
                        + ", ".join(f"{100 * (by[(k, n)].get('testable_fraction') or 0):.0f} %"
                                    for k in ks))
        if all(v <= tol for v in lv):
            passing.append((by[(ks[0], n)]["n_counted_strata"], max(lv), n))
    regional = []
    for k in ks:
        t = tw.get((k, "none"))
        if t and t.get("lambda_q95") and t.get("target_lambda_q95"):
            ratio = t["target_lambda_q95"] / t["lambda_q95"]
            findings.append(f"k={k}: pooled-twin λ_q95 {t['lambda_q95']:.2f} vs targets' "
                            f"{t['target_lambda_q95']:.2f} (ratio {ratio:.2f})")
            if abs(math.log(ratio)) > math.log(1.25):
                regional.append(k)
    if passing:
        passing.sort()
        best = passing[0][2]
        treat.append("strata")
        txt = (f"Stratify at every order with {best!r} (λ_q95 ≤ {tol} at k = "
               + ", ".join(str(k) for k in ks) + "); the inflation is sample structure.")
    elif names:
        treat.append("strata")
        treat.append("twins")
        best = min(names, key=lambda n: max(lam(by[(k, n)]) for k in ks))
        txt = (f"Strata reduce but do not remove the inflation (best {best!r}: max λ_q95 "
               f"{max(lam(by[(k, best)]) for k in ks):.2f}): structure remains within strata "
               "(admixture, gradients, relatedness). Try finer labels or PC strata "
               "(hgsse.strata.strata_from_pcs), a two-stage rescoring with covariates "
               "(hgsse.rescore.logistic_kway), and use twins / λ_q95 rescaling for the bulk "
               "only.")
    else:
        treat.append("twins")
        txt = ("Inflated without strata and no labeling supplied: derive strata "
               "(hgsse.strata.strata_from_pcs / strata_from_labels) and rerun; meanwhile "
               "twins rescale the bulk, not the Bonferroni tail.")
    if regional and "twins" not in treat:
        treat.append("twins")
        txt += (" Twins differ from the global background at k = "
                + ", ".join(str(k) for k in regional) + ": regional effects, which local "
                "rescaling (Hits.twins) addresses.")
    if "dedup" in treat:
        txt = ("De-duplicate / keep one sample per family (related group) first "
               "(hgsse.samples.one_per_group). " + txt)
    return txt, treat, findings
