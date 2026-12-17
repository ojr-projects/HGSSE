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

All p-values are carried as ``log10 p`` so values far below 1e-308 stay representable.

Histogram conventions (spec §12): 482 bins, ``i = floor((v + 12) * 20)``, bin 0 underflow
(``v < -12``), bin 481 overflow (``v >= 12``), else bin ``i + 1``. For metric ``g2`` the
value is the signed score ``z = sign(delta) * sqrt(g2)``, so ``g2 = z**2`` and every
quantile of g2 is the square of the same quantile of ``|z|``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np
from scipy import special, stats

__all__ = [
    "CHI2_1_MEDIAN", "log10_p_chi2_1", "bonferroni_log10", "bh_log10_tail", "bh_adjust",
    "abs_z_counts", "hist_abs_z_quantile", "lambda_from_histogram", "gc_adjust_log10_p",
    "remove_unidentifiable",
    "StrataSpec", "LocalNull", "PermutationNull", "block_permute_null",
    "default_segment_length",
]

#: Median of the χ²₁ distribution (``scipy.stats.chi2.ppf(0.5, 1)``), the "0.4549" of
#: genomic control.
CHI2_1_MEDIAN = float(stats.chi2.ppf(0.5, 1))
_LN10 = math.log(10.0)

_N_INNER = 480
_WIDTH = 0.05
_HALF = _N_INNER // 2  # inner bin index (0-based) of [0, 0.05)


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
ZERO_BIN = _HALF + 1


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
    """Fold signed-z histograms (last axis 482) into ``|z|`` counts: last axis 241 with
    entry ``j < 240`` = ``|z| in [0.05 j, 0.05 (j + 1))`` and entry 240 = ``|z| >= 12``."""
    h = np.asarray(hist, dtype=np.int64)
    if h.shape[-1] != _N_INNER + 2:
        raise ValueError("expected 482-bin histograms on the last axis")
    inner = h[..., 1:-1]
    pos = inner[..., _HALF:]                 # z in [0.05 j, 0.05 (j+1))
    neg = inner[..., :_HALF][..., ::-1]      # z in [-0.05 (j+1), -0.05 j)
    out = np.empty(h.shape[:-1] + (_HALF + 1,), dtype=np.int64)
    out[..., :_HALF] = pos + neg
    out[..., _HALF] = h[..., 0] + h[..., -1]
    return out


def _quantile_from_abs_counts(a: np.ndarray, q: float) -> np.ndarray:
    """|z| quantile(s) by linear interpolation inside the bin (last axis 241)."""
    a = np.asarray(a, dtype=np.float64)
    n = a.sum(axis=-1)
    cum = np.cumsum(a, axis=-1)
    target = q * n
    flat_cum = cum.reshape(-1, a.shape[-1])
    flat_a = a.reshape(-1, a.shape[-1])
    flat_t = np.atleast_1d(target).reshape(-1)
    out = np.full(flat_t.shape, np.nan)
    for i in range(flat_t.shape[0]):
        if flat_cum[i, -1] <= 0:
            continue
        j = int(np.searchsorted(flat_cum[i], flat_t[i], side="left"))
        if j >= _HALF:            # in the overflow bin: only a lower bound is known
            out[i] = 12.0
            continue
        before = flat_cum[i, j - 1] if j > 0 else 0.0
        frac = (flat_t[i] - before) / flat_a[i, j] if flat_a[i, j] > 0 else 0.0
        out[i] = _WIDTH * (j + min(max(frac, 0.0), 1.0))
    return out.reshape(np.shape(target))


def hist_abs_z_quantile(hist, q: float = 0.5):
    """Quantile ``q`` of ``|z|`` from signed-z histogram(s) (interpolated in the bin)."""
    if not 0.0 < q < 1.0:
        raise ValueError("q must be in (0, 1)")
    return _quantile_from_abs_counts(abs_z_counts(hist), q)


def lambda_from_histogram(hist, quantile: float = 0.5):
    """Inflation factor from a signed-z (``g2``) histogram:
    ``lambda = Q_q(g2) / Q_q(χ²₁)``; at the default ``q = 0.5`` this is genomic control's
    ``median(g2) / 0.4549``. Higher ``q`` (e.g. 0.9, 0.99) measures inflation further into
    the tail. The median of ``g2`` is the square of the median of ``|z|``, interpolated
    linearly within its 0.05-wide bin. Returns NaN for an empty histogram."""
    zq = hist_abs_z_quantile(hist, quantile)
    return zq ** 2 / float(stats.chi2.ppf(quantile, 1))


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

    Attributes: ``hist`` (n_regions, n_maf, n_span, 482) int64 (as counted by the engine),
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
        self._lams = [_quantile_from_abs_counts(x, q) ** 2 / chi_q for x in lv]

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

    def stratum_table(self) -> dict:
        """Per (region, maf, span) stratum: counts and lambdas (NaN when empty), as flat
        arrays ``region``, ``maf_bin``, ``span_bin``, ``n``, ``lambda``."""
        R, m, s = self.hist.shape[:3]
        r_i, m_i, s_i = np.meshgrid(np.arange(R), np.arange(m), np.arange(s), indexing="ij")
        return dict(region=r_i.ravel(), maf_bin=m_i.ravel(), span_bin=s_i.ravel(),
                    n=self._counts[0].ravel(), **{"lambda": self._lams[0].ravel()})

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
        holding at least ``min_count`` candidates; global is used regardless)."""
        region, mb, sb = self.strata_of(loci, columns)
        n = region.shape[0]
        lam = np.full(n, np.nan)
        cnt = np.zeros(n, dtype=np.int64)
        level = np.full(n, 3, dtype=np.int8)
        done = np.zeros(n, dtype=bool)
        idx = [(region, mb, sb), (mb, sb), (mb,), ()]
        mc = int(self.spec.min_count)
        for li in range(4):
            c_l = np.asarray(self._counts[li])[idx[li]] if li < 3 else np.full(n, int(self._counts[3]))
            l_l = np.asarray(self._lams[li])[idx[li]] if li < 3 else np.full(n, float(self._lams[3]))
            ok = (~done) & ((c_l >= mc) | (li == 3)) & np.isfinite(l_l)
            if li == 3:
                ok = ~done
            lam[ok] = l_l[ok]
            cnt[ok] = c_l[ok]
            level[ok] = li
            done |= ok
        return dict(region=region, maf_bin=mb, span_bin=sb, level=level, n=cnt, lam=lam)

    def adjust_log10_p(self, g2, lam) -> np.ndarray:
        """Local-null ``log10 p``: χ²₁ tail at ``g2 / lambda`` (lambda clamped to >= 1
        unless ``spec.allow_deflation``)."""
        lam = np.asarray(lam, dtype=np.float64)
        lam = np.where(np.isfinite(lam) & (lam > 0), lam, 1.0)
        if not self.spec.allow_deflation:
            lam = np.maximum(lam, 1.0)
        return log10_p_chi2_1(np.asarray(g2, dtype=np.float64) / lam)

    def describe(self) -> dict:
        """JSON-friendly summary (stored in Parquet metadata)."""
        lam_m = self.lambda_by_maf()
        return dict(spec=self.spec.to_dict(), region_size=int(self.region_size),
                    n_unidentifiable=int(self.unidentifiable.sum()),
                    n_regions=self.n_regions, n_maf_bins=self.n_maf_bins,
                    n_span_bins=self.n_span_bins, maf_edges=list(self.maf_edges),
                    span_edges=list(self.span_edges), lambda_global=_jnum(self.lambda_global),
                    lambda_by_maf=[_jnum(x) for x in lam_m],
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
                        path=path, **ss_kw)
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
