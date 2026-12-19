"""Pure numpy/scipy reference oracle for HGSSE.

This module is the slow, obviously-correct implementation that the C++ and GPU
engines are tested against.  It never imports the compiled extension
``hgsse._core`` nor ``hgsse.dataset``.

Data model (spec §3.1)
----------------------
Data are plain numpy 0/1 arrays ``X`` of shape ``(M, n_cols)``.  Every locus has
``c`` channels; column index = ``locus * c + channel``; ``L = n_cols // c``.  An
optional ``col_valid`` mask (length ``n_cols``, truthy = valid) marks columns that
may be used; candidates touching an invalid column are skipped.

Tables (spec §4.1)
------------------
For a candidate with columns ``(v_0 .. v_{k-1})`` (ordered by locus) the cell
table is an int64 vector of length ``2**k``; cell index ``x`` has bit ``j`` equal
to the value at site ``j``.  ``n_T`` (AND-monomial counts) are indexed by the
subset bitmask ``T`` with ``n_0 = M``.

Topology, canonical order and ranks (spec §5)
---------------------------------------------
See :class:`Topology`.  In short:

* pattern rows in every block are sorted in lexicographic order of their offset
  tuples;
* a candidate is the digit tuple ``(a_1, p_1, g_2, p_2, g_3, p_3, q)`` where
  ``g_b = a_b - last_site_{b-1} - gap_min_b`` is the *gap index* of block ``b``;
* the rank is the mixed-radix number with these digits, most significant first,
  radices ``(L, P_1, G_2, P_2, G_3, P_3, c**k)`` with
  ``G_b = min(gap_max_b, L-1) - gap_min_b + 1`` (``gap_max=None`` means ``L-1``);
* the rank space is the full product space, out-of-bounds digit tuples are holes;
  rank order equals the canonical order ``(a_1, p_1, a_2, p_2, ..., q)``.

Histogram (spec §6)
-------------------
See :func:`hist_bin`: 582 bins in ascending order of ``v``: underflow, 50 negative tail
bins, 480 linear bins ``-12 + 0.05 i <= v < -12 + 0.05 (i+1)`` (``i = floor((v + 12.0) *
20.0)`` in double), 50 positive tail bins with ``|v|`` edges
:data:`HIST_TAIL_EDGES` (12, 14, 16, 20, 24, 28, 32, 40, ..., 65536) and overflow
``v >= 65536``.  (Before M7.1: 482 bins, i.e. no tail bins.)
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Iterator, NamedTuple, Sequence

import numpy as np
from scipy import special

__all__ = [
    "cell_table", "and_monomials", "mobius_superset", "zeta_superset", "sign_vector",
    "G2Result", "g2", "g2_ipf", "coinfo", "parity", "parity_xor",
    "exact_log10_p", "asymptotic_log10_p", "metric_score", "hist_value",
    "HIST_LO", "HIST_HI", "HIST_WIDTH", "HIST_NBINS_INNER", "HIST_NBINS", "hist_bin",
    "HIST_NBINS_TAIL", "HIST_TAIL_EDGES", "HIST_TAIL_MAX", "hist_edges",
    "Topology", "Candidate", "window", "split", "dilated", "from_patterns",
    "DEFAULT_MAX_PATTERN_ROWS", "Hit", "ScanResult", "brute_force_scan",
    # M6: sample-side stratified test (spec §15.1)
    "StratG2Result", "DEFAULT_MIN_STRATUM_SIZE", "STRATA_SCORES", "stratum_tables",
    "stratum_informative", "g2_stratified", "g2_stratified_loglinear", "g2_stratified_ipf",
    "exact_log10_p_stratified", "chi2_log10_sf", "stratified_log10_p", "stratified_score",
    "brute_force_scan_stratified",
    # M7.3: complete-case counting (spec §16.5)
    "DEFAULT_MIN_COMPLETE", "complete_mask", "m_complete", "complete_case_table",
    "and_monomials_complete_case", "complete_case_stratum_tables", "complete_case_g2",
    "brute_force_scan_complete_case", "brute_force_scan_stratified_complete_case",
    # M12: full Tarone testability
    "TARONE_LO", "TARONE_BIN_WIDTH", "TARONE_INNER", "TARONE_NBINS", "TARONE_MARGIN",
    "tarone_log10_p_min", "tarone_log10_p_min_stratified", "tarone_bin", "tarone_histogram",
    "tarone_solve_exact", "tarone_solve_hist", "brute_force_tarone",
]

METRICS = ("g2", "coinfo", "parity")
DEFAULT_MAX_PATTERN_ROWS = 5_000_000


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def _as01(X) -> np.ndarray:
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be 2-D (M, n_cols)")
    return X.astype(np.int64, copy=False)


def _cell_index(X: np.ndarray, cols: Sequence[int]) -> np.ndarray:
    k = len(cols)
    sub = np.asarray(X)[:, list(cols)].astype(np.int64)
    if np.any((sub != 0) & (sub != 1)):
        raise ValueError("X must contain only 0/1")
    return sub @ (np.int64(1) << np.arange(k, dtype=np.int64))


def cell_table(X, cols: Sequence[int]) -> np.ndarray:
    """Naive cell table: ``out[x]`` = #samples whose values at ``cols`` spell ``x``
    (bit j of x = value of column ``cols[j]``).  int64, length ``2**k``."""
    k = len(cols)
    if not 1 <= k <= 16:
        raise ValueError("k out of range")
    idx = _cell_index(X, cols)
    return np.bincount(idx, minlength=1 << k).astype(np.int64)


def and_monomials(X, cols: Sequence[int]) -> np.ndarray:
    """``n[T] = #samples with value 1 at every column in T`` (T a bitmask over
    ``cols``); ``n[0] = M``.  Computed directly by AND-ing columns."""
    X = np.asarray(X)
    k = len(cols)
    M = X.shape[0]
    out = np.empty(1 << k, dtype=np.int64)
    for T in range(1 << k):
        acc = np.ones(M, dtype=bool)
        for j in range(k):
            if T >> j & 1:
                acc &= X[:, cols[j]] != 0
        out[T] = int(acc.sum())
    return out


def mobius_superset(n_T) -> np.ndarray:
    """Superset Möbius inversion: ``c_x = sum_{T ⊇ x} (-1)^{|T|-|x|} n_T``.

    In place on a copy, ``k * 2^(k-1)`` subtractions, the same loop structure the
    C++ code uses: for each bit j, for each T without bit j, ``n[T] -= n[T | 1<<j]``.
    """
    c = np.array(n_T, dtype=np.int64, copy=True)
    size = c.shape[0]
    k = size.bit_length() - 1
    if 1 << k != size:
        raise ValueError("length must be a power of two")
    for j in range(k):
        bit = 1 << j
        for T in range(size):
            if not T & bit:
                c[T] -= c[T | bit]
    return c


def zeta_superset(table) -> np.ndarray:
    """Inverse of :func:`mobius_superset`: ``n_T = sum_{x ⊇ T} c_x``."""
    n = np.array(table, dtype=np.int64, copy=True)
    size = n.shape[0]
    k = size.bit_length() - 1
    for j in range(k):
        bit = 1 << j
        for T in range(size):
            if not T & bit:
                n[T] += n[T | bit]
    return n


def _k_of(table) -> int:
    size = len(table)
    k = size.bit_length() - 1
    if size < 2 or 1 << k != size:
        raise ValueError("table length must be 2**k, k >= 1")
    return k


def sign_vector(k: int) -> np.ndarray:
    """``s_x = (-1)^(k - popcount(x))``; the all-ones cell is +1.  int64."""
    x = np.arange(1 << k)
    pc = np.array([bin(int(v)).count("1") for v in x])
    return np.where((k - pc) % 2 == 0, 1, -1).astype(np.int64)


# ---------------------------------------------------------------------------
# g2 (spec §4.2)
# ---------------------------------------------------------------------------

class G2Result(NamedTuple):
    g2: float
    delta: float
    z: float
    unidentifiable: bool


def _solve_delta(c: np.ndarray, s: np.ndarray, lo: float, hi: float,
                 rtol: float = 1e-12, max_iter: int = 200) -> float:
    """Root of f(d) = sum s ln(c - d s) on the open interval (lo, hi).

    Bracketed Newton with bisection fallback (the CPU reference algorithm of
    spec §4.2).  f is strictly decreasing.  Bracket endpoints are never
    evaluated.  Stops when the bracket (or the Newton step) is below
    ``rtol * (hi - lo)`` or f == 0 exactly.
    """
    width = hi - lo
    tol = rtol * width
    a, b = lo, hi
    d = 0.0 if lo < 0.0 < hi else 0.5 * (lo + hi)
    for _ in range(max_iter):
        m = c - d * s
        f = float(np.sum(s * np.log(m)))
        if f == 0.0:
            return d
        if f > 0.0:
            a = d
        else:
            b = d
        fp = -float(np.sum(1.0 / m))
        step = f / fp
        d_new = d - step
        if not (a < d_new < b):
            d_new = 0.5 * (a + b)
            step = d - d_new
        if abs(step) <= tol or (b - a) <= tol:
            return d_new
        d = d_new
    return d


def g2(table) -> G2Result:
    """Log-linear k-way interaction likelihood-ratio statistic (spec §4.2).

    Returns ``G2Result(g2, delta, z, unidentifiable)``:

    * ``delta`` = δ*, the root of ``sum_x s_x ln(c_x - δ s_x) = 0`` on the open
      interval ``(-min_{s=-1} c, min_{s=+1} c)``; positive means excess in the
      all-ones parity class.  The null fit is ``m = c - δ* s``.
    * ``g2 = 2 sum_x [c ln(c/m) - c + m]`` (equal to ``2 sum c ln(c/m)`` because
      ``sum m = sum c``; this form has non-negative terms and no cancellation).
    * ``z = sign(δ*) sqrt(g2)``.
    * unidentifiable: both a +cell and a −cell are zero → δ*=0, g2=0, z=0.
    """
    c = np.asarray(table, dtype=np.float64)
    k = _k_of(c)
    s = sign_vector(k).astype(np.float64)
    lo = -float(np.min(c[s < 0]))
    hi = float(np.min(c[s > 0]))
    if lo == 0.0 and hi == 0.0:
        return G2Result(0.0, 0.0, 0.0, True)
    d = _solve_delta(c, s, lo, hi)
    m = c - d * s
    pos = c > 0
    terms = m.copy()  # c = 0 cells contribute m
    terms[pos] = c[pos] * np.log(c[pos] / m[pos]) - c[pos] + m[pos]
    G = max(0.0, 2.0 * float(np.sum(terms)))
    z = math.copysign(math.sqrt(G), d) if d != 0.0 else 0.0
    return G2Result(G, float(d), z, False)


def g2_ipf(table, tol: float = 1e-13, max_iter: int = 200_000) -> tuple[float, np.ndarray]:
    """Independent check of :func:`g2`: iterative proportional fitting of the
    no-k-way-interaction log-linear model (all (k-1)-way margins fixed).

    Returns ``(G2, fitted_table)``.  Slow; for tests only.
    """
    c = np.asarray(table, dtype=np.float64)
    k = _k_of(c)
    shape = (2,) * k  # C order: axis i <-> bit (k-1-i)
    t = c.reshape(shape)
    m = np.full(shape, c.sum() / c.size)
    targets = [t.sum(axis=i, keepdims=True) for i in range(k)]
    scale = max(1.0, float(c.sum()))
    for _ in range(max_iter):
        for i in range(k):
            fm = m.sum(axis=i, keepdims=True)
            ratio = np.divide(targets[i], fm, out=np.zeros_like(fm), where=fm > 0)
            m = m * ratio
        err = max(float(np.max(np.abs(m.sum(axis=i, keepdims=True) - targets[i])))
                  for i in range(k))
        if err <= tol * scale:
            break
    mf = m.reshape(-1)
    pos = c > 0
    G = 2.0 * float(np.sum(c[pos] * np.log(c[pos] / mf[pos])))
    return max(G, 0.0), mf


# ---------------------------------------------------------------------------
# coinfo, parity, p-values (spec §4.3–4.6)
# ---------------------------------------------------------------------------

def _entropy_bits(counts: np.ndarray) -> float:
    counts = counts[counts > 0].astype(np.float64)
    n = counts.sum()
    p = counts / n
    return float(-np.sum(p * np.log2(p)))


def coinfo(table) -> float:
    """Co-information ``I = sum_{∅≠T⊆S} (-1)^{|T|-1} H(T)`` in bits, plug-in
    entropies, ``0 log 0 = 0`` exactly.  (Scan score is ``|I|``.)"""
    c = np.asarray(table, dtype=np.int64)
    k = _k_of(c)
    x = np.arange(1 << k)
    total = 0.0
    for T in range(1, 1 << k):
        marg = np.bincount(x & T, weights=c, minlength=1 << k)
        h = _entropy_bits(marg)
        total += h if bin(T).count("1") % 2 == 1 else -h
    return total


def parity(table) -> float:
    """Raw Walsh coefficient ``w = (1/M) sum_x (-1)^popcount(x) c_x``."""
    c = np.asarray(table, dtype=np.int64)
    k = _k_of(c)
    sgn = np.array([1 if bin(v).count("1") % 2 == 0 else -1 for v in range(1 << k)])
    return float(np.sum(sgn * c)) / float(c.sum())


def parity_xor(X, cols: Sequence[int]) -> float:
    """XOR-popcount form of :func:`parity`: ``1 - 2 popcount(XOR cols)/M``."""
    X = np.asarray(X)
    acc = np.zeros(X.shape[0], dtype=np.int64)
    for col in cols:
        acc ^= X[:, col].astype(np.int64)
    return 1.0 - 2.0 * float(acc.sum()) / X.shape[0]


def exact_log10_p(table) -> float:
    """Exact conditional two-sided log10 p-value (spec §4.5).

    Support: integers u with ``c - u s >= 0``; ``P(u) ∝ prod_x 1/(c_x - u s_x)!``.
    p = sum of P(u) over ``P(u) <= P(0) (1 + 1e-7)``.  For k=2 this is Fisher's
    exact test.
    """
    c = np.asarray(table, dtype=np.int64)
    k = _k_of(c)
    s = sign_vector(k)
    ulo = -int(np.min(c[s < 0]))
    uhi = int(np.min(c[s > 0]))
    u = np.arange(ulo, uhi + 1, dtype=np.int64)
    cells = c[None, :] - u[:, None] * s[None, :]
    logP = -np.sum(special.gammaln(cells.astype(np.float64) + 1.0), axis=1)
    lp0 = logP[u == 0][0]
    sel = logP <= lp0 + math.log1p(1e-7)
    lp = special.logsumexp(logP[sel]) - special.logsumexp(logP)
    return min(0.0, float(lp) / math.log(10.0))


def asymptotic_log10_p(g2_value: float) -> float:
    """log10 of the chi^2_1 survival function at ``g2_value``, stable for very
    large values: ``p = 2 Φ(-sqrt(g2))``, evaluated with ``log_ndtr``."""
    g = max(0.0, float(g2_value))
    lp = math.log(2.0) + float(special.log_ndtr(-math.sqrt(g)))
    return min(0.0, lp / math.log(10.0))


def metric_score(table, metric: str) -> float:
    """Scan score: ``g2`` → g2; ``coinfo`` → |I|; ``parity`` → |w|."""
    if metric == "g2":
        return g2(table).g2
    if metric == "coinfo":
        return abs(coinfo(table))
    if metric == "parity":
        return abs(parity(table))
    raise ValueError(f"unknown metric {metric!r}")


def hist_value(table, metric: str) -> float:
    """Value histogrammed by the scan: signed z for ``g2``, the scan score
    (|I| or |w|) for the other metrics (spec §6)."""
    if metric == "g2":
        return g2(table).z
    return metric_score(table, metric)


# ---------------------------------------------------------------------------
# Histogram binning (spec §6)
# ---------------------------------------------------------------------------

HIST_LO = -12.0
HIST_HI = 12.0
HIST_WIDTH = 0.05
HIST_NBINS_INNER = 480
HIST_NBINS_TAIL = 50
#: Tail bin edges in ``|v|``: 12, 14, then ``n * 2**p`` for ``p = 2..13``, ``n = 4..7``, and
#: 65536 (51 edges, 50 bins).
HIST_TAIL_EDGES = tuple([12.0, 14.0] + [float(n * 2 ** p) for p in range(2, 14)
                                        for n in range(4, 8)] + [65536.0])
HIST_TAIL_MAX = HIST_TAIL_EDGES[-1]
HIST_NBINS = HIST_NBINS_INNER + 2 * HIST_NBINS_TAIL + 2  # 582


def _tail_index(a: float) -> int:
    """Tail bin index ``j`` of ``|v| = a >= 12`` (``a`` in ``[e_j, e_{j+1})``), from the
    binary exponent ``E`` and the top two mantissa bits ``t`` of ``a``: ``j = 4 E + t - 14``
    (clamped at 0; ``j >= 50`` means ``a >= 65536``). Exact (no libm)."""
    if math.isinf(a):
        return HIST_NBINS_TAIL
    m, e = math.frexp(a)            # a = m 2^e, m in [0.5, 1): E = e - 1, t = floor(8 m) - 4
    return max(0, 4 * (e - 1) + int(m * 8.0) - 4 - 14)


def hist_bin(v: float) -> int:
    """Histogram bin of value ``v`` (582 bins, ascending in ``v``).

    ``i = floor((v + 12.0) * 20.0)`` computed in IEEE double (multiply by 20.0, do not
    divide by 0.05).  ``0 <= i < 480`` → bin ``51 + i`` (linear part, ``-12 <= v < 12``).
    Otherwise ``|v|`` lies in a tail bin ``j`` (see :func:`_tail_index` and
    :data:`HIST_TAIL_EDGES`): ``v > 0`` → bin ``531 + j``, or 581 (overflow) if
    ``v >= 65536``; ``v < 0`` → bin ``50 - j``, or 0 (underflow) if ``v <= -65536``. The
    negative tail bins are therefore ``-e_{j+1} < v <= -e_j`` (mirror images of the positive
    ones in ``|v|``). NaN is not expected (scores are always finite); it is put in bin 0.
    """
    v = float(v)
    if not v == v:
        return 0
    t = math.floor((v + 12.0) * 20.0) if math.isfinite(v) else (-1 if v < 0 else HIST_NBINS_INNER)
    if 0 <= t < HIST_NBINS_INNER:
        return int(t) + 1 + HIST_NBINS_TAIL
    j = _tail_index(abs(v))
    if v > 0:
        return HIST_NBINS - 1 if j >= HIST_NBINS_TAIL else HIST_NBINS_INNER + HIST_NBINS_TAIL + 1 + j
    return 0 if j >= HIST_NBINS_TAIL else HIST_NBINS_TAIL - j


def hist_edges() -> np.ndarray:
    """The 581 inner bin edges in ascending order (``histogram[1:-1]`` lies between
    consecutive edges): ``-65536 .. -14, -12, -11.95, ..., 11.95, 12, 14, ..., 65536``."""
    tail = np.asarray(HIST_TAIL_EDGES)
    lin = HIST_LO + HIST_WIDTH * np.arange(HIST_NBINS_INNER + 1)
    return np.concatenate([-tail[::-1][:-1], lin, tail[1:]])


# ---------------------------------------------------------------------------
# Topology (spec §5)
# ---------------------------------------------------------------------------

class Candidate(NamedTuple):
    rank: int
    loci: tuple[int, ...]
    columns: tuple[int, ...]


def _sort_patterns(rows: np.ndarray, width: int) -> np.ndarray:
    if width == 0:
        return np.zeros((1, 0), dtype=np.int64)
    rows = np.asarray(rows, dtype=np.int64).reshape(-1, width)
    return np.unique(rows, axis=0)  # lexicographic, deduplicated


@dataclass(frozen=True)
class Topology:
    """Ordered list of blocks with offset-pattern tables (spec §5).

    ``patterns[b]`` is an int64 array of shape ``(P_b, k_b - 1)`` of strictly
    increasing positive offsets from the block anchor.  **Rows are sorted in
    lexicographic order of their offset tuples** (C++ must match).  A block of
    one site has the single empty pattern, shape ``(1, 0)``.

    ``gaps[b-1] = (gap_min, gap_max)`` constrains block b (b >= 1):
    ``gap_min <= anchor_b - last_site_{b-1} <= gap_max``, ``gap_min >= 1``,
    ``gap_max = None`` means unbounded.

    Rank definition (full mixed-radix product space with holes)
    -----------------------------------------------------------
    Digits, most significant first::

        a_1 in [0, L)          anchor of block 1
        p_1 in [0, P_1)        pattern row of block 1
        g_b in [0, G_b)        b = 2..B: gap index, a_b = last_site_{b-1} + gap_min_b + g_b
        p_b in [0, P_b)        pattern row of block b
        q   in [0, c**k)       channel combo

    with ``G_b = min(gap_max_b if not None else L-1, L-1) - gap_min_b + 1``
    (0 if negative).  ``rank = (((a_1*P_1 + p_1)*G_2 + g_2)*P_2 + p_2 ...)*c**k + q``.
    Single block: ``rank = (a*P + p)*c**k + q``.  A digit tuple is a hole
    (out of bounds) iff the last site of the last block is ``>= L``.  Since a_b
    is strictly increasing in g_b for fixed earlier digits, rank order equals
    the canonical lexicographic order of ``(a_1, p_1, a_2, p_2, ..., q)``.
    The total rank space ``L * prod P_b * prod G_b * c**k`` must be < 2**63.

    Channel digits: site j (0-based, sites in locus order across blocks) has
    channel ``digit_j(q) = (q // c**(k-1-j)) % c`` (site 0 most significant),
    column = ``locus_j * c + digit_j(q)``.
    """

    patterns: tuple
    gaps: tuple = ()

    def __post_init__(self):
        pats = []
        for P in self.patterns:
            P = np.asarray(P, dtype=np.int64)
            if P.ndim != 2:
                raise ValueError("pattern table must be 2-D")
            if P.shape[0] == 0:
                raise ValueError("empty pattern table")
            if P.shape[1] > 0:
                if np.any(P[:, 0] < 1) or np.any(np.diff(P, axis=1) < 1):
                    raise ValueError("offsets must be strictly increasing and positive")
                srt = _sort_patterns(P, P.shape[1])
                if srt.shape != P.shape or np.any(srt != P):
                    raise ValueError("pattern rows must be unique and in lexicographic order")
            P = P.copy()
            P.setflags(write=False)
            pats.append(P)
        object.__setattr__(self, "patterns", tuple(pats))
        gaps = tuple((int(g[0]), None if g[1] is None else int(g[1])) for g in self.gaps)
        object.__setattr__(self, "gaps", gaps)
        B = len(pats)
        if not 1 <= B <= 3:
            raise ValueError("1..3 blocks")
        if len(gaps) != B - 1:
            raise ValueError("need one (gap_min, gap_max) per block boundary")
        for gmin, gmax in gaps:
            if gmin < 1 or (gmax is not None and gmax < gmin):
                raise ValueError("need 1 <= gap_min <= gap_max")
        if not 2 <= self.k <= 6:
            raise ValueError("total order k must be in [2, 6]")

    # -- basic properties ---------------------------------------------------
    @property
    def block_sizes(self) -> tuple[int, ...]:
        return tuple(P.shape[1] + 1 for P in self.patterns)

    @property
    def k(self) -> int:
        return sum(self.block_sizes)

    @property
    def n_blocks(self) -> int:
        return len(self.patterns)

    def spans(self, b: int) -> np.ndarray:
        """Last offset of every pattern row of block b (0 for a 1-site block)."""
        P = self.patterns[b]
        return P[:, -1] if P.shape[1] else np.zeros(P.shape[0], dtype=np.int64)

    # -- rank space ---------------------------------------------------------
    def gap_radix(self, b: int, L: int) -> int:
        gmin, gmax = self.gaps[b - 1]
        top = L - 1 if gmax is None else min(gmax, L - 1)
        return max(0, top - gmin + 1)

    def radices(self, L: int, c: int = 1) -> list[int]:
        """Mixed-radix digit sizes, most significant first."""
        r = [L, self.patterns[0].shape[0]]
        for b in range(1, self.n_blocks):
            r += [self.gap_radix(b, L), self.patterns[b].shape[0]]
        r.append(c ** self.k)
        return r

    def rank_space_size(self, L: int, c: int = 1) -> int:
        n = 1
        for r in self.radices(L, c):
            n *= r
        if n >= 2 ** 63:
            raise OverflowError("rank space does not fit in a signed 64-bit integer")
        return n

    def _digits_to_loci(self, digits: Sequence[int], L: int) -> tuple[int, ...] | None:
        loci: list[int] = []
        a = digits[0]
        last = -1
        for b in range(self.n_blocks):
            if b == 0:
                p = digits[1]
            else:
                g, p = digits[2 * b], digits[2 * b + 1]
                a = last + self.gaps[b - 1][0] + g
            row = self.patterns[b][p]
            sites = [a] + [a + int(o) for o in row]
            last = sites[-1]
            if last >= L:
                return None
            loci += sites
        return tuple(loci)

    def _columns(self, loci: Sequence[int], q: int, c: int) -> tuple[int, ...]:
        k = len(loci)
        return tuple(loci[j] * c + (q // c ** (k - 1 - j)) % c for j in range(k))

    def decode(self, rank: int, L: int, c: int = 1) -> Candidate | None:
        """Rank → candidate, or None if the rank is a hole (out of bounds)."""
        radices = self.radices(L, c)
        total = self.rank_space_size(L, c)
        if not 0 <= rank < total:
            raise ValueError("rank out of range")
        digits = []
        r = rank
        for rad in reversed(radices):
            digits.append(r % rad)
            r //= rad
        digits.reverse()
        loci = self._digits_to_loci(digits[:-1], L)
        if loci is None:
            return None
        return Candidate(rank, loci, self._columns(loci, digits[-1], c))

    def iter_candidates(self, L: int, c: int = 1) -> Iterator[Candidate]:
        """All in-bounds candidates in canonical (= ascending rank) order."""
        radices = self.radices(L, c)
        self.rank_space_size(L, c)  # overflow check
        nq = radices[-1]
        B = self.n_blocks
        spans = [self.spans(b) for b in range(B)]

        def rec(b: int, prefix_rank: int, last: int, loci: tuple):
            P = self.patterns[b]
            if b == 0:
                anchors = range(L)
            else:
                gmin = self.gaps[b - 1][0]
                anchors = range(last + gmin, last + gmin + radices[2 * b])
            for a in anchors:
                if a >= L:
                    break
                d_a = a if b == 0 else a - last - self.gaps[b - 1][0]
                base_a = prefix_rank * radices[2 * b] + d_a
                for p in range(P.shape[0]):
                    end = a + int(spans[b][p])
                    if end >= L:
                        continue
                    base_p = base_a * radices[2 * b + 1] + p
                    sites = loci + (a,) + tuple(a + int(o) for o in P[p])
                    if b + 1 < B:
                        yield from rec(b + 1, base_p, end, sites)
                    else:
                        for q in range(nq):
                            yield Candidate(base_p * nq + q, sites, self._columns(sites, q, c))

        yield from rec(0, 0, -1, ())

    def count(self, L: int, c: int = 1) -> int:
        """Exact number of in-bounds candidates (closed form via a placement DP)."""
        nq = c ** self.k
        if L <= 0:
            return 0
        # N[e] = number of placements of blocks 0..b whose last site is e (0 <= e < L)
        h0 = np.bincount(self.spans(0), minlength=L)[:L].astype(np.int64)
        N = np.cumsum(h0)  # anchor = e - span >= 0
        for b in range(1, self.n_blocks):
            gmin, gmax = self.gaps[b - 1]
            gmax_eff = L if gmax is None else gmax
            # S[a] = sum_{g=gmin}^{gmax} N[a - g]  (anchor a of block b)
            cs = np.concatenate([[0], np.cumsum(N)])  # cs[i] = sum N[:i]
            a = np.arange(L)
            hi_idx = np.clip(a - gmin + 1, 0, L)
            lo_idx = np.clip(a - gmax_eff, 0, L)
            S = cs[hi_idx] - cs[np.minimum(lo_idx, hi_idx)]
            h = np.bincount(self.spans(b), minlength=L)[:L].astype(np.int64)
            N = np.convolve(S, h)[:L]
        return int(N.sum()) * nq


def _limit_check(n: int, max_rows: int):
    if n > max_rows:
        raise ValueError(f"pattern table exceeds {max_rows} rows")


def _window_rows(k: int, W: int, g_max: int | None, max_rows: int) -> np.ndarray:
    m = k - 1
    if m == 0:
        return np.zeros((1, 0), dtype=np.int64)
    gm = W if g_max is None else g_max
    rows: list[tuple[int, ...]] = []

    def rec(prev: int, depth: int, cur: list[int]):
        remaining = m - depth
        for o in range(prev + 1, min(prev + gm, W - remaining + 1) + 1):
            cur.append(o)
            if remaining == 1:
                rows.append(tuple(cur))
                _limit_check(len(rows), max_rows)
            else:
                rec(o, depth + 1, cur)
            cur.pop()

    rec(0, 0, [])
    if not rows:
        raise ValueError("window admits no patterns")
    return np.array(rows, dtype=np.int64).reshape(-1, m)


def window(k: int, W: int, g_max: int | None = None,
           max_rows: int = DEFAULT_MAX_PATTERN_ROWS) -> Topology:
    """One block: all offset sets with last offset <= W (span ``i_k - i_1 <= W``)
    and every adjacent gap (anchor→first offset included) <= g_max."""
    return Topology((_window_rows(k, W, g_max, max_rows),))


def split(blocks: Sequence[int] = (2, 2), inner_w: int = 20, inner_g_max: int | None = None,
          gap_min: int = 1, gap_max: int | None = None,
          max_rows: int = DEFAULT_MAX_PATTERN_ROWS) -> Topology:
    """Blocks of sizes ``blocks``, each a window(k_b, inner_w, inner_g_max); the
    same outer gap constraint between every pair of consecutive blocks."""
    pats = tuple(_window_rows(kb, inner_w, inner_g_max, max_rows) for kb in blocks)
    return Topology(pats, tuple((gap_min, gap_max) for _ in range(len(blocks) - 1)))


def dilated(k: int, W_local: int, stride: int, W_far: int,
            max_rows: int = DEFAULT_MAX_PATTERN_ROWS) -> Topology:
    """One block; offsets drawn from ``{1..W_local} ∪ {stride*m : m>=1, stride*m <= W_far}``."""
    S = sorted(set(range(1, W_local + 1)) | set(range(stride, W_far + 1, stride)))
    m = k - 1
    if math.comb(len(S), m) > max_rows:
        raise ValueError(f"pattern table exceeds {max_rows} rows")
    rows = list(itertools.combinations(S, m))
    if not rows:
        raise ValueError("dilated admits no patterns")
    return Topology((np.array(rows, dtype=np.int64).reshape(-1, m),))


def from_patterns(patterns: Sequence, gaps: Sequence = (),
                  max_rows: int = DEFAULT_MAX_PATTERN_ROWS) -> Topology:
    """Explicit pattern tables.  Each element of ``patterns`` is a sequence of
    offset tuples (``k_b - 1`` offsets each; use ``[()]`` for a 1-site block).
    Rows are deduplicated and sorted lexicographically.  ``gaps`` is a list of
    ``(gap_min, gap_max)`` per block boundary."""
    pats = []
    for P in patterns:
        rows = [tuple(int(o) for o in r) for r in P]
        if not rows:
            raise ValueError("empty pattern table")
        width = len(rows[0])
        if any(len(r) != width for r in rows):
            raise ValueError("ragged pattern table")
        arr = _sort_patterns(np.array(rows, dtype=np.int64).reshape(len(rows), width), width)
        _limit_check(arr.shape[0], max_rows)
        pats.append(arr)
    return Topology(tuple(pats), tuple(tuple(g) for g in gaps))


# ---------------------------------------------------------------------------
# Brute-force scan (spec §6)
# ---------------------------------------------------------------------------

class Hit(NamedTuple):
    rank: int
    loci: tuple[int, ...]
    columns: tuple[int, ...]
    score: float


@dataclass
class ScanResult:
    hits: list
    n_evaluated: int
    n_skipped_invalid: int
    histogram: np.ndarray | None = None
    metric: str = "g2"
    extra: dict = field(default_factory=dict)


def brute_force_scan(X, topology: Topology, metric: str = "g2", top_k: int = 10,
                     min_score: float | None = None, c: int = 1, col_valid=None,
                     histogram: bool = False) -> ScanResult:
    """Evaluate every in-bounds candidate of ``topology`` on ``X`` (M, L*c).

    Candidates touching a column with ``col_valid == 0`` are skipped (counted in
    ``n_skipped_invalid``, not scored, not histogrammed).  Hits: the ``top_k``
    highest scores with ``score >= min_score``, sorted by (score desc, rank asc).
    Histogram (if requested): int64 array of :data:`HIST_NBINS` counts of
    :func:`hist_value` over all evaluated candidates, binned with :func:`hist_bin`.
    ``extra["n_unidentifiable"]``: evaluated candidates with an unidentifiable table (g2
    only, 0 otherwise; counted whether or not a histogram is requested).
    """
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}")
    X = np.asarray(X)
    n_cols = X.shape[1]
    if n_cols % c:
        raise ValueError("n_cols must be a multiple of c")
    L = n_cols // c
    valid = np.ones(n_cols, dtype=bool) if col_valid is None else np.asarray(col_valid) != 0
    Xi = X.astype(np.int64)
    k = topology.k
    weights = np.int64(1) << np.arange(k, dtype=np.int64)
    hist = np.zeros(HIST_NBINS, dtype=np.int64) if histogram else None
    scored: list[tuple[float, int, Candidate]] = []
    n_eval = n_skip = n_unid = 0
    for cand in topology.iter_candidates(L, c):
        cols = list(cand.columns)
        if not valid[cols].all():
            n_skip += 1
            continue
        n_eval += 1
        table = np.bincount(Xi[:, cols] @ weights, minlength=1 << k)
        if metric == "g2":
            r = g2(table)
            score, hv = r.g2, r.z
            n_unid += bool(r.unidentifiable)
        else:
            score = metric_score(table, metric)
            hv = score
        if hist is not None:
            hist[hist_bin(hv)] += 1
        if min_score is None or score >= min_score:
            scored.append((score, cand.rank, cand))
    scored.sort(key=lambda t: (-t[0], t[1]))
    hits = [Hit(cd.rank, cd.loci, cd.columns, sc) for sc, _, cd in scored[:top_k]]
    return ScanResult(hits, n_eval, n_skip, hist, metric,
                      extra={"n_unidentifiable": n_unid})


# ---------------------------------------------------------------------------
# Sample-side stratified interaction test (spec §15.1, M6)
# ---------------------------------------------------------------------------
#
# Definitions (binding for the C++ engine; see docs/STATISTICS.md):
#
# * Strata are integer labels ``0 .. S-1``, one per sample.  ``tables`` is an int64 array
#   of shape ``(S, 2**k)``; row h is the cell table (§4.1) of the samples of stratum h, so
#   ``tables[h].sum()`` is the stratum size ``n_h``.
# * A stratum is **informative** iff ``n_h >= min_stratum_size`` and its table is
#   identifiable (not both a +cell and a -cell zero, §4.2).  A table with zeros in only
#   one sign class ("one-sided zero") is informative.  Uninformative strata contribute
#   nothing to any statistic, to the exact p-value or to the degrees of freedom; an empty
#   stratum (n_h = 0) is always uninformative.
# * For informative stratum h with interval (lo_h, hi_h) (§4.2) and
#   ``f_h(d) = sum_x s_x ln(c^h_x - d s_x)`` (strictly decreasing, f_h → +inf at lo_h and
#   → -inf at hi_h), ``delta_h(theta)`` is the root of ``f_h(d) = theta``: defined for every
#   real theta, strictly decreasing, ``delta_h(theta) → lo_h`` as theta → +inf and
#   ``→ hi_h`` as theta → -inf.  ``theta_obs_h = f_h(0)`` (+inf if lo_h = 0, -inf if
#   hi_h = 0) is the stratum's observed log contrast; ``delta_h(theta_obs_h) = 0``.
# * Null fit per stratum ``m0^h = c^h - delta_h(0) s``; ``G2_h`` is the §4.2 statistic.
#   ``g2_sum = sum_h G2_h`` (df = n_informative).
# * Common-effect fit: theta_hat is the root of ``S(theta) = sum_h delta_h(theta) = 0``,
#   ``m1^h = c^h - delta_h(theta_hat) s``.  S is continuous and strictly decreasing from
#   ``sum_h hi_h`` (theta → -inf) to ``sum_h lo_h`` (theta → +inf), so a finite root exists
#   iff some informative stratum has lo_h < 0 AND some has hi_h > 0.  Otherwise (every
#   informative stratum has a zero -cell, resp. a zero +cell — "separation" in the same
#   direction in all strata, which includes the single stratum with a one-sided zero)
#   theta_hat = +inf (resp. -inf) and the limit fit is ``m1^h = c^h`` (delta_h → lo_h = 0,
#   resp. hi_h = 0): the limit statistic is finite, ``g2_het = 0`` and
#   ``g2_common = g2_sum``.  The root always lies in [min_h theta_obs_h, max_h theta_obs_h].
# * ``g2_het = sum_h 2 D(c^h || m1^h)`` (df = n_informative - 1) and
#   ``g2_common = g2_sum - g2_het``, computed in the algebraically identical, termwise
#   non-negative form ``sum_h 2 D(m1^h || m0^h)`` (Pythagorean identity of nested log-linear
#   MLEs; no cancellation when g2_common << g2_sum), clipped at >= 0.
#   D(a || b) = sum_x [a ln(a/b) - a + b] (cells with a = 0 contribute b).
# * ``z = sign(theta_hat) sqrt(g2_common)`` (0 when theta_hat == 0).
# * One informative stratum: every quantity equals the unstratified one exactly:
#   g2_common = g2_sum = G2_h, z = the §4.2 z, g2_het = 0, theta_hat = theta_obs_h.
# * No informative stratum: every statistic is 0 (theta 0, z 0), n_informative = 0; the
#   candidate is counted as unidentifiable by scans.

class StratG2Result(NamedTuple):
    g2_common: float
    theta: float              # theta_hat (natural-log k-way contrast; may be +-inf)
    z: float                  # sign(theta_hat) sqrt(g2_common)
    g2_sum: float
    g2_het: float
    n_informative: int
    informative: np.ndarray   # (S,) bool
    g2_strata: np.ndarray     # (S,) per-stratum G2_h (0 when uninformative)
    delta_null: np.ndarray    # (S,) delta_h(0) (0 when uninformative)
    delta_common: np.ndarray  # (S,) delta_h(theta_hat) (0 when uninformative)
    theta_obs: np.ndarray     # (S,) f_h(0) (+-inf for one-sided zeros, nan if uninformative)
    theta_infinite: bool      # theta_hat = +-inf (separation in every informative stratum)


DEFAULT_MIN_STRATUM_SIZE = 20


def stratum_tables(X, cols: Sequence[int], labels, n_strata: int | None = None) -> np.ndarray:
    """Per-stratum cell tables, int64 ``(S, 2**k)``; ``labels`` int in ``[0, S)`` per sample
    (``S = n_strata`` or ``labels.max() + 1``).  Naive: bincount of ``label * 2**k + cell``."""
    labels = np.asarray(labels, dtype=np.int64)
    k = len(cols)
    if labels.shape != (np.asarray(X).shape[0],):
        raise ValueError("labels must have one entry per sample")
    if labels.size and labels.min() < 0:
        raise ValueError("labels must be >= 0")
    S = int(n_strata) if n_strata is not None else (int(labels.max()) + 1 if labels.size else 0)
    if labels.size and labels.max() >= S:
        raise ValueError("label out of range")
    idx = labels * (1 << k) + _cell_index(np.asarray(X), cols)
    return np.bincount(idx, minlength=S << k).astype(np.int64).reshape(S, 1 << k)


def _interval(c: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    return -float(np.min(c[s < 0])), float(np.min(c[s > 0]))


def stratum_informative(tables, min_stratum_size: int = DEFAULT_MIN_STRATUM_SIZE) -> np.ndarray:
    """(S,) bool: stratum size >= min_stratum_size and identifiable (see above)."""
    t = np.asarray(tables, dtype=np.int64)
    k = _k_of(t[0]) if t.shape[0] else 1
    s = sign_vector(k)
    out = np.zeros(t.shape[0], dtype=bool)
    for h in range(t.shape[0]):
        n = int(t[h].sum())
        if n == 0 or n < min_stratum_size:
            continue
        lo, hi = _interval(t[h].astype(np.float64), s)
        out[h] = not (lo == 0.0 and hi == 0.0)
    return out


def _solve_delta_target(c, s, lo, hi, theta, guess=None, rtol=1e-12, max_iter=200) -> float:
    """Root of f(d) = sum s ln(c - d s) = theta on (lo, hi): bracketed Newton with bisection
    fallback, as :func:`_solve_delta` (which is the case theta = 0, guess = None)."""
    width = hi - lo
    tol = rtol * width
    a, b = lo, hi
    if guess is not None and lo < guess < hi:
        d = guess
    else:
        d = 0.0 if lo < 0.0 < hi else 0.5 * (lo + hi)
    for _ in range(max_iter):
        m = c - d * s
        f = float(np.sum(s * np.log(m))) - theta
        if f == 0.0:
            return d
        if f > 0.0:
            a = d
        else:
            b = d
        fp = -float(np.sum(1.0 / m))
        step = f / fp
        d_new = d - step
        if not (a < d_new < b):
            d_new = 0.5 * (a + b)
            step = d - d_new
        if abs(step) <= tol or (b - a) <= tol:
            return d_new
        d = d_new
    return d


def _dev(a: np.ndarray, b: np.ndarray) -> float:
    """2 D(a || b) = 2 sum [a ln(a/b) - a + b], cells with a = 0 contribute b."""
    pos = a > 0
    t = b.copy()
    t[pos] = a[pos] * np.log(a[pos] / b[pos]) - a[pos] + b[pos]
    return 2.0 * float(np.sum(t))


def g2_stratified(tables, min_stratum_size: int = DEFAULT_MIN_STRATUM_SIZE,
                  rtol: float = 1e-12, max_iter: int = 200) -> StratG2Result:
    """Stratified k-way interaction statistics of ``tables`` (S, 2**k) (spec §15.1).

    See the definitions above this function.  Algorithm (the C++ engine uses the same):
    per-stratum §4.2 solves give G2_h and delta_h(0); then theta_hat by bracketed Newton
    on ``S(theta)`` (``S' = -sum_h 1 / sum_x 1/m^h_x``) inside the bracket
    ``[min theta_obs, max theta_obs]`` (expanding geometrically from the finite end when the
    bracket is unbounded), each evaluation solving every ``delta_h(theta)`` by bracketed
    Newton warm-started from the previous iterate; stop when the theta step or the bracket
    is <= rtol * max(1, |theta|), at most ``max_iter`` outer iterations.
    """
    t = np.asarray(tables, dtype=np.int64)
    if t.ndim != 2:
        raise ValueError("tables must be 2-D (S, 2**k)")
    S = t.shape[0]
    k = _k_of(t[0]) if S else _k_of(np.zeros(4))
    s = sign_vector(k).astype(np.float64)
    inf_mask = stratum_informative(t, min_stratum_size) if S else np.zeros(0, dtype=bool)
    g2h = np.zeros(S)
    d0 = np.zeros(S)
    d1 = np.zeros(S)
    tobs = np.full(S, np.nan)
    hidx = np.flatnonzero(inf_mask)
    n_inf = int(hidx.size)
    if n_inf == 0:
        return StratG2Result(0.0, 0.0, 0.0, 0.0, 0.0, 0, inf_mask, g2h, d0, d1, tobs, False)
    cs, los, his, zs = {}, {}, {}, {}
    for h in hidx:
        c = t[h].astype(np.float64)
        r = g2(c)
        g2h[h], d0[h], zs[h] = r.g2, r.delta, r.z
        cs[h] = c
        los[h], his[h] = _interval(c, s)
        if los[h] == 0.0:
            tobs[h] = math.inf
        elif his[h] == 0.0:
            tobs[h] = -math.inf
        else:
            tobs[h] = float(np.sum(s * np.log(c)))
    g2_sum = float(np.sum(g2h))
    if n_inf == 1:
        h = int(hidx[0])
        return StratG2Result(g2h[h], float(tobs[h]), zs[h], g2_sum, 0.0, 1, inf_mask, g2h, d0,
                             d1, tobs, not math.isfinite(tobs[h]))
    if all(los[h] == 0.0 for h in hidx) or all(his[h] == 0.0 for h in hidx):
        th = math.inf if all(los[h] == 0.0 for h in hidx) else -math.inf
        z = math.copysign(math.sqrt(g2_sum), th)
        return StratG2Result(g2_sum, th, z, g2_sum, 0.0, n_inf, inf_mask, g2h, d0, d1, tobs, True)

    A = float(np.min(tobs[hidx]))
    B = float(np.max(tobs[hidx]))
    fin = [h for h in hidx if math.isfinite(tobs[h])]
    if A == B:  # every stratum has the same observed contrast: theta_hat = A, m1 = c
        theta = A
    else:
        if fin:
            w = np.array([1.0 / np.sum(1.0 / cs[h]) for h in fin])
            theta = float(np.sum(w * tobs[fin]) / np.sum(w))
        else:
            theta = 0.0
        theta = min(max(theta, A), B) if math.isfinite(A) and math.isfinite(B) else theta
        if not (A <= theta <= B):
            theta = A if math.isfinite(A) else B
        a, b = A, B
        guess = {h: d0[h] for h in hidx}
        for _ in range(max_iter):
            Ssum = 0.0
            Sp = 0.0
            for h in hidx:
                dh = _solve_delta_target(cs[h], s, los[h], his[h], theta, guess[h], rtol)
                guess[h] = dh
                Ssum += dh
                Sp -= 1.0 / float(np.sum(1.0 / (cs[h] - dh * s)))
            if Ssum == 0.0:
                break
            if Ssum > 0.0:
                a = theta
            else:
                b = theta
            step = Ssum / Sp
            th_new = theta - step
            if not (a < th_new < b):
                if math.isfinite(a) and math.isfinite(b):
                    th_new = 0.5 * (a + b)
                elif math.isfinite(a):
                    th_new = a + max(1.0, abs(a))
                else:
                    th_new = b - max(1.0, abs(b))
                step = theta - th_new
            tol = rtol * max(1.0, abs(theta))
            if abs(step) <= tol or (b - a) <= tol:
                theta = th_new
                break
            # warm start: linear prediction of delta_h at the new theta
            for h in hidx:
                m = cs[h] - guess[h] * s
                guess[h] = guess[h] - (th_new - theta) / float(np.sum(1.0 / m))
            theta = th_new
    g_het = 0.0
    g_com = 0.0
    for h in hidx:
        dh = 0.0 if A == B else _solve_delta_target(cs[h], s, los[h], his[h], theta, None, rtol)
        d1[h] = dh
        m1 = cs[h] - dh * s
        m0 = cs[h] - d0[h] * s
        g_het += _dev(cs[h], m1)
        g_com += _dev(m1, m0)
    g_het = max(0.0, g_het)
    g_com = max(0.0, g_com)
    z = math.copysign(math.sqrt(g_com), theta) if theta != 0.0 else 0.0
    return StratG2Result(g_com, float(theta), z, g2_sum, g_het, n_inf, inf_mask, g2h, d0, d1,
                         tobs, False)


def g2_stratified_loglinear(tables, min_stratum_size: int = DEFAULT_MIN_STRATUM_SIZE,
                            tol: float = 1e-11, max_iter: int = 100) -> dict:
    """Independent check of :func:`g2_stratified` (tests only): Poisson log-linear models
    on the informative strata's (stratum x 2**k) table fitted by IRLS (Newton–Raphson):

    * null: stratum x every site subset of size < k (indicator coding);
    * common: null + the full k-site product term (no stratum interaction);
    * saturated: common + stratum x k-site term (fits the data exactly).

    Returns dict(g2_sum = dev(null), g2_common = dev(null) - dev(common),
    g2_het = dev(common), theta = coefficient of the k-site term times 2**k... expressed as
    the common log contrast sum_x s_x ln m_x).  Needs strictly positive cells.
    """
    t = np.asarray(tables, dtype=np.int64)
    mask = stratum_informative(t, min_stratum_size)
    t = t[mask].astype(np.float64)
    S, size = t.shape
    k = size.bit_length() - 1
    s = sign_vector(k).astype(np.float64)
    x = np.arange(size)
    full = size - 1
    sub = [T for T in range(size) if T != full]
    # indicator of "all sites in T are 1" per cell
    ind = np.array([[1.0 if (xx & T) == T else 0.0 for xx in x] for T in range(size)])
    y = t.reshape(-1)

    def design(common: bool):
        cols = []
        for h in range(S):
            e = np.zeros(S)
            e[h] = 1.0
            for T in sub:
                cols.append(np.kron(e, ind[T]))
        if common:
            cols.append(np.tile(ind[full], S))
        return np.stack(cols, axis=1)

    def fit(Xd):
        mu = y + 0.5
        eta = np.log(mu)
        beta = np.linalg.lstsq(Xd, eta, rcond=None)[0]
        dev_old = math.inf
        for _ in range(max_iter):
            eta = Xd @ beta
            mu = np.exp(eta)
            W = mu
            zt = eta + (y - mu) / mu
            XtW = Xd.T * W
            beta = np.linalg.solve(XtW @ Xd, XtW @ zt)
            mu = np.exp(Xd @ beta)
            dev = _dev(y, mu)
            if abs(dev - dev_old) <= tol * max(1.0, dev) or dev >= dev_old:
                break
            dev_old = dev
        return mu, dev

    mu0, dev0 = fit(design(False))
    mu1, dev1 = fit(design(True))
    m1 = mu1.reshape(S, size)
    theta = float(np.sum(s * np.log(m1[0])))
    return dict(g2_sum=dev0, g2_common=dev0 - dev1, g2_het=dev1, theta=theta,
                fitted_null=mu0.reshape(S, size), fitted_common=m1)


def g2_stratified_ipf(tables, min_stratum_size: int = DEFAULT_MIN_STRATUM_SIZE,
                      tol: float = 1e-13, max_iter: int = 200_000) -> dict:
    """Second independent check (tests only; handles zero cells): iterative proportional
    fitting of the common-effect model — per-stratum (k-1)-way margins plus the pooled
    2**k table — and of the per-stratum null model (:func:`g2_ipf`).  Returns
    dict(g2_sum, g2_common, g2_het)."""
    t = np.asarray(tables, dtype=np.int64)
    mask = stratum_informative(t, min_stratum_size)
    t = t[mask].astype(np.float64)
    S, size = t.shape
    k = size.bit_length() - 1
    shape = (S,) + (2,) * k
    T = t.reshape(shape)
    m = np.ones(shape) * (T.sum(axis=tuple(range(1, k + 1)), keepdims=True) / size)
    targets = [T.sum(axis=i, keepdims=True) for i in range(1, k + 1)]
    pooled = T.sum(axis=0, keepdims=True)
    scale = max(1.0, float(T.sum()))
    for _ in range(max_iter):
        for i in range(1, k + 1):
            fm = m.sum(axis=i, keepdims=True)
            m = m * np.divide(targets[i - 1], fm, out=np.zeros_like(fm), where=fm > 0)
        fm = m.sum(axis=0, keepdims=True)
        m = m * np.divide(pooled, fm, out=np.zeros_like(fm), where=fm > 0)
        err = max(float(np.max(np.abs(m.sum(axis=i, keepdims=True) - targets[i - 1])))
                  for i in range(1, k + 1))
        if err <= tol * scale:
            break
    g_sum = sum(g2_ipf(t[h])[0] for h in range(S))
    het = _dev(t.reshape(-1), m.reshape(-1))
    return dict(g2_sum=g_sum, g2_common=g_sum - het, g2_het=het, fitted_common=m.reshape(S, size))


def _log_pmf_stratum(c: np.ndarray, s: np.ndarray) -> tuple[int, np.ndarray]:
    """(u_lo, log P(u) for u = u_lo..u_hi), unnormalised: ``-sum_x lgamma(c - u s + 1)``."""
    ulo = -int(np.min(c[s < 0]))
    uhi = int(np.min(c[s > 0]))
    u = np.arange(ulo, uhi + 1, dtype=np.int64)
    cells = c[None, :] - u[:, None] * s[None, :]
    return ulo, -np.sum(special.gammaln(cells.astype(np.float64) + 1.0), axis=1)


def _log_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.full(a.size + b.size - 1, -np.inf)
    for i in range(a.size):
        seg = out[i:i + b.size]
        out[i:i + b.size] = np.logaddexp(seg, a[i] + b)
    return out


def exact_log10_p_stratified(tables, min_stratum_size: int = DEFAULT_MIN_STRATUM_SIZE) -> float:
    """Exact conditional two-sided log10 p of the common k-way effect (spec §15.1).

    Conditional on every informative stratum's (k-1)-way margins the tables are
    ``c^h - u_h s`` with independent ``P_h(u) ∝ prod_x 1/(c^h_x - u s_x)!`` (§4.5); the
    statistic ``T = sum_h u_h`` has the convolution of these distributions (computed in log
    space) and ``t_obs = 0``.  p = sum of ``P(t)`` over ``P(t) <= P(0) (1 + 1e-7)``.
    Uninformative strata are left out; none informative → 0.0 (p = 1).  With one
    informative stratum this is :func:`exact_log10_p` of its table (returned exactly).
    """
    t = np.asarray(tables, dtype=np.int64)
    mask = stratum_informative(t, min_stratum_size)
    hidx = np.flatnonzero(mask)
    if hidx.size == 0:
        return 0.0
    if hidx.size == 1:
        return exact_log10_p(t[hidx[0]])
    k = _k_of(t[0])
    s = sign_vector(k)
    tlo = 0
    dist = None
    for h in hidx:
        ulo, lp = _log_pmf_stratum(t[h], s)
        lp = lp - np.max(lp)
        tlo += ulo
        dist = lp if dist is None else _log_convolve(dist, lp)
    lp0 = dist[-tlo]
    sel = dist <= lp0 + math.log1p(1e-7)
    lp = special.logsumexp(dist[sel]) - special.logsumexp(dist)
    return min(0.0, float(lp) / math.log(10.0))


def conditional_score_stratified(tables, min_stratum_size: int = DEFAULT_MIN_STRATUM_SIZE) -> dict:
    """Conditional score of the common k-way effect (M11; annotation column ``z_score``).

    For every informative stratum, ``E_h`` / ``V_h`` are the mean and variance of ``u`` under
    the stratum's exact conditional null ``P_h(u) ∝ prod_x 1/(c^h_x - u s_x)!`` (u = 0 is the
    observed table; full enumeration of the support here).  ``z = sum_h E_h /
    sqrt(sum_h V_h)``: the standardised distance of the observed ``t = sum_x s_x c_x`` from
    its conditional null mean, ``(t_obs - E t) / sd t`` (``t = t_obs - 2^k u``), with the
    sign of ``theta``.  ``log10_p = log10 2 Phi(-|z|)``.  No informative stratum: z = 0,
    log10_p = 0.  At k = 2 this is the Cochran–Mantel–Haenszel statistic without continuity
    correction."""
    t = np.asarray(tables, dtype=np.int64)
    mask = stratum_informative(t, min_stratum_size)
    hidx = np.flatnonzero(mask)
    out = dict(z=0.0, log10_p=0.0, sum_mean=0.0, sum_var=0.0, n_informative=int(hidx.size))
    if hidx.size == 0:
        return out
    s = sign_vector(_k_of(t[0]))
    mean = var = 0.0
    for h in hidx:
        ulo, lp = _log_pmf_stratum(t[h], s)
        P = np.exp(lp - special.logsumexp(lp))
        u = ulo + np.arange(lp.size, dtype=np.float64)
        m = float(np.sum(P * u))
        mean += m
        var += float(np.sum(P * (u - m) ** 2))
    z = mean / math.sqrt(var) if var > 0 else 0.0
    out.update(z=z, log10_p=asymptotic_log10_p(z * z), sum_mean=mean, sum_var=var)
    return out


def mean_min_fitted_cell(tables, min_stratum_size: int = DEFAULT_MIN_STRATUM_SIZE) -> float:
    """``mfc`` (M11): mean over informative strata of the smallest fitted null cell
    ``min_x (c^h_x - delta_h(0) s_x)`` (each stratum's own no-k-way fit, ``delta_null`` of
    :func:`g2_stratified`).  0 when no stratum is informative."""
    t = np.asarray(tables, dtype=np.int64)
    r = g2_stratified(t, min_stratum_size)
    hidx = np.flatnonzero(r.informative)
    if hidx.size == 0:
        return 0.0
    s = sign_vector(_k_of(t[0])).astype(np.float64)
    fit = t[hidx].astype(np.float64) - r.delta_null[hidx][:, None] * s[None, :]
    return float(fit.min(axis=1).mean())


def _log_gammaincc(a: float, x: float) -> float:
    """ln Q(a, x) (regularised upper incomplete gamma), stable for huge x: series for P
    when x < a + 1 (then ln(1 - P)), Lentz continued fraction otherwise."""
    if x <= 0.0:
        return 0.0
    lpre = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        ap, term, ssum = a, 1.0 / a, 1.0 / a
        for _ in range(10000):
            ap += 1.0
            term *= x / ap
            ssum += term
            if abs(term) < abs(ssum) * 1e-17:
                break
        P = math.exp(lpre + math.log(ssum))
        return math.log1p(-min(P, 1.0)) if P < 1.0 else -math.inf
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-16:
            break
    return lpre + math.log(h)


def chi2_log10_sf(x: float, df: int) -> float:
    """log10 of the χ²_df survival function at x (stable for huge x).  df = 1 is
    :func:`asymptotic_log10_p` exactly; df <= 0 gives 0.0 (p = 1)."""
    df = int(df)
    if df <= 0:
        return 0.0
    if df == 1:
        return asymptotic_log10_p(x)
    x = max(0.0, float(x))
    return min(0.0, _log_gammaincc(0.5 * df, 0.5 * x) / math.log(10.0))


def stratified_log10_p(r: StratG2Result) -> dict:
    """Asymptotic log10 p-values of a :class:`StratG2Result`: ``common`` (χ²₁ of g2_common),
    ``sum`` (χ²_{n_inf} of g2_sum), ``het`` (χ²_{n_inf - 1} of g2_het; 0 when n_inf <= 1)."""
    return dict(common=asymptotic_log10_p(r.g2_common),
                sum=chi2_log10_sf(r.g2_sum, r.n_informative),
                het=chi2_log10_sf(r.g2_het, r.n_informative - 1))


STRATA_SCORES = ("common", "sum")


def stratified_score(r: StratG2Result, score: str = "common") -> float:
    """Scan score: ``common`` → g2_common; ``sum`` → -log10 p of χ²_{n_inf}(g2_sum)
    (0 when no stratum is informative)."""
    if score == "common":
        return r.g2_common
    if score == "sum":
        lp = chi2_log10_sf(r.g2_sum, r.n_informative) if r.n_informative else 0.0
        return -lp if lp < 0.0 else 0.0
    raise ValueError(f"unknown strata score {score!r}")


def brute_force_scan_stratified(X, topology: Topology, labels, top_k: int = 10,
                                min_score: float | None = None, c: int = 1, col_valid=None,
                                histogram: bool = False, n_strata: int | None = None,
                                min_stratum_size: int = DEFAULT_MIN_STRATUM_SIZE,
                                score: str = "common") -> ScanResult:
    """Stratified counterpart of :func:`brute_force_scan` (metric g2 only).

    Scores every valid candidate by :func:`stratified_score`; hits as in the unstratified
    scan (top_k, min_score, ties by rank).  Histogram: signed common z
    (:attr:`StratG2Result.z`).  ``extra["n_unidentifiable"]`` counts evaluated candidates
    with no informative stratum (score 0, z 0).
    """
    if score not in STRATA_SCORES:
        raise ValueError(f"unknown strata score {score!r}")
    X = np.asarray(X)
    n_cols = X.shape[1]
    if n_cols % c:
        raise ValueError("n_cols must be a multiple of c")
    L = n_cols // c
    valid = np.ones(n_cols, dtype=bool) if col_valid is None else np.asarray(col_valid) != 0
    labels = np.asarray(labels, dtype=np.int64)
    S = int(n_strata) if n_strata is not None else int(labels.max()) + 1
    hist = np.zeros(HIST_NBINS, dtype=np.int64) if histogram else None
    scored = []
    n_eval = n_skip = n_unid = 0
    for cand in topology.iter_candidates(L, c):
        cols = list(cand.columns)
        if not valid[cols].all():
            n_skip += 1
            continue
        n_eval += 1
        r = g2_stratified(stratum_tables(X, cols, labels, S), min_stratum_size)
        if r.n_informative == 0:
            n_unid += 1
        sc = stratified_score(r, score)
        if hist is not None:
            hist[hist_bin(r.z)] += 1
        if min_score is None or sc >= min_score:
            scored.append((sc, cand.rank, cand))
    scored.sort(key=lambda t: (-t[0], t[1]))
    hits = [Hit(cd.rank, cd.loci, cd.columns, sc) for sc, _, cd in scored[:top_k]]
    return ScanResult(hits, n_eval, n_skip, hist, "g2", extra={"n_unidentifiable": n_unid})


# ---------------------------------------------------------------------------
# Group contrast (plan §18, M9)
# ---------------------------------------------------------------------------
#
# Definitions (binding for the C++ engine, ``hgsse._core.g2_contrast`` / the contrast scan):
#
# * Tables: one 2**k table per *cell*; a cell is (group g, sample stratum h), or just the
#   group without strata.  ``groups[i]`` is the group of cell i in ``0..G-1``, or -1 for a cell
#   left out (its stratum lacks one of the groups); left-out cells are ignored entirely.
# * A cell is informative under the M6 rule (``stratum_informative``: total >=
#   ``min_size`` and identifiable).  A group is informative if at least one of its cells is.
# * Null model: lower-order terms (every site subset of size < k) free per cell, one k-way
#   term theta shared by every informative cell.  Alternative: one theta_g per group, shared
#   by the group's cells.  ``g2_contrast`` = 2 (loglik_alt - loglik_null) =
#   ``sum_g g2_common(cells of g) - g2_common(all cells)``; df = (informative groups) - 1.
#   Computed as ``g2_het(all) - sum_g g2_het(cells of g)`` with :func:`g2_stratified` (the two
#   are equal; the latter needs no cancellation in the unstratified case, where every group
#   has one cell, ``g2_het(group) = 0`` and g2_contrast is the strata heterogeneity
#   statistic with the groups as strata).
# * Fewer than two informative groups: untestable; every statistic 0, df 0 (scans count the
#   candidate as unidentifiable).
# * theta_g = the group's :func:`g2_stratified` theta_hat (one cell: its observed log
#   contrast; +-inf under one-directional separation in every informative cell of the group;
#   NaN for a group that is not informative), ``g2_g`` = its g2_common (1-df test of
#   theta_g = 0).  Two groups (group 0 = reference): ``theta_diff = theta_1 - theta_0`` (may
#   be +-inf or NaN) and ``z = sign(theta_diff) sqrt(g2_contrast)`` (0 when theta_diff is NaN
#   or 0).  More groups: ``z = sqrt(g2_contrast)`` (unsigned).
# * Exact p (two groups, one cell each): conditional on each table's (k-1)-way margins and
#   on ``u_0 + u_1 = 0`` (u_g = shift of table g along s; the sum is sufficient for the
#   shared theta), ``P(u) ∝ w_0(u) w_1(-u)`` with ``w_g(u) = prod_x 1/(c^g_x - u s_x)!``;
#   two-sided p = sum of ``P(u)`` over ``P(u) <= P(0) (1 + 1e-7)`` (the §4.5 convention).
#   Either table uninformative: 0.0 (p = 1).
# * Exact p, general (M9c; any number of groups, with or without strata):
#   :func:`exact_log10_p_contrast_cells`.  Conditional on every informative cell's (k-1)-way
#   margins each cell table is ``c^i - u_i s`` with ``P(u_i) ∝ w_i(u_i) lambda_{g(i)}^{u_i}``
#   (lambda_g a function of theta_g).  Under the null (one theta) the sum ``U = sum_i u_i``
#   is sufficient for the common theta; given U = 0 the cells' u_i have the joint law
#   ``prod_i w_i(u_i)`` on ``sum_i u_i = 0``, free of every parameter.  The test statistic is
#   the vector of group totals ``V_g = sum_{i in g} u_i`` (the sufficient statistics of the
#   alternative), with ``P(V) ∝ prod_g W_g(V_g)`` on ``sum_g V_g = 0``, ``W_g`` = the
#   convolution of the group's cell weights; the observed point is V = 0 and the two-sided
#   p is the sum of ``P(V)`` over ``P(V) <= P(0) (1 + 1e-7)``.  Groups without an
#   informative cell drop out (as for df); fewer than two informative groups: 0.0 (p = 1).
#   Two groups of one cell each: :func:`exact_log10_p_contrast` (same p).

class ContrastResult(NamedTuple):
    g2_contrast: float
    z: float
    theta_diff: float
    df: int
    n_groups_informative: int
    theta: np.ndarray        # (G,) theta_g (nan if the group is not informative)
    g2: np.ndarray           # (G,) within-group g2_common
    n_informative: np.ndarray  # (G,) informative cells per group
    g2_sum: float
    g2_common: float          # null fit over all informative cells
    theta_common: float


def g2_contrast(tables, groups, n_groups: int | None = None,
                min_size: int = DEFAULT_MIN_STRATUM_SIZE) -> ContrastResult:
    """Group contrast of cell ``tables`` (S, 2**k) with ``groups`` (S,) (see the definitions
    above)."""
    t = np.asarray(tables, dtype=np.int64)
    g = np.asarray(groups, dtype=np.int64).reshape(-1)
    if t.ndim != 2 or t.shape[0] != g.shape[0]:
        raise ValueError("tables must be (S, 2**k) and groups (S,)")
    G = int(n_groups) if n_groups is not None else int(g.max()) + 1
    if G < 2:
        raise ValueError("a contrast needs at least two groups")
    use = g >= 0
    allr = g2_stratified(t[use], min_size) if use.any() else None
    theta = np.full(G, np.nan)
    g2g = np.zeros(G)
    ninf = np.zeros(G, dtype=np.int64)
    het_g = 0.0
    for j in range(G):
        rows = t[g == j]
        if rows.shape[0] == 0:
            continue
        ninf[j] = int(stratum_informative(rows, min_size).sum())
        if ninf[j] == 0:
            continue
        r = g2_stratified(rows, min_size)
        theta[j], g2g[j] = r.theta, r.g2_common
        het_g += r.g2_het
    ng = int(np.sum(ninf > 0))
    g2_sum = allr.g2_sum if allr is not None else 0.0
    g2c = allr.g2_common if allr is not None else 0.0
    thc = allr.theta if allr is not None else 0.0
    if ng < 2:
        return ContrastResult(0.0, 0.0, math.nan, 0, ng, theta, g2g, ninf, g2_sum, g2c, thc)
    stat = max(0.0, allr.g2_het - het_g)
    if G == 2:
        with np.errstate(invalid="ignore"):
            d = float(theta[1] - theta[0])
        sg = 1.0 if d > 0 else (-1.0 if d < 0 else 0.0)
        z = sg * math.sqrt(stat)
    else:
        d = math.nan
        z = math.sqrt(stat)
    return ContrastResult(stat, z, d, ng - 1, ng, theta, g2g, ninf, g2_sum, g2c, thc)


def contrast_log10_p(r: ContrastResult) -> float:
    """Asymptotic log10 p of a :class:`ContrastResult` (χ²_df; 0 when untestable)."""
    return chi2_log10_sf(r.g2_contrast, r.df)


def exact_log10_p_contrast(table0, table1, min_size: int = DEFAULT_MIN_STRATUM_SIZE) -> float:
    """Exact conditional two-sided log10 p of homogeneity of two groups' k-way terms
    (one table per group; see the definitions above).  Direct enumeration of u."""
    c0 = np.asarray(table0, dtype=np.int64)
    c1 = np.asarray(table1, dtype=np.int64)
    inf = stratum_informative(np.stack([c0, c1]), min_size)
    if not inf.all():
        return 0.0
    k = _k_of(c0)
    s = sign_vector(k)
    lo = max(-int(np.min(c0[s < 0])), -int(np.min(c1[s > 0])))
    hi = min(int(np.min(c0[s > 0])), int(np.min(c1[s < 0])))
    u = np.arange(lo, hi + 1, dtype=np.int64)
    a = c0[None, :] - u[:, None] * s[None, :]
    b = c1[None, :] + u[:, None] * s[None, :]
    lp = -(np.sum(special.gammaln(a + 1.0), axis=1) + np.sum(special.gammaln(b + 1.0), axis=1))
    lp0 = lp[-lo]
    sel = lp <= lp0 + math.log1p(1e-7)
    out = special.logsumexp(lp[sel]) - special.logsumexp(lp)
    return min(0.0, float(out) / math.log(10.0))


def _group_log_weights(t: np.ndarray, rows, s: np.ndarray) -> tuple[int, np.ndarray]:
    """(V_lo, log W(V) for V = V_lo..V_hi) of a group whose informative cells are ``t[rows]``:
    the log-space convolution of the cells' conditional weights (each scaled to max 0)."""
    lo, dist = 0, None
    for i in rows:
        ulo, lp = _log_pmf_stratum(t[i], s)
        lp = lp - np.max(lp)
        lo += ulo
        dist = lp if dist is None else _log_convolve(dist, lp)
    return lo, dist


def exact_log10_p_contrast_cells(tables, groups, n_groups: int | None = None,
                                 min_size: int = DEFAULT_MIN_STRATUM_SIZE) -> float:
    """Exact conditional two-sided log10 p of homogeneity of the groups' k-way terms for cell
    ``tables`` (S, 2**k) of ``groups`` (S,) (any number of groups, with or without strata;
    see the definitions above, "Exact p, general").  Direct enumeration of the group totals
    over the full supports, without truncation: for small tables (validation only; the
    engine's ``hgsse._core.exact_log10_p_contrast`` truncates with a bound)."""
    t = np.asarray(tables, dtype=np.int64)
    g = np.asarray(groups, dtype=np.int64).reshape(-1)
    if t.ndim != 2 or t.shape[0] != g.shape[0]:
        raise ValueError("tables must be (S, 2**k) and groups (S,)")
    G = int(n_groups) if n_groups is not None else int(g.max()) + 1
    inf = stratum_informative(t, min_size) & (g >= 0)
    k = _k_of(t[0])
    s = sign_vector(k)
    supports = []
    for j in range(G):
        rows = np.flatnonzero(inf & (g == j))
        if rows.size:
            supports.append(_group_log_weights(t, rows, s))
    if len(supports) < 2:
        return 0.0
    # Grid over the first G' - 1 group totals; the last is minus their sum.
    los = [lo for lo, _ in supports[:-1]]
    grids = np.meshgrid(*[np.arange(w.size) for _, w in supports[:-1]], indexing="ij")
    lp = np.zeros(grids[0].shape)
    vsum = np.zeros(grids[0].shape, dtype=np.int64)
    for (lo, w), ix in zip(supports[:-1], grids):
        lp = lp + w[ix]
        vsum = vsum + (ix + lo)
    lo_l, w_l = supports[-1]
    j = -vsum - lo_l
    ok = (j >= 0) & (j < w_l.size)
    lp = lp[ok] + w_l[j[ok]]
    at0 = np.all([(ix + lo) == 0 for ix, lo in zip(grids, los)], axis=0)[ok]
    lp0 = float(lp[at0][0])
    sel = lp <= lp0 + math.log1p(1e-7)
    out = special.logsumexp(lp[sel]) - special.logsumexp(lp)
    return min(0.0, float(out) / math.log(10.0))


def exact_contrast_null_sample(tables, groups, n_groups: int | None = None,
                               min_size: int = DEFAULT_MIN_STRATUM_SIZE, n: int = 1000,
                               rng=None) -> np.ndarray:
    """Draws of the group totals V (n, G') from the conditional null of
    :func:`exact_log10_p_contrast_cells` by rejection: independent u_i ~ w_i per informative
    cell (its own §4.5 distribution), kept when sum_i u_i = 0 (validation only)."""
    rng = np.random.default_rng(rng)
    t = np.asarray(tables, dtype=np.int64)
    g = np.asarray(groups, dtype=np.int64).reshape(-1)
    G = int(n_groups) if n_groups is not None else int(g.max()) + 1
    inf = stratum_informative(t, min_size) & (g >= 0)
    s = sign_vector(_k_of(t[0]))
    cells = []
    for j in range(G):
        for i in np.flatnonzero(inf & (g == j)):
            ulo, lp = _log_pmf_stratum(t[i], s)
            pr = np.exp(lp - np.max(lp))
            cells.append((j, ulo, pr / pr.sum()))
    gid = sorted({j for j, _, _ in cells})
    out = []
    while len(out) < n:
        m = max(4 * (n - len(out)), 1000)
        u = np.stack([ulo + rng.choice(pr.size, size=m, p=pr) for _, ulo, pr in cells], axis=1)
        keep = u.sum(axis=1) == 0
        for row in u[keep]:
            out.append([sum(int(row[c]) for c, (j, _, _) in enumerate(cells) if j == jj)
                        for jj in gid])
    return np.asarray(out[:n], dtype=np.int64)


def g2_contrast_loglinear(tables, groups, n_groups: int | None = None,
                          min_size: int = DEFAULT_MIN_STRATUM_SIZE, tol: float = 1e-12,
                          max_iter: int = 200) -> dict:
    """Independent check of :func:`g2_contrast` (tests only): the two nested Poisson
    log-linear models fitted by IRLS on the informative cells' (cell x 2**k) table.

    * null: cell x every site subset of size < k (indicator coding) + one k-site term;
    * alternative: the same with one k-site term per group.

    ``g2_contrast = dev(null) - dev(alt)``; ``theta`` (G,) are the alternative's fitted log
    contrasts ``sum_x s_x ln m_x`` of each group's first informative cell.  Needs finite
    MLEs (strictly positive cells are safe).
    """
    t = np.asarray(tables, dtype=np.int64)
    g = np.asarray(groups, dtype=np.int64).reshape(-1)
    G = int(n_groups) if n_groups is not None else int(g.max()) + 1
    use = g >= 0
    t, g = t[use], g[use]
    mask = stratum_informative(t, min_size)
    t, g = t[mask].astype(np.float64), g[mask]
    S, size = t.shape
    k = size.bit_length() - 1
    s = sign_vector(k).astype(np.float64)
    full = size - 1
    ind = np.array([[1.0 if (xx & T) == T else 0.0 for xx in range(size)] for T in range(size)])
    y = t.reshape(-1)
    base = []
    for h in range(S):
        e = np.zeros(S)
        e[h] = 1.0
        for T in range(full):
            base.append(np.kron(e, ind[T]))
    gl = sorted(set(int(x) for x in g))
    x_null = np.stack(base + [np.tile(ind[full], S)], axis=1)
    alt = []
    for j in gl:
        alt.append(np.kron((g == j).astype(np.float64), ind[full]))
    x_alt = np.stack(base + alt, axis=1)

    def fit(Xd):
        mu = y + 0.5
        beta = np.linalg.lstsq(Xd, np.log(mu), rcond=None)[0]
        dev_old = math.inf
        for _ in range(max_iter):
            eta = Xd @ beta
            mu = np.exp(eta)
            zt = eta + (y - mu) / mu
            XtW = Xd.T * mu
            beta = np.linalg.solve(XtW @ Xd, XtW @ zt)
            mu = np.exp(Xd @ beta)
            dev = _dev(y, mu)
            if abs(dev - dev_old) <= tol * max(1.0, dev):
                break
            dev_old = dev
        return mu, dev

    _, d0 = fit(x_null)
    mu1, d1 = fit(x_alt)
    m1 = mu1.reshape(S, size)
    theta = np.full(G, np.nan)
    for j in gl:
        h = int(np.flatnonzero(g == j)[0])
        theta[j] = float(np.sum(s * np.log(m1[h])))
    return dict(g2_contrast=max(0.0, d0 - d1), dev_null=d0, dev_alt=d1, theta=theta,
                df=len(gl) - 1)


def brute_force_scan_contrast(X, topology: Topology, groups, strata=None, top_k: int = 10,
                              min_score: float | None = None, c: int = 1, col_valid=None,
                              histogram: bool = False, n_groups: int | None = None,
                              n_strata: int | None = None,
                              min_size: int = DEFAULT_MIN_STRATUM_SIZE, P=None) -> ScanResult:
    """Contrast counterpart of :func:`brute_force_scan` (metric g2): every valid candidate
    scored by :func:`g2_contrast` of its (group x stratum) cell tables.

    ``groups``: (M,) int group per sample in ``0..G-1``; ``strata``: (M,) int stratum per
    sample or None.  Cells are ``g * S + h``; a stratum takes part only if every group has
    at least ``min_size`` samples in it (other cells get group -1).  Without strata every
    group is one cell (``min_size`` then applies per group).  Hits as in the unstratified
    scan; histogram of z; ``extra["n_unidentifiable"]`` counts candidates with fewer than two
    informative groups.  ``P`` (M, L) presence: complete-case cell tables
    (:func:`complete_case_stratum_tables`; the cell rule then applies to complete counts).
    """
    X = np.asarray(X)
    n_cols = X.shape[1]
    if n_cols % c:
        raise ValueError("n_cols must be a multiple of c")
    L = n_cols // c
    valid = np.ones(n_cols, dtype=bool) if col_valid is None else np.asarray(col_valid) != 0
    gr = np.asarray(groups, dtype=np.int64)
    G = int(n_groups) if n_groups is not None else int(gr.max()) + 1
    st = np.zeros_like(gr) if strata is None else np.asarray(strata, dtype=np.int64)
    S = (int(n_strata) if n_strata is not None else int(st.max()) + 1) if strata is not None else 1
    cell = gr * S + st
    sizes = np.bincount(cell, minlength=G * S).reshape(G, S)
    ok_stratum = np.all(sizes >= max(1, min_size), axis=0)
    cell_group = np.array([gg if ok_stratum[h] else -1 for gg in range(G) for h in range(S)])
    hist = np.zeros(HIST_NBINS, dtype=np.int64) if histogram else None
    scored = []
    n_eval = n_skip = n_unid = 0
    for cand in topology.iter_candidates(L, c):
        cols = list(cand.columns)
        if not valid[cols].all():
            n_skip += 1
            continue
        n_eval += 1
        tabs = (stratum_tables(X, cols, cell, G * S) if P is None
                else complete_case_stratum_tables(X, P, cols, cell, c, G * S))
        r = g2_contrast(tabs, cell_group, G, min_size)
        if r.n_groups_informative < 2:
            n_unid += 1
        sc = r.g2_contrast
        if hist is not None:
            hist[hist_bin(r.z)] += 1
        if min_score is None or sc >= min_score:
            scored.append((sc, cand.rank, cand))
    scored.sort(key=lambda t: (-t[0], t[1]))
    hits = [Hit(cd.rank, cd.loci, cd.columns, sc) for sc, _, cd in scored[:top_k]]
    return ScanResult(hits, n_eval, n_skip, hist, "g2", extra={"n_unidentifiable": n_unid})


# ---------------------------------------------------------------------------
# Complete-case counting (spec §16.5, M7.3)
# ---------------------------------------------------------------------------
#
# Definitions (binding for the C++ engine; see docs/STATISTICS.md):
#
# * Data are a 0/1 value matrix ``X`` (M, L*c) and a 0/1 presence matrix ``P`` (M, L), one
#   presence column per locus shared by its c channels.  Value bits are 0 wherever the
#   sample is missing at the locus (``X[m, l*c + ch] <= P[m, l]``).
# * A candidate with columns ``cols`` (loci ``cols // c``) counts only the samples present
#   at all k of its loci: its **complete set**.  The cell table is the ordinary §4.1 table of
#   the complete rows; ``m_complete`` (= the table total) is the size of the complete set.
# * Counting identity (what the engine computes): for a subset T of the k sites,
#       N(T) = popcount( AND_{j in T} v_j  AND  AND_{j not in T} p_j )
#   (equivalently popcount(AND_{j in T} v_j AND P) with P = AND_j p_j, since v_j ⊆ p_j);
#   N(∅) = m_complete, and the cells follow by the usual superset Möbius inversion.  That is
#   2^k AND-popcounts per candidate (no N(T) is a constant: every one depends on all k
#   presence columns).
# * Statistics (g2, delta, z, exact p, unidentifiable rule) apply to the table unchanged.
# * **Informative** (unstratified): ``m_complete >= min_complete`` (default 1) and the table is
#   identifiable.  An uninformative candidate scores 0 (z 0) and is counted as
#   unidentifiable (no third counter).  With sample strata each stratum's table is the
#   complete-case table of the stratum's samples and the M6 rule applies unchanged: a
#   stratum is informative iff its *complete* count is >= min_stratum_size and its table is
#   identifiable.  The unstratified case is exactly the one-stratum case with
#   min_stratum_size = min_complete.
# * With no missing data (P all ones) every quantity equals the ordinary one exactly.

DEFAULT_MIN_COMPLETE = 1


def complete_mask(P, loci: Sequence[int]) -> np.ndarray:
    """(M,) bool: samples present at every locus in ``loci``."""
    P = np.asarray(P)
    out = np.ones(P.shape[0], dtype=bool)
    for l in loci:
        out &= P[:, int(l)] != 0
    return out


def m_complete(P, loci: Sequence[int]) -> int:
    """Size of the complete set of a candidate (samples present at all its loci)."""
    return int(complete_mask(P, loci).sum())


def _check_cc(X, P, c: int):
    X = np.asarray(X)
    P = np.asarray(P)
    if X.ndim != 2 or P.ndim != 2 or X.shape[0] != P.shape[0]:
        raise ValueError("X (M, L*c) and P (M, L) must be 2-D with the same M")
    if X.shape[1] != P.shape[1] * int(c):
        raise ValueError("X must have L*c columns for P with L columns")
    rep = np.repeat(P != 0, int(c), axis=1)
    if np.any((X != 0) & ~rep):
        raise ValueError("value bits must be 0 where the sample is missing (X <= P)")
    return X, P


def complete_case_table(X, P, cols: Sequence[int], c: int = 1) -> np.ndarray:
    """Naive complete-case cell table: the §4.1 table of the rows present at every locus of
    ``cols`` (loci ``col // c``).  int64, length ``2**k``."""
    X, P = _check_cc(X, P, c)
    rows = complete_mask(P, [int(col) // int(c) for col in cols])
    return cell_table(X[rows], cols)


def and_monomials_complete_case(X, P, cols: Sequence[int], c: int = 1) -> np.ndarray:
    """The counting identity: ``N[T] = #samples with value 1 at every column in T and
    present at every other column's locus`` (direct AND of value and presence columns)."""
    X, P = _check_cc(X, P, c)
    k = len(cols)
    M = X.shape[0]
    out = np.empty(1 << k, dtype=np.int64)
    for T in range(1 << k):
        acc = np.ones(M, dtype=bool)
        for j in range(k):
            if T >> j & 1:
                acc &= X[:, cols[j]] != 0
            else:
                acc &= P[:, cols[j] // c] != 0
        out[T] = int(acc.sum())
    return out


def complete_case_stratum_tables(X, P, cols: Sequence[int], labels, c: int = 1,
                                 n_strata: int | None = None) -> np.ndarray:
    """Per-stratum complete-case tables ``(S, 2**k)``: :func:`stratum_tables` of the complete
    rows (an empty complete set gives a zero row)."""
    X, P = _check_cc(X, P, c)
    labels = np.asarray(labels, dtype=np.int64)
    S = int(n_strata) if n_strata is not None else int(labels.max()) + 1
    rows = complete_mask(P, [int(col) // int(c) for col in cols])
    return stratum_tables(X[rows], cols, labels[rows], S)


def complete_case_g2(table, min_complete: int = DEFAULT_MIN_COMPLETE) -> G2Result:
    """g2 of a complete-case table with the ``min_complete`` floor: the §4.2 result if the
    table is informative (total >= min_complete and identifiable), else all zeros with
    ``unidentifiable=True``."""
    t = np.asarray(table, dtype=np.int64)
    if not stratum_informative(t[None, :], int(min_complete))[0]:
        return G2Result(0.0, 0.0, 0.0, True)
    return g2(t)


def brute_force_scan_complete_case(X, P, topology: Topology, top_k: int = 10,
                                   min_score: float | None = None, c: int = 1, col_valid=None,
                                   histogram: bool = False,
                                   min_complete: int = DEFAULT_MIN_COMPLETE) -> ScanResult:
    """Complete-case counterpart of :func:`brute_force_scan` (metric g2 only).

    Every valid candidate is scored by :func:`complete_case_g2` on its complete-case table;
    hits, histogram (signed z) and tie rules as in the ordinary scan.
    ``extra["n_unidentifiable"]`` counts evaluated candidates that are not informative
    (unidentifiable table or ``m_complete < min_complete``); ``extra["m_complete"]`` maps
    hit rank -> m_complete."""
    X, P = _check_cc(X, P, c)
    n_cols = X.shape[1]
    L = n_cols // c
    valid = np.ones(n_cols, dtype=bool) if col_valid is None else np.asarray(col_valid) != 0
    hist = np.zeros(HIST_NBINS, dtype=np.int64) if histogram else None
    scored = []
    n_eval = n_skip = n_unid = 0
    mc = {}
    for cand in topology.iter_candidates(L, c):
        cols = list(cand.columns)
        if not valid[cols].all():
            n_skip += 1
            continue
        n_eval += 1
        t = complete_case_table(X, P, cols, c)
        r = complete_case_g2(t, min_complete)
        n_unid += bool(r.unidentifiable)
        if hist is not None:
            hist[hist_bin(r.z)] += 1
        if min_score is None or r.g2 >= min_score:
            scored.append((r.g2, cand.rank, cand))
            mc[cand.rank] = int(t.sum())
    scored.sort(key=lambda t_: (-t_[0], t_[1]))
    hits = [Hit(cd.rank, cd.loci, cd.columns, sc) for sc, _, cd in scored[:top_k]]
    return ScanResult(hits, n_eval, n_skip, hist, "g2",
                      extra={"n_unidentifiable": n_unid,
                             "m_complete": {h.rank: mc[h.rank] for h in hits}})


def brute_force_scan_stratified_complete_case(
        X, P, topology: Topology, labels, top_k: int = 10, min_score: float | None = None,
        c: int = 1, col_valid=None, histogram: bool = False, n_strata: int | None = None,
        min_stratum_size: int = DEFAULT_MIN_STRATUM_SIZE, score: str = "common") -> ScanResult:
    """Complete-case counterpart of :func:`brute_force_scan_stratified`: per-stratum
    complete-case tables (:func:`complete_case_stratum_tables`), then the §15.1 statistic
    unchanged (a stratum is informative iff its complete count >= min_stratum_size and its
    table is identifiable)."""
    if score not in STRATA_SCORES:
        raise ValueError(f"unknown strata score {score!r}")
    X, P = _check_cc(X, P, c)
    n_cols = X.shape[1]
    L = n_cols // c
    valid = np.ones(n_cols, dtype=bool) if col_valid is None else np.asarray(col_valid) != 0
    labels = np.asarray(labels, dtype=np.int64)
    S = int(n_strata) if n_strata is not None else int(labels.max()) + 1
    hist = np.zeros(HIST_NBINS, dtype=np.int64) if histogram else None
    scored = []
    n_eval = n_skip = n_unid = 0
    for cand in topology.iter_candidates(L, c):
        cols = list(cand.columns)
        if not valid[cols].all():
            n_skip += 1
            continue
        n_eval += 1
        r = g2_stratified(complete_case_stratum_tables(X, P, cols, labels, c, S),
                          min_stratum_size)
        if r.n_informative == 0:
            n_unid += 1
        sc = stratified_score(r, score)
        if hist is not None:
            hist[hist_bin(r.z)] += 1
        if min_score is None or sc >= min_score:
            scored.append((sc, cand.rank, cand))
    scored.sort(key=lambda t_: (-t_[0], t_[1]))
    hits = [Hit(cd.rank, cd.loci, cd.columns, sc) for sc, _, cd in scored[:top_k]]
    return ScanResult(hits, n_eval, n_skip, hist, "g2", extra={"n_unidentifiable": n_unid})


# ---------------------------------------------------------------------------
# M12: full Tarone testability (docs/STATISTICS.md "Multiple testing")
# ---------------------------------------------------------------------------
#
# p_min of a candidate = the smallest exact conditional p-value (§4.5 / §15.1, two-sided
# rule with tie tolerance 1e-7) that any table with the candidate's (k-1)-way margins can
# reach. The conditional law of u (unstratified) or of T = sum_h u_h (strata) is
# log-concave, so p(t) is smallest at an endpoint of the support: p_min is the exact p of
# the extreme table at the lower or the upper end, whichever is smaller. Brute force below
# computes exactly that, with the same exact-p functions the annotation uses.
#
# Full Tarone at level alpha: m(d) = #{testable candidates with p_min <= d};
# j* = min{j >= 1 : m(alpha / j) <= j}; reject exact p <= alpha / j*.
#
# Engine histogram: bin 0 = "counted at every threshold"; bin b >= 1 has lower edge
# TARONE_LO + (b - 1) * TARONE_BIN_WIDTH; a value v (log10, a lower bound on p_min) goes to
# bin 1 + floor((v - TARONE_MARGIN - TARONE_LO) / width) (0 below TARONE_LO, clamped at the
# top). count(t) = candidates in bins whose lower edge is <= t.

TARONE_LO = -50.0
TARONE_BIN_WIDTH = 0.01
TARONE_INNER = 5000
TARONE_NBINS = TARONE_INNER + 1
TARONE_MARGIN = 1e-6


def _extreme_tables(c: np.ndarray, s: np.ndarray):
    ulo = -int(np.min(c[s < 0]))
    uhi = int(np.min(c[s > 0]))
    return c - ulo * s, c - uhi * s


def tarone_log10_p_min(table) -> float:
    """log10 of the smallest attainable exact p (:func:`exact_log10_p`) given the table's
    (k-1)-way margins: the smaller of the exact p of the two extreme tables (0 for a
    one-point support)."""
    c = np.asarray(table, dtype=np.int64)
    s = sign_vector(_k_of(c))
    a, b = _extreme_tables(c, s)
    return min(exact_log10_p(a), exact_log10_p(b))


def tarone_log10_p_min_stratified(tables,
                                  min_stratum_size: int = DEFAULT_MIN_STRATUM_SIZE) -> float:
    """As :func:`tarone_log10_p_min` for the stratified exact test
    (:func:`exact_log10_p_stratified`): every informative stratum at its lower (resp.
    upper) endpoint; uninformative strata are left unchanged (they do not enter the test)."""
    t = np.asarray(tables, dtype=np.int64)
    mask = stratum_informative(t, min_stratum_size)
    if not mask.any():
        return 0.0
    s = sign_vector(_k_of(t[0]))
    lo_t, hi_t = t.copy(), t.copy()
    for h in np.flatnonzero(mask):
        lo_t[h], hi_t[h] = _extreme_tables(t[h], s)
    return min(exact_log10_p_stratified(lo_t, min_stratum_size),
               exact_log10_p_stratified(hi_t, min_stratum_size))


def tarone_bin(v: float) -> int:
    """Engine histogram bin of a lower bound ``v`` on log10 p_min (margin applied)."""
    if not (v > -math.inf):
        return 0
    x = (v - TARONE_MARGIN - TARONE_LO) / TARONE_BIN_WIDTH
    if not (x >= 0.0):
        return 0
    fl = math.floor(x)
    if fl >= TARONE_INNER:
        return TARONE_NBINS - 1
    return 1 + int(fl)


def tarone_histogram(log10_p_min) -> np.ndarray:
    """Histogram (TARONE_NBINS counts) of the given log10 p_min values."""
    h = np.zeros(TARONE_NBINS, dtype=np.int64)
    for v in np.asarray(log10_p_min, dtype=np.float64).reshape(-1):
        h[tarone_bin(float(v))] += 1
    return h


def tarone_solve_exact(log10_p_min, alpha: float) -> tuple[int, int]:
    """(j*, m(alpha / j*)) from exact (unbinned) log10 p_min values of the testable
    candidates."""
    v = np.sort(np.asarray(log10_p_min, dtype=np.float64).reshape(-1))
    la = math.log10(alpha)

    def m(j: int) -> int:
        return int(np.searchsorted(v, la - math.log10(j), side="right"))

    lo, hi = 1, max(1, v.size)
    while lo < hi:
        mid = (lo + hi) // 2
        if m(mid) <= mid:
            hi = mid
        else:
            lo = mid + 1
    return lo, m(lo)


def tarone_solve_hist(hist, alpha: float) -> tuple[int, int]:
    """(j, count(alpha / j)) from an engine histogram (the engine's tarone_solve)."""
    h = np.asarray(hist, dtype=np.int64)
    cum = np.cumsum(h)
    la = math.log10(alpha)

    def count(j: int) -> int:
        x = (la - math.log10(j) - TARONE_LO) / TARONE_BIN_WIDTH + 1e-9
        b = 0 if x < 0 else int(min(h.size - 1, 1 + math.floor(x)))
        return int(cum[b])

    lo, hi = 1, max(1, int(h.sum()))
    while lo < hi:
        mid = (lo + hi) // 2
        if count(mid) <= mid:
            hi = mid
        else:
            lo = mid + 1
    return lo, count(lo)


def brute_force_tarone(X, topology: Topology, alpha: float = 0.05, c: int = 1,
                       col_valid=None, labels=None, n_strata: int | None = None,
                       min_stratum_size: int = DEFAULT_MIN_STRATUM_SIZE) -> dict:
    """Exact p_min of every testable candidate of ``topology`` on ``X`` (with ``labels``:
    the stratified test) and the full-Tarone solves. Returns ``log10_p_min`` (testable
    candidates, rank order), ``n_testable``, ``exact`` = (j*, m) unbinned and ``binned`` =
    the engine's histogram solve on the same exact values (``hist``)."""
    X = np.asarray(X)
    n_cols = X.shape[1]
    L = n_cols // c
    valid = np.ones(n_cols, dtype=bool) if col_valid is None else np.asarray(col_valid) != 0
    Xi = X.astype(np.int64)
    k = topology.k
    weights = np.int64(1) << np.arange(k, dtype=np.int64)
    S = None
    if labels is not None:
        labels = np.asarray(labels, dtype=np.int64)
        S = int(n_strata) if n_strata is not None else int(labels.max()) + 1
    vals = []
    for cand in topology.iter_candidates(L, c):
        cols = list(cand.columns)
        if not valid[cols].all():
            continue
        if S is None:
            table = np.bincount(Xi[:, cols] @ weights, minlength=1 << k)
            if g2(table).unidentifiable:
                continue
            vals.append(tarone_log10_p_min(table))
        else:
            t = stratum_tables(X, cols, labels, S)
            if not stratum_informative(t, min_stratum_size).any():
                continue
            vals.append(tarone_log10_p_min_stratified(t, min_stratum_size))
    v = np.asarray(vals, dtype=np.float64)
    hist = tarone_histogram(v)
    return dict(log10_p_min=v, n_testable=int(v.size), exact=tarone_solve_exact(v, alpha),
                binned=tarone_solve_hist(hist, alpha), hist=hist)
