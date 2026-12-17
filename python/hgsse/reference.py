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
See :func:`hist_bin`: 482 bins; bin 0 is ``v < -12``, bin ``1+i`` is
``-12 + 0.05 i <= v < -12 + 0.05 (i+1)`` for ``i in 0..479``, bin 481 is
``v >= 12``.  Bin computed as ``floor((v + 12.0) * 20.0)`` in double.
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
    "Topology", "Candidate", "window", "split", "dilated", "from_patterns",
    "DEFAULT_MAX_PATTERN_ROWS", "Hit", "ScanResult", "brute_force_scan",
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
HIST_NBINS = HIST_NBINS_INNER + 2  # + underflow (bin 0) + overflow (bin 481)


def hist_bin(v: float) -> int:
    """Histogram bin of value ``v`` (482 bins).

    ``i = floor((v + 12.0) * 20.0)`` computed in IEEE double (multiply by 20.0,
    do not divide by 0.05).  ``i < 0`` → bin 0 (underflow, ``v < -12``);
    ``i >= 480`` → bin 481 (overflow, ``v >= 12``); otherwise bin ``i + 1``.
    NaN is not expected (scores are always finite); it is put in bin 0.
    """
    v = float(v)
    if not v == v:
        return 0
    t = math.floor((v + 12.0) * 20.0)
    if t < 0:
        return 0
    if t >= HIST_NBINS_INNER:
        return HIST_NBINS - 1
    return int(t) + 1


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
    n_eval = n_skip = 0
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
        else:
            score = metric_score(table, metric)
            hv = score
        if hist is not None:
            hist[hist_bin(hv)] += 1
        if min_score is None or score >= min_score:
            scored.append((score, cand.rank, cand))
    scored.sort(key=lambda t: (-t[0], t[1]))
    hits = [Hit(cd.rank, cd.loci, cd.columns, sc) for sc, _, cd in scored[:top_k]]
    return ScanResult(hits, n_eval, n_skip, hist, metric)
