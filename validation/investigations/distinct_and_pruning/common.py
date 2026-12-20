"""Shared helpers for the distinct-test / enumeration-pruning investigation.

Nothing here touches the engine: candidates come from ``Topology.enumerate`` and cell tables
are recomputed in NumPy from the packed words of a ``hgsse.Dataset`` (``ds.words``), with the
engine's conventions (cell index x, bit j = site j, site 0 least significant).

Definitions used throughout (see docs/investigations/distinct_and_pruning.md):

* sign s_x = (-1)^(k - popcount x); a table is *unidentifiable* when a +1 cell and a -1 cell
  are both empty (the engine's rule, src/core/scan_cpu.cpp:122).
* *prefix table*: the 2^(k-1) table of the first k-1 sites of a candidate (the engine's
  prefix, src/core/scan_cpu.cpp:192-305), i.e. the margin of the full table over the last site.
* *prefix-empty*: the prefix table has an empty cell. Every extension of such a prefix is
  unidentifiable (the two cells (y,0), (y,1) above an empty prefix cell y have opposite signs
  and are both empty), so it can be skipped without changing any count.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from scipy.special import gammaln

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "python"))
MAIN_CACHE = "/home/oliver/code/HGSSE/validation/cache"   # read-only caches of the main checkout

import hgsse  # noqa: E402


def signs(k):
    x = np.arange(1 << k)
    pc = np.array([bin(i).count("1") for i in x])
    return np.where(((k - pc) & 1) == 0, 1, -1)


def unidentifiable(cells, k):
    s = signs(k)
    z = cells == 0
    return z[:, s == 1].any(axis=1) & z[:, s == -1].any(axis=1)


def margin_drop_site(cells, k, j):
    """Margin of (N, 2^k) tables over site j -> (N, 2^(k-1)) (remaining sites keep order)."""
    x = np.arange(1 << k)
    lo = x[(x >> j) & 1 == 0]
    m = cells[:, lo] + cells[:, lo | (1 << j)]
    return m


def prefix_empty(cells, k):
    return (margin_drop_site(cells, k, k - 1) == 0).any(axis=1)


def any_margin_empty(cells, k):
    out = np.zeros(cells.shape[0], bool)
    for j in range(k):
        out |= (margin_drop_site(cells, k, j) == 0).any(axis=1)
    return out


def cell_tables(words, cols, M, chunk=20000, rows_mask=None):
    """Exact (N, 2^k) int64 cell tables for candidate columns ``cols`` (N, k)."""
    N, k = cols.shape
    out = np.empty((N, 1 << k), np.int64)
    mask = None
    if rows_mask is not None:
        mask = np.packbits(np.asarray(rows_mask, np.uint8), bitorder="little")
        nb = words.shape[1] * 8
        mask = np.pad(mask, (0, nb - mask.shape[0])).view(np.uint64)
    for s in range(0, N, chunk):
        c = cols[s:s + chunk]
        g = [words[c[:, j]] for j in range(k)]          # each (n, nw)
        if mask is not None:
            g = [a & mask for a in g]
        n = np.empty((c.shape[0], 1 << k), np.int64)
        n[:, 0] = M if mask is None else int(np.bitwise_count(mask).sum())
        acc = {0: None}
        for T in range(1, 1 << k):
            j = T.bit_length() - 1
            rest = T & ~(1 << j)
            a = g[j] if rest == 0 else (acc[rest] & g[j])
            acc[T] = a
            n[:, T] = np.bitwise_count(a).sum(axis=1)
        # superset Moebius inversion n_T -> c_x
        for j in range(k):
            bit = 1 << j
            for T in range(1 << k):
                if not (T & bit):
                    n[:, T] -= n[:, T | bit]
        out[s:s + chunk] = n
    return out


def valid_candidates(ds, topo):
    """(cols (N,k), loci (N,k)) of every evaluated candidate (all columns valid)."""
    ranks, loci, cols = topo.enumerate(ds.L, ds.c)
    ok = ds.col_valid[cols].all(axis=1)
    return cols[ok].astype(np.int64), loci[ok].astype(np.int64)


# ------------------------------------------------------------------------------------------
# Column classes (identical or complementary columns) and distinct partitions
# ------------------------------------------------------------------------------------------
def column_classes(ds):
    """Class id per column: valid columns with identical bit vectors, or bitwise complements
    over the M samples, share an id. Invalid columns get -1."""
    W = ds.words
    M = ds.M
    nb = W.shape[1] * 64
    full = np.zeros(W.shape[1] * 64, np.uint8)
    full[:M] = 1
    fullw = np.packbits(full, bitorder="little").view(np.uint64)
    ids = np.full(W.shape[0], -1, np.int64)
    seen = {}
    for col in np.flatnonzero(ds.col_valid):
        a = W[col]
        b = (~a) & fullw
        ka, kb = a.tobytes(), b.tobytes()
        key = min(ka, kb)
        if key not in seen:
            seen[key] = len(seen)
        ids[col] = seen[key]
    return ids, len(seen), int(ds.col_valid.sum())


def distinct_partitions(cls_ids, cols, keep):
    """Number of distinct labelled row partitions (up to site order and channel complement)
    among the candidates ``keep``: the sorted multiset of column-class ids."""
    c = np.sort(cls_ids[cols[keep]], axis=1)
    if c.shape[0] == 0:
        return 0
    return int(np.unique(c, axis=0).shape[0])


def _hyperoctahedral(k):
    """All (perm, flipmask) cell-index maps x -> x' for site permutations and complements."""
    import itertools
    x = np.arange(1 << k)
    maps = []
    for perm in itertools.permutations(range(k)):
        for flip in range(1 << k):
            y = x ^ flip
            z = np.zeros_like(x)
            for j in range(k):
                z |= ((y >> j) & 1) << perm[j]
            maps.append(z)
    return np.array(maps)


def distinct_count_tables(cells, k, canonical=True):
    """Number of distinct count tables; with ``canonical`` up to site permutation and site
    complement (which leave G2 and the exact p unchanged; the k-way sign may flip)."""
    if cells.shape[0] == 0:
        return 0
    u = np.unique(cells, axis=0)
    if not canonical:
        return int(u.shape[0])
    maps = _hyperoctahedral(k)
    best = None
    for mp in maps:
        t = np.empty_like(u)
        t[:, mp] = u
        if best is None:
            best = t
        else:
            # lexicographic min per row
            diff = t != best
            first = np.argmax(diff, axis=1)
            rows = np.arange(t.shape[0])
            better = diff.any(axis=1) & (t[rows, first] < best[rows, first])
            best[better] = t[better]
    return int(np.unique(best, axis=0).shape[0])


# ------------------------------------------------------------------------------------------
# Exact p_min (two-sided, engine rule) and the prefix lower bound
# ------------------------------------------------------------------------------------------
def log10_pmin_exact(cell, k, tol=1e-7):
    """log10 of the smallest attainable two-sided exact conditional p of one table (the
    least probable support endpoint, plus the other endpoint if it ties), or 0 when
    unidentifiable / one-point support."""
    s = signs(k)
    c = np.asarray(cell, float)
    hi = c[s == 1].min()
    lo = -c[s == -1].min()
    if hi - lo < 1:
        return 0.0
    u = np.arange(lo, hi + 1)
    f = -gammaln(c[None, :] - u[:, None] * s[None, :] + 1).sum(axis=1)
    fmax = f.max()
    lz = fmax + math.log(np.exp(f - fmax).sum())
    fe = min(f[0], f[-1])
    p = math.exp(fe - lz)
    if abs(f[0] - f[-1]) <= math.log1p(tol):
        p = math.exp(f[0] - lz) + math.exp(f[-1] - lz)
    return math.log10(min(1.0, p))


def prefix_pmin_bound(cells, k):
    """Lower bound on log10 p_min of EVERY extension of each candidate's prefix, computed from
    the prefix table c' only:  log10 p_min >= -log10(m0 + 1) - m0 * sum_y log10 c'_y,
    m0 = min_y c'_y (support width W <= m0). -inf-free: prefix-empty rows get +inf (p_min = 1,
    never testable)."""
    p = margin_drop_site(cells, k, k - 1).astype(float)
    m0 = p.min(axis=1)
    with np.errstate(divide="ignore"):
        b = -np.log10(m0 + 1) - m0 * np.log10(np.maximum(p, 1)).sum(axis=1)
    b[m0 == 0] = np.inf
    return b


def tarone_j(log10_pmin, alpha):
    """Tarone fixed point j* = min{j >= 1 : #{p_min <= alpha/j} <= j} (exact, unbinned)."""
    v = np.sort(np.asarray(log10_pmin))
    n = v.shape[0]
    la = math.log10(alpha)
    def cnt(j):
        return int(np.searchsorted(v, la - math.log10(j) + 1e-12, side="right"))

    lo, hi = 1, max(1, n)          # the predicate cnt(j) <= j is monotone in j
    while lo < hi:
        mid = (lo + hi) // 2
        if cnt(mid) <= mid:
            hi = mid
        else:
            lo = mid + 1
    return lo, cnt(lo)
