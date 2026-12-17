"""User-facing topologies (spec §5): blocks of offset-pattern tables with outer gaps.

A thin wrapper over ``hgsse._core.Topology`` (pattern generation, canonical order, ranks
and exact counts all live in C++). Semantics, row order, validation and the row limit are
those of :mod:`hgsse.reference` (``window``, ``split``, ``dilated``, ``from_patterns``),
which the tests check exactly.

Examples
--------
>>> t = Topology.window(3, W=20)                      # one block, span i_3 - i_1 <= 20
>>> t = Topology.window(4, W=30, g_max=10)            # every adjacent gap <= 10
>>> t = Topology.split((2, 2), inner_w=15, gap_min=1000, gap_max=6000)
>>> t = Topology.dilated(3, W_local=5, stride=100, W_far=2000)
>>> t.count(L=10_000, c=1)                            # exact number of candidates
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ._native import core

__all__ = ["Topology", "window", "split", "dilated", "from_patterns", "DEFAULT_MAX_PATTERN_ROWS"]

DEFAULT_MAX_PATTERN_ROWS = 5_000_000


def _opt_int(v):
    return None if v is None else int(v)


class Topology:
    """Ordered list of 1..3 blocks; total order ``k`` in [2, 6].

    Build with the class methods :meth:`window`, :meth:`split`, :meth:`dilated` and
    :meth:`from_patterns` (also available as module-level functions).

    Attributes: ``k``, ``n_blocks``, ``block_sizes``, ``patterns`` (tuple of read-only int64
    arrays of shape ``(P_b, k_b - 1)``, rows in lexicographic order), ``gaps`` (tuple of
    ``(gap_min, gap_max | None)`` per block boundary).
    """

    __slots__ = ("_t", "_patterns", "_spec")

    def __init__(self, native, spec: tuple | None = None):
        if not isinstance(native, core().Topology):
            raise TypeError("use Topology.window / split / dilated / from_patterns")
        self._t = native
        pats = []
        for b in range(native.n_blocks):
            P = np.asarray(native.pattern_table(b), dtype=np.int64)
            P.setflags(write=False)
            pats.append(P)
        self._patterns = tuple(pats)
        self._spec = spec

    # -- builders -----------------------------------------------------------
    @classmethod
    def window(cls, k: int, W: int, g_max: int | None = None,
               max_rows: int = DEFAULT_MAX_PATTERN_ROWS) -> "Topology":
        """One block: all offset sets with last offset <= W (span ``i_k - i_1 <= W``) and
        every adjacent gap (anchor -> first offset included) <= g_max."""
        return cls(core().Topology.window(int(k), int(W), _opt_int(g_max), int(max_rows)),
                   ("window", dict(k=int(k), W=int(W), g_max=_opt_int(g_max))))

    @classmethod
    def split(cls, blocks: Sequence[int] = (2, 2), inner_w: int = 20,
              inner_g_max: int | None = None, gap_min: int = 1, gap_max: int | None = None,
              max_rows: int = DEFAULT_MAX_PATTERN_ROWS) -> "Topology":
        """Blocks of sizes ``blocks``, each a window(k_b, inner_w, inner_g_max), with the same
        outer gap constraint ``gap_min <= anchor_b - last_site_{b-1} <= gap_max`` between
        consecutive blocks (``gap_max=None``: unbounded)."""
        blocks = [int(b) for b in blocks]
        return cls(core().Topology.split(blocks, int(inner_w), _opt_int(inner_g_max),
                                         int(gap_min), _opt_int(gap_max), int(max_rows)),
                   ("split", dict(blocks=tuple(blocks), inner_w=int(inner_w),
                                  inner_g_max=_opt_int(inner_g_max), gap_min=int(gap_min),
                                  gap_max=_opt_int(gap_max))))

    @classmethod
    def dilated(cls, k: int, W_local: int, stride: int, W_far: int,
                max_rows: int = DEFAULT_MAX_PATTERN_ROWS) -> "Topology":
        """One block; offsets drawn from ``{1..W_local} ∪ {stride*m : stride*m <= W_far}``."""
        return cls(core().Topology.dilated(int(k), int(W_local), int(stride), int(W_far),
                                           int(max_rows)),
                   ("dilated", dict(k=int(k), W_local=int(W_local), stride=int(stride),
                                    W_far=int(W_far))))

    @classmethod
    def from_patterns(cls, patterns: Sequence, gaps: Sequence = (),
                      max_rows: int = DEFAULT_MAX_PATTERN_ROWS) -> "Topology":
        """Explicit pattern tables. Each element of ``patterns`` is a sequence of offset
        tuples (``k_b - 1`` offsets each; ``[()]`` for a 1-site block). Rows are
        deduplicated and sorted lexicographically. ``gaps``: ``(gap_min, gap_max | None)``
        per block boundary."""
        arrs = []
        for P in patterns:
            rows = [tuple(int(o) for o in r) for r in P]
            if not rows:
                raise ValueError("empty pattern table")
            width = len(rows[0])
            if any(len(r) != width for r in rows):
                raise ValueError("ragged pattern table")
            arrs.append(np.ascontiguousarray(
                np.array(rows, dtype=np.int64).reshape(len(rows), width)))
        gl = []
        for g in gaps:
            gmin, gmax = g
            gl.append((int(gmin), _opt_int(gmax)))
        return cls(core().Topology.from_patterns(arrs, gl, int(max_rows)), None)

    @classmethod
    def from_reference(cls, ref) -> "Topology":
        """Build from a :class:`hgsse.reference.Topology` (same tables and gaps)."""
        return cls.from_patterns([[tuple(r) for r in P.tolist()] for P in ref.patterns],
                                 list(ref.gaps))

    # -- properties -----------------------------------------------------------
    @property
    def native(self):
        """The underlying ``hgsse._core.Topology``."""
        return self._t

    @property
    def k(self) -> int:
        return int(self._t.k)

    @property
    def n_blocks(self) -> int:
        return int(self._t.n_blocks)

    @property
    def block_sizes(self) -> tuple[int, ...]:
        return tuple(int(b) for b in self._t.block_sizes)

    @property
    def patterns(self) -> tuple:
        return self._patterns

    @property
    def gaps(self) -> tuple:
        return tuple((int(a), None if b is None else int(b)) for a, b in self._t.gaps)

    # -- rank space -----------------------------------------------------------
    def radices(self, L: int, c: int = 1) -> list[int]:
        """Mixed-radix digit sizes ``[L, P_1, G_2, P_2, ..., c**k]``."""
        return [int(r) for r in self._t.radices(int(L), int(c))]

    def rank_space_size(self, L: int, c: int = 1) -> int:
        """Full rank-space size (holes included); OverflowError if >= 2**63."""
        return int(self._t.rank_space_size(int(L), int(c)))

    def count(self, L: int, c: int = 1) -> int:
        """Exact number of in-bounds candidates for ``L`` loci and ``c`` channels."""
        return int(self._t.count(int(L), int(c)))

    def decode(self, rank: int, L: int, c: int = 1):
        """rank -> ``(loci, columns)`` tuples, or None if the rank is a hole."""
        return self._t.decode(int(rank), int(L), int(c))

    def enumerate(self, L: int, c: int = 1, limit: int | None = None):
        """All in-bounds candidates in rank order: ``(ranks, loci, columns)`` arrays.
        Materialises everything; intended for small ``L`` (tests, inspection)."""
        return self._t.enumerate(int(L), int(c), -1 if limit is None else int(limit))

    def to_reference(self):
        """The equivalent :class:`hgsse.reference.Topology`."""
        from . import reference
        return reference.Topology(tuple(np.array(P) for P in self._patterns), self.gaps)

    def __repr__(self) -> str:
        if self._spec is not None:
            kind, kw = self._spec
            args = ", ".join(f"{k}={v!r}" for k, v in kw.items())
            return f"Topology.{kind}({args})"
        rows = ", ".join(str(P.shape[0]) for P in self._patterns)
        return (f"Topology(k={self.k}, blocks={self.block_sizes}, rows=({rows}), "
                f"gaps={self.gaps})")


def window(k: int, W: int, g_max: int | None = None,
           max_rows: int = DEFAULT_MAX_PATTERN_ROWS) -> Topology:
    return Topology.window(k, W, g_max, max_rows)


def split(blocks: Sequence[int] = (2, 2), inner_w: int = 20, inner_g_max: int | None = None,
          gap_min: int = 1, gap_max: int | None = None,
          max_rows: int = DEFAULT_MAX_PATTERN_ROWS) -> Topology:
    return Topology.split(blocks, inner_w, inner_g_max, gap_min, gap_max, max_rows)


def dilated(k: int, W_local: int, stride: int, W_far: int,
            max_rows: int = DEFAULT_MAX_PATTERN_ROWS) -> Topology:
    return Topology.dilated(k, W_local, stride, W_far, max_rows)


def from_patterns(patterns: Sequence, gaps: Sequence = (),
                  max_rows: int = DEFAULT_MAX_PATTERN_ROWS) -> Topology:
    return Topology.from_patterns(patterns, gaps, max_rows)


for _f, _m in ((window, Topology.window), (split, Topology.split),
               (dilated, Topology.dilated), (from_patterns, Topology.from_patterns)):
    _f.__doc__ = _m.__doc__
del _f, _m
