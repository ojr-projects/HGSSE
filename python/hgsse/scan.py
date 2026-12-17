"""``hgsse.scan``: exhaustive k-way interaction scan (spec §6).

M1 provides the CPU engine (``device="cpu"``) with two interchangeable code paths:
``path="fast"`` (prefix-AND reuse, vectorised popcounts; default) and ``path="simple"``
(decode every rank and count every candidate from scratch; kept for cross-checking).
Both return identical results for any thread count.

Later milestones extend :func:`scan` (``device="cuda"``, ``profile=``, ``null=``, annotated
``Hits``, Parquet export) without changing the arguments defined here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._native import core
from .topology import Topology

__all__ = ["scan", "scan_bits", "ScanResult", "HitArrays", "METRICS", "HIST_EDGES"]

METRICS = ("g2", "coinfo", "parity")
#: Inner histogram bin edges (480 bins of width 0.05 over [-12, 12]); bin 0 is underflow
#: (v < -12) and bin 481 overflow (v >= 12), so ``histogram[1:-1]`` pairs with these edges.
HIST_EDGES = -12.0 + 0.05 * np.arange(481)


@dataclass
class HitArrays:
    """Top-K hits as parallel arrays, sorted by (score desc, rank asc).

    rank (n,) int64 · loci (n, k) int64 · columns (n, k) int64 · score (n,) float64
    """

    rank: np.ndarray
    loci: np.ndarray
    columns: np.ndarray
    score: np.ndarray

    def __len__(self) -> int:
        return int(self.rank.shape[0])

    def to_list(self) -> list[tuple]:
        """``[(rank, loci tuple, columns tuple, score), ...]`` (same layout as
        :class:`hgsse.reference.Hit`)."""
        return [(int(r), tuple(int(x) for x in l), tuple(int(x) for x in c), float(s))
                for r, l, c, s in zip(self.rank, self.loci, self.columns, self.score)]


@dataclass
class ScanResult:
    """Result of :func:`scan`.

    hits : HitArrays            top-K hits
    n_evaluated : int           valid in-bounds candidates scored (Bonferroni count)
    n_skipped_invalid : int     in-bounds candidates touching an invalid column
    histogram : ndarray | None  482-bin int64 histogram (signed z for g2, else the score)
    metric, k, topology, device, path, n_threads
    seconds : float             engine wall time; ``wall_seconds`` includes the Python call
    """

    hits: HitArrays
    n_evaluated: int
    n_skipped_invalid: int
    histogram: np.ndarray | None
    metric: str
    k: int
    topology: Topology
    device: str
    path: str
    n_threads: int
    seconds: float
    wall_seconds: float
    extra: dict = field(default_factory=dict)

    @property
    def n_candidates(self) -> int:
        return self.n_evaluated + self.n_skipped_invalid

    def __repr__(self) -> str:
        return (f"ScanResult(metric={self.metric!r}, k={self.k}, hits={len(self.hits)}, "
                f"n_evaluated={self.n_evaluated}, n_skipped_invalid={self.n_skipped_invalid}, "
                f"device={self.device!r}, path={self.path!r}, n_threads={self.n_threads}, "
                f"seconds={self.seconds:.4g})")


def _as_topology(topology) -> Topology:
    if isinstance(topology, Topology):
        return topology
    # A hgsse.reference.Topology (duck-typed: patterns + gaps).
    if hasattr(topology, "patterns") and hasattr(topology, "gaps"):
        return Topology.from_reference(topology)
    raise TypeError(f"topology must be an hgsse.Topology, got {type(topology).__name__}")


def scan_bits(bits, c: int, col_valid, topology, *, metric: str = "g2", top_k: int = 100,
              min_score: float | None = None, histogram: bool = False, device: str = "cpu",
              n_threads: int | None = None, path: str = "fast",
              g2_bound_skip: bool = True) -> ScanResult:
    """Scan a packed ``hgsse._core.BitMatrix`` directly (columns ``locus * c + channel``).

    ``col_valid``: uint8 array of length ``n_cols`` (non-zero = valid) or None (all valid).
    See :func:`scan` for the other arguments.
    """
    import time

    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")
    if device == "cuda":  # GPU engine (M2/M3); identical hits and counters
        from .scan_cuda import scan_bits_cuda
        return scan_bits_cuda(bits, c, col_valid, topology, metric=metric, top_k=top_k,
                              min_score=min_score, histogram=histogram, n_threads=n_threads)
    if device != "cpu":
        raise ValueError(f"unknown device {device!r}")
    if path not in ("fast", "simple"):
        raise ValueError("path must be 'fast' or 'simple'")
    top_k = int(top_k)
    if top_k < 0:
        raise ValueError("top_k must be >= 0")
    topo = _as_topology(topology)
    if col_valid is not None:
        col_valid = np.ascontiguousarray(np.asarray(col_valid) != 0, dtype=np.uint8)
    nt = 0 if n_threads is None else int(n_threads)
    if nt < 0:
        raise ValueError("n_threads must be positive")
    t0 = time.perf_counter()
    d = core().scan_cpu(bits, int(c), col_valid, topo.native, metric, top_k,
                        None if min_score is None else float(min_score), bool(histogram),
                        nt, path, bool(g2_bound_skip))
    wall = time.perf_counter() - t0
    hits = HitArrays(d["rank"], d["loci"], d["columns"], d["score"])
    return ScanResult(
        hits=hits,
        n_evaluated=int(d["n_evaluated"]),
        n_skipped_invalid=int(d["n_skipped_invalid"]),
        histogram=d["histogram"],
        metric=metric,
        k=int(d["k"]),
        topology=topo,
        device=str(d["device"]),
        path=str(d["path"]),
        n_threads=int(d["n_threads"]),
        seconds=float(d["seconds"]),
        wall_seconds=wall,
        extra={"n_bound_skipped": int(d["n_bound_skipped"])},
    )


def scan(ds, topology=None, *, metric: str = "g2", top_k: int = 100,
         min_score: float | None = None, histogram: bool = False, device: str = "cpu",
         n_threads: int | None = None, path: str = "fast") -> ScanResult:
    """Exhaustive scan of every candidate of ``topology`` on dataset ``ds``.

    Parameters
    ----------
    ds : hgsse.Dataset
    topology : hgsse.Topology (an ``hgsse.reference.Topology`` is also accepted)
    metric : "g2" (log-linear k-way interaction LRT, two-sided; primary), "coinfo"
        (|co-information| in bits; descriptive, confounded by LD) or "parity"
        (|Walsh coefficient|; fast screen, confounded by marginal bias)
    top_k : number of hits kept: the top_k highest scores (>= min_score if given), ties
        broken by ascending candidate rank
    histogram : also return the 482-bin histogram over all evaluated candidates
        (signed z = sign(delta) sqrt(g2) for g2, the score otherwise)
    device : "cpu" or "cuda" (GPU; same hits and counters, see :mod:`hgsse.scan_cuda`)
    n_threads : OpenMP threads (default: all)
    path : "fast" (default) or "simple" (reference-style cross-check path); identical results
    """
    if topology is None:
        raise ValueError("topology is required")
    return scan_bits(ds.bits, ds.c, ds.col_valid, topology, metric=metric, top_k=top_k,
                     min_score=min_score, histogram=histogram, device=device,
                     n_threads=n_threads, path=path)


# ``hgsse.scan`` is both this submodule and the function above. The package's lazy
# ``__getattr__`` binds the function, but ``import hgsse.scan`` makes the attribute the
# module; making the module callable keeps ``hgsse.scan(ds, ...)`` working either way.
def _make_module_callable():
    import sys
    import types

    class _CallableModule(types.ModuleType):
        def __call__(self, *args, **kwargs):
            return scan(*args, **kwargs)

    sys.modules[__name__].__class__ = _CallableModule


_make_module_callable()
