"""``hgsse.scan``: exhaustive k-way interaction scan (spec §6).

:func:`scan` is the main entry point: it scans a :class:`hgsse.Dataset` and returns a
:class:`ScanResult` with annotated hits (:class:`hgsse.hits.Hits`). :func:`scan_bits` is
the lower-level form on a packed bit matrix (raw hits, no annotation).

The CPU engine (``device="cpu"``) has two interchangeable code paths: ``path="fast"``
(prefix-AND reuse, vectorised popcounts; default) and ``path="simple"`` (decode every rank
and count every candidate from scratch; kept for cross-checking). Both return identical
results for any thread count. The GPU engine (``device="cuda"``, :mod:`hgsse.scan_cuda`)
returns the same hits and counters.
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
    local_null : hgsse.calibrate.LocalNull | None        (scan(..., local_null=...))
    permutation_null : hgsse.calibrate.PermutationNull | None  (scan(..., null=...))
    lambda_gc : float | None    (property) median(g2)/0.4549 from the histogram (g2 only)
    dataset : hgsse.Dataset | None  the scanned dataset (set by :func:`scan`; used by
                                :meth:`twins`)

    :func:`scan` returns annotated hits (:class:`hgsse.hits.Hits`); ``to_arrow``,
    ``to_parquet`` and ``to_pandas`` delegate to them.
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
    local_null: object = None
    permutation_null: object = None
    dataset: object = field(default=None, repr=False, compare=False)

    @property
    def n_candidates(self) -> int:
        return self.n_evaluated + self.n_skipped_invalid

    @property
    def lambda_gc(self) -> float | None:
        """Genomic-control inflation ``median(g2) / 0.4549`` estimated from the signed-z
        histogram (interpolated inside the bin) over the *identifiable* candidates
        (``extra["n_unidentifiable"]`` tables with g2 = 0 by convention are removed from
        the z = 0 bin first); None without a g2 histogram."""
        if self.metric != "g2" or self.histogram is None or self.n_evaluated == 0:
            return None
        from .calibrate import lambda_from_histogram, remove_unidentifiable
        h = remove_unidentifiable(self.histogram, self.extra.get("n_unidentifiable", 0))
        return float(lambda_from_histogram(h))

    def twins(self, n_twins: int = 8, *, ds=None, **kwargs):
        """Matched local background for the hits ("k-twins", target-side): see
        :meth:`hgsse.hits.Hits.twins` and :func:`hgsse.calibrate.twin_background`. Adds the
        twin columns to annotated hits (and so to the Arrow / Parquet export) and returns
        the :class:`hgsse.calibrate.TwinResult`. The hits were selected by their score, so
        the aggregate p-values are withheld (with a ``TwinSelectionWarning``); use the
        pooled-twin lambda (``log10_p_twin``) for calibration. ``ds`` defaults to the
        dataset the scan ran on."""
        ds = self.dataset if ds is None else ds
        if ds is None:
            raise ValueError("twins() needs the dataset: pass ds=")
        if kwargs.get("blocks") is None:
            kwargs["blocks"] = self.topology.block_sizes
        if hasattr(self.hits, "twins"):
            kwargs.setdefault("stacklevel", 4)
            return self.hits.twins(ds, n_twins, **kwargs)
        from .calibrate import twin_background
        kwargs.setdefault("selected", True)
        kwargs.setdefault("stacklevel", 3)
        return twin_background(ds, self.hits, n_twins, **kwargs)

    def to_arrow(self):
        return self._annotated().to_arrow()

    def to_parquet(self, path, **kwargs) -> None:
        self._annotated().to_parquet(path, **kwargs)

    def to_pandas(self):
        return self._annotated().to_pandas()

    def _annotated(self):
        if not hasattr(self.hits, "to_arrow"):
            raise TypeError("export needs annotated hits: use hgsse.scan(ds, ...) or "
                            "hgsse.hits.annotate(result, ds)")
        return self.hits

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
              g2_bound_skip: bool = True, strata: dict | None = None,
              sample_strata=None, strata_score: str = "common") -> ScanResult:
    """Scan a packed ``hgsse._core.BitMatrix`` directly (columns ``locus * c + channel``).

    ``col_valid``: uint8 array of length ``n_cols`` (non-zero = valid) or None (all valid).
    ``strata``: opt-in stratified histogram, a dict with ``region_size``, ``col_maf_bin``
    (uint8, n_cols), ``n_maf_bins``, ``span_edges`` (see
    :meth:`hgsse.calibrate.StrataSpec.resolve`); the result is in
    ``extra["strat_histogram"]`` with shape (n_regions, n_maf_bins, n_span_bins, 482).
    ``sample_strata`` (M6): a built :class:`hgsse.strata.SampleStrata` (sample-side strata);
    ``bits`` is then ignored in favour of its stratum-sorted copy (which must have been
    built from these bits) and ``strata_score`` is ``"common"`` or ``"sum"``; the
    SampleStrata object is returned in ``extra["sample_strata"]``.
    See :func:`scan` for the other arguments.
    """
    import time

    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")
    if sample_strata is not None:
        _check_sample_strata(sample_strata, metric, device, strata_score)
    if device == "cuda":  # GPU engine; identical hits and counters
        from .scan_cuda import scan_bits_cuda
        return scan_bits_cuda(bits, c, col_valid, topology, metric=metric, top_k=top_k,
                              min_score=min_score, histogram=histogram, n_threads=n_threads,
                              strata=strata)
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
    ss_kw = {}
    if sample_strata is not None:  # M6: scan the stratum-sorted copy
        bits = sample_strata.native.bits
        ss_kw = dict(sample_strata=sample_strata.native, strata_score=strata_score)
    t0 = time.perf_counter()
    d = core().scan_cpu(bits, int(c), col_valid, topo.native, metric, top_k,
                        None if min_score is None else float(min_score), bool(histogram),
                        nt, path, bool(g2_bound_skip), **_strata_kwargs(strata), **ss_kw)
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
        extra={"n_bound_skipped": int(d["n_bound_skipped"]),
               "n_unidentifiable": int(d.get("n_unidentifiable", 0)),
               **({"strat_histogram": d["strat_histogram"],
                   "strat_unidentifiable": d["strat_unidentifiable"]}
                  if "strat_histogram" in d else {}),
               **({"sample_strata": sample_strata, "strata_score": strata_score}
                  if sample_strata is not None else {})},
    )


def _check_sample_strata(ss, metric: str, device: str, strata_score: str) -> None:
    """Validate the M6 sample-strata arguments (shared by scan / scan_bits)."""
    if metric != "g2":
        raise ValueError("sample strata need metric='g2' (the stratified statistic is the "
                         "log-linear k-way LRT)")
    if device == "cuda":
        raise NotImplementedError("sample strata are not implemented on device='cuda' yet; "
                                  "use device='cpu'")
    if strata_score not in ("common", "sum"):
        raise ValueError("strata_score must be 'common' or 'sum'")
    if ss is not None and getattr(ss, "native", None) is None:
        raise ValueError("sample_strata must be a built hgsse.strata.SampleStrata")


def _strata_kwargs(strata: dict | None) -> dict:
    if not strata:
        return {}
    return dict(strat_region_size=int(strata["region_size"]),
                strat_col_maf_bin=np.ascontiguousarray(strata["col_maf_bin"], dtype=np.uint8),
                strat_n_maf_bins=int(strata["n_maf_bins"]),
                strat_span_edges=[int(e) for e in strata.get("span_edges", ())])


#: Metric aliases accepted by :func:`scan` (blueprint names).
METRIC_ALIASES = {"interaction_info": "coinfo", "walsh_parity": "parity"}


def scan(ds, topology=None, *, metric: str | None = None, top_k: int = 100,
         min_score: float | None = None, histogram: bool | None = None, device: str = "cpu",
         n_threads: int | None = None, path: str = "fast", profile=None, local_null=None,
         null: str | None = None, n_permutations: int = 5,
         null_permutations: int | None = None, null_seed=0, segment_length: int | None = None,
         annotate: bool = True, exact_p: bool = True, strata=None,
         min_stratum_size: int | None = None, strata_score: str = "common",
         strata_tables: bool = False) -> ScanResult:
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
    n_threads : CPU threads (default: all); with ``device="cuda"`` the host threads that
        rescore GPU survivors
    path : "fast" (default) or "simple" (reference-style cross-check path); identical results
    profile : an :class:`hgsse.tuner.Profile` (e.g. ``portfolio["name"]``) or its dict /
        JSON form; supplies the topology, metric and histogram defaults
    local_null : True, a :class:`hgsse.calibrate.StrataSpec` or a dict of its fields:
        compute the stratified histogram in the scan and the local empirical null
        ("k-twins", site-side) per hit (g2 only; implies ``histogram=True``; on
        ``device="cuda"`` the stratum histograms are approximate like the global g2
        histogram, at most 31 span edges)
    null : None or ``"block_permute"`` (multi-block topologies only; see
        :func:`hgsse.calibrate.block_permute_null`) with ``n_permutations`` replicates
        (``null_permutations=R`` is an alias for ``null="block_permute", n_permutations=R``),
        ``null_seed`` and ``segment_length``
    annotate : return annotated :class:`hgsse.hits.Hits` (default); ``exact_p=False`` skips
        the exact conditional p-value
    strata : sample-side strata (M6, spec §15; opt-in, ``metric="g2"``, CPU only for now):
        one label per sample (any integer or string array of length M in the dataset's
        original sample order, or a :class:`hgsse.strata.SampleStrata`). Every candidate's
        k-way interaction is then tested conditional on stratum (lower-order terms free
        within each stratum). ``strata_score="common"`` (default) ranks by ``g2_common``
        (one shared k-way term, 1 df); ``"sum"`` ranks by ``-log10 p`` of
        ``g2_sum ~ χ²_{n_informative}`` (``min_score`` is then in -log10 p units). The
        histogram, ``lambda_gc``, ``local_null`` and ``null="block_permute"`` (permuting
        within strata) all use the stratified statistic; see :mod:`hgsse.strata` and
        :func:`hgsse.hits.annotate` for the output columns.
    min_stratum_size : strata with fewer samples contribute nothing (default 20)
    strata_tables : also annotate per-stratum tables, G² and deltas (off by default)

    ``metric`` also accepts the blueprint aliases ``"interaction_info"`` (= ``"coinfo"``)
    and ``"walsh_parity"`` (= ``"parity"``). ``histogram`` defaults to False, or to the
    profile's setting.
    """
    # The local name ``strata`` is used below for the site-side stratified histogram.
    sample_labels, strata = strata, None
    prof = None
    if profile is not None:
        from .tuner import Profile
        prof = Profile.coerce(profile)
        if prof.L and (prof.L, prof.c) != (ds.L, ds.c):
            import warnings
            warnings.warn(f"profile {prof.name!r} was tuned for L={prof.L}, c={prof.c}; this "
                          f"dataset has L={ds.L}, c={ds.c} (counts and power differ)",
                          stacklevel=2)
        if topology is None:
            topology = prof.topology()
        if metric is None:
            metric = prof.metric
        if histogram is None:
            histogram = prof.histogram
    if metric is None:
        metric = "g2"
    metric = METRIC_ALIASES.get(metric, metric)
    if topology is None:
        raise ValueError("topology is required")
    if null_permutations is not None:
        null, n_permutations = "block_permute", int(null_permutations)
    if null not in (None, "block_permute"):
        raise ValueError(f"unknown null {null!r}; expected None or 'block_permute'")
    if local_null is False:
        local_null = None
    strata = sspec = None
    if local_null is not None:
        if metric != "g2":
            raise ValueError("local_null needs metric='g2' (it rescales g2)")
        from .calibrate import StrataSpec
        sspec = StrataSpec.coerce(local_null)
        strata = sspec.resolve(ds)
        histogram = True
    sample_ss = None
    if sample_labels is not None:  # M6 sample-side strata
        from .strata import DEFAULT_MIN_STRATUM_SIZE, SampleStrata
        mss = DEFAULT_MIN_STRATUM_SIZE if min_stratum_size is None else int(min_stratum_size)
        _check_sample_strata(None, metric, device, strata_score)
        sample_ss = SampleStrata.from_labels(sample_labels, ds.bits, min_stratum_size=mss,
                                             n_threads=n_threads)
    elif min_stratum_size is not None or strata_score != "common":
        raise ValueError("min_stratum_size / strata_score need strata=...")
    topo = _as_topology(topology)
    if null is not None and topo.n_blocks < 2:
        raise ValueError("null='block_permute' is only accepted for multi-block (split) "
                         "topologies; see hgsse.calibrate.block_permute_null")
    res = scan_bits(ds.bits, ds.c, ds.col_valid, topo, metric=metric, top_k=top_k,
                    min_score=min_score, histogram=bool(histogram), device=device,
                    n_threads=n_threads, path=path, **({"strata": strata} if strata else {}),
                    **({"sample_strata": sample_ss, "strata_score": strata_score}
                       if sample_ss is not None else {}))
    res.dataset = ds
    if strata:
        from .calibrate import LocalNull
        res.local_null = LocalNull(res.extra["strat_histogram"], strata["region_size"],
                                   strata["maf_edges"], strata["span_edges"], sspec,
                                   strata["col_maf_bin"], res.extra["strat_unidentifiable"])
    if null is not None:
        from .calibrate import block_permute_null
        res.permutation_null = block_permute_null(
            ds, topo, metric=metric, n_permutations=n_permutations,
            segment_length=segment_length, top_k=top_k, min_score=min_score, seed=null_seed,
            n_threads=n_threads, path=path,
            **({"sample_strata": sample_ss, "strata_score": strata_score}
               if sample_ss is not None else {}))
    if annotate:
        from .hits import annotate as _annotate
        args = dict(metric=metric, top_k=int(top_k), min_score=min_score,
                    histogram=bool(histogram), device=device, path=path,
                    profile=None if prof is None else prof.name,
                    local_null=None if sspec is None else sspec.to_dict(),
                    null=null, n_permutations=int(n_permutations) if null else None)
        if sample_ss is not None:
            args.update(strata_score=strata_score,
                        min_stratum_size=int(sample_ss.min_stratum_size))
        res.hits = _annotate(res, ds, exact=exact_p, local_null=res.local_null,
                             permutation_null=res.permutation_null, n_threads=n_threads,
                             scan_args=args,
                             **({"strata_tables": True} if strata_tables else {}))
    return res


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
