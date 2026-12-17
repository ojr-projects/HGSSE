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

__all__ = ["scan", "scan_bits", "ScanResult", "HitArrays", "METRICS", "HIST_EDGES",
           "min_score_for_bonferroni"]

METRICS = ("g2", "coinfo", "parity")
#: Inner histogram bin edges, ascending (581 edges): the negative tail (-65536, -57344, ...,
#: -16, -14), the 480 linear bins of width 0.05 over [-12, 12], and the positive tail
#: (14, 16, 20, 24, 28, 32, 40, ..., 65536). Bin 0 is underflow (v <= -65536) and bin 581
#: overflow (v >= 65536), so ``histogram[1:-1]`` pairs with these edges (the negative tail
#: bins are closed on the right: -e_{j+1} < v <= -e_j). See :func:`hgsse.reference.hist_bin`.
HIST_EDGES = np.concatenate([
    -np.array([float(n * 2 ** p) for p in range(2, 14) for n in range(4, 8)] + [65536.0])[::-1],
    [-14.0], -12.0 + 0.05 * np.arange(481), [14.0],
    np.array([float(n * 2 ** p) for p in range(2, 14) for n in range(4, 8)] + [65536.0])])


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
    n_unidentifiable : int      (property) evaluated g2 candidates whose table is
                                unidentifiable (with sample strata: no informative
                                stratum); counted in every g2 scan, 0 for other metrics
    n_testable : int            (property) ``n_evaluated - n_unidentifiable``: candidates
                                that can reject (Bonferroni count of the exact p-value)
    truncated : bool | None     more candidates qualified (score >= min_score, if set) than
                                ``top_k`` hits were kept; exact on both devices
    histogram : ndarray | None  582-bin int64 histogram (signed z for g2, else the score)
    metric, k, topology, device, path, n_threads
    seconds : float             engine wall time; ``wall_seconds`` includes the Python call
    local_null : hgsse.calibrate.LocalNull | None        (scan(..., local_null=...))
    permutation_null : hgsse.calibrate.PermutationNull | None  (scan(..., null=...))
    lambda_gc : float | None    (property) median(g2)/0.4549 from the histogram (g2 only)
    lambda_q95 : float | None   (property) Q95(g2)/3.841 from the histogram (g2 only)
    lambda_gc_censored, lambda_q95_censored : bool | None  (properties) the lambda is only a
                                lower bound (its quantile is in the |z| >= 65536 bin)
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
    truncated: bool | None = None

    @property
    def n_candidates(self) -> int:
        return self.n_evaluated + self.n_skipped_invalid

    @property
    def n_unidentifiable(self) -> int:
        """Evaluated candidates that are not tests: g2 tables with a zero cell of each sign
        class (g2 = 0 by convention), or with sample strata candidates with no informative
        stratum. Counted in every g2 scan on both devices (0 for coinfo / parity)."""
        return int(self.extra.get("n_unidentifiable", 0))

    @property
    def n_testable(self) -> int:
        """``n_evaluated - n_unidentifiable``: an unidentifiable table has a one-point
        conditional support, so it cannot reject; Bonferroni over this count is valid for
        the exact conditional p-value (``log10_p_exact_testable_bonf``)."""
        return self.n_evaluated - self.n_unidentifiable

    def _hist_lambda(self, quantile: float):
        if self.metric != "g2" or self.histogram is None or self.n_evaluated == 0:
            return None, None
        from .calibrate import lambda_from_histogram, remove_unidentifiable
        h = remove_unidentifiable(self.histogram, self.n_unidentifiable)
        lam, cens = lambda_from_histogram(h, quantile, return_censored=True)
        return float(lam), bool(cens)

    @property
    def lambda_gc(self) -> float | None:
        """Genomic-control inflation ``median(g2) / 0.4549`` estimated from the signed-z
        histogram (interpolated inside the bin) over the *identifiable* candidates
        (``n_unidentifiable`` tables with g2 = 0 by convention are removed from the z = 0
        bin first); None without a g2 histogram. A lower bound if
        :attr:`lambda_gc_censored`."""
        return self._hist_lambda(0.5)[0]

    @property
    def lambda_gc_censored(self) -> bool | None:
        """True if the median lies in the histogram's overflow bin (``|z| >= 65536``):
        :attr:`lambda_gc` is then only a lower bound. None without a g2 histogram."""
        return self._hist_lambda(0.5)[1]

    @property
    def lambda_q95(self) -> float | None:
        """Tail inflation ``Q95(g2) / 3.841`` from the histogram, identifiable candidates
        only (as :attr:`lambda_gc`); the quantile the local null uses by default. Sparse
        tables inflate the median more than the tail, so on a calibrated null this stays
        near 1 where ``lambda_gc`` can read 1.3–2.7. None without a g2 histogram."""
        return self._hist_lambda(0.95)[0]

    @property
    def lambda_q95_censored(self) -> bool | None:
        """As :attr:`lambda_gc_censored`, for :attr:`lambda_q95`."""
        return self._hist_lambda(0.95)[1]

    def twins(self, n_twins: int = 8, *, ds=None, **kwargs):
        """Matched local background for the hits ("k-twins", target-side): see
        :meth:`hgsse.hits.Hits.twins` and :func:`hgsse.calibrate.twin_background`. Adds the
        twin columns to annotated hits (and so to the Arrow / Parquet export) and returns
        the :class:`hgsse.calibrate.TwinResult`. The hits were selected by their score, so
        the aggregate p-values are withheld (with a ``TwinSelectionWarning``); use the
        pooled-twin lambda (``log10_p_twin``) for calibration. ``ds`` defaults to the
        dataset the scan ran on. With sample strata the twins are scored with the scan's
        stratified statistic (``strata=False`` for unstratified twins)."""
        ds = self.dataset if ds is None else ds
        if ds is None:
            raise ValueError("twins() needs the dataset: pass ds=")
        if kwargs.get("blocks") is None:
            kwargs["blocks"] = self.topology.block_sizes
        if hasattr(self.hits, "twins"):
            kwargs.setdefault("stacklevel", 4)
            return self.hits.twins(ds, n_twins, **kwargs)
        from .calibrate import twin_background
        if "strata" not in kwargs and self.extra.get("sample_strata") is not None:
            kwargs["strata"] = self.extra["sample_strata"]           # M6b: scan's strata
            kwargs.setdefault("strata_score", self.extra.get("strata_score", "common"))
        elif kwargs.get("strata") is False:
            kwargs["strata"] = None
        kwargs.setdefault("selected", True)
        kwargs.setdefault("stacklevel", 3)
        return twin_background(ds, self.hits, n_twins, **kwargs)

    def rescore(self, fn, *, ds=None, **kwargs) -> dict:
        """Two-stage hook: rescore the annotated hits with ``fn`` (see
        :func:`hgsse.rescore.rescore`); ``ds`` defaults to the scanned dataset."""
        from .rescore import rescore as _rescore
        ds = self.dataset if ds is None else ds
        if ds is None:
            raise ValueError("rescore() needs the dataset: pass ds=")
        return _rescore(self._annotated(), ds, fn, **kwargs)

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
              sample_strata=None, strata_score: str = "common", presence=None,
              min_complete: int | None = None) -> ScanResult:
    """Scan a packed ``hgsse._core.BitMatrix`` directly (columns ``locus * c + channel``).

    ``col_valid``: uint8 array of length ``n_cols`` (non-zero = valid) or None (all valid).
    ``strata``: opt-in stratified histogram, a dict with ``region_size``, ``col_maf_bin``
    (uint8, n_cols), ``n_maf_bins``, ``span_edges`` (see
    :meth:`hgsse.calibrate.StrataSpec.resolve`); the result is in
    ``extra["strat_histogram"]`` with shape (n_regions, n_maf_bins, n_span_bins, 582).
    ``sample_strata`` (M6): a built :class:`hgsse.strata.SampleStrata` (sample-side strata);
    ``bits`` is then ignored in favour of its stratum-sorted copy (which must have been
    built from these bits) and ``strata_score`` is ``"common"`` or ``"sum"``; the
    SampleStrata object is returned in ``extra["sample_strata"]``.
    ``presence`` (M7.3): a ``_core.BitMatrix`` with one column per locus (complete-case
    counting, see :mod:`hgsse.complete_case`; CPU and g2 only), with ``min_complete`` the
    unstratified complete-count floor (default 1); with ``sample_strata`` its stratum-sorted
    copy is built and kept on the SampleStrata object.
    See :func:`scan` for the other arguments.
    """
    import time

    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")
    if presence is not None:  # M7.3 complete-case counting (CPU only)
        from .complete_case import check_scan
        min_complete = check_scan(metric=metric, device=device, min_complete=min_complete)
    elif min_complete is not None:
        raise ValueError("min_complete needs complete-case data (presence=...)")
    if sample_strata is not None:
        _check_sample_strata(sample_strata, metric, device, strata_score)
    top_k = int(top_k)
    if top_k < 0:
        raise ValueError("top_k must be >= 0")
    # ``truncated``: the engine keeps one hit more than asked; if it fills that slot, more
    # candidates qualified than were kept. The extra hit is the (top_k + 1)-th of the exact
    # top-K order, so dropping it leaves exactly the top_k hits (identical on both devices).
    k_engine = top_k + 1 if top_k < _TOPK_TRUNCATION_LIMIT else top_k
    if device == "cuda":  # GPU engine; identical hits and counters
        from .scan_cuda import scan_bits_cuda
        return _drop_extra_hit(
            scan_bits_cuda(bits, c, col_valid, topology, metric=metric, top_k=k_engine,
                           min_score=min_score, histogram=histogram, n_threads=n_threads,
                           strata=strata, sample_strata=sample_strata,
                           strata_score=strata_score), top_k)
    if device != "cpu":
        raise ValueError(f"unknown device {device!r}")
    if path not in ("fast", "simple"):
        raise ValueError("path must be 'fast' or 'simple'")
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
    if presence is not None:  # M7.3
        if sample_strata is not None:
            from .complete_case import stratify_presence
            presence = stratify_presence(sample_strata, presence, n_threads).bits
        ss_kw.update(presence=presence, min_complete=int(min_complete))
    t0 = time.perf_counter()
    d = core().scan_cpu(bits, int(c), col_valid, topo.native, metric, k_engine,
                        None if min_score is None else float(min_score), bool(histogram),
                        nt, path, bool(g2_bound_skip), **_strata_kwargs(strata), **ss_kw)
    wall = time.perf_counter() - t0
    hits = HitArrays(d["rank"], d["loci"], d["columns"], d["score"])
    return _drop_extra_hit(ScanResult(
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
                  if sample_strata is not None else {}),
               **({"complete_case": True, "min_complete": int(min_complete)}
                  if presence is not None else {})},
    ), top_k)


#: top_k at or above which no extra hit is requested (``truncated`` is then None).
_TOPK_TRUNCATION_LIMIT = 1 << 62


def _drop_extra_hit(res: ScanResult, top_k: int) -> ScanResult:
    """Set ``res.truncated`` from a scan run with ``top_k + 1`` and keep the first top_k."""
    if top_k >= _TOPK_TRUNCATION_LIMIT:
        res.truncated = None
        return res
    h = res.hits
    res.truncated = len(h) > top_k
    if res.truncated:
        res.hits = HitArrays(h.rank[:top_k].copy(), h.loci[:top_k].copy(),
                             h.columns[:top_k].copy(), h.score[:top_k].copy())
    return res


def min_score_for_bonferroni(max_log10_p_bonf: float, n_tests: int, *, metric: str = "g2",
                             strata_score: str | None = None) -> float:
    """Scan score threshold equivalent to ``log10 p_bonf <= max_log10_p_bonf`` with the
    asymptotic p-value and Bonferroni over ``n_tests``:

    * ``g2`` (and sample strata with ``strata_score="common"``): the score is χ²₁-distributed
      under the null, so ``min_score`` is the χ²₁ quantile at ``p = 10**(max_log10_p_bonf)
      / n_tests`` (computed in log space, valid far below 1e-308), lowered by a relative
      1e-12 so that boundary cases are kept;
    * sample strata with ``strata_score="sum"``: the score is already ``-log10 p``
      (χ²_{n_informative}), so ``min_score = log10(n_tests) - max_log10_p_bonf``;
    * ``coinfo`` / ``parity`` have no p-value: ValueError.
    """
    from scipy import special

    t = float(max_log10_p_bonf)
    if not (t <= 0.0):
        raise ValueError("max_log10_p_bonf must be <= 0 (a log10 p-value)")
    if metric != "g2":
        raise ValueError(f"max_log10_p_bonf needs a p-value; metric {metric!r} has none "
                         "(use min_score)")
    n = max(int(n_tests), 1)
    lp = t - np.log10(n)                     # per-test log10 p threshold
    if strata_score == "sum":
        return float(-lp) * (1.0 - 1e-12)
    if strata_score not in (None, "common"):
        raise ValueError("strata_score must be 'common' or 'sum'")
    # p = 2 Phi(-z): z = -ndtri(p / 2) = -ndtri_exp(ln p - ln 2)
    z = -float(special.ndtri_exp(lp * np.log(10.0) - np.log(2.0)))
    return max(z, 0.0) ** 2 * (1.0 - 1e-12)


def _check_sample_strata(ss, metric: str, device: str, strata_score: str) -> None:
    """Validate the M6 sample-strata arguments (shared by scan / scan_bits)."""
    if metric != "g2":
        raise ValueError("sample strata need metric='g2' (the stratified statistic is the "
                         "log-linear k-way LRT)")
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
         strata_tables: bool = False, max_log10_p_bonf: float | None = None,
         min_complete: int | None = None) -> ScanResult:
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
    histogram : also return the 582-bin histogram over all evaluated candidates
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
    strata : sample-side strata (M6, spec §15; opt-in, ``metric="g2"``; both devices, see
        :mod:`hgsse.scan_cuda` for the GPU's limits; ``null="block_permute"`` replicates
        always run on the CPU):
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
    max_log10_p_bonf : retention by significance instead of a score: keep the hits whose
        asymptotic Bonferroni ``log10 p`` is at most this value (e.g. ``0.0`` keeps every
        candidate with ``p_bonf <= 1``, ``log10(0.05)`` the family-wise 5 % set), still
        capped at ``top_k`` (check ``truncated``). Converted to ``min_score`` with
        :func:`min_score_for_bonferroni` over ``topology.count(L, c)``, an upper bound on
        ``n_evaluated`` (it includes candidates with invalid columns), so the cut is slightly
        strict compared with the ``log10_p_bonf`` column. g2 only (with sample strata:
        either score rule; unadjusted p-values, not the local-null ones). Exclusive with
        ``min_score``.
    min_complete : complete-case datasets only (``Dataset.from_numpy(...,
        missing="complete_case")``, M7.3): every candidate's table counts only the samples
        present at all k of its loci (``m_complete`` of them, reported per hit); a candidate
        is a test iff ``m_complete >= min_complete`` (default 1) and its table is
        identifiable, otherwise it scores 0 and counts in ``n_unidentifiable``. With
        ``strata=`` the per-stratum complete counts are compared with ``min_stratum_size``
        instead (``min_complete`` is then not accepted). CPU and metric g2 only
        (``device="cuda"`` raises NotImplementedError); ``null="block_permute"`` is not
        supported. See :mod:`hgsse.complete_case`.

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
    presence = None
    if getattr(ds, "presence", None) is not None:  # M7.3 complete-case dataset
        from .complete_case import check_scan
        if sample_ss is not None and min_complete is not None:
            raise ValueError("with strata=, complete counts are compared with "
                             "min_stratum_size; min_complete is for unstratified scans")
        min_complete = check_scan(metric=metric, device=device, min_complete=min_complete)
        if null is not None:
            raise ValueError("null='block_permute' is not supported with complete-case data "
                             "(missing='complete_case')")
        presence = ds.presence
    elif min_complete is not None:
        raise ValueError("min_complete needs a complete-case dataset "
                         "(Dataset.from_numpy(..., missing='complete_case'))")
    topo = _as_topology(topology)
    if max_log10_p_bonf is not None:
        if min_score is not None:
            raise ValueError("pass either min_score or max_log10_p_bonf, not both")
        min_score = min_score_for_bonferroni(
            max_log10_p_bonf, topo.count(ds.L, ds.c), metric=metric,
            strata_score=strata_score if sample_ss is not None else None)
    if null is not None and topo.n_blocks < 2:
        raise ValueError("null='block_permute' is only accepted for multi-block (split) "
                         "topologies; see hgsse.calibrate.block_permute_null")
    res = scan_bits(ds.bits, ds.c, ds.col_valid, topo, metric=metric, top_k=top_k,
                    min_score=min_score, histogram=bool(histogram), device=device,
                    n_threads=n_threads, path=path, **({"strata": strata} if strata else {}),
                    **({"sample_strata": sample_ss, "strata_score": strata_score}
                       if sample_ss is not None else {}),
                    **({"presence": presence, "min_complete": min_complete}
                       if presence is not None else {}))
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
                    **({"max_log10_p_bonf": float(max_log10_p_bonf)}
                       if max_log10_p_bonf is not None else {}),
                    local_null=None if sspec is None else sspec.to_dict(),
                    null=null, n_permutations=int(n_permutations) if null else None)
        if sample_ss is not None:
            args.update(strata_score=strata_score,
                        min_stratum_size=int(sample_ss.min_stratum_size))
        if presence is not None:
            args.update(complete_case=True, min_complete=int(min_complete))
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
