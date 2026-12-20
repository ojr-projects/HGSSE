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
           "min_score_for_bonferroni", "device_capabilities", "select_device",
           "gpu_expected_faster",
           "DeviceFallbackWarning", "DEVICES", "AUTO_GPU_MIN_CANDIDATES", "TARONE_MODES",
           "tarone_solve"]

#: Accepted values of ``tarone=`` (M12): ``"minimal"`` (default; ``n_testable`` only) or
#: ``"full"`` (also the full-Tarone count, CPU only; see docs/STATISTICS.md).
TARONE_MODES = ("minimal", "full")

METRICS = ("g2", "coinfo", "parity")
#: Accepted values of ``device=``; ``"auto"`` is the default of :func:`scan`,
#: :func:`scan_bits` and :func:`hgsse.tuner.auto_tune`.
DEVICES = ("auto", "cpu", "cuda")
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
    metric, k, topology, path, n_threads
    device : str                the device the scan ran on ("cpu" or "cuda")
    device_requested : str      the ``device=`` argument ("auto", "cpu" or "cuda")
    device_reason : str         why ``device`` was used ("requested", "cuda unavailable",
                                "complete_case is CPU-only", "scan too small for GPU (...)",
                                ...; see :func:`select_device`)
    seconds : float             engine wall time; ``wall_seconds`` includes the Python call
    local_null : hgsse.calibrate.LocalNull | None        (scan(..., local_null=...))
    permutation_null : hgsse.calibrate.PermutationNull | None  (scan(..., null=...))
    lambda_gc : float | None    (property) median(g2)/0.4549 from the histogram (g2 only)
    lambda_q95 : float | None   (property) Q95(g2)/3.841 from the histogram (g2 only)
    lambda_gc_censored, lambda_q95_censored : bool | None  (properties) the lambda is only a
                                lower bound (its quantile is in the |z| >= 65536 bin)
    n_testable_tarone : int | None  (property; ``tarone="full"`` only) the full-Tarone
                                denominator at ``tarone_alpha`` (``extra["tarone"]`` has the
                                p_min histogram; :meth:`tarone_count` for another alpha)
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
    device_requested: str | None = None
    device_reason: str | None = None
    wy: object = field(default=None, repr=False, compare=False)

    def wy_threshold(self, alpha: float = 0.05) -> float:
        """Westfall-Young log10 threshold at ``alpha`` (M19; ``scan(..., contrast=...,
        fwer="permutation")`` only): hits whose statistic (``log10_p_exact``, or ``log10_p``
        with ``exact_p=False``) is at most this value are exactly those with
        ``log10_p_wy <= log10(alpha)``. Re-solved from the stored permutation minima, no
        re-scan; see :class:`hgsse.permutation.WYResult`."""
        if self.wy is None:
            raise ValueError("wy_threshold needs a scan with contrast=... and "
                             "fwer='permutation'")
        return self.wy.threshold(alpha)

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

    @property
    def n_testable_tarone(self) -> int | None:
        """Full-Tarone denominator (M12, ``scan(..., tarone="full")``; None otherwise):
        ``j = min{j >= 1 : m(alpha / j) <= j}`` with ``m(d)`` an upper bound on the number of
        candidates whose smallest attainable exact p is ``<= d``, at ``alpha =
        extra["tarone"]["alpha"]``. Rejecting exact ``p <= alpha / j`` controls the
        family-wise error at ``alpha`` (column ``log10_p_exact_tarone_bonf``). Always
        ``<= n_testable`` (when ``n_testable >= 1``)."""
        t = self.extra.get("tarone")
        return None if t is None else int(t["n_testable_tarone"])

    def tarone_count(self, alpha: float) -> dict:
        """The full-Tarone solve at another ``alpha`` from this scan's p_min histogram:
        ``{"alpha", "n_testable_tarone" (j), "n_tarone_family" (candidates counted at
        alpha / j, <= j)}``. Valid for any alpha in (0, 1); for alpha below the scan's
        ``tarone_alpha`` it may be conservative (the scan's "certainly testable" shortcut
        used that alpha)."""
        t = self.extra.get("tarone")
        if t is None:
            raise ValueError("tarone_count needs a scan with tarone='full'")
        j, fam = tarone_solve(t["histogram"], alpha)
        return dict(alpha=float(alpha), n_testable_tarone=j, n_tarone_family=fam)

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
        if _is_contrast(self.extra.get("sample_strata")):
            raise NotImplementedError("twins() is not supported for contrast scans (M9)")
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


# ---------------------------------------------------------------------------
# Device selection (M7.9, spec §16.13)
# ---------------------------------------------------------------------------
class DeviceFallbackWarning(UserWarning):
    """``device="auto"`` would have used the GPU but the requested combination is CPU-only,
    so the scan runs on the CPU. Silence with
    ``warnings.simplefilter("ignore", hgsse.scan.DeviceFallbackWarning)``."""


#: ``device="auto"`` size rule (used when the tuner has no cached throughput for the mode):
#: the GPU is chosen when ``topology.count(L, c)`` is at least this many candidates.
#: Measured on an RTX 4070 vs 24 CPU threads (``bench/bench_auto_device.py``,
#: ``bench/RESULTS.md``): the crossover is set by the GPU's fixed cost per scan (about
#: 15 ms: upload, launch ramp-up, threshold settling) and lies at 2–5·10⁶ candidates for
#: top-K scans at k >= 3 (10⁷ at k = 2, where the CPU is fastest per candidate), about
#: 10⁶ for histogram scans (also ``local_null``), and lower with sample strata (the CPU
#: cost grows with the number of counted strata S). It is nearly independent of M over
#: M = 256–4096 because both engines scale with the words per column, so the rule is on
#: the candidate count alone. Near the crossover both devices take 10–30 ms, so a wrong
#: pick there costs milliseconds.
AUTO_GPU_MIN_CANDIDATES = {
    "topk": {2: 1.0e7, "k>=3": 4.0e6},
    "histogram": 1.5e6,
    "strata_topk_S4": 1.5e6,       # scaled by 4 / max(S_counted, 4)
    "strata_histogram": 2.0e5,
}
#: Fixed GPU cost per scan (seconds) added to the cached-throughput estimate.
AUTO_GPU_OVERHEAD_SECONDS = 0.015


def device_capabilities() -> dict:
    """The capability table behind ``device="auto"`` (spec §16.13): for each feature,
    whether each device runs it (``True``, ``False`` or ``"limited"``) and a note.

    ``device="auto"`` falls back to the CPU for rows marked ``False`` (and for ``"limited"``
    rows beyond the limit), with a :class:`DeviceFallbackWarning` when the GPU would
    otherwise have been used; an explicit ``device="cuda"`` raises for ``False`` rows as
    before. The table is derived from the checks in :func:`scan_bits` /
    :mod:`hgsse.scan_cuda` / :mod:`hgsse.complete_case` and tested row by row.
    """
    rows = {
        "metric=g2": (True, True, "identical hits and counters"),
        "metric=coinfo": (True, True, "identical hits, counters and histogram"),
        "metric=parity": (True, True, "identical hits, counters and histogram"),
        "histogram": (True, True, "g2: the GPU bins a float32 z, so a candidate within "
                      "~1e-4 of a bin edge can move one bin (lambdas agree to that "
                      "tolerance); coinfo / parity bins identical"),
        "local_null": (True, "limited",
                       "site-side stratified histogram; GPU: at most 31 span edges "
                       "(more: CPU), bins approximate as for the g2 histogram"),
        "sample_strata": (True, True, "top-K with any number of strata; hits and counters "
                          "identical"),
        "strata_score": (True, True, "'common' and 'sum' on both devices"),
        "contrast": (True, True, "M9 group contrast, top-K / min_score: the GPU screens with "
                     "the certified g2_sum bound and the host rescores exactly; hits and "
                     "counters identical"),
        "contrast+histogram": ("limited", False, "two groups only (z_contrast); CPU-only "
                               "(explicit device='cuda' raises NotImplementedError)"),
        "contrast+complete_case": (True, False, "as complete_case"),
        "sample_strata+histogram": (True, "limited", "GPU: at most 64 counted strata; "
                                    "auto runs larger ones on the CPU (an explicit "
                                    "device='cuda' falls back internally with a warning)"),
        "complete_case": (True, False, "missing='complete_case' counting is CPU-only "
                          "(explicit device='cuda' raises NotImplementedError)"),
        "null=block_permute": (True, False, "the permutation replicates always run on the "
                               "CPU; the observed scan follows the device"),
        "path='simple'": (True, False, "CPU cross-check path (the GPU ignores path)"),
        "g2_bound_skip=False": (True, False, "CPU option of scan_bits"),
        "tarone='full'": (True, False, "M12 full-Tarone count is CPU-only (explicit "
                          "device='cuda' raises NotImplementedError); not with contrast"),
    }
    return {name: dict(cpu=c, cuda=g, note=n) for name, (c, g, n) in rows.items()}


def _warn_user(msg: str, category, stacklevel: int) -> None:
    """Warn at the first caller outside the hgsse package (Python >= 3.12; else
    ``stacklevel``)."""
    import os
    import sys
    import warnings
    if sys.version_info >= (3, 12):
        warnings.warn(msg, category,
                      skip_file_prefixes=(os.path.dirname(os.path.abspath(__file__)),))
    else:  # pragma: no cover
        warnings.warn(msg, category, stacklevel=stacklevel)


def _cuda_is_usable() -> bool:
    from . import scan_cuda
    return bool(scan_cuda.cuda_usable())  # module attribute: tests monkeypatch it


def _cpu_only_reason(*, complete_case=False, path="fast", g2_bound_skip=True,
                     sample_strata_counted=None, histogram=False, local_null_span_edges=None,
                     contrast=False, tarone=False):
    """First reason the combination cannot run on the GPU, or None (capability table)."""
    if complete_case:
        return "complete_case is CPU-only"
    if tarone:
        return "tarone='full' is CPU-only"
    if contrast and histogram:
        return "contrast with a histogram is CPU-only"
    if path != "fast":
        return f"path={path!r} is CPU-only"
    if not g2_bound_skip:
        return "g2_bound_skip=False is CPU-only"
    if local_null_span_edges is not None and local_null_span_edges > 31:
        return (f"local_null with {local_null_span_edges} span edges is CPU-only "
                "(GPU: at most 31)")
    if sample_strata_counted is not None:
        if sample_strata_counted == 0:
            return "no counted sample stratum (CPU semantics)"
        if histogram and sample_strata_counted > 64:
            return (f"histogram with {sample_strata_counted} counted sample strata is "
                    "CPU-only (GPU: at most 64)")
    return None


def _auto_threshold(k: int, histogram: bool, sample_strata_counted=None) -> float:
    t = AUTO_GPU_MIN_CANDIDATES
    if sample_strata_counted is not None:
        if histogram:
            return float(t["strata_histogram"])
        return float(t["strata_topk_S4"]) * 4.0 / max(int(sample_strata_counted), 4)
    if histogram:
        return float(t["histogram"])
    return float(t["topk"].get(int(k), t["topk"]["k>=3"]))


def _cached_rates(k, M, metric, histogram, n_threads, complete_case=False):
    """(cpu rate, cuda rate) from the tuner's throughput cache, or None."""
    try:
        from .tuner import _THROUGHPUT_CACHE
    except ImportError:  # pragma: no cover
        return None
    out = []
    for dev in ("cpu", "cuda"):
        key = (dev, int(k), metric, int(M), n_threads, bool(histogram))
        if complete_case:
            key = key + ("complete_case",)
        r = _THROUGHPUT_CACHE.get(key)
        if not r:
            return None
        out.append(float(r))
    return tuple(out)


def gpu_expected_faster(n_candidates: int, k: int, *, M: int, metric: str = "g2",
                        histogram: bool = False, n_threads=None,
                        sample_strata_counted=None,
                        cpu_alive_fraction: float = 1.0) -> tuple[bool, str]:
    """Whether the GPU is expected to be faster for a scan of ``n_candidates`` (spec
    §16.13): the tuner's cached throughput for the mode when both devices have been
    measured (:func:`hgsse.tuner.throughput`; unstratified modes), else the size rule
    :data:`AUTO_GPU_MIN_CANDIDATES`. ``cpu_alive_fraction`` (M18): the share of the
    candidates the CPU engine does not prune (the CPU time, or the candidate count the size
    rule compares, is scaled by it). Returns (faster, reason)."""
    n = int(n_candidates)
    a = min(1.0, max(float(cpu_alive_fraction), 0.0))
    tag = "" if a >= 1.0 else f" (CPU: {a:.3g} of the candidates not pruned)"
    rates = (None if sample_strata_counted is not None
             else _cached_rates(k, M, metric, histogram, n_threads))
    if rates is not None:
        t_cpu = n * a / rates[0]
        t_gpu = n / rates[1] + AUTO_GPU_OVERHEAD_SECONDS
        faster = t_gpu < t_cpu
        return faster, (f"cached throughput: est. {t_gpu:.3g} s on cuda vs {t_cpu:.3g} s "
                        f"on cpu{tag}")
    thr = _auto_threshold(k, histogram, sample_strata_counted)
    if n * a >= thr:
        return True, (f"large scan ({n * a:.3g} candidates >= {thr:.3g}): GPU expected "
                      f"faster{tag}")
    return False, f"scan too small for GPU ({n * a:.3g} candidates < {thr:.3g}){tag}"


def select_device(device: str = "auto", *, topology=None, L: int | None = None,
                  c: int = 1, M: int = 0, n_candidates: int | None = None,
                  metric: str = "g2", histogram: bool = False, n_threads=None,
                  complete_case: bool = False, path: str = "fast",
                  g2_bound_skip: bool = True, sample_strata_counted=None,
                  local_null_span_edges=None, preferred: str | None = None,
                  warn: bool = True, stacklevel: int = 3,
                  contrast: bool = False, tarone: bool = False,
                  cpu_alive_fraction: float = 1.0) -> tuple[str, str]:
    """Resolve ``device`` to ``("cpu" | "cuda", reason)`` (spec §16.13).

    Explicit ``"cpu"`` / ``"cuda"`` are returned unchanged (reason ``"requested"``; an
    explicit ``"cuda"`` still raises later for CPU-only combinations). ``"auto"``:

    1. ``"cuda unavailable"`` → CPU when :func:`hgsse.scan_cuda.cuda_usable` is false;
    2. a CPU-only combination (:func:`device_capabilities`) → CPU with that reason, and a
       :class:`DeviceFallbackWarning` if the GPU would otherwise have been used;
    3. ``preferred`` (a tuned profile's device) when given;
    4. otherwise :func:`gpu_expected_faster` on ``n_candidates`` (default
       ``topology.count(L, c)``; ``cpu_alive_fraction``: M18, the share of them the CPU
       engine does not prune, from :func:`scan`'s pre-flight).
    """
    if device not in DEVICES:
        raise ValueError(f"unknown device {device!r}; expected one of {DEVICES}")
    if device != "auto":
        return device, "requested"
    if not _cuda_is_usable():
        return "cpu", "cuda unavailable"
    why_cpu = _cpu_only_reason(complete_case=complete_case, path=path,
                               g2_bound_skip=g2_bound_skip,
                               sample_strata_counted=sample_strata_counted,
                               histogram=histogram,
                               local_null_span_edges=local_null_span_edges,
                               contrast=contrast, tarone=tarone)
    if preferred in ("cpu", "cuda"):
        faster, reason = preferred == "cuda", f"profile device ({preferred})"
    else:
        if n_candidates is None:
            n_candidates = _as_topology(topology).count(int(L), int(c))
        k = _as_topology(topology).k if topology is not None else 3
        faster, reason = gpu_expected_faster(n_candidates, k, M=M, metric=metric,
                                             histogram=histogram, n_threads=n_threads,
                                             sample_strata_counted=sample_strata_counted,
                                             cpu_alive_fraction=cpu_alive_fraction)
    if why_cpu is not None:
        if faster and warn:
            _warn_user(f"device='auto': {why_cpu}; running on the CPU",
                       DeviceFallbackWarning, stacklevel)
        return "cpu", why_cpu
    return ("cuda" if faster else "cpu"), reason


#: M18: candidates drawn by :func:`scan`'s device="auto" pre-flight of the CPU's pruned share.
AUTO_PRUNE_SAMPLES = 1000


def _auto_alive_fraction(ds, topo, metric, path, device, preferred) -> float:
    """M18: 1 - the estimated share of the candidates the CPU engine prunes, sampled only
    when ``device="auto"`` chose the GPU on the candidate count (g2, k >= 3, fast path, no
    profile device); 1.0 otherwise."""
    if (device != "cuda" or metric != "g2" or path != "fast" or int(topo.k) < 3
            or preferred in ("cpu", "cuda")):
        return 1.0
    from .tuner import _sample_testable
    try:
        C = topo.count(int(ds.L), int(ds.c))
        rs = topo.rank_space_size(int(ds.L), int(ds.c))
        rng = np.random.default_rng(np.random.SeedSequence(18))
        ps = _sample_testable(ds, topo, None, AUTO_PRUNE_SAMPLES, rng, C, rs, 4)
    except Exception:               # no estimate: price the CPU without pruning
        return 1.0
    return 1.0 - float(ps.get("prune_fraction", 0.0))


def _as_topology(topology) -> Topology:
    if isinstance(topology, Topology):
        return topology
    # A hgsse.reference.Topology (duck-typed: patterns + gaps).
    if hasattr(topology, "patterns") and hasattr(topology, "gaps"):
        return Topology.from_reference(topology)
    raise TypeError(f"topology must be an hgsse.Topology, got {type(topology).__name__}")


def scan_bits(bits, c: int, col_valid, topology, *, metric: str = "g2", top_k: int = 100,
              min_score: float | None = None, histogram: bool = False, device: str = "auto",
              n_threads: int | None = None, path: str = "fast",
              g2_bound_skip: bool = True, strata: dict | None = None,
              sample_strata=None, strata_score: str = "common", presence=None,
              min_complete: int | None = None, tarone: str = "minimal",
              tarone_alpha: float = 0.05, prune: bool = True) -> ScanResult:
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
    ``device``: "auto" (default; see :func:`select_device`), "cpu" or "cuda".
    ``tarone`` / ``tarone_alpha``: M12 full-Tarone count (see :func:`scan`).
    ``prune``: M18 enumeration pruning (see :func:`scan`).
    See :func:`scan` for the other arguments.
    """
    import time

    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")
    tarone_full = _check_tarone(tarone, tarone_alpha, metric, sample_strata)
    device_requested = device
    device, device_reason = _resolve_device(
        device, bits=bits, c=c, topology=topology, metric=metric,
        histogram=histogram, n_threads=n_threads, path=path, g2_bound_skip=g2_bound_skip,
        strata=strata, sample_strata=sample_strata, presence=presence, tarone=tarone_full)
    if tarone_full and device == "cuda":
        raise NotImplementedError("tarone='full' is CPU-only (the GPU scan does not compute "
                                  "the p_min histogram); use device='cpu' or 'auto'")
    if presence is not None:  # M7.3 complete-case counting (CPU only)
        from .complete_case import check_scan
        min_complete = check_scan(metric=metric, device=device, min_complete=min_complete)
    elif min_complete is not None:
        raise ValueError("min_complete needs complete-case data (presence=...)")
    if sample_strata is not None:
        _check_sample_strata(sample_strata, metric, device, strata_score)
        if _is_contrast(sample_strata) and (histogram or strata):
            _check_contrast_histogram(sample_strata, device)
    top_k = int(top_k)
    if top_k < 0:
        raise ValueError("top_k must be >= 0")
    res = _scan_bits_on(device, bits, c, col_valid, topology, metric=metric, top_k=top_k,
                        min_score=min_score, histogram=histogram, n_threads=n_threads,
                        path=path, g2_bound_skip=g2_bound_skip, strata=strata,
                        sample_strata=sample_strata, strata_score=strata_score,
                        presence=presence, min_complete=min_complete,
                        tarone_full=tarone_full, tarone_alpha=float(tarone_alpha),
                        prune=bool(prune))
    res.device_requested = device_requested
    if res.device_reason is None:
        res.device_reason = device_reason
    return res


def _resolve_device(device, *, bits, c, topology, metric, histogram, n_threads, path,
                    g2_bound_skip, strata, sample_strata, presence, preferred=None,
                    stacklevel=4, tarone=False, cpu_alive_fraction=1.0):
    """``select_device`` with the arguments of :func:`scan_bits`."""
    if device not in DEVICES:
        raise ValueError(f"unknown device {device!r}; expected one of {DEVICES}")
    if device != "auto":
        return device, "requested"
    if not _cuda_is_usable():
        return "cpu", "cuda unavailable"
    topo = _as_topology(topology)
    M = int(bits.M)
    L = int(bits.n_cols) // max(int(c), 1)
    n_counted = None
    if sample_strata is not None:
        n_counted = int(getattr(sample_strata, "n_counted", 1))
    return select_device(
        "auto", topology=topo, L=L, c=int(c), M=M, metric=metric,
        histogram=bool(histogram) or bool(strata), n_threads=n_threads,
        complete_case=presence is not None, path=path, g2_bound_skip=g2_bound_skip,
        sample_strata_counted=n_counted,
        local_null_span_edges=(len(strata.get("span_edges", ())) if strata else None),
        preferred=preferred, stacklevel=stacklevel, contrast=_is_contrast(sample_strata),
        tarone=bool(tarone), cpu_alive_fraction=cpu_alive_fraction)


def _check_tarone(tarone, tarone_alpha, metric, sample_strata) -> bool:
    """Validate ``tarone=`` / ``tarone_alpha`` (M12); True for the full count."""
    if tarone not in TARONE_MODES:
        raise ValueError(f"tarone must be one of {TARONE_MODES}, got {tarone!r}")
    a = float(tarone_alpha)
    if not (0.0 < a < 1.0):
        raise ValueError("tarone_alpha must be in (0, 1)")
    if tarone != "full":
        return False
    if metric != "g2":
        raise ValueError("tarone='full' needs metric='g2' (the exact conditional p-value)")
    if _is_contrast(sample_strata):
        raise ValueError("tarone='full' is not available for group contrasts (contrast=): the "
                         "smallest attainable p of the contrast's exact test is not bounded by "
                         "the scan; use the default tarone='minimal' (n_testable)")
    return True


def tarone_solve(histogram, alpha: float) -> tuple[int, int]:
    """(j, family): full-Tarone denominator and the count at alpha / j from a p_min
    histogram (``extra["tarone"]["histogram"]``; see :meth:`ScanResult.tarone_count`)."""
    h = np.ascontiguousarray(np.asarray(histogram, dtype=np.int64))
    j, fam = core().tarone_solve(h, float(alpha))
    return int(j), int(fam)


def _is_contrast(ss) -> bool:
    """True for an M9 contrast layout (:class:`hgsse.contrast.ContrastStrata`)."""
    return ss is not None and getattr(ss, "cell_group", None) is not None


def _scan_bits_on(device, bits, c: int, col_valid, topology, *, metric, top_k, min_score,
                  histogram, n_threads, path, g2_bound_skip, strata, sample_strata,
                  strata_score, presence, min_complete, tarone_full=False,
                  tarone_alpha=0.05, prune=True) -> ScanResult:
    """:func:`scan_bits` on a resolved device."""
    import time
    # ``truncated``: the engine keeps one hit more than asked; if it fills that slot, more
    # candidates qualified than were kept. The extra hit is the (top_k + 1)-th of the exact
    # top-K order, so dropping it leaves exactly the top_k hits (identical on both devices).
    k_engine = top_k + 1 if top_k < _TOPK_TRUNCATION_LIMIT else top_k
    if device == "cuda":  # GPU engine; identical hits and counters
        from .scan_cuda import scan_bits_cuda
        # M18: ``prune`` is ignored on the GPU (no pruning there; n_pruned = 0)
        return _drop_extra_hit(
            scan_bits_cuda(bits, c, col_valid, topology, metric=metric, top_k=k_engine,
                           min_score=min_score, histogram=histogram, n_threads=n_threads,
                           strata=strata, sample_strata=sample_strata,
                           strata_score=strata_score), top_k)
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
    if tarone_full:  # M12 (keywords absent otherwise: the default call is unchanged)
        ss_kw.update(tarone_full=True, tarone_alpha=float(tarone_alpha))
    ss_kw.update(prune=bool(prune))  # M18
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
               "n_pruned": int(d["n_pruned"]),
               **({"strat_histogram": d["strat_histogram"],
                   "strat_unidentifiable": d["strat_unidentifiable"]}
                  if "strat_histogram" in d else {}),
               **({"sample_strata": sample_strata, "strata_score": strata_score}
                  if sample_strata is not None else {}),
               **({"complete_case": True, "min_complete": int(min_complete)}
                  if presence is not None else {}),
               **({"tarone": _tarone_extra(d, tarone_alpha)} if tarone_full else {})},
    ), top_k)


def _tarone_extra(d: dict, alpha: float) -> dict:
    """``extra["tarone"]`` of a ``tarone="full"`` scan (M12)."""
    hist = np.asarray(d["tarone_hist"], dtype=np.int64)
    j, fam = tarone_solve(hist, alpha)
    return dict(alpha=float(alpha), n_testable_tarone=j, n_tarone_family=fam,
                histogram=hist, n_counted=int(hist.sum()),
                n_certain=int(d["tarone_n_certain"]), n_exact=int(d["tarone_n_exact"]),
                n_bound=int(d["tarone_n_bound"]),
                bins=dict(lo=float(core().TARONE_LO), width=float(core().TARONE_BIN_WIDTH),
                          margin=float(core().TARONE_MARGIN)))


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
    * group contrast (``strata_score="contrast"``): the score is ``g2_contrast`` with
      df = informative groups - 1 <= G - 1; the χ²₁ quantile is used (exact for two groups;
      for more groups it is the smallest threshold over the possible df, so no candidate
      with ``p_bonf`` below the cut is dropped);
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
    if strata_score not in (None, "common", "contrast"):
        raise ValueError("strata_score must be 'common', 'sum' or 'contrast'")
    # p = 2 Phi(-z): z = -ndtri(p / 2) = -ndtri_exp(ln p - ln 2)
    z = -float(special.ndtri_exp(lp * np.log(10.0) - np.log(2.0)))
    return max(z, 0.0) ** 2 * (1.0 - 1e-12)


def _check_sample_strata(ss, metric: str, device: str, strata_score: str) -> None:
    """Validate the M6 sample-strata arguments (shared by scan / scan_bits)."""
    if metric != "g2":
        raise ValueError("sample strata need metric='g2' (the stratified statistic is the "
                         "log-linear k-way LRT)")
    if strata_score not in ("common", "sum", "contrast"):
        raise ValueError("strata_score must be 'common' or 'sum'")
    if ss is not None and getattr(ss, "native", None) is None:
        raise ValueError("sample_strata must be a built hgsse.strata.SampleStrata")
    if ss is not None and (strata_score == "contrast") != _is_contrast(ss):
        raise ValueError("strata_score='contrast' goes with (and only with) a "
                         "hgsse.contrast.ContrastStrata layout (scan(..., contrast=labels))")


def _check_contrast_histogram(ss, device: str) -> None:
    """Histograms of a contrast scan: two groups (signed z_contrast), CPU only."""
    if ss.n_groups > 2:
        raise ValueError(f"a histogram of the contrast needs two groups (signed z_contrast, "
                         f"1 df); this contrast has {ss.n_groups} groups and a candidate-"
                         "dependent df. Use top_k / min_score without a histogram")
    if device == "cuda":
        raise NotImplementedError("a contrast scan with a histogram (or local_null) is "
                                  "CPU-only; use device='cpu' or 'auto'")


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
         min_score: float | None = None, histogram: bool | None = None, device: str = "auto",
         n_threads: int | None = None, path: str = "fast", profile=None, local_null=None,
         null: str | None = None, n_permutations: int = 5,
         null_permutations: int | None = None, null_seed=0, segment_length: int | None = None,
         annotate: bool = True, exact_p: bool = True, strata=None,
         min_stratum_size: int | None = None, strata_score: str = "common",
         strata_tables: bool = False, max_log10_p_bonf: float | None = None,
         min_complete: int | None = None, contrast=None, min_group_size: int | None = None,
         reference=None, tarone: str = "minimal", tarone_alpha: float = 0.05,
         fwer: str | None = None, n_perm: int | None = None, perm_seed: int | None = None,
         wy_depth: int | None = None, prune: bool = True) -> ScanResult:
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
    device : "auto" (default), "cpu" or "cuda" (GPU; same hits and counters, see
        :mod:`hgsse.scan_cuda`). ``"auto"`` uses the GPU when it is usable, the combination
        is supported there (:func:`device_capabilities`) and it is expected to be faster
        (the tuner's cached throughput, else the size rule
        :data:`AUTO_GPU_MIN_CANDIDATES`; a tuned ``profile`` 's device is honoured), and
        the CPU otherwise; CPU-only combinations fall back to the CPU with a
        :class:`DeviceFallbackWarning` when the GPU would have been used. An explicit
        ``"cuda"`` raises for CPU-only combinations. The device used and the reason are
        in ``result.device`` / ``result.device_reason`` and the Parquet metadata. Hits and
        counters are identical on both devices; the g2 histogram (and so ``lambda_gc``,
        ``lambda_q95`` and the local null) agrees only to the documented tolerance (a
        candidate within ~1e-4 of a bin edge can move one bin)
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

    contrast : group contrast (M9, plan §18; ``metric="g2"``): one group label per sample
        (original sample order). Every candidate is then scored by ``g2_contrast``, the LRT
        of one k-way term shared by all groups against one term per group, all lower-order
        terms free per group (per group x stratum cell with ``strata=``, which then means
        "contrast within strata"); df = informative groups - 1. Hits get ``g2_contrast``,
        ``df``, ``z_contrast`` / ``theta_diff`` (two groups), per-group ``theta_<g>`` /
        ``g2_<g>`` (within-group 1-df tests) and the two-group exact conditional p-value
        (two groups without strata; NaN otherwise); see :mod:`hgsse.contrast` and
        :func:`hgsse.hits.annotate`. Both devices for top-K / ``min_score``; a histogram
        (two groups only) is CPU-only; ``local_null``, ``null="block_permute"`` and
        ``twins()`` are not supported. Complete-case datasets: CPU, each group's table over
        its own samples present at all k loci.
    min_group_size : groups with fewer samples raise ValueError (default 20; never merged).
        Without strata it is also the per-candidate minimum of a group's (complete) count.
    reference : the reference group (default: the first label in sorted order); for two
        groups ``theta_diff = theta_other - theta_reference`` and z_contrast has its sign.
    tarone : ``"minimal"`` (default: only ``n_testable``, candidates with a support of more
        than one point) or ``"full"`` (M12, opt-in): the scan also bins a lower bound on
        every testable candidate's smallest attainable exact p-value (p_min) and solves the
        full-Tarone denominator ``n_testable_tarone`` at ``tarone_alpha`` (default 0.05):
        the smallest j with at most j candidates whose p_min can reach ``alpha / j``. Hits
        then get ``log10_p_min`` and ``log10_p_exact_tarone_bonf`` (exact p times
        ``n_testable_tarone``; compare with ``log10(tarone_alpha)``: the denominator
        depends on alpha, see :meth:`ScanResult.tarone_count`). Metric g2, with or without
        ``strata=`` and complete-case data; not with ``contrast=`` (ValueError); CPU only
        (``device="auto"`` runs on the CPU, an explicit ``"cuda"`` raises). Existing
        columns and ``n_testable`` are unchanged. Validity, cost and caveats:
        docs/STATISTICS.md "Multiple testing".
    fwer : None (default) or ``"permutation"`` (M19, opt-in, ``contrast=`` only): also
        compute a Westfall-Young family-wise threshold by re-scanning with the group labels
        permuted ``n_perm`` times (default 1000; within strata with ``strata=``; seeded by
        ``perm_seed``, default 0, independent of threads and device). Hits get
        ``log10_p_wy`` (single-step min-P, ``(1 + #{perm minima <= p}) / (n_perm + 1)``;
        NaN for hits ranked at or beyond ``wy_depth``), ``result.wy`` holds the
        permutation minima (:class:`hgsse.permutation.WYResult`) and
        :meth:`ScanResult.wy_threshold` re-solves at any alpha. ``wy_depth`` (default 50):
        candidates per permutation, best ``g2_contrast`` first, whose exact p enters the
        family minimum (the same screen is applied to the observed scan, so the threshold
        is valid at any depth). Without ``contrast=`` raises ValueError (nothing is
        exchangeable under the plain g2 null; use ``tarone="full"``). Costs about one
        scan per permutation; every other output is unchanged. See docs/STATISTICS.md
        "Permutation threshold".
    prune : enumeration pruning (M18; default True). On the CPU fast path (metric g2) every
        candidate under a partial tuple whose table has an empty cell (with ``strata=``: in
        every counted stratum; with ``contrast=``: in all groups but at most one), or that
        contains a column pair with an empty 2x2 cell (k >= 3), is provably untestable and
        is counted without counting its table. Every output (hits, counters, histograms,
        local null, Tarone counts) is bit-identical to ``prune=False``; only the time and
        ``extra["n_pruned"]`` (the skipped candidates, all in ``n_unidentifiable``)
        differ. Not applied with ``path="simple"``, other metrics or more than 64 counted
        sample strata; accepted and ignored on the GPU (``n_pruned`` 0).

    ``metric`` also accepts the blueprint aliases ``"interaction_info"`` (= ``"coinfo"``)
    and ``"walsh_parity"`` (= ``"parity"``). ``histogram`` defaults to False, or to the
    profile's setting.
    """
    # The local name ``strata`` is used below for the site-side stratified histogram.
    sample_labels, strata = strata, None
    wy_args = None
    if fwer is not None or n_perm is not None or perm_seed is not None or wy_depth is not None:
        from .permutation import check_fwer  # M19 (opt-in; the default path never gets here)
        wy_args = check_fwer(fwer, contrast=contrast, n_perm=n_perm, perm_seed=perm_seed,
                             wy_depth=wy_depth)
    if device not in DEVICES:
        raise ValueError(f"unknown device {device!r}; expected one of {DEVICES}")
    device_requested = device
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
    if contrast is not None:  # M9 group contrast (strata=, if given, are within-strata cells)
        if metric != "g2":
            raise ValueError("contrast needs metric='g2' (the log-linear k-way LRT)")
        if strata_score != "common":
            raise ValueError("strata_score does not apply to a contrast scan (the score is "
                             "g2_contrast)")
        if local_null is not None:
            raise NotImplementedError("local_null is not supported with contrast=")
        if null is not None:
            raise NotImplementedError("null='block_permute' is not supported with contrast=")
        from .contrast import build_contrast
        sample_ss = build_contrast(contrast, ds.bits, strata=sample_labels,
                                   min_group_size=min_group_size,
                                   min_stratum_size=min_stratum_size, reference=reference,
                                   n_threads=n_threads, stacklevel=4)
        strata_score = "contrast"
        if histogram:
            _check_contrast_histogram(sample_ss, "cpu")
    elif min_group_size is not None or reference is not None:
        raise ValueError("min_group_size / reference need contrast=...")
    elif sample_labels is not None:  # M6 sample-side strata
        from .strata import DEFAULT_MIN_STRATUM_SIZE, SampleStrata
        mss = DEFAULT_MIN_STRATUM_SIZE if min_stratum_size is None else int(min_stratum_size)
        _check_sample_strata(None, metric, device, strata_score)
        from .strata import LabelStrata, remainder_heterogeneity
        if isinstance(sample_labels, LabelStrata) and sample_labels.small == "merge":
            # M7.2b: does a merged remainder pool differentiated groups? (StrataWarning)
            remainder_heterogeneity(sample_labels, ds, stacklevel=3)
        sample_ss = SampleStrata.from_labels(sample_labels, ds.bits, min_stratum_size=mss,
                                             n_threads=n_threads)
    elif min_stratum_size is not None or strata_score != "common":
        raise ValueError("min_stratum_size / strata_score need strata=...")
    if contrast is not None and min_stratum_size is not None and sample_labels is None:
        raise ValueError("min_stratum_size needs strata=...")
    presence = None
    if getattr(ds, "presence", None) is not None:  # M7.3 complete-case dataset
        from .complete_case import check_scan
        if sample_ss is not None and min_complete is not None:
            raise ValueError("with strata=, complete counts are compared with "
                             "min_stratum_size; min_complete is for unstratified scans")
        # (device="auto" resolves to the CPU for complete-case data, below)
        min_complete = check_scan(metric=metric, device="cpu" if device == "auto" else device,
                                  min_complete=min_complete)
        if null is not None:
            raise ValueError("null='block_permute' is not supported with complete-case data "
                             "(missing='complete_case')")
        presence = ds.presence
    elif min_complete is not None:
        raise ValueError("min_complete needs a complete-case dataset "
                         "(Dataset.from_numpy(..., missing='complete_case'))")
    tarone_full = _check_tarone(tarone, tarone_alpha, metric, sample_ss)
    topo = _as_topology(topology)
    # M7.9: resolve device="auto" here (scan_bits gets the resolved device); a tuned
    # profile's device is honoured under "auto"
    preferred = getattr(prof, "device", None) if prof is not None else None
    dev_kw = dict(bits=ds.bits, c=ds.c, topology=topo, metric=metric,
                  histogram=bool(histogram), n_threads=n_threads, path=path,
                  g2_bound_skip=True, strata=strata, sample_strata=sample_ss,
                  presence=presence, preferred=preferred, tarone=tarone_full)
    device_in = device
    import warnings
    with warnings.catch_warnings():
        if device_in == "auto" and prune:   # a fallback warning is issued below, once
            warnings.simplefilter("ignore", DeviceFallbackWarning)
        device, device_reason = _resolve_device(device_in, stacklevel=4, **dev_kw)
    if device_in == "auto" and prune:
        # M18: the CPU engine prunes untestable candidates; when the GPU was chosen on the
        # candidate count, a small pre-flight sample prices the CPU by the share it would
        # actually count (pooled tables: a lower bound with strata / a contrast)
        alive = _auto_alive_fraction(ds, topo, metric, path, device, preferred)
        device, device_reason = _resolve_device(device_in, stacklevel=4,
                                                cpu_alive_fraction=alive, **dev_kw)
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
                       if presence is not None else {}),
                    **({"tarone": "full", "tarone_alpha": float(tarone_alpha)}
                       if tarone_full else {}), prune=bool(prune))
    res.dataset = ds
    res.device_requested = device_requested
    if res.device_reason in (None, "requested"):
        res.device_reason = device_reason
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
                    histogram=bool(histogram), device=device_requested, path=path,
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
        if contrast is not None:
            args.update(contrast=True, min_group_size=int(sample_ss.min_group_size),
                        reference=sample_ss.reference)
        if tarone_full:
            args.update(tarone="full", tarone_alpha=float(tarone_alpha))
        res.hits = _annotate(res, ds, exact=exact_p, local_null=res.local_null,
                             permutation_null=res.permutation_null, n_threads=n_threads,
                             scan_args=args,
                             **({"strata_tables": True} if strata_tables else {}))
    if wy_args is not None:  # M19 Westfall-Young permutation threshold
        from . import permutation as _wy
        _wy.attach(res, _wy.run(
            res, ds, topo, labels=contrast, strata=sample_labels, sample_ss=sample_ss,
            exact=bool(exact_p), n_perm=wy_args[0], seed=wy_args[1], depth=wy_args[2],
            device_requested=device_requested, n_threads=n_threads, path=path,
            presence=presence, min_complete=min_complete, preferred=preferred))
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
