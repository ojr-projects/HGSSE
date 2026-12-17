"""Pre-flight auto-tuner (spec §7): dataset summary, LD decay, power, throughput, portfolio.

>>> portfolio = hgsse.tuner.auto_tune(ds, budget_minutes=15)
>>> portfolio.print_summary()
>>> res = hgsse.scan(ds, profile=portfolio[portfolio.names[0]])

Pieces
------
* :func:`choose_reduction` — the ``reduction="auto"`` rule (hook used by
  ``Dataset.from_numpy``).
* :func:`ld_decay` — mean r² by lag from popcounts on the packed matrix, and the decay
  length (first lag whose smoothed mean r² is within 2 SE of the 1/M background).
* :func:`power` — Bonferroni z threshold, detectable parity strength ε ≈ z_C/√M, expected
  minimum cell ``M·Π min(f, 1−f)`` at the median and 10th-percentile MAF.
* :func:`throughput` — cached micro-benchmark of the actual device per (k, metric, M).
* :func:`auto_tune` → :class:`Portfolio` of named :class:`Profile` s (Pareto front over
  order k, span reach and detectable ε, within the time budget and passing the power check).
"""

from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np
from scipy import stats

__all__ = [
    "choose_reduction", "expected_min_cell", "ld_decay", "power", "throughput",
    "Profile", "Portfolio", "auto_tune", "PowerWarning", "DEFAULT_MIN_CELL",
]

DEFAULT_MIN_CELL = 5.0
#: A symbol counts as "present" at a site for the native-table power test when its
#: frequency is at least this (avoids single error calls making every site sparse).
PRESENT_FRAC = 0.01
#: "Effectively biallelic": second allele >= this share of non-major observations ...
BIALLELIC_SHARE = 0.9
#: ... at more than this fraction of polymorphic sites.
BIALLELIC_SITE_FRAC = 0.5
#: major_minor is lossless when at least this fraction of polymorphic sites has <= 2
#: present symbols.
LOSSLESS_SITE_FRAC = 0.99


class PowerWarning(UserWarning):
    """The chosen encoding is expected to be underpowered at the requested order."""


# ---------------------------------------------------------------------------
# Power helpers
# ---------------------------------------------------------------------------
def expected_min_cell(M: int, maf, k: int) -> np.ndarray:
    """Expected smallest cell of a k-way table of independent sites with minor-allele
    frequency ``maf``: ``M · maf^k`` (the all-minor cell)."""
    return float(M) * np.asarray(maf, dtype=np.float64) ** int(k)


def z_threshold(n_tests: int, alpha: float = 0.05) -> float:
    """Two-sided Bonferroni z threshold ``z_C`` with ``2 Φ(−z_C) = alpha / C``."""
    n = max(int(n_tests), 1)
    return float(stats.norm.isf(alpha / (2.0 * n)))


def power(M: int, maf_values, k: int, n_tests: int, *, alpha: float = 0.05,
          min_cell: float = DEFAULT_MIN_CELL) -> dict:
    """Power summary of a profile (spec §7)."""
    maf = np.asarray(maf_values, dtype=np.float64)
    med = float(np.median(maf)) if maf.size else float("nan")
    p10 = float(np.percentile(maf, 10)) if maf.size else float("nan")
    z = z_threshold(n_tests, alpha)
    mc_med = float(expected_min_cell(M, med, k))
    mc_p10 = float(expected_min_cell(M, p10, k))
    return dict(z_threshold=z, eps_detectable=z / math.sqrt(M), maf_median=med, maf_p10=p10,
                min_cell_median=mc_med, min_cell_p10=mc_p10,
                underpowered=bool(not mc_med >= min_cell),
                underpowered_p10=bool(not mc_p10 >= min_cell))


# ---------------------------------------------------------------------------
# reduction="auto"
# ---------------------------------------------------------------------------
def choose_reduction(*, alphabet, counts, n_missing, M: int, k: int | None,
                     min_cell: float = DEFAULT_MIN_CELL) -> str:
    """Spec §7 alphabet rule for ``reduction="auto"`` (hook of ``Dataset.from_numpy``).

    ``counts``: (N, |Σ|) per-site symbol counts (missing excluded); ``k``: the requested
    order (``auto_k``; the rule uses 3 when None, and then issues no PowerWarning).

    * 2-symbol alphabets: ``"native"`` (a binary site is already its own collapse; a
      :class:`PowerWarning` is issued when the power test fails).
    * Strictly biallelic data (at least ``LOSSLESS_SITE_FRAC`` of polymorphic sites have at
      most two present symbols): ``"major_minor"``, which is lossless there — one-hot would
      only add complement channels (duplicate tests). *Refinement of spec §7*, which would
      keep one-hot for such data when M is ample.
    * Otherwise the native (one-hot) encoding is kept when its expected minimum cell passes
      at order k: at the median polymorphic site, ``M · f_min^k >= min_cell`` where
      ``f_min`` is the frequency of the site's rarest *present* symbol (frequency
      >= ``PRESENT_FRAC``) — the smallest margin of the native |Σ_site|^k table.
    * If it fails: ``"major_minor"`` if sites are effectively biallelic (second allele
      >= 90 % of non-major observations at more than half of the polymorphic sites), else
      ``"onehot"`` with a :class:`PowerWarning`.
    """
    del n_missing
    kk = 3 if k is None else int(k)
    counts = np.asarray(counts, dtype=np.int64)
    S = counts.shape[1] if counts.ndim == 2 else 0
    if S == 2:
        if counts.size:
            maf = np.minimum(counts[:, 0], counts[:, 1]) / max(M, 1)
            poly = maf > 0
            if (k is not None and poly.any()
                    and float(expected_min_cell(M, np.median(maf[poly]), kk)) < min_cell):
                warnings.warn(f"binary data: expected minimum cell at the median MAF is "
                              f"below {min_cell} at k={kk}", PowerWarning, stacklevel=3)
        return "native"
    if counts.size == 0:
        return "major_minor"
    freq = counts / max(M, 1)
    present = freq >= PRESENT_FRAC
    n_present = present.sum(axis=1)
    poly = n_present >= 2
    if not poly.any():
        return "major_minor"
    if np.mean(n_present[poly] <= 2) >= LOSSLESS_SITE_FRAC:
        return "major_minor"
    fmin = np.where(present, freq, np.inf).min(axis=1)[poly]
    native_cell = float(expected_min_cell(M, np.median(fmin), kk))
    if native_cell >= min_cell:
        return "onehot"
    srt = np.sort(counts, axis=1)[:, ::-1]
    non_major = srt[:, 1:].sum(axis=1)
    pm = non_major > 0
    share = srt[pm, 1] / non_major[pm]
    if np.mean(share >= BIALLELIC_SHARE) > BIALLELIC_SITE_FRAC:
        return "major_minor"
    if k is not None:
        warnings.warn(f"multi-allelic data with expected native minimum cell "
                      f"{native_cell:.3g} < {min_cell} at k={kk}: keeping 'onehot' "
                      f"(underpowered)", PowerWarning, stacklevel=3)
    return "onehot"


# ---------------------------------------------------------------------------
# LD decay
# ---------------------------------------------------------------------------
def _locus_columns(ds) -> tuple[np.ndarray, np.ndarray]:
    """One representative column per locus (the valid channel with the largest MAF) and a
    mask of loci that have one."""
    c = ds.c
    maf = np.minimum(ds.col_freq, 1.0 - ds.col_freq).reshape(ds.L, c)
    valid = ds.col_valid.reshape(ds.L, c).astype(bool)
    score = np.where(valid, maf, -1.0)
    ch = np.argmax(score, axis=1)
    ok = valid.any(axis=1)
    return np.arange(ds.L) * c + ch, ok


def _lag_grid(max_lag: int, n_dense: int = 20, n_log: int = 40) -> np.ndarray:
    if max_lag < 1:
        return np.zeros(0, dtype=np.int64)
    dense = np.arange(1, min(n_dense, max_lag) + 1)
    if max_lag > n_dense:
        lg = np.unique(np.round(np.geomspace(n_dense + 1, max_lag, n_log)).astype(np.int64))
        dense = np.concatenate([dense, lg])
    return np.unique(dense).astype(np.int64)


def ld_decay(ds, *, max_lag: int | None = None, n_anchors: int = 400, seed=0) -> dict:
    """Mean r² by lag on the packed matrix (popcounts of ANDed words).

    Anchors are ``n_anchors`` random loci with a valid column; lags on a grid (every lag up
    to 20, then ~40 log-spaced lags) up to ``min(2000, L − 1)``. The background is the
    independence expectation ``1/M``. ``decay_length`` is the first lag at which the
    3-point moving average of mean r² is within 2 standard errors of the background (or
    ``max_lag`` with ``reached=False``).
    """
    L, M = int(ds.L), int(ds.M)
    max_lag = min(2000, L - 1) if max_lag is None else min(int(max_lag), L - 1)
    lags = _lag_grid(max_lag)
    bg = 1.0 / M
    if lags.size == 0:
        return dict(lags=[], r2=[], se=[], n_pairs=[], background=bg, decay_length=0,
                    reached=False)
    col, ok = _locus_columns(ds)
    words = np.asarray(ds.words)[:, : (M + 63) // 64]
    p = np.asarray(ds.col_freq, dtype=np.float64)
    pres = None
    if getattr(ds, "presence", None) is not None:
        # M7.3 complete-case data: r² over the samples present at both loci of each pair
        pres = np.asarray(ds.presence.words)[:, : (M + 63) // 64]
        npres = np.asarray(ds.n_present, dtype=np.float64)
        bg = 1.0 / max(float(np.median(npres[npres > 0])) if np.any(npres > 0) else 1.0, 1.0)
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(ok)
    anchors = np.sort(rng.choice(cand, size=min(n_anchors, cand.size), replace=False))
    r2m, se, npair = [], [], []
    for d in lags:
        a = anchors[anchors + d < L]
        a = a[ok[a + d]]
        if a.size == 0:
            r2m.append(np.nan), se.append(np.nan), npair.append(0)
            continue
        ca, cb = col[a], col[a + d]
        n11 = np.bitwise_count(words[ca] & words[cb]).sum(axis=1).astype(np.float64)
        if pres is None:
            pa, pb = p[ca], p[cb]
            D = n11 / M - pa * pb
        else:
            pab = pres[a] & pres[a + d]
            nn = np.maximum(np.bitwise_count(pab).sum(axis=1).astype(np.float64), 1.0)
            pa = np.bitwise_count(words[ca] & pab).sum(axis=1) / nn
            pb = np.bitwise_count(words[cb] & pab).sum(axis=1) / nn
            D = n11 / nn - pa * pb
        den = pa * (1 - pa) * pb * (1 - pb)
        r2 = np.where(den > 0, D * D / np.where(den > 0, den, 1.0), 0.0)
        r2m.append(float(r2.mean()))
        se.append(float(r2.std(ddof=1) / math.sqrt(r2.size)) if r2.size > 1 else np.nan)
        npair.append(int(r2.size))
    r2m = np.asarray(r2m)
    se = np.asarray(se)
    sm = np.convolve(np.nan_to_num(r2m, nan=bg), np.ones(3) / 3, mode="same")
    sm[0] = np.nan_to_num(r2m[0], nan=bg) if r2m.size else bg
    if r2m.size > 1:
        sm[-1] = np.nanmean(r2m[-2:])
    thr = bg + 2.0 * np.nan_to_num(se, nan=0.0)
    within = np.flatnonzero(sm <= thr)
    reached = within.size > 0
    decay = int(lags[within[0]]) if reached else int(max_lag)
    return dict(lags=lags.tolist(), r2=r2m.tolist(), se=se.tolist(), n_pairs=npair,
                background=bg, decay_length=decay, reached=bool(reached))


# ---------------------------------------------------------------------------
# Throughput micro-benchmark
# ---------------------------------------------------------------------------
_THROUGHPUT_CACHE: dict = {}
_GPU_WARM = None       # time.monotonic() of the last GPU warm-up or benchmark scan
_GPU_COOL_SECONDS = 5.0  # GPU idle longer than this: clocks may have dropped, warm again

#: GPU calibration geometry per k: window widths with many patterns per anchor (so a scan
#: of ~1e9 candidates needs few loci) and partly filled last-site groups like real windows.
_GPU_W = {2: 4000, 3: 92, 4: 31, 5: 20, 6: 16}
#: Dense staging matrix limit (bytes) of the GPU calibration data.
_GPU_MAX_CELLS = 250_000_000


def _random_bits(M: int, L: int, seed: int):
    """Packed random binary matrix (frequency 0.5 or 0.25 by column), cheap to generate."""
    from ._native import core
    rng = np.random.default_rng(seed)
    nb = (L + 7) // 8
    X = np.unpackbits(rng.integers(0, 256, size=(M, nb), dtype=np.uint8), axis=1)[:, :L]
    Y = np.unpackbits(rng.integers(0, 256, size=(M, nb), dtype=np.uint8), axis=1)[:, :L]
    X[:, 1::2] &= Y[:, 1::2]
    del Y
    return core().BitMatrix(np.ascontiguousarray(X))


def _gpu_warm_up(seconds: float = 1.0) -> None:
    """Run small GPU scans for ``seconds`` unless the GPU was busy benchmarking within the
    last ``_GPU_COOL_SECONDS`` (GPU clocks ramp up from idle; an unwarmed first scan is
    several times slower, and clocks drop again after a few idle seconds)."""
    global _GPU_WARM
    if _GPU_WARM is not None and time.monotonic() - _GPU_WARM < _GPU_COOL_SECONDS:
        return
    from .scan_cuda import scan_bits_cuda
    from .topology import Topology
    bits = _random_bits(1024, 20_000, seed=99)
    topo = Topology.window(4, 12)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        scan_bits_cuda(bits, 1, None, topo, metric="g2", top_k=10)
    _GPU_WARM = time.monotonic()


def _throughput_cuda(k: int, M: int, metric: str, n_threads, histogram: bool,
                     target_seconds: float) -> float:
    from .scan import scan_bits
    from .topology import Topology

    _gpu_warm_up()
    W = _GPU_W[k]
    topo = Topology.window(k, W)
    per_anchor = max(1, topo.count(W + 1, 1))
    L_max = max(W + 2, _GPU_MAX_CELLS // max(M, 1))

    def run(L):
        bits = _random_bits(M, L, seed=12345 + L)
        r = scan_bits(bits, 1, None, topo, metric=metric, top_k=100, histogram=histogram,
                      device="cuda", n_threads=n_threads)
        return r.n_evaluated, r.seconds

    # Grow from a pilot of ~1e8 candidates until one scan takes about target_seconds (or
    # the staging limit is reached). The rate is end-to-end (upload, all launches, host
    # rescoring), as for a real scan.
    L = int(min(L_max, max(W + 2, 1e8 / per_anchor)))
    global _GPU_WARM
    while True:
        n, dt = run(L)
        _GPU_WARM = time.monotonic()
        if dt >= 0.5 * target_seconds or L >= L_max:
            return n / max(dt, 1e-9)
        L = int(min(L_max, L * min(16.0, max(2.0, target_seconds / max(dt, 1e-4)))))


def throughput(k: int, *, M: int, metric: str = "g2", device: str = "cpu",
               n_threads: int | None = None, histogram: bool = True,
               min_seconds: float = 0.05, target_seconds: float = 0.5,
               complete_case: bool = False) -> float:
    """Candidate evaluations per second for order ``k`` at sample size ``M`` on ``device``,
    measured with a window scan on random data (cached per (device, k, metric, M, threads,
    histogram)). Multiply by M for sample-tuples/s.

    CPU: scans growing in size until one takes ``min_seconds`` (the CPU rate is steady
    after a few milliseconds). CUDA: a one-off warm-up of about 1 s per process, a pilot
    scan, then one scan sized to take about ``target_seconds`` (at least ~1e8 candidates;
    short GPU scans are dominated by launch ramp-up and threshold settling and under-report
    the rate). The CUDA figure is the end-to-end rate of a large window scan; scans with
    narrow windows (few patterns per anchor) or very few candidates run slower.

    ``complete_case=True`` (M7.3, CPU only) measures complete-case counting (a presence
    matrix with 10 % missing entries) instead.
    """
    from ._native import core
    from .scan import scan_bits
    from .topology import Topology

    key = (device, int(k), metric, int(M), n_threads, bool(histogram))
    if complete_case:
        key = key + ("complete_case",)
    if key in _THROUGHPUT_CACHE:
        return _THROUGHPUT_CACHE[key]
    if device == "cuda":
        rate = _throughput_cuda(int(k), int(M), metric, n_threads, bool(histogram),
                                float(target_seconds))
        _THROUGHPUT_CACHE[key] = float(rate)
        return float(rate)
    rng = np.random.default_rng(12345)
    W = {2: 40, 3: 16, 4: 12, 5: 10, 6: 10}[int(k)]
    topo = Topology.window(int(k), W)
    per_anchor = max(1, topo.count(W + 1, 1))
    L = max(64, W + 2)
    rate = None
    for _ in range(12):
        X = (rng.random((int(M), L)) < 0.3).astype(np.uint8)
        cc_kw = {}
        if complete_case:
            P = (rng.random((int(M), L)) < 0.9).astype(np.uint8)
            X &= P
            cc_kw = dict(presence=core().BitMatrix(P))
        bits = core().BitMatrix(X)
        t0 = time.perf_counter()
        r = scan_bits(bits, 1, None, topo, metric=metric, top_k=10, histogram=histogram,
                      device=device, n_threads=n_threads, **cc_kw)
        dt = time.perf_counter() - t0
        rate = r.n_evaluated / max(dt, 1e-9)
        if dt >= min_seconds or L * per_anchor > 5e7:
            break
        L = int(L * min(8.0, max(2.0, 1.5 * min_seconds / max(dt, 1e-4))))
    _THROUGHPUT_CACHE[key] = float(rate)
    return float(rate)


# ---------------------------------------------------------------------------
# Profiles and portfolio
# ---------------------------------------------------------------------------
_PROFILE_FIELDS = ("name", "family", "k", "params", "metric", "histogram", "reduction",
                   "candidates", "rank_space", "span_reach", "z_threshold", "eps_detectable",
                   "maf_median", "maf_p10", "min_cell_median", "min_cell_p10", "underpowered",
                   "underpowered_p10", "est_seconds", "alpha", "L", "c", "M", "device",
                   "device_reason")


@dataclass
class Profile:
    """One scan configuration. ``params`` are the keyword arguments of the
    ``Topology.<family>`` builder. ``candidates`` is ``Topology.count(L, c)`` — exactly
    ``scan().n_evaluated + scan().n_skipped_invalid`` (in-bounds candidates; holes of the
    rank space excluded, ``rank_space`` includes them). The Bonferroni threshold uses
    ``candidates`` (an upper bound on ``n_evaluated``, so it is conservative).
    ``device`` is the device the profile was calibrated for (``est_seconds`` is on it);
    ``hgsse.scan(ds, profile=p)`` with the default ``device="auto"`` runs it there (an
    explicit ``device=`` overrides it). None (profiles from older JSON): the auto rule."""

    name: str
    family: str
    k: int
    params: dict
    metric: str = "g2"
    histogram: bool = True
    reduction: str | None = None
    candidates: int = 0
    rank_space: int = 0
    span_reach: int = 0
    z_threshold: float = float("nan")
    eps_detectable: float = float("nan")
    maf_median: float = float("nan")
    maf_p10: float = float("nan")
    min_cell_median: float = float("nan")
    min_cell_p10: float = float("nan")
    underpowered: bool = False
    underpowered_p10: bool = False
    est_seconds: float = float("nan")
    alpha: float = 0.05
    L: int = 0
    c: int = 1
    M: int = 0
    device: str | None = None
    device_reason: str | None = None

    def topology(self):
        from .topology import Topology
        builder = {"window": Topology.window, "split": Topology.split,
                   "dilated": Topology.dilated}[self.family]
        kw = dict(self.params)
        if "blocks" in kw:
            kw["blocks"] = tuple(kw["blocks"])
        return builder(**kw)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["params"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.params.items()}
        return {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                for k, v in d.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "Profile":
        kw = {k: d[k] for k in _PROFILE_FIELDS if k in d}
        for f in ("z_threshold", "eps_detectable", "maf_median", "maf_p10", "min_cell_median",
                  "min_cell_p10", "est_seconds"):
            if f in kw and kw[f] is None:
                kw[f] = float("nan")
        return cls(**kw)

    @classmethod
    def coerce(cls, obj) -> "Profile":
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, dict):
            return cls.from_dict(obj)
        if isinstance(obj, str):
            return cls.from_dict(json.loads(obj))
        raise TypeError("profile must be a Profile, its dict or JSON form")


@dataclass
class Portfolio:
    """Output of :func:`auto_tune`: ``dataset_summary``, ``ld`` (decay curve),
    ``throughput`` (evaluations/s per k), and named ``profiles``. ``portfolio[name]``
    returns a :class:`Profile`, accepted by ``hgsse.scan(ds, profile=...)``."""

    dataset_summary: dict
    ld: dict
    profiles: list
    budget_seconds: float
    device: str
    metric: str
    throughput: dict
    n_considered: int = 0
    notes: list = field(default_factory=list)
    tune_seconds: float = 0.0
    throughput_by_device: dict = field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.profiles]

    def __getitem__(self, name: str) -> Profile:
        for p in self.profiles:
            if p.name == name:
                return p
        raise KeyError(f"no profile {name!r}; available: {self.names}")

    def __contains__(self, name) -> bool:
        return name in self.names

    def __iter__(self):
        return iter(self.profiles)

    def __len__(self) -> int:
        return len(self.profiles)

    def to_dict(self) -> dict:
        return dict(dataset_summary=self.dataset_summary, ld=self.ld,
                    recommended_profiles=[p.to_dict() for p in self.profiles],
                    budget_seconds=self.budget_seconds, device=self.device,
                    metric=self.metric,
                    throughput={str(k): v for k, v in self.throughput.items()},
                    n_considered=self.n_considered, notes=list(self.notes),
                    tune_seconds=self.tune_seconds,
                    throughput_by_device={d: {str(k): v for k, v in r.items()}
                                          for d, r in self.throughput_by_device.items()})

    def to_json(self, **kwargs) -> str:
        kwargs.setdefault("indent", 2)
        return json.dumps(_finite(self.to_dict()), **kwargs)

    @classmethod
    def from_json(cls, s: str) -> "Portfolio":
        d = json.loads(s)
        return cls(dataset_summary=d["dataset_summary"], ld=d["ld"],
                   profiles=[Profile.from_dict(p) for p in d["recommended_profiles"]],
                   budget_seconds=d["budget_seconds"], device=d["device"], metric=d["metric"],
                   throughput={int(k): v for k, v in d["throughput"].items()},
                   n_considered=d.get("n_considered", 0), notes=d.get("notes", []),
                   tune_seconds=d.get("tune_seconds", 0.0),
                   throughput_by_device={dv: {int(k): v for k, v in r.items()} for dv, r in
                                         d.get("throughput_by_device", {}).items()})

    def summary(self) -> str:
        ds = self.dataset_summary
        lines = [
            f"HGSSE portfolio ({self.device}, metric={self.metric}, budget "
            f"{self.budget_seconds / 60:.3g} min, tuned in {self.tune_seconds:.2f} s)",
            f"  dataset: M={ds['M']} L={ds['L']} c={ds['c']} valid cols={ds['n_valid_cols']} "
            f"alphabet={ds['alphabet']} reduction={ds['reduction']} "
            f"MAF median={ds['maf_median']:.3f} p10={ds['maf_p10']:.3f} "
            f"missing={ds['missing_rate']:.3g}",
            f"  LD decay length: {self.ld['decay_length']}"
            f"{'' if self.ld.get('reached') else ' (background not reached)'}",
            *([f"  throughput (evals/s): " + ", ".join(
                f"k={k}: {v:.3g}" for k, v in sorted(self.throughput.items()))]
              if not self.throughput_by_device else
              [f"  throughput on {dv} (evals/s): " + ", ".join(
                  f"k={k}: {v:.3g}" for k, v in sorted(r.items()))
               for dv, r in self.throughput_by_device.items()]),
            f"  {len(self.profiles)} profiles (Pareto front of {self.n_considered} "
            f"configurations considered):",
            f"    {'name':34s} {'k':>2s} {'candidates':>14s} {'reach':>6s} {'z_C':>6s} "
            f"{'eps':>6s} {'mincell':>8s} {'p10cell':>8s} {'est s':>8s} {'device':>6s}",
        ]
        for p in self.profiles:
            lines.append(
                f"    {p.name:34s} {p.k:2d} {p.candidates:14,d} {p.span_reach:6d} "
                f"{p.z_threshold:6.2f} {p.eps_detectable:6.3f} {p.min_cell_median:8.1f} "
                f"{p.min_cell_p10:8.1f}{'*' if p.underpowered_p10 else ' '}"
                f"{p.est_seconds:8.3g} {p.device or '-':>6s}")
        if any(p.underpowered_p10 for p in self.profiles):
            lines.append("    * expected minimum cell < min_cell at the 10th-percentile MAF")
        for n in self.notes:
            lines.append(f"  note: {n}")
        return "\n".join(lines)

    def print_summary(self) -> None:
        print(self.summary())


def _finite(x):
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, np.generic):
        return _finite(x.item())
    return x


# ---------------------------------------------------------------------------
# auto_tune
# ---------------------------------------------------------------------------
_W_GRID = (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500,
           750, 1000, 1500, 2000)
_SPLIT_SHAPES = {2: [(1, 1)], 3: [(2, 1), (1, 2)], 4: [(2, 2), (3, 1), (1, 3)],
                 5: [(3, 2), (2, 3)], 6: [(3, 3)]}
_INNER_W = (3, 5, 10, 15, 20, 30, 40)


def _candidate_configs(L: int, ks, decay: int, families,
                       split_shapes=None) -> list[tuple[str, int, dict, int]]:
    """(family, k, params, span_reach) on the grid, filtered by the pattern-row limit.
    ``split_shapes``: block shapes for the split family (default: all of _SPLIT_SHAPES)."""
    from .topology import DEFAULT_MAX_PATTERN_ROWS as LIM
    out = []
    Lm = max(L - 1, 1)
    for k in ks:
        if "window" in families:
            for W in _W_GRID:
                if W < k - 1 or W > Lm:
                    continue
                if math.comb(W, k - 1) > LIM:
                    continue
                out.append(("window", k, dict(k=k, W=W, g_max=None), W))
        if "split" in families:
            gmin = max(1, int(decay) + 1)
            if gmin < Lm:
                shapes = _SPLIT_SHAPES.get(k, []) if split_shapes is None else \
                    [s for s in split_shapes if sum(s) == k]
                for shape in shapes:
                    for w in _INNER_W:
                        if w < max(shape) - 1 or w > Lm:
                            continue
                        if max(math.comb(w, b - 1) for b in shape) > LIM:
                            continue
                        out.append(("split", k, dict(blocks=tuple(shape), inner_w=w,
                                                     inner_g_max=None, gap_min=gmin,
                                                     gap_max=None), Lm))
        if "dilated" in families and k >= 3:
            for wl in (5, 10):
                for stride in sorted({max(wl + 1, int(decay) + 1), 50, 100}):
                    for wf in (500, 1000, 2000):
                        if wf > Lm or stride >= wf or stride <= wl:
                            continue
                        n_off = wl + len([m for m in range(stride, wf + 1, stride) if m > wl])
                        if math.comb(n_off, k - 1) > LIM:
                            continue
                        out.append(("dilated", k, dict(k=k, W_local=wl, stride=stride,
                                                       W_far=wf), wf))
    return out


def _profile_name(family: str, k: int, params: dict) -> str:
    if family == "window":
        return f"window_k{k}_W{params['W']}"
    if family == "split":
        b = "plus".join(str(x) for x in params["blocks"])
        return f"split_{b}_w{params['inner_w']}_gap{params['gap_min']}"
    return f"dilated_k{k}_W{params['W_local']}_s{params['stride']}_far{params['W_far']}"


def _pareto(profiles: list) -> list:
    """Non-dominated set: maximise k and span_reach, minimise eps_detectable."""
    keep = []
    for p in profiles:
        dominated = False
        for q in profiles:
            if q is p:
                continue
            ge = (q.k >= p.k and q.span_reach >= p.span_reach and
                  q.eps_detectable <= p.eps_detectable)
            gt = (q.k > p.k or q.span_reach > p.span_reach or
                  q.eps_detectable < p.eps_detectable)
            if ge and gt:
                dominated = True
                break
        if not dominated:
            keep.append(p)
    return keep


def auto_tune(ds, budget_minutes: float = 15.0, device: str = "auto",
              ks: Sequence[int] = (2, 3, 4, 5, 6), *, metric: str = "g2",
              alpha: float = 0.05, min_cell: float = DEFAULT_MIN_CELL,
              families: Sequence[str] = ("window", "split", "dilated"),
              max_lag: int | None = None, n_threads: int | None = None,
              benchmark: bool = True, seed=0, gpu_budget_minutes: float | None = None,
              histogram: bool = True, require_power: bool = True,
              split_shapes: Sequence[Sequence[int]] | None = None,
              duplicates: bool = True) -> Portfolio:
    """Pre-flight auto-tuner (spec §7).

    1. Dataset summary (M, L, c, valid columns, MAF distribution of valid columns, missing).
    2. LD decay (:func:`ld_decay`).
    3. Throughput per k on ``device`` (:func:`throughput`, cached; ``benchmark=False`` uses
       a fixed nominal 2·10⁷ evaluations/s on the CPU and 10⁹ on the GPU, scaled by
       1024/M). ``device="auto"`` (default) calibrates each profile on the device it will
       run on: the CPU rate is always measured; the GPU rate (when CUDA is usable and the
       data are not complete-case) only for orders whose largest configuration is within
       a factor 4 of the size rule :data:`hgsse.scan.AUTO_GPU_MIN_CANDIDATES`; each
       profile then takes the device with the smaller estimate (GPU estimate + 15 ms fixed
       cost; without a benchmark: the size rule) and stores it in ``Profile.device``
       (``hgsse.scan(ds, profile=p)`` runs it there). Complete-case data: CPU only.
    4. Grid of configurations (window W; split shapes with inner_w and ``gap_min`` beyond
       the LD decay length; dilated) for every ``k`` in ``ks``; exact candidate counts via
       ``Topology.count``; power per :func:`power`; estimated seconds = candidates / rate.
    5. Keep configurations within ``budget_minutes`` (per profile) that pass the power
       check (median-MAF expected minimum cell >= ``min_cell``; ``require_power=False``
       keeps them anyway, flagged); per (family, k, block shape) keep the one with the
       largest reach, then the most candidates (coverage); return, per family and block
       shape, the Pareto front over (k ↑, span reach ↑, detectable ε ↓). (Per family
       because a sparse dilated profile would otherwise dominate every dense window of
       smaller reach; per block shape (M8) because 2+2, 1+3 and 3+1 splits look for
       different interactions — before M8 a 2+2 profile was always dominated by the
       1+3 / 3+1 profiles of equal reach, which have fewer candidates.)

    ``split_shapes`` restricts the split family to the given block shapes (e.g.
    ``[(2, 2)]``); by default every shape on the grid is considered.

    To spend the budget on a *set* of scans tested at one family-wise level, use the
    budget allocator :func:`hgsse.allocator.allocate` (M8).

    ``gpu_budget_minutes`` is accepted as an alias of ``budget_minutes``.

    Pre-flight lines in ``dataset_summary`` (and ``notes`` when they warn): the alphabet
    report (:meth:`hgsse.Dataset.alphabet_report`) and, with ``duplicates`` (default), the
    exact duplicate-row fraction (:meth:`hgsse.Dataset.duplicate_report`; one pass over the
    packed matrix), which warns above 5 % and more strongly above 20 % and names
    :func:`hgsse.samples.collapse_duplicates`.
    """
    from .hits import dataset_summary
    from .topology import Topology

    from . import scan_cuda
    from .scan import (AUTO_GPU_OVERHEAD_SECONDS, DEVICES, _auto_threshold,
                       gpu_expected_faster)

    t_start = time.perf_counter()
    if device not in DEVICES:
        raise ValueError(f"unknown device {device!r}; expected one of {DEVICES}")
    if gpu_budget_minutes is not None:
        budget_minutes = gpu_budget_minutes
    budget = float(budget_minutes) * 60.0
    ks = [int(k) for k in ks]
    if any(k < 2 or k > 6 for k in ks):
        raise ValueError("ks must be in [2, 6]")
    M, L, c = int(ds.M), int(ds.L), int(ds.c)
    summ = dataset_summary(ds)
    valid = ds.col_valid.astype(bool)
    maf = np.minimum(ds.col_freq, 1.0 - ds.col_freq)[valid]
    summ["maf_p10"] = float(np.percentile(maf, 10)) if maf.size else float("nan")
    summ["maf_quartiles"] = ([float(x) for x in np.percentile(maf, [25, 50, 75])]
                             if maf.size else [])
    notes = []
    if getattr(ds, "symbol_counts", None) is not None and getattr(ds, "channel_map", None) is not None:
        arep = ds.alphabet_report()           # M7.4 pre-flight alphabet report
        summ["alphabet_report"] = arep.to_dict()
        if arep.warn:
            notes.append("alphabet: " + arep.message)
    if duplicates and hasattr(ds, "duplicate_report"):
        drep = ds.duplicate_report()          # M7.4b pre-flight duplicate-row line
        summ["duplicate_report"] = drep.to_dict()
        if drep.warn:
            notes.append(("duplicates (STRONG WARNING): " if drep.level == "strong"
                          else "duplicates: ") + drep.message)

    ld = ld_decay(ds, max_lag=max_lag, seed=seed)
    summ["linkage_decay_length"] = ld["decay_length"]
    decay = int(ld["decay_length"])

    cc = getattr(ds, "presence", None) is not None
    M_pow = M
    if cc:  # M7.3: complete-case data (CPU only); power from the per-locus present counts
        npres = np.asarray(ds.n_present)[valid.reshape(ds.L, c).any(axis=1)]
        M_pow = int(np.median(npres)) if npres.size else 0
        summ["complete_case"] = True
        summ["n_present_median"] = M_pow
        notes.append("complete-case data: power uses the median per-locus present count "
                     f"({M_pow}), an upper bound on a candidate's complete count; "
                     "throughput is the complete-case CPU rate")
        if device in ("cuda", "auto"):
            notes.append("complete-case counting runs on the CPU only: rates and scans use "
                         "device='cpu'")
            device = "cpu" if device == "cuda" else device
    requested = device
    cuda_ok = requested != "cpu" and not cc and bool(scan_cuda.cuda_usable())
    if requested == "auto" and not cuda_ok:
        auto_reason = "complete_case is CPU-only" if cc else "cuda unavailable"
    else:
        auto_reason = None
    rate_cache: dict = {}

    def rate(dev: str, k: int) -> float:
        key = (dev, k)
        if key not in rate_cache:
            if benchmark:
                rate_cache[key] = throughput(k, M=M, metric=metric, device=dev,
                                             n_threads=n_threads, histogram=histogram,
                                             complete_case=cc and dev == "cpu")
            elif dev == "cuda":
                rate_cache[key] = 1e9 * 1024.0 / max(M, 1)
            else:
                rate_cache[key] = (0.5 if cc else 1.0) * 2e7 * 1024.0 / max(M, 1)
        return rate_cache[key]

    primary = "cpu" if requested == "auto" else requested
    rates = {k: rate(primary, k) for k in ks}

    if split_shapes is not None:
        split_shapes = [tuple(int(b) for b in s) for s in split_shapes]
        if any(len(s) < 2 or len(s) > 3 or min(s) < 1 or sum(s) > 6 for s in split_shapes):
            raise ValueError("split_shapes: 2 or 3 blocks of size >= 1, total order <= 6")
    configs = _candidate_configs(L, ks, decay, set(families), split_shapes)
    counted = []
    for family, k, params, reach in configs:
        try:
            topo = {"window": Topology.window, "split": Topology.split,
                    "dilated": Topology.dilated}[family](**params)
        except ValueError:
            continue
        C = topo.count(L, c)
        if C == 0:
            continue
        try:
            rs = topo.rank_space_size(L, c)
        except OverflowError:
            continue
        counted.append((family, k, params, reach, C, rs))
    # device="auto": measure the GPU only for orders where it can matter
    gpu_ks = set()
    if requested == "auto" and cuda_ok:
        for k in ks:
            cmax = max((x[4] for x in counted if x[1] == k), default=0)
            if cmax >= 0.25 * _auto_threshold(k, histogram):
                gpu_ks.add(k)

    def choose(k: int, C: int) -> tuple[str, float, str]:
        if requested != "auto":
            return requested, C / rate(requested, k), "requested"
        if auto_reason is not None:
            return "cpu", C / rate("cpu", k), auto_reason
        t_cpu = C / rate("cpu", k)
        if benchmark:
            if k not in gpu_ks:
                return "cpu", t_cpu, (f"scan too small for GPU ({C:.3g} candidates; GPU not "
                                      "benchmarked at this order)")
            t_gpu = C / rate("cuda", k) + AUTO_GPU_OVERHEAD_SECONDS
            dev = "cuda" if t_gpu < t_cpu else "cpu"
            return dev, min(t_cpu, t_gpu), (f"tuned: est. {t_gpu:.3g} s on cuda vs "
                                            f"{t_cpu:.3g} s on cpu")
        faster, why = gpu_expected_faster(C, k, M=M, metric=metric, histogram=histogram,
                                          n_threads=n_threads)
        if faster:
            return "cuda", C / rate("cuda", k) + AUTO_GPU_OVERHEAD_SECONDS, why
        return "cpu", t_cpu, why

    feasible = []
    n_considered = 0
    for family, k, params, reach, C, rs in counted:
        n_considered += 1
        pw = power(M_pow, maf, k, C, alpha=alpha, min_cell=min_cell)
        dev, est, dev_reason = choose(k, C)
        if est > budget:
            continue
        if require_power and pw["underpowered"]:
            continue
        params = dict(params)
        if "blocks" in params:
            params["blocks"] = list(params["blocks"])
        feasible.append(Profile(
            name=_profile_name(family, k, params), family=family, k=k, params=params,
            metric=metric, histogram=histogram, reduction=ds.reduction, candidates=int(C),
            rank_space=int(rs), span_reach=int(reach), z_threshold=pw["z_threshold"],
            eps_detectable=pw["eps_detectable"], maf_median=pw["maf_median"],
            maf_p10=pw["maf_p10"], min_cell_median=pw["min_cell_median"],
            min_cell_p10=pw["min_cell_p10"], underpowered=pw["underpowered"],
            underpowered_p10=pw["underpowered_p10"], est_seconds=float(est), alpha=alpha,
            L=L, c=c, M=M, device=dev, device_reason=dev_reason))

    # Deepest affordable configuration per (family, k, block shape).
    best: dict = {}
    for p in feasible:
        key = (p.family, p.k, tuple(p.params.get("blocks", ())))
        cur = best.get(key)
        if cur is None or (p.span_reach, p.candidates) > (cur.span_reach, cur.candidates):
            best[key] = p
    # M8 (spec §17.1 item 6): dominance is judged within (family, block shape): 2+2, 1+3
    # and 3+1 splits look for different interactions and no longer eliminate one another
    front = []
    groups: dict = {}
    for p in best.values():
        groups.setdefault((p.family, tuple(p.params.get("blocks", ()))), []).append(p)
    for fam in families:
        for key in sorted(g for g in groups if g[0] == fam):
            front += _pareto(groups[key])
    front.sort(key=lambda p: (-p.k, p.family, -p.span_reach, p.name))

    if not front:
        notes.append("no configuration passes the power check within the budget; "
                     "consider a smaller k, a larger budget or require_power=False")
    under_k = [k for k in ks if expected_min_cell(M_pow, summ["maf_median"] or 0.0, k) < min_cell]
    if under_k:
        notes.append(f"orders {under_k} are underpowered at the median MAF "
                     f"(expected minimum cell < {min_cell})")
    if c > 1 and ds.alphabet.size > 2:
        notes.append("multi-channel (onehot) encoding: complement channels of biallelic "
                     "sites duplicate tests; reduction='major_minor' is lossless there")
    by_dev: dict = {}
    for (dv, k), r in sorted(rate_cache.items()):
        by_dev.setdefault(dv, {})[k] = r
    if requested == "auto" and auto_reason is not None:
        notes.append(f"device='auto': {auto_reason}; every profile runs on the CPU")
    return Portfolio(dataset_summary=summ, ld=ld, profiles=front, budget_seconds=budget,
                     device=requested, metric=metric, throughput=rates,
                     n_considered=n_considered, notes=notes,
                     tune_seconds=time.perf_counter() - t_start,
                     throughput_by_device=by_dev)
