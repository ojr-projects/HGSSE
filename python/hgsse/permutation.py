"""Westfall–Young permutation threshold for group contrasts (M19, Phase 1: a Python driver).

``hgsse.scan(ds, topology, contrast=labels, fwer="permutation", n_perm=1000, perm_seed=0)``
runs the ordinary contrast scan, then re-scans the same data ``n_perm`` times with the group
labels permuted (within strata when ``strata=`` is given) and records each permutation's
family minimum p-value. The single-step min-P adjusted p-value of a hit with statistic p is

    p_wy = (1 + #{b : m_b <= p}) / (n_perm + 1),

so it is never 0 and is a valid permutation p-value at every ``n_perm``. Nothing in the C++
engine changes: every permutation is one ordinary ``scan_bits`` call plus the exact p of its
top hits (docs/investigations/westfall_young.md; docs/STATISTICS.md "Permutation threshold").

**Per-candidate statistic.** With ``exact_p=True`` (default) the exact conditional contrast
p (``log10_p_exact``); a candidate whose exact p is capped (NaN; three or more groups beyond
the work cap) uses its asymptotic p instead, the same rule in the observed scan and in every
permutation. With ``exact_p=False`` the asymptotic p (``log10_p``).

**Screening depth (``wy_depth``).** The scan ranks by ``g2_contrast``; the exact p is not
monotone in it, so the family minimum of the exact p could sit anywhere. The driver
therefore defines the family statistic as the minimum over the ``wy_depth`` best candidates
by ``g2_contrast`` (ties by candidate rank: the engine's exact top-K order), and applies the
*same* rule to the observed data and to every permutation. The permutation law of that
statistic is exact under label exchangeability, so the threshold is valid by construction
whatever ``wy_depth`` is ("certified"); what ``wy_depth`` controls is how close the screened
statistic is to the full-family exact min-P (power, not validity). Observed hits ranked at or
beyond ``wy_depth`` are outside the screened family: their ``log10_p_wy`` is NaN. Two groups
with the asymptotic p need no screen (p is monotone in the score); the depth is then exact
at any value. A per-run diagnostic records the rank of each permutation's minimiser and
warns (:class:`WYDepthWarning`) when, among the permutations that set the threshold, the
minimiser sits in the last 20 % of the buffer: the screened statistic is then probably
truncating the full-family minimum and a larger ``wy_depth`` would give more power.
"""

from __future__ import annotations

import logging
import math
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

__all__ = ["FWER_MODES", "DEFAULT_N_PERM", "DEFAULT_WY_DEPTH", "WYResult", "WYDepthWarning",
           "permutation_indices", "check_fwer"]

log = logging.getLogger("hgsse.permutation")

#: Accepted ``scan(fwer=...)`` values (None: no permutation threshold, the default).
FWER_MODES = (None, "permutation")
#: Default number of permutations.
DEFAULT_N_PERM = 1000
#: Default screening depth: candidates per permutation (best ``g2_contrast``) whose exact p is
#: computed. The investigation never saw the minimiser deeper than rank 8 at depth 30.
DEFAULT_WY_DEPTH = 50
#: Last share of the buffer that counts as "near the retention boundary".
BOUNDARY_SHARE = 0.2
#: Permutations whose minimum lies at or below this quantile of the minima are the ones that
#: set the threshold for alpha <= this value; the boundary check looks at them.
BOUNDARY_QUANTILE = 0.1


class WYDepthWarning(UserWarning):
    """Among the permutations that set the WY threshold, the exact-p minimiser sat near the
    end of the ``wy_depth`` buffer: the screened statistic probably differs from the
    full-family minimum (valid, but a larger ``wy_depth`` may be more powerful)."""


def check_fwer(fwer, *, contrast, n_perm, perm_seed, wy_depth) -> tuple | None:
    """Validate the ``scan(fwer=...)`` arguments before scanning. Returns
    ``(n_perm, perm_seed, wy_depth)`` with defaults filled, or None when ``fwer`` is None."""
    if fwer not in FWER_MODES:
        raise ValueError(f"fwer must be one of {FWER_MODES}, got {fwer!r}")
    if fwer is None:
        if n_perm is not None or perm_seed is not None or wy_depth is not None:
            raise ValueError("n_perm / perm_seed / wy_depth need fwer='permutation'")
        return None
    if contrast is None:
        raise ValueError(
            "fwer='permutation' needs contrast=labels: the Westfall-Young threshold permutes "
            "the group labels, and without a tested label nothing is exchangeable under the "
            "k-way null of a plain g2 scan (permuting rows per site destroys the (k-1)-way "
            "margins the test conditions on and tests a different null; strata= alone is a "
            "nuisance label, not a tested one). For plain g2 use tarone='full' "
            "(docs/STATISTICS.md, 'Permutation threshold')")
    B = DEFAULT_N_PERM if n_perm is None else n_perm
    if isinstance(B, bool) or int(B) != B or int(B) < 1:
        raise ValueError(f"n_perm must be a positive integer, got {n_perm!r}")
    seed = 0 if perm_seed is None else perm_seed
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError(f"perm_seed must be a non-negative integer, got {perm_seed!r}")
    depth = DEFAULT_WY_DEPTH if wy_depth is None else wy_depth
    if isinstance(depth, bool) or int(depth) != depth or int(depth) < 1:
        raise ValueError(f"wy_depth must be a positive integer, got {wy_depth!r}")
    return int(B), int(seed), int(depth)


def permutation_indices(M: int, n_perm: int, seed: int, strata_codes=None):
    """Yield ``n_perm`` permutations of ``range(M)`` (index arrays: permuted label of sample
    i = ``labels[idx[i]]``), within strata when ``strata_codes`` is given. Permutation b
    uses its own stream ``SeedSequence(seed).spawn(n_perm)[b]`` (PCG64), so the sequence
    depends only on (M, n_perm, seed, strata) — never on thread count or device."""
    from .strata import permute_within
    children = np.random.SeedSequence(int(seed)).spawn(int(n_perm))
    codes = None if strata_codes is None else np.asarray(strata_codes)
    for ch in children:
        rng = np.random.Generator(np.random.PCG64(ch))
        yield rng.permutation(int(M)) if codes is None else permute_within(codes, rng)


def _stat_log10(ca: dict, exact: bool) -> np.ndarray:
    """Per-candidate log10 statistic from a contrast annotation (see module docstring)."""
    lp = np.asarray(ca["log10_p_contrast"], dtype=np.float64)
    if not exact:
        return lp
    le = np.asarray(ca["log10_p_exact"], dtype=np.float64)
    return np.where(np.isfinite(le), le, lp)


@dataclass
class WYResult:
    """Westfall–Young permutation threshold of a contrast scan (``ScanResult.wy``).

    n_perm, seed, depth : permutations, ``perm_seed`` and ``wy_depth``
    statistic : "exact_minP" (exact p, asymptotic for capped candidates) or "asymptotic_minP"
        (the asymptotic p; for two groups the same as maxT on ``g2_contrast``)
    within_strata : labels were permuted within the scan's strata
    min_log10_p : (n_perm,) each permutation's family minimum (log10 p; 0 when empty)
    minimiser_rank : (n_perm,) 0-based score rank of the minimiser in its buffer (-1: empty)
    exhausted : (n_perm,) the buffer held every candidate of the permuted scan
    log10_p_stat : (n,) the observed hits' statistic (NaN at rank >= depth)
    log10_p_wy : (n,) single-step min-P adjusted p, (1 + #{m_b <= p}) / (n_perm + 1)
    n_tests_bonf : Bonferroni count of the same statistic (n_testable for exact,
        n_evaluated for asymptotic), for the loosening ratio
    """

    n_perm: int
    seed: int
    depth: int
    statistic: str
    within_strata: bool
    min_log10_p: np.ndarray
    minimiser_rank: np.ndarray
    exhausted: np.ndarray
    log10_p_stat: np.ndarray
    log10_p_wy: np.ndarray
    n_tests_bonf: int
    n_groups: int
    certified_depth: bool
    device: str
    device_reason: str | None
    seconds: float
    seconds_per_perm_median: float
    est_seconds_upfront: float
    boundary: dict = field(default_factory=dict)

    # -- thresholds ------------------------------------------------------------
    def _allowed(self, alpha: float) -> int:
        a = float(alpha)
        if not (0.0 < a <= 1.0):
            raise ValueError("alpha must be in (0, 1]")
        # p_wy <= alpha  <=>  #{m_b <= p} <= alpha (B + 1) - 1  (1e-9: float slack)
        return int(math.floor(a * (self.n_perm + 1) - 1 + 1e-9))

    def threshold(self, alpha: float = 0.05) -> float:
        """log10 cutoff t such that ``log10_p_stat <= t`` exactly when
        ``log10_p_wy <= log10(alpha)``. ``-inf`` when ``n_perm`` is too small for any
        rejection at ``alpha`` (``alpha (n_perm + 1) < 1``), ``+inf`` for alpha = 1."""
        r = self._allowed(alpha)
        if r < 0:
            return -math.inf
        if r >= self.n_perm:
            return math.inf
        m = np.sort(self.min_log10_p)
        return float(np.nextafter(m[r], -np.inf))

    def threshold_ci(self, alpha: float = 0.05, level: float = 0.95) -> tuple[float, float]:
        """Distribution-free Monte Carlo interval of the threshold (binomial order statistics
        of the permutation minima around the alpha quantile)."""
        from scipy import stats
        m = np.sort(self.min_log10_p)
        B = m.size
        lo_r = int(stats.binom.ppf((1 - level) / 2, B, alpha))
        hi_r = int(stats.binom.ppf(1 - (1 - level) / 2, B, alpha))
        return float(m[max(lo_r - 1, 0)]), float(m[min(hi_r, B - 1)])

    def adjust(self, log10_p) -> np.ndarray:
        """log10 single-step adjusted p of arbitrary statistic values (NaN stays NaN)."""
        x = np.asarray(log10_p, dtype=np.float64)
        m = np.sort(self.min_log10_p)
        cnt = np.searchsorted(m, np.where(np.isnan(x), 0.0, x), side="right")
        out = np.log10((1.0 + cnt) / (self.n_perm + 1.0))
        return np.where(np.isnan(x), np.nan, out)

    def fold_vs_bonferroni(self, alpha: float = 0.05) -> float:
        """Per-test threshold ratio t_WY / (alpha / n_tests_bonf) (> 1: WY is looser)."""
        t = self.threshold(alpha)
        if not math.isfinite(t):
            return 0.0 if t < 0 else math.inf
        return float(10 ** (t - math.log10(alpha / max(self.n_tests_bonf, 1))))

    def describe(self, alpha: float = 0.05) -> dict:
        t = self.threshold(alpha)
        lo, hi = self.threshold_ci(alpha) if self.n_perm >= 2 else (t, t)
        return dict(
            method="Westfall-Young single-step min-P, label permutation"
                   + (" within strata" if self.within_strata else ""),
            n_perm=int(self.n_perm), seed=int(self.seed), depth=int(self.depth),
            statistic=self.statistic, n_groups=int(self.n_groups),
            convention="p_wy = (1 + #{b: m_b <= p}) / (n_perm + 1)",
            screen=("family minimum over the depth best candidates by g2_contrast, same rule "
                    "in the observed scan and every permutation; hits ranked >= depth get "
                    "NaN"),
            certified_depth=bool(self.certified_depth),
            alpha=float(alpha), log10_threshold=t, log10_threshold_ci95=[lo, hi],
            n_tests_bonf=int(self.n_tests_bonf),
            fold_vs_bonferroni=self.fold_vs_bonferroni(alpha),
            min_log10_p=[float(x) for x in self.min_log10_p],
            minimiser_rank=[int(x) for x in self.minimiser_rank],
            n_exhausted=int(np.sum(self.exhausted)),
            boundary=dict(self.boundary),
            device=self.device, device_reason=self.device_reason,
            seconds=float(self.seconds),
            seconds_per_perm_median=float(self.seconds_per_perm_median),
            est_seconds_upfront=float(self.est_seconds_upfront))


def _boundary_check(minima, ranks, exhausted, depth: int, certified: bool) -> dict:
    """Ranks of the minimisers relative to the end of the buffer (see module docstring)."""
    zone = max(0, depth - max(1, int(math.ceil(BOUNDARY_SHARE * depth))))
    real = (ranks >= 0) & ~exhausted
    near = real & (ranks >= zone)
    q = float(np.quantile(minima, BOUNDARY_QUANTILE)) if minima.size else 0.0
    low = minima <= q
    out = dict(zone_start=int(zone), quantile=BOUNDARY_QUANTILE,
               max_rank=int(ranks.max()) if ranks.size else -1,
               n_near=int(np.sum(near)), n_near_low=int(np.sum(near & low)),
               n_low=int(np.sum(low)), flagged=False)
    out["flagged"] = (not certified) and out["n_near_low"] > 0
    return out


def run(res, ds, topo, *, labels, strata, sample_ss, exact: bool, n_perm: int, seed: int,
        depth: int, device_requested: str, n_threads, path: str, presence, min_complete,
        preferred=None) -> WYResult:
    """The permutation driver behind ``scan(..., fwer="permutation")`` (module docstring).
    ``res`` is the observed :class:`hgsse.scan.ScanResult`; ``labels`` / ``strata`` the
    ``contrast=`` / ``strata=`` arguments; ``sample_ss`` the observed ContrastStrata."""
    from .contrast import build_contrast
    from .hits import _annotate_contrast
    from .scan import _resolve_device, scan_bits
    from .strata import _labels_of, encode_labels

    M = int(ds.bits.M)
    y = np.asarray(_labels_of(labels))
    scodes = None
    if strata is not None:
        scodes, _ = encode_labels(_labels_of(strata), M)
    G = int(sample_ss.n_groups)
    certified = (not exact) and G == 2   # asymptotic p monotone in the score

    # observed statistic of the retained hits within the screen
    n_obs = len(res.hits)
    stat_obs = np.full(n_obs, np.nan)
    m_obs = min(n_obs, depth)
    if m_obs:
        cols = np.asarray(res.hits.columns, dtype=np.int64)[:m_obs]
        ca = _annotate_contrast(sample_ss, ds, cols, exact=exact, n_threads=n_threads)
        stat_obs[:m_obs] = _stat_log10(ca, exact)

    # plan once: the device for the permutation scans (no histogram: they need none)
    if device_requested == "auto":
        dev, dev_reason = _resolve_device(
            "auto", bits=ds.bits, c=ds.c, topology=topo, metric="g2", histogram=False,
            n_threads=n_threads, path=path, g2_bound_skip=True, strata=None,
            sample_strata=sample_ss, presence=presence, preferred=preferred, stacklevel=5)
    else:
        dev, dev_reason = device_requested, "requested"

    est = float(getattr(res, "wall_seconds", 0.0) or 0.0) * n_perm
    log.info("fwer='permutation': %d permutations on %s; estimated %.1f s (observed scan "
             "time x n_perm)", n_perm, dev, est)

    bkw = dict(strata=strata, min_group_size=int(sample_ss.min_group_size),
               reference=sample_ss.reference, n_threads=n_threads)
    if strata is not None:
        bkw["min_stratum_size"] = int(sample_ss.min_stratum_size)
    skw = {}
    if presence is not None:
        skw = dict(presence=presence, min_complete=min_complete)
    minima = np.zeros(n_perm)
    ranks = np.full(n_perm, -1, dtype=np.int64)
    exhausted = np.zeros(n_perm, dtype=bool)
    secs = np.zeros(n_perm)
    t_all = time.perf_counter()
    with warnings.catch_warnings():
        # build_contrast repeats the observed scan's left-out-strata warning per permutation
        warnings.filterwarnings("ignore", message="contrast:", category=UserWarning)
        for b, idx in enumerate(permutation_indices(M, n_perm, seed, scodes)):
            t0 = time.perf_counter()
            cs = build_contrast(y[idx], ds.bits, stacklevel=2, **bkw)
            r = scan_bits(ds.bits, ds.c, ds.col_valid, topo, metric="g2", top_k=depth,
                          histogram=False, device=dev, n_threads=n_threads, path=path,
                          sample_strata=cs, strata_score="contrast", **skw)
            n = len(r.hits)
            exhausted[b] = not bool(r.truncated)
            if n:
                ca = _annotate_contrast(cs, ds, np.asarray(r.hits.columns, dtype=np.int64),
                                        exact=exact, n_threads=n_threads)
                st = _stat_log10(ca, exact)
                i = int(np.argmin(st))
                minima[b] = min(float(st[i]), 0.0)
                ranks[b] = i
            secs[b] = time.perf_counter() - t0
            if b == 0 and n_perm > 1:
                log.info("fwer='permutation': first permutation %.3f s; estimated %.1f s total",
                         secs[0], secs[0] * n_perm)
            elif n_perm >= 10 and (b + 1) % max(1, n_perm // 10) == 0:
                log.info("fwer='permutation': %d / %d permutations, %.1f s", b + 1, n_perm,
                         time.perf_counter() - t_all)
    total = time.perf_counter() - t_all

    n_bonf = int(res.n_testable) if exact else int(res.n_evaluated)
    bnd = _boundary_check(minima, ranks, exhausted, depth, certified)
    out = WYResult(n_perm=n_perm, seed=seed, depth=depth,
                   statistic="exact_minP" if exact else "asymptotic_minP",
                   within_strata=strata is not None, min_log10_p=minima,
                   minimiser_rank=ranks, exhausted=exhausted, log10_p_stat=stat_obs,
                   log10_p_wy=np.zeros(0), n_tests_bonf=n_bonf, n_groups=G,
                   certified_depth=certified, device=str(dev), device_reason=dev_reason,
                   seconds=total, seconds_per_perm_median=float(np.median(secs)),
                   est_seconds_upfront=est, boundary=bnd)
    out.log10_p_wy = out.adjust(stat_obs)
    if bnd["flagged"]:
        from .scan import _warn_user
        _warn_user(f"fwer='permutation': in {bnd['n_near_low']} of the {bnd['n_low']} "
                   f"permutations that set the threshold the exact-p minimiser sat at score "
                   f"rank >= {bnd['zone_start']} of wy_depth={depth} (max rank "
                   f"{bnd['max_rank']}). The threshold is valid for the screened statistic, "
                   "but a larger wy_depth may find smaller permutation minima and gain power "
                   "for hits outside the screen; see docs/STATISTICS.md 'Permutation "
                   "threshold'", WYDepthWarning, 5)
    return out


def attach(res, wy: WYResult) -> None:
    """Store ``wy`` on the result and, for annotated hits, add ``log10_p_wy`` and
    ``meta["wy"]``."""
    res.wy = wy
    h = res.hits
    if hasattr(h, "data") and hasattr(h, "meta"):
        from .hits import _clean
        h.data["log10_p_wy"] = wy.log10_p_wy
        h.meta["wy"] = _clean(wy.describe())
