"""Shared helpers for the Westfall-Young investigation (prototype on the public API).

Nothing here changes the engine: every permutation is a fresh ``hgsse.scan`` call.

Conventions
-----------
* p-values are handled as log10 p throughout.
* "min p" of one (permuted) dataset is the smallest p over the whole family:
  - asymptotic: the chi2_1 p of the top-ranked hit (p is monotone in the 1-df statistic,
    so the top hit by G2 carries the family minimum exactly);
  - exact: the smallest exact conditional p among the ``top_k`` retained hits (exact p is
    not monotone in G2, so this is an upper bound on the family minimum; the M10 audit
    found top_k >= 2x the significant count sufficient for the significant set; under
    permutation nulls the minimum is almost always among the first few hits; we record
    the rank of the minimiser to show how deep it sits).
* The Westfall-Young threshold at level alpha from J permutation minima is the FastWY rule
  (FastCMH ``compute_corrected_significance_threshold``; LAMP ``adjustedThreshold``):
  the floor(alpha*J)-th smallest minimum, stepped down past ties so that the count of
  minima <= threshold is at most floor(alpha*J).
"""
from __future__ import annotations

import contextlib
import io
import math
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, os.path.join(REPO, "validation"))

import hgsse  # noqa: E402

RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)
ALPHA = 0.05
THREADS = 6


@contextlib.contextmanager
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(io.StringIO()):
            yield


def scan_minp(ds, topo, *, contrast=None, strata=None, top_k=50, device="cpu",
              threads=THREADS, tarone=None, exact=True, reference=None):
    """One scan; returns the family minima and the counts."""
    kw = dict(top_k=int(top_k), device=device, n_threads=threads, exact_p=exact,
              annotate=True)
    if contrast is not None:
        kw["contrast"] = np.asarray(contrast)
        if reference is not None:
            kw["reference"] = reference
    if strata is not None:
        kw["strata"] = np.asarray(strata)
    if tarone:
        kw["tarone"] = "full"
        kw["tarone_alpha"] = float(tarone)
    t0 = time.perf_counter()
    with quiet():
        r = hgsse.scan(ds, topo, metric="g2", **kw)
    dt = time.perf_counter() - t0
    h = r.hits
    out = dict(n_evaluated=int(r.n_evaluated), n_testable=int(r.n_testable), secs=dt,
               engine_secs=float(getattr(r, "seconds", float("nan"))), device=r.device)
    if len(h) == 0:
        out.update(min_log10_p=0.0, min_log10_p_exact=0.0, rank_exact=-1)
    else:
        lp = np.asarray(h.log10_p, float)
        out["min_log10_p"] = float(np.nanmin(lp))
        if exact:
            le = np.asarray(h.log10_p_exact, float)
            le = np.where(np.isnan(le), lp, le)
            i = int(np.argmin(le))
            out["min_log10_p_exact"] = float(le[i])
            out["rank_exact"] = i
    if tarone:
        out["n_testable_tarone"] = int(r.n_testable_tarone)
    return out, r


def wy_threshold(minp_log10, alpha=ALPHA):
    """FastWY rule on log10 minima. Returns (log10 threshold, idx) or (-inf, -1)."""
    m = np.sort(np.asarray(minp_log10, float))
    J = m.size
    idx = int(math.floor(alpha * J)) - 1
    if idx < 0:
        return -math.inf, -1
    t = m[idx]
    if idx + 1 < J and m[idx + 1] == t:
        while idx >= 0 and m[idx] == t:
            idx -= 1
        t = m[idx] if idx >= 0 else -math.inf
    return float(t), idx


def wy_threshold_ci(minp_log10, alpha=ALPHA, level=0.95):
    """Distribution-free order-statistic interval for the alpha quantile of the
    permutation min-p law (binomial ranks)."""
    from scipy import stats
    m = np.sort(np.asarray(minp_log10, float))
    J = m.size
    lo_r = int(stats.binom.ppf((1 - level) / 2, J, alpha))          # 0-based-ish ranks
    hi_r = int(stats.binom.ppf(1 - (1 - level) / 2, J, alpha))
    lo = m[max(lo_r - 1, 0)]
    hi = m[min(hi_r, J - 1)]
    return float(lo), float(hi)


def summarize(minp_log10, n_bonf, alpha=ALPHA, n_tarone=None):
    """Thresholds (log10) and loosening ratios (decades and fold)."""
    t, _ = wy_threshold(minp_log10, alpha)
    lo, hi = wy_threshold_ci(minp_log10, alpha)
    b = math.log10(alpha / n_bonf)
    d = dict(J=int(len(minp_log10)), log10_t_wy=t, log10_t_wy_lo=lo, log10_t_wy_hi=hi,
             log10_t_bonf=b, n_bonf=int(n_bonf),
             fold_vs_bonf=10 ** (t - b), fold_vs_bonf_lo=10 ** (lo - b),
             fold_vs_bonf_hi=10 ** (hi - b),
             m_eff=alpha / 10 ** t if math.isfinite(t) else float("nan"))
    if n_tarone:
        tt = math.log10(alpha / n_tarone)
        d.update(log10_t_tarone=tt, n_tarone=int(n_tarone), fold_vs_tarone=10 ** (t - tt),
                 fold_vs_tarone_lo=10 ** (lo - tt), fold_vs_tarone_hi=10 ** (hi - tt))
    return d


def permute_within(labels, strata, rng):
    """Permutation of ``labels`` within each stratum (all rows when strata is None)."""
    labels = np.asarray(labels)
    if strata is None:
        return labels[rng.permutation(labels.size)]
    out = labels.copy()
    strata = np.asarray(strata)
    for s in np.unique(strata):
        ix = np.flatnonzero(strata == s)
        out[ix] = labels[ix[rng.permutation(ix.size)]]
    return out


def gpu_busy():
    import subprocess
    r = subprocess.run(["pgrep", "-af", "yeast_k3.py|binding_k34"], capture_output=True,
                       text=True)
    lines = [ln for ln in r.stdout.splitlines() if "pgrep" not in ln]
    return bool(lines)


def jdump(path, obj):
    import json

    def conv(x):
        if isinstance(x, dict):
            return {str(k): conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, np.ndarray):
            return conv(x.tolist())
        if isinstance(x, float) and not math.isfinite(x):
            return str(x)
        return x
    with open(path, "w") as f:
        json.dump(conv(obj), f, indent=1)
