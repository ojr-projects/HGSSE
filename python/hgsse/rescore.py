"""Two-stage hook (spec §15.3): fast scan, then a model-based correction on the survivors.

The engine counts samples; it cannot fit models with continuous covariates, sample
weights, kinship or a phylogeny.  The two-stage pattern keeps the exhaustive search fast
and moves such corrections to the (few) candidates that survive it:

1. scan (with or without strata) and keep a generous top list, e.g. every candidate with
   ``log10_p_bonf <= 0`` (``scan(..., max_log10_p_bonf=0.0)``) or the top 10⁴;
2. :func:`rescore` the survivors with a user function that sees their sample-level values
   and any sample-level data (covariates, weights, ...), and returns replacement
   statistics and p-values;
3. declare hits on the rescored p-values with Bonferroni over **all** candidates of the
   scan (``n_evaluated``), not over the survivors.

Validity: the declared set is a subset of ``{candidates whose rescored p <= α / n}``, so
the family-wise error rate is at most ``α`` whenever the rescored p-value is valid for each
null candidate, whatever the first stage kept (stage 1 only removes candidates).  What
stage 1 costs is power: a true interaction that the first-stage statistic misses
(confounding that *masks* it) is never rescored, so keep the first-stage list generous.

The extension point is a callable ``fn(batch) -> dict``: ``batch`` is a
:class:`RescoreBatch` (survivor columns, loci, pooled tables, their sample values in the
original sample order, the scan's strata, and the ``data`` you pass); the dict holds
``"log10_p"`` (required, one value per survivor; NaN = not rescored) and any other
per-survivor arrays (statistics, effects, flags), which become ``{name}_*`` columns.

:func:`logistic_kway` is the worked example: the k-way term tested with continuous
covariates (e.g. principal components) by logistic regression, NumPy/SciPy only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

__all__ = ["RescoreBatch", "rescore", "logistic_kway"]

_LN10 = math.log(10.0)


@dataclass
class RescoreBatch:
    """What a rescoring function receives (survivors = the rescored rows).

    columns, loci : (n, k) int64 survivor columns / loci
    rows : (n,) int64 row of each survivor in the hit table
    table : (n, 2^k) int64 pooled cell tables (cell bit j = value at site j), or None
    values : (M, U) uint8 0/1 values of the U distinct survivor columns, original sample
        order; ``index`` (n, k) maps each survivor site to its column of ``values``
    strata : (M,) int stratum code per sample of the scan (None without strata)
    data : the ``data`` passed to :func:`rescore` (covariates, weights, ...), untouched
    hits : the full hit table (read-only)
    """

    columns: np.ndarray
    loci: np.ndarray
    rows: np.ndarray
    table: np.ndarray | None
    values: np.ndarray
    index: np.ndarray
    strata: np.ndarray | None
    data: object
    hits: object = field(repr=False, default=None)

    def __len__(self) -> int:
        return int(self.columns.shape[0])

    @property
    def k(self) -> int:
        return int(self.columns.shape[1])

    @property
    def M(self) -> int:
        return int(self.values.shape[0])

    def sample_values(self, i: int) -> np.ndarray:
        """(M, k) uint8 values of survivor ``i`` (site order of ``columns[i]``)."""
        return self.values[:, self.index[i]]


def _rows_of(n: int, rows) -> np.ndarray:
    if rows is None:
        return np.arange(n, dtype=np.int64)
    r = np.asarray(rows)
    if r.dtype == bool:
        if r.shape[0] != n:
            raise ValueError("a boolean rows mask must have one entry per hit")
        return np.flatnonzero(r).astype(np.int64)
    r = r.astype(np.int64).reshape(-1)
    if r.size and (r.min() < 0 or r.max() >= n):
        raise ValueError("rows out of range")
    return r


def rescore(hits, ds, fn, *, name: str = "rescore", data=None, rows=None,
            n_tests: int | None = None, batch_size: int = 4096) -> dict:
    """Rescore (a subset of) annotated hits with a user function (the two-stage hook).

    hits : :class:`hgsse.hits.Hits` (from ``hgsse.scan``) or a ``ScanResult``
    ds : the scanned :class:`hgsse.Dataset` (supplies the sample values)
    fn : callable ``fn(batch: RescoreBatch) -> dict``; the dict must contain ``"log10_p"``
        (n,) and may contain other (n,) arrays.  Called once per batch of at most
        ``batch_size`` survivors.
    name : column prefix; adds ``{name}_log10_p``, ``{name}_log10_p_bonf`` (Bonferroni over
        ``n_tests``, default the scan's ``n_evaluated``: valid for the two-stage procedure,
        see the module docstring) and ``{name}_<key>`` for every other returned key.  Rows
        not rescored hold NaN (False / -1 for boolean / integer columns).
    data : passed to ``fn`` as ``batch.data`` (e.g. ``{"covariates": pcs}``)
    rows : boolean mask or indices of the hits to rescore (default all), e.g.
        ``hits.log10_p_bonf <= 0``
    Returns the dict of added columns (also stored in ``hits.data``; a summary in
    ``hits.meta["rescore"][name]``).
    """
    import time

    from .hits import _clean
    from .strata import unpack_columns

    t0 = time.perf_counter()
    if hasattr(hits, "hits") and hasattr(hits, "n_evaluated"):   # a ScanResult
        hits = hits.hits
    if not hasattr(hits, "data"):
        raise TypeError("rescore needs annotated Hits (hgsse.scan(ds, ...) annotates them)")
    n = len(hits)
    k = hits.k
    rw = _rows_of(n, rows)
    if n_tests is None:
        n_tests = hits.meta.get("n_evaluated") or n
    cols_all = np.asarray(hits.columns, dtype=np.int64).reshape(n, k)
    loci_all = np.asarray(hits.loci, dtype=np.int64).reshape(n, k)
    tab_all = hits.data.get("table")
    ss = getattr(hits, "_sample_strata", None)
    strata_codes = None if ss is None else np.asarray(ss.codes)
    out_parts: dict[str, list] = {}
    for a in range(0, rw.size, max(1, int(batch_size))):
        r = rw[a:a + batch_size]
        cols = cols_all[r]
        uniq, inv = np.unique(cols, return_inverse=True)
        batch = RescoreBatch(columns=cols, loci=loci_all[r], rows=r,
                             table=None if tab_all is None else np.asarray(tab_all)[r],
                             values=unpack_columns(ds, uniq),
                             index=inv.reshape(cols.shape).astype(np.int64),
                             strata=strata_codes, data=data, hits=hits)
        res = fn(batch)
        if not isinstance(res, dict) or "log10_p" not in res:
            raise ValueError("the rescoring function must return a dict with 'log10_p'")
        for key, v in res.items():
            v = np.asarray(v)
            if v.shape[:1] != (r.size,):
                raise ValueError(f"returned {key!r} has shape {v.shape}, expected "
                                 f"({r.size}, ...)")
            out_parts.setdefault(key, []).append(v)
    added = {}
    for key, parts in out_parts.items():
        v = np.concatenate(parts) if parts else np.zeros(0)
        if v.dtype == bool:
            full = np.zeros((n,) + v.shape[1:], bool)
        elif v.dtype.kind in "iu":
            full = np.full((n,) + v.shape[1:], -1, np.int64)
        else:
            full = np.full((n,) + v.shape[1:], np.nan)
        full[rw] = v
        added[f"{name}_{key}"] = full
    if f"{name}_log10_p" not in added:
        added[f"{name}_log10_p"] = np.full(n, np.nan)
    from .calibrate import bonferroni_log10
    lp = added[f"{name}_log10_p"].astype(np.float64)
    with np.errstate(invalid="ignore"):
        added[f"{name}_log10_p_bonf"] = np.where(np.isfinite(lp),
                                                 bonferroni_log10(np.nan_to_num(lp), n_tests),
                                                 np.nan)
    hits.data.update(added)
    meta = hits.meta.setdefault("rescore", {})
    meta[name] = _clean(dict(
        n_rescored=int(rw.size), n_tests=int(n_tests), function=getattr(fn, "__name__",
                                                                         repr(fn)),
        params=getattr(fn, "params", None),
        n_bonferroni_05=int(np.nansum(added[f"{name}_log10_p_bonf"] <= math.log10(0.05))),
        seconds=time.perf_counter() - t0,
        rule="Bonferroni over n_tests (all scanned candidates): valid for the two-stage "
             "procedure because only survivors can be declared"))
    return added


# ---------------------------------------------------------------------------------------
# Worked example: k-way term with continuous covariates (logistic regression)
# ---------------------------------------------------------------------------------------
def _subset_products(V: np.ndarray, sites) -> list[tuple[tuple, np.ndarray]]:
    """[(T, prod_{j in T} V[..., j])] for every subset T of ``sites`` (T = () gives ones),
    ordered by size then lexicographically.  V: (..., k)."""
    from itertools import combinations

    out = []
    for r in range(len(sites) + 1):
        for T in combinations(sites, r):
            if T:
                p = np.prod(V[..., list(T)], axis=-1)
            else:
                p = np.ones(V.shape[:-1])
            out.append((T, p))
    return out


def _batched_logistic(X: np.ndarray, y: np.ndarray, *, max_iter: int, tol: float,
                      ridge: float):
    """Newton–Raphson logistic regression for a batch: X (B, M, p), y (B, M).  Returns
    (beta (B, p), deviance (B,), cov (B, p, p), converged (B,)).  A small ridge
    (``ridge * M`` on the diagonal, intercept included) keeps separated fits finite."""
    B, M, p = X.shape
    beta = np.zeros((B, p))
    dev_old = np.full(B, np.inf)
    conv = np.zeros(B, bool)
    lam = ridge * M
    I = np.eye(p)
    XT = np.transpose(X, (0, 2, 1))
    for _ in range(int(max_iter)):
        eta = np.einsum("bmp,bp->bm", X, beta)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1.0 - mu), 1e-12, None)
        g = np.einsum("bpm,bm->bp", XT, y - mu) - lam * beta
        H = XT @ (X * w[:, :, None]) + lam * I
        try:
            step = np.linalg.solve(H, g[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            step = np.einsum("bpq,bq->bp", np.linalg.pinv(H), g)
        beta = beta + np.where(conv[:, None], 0.0, step)
        eta = np.einsum("bmp,bp->bm", X, beta)
        dev = 2.0 * np.sum(np.logaddexp(0.0, eta) - y * eta, axis=1) + lam * np.sum(beta ** 2, 1)
        conv |= np.abs(dev_old - dev) <= tol * (np.abs(dev) + 1.0)
        dev_old = dev
        if conv.all():
            break
    eta = np.einsum("bmp,bp->bm", X, beta)
    mu = 1.0 / (1.0 + np.exp(-eta))
    w = np.clip(mu * (1.0 - mu), 1e-12, None)
    H = XT @ (X * w[:, :, None]) + lam * I
    cov = np.linalg.pinv(H)
    dev = 2.0 * np.sum(np.logaddexp(0.0, eta) - y * eta, axis=1)
    return beta, dev, cov, conv


def logistic_kway(covariates=None, *, interactions: bool = True, degree: int = 1,
                  response: int = -1, max_iter: int = 30, tol: float = 1e-9,
                  ridge: float = 1e-7, chunk: int = 64, use_strata: bool = False):
    """Rescoring function (for :func:`rescore`): the k-way term of the survivors tested
    with continuous covariates by logistic regression (k = 2..4 recommended; any k works).

    Model.  For a k-tuple with binary values ``x_1..x_k`` and covariates ``C`` (e.g. the
    top principal components), the log-linear model with **every lower-order term a linear
    function of C** and a constant k-way term θ,
    ``log P(x | C) = Σ_{S ⊊ {1..k}, S ≠ ∅} (a_S + b_S·C) x_S + θ x_1⋯x_k − A(C)``,
    implies for the response site r (default the last)
    ``logit P(x_r = 1 | x_{-r}, C) = Σ_{T ⊊ others} (a + b·C)_{T∪r} x_T + θ Π_{j≠r} x_j``.
    The fit is that logistic regression (intercept, ``C``, every proper product ``x_T``
    and, with ``interactions=True``, ``x_T · C``), with and without the last term; the
    statistic is the likelihood-ratio ``G² = dev_0 − dev_1`` against χ²₁.  It is the exact
    conditional likelihood of the model above given the other sites and C, so it is the
    continuous-covariate analogue of the stratified common-effect test (lower-order terms
    free per stratum, one shared k-way term).  ``degree=2`` adds squared covariates
    (curved gradients).  ``interactions=False`` lets only the response's main effect
    depend on C (fewer parameters; valid only if the other lower-order terms do not vary
    with C).  ``use_strata=True`` adds the scan's strata as indicator covariates (and
    their products with the ``x_T``).

    Returns ``fn(batch)`` giving ``log10_p``, ``g2`` (the LRT), ``theta`` (fitted k-way
    log contrast), ``se`` (its Wald SE), ``converged`` (both fits) and ``n_params``.
    Separation (empty cells) is kept finite by a tiny ridge; such fits have a large ``se``
    and an LRT near the unpenalised value.  Cost: about ``M · p²`` per Newton step and
    survivor with ``p = 2^(k-1) (1 + n_covariates)``: about 2 ms per survivor at
    M = 6,400, k = 3, 4 PCs.
    """
    C0 = None if covariates is None else np.asarray(covariates, dtype=np.float64)
    if C0 is not None and C0.ndim == 1:
        C0 = C0[:, None]
    if int(degree) not in (1, 2):
        raise ValueError("degree must be 1 or 2")

    def build_cov(batch):
        parts = []
        if C0 is not None:
            if C0.shape[0] != batch.M:
                raise ValueError(f"covariates have {C0.shape[0]} rows, the data M = {batch.M}")
            C = (C0 - C0.mean(0)) / np.where(C0.std(0) > 0, C0.std(0), 1.0)
            parts.append(C)
            if int(degree) == 2:
                Q = C ** 2
                parts.append((Q - Q.mean(0)) / np.where(Q.std(0) > 0, Q.std(0), 1.0))
        if use_strata:
            if batch.strata is None:
                raise ValueError("use_strata=True but the scan had no strata")
            s = np.asarray(batch.strata)
            u = np.unique(s)
            parts.append((s[:, None] == u[None, 1:]).astype(np.float64))
        return np.concatenate(parts, axis=1) if parts else np.zeros((batch.M, 0))

    def fn(batch: RescoreBatch) -> dict:
        n, k = len(batch), batch.k
        if k < 2:
            raise ValueError("logistic_kway needs k >= 2")
        C = build_cov(batch)
        q = C.shape[1]
        r = response % k
        others = [j for j in range(k) if j != r]
        out = dict(log10_p=np.full(n, np.nan), g2=np.full(n, np.nan),
                   theta=np.full(n, np.nan), se=np.full(n, np.nan),
                   converged=np.zeros(n, bool), n_params=np.zeros(n, np.int64))
        for a in range(0, n, chunk):
            idx = np.arange(a, min(n, a + chunk))
            V = np.stack([batch.values[:, batch.index[i]] for i in idx]).astype(np.float64)
            y = V[:, :, r]
            prods = _subset_products(V, others)            # [(T, (b, M))]
            cols0 = []
            for T, p in prods[:-1]:                        # proper subsets of the others
                cols0.append(p)
                if q and (interactions or not T):
                    cols0.append(p[:, :, None] * C[None, :, :])
            X0 = np.concatenate([c if c.ndim == 3 else c[:, :, None] for c in cols0], axis=2)
            top = prods[-1][1][:, :, None]
            X1 = np.concatenate([X0, top], axis=2)
            _, d0, _, c0 = _batched_logistic(X0, y, max_iter=max_iter, tol=tol, ridge=ridge)
            b1, d1, cov1, c1 = _batched_logistic(X1, y, max_iter=max_iter, tol=tol,
                                                 ridge=ridge)
            g2 = np.maximum(d0 - d1, 0.0)
            out["g2"][idx] = g2
            out["log10_p"][idx] = stats.chi2.logsf(g2, 1) / _LN10
            out["theta"][idx] = b1[:, -1]
            out["se"][idx] = np.sqrt(np.maximum(cov1[:, -1, -1], 0.0))
            out["converged"][idx] = c0 & c1
            out["n_params"][idx] = X1.shape[2]
        return out

    fn.__name__ = "logistic_kway"
    fn.params = dict(n_covariates=None if C0 is None else int(C0.shape[1]),
                     interactions=bool(interactions), degree=int(degree),
                     response=int(response), ridge=float(ridge), use_strata=bool(use_strata))
    return fn
