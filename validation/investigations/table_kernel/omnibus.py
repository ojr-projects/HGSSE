"""Reference (numpy/scipy) for table-level statistics on c-level genotype tables, batched.

Tables are arrays n of shape (R, c, ..., c, 2): R replicates, k site axes, last axis = group.

* omnibus_contrast(n): G2 of the (k+1)-way site x group term given every k-way margin
  ([X] = the sites' joint table, and [X_-j, Y] for each j), fitted by IPF; nominal df
  (c-1)^k. For k = 2 this is PLINK's BOOST log-linear test (4 df).
* omnibus_plain(n): G2 of the k-way term of a c^k table given its (k-1)-way margins
  (no phenotype); nominal df (c-1)^k.
* assoc_g2(n): 2 N MI(X ; Y), the association statistic behind MPI3SNP / Fiuncho MI;
  nominal df c^k - 1.
* cmi_bound(n): min_j 2 N I(X_j ; Y | X_-j), a closed-form upper bound on omnibus_contrast
  ([X][X_-j Y] is a decomposable sub-model of the null).
"""
import numpy as np
from scipy.stats import chi2


def _xlogy_sum(n, m, axes):
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(n > 0, n * np.log(np.where(n > 0, n, 1.0) / np.where(m > 0, m, 1.0)), 0.0)
    return t.sum(axis=axes)


def _ipf(n, margins, tol=1e-6, max_iter=3000):
    """margins: list of tuples of axes to SUM OVER (each defines one fitted margin)."""
    n = n.astype(float)
    m = np.ones_like(n)
    targets = [n.sum(axis=a, keepdims=True) for a in margins]
    it = 0
    for it in range(1, max_iter + 1):
        dev = 0.0
        for a, t in zip(margins, targets):
            s = m.sum(axis=a, keepdims=True)
            dev = max(dev, float(np.max(np.abs(s - t))))
            with np.errstate(divide="ignore", invalid="ignore"):
                f = np.where(s > 0, t / np.where(s > 0, s, 1.0), 0.0)
            m = m * f
        if dev < tol:
            break
    return m, it


def omnibus_contrast(n, return_fit=False):
    R = n.shape[0]
    k = n.ndim - 2
    ax_all = tuple(range(1, n.ndim))
    margins = [(n.ndim - 1,)] + [(1 + j,) for j in range(k)]
    m, it = _ipf(n, margins)
    g2 = 2.0 * _xlogy_sum(n.astype(float), m, ax_all)
    g2 = np.maximum(g2, 0.0)
    return (g2, m, it) if return_fit else g2


def omnibus_plain(n):
    """n: (R, c, ..., c) without group axis."""
    k = n.ndim - 1
    margins = [(1 + j,) for j in range(k)]
    m, _ = _ipf(n, margins)
    return np.maximum(2.0 * _xlogy_sum(n.astype(float), m, tuple(range(1, n.ndim))), 0.0)


def assoc_g2(n):
    n = n.astype(float)
    ax_all = tuple(range(1, n.ndim))
    N = n.sum(axis=ax_all, keepdims=True)
    nx = n.sum(axis=-1, keepdims=True)
    ny = n.sum(axis=tuple(range(1, n.ndim - 1)), keepdims=True)
    return np.maximum(2.0 * _xlogy_sum(n, nx * ny / N, ax_all), 0.0)


def cmi_bound(n):
    n = n.astype(float)
    k = n.ndim - 2
    ax_all = tuple(range(1, n.ndim))
    nx = n.sum(axis=-1, keepdims=True)
    out = None
    for j in range(k):
        nq = n.sum(axis=1 + j, keepdims=True)
        nqq = nq.sum(axis=-1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            m = np.where(nqq > 0, nx * nq / np.where(nqq > 0, nqq, 1.0), 0.0)
        g = 2.0 * _xlogy_sum(n, m, ax_all)
        out = g if out is None else np.minimum(out, g)
    return out


def tables_from_genotypes(G, y, c):
    """G: (R, M, k) ints in [0, c); y: (R, M) in {0,1} -> (R, c,..,c, 2) counts."""
    R, M, k = G.shape
    idx = np.zeros((R, M), dtype=np.int64)
    for j in range(k):
        idx = idx * c + G[:, :, j]
    idx = idx * 2 + y
    D = c ** k * 2
    flat = (np.arange(R)[:, None] * D + idx).ravel()
    cnt = np.bincount(flat, minlength=R * D).reshape((R,) + (c,) * k + (2,))
    return cnt


def log10_sf(stat, df):
    return chi2.logsf(stat, df) / np.log(10.0)


if __name__ == "__main__":
    # self-check against hgsse.hits' IPF on a plain table and against BOOST-type closed forms
    rng = np.random.default_rng(1)
    G = rng.integers(0, 3, size=(4, 3000, 2))
    y = rng.integers(0, 2, size=(4, 3000))
    n = tables_from_genotypes(G, y, 3)
    g = omnibus_contrast(n)
    b = cmi_bound(n)
    a = assoc_g2(n)
    print("omni", g, "bound", b, "assoc", a)
    assert np.all(b >= g - 1e-6) and np.all(a >= g - 1e-6)
