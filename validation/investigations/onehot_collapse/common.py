"""Shared helpers for the one-hot collapse investigation (docs/investigations/onehot_collapse.md).

Exact (no-sampling) machinery for pairwise-only (Potts-like) log-linear models on a
k-site, r-letter alphabet, and the induced k-way term of merged (collapsed) 2^k tables.

Conventions match the engine: a 2^k table is indexed by x with bit j = value at the j-th
site; the k-way contrast is theta = sum_x s_x ln p_x with s_x = (-1)^(k - popcount x)
(natural log, STATISTICS.md); the per-sample non-centrality of the engine's 1-df G2 is
2 * KL(p || p_hat), p_hat the no-k-way (all (k-1)-margins) projection of p, so that at M
rows G2 ~ chi2_1(M * ncp1) approximately.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy import stats

HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def edges_for(k: int, topology: str):
    if topology == "chain":
        return [(i, i + 1) for i in range(k - 1)]
    if topology == "clique":
        return list(itertools.combinations(range(k), 2))
    if topology == "star":
        return [(0, j) for j in range(1, k)]
    if topology == "none":
        return []
    raise ValueError(topology)


def zero_sum(J: np.ndarray) -> np.ndarray:
    """Zero-sum (Ising) gauge of an r x r coupling matrix: rows and columns sum to 0."""
    return J - J.mean(0, keepdims=True) - J.mean(1, keepdims=True) + J.mean()


def draw_model(rng, k: int, r: int, sigma_h: float, sigma_j: float, topology: str):
    """Random Potts model: fields h_i ~ N(0, sigma_h^2), couplings J_e ~ N(0, sigma_j^2) in
    the zero-sum gauge (so sigma_j is roughly the SD of a letter-pair log odds ratio)."""
    h = [rng.normal(0.0, sigma_h, r) for _ in range(k)]
    J = {}
    for e in edges_for(k, topology):
        J[e] = zero_sum(rng.normal(0.0, sigma_j, (r, r))) if sigma_j > 0 else np.zeros((r, r))
    return h, J


def joint(h, J, k: int, r: int) -> np.ndarray:
    """Exact joint distribution (shape (r,)*k) of p(x) ∝ exp(sum h_i(x_i) + sum J_ij(x_i,x_j))."""
    logp = np.zeros((r,) * k)
    for i in range(k):
        shp = [1] * k
        shp[i] = r
        logp = logp + h[i].reshape(shp)
    for (i, j), Jm in J.items():
        shp = [1] * k
        shp[i] = r
        shp[j] = r
        logp = logp + Jm.reshape(shp)
    logp -= logp.max()
    p = np.exp(logp)
    return p / p.sum()


# ---------------------------------------------------------------------------
# Collapsing and the k-way term
# ---------------------------------------------------------------------------
def sign_vector(k: int) -> np.ndarray:
    pc = np.array([bin(x).count("1") for x in range(2 ** k)])
    return np.where((k - pc) % 2 == 0, 1.0, -1.0)


def collapse(P: np.ndarray, maps) -> np.ndarray:
    """2^k table (flat, engine cell order: bit j = site j) of Y_j = maps[j][X_j]."""
    k = P.ndim
    T = P
    # contract each axis with a (r, 2) indicator matrix
    for ax in range(k):
        m = np.asarray(maps[ax], dtype=float)
        A = np.stack([1.0 - m, m], axis=1)              # (r, 2)
        T = np.moveaxis(np.tensordot(T, A, axes=([ax], [0])), -1, ax)
    # T has shape (2,)*k indexed [y0, y1, ...]; engine index x = sum y_j 2^j
    flat = np.empty(2 ** k)
    for x in range(2 ** k):
        idx = tuple((x >> j) & 1 for j in range(k))
        flat[x] = T[idx]
    return flat


def theta(t: np.ndarray) -> float:
    k = int(round(math.log2(t.size)))
    with np.errstate(divide="ignore"):
        return float(np.sum(sign_vector(k) * np.log(t)))


def ipf_no_kway(T: np.ndarray, tol: float = 1e-13, max_iter: int = 20000) -> np.ndarray:
    """No-k-way projection of a k-dimensional array T (any shape): all (k-1)-margins fixed."""
    k = T.ndim
    fit = np.full(T.shape, T.sum() / T.size)
    for _ in range(max_iter):
        delta = 0.0
        for ax in range(k):
            tgt = T.sum(axis=ax, keepdims=True)
            cur = fit.sum(axis=ax, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(cur > 0, tgt / cur, 0.0)
            fit = fit * ratio
            delta = max(delta, float(np.max(np.abs(cur - tgt))))
        if delta < tol * max(1.0, T.sum()):
            break
    return fit


def table_nd(flat: np.ndarray) -> np.ndarray:
    k = int(round(math.log2(flat.size)))
    T = np.empty((2,) * k)
    for x in range(flat.size):
        T[tuple((x >> j) & 1 for j in range(k))] = flat[x]
    return T


def ncp_per_sample(flat: np.ndarray) -> float:
    """2 KL(p || no-k-way projection of p) for a probability 2^k table (flat engine order)."""
    T = table_nd(flat)
    T = T / T.sum()
    fit = ipf_no_kway(T)
    m = T > 0
    return float(2.0 * np.sum(T[m] * np.log(T[m] / fit[m])))


def onehot_maps(r: int):
    return [np.eye(r, dtype=np.uint8)[a] for a in range(r)]


def channel_tuples(P: np.ndarray, maps_per_site, min_maf: float = 0.05):
    """Iterate valid channel tuples: yields (channel_ids, flat collapsed table). A channel is
    valid if its marginal frequency is in [min_maf, 1 - min_maf] (engine rule). For a
    2-channel site whose channels are complements only the first is kept (dedup)."""
    k = P.ndim
    valid = []
    for i in range(k):
        marg = P.sum(axis=tuple(a for a in range(k) if a != i))
        vs = []
        seen = []
        for ci, m in enumerate(maps_per_site[i]):
            f = float(np.dot(marg, m))
            if not (min_maf <= f <= 1 - min_maf):
                continue
            mm = tuple(int(v) for v in m)
            comp = tuple(1 - v for v in mm)
            # complement de-duplication (only arises when the two channels split all mass)
            if comp in seen and abs(float(np.dot(marg, 1 - np.asarray(m))) - (1 - f)) < 1e-15:
                continue
            seen.append(mm)
            vs.append(ci)
        valid.append(vs)
    for combo in itertools.product(*valid):
        maps = [maps_per_site[i][c] for i, c in enumerate(combo)]
        yield combo, collapse(P, maps)


def full_table_ncp(P: np.ndarray) -> float:
    """Per-sample ncp of the full r^k no-k-way test: 0 for any (k-1)-order model."""
    Pn = P / P.sum()
    fit = ipf_no_kway(Pn)
    m = Pn > 0
    return float(2.0 * np.sum(Pn[m] * np.log(Pn[m] / fit[m])))


# ---------------------------------------------------------------------------
# Power from a non-centrality
# ---------------------------------------------------------------------------
def power_1df(ncp: float, alpha: float) -> float:
    crit = stats.chi2.isf(alpha, 1)
    return float(stats.ncx2.sf(crit, 1, ncp)) if ncp > 0 else alpha


def sample_rows(rng, P: np.ndarray, M: int) -> np.ndarray:
    """M rows (uint8 codes, shape (M, k)) drawn exactly from the joint P (multinomial
    counts over the r^k states, expanded; row order is irrelevant to every test used)."""
    k = P.ndim
    r = P.shape[0]
    counts = rng.multinomial(M, P.ravel())
    states = np.repeat(np.arange(P.size), counts)
    rows = np.empty((M, k), dtype=np.uint8)
    rest = states
    for j in range(k - 1, -1, -1):
        rows[:, j] = rest % r
        rest = rest // r
    return rows
