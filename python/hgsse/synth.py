"""Seeded synthetic data generators for HGSSE (spec §9).

Depends only on numpy (and scipy for one root find).  Every generator takes a
``seed`` / ``rng`` (int, None or ``numpy.random.Generator``) and returns the data
together with a ground-truth object.

Binary data are uint8 arrays of shape ``(M, L)`` (samples x sites, values 0/1).

Planting guarantees (:func:`plant_xor`, :func:`plant_loglinear`)
-----------------------------------------------------------------
Both work by flipping one chosen *target* site ``t`` in a set of samples.  Let
``c`` be the 2^k cell table of the chosen sites before planting and
``s_x = (-1)^(k - popcount x)``.  Within each configuration ``y`` of the other
k-1 chosen sites, exactly ``|D|`` samples (drawn uniformly without replacement
from the "losing" cell) have site t flipped, so the table afterwards is
**exactly** ``c + D s`` (integer D).  Consequently, for *any* background
(unequal frequencies, LD, population structure):

* every single-site margin and every (k-1)-way (hence every lower-order) joint
  table among the chosen sites is identical in-sample before and after
  planting (not just in expectation);
* only the top-order (k-way) log-linear term changes; it moves along the unique
  one-parameter family of tables sharing those margins;
* only column ``t`` is modified, in ``2^(k-1) |D|`` samples; the association of
  site t with *non-chosen* sites (e.g. LD neighbours) is attenuated in those
  samples and is not preserved.

For balanced independent backgrounds (all p = 1/2) this is in expectation the
textbook partial XOR: parity holds with probability (1+eps)/2 and every
proper-subset distribution stays uniform.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy import optimize

__all__ = [
    "Background", "PlantTruth", "DecoyTruth", "BenchmarkTruth", "DnaTruth",
    "draw_freqs", "binary_iid", "binary_ld", "binary_mixture", "binary_hierarchy",
    "binary_gradient", "dna_background",
    "dna_codes_to_chars", "plant_xor", "plant_loglinear", "insert_decoy", "make_benchmark",
    "block_loglinear_probs", "binary_groups_blocks",
    "DNA_ALPHABET",
]

DNA_ALPHABET = "ACGT"


def _rng(seed) -> np.random.Generator:
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Truth objects
# ---------------------------------------------------------------------------

@dataclass
class Background:
    kind: str                      # "iid" | "ld" | "mixture"
    freq: np.ndarray               # (L,) population frequency of allele 1 per site
    rho: np.ndarray | None = None  # (L-1,) realised lag-1 correlation (after clipping)
    extra: dict = field(default_factory=dict)


@dataclass
class PlantTruth:
    kind: str                     # "xor" | "loglinear"
    loci: tuple[int, ...]         # chosen sites, sorted
    target: int                   # site that was flipped
    D: int                        # table moved by D*s exactly (signed; + = all-ones parity class)
    n_flipped: int                # = 2^(k-1) |D|
    table_before: np.ndarray
    table_after: np.ndarray
    requested: float              # eps or lambda as requested
    realized: float               # realised eps (parity) or lambda
    parity: int | None = None     # xor: target parity of the XOR of the sites


@dataclass
class DecoyTruth:
    loci: tuple[int, ...]         # consecutive sites of the clique
    rho: float | None = None
    flip_rate: float | None = None


@dataclass
class BenchmarkTruth:
    background: Background
    decoys: list
    plants: list
    seed: object = None


@dataclass
class DnaTruth:
    major: np.ndarray             # (L,) code of the major base
    minor: np.ndarray             # (L,) code of the minor base
    third: np.ndarray             # (L,) code of the third base (used if third_allele_rate > 0)
    binary: np.ndarray            # (M, L) underlying 0=major/1=minor skeleton
    missing: np.ndarray           # (M, L) bool mask of injected missing symbols
    background: Background


# ---------------------------------------------------------------------------
# Backgrounds
# ---------------------------------------------------------------------------

def draw_freqs(L: int, maf=(0.05, 0.5), rng=None) -> np.ndarray:
    """Per-site frequency of allele 1.

    ``maf``: a float (constant), a ``(lo, hi)`` tuple (uniform), an array of
    length L (used as is), or a callable ``f(rng, L) -> array``.
    """
    rng = _rng(rng)
    if callable(maf):
        f = np.asarray(maf(rng, L), dtype=float)
    elif np.ndim(maf) == 0:
        f = np.full(L, float(maf))
    elif isinstance(maf, tuple) and len(maf) == 2:
        f = rng.uniform(maf[0], maf[1], size=L)
    else:
        f = np.asarray(maf, dtype=float)
    if f.shape != (L,) or np.any((f < 0) | (f > 1)):
        raise ValueError("bad frequency specification")
    return f


def binary_iid(M: int, L: int, maf=(0.05, 0.5), seed=None):
    """Independent Bernoulli sites with per-site frequency from :func:`draw_freqs`."""
    rng = _rng(seed)
    f = draw_freqs(L, maf, rng)
    X = (rng.random((M, L)) < f[None, :]).astype(np.uint8)
    return X, Background("iid", f)


def _chain(M: int, f: np.ndarray, rho: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    L = f.shape[0]
    X = np.empty((M, L), dtype=np.uint8)
    X[:, 0] = rng.random(M) < f[0]
    real = np.zeros(max(L - 1, 0))
    for l in range(1, L):
        p, q = f[l - 1], f[l]
        sd = math.sqrt(p * (1 - p) * q * (1 - q))
        p11 = p * q + rho[l - 1] * sd
        p11 = min(max(p11, max(0.0, p + q - 1.0)), min(p, q))
        real[l - 1] = (p11 - p * q) / sd if sd > 0 else 0.0
        a = p11 / p if p > 0 else 0.0                     # P(1 | prev = 1)
        b = (q - p11) / (1 - p) if p < 1 else 0.0         # P(1 | prev = 0)
        thr = np.where(X[:, l - 1] == 1, a, b)
        X[:, l] = rng.random(M) < thr
    return X, real


def binary_ld(M: int, L: int, maf=(0.05, 0.5), rho=0.5, seed=None, decay_length=None):
    """First-order Markov chain along sites with exact marginal frequencies.

    ``rho``: lag-1 correlation between sites l and l+1 (float or array of length
    L-1); clipped to the Fréchet bounds allowed by the two frequencies (realised
    values in ``truth.rho``).  Alternatively ``decay_length`` d sets
    ``rho = exp(-1/d)``.  Correlation at lag h is the product of the lag-1
    correlations (binary Markov chain), i.e. ``rho**h`` for constant rho.

    Every subset of sites of a Markov chain is again a Markov chain, so no tuple
    of >= 3 sites has a k-way log-linear interaction: g2 ~ chi2_1 for all of them.
    """
    rng = _rng(seed)
    f = draw_freqs(L, maf, rng)
    if decay_length is not None:
        rho = math.exp(-1.0 / decay_length)
    r = np.broadcast_to(np.asarray(rho, dtype=float), (max(L - 1, 0),)).copy()
    X, real = _chain(M, f, r, rng)
    return X, Background("ld", f, real)


def binary_mixture(M: int, L: int, K: int = 2, fst: float = 0.1, weights=None,
                   maf=(0.05, 0.5), rho=0.0, seed=None):
    """K-population mixture (Balding–Nichols frequencies around ancestral ones).

    Ancestral frequency p ~ :func:`draw_freqs`; population frequency
    ``Beta(p(1-F)/F, (1-p)(1-F)/F)`` clipped to [0.01, 0.99]; within each
    population sites follow :func:`binary_ld` with ``rho``.  Mixtures induce
    spurious higher-order interactions (for inflation tests).
    Truth ``extra``: ``labels`` (M,), ``pop_freq`` (K, L), ``weights``.
    """
    rng = _rng(seed)
    p = draw_freqs(L, maf, rng)
    w = np.full(K, 1.0 / K) if weights is None else np.asarray(weights, float) / np.sum(weights)
    if fst > 0:
        a = p * (1 - fst) / fst
        b = (1 - p) * (1 - fst) / fst
        pf = np.clip(rng.beta(a[None, :], b[None, :], size=(K, L)), 0.01, 0.99)
    else:
        pf = np.tile(p, (K, 1))
    labels = rng.choice(K, size=M, p=w)
    X = np.empty((M, L), dtype=np.uint8)
    r = np.broadcast_to(np.asarray(rho, dtype=float), (max(L - 1, 0),)).copy()
    for k in range(K):
        idx = np.flatnonzero(labels == k)
        if idx.size:
            X[idx], _ = _chain(idx.size, pf[k], r, rng)
    return X, Background("mixture", p, None,
                         {"labels": labels, "pop_freq": pf, "weights": w, "fst": fst})


def binary_hierarchy(L: int, sizes, fst_region: float = 0.15, fst_pop: float = 0.01,
                     maf=(0.05, 0.5), rho=0.0, seed=None):
    """Two-level population hierarchy: regions drift from the ancestral frequencies
    (Balding–Nichols, ``fst_region``), populations drift from their region's frequencies
    (``fst_pop``); within each population sites follow :func:`binary_ld` with ``rho``.

    ``sizes``: one list of population sizes per region, e.g. ``[[150, 150, 10, 10], ...]``.
    Returns ``(X, Background)``; truth ``extra``: ``region`` (M,) and ``population`` (M,)
    integer labels (populations numbered globally), ``region_freq`` (R, L), ``pop_freq``
    (P, L).  The test bed for flat versus hierarchical stratum labels with many small
    populations (``hgsse.strata.strata_from_labels``)."""
    rng = _rng(seed)
    p = draw_freqs(L, maf, rng)

    def drift(base, F, n):
        if F <= 0:
            return np.tile(base, (n, 1))
        a = base * (1 - F) / F
        b = (1 - base) * (1 - F) / F
        return np.clip(rng.beta(a[None, :], b[None, :], size=(n, base.size)), 0.01, 0.99)

    rf = drift(p, fst_region, len(sizes))
    r = np.broadcast_to(np.asarray(rho, dtype=float), (max(L - 1, 0),)).copy()
    blocks, region, pop, pfs = [], [], [], []
    pid = 0
    for ri, reg in enumerate(sizes):
        pf = drift(rf[ri], fst_pop, len(reg))
        for j, n in enumerate(reg):
            n = int(n)
            if np.any(r != 0):
                Xp, _ = _chain(n, pf[j], r, rng)
            else:
                Xp = (rng.random((n, L)) < pf[j][None, :]).astype(np.uint8)
            blocks.append(Xp)
            region.append(np.full(n, ri))
            pop.append(np.full(n, pid))
            pfs.append(pf[j])
            pid += 1
    X = np.concatenate(blocks).astype(np.uint8)
    return X, Background("hierarchy", p, None,
                         {"region": np.concatenate(region), "population": np.concatenate(pop),
                          "region_freq": rf, "pop_freq": np.array(pfs)})


def binary_gradient(M: int, L: int, fst: float = 0.2, maf=(0.05, 0.5), ancestry=None,
                    seed=None):
    """Continuous ancestry gradient (an admixture cline): no discrete populations.

    Two end-point populations get Balding–Nichols frequencies ``p0, p1`` around the
    ancestral ``p`` (as in :func:`binary_mixture`, K = 2); sample i has ancestry
    ``a_i`` (default Uniform(0, 1), or the given array) and its sites are independent
    Bernoulli with frequency ``(1 - a_i) p0 + a_i p1``.  Given ``a`` there is no
    association at any order, but the pooled sample has terms at every order, and coarse
    strata (a few bins of ``a``) leave the within-bin part of the gradient.
    Truth ``extra``: ``ancestry`` (M,), ``end_freq`` (2, L), ``fst``.
    """
    rng = _rng(seed)
    p = draw_freqs(L, maf, rng)
    if fst > 0:
        a_ = p * (1 - fst) / fst
        b_ = (1 - p) * (1 - fst) / fst
        pf = np.clip(rng.beta(a_[None, :], b_[None, :], size=(2, L)), 0.01, 0.99)
    else:
        pf = np.tile(p, (2, 1))
    a = rng.random(M) if ancestry is None else np.asarray(ancestry, dtype=float).reshape(-1)
    if a.shape[0] != M:
        raise ValueError("ancestry must have M entries")
    f = (1.0 - a)[:, None] * pf[0][None, :] + a[:, None] * pf[1][None, :]
    X = (rng.random((M, L)) < f).astype(np.uint8)
    return X, Background("gradient", p, None, {"ancestry": a, "end_freq": pf, "fst": fst})


def dna_background(M: int, L: int, maf=(0.05, 0.5), rho=0.0, third_allele_rate: float = 0.0,
                   missing_rate: float = 0.0, output: str = "codes", missing_code: int = 4,
                   missing_symbol: str = "N", seed=None):
    """DNA alignment with major/minor structure and optional LD.

    A binary skeleton (0 = major, 1 = minor) is drawn with :func:`binary_ld`
    (``rho=0`` gives independent sites).  Each site gets a random major base and a
    distinct minor base; with probability ``third_allele_rate`` a minor
    occurrence is replaced by a third base (distinct from both).  With
    probability ``missing_rate`` each entry is replaced by a missing symbol.

    ``output``: ``"codes"`` → uint8 (M, L) with A,C,G,T = 0,1,2,3 and missing =
    ``missing_code``; ``"chars"`` → numpy ``'S1'`` array of b'A'.. with missing
    = ``missing_symbol``.  Returns ``(data, DnaTruth)``.
    """
    rng = _rng(seed)
    B, bg = binary_ld(M, L, maf=maf, rho=rho, seed=rng)
    perm = np.array([rng.permutation(4) for _ in range(L)], dtype=np.uint8).reshape(L, 4)
    major, minor, third = perm[:, 0], perm[:, 1], perm[:, 2]
    codes = np.where(B == 1, minor[None, :], major[None, :]).astype(np.uint8)
    if third_allele_rate > 0:
        sw = (B == 1) & (rng.random((M, L)) < third_allele_rate)
        codes = np.where(sw, third[None, :], codes).astype(np.uint8)
    miss = rng.random((M, L)) < missing_rate if missing_rate > 0 else np.zeros((M, L), bool)
    codes[miss] = missing_code
    truth = DnaTruth(major, minor, third, B, miss, bg)
    if output == "codes":
        return codes, truth
    if output == "chars":
        return dna_codes_to_chars(codes, missing_code, missing_symbol), truth
    raise ValueError("output must be 'codes' or 'chars'")


def dna_codes_to_chars(codes, missing_code: int = 4, missing_symbol: str = "N") -> np.ndarray:
    """uint8 codes 0..3 → ``'S1'`` array of ACGT; ``missing_code`` → missing_symbol."""
    lut = np.full(256, ord("?"), dtype=np.uint8)
    for i, ch in enumerate(DNA_ALPHABET):
        lut[i] = ord(ch)
    lut[missing_code] = ord(missing_symbol)
    return lut[np.asarray(codes, dtype=np.uint8)].view("S1")


# ---------------------------------------------------------------------------
# Plants
# ---------------------------------------------------------------------------

def _sign_vector(k: int) -> np.ndarray:
    pc = np.array([bin(v).count("1") for v in range(1 << k)])
    return np.where((k - pc) % 2 == 0, 1, -1)


def _table(X, loci) -> np.ndarray:
    sub = np.asarray(X)[:, list(loci)].astype(np.int64)
    return np.bincount(sub @ (1 << np.arange(len(loci))), minlength=1 << len(loci))


def _prepare(X, loci, target, rng, inplace):
    loci = tuple(sorted(int(l) for l in loci))
    if len(set(loci)) != len(loci) or not 2 <= len(loci) <= 16:
        raise ValueError("need >= 2 distinct loci")
    if target is None:
        target = int(rng.choice(loci))
    if target not in loci:
        raise ValueError("target must be one of the loci")
    X = np.asarray(X)
    if not inplace:
        X = X.copy()
    return X, loci, target


def _shift(X, loci, target, D: int, rng) -> int:
    """Move the table of ``loci`` by exactly ``D * s`` by flipping ``target`` in
    |D| samples of each losing cell.  Raises if infeasible.  Returns #flips."""
    k = len(loci)
    s = _sign_vector(k)
    sub = X[:, list(loci)].astype(np.int64)
    idx = sub @ (1 << np.arange(k))
    c = np.bincount(idx, minlength=1 << k)
    if D == 0:
        return 0
    losing = (s < 0) if D > 0 else (s > 0)
    if np.min(c[losing]) < abs(D):
        raise ValueError(f"infeasible plant: |D|={abs(D)} exceeds the smallest losing cell "
                         f"({int(np.min(c[losing]))}); reduce strength")
    n = 0
    for x in np.flatnonzero(losing):
        members = np.flatnonzero(idx == x)
        pick = rng.choice(members, size=abs(D), replace=False)
        X[pick, target] ^= 1
        n += pick.size
    return n


def plant_xor(X, loci: Sequence[int], eps: float, rng=None, *, parity=0,
              target: int | None = None, eps_mode: str = "absolute",
              on_infeasible: str = "raise", inplace: bool = False):
    """Plant a k-way parity (XOR) interaction among ``loci``.

    The parity ``XOR(X[:, loci]) == parity`` is made to hold in a fraction
    ``(1+eps)/2`` of samples (``eps_mode="absolute"``, rounded to the nearest
    integer move ``D``), or its fraction is increased by ``eps/2``
    (``eps_mode="added"``, ``|D| = round(eps M / 2^k)``).  For balanced
    independent backgrounds the two coincide (up to sampling noise).
    ``parity="auto"`` picks the parity (0 or 1) with more room.

    Guarantees (see module docstring): the k-site table becomes exactly
    ``c + D s``; all lower-order joint tables among ``loci`` are unchanged
    in-sample, for any background; only column ``target`` (random among loci by
    default) changes, in ``2^(k-1)|D|`` samples.

    Feasibility: ``|D|`` cannot exceed the smallest "losing" cell (the 2^(k-1)
    cells of the non-target parity class).  Strong XORs on low-MAF or strongly
    LD-correlated sites, and ``eps -> 1`` in general (it needs all losing cells
    to be exactly equal), are infeasible; ``on_infeasible="raise"`` raises
    ``ValueError``, ``"clip"`` plants the strongest feasible XOR (``realized``
    then reports the achieved eps).

    Returns ``(X_new, PlantTruth)``; ``X`` is copied unless ``inplace``.
    """
    rng = _rng(rng)
    X, loci, target = _prepare(X, loci, target, rng, inplace)
    k = len(loci)
    M = X.shape[0]
    before = _table(X, loci)
    pc = np.array([bin(v).count("1") for v in range(1 << k)])
    s = _sign_vector(k)
    half = 1 << (k - 1)
    if eps_mode not in ("absolute", "added"):
        raise ValueError("eps_mode must be 'absolute' or 'added'")
    if on_infeasible not in ("raise", "clip"):
        raise ValueError("on_infeasible must be 'raise' or 'clip'")

    def plan(par: int):
        in_t = (pc % 2) == par
        if eps_mode == "absolute":
            D = int(round(((1 + eps) / 2 * M - int(before[in_t].sum())) / half))
        else:
            D = int(round(eps * M / (2 * half)))
        # target class == s=+1 class iff parity ≡ k (mod 2)
        D_s = D if (par - k) % 2 == 0 else -D
        losing = (s < 0) if D_s > 0 else (s > 0)
        room = int(np.min(before[losing])) if D_s != 0 else 0
        return in_t, D_s, room

    if parity == "auto":
        plans = [plan(0), plan(1)]
        parity = max((0, 1), key=lambda p: (plans[p][2] - abs(plans[p][1]), -p))
    parity = int(parity) % 2
    in_target, D_s, room = plan(parity)
    if abs(D_s) > room and on_infeasible == "clip":
        D_s = int(np.sign(D_s)) * room
    n = _shift(X, loci, target, D_s, rng)
    after = _table(X, loci)
    realized = 2 * float(after[in_target].sum()) / M - 1
    return X, PlantTruth("xor", loci, target, D_s, n, before, after, float(eps), realized,
                         parity % 2)


def _loglin_lambda(table) -> float:
    k = len(table).bit_length() - 1
    t = np.asarray(table, dtype=float)
    with np.errstate(divide="ignore"):
        return float(np.sum(_sign_vector(k) * np.log(t))) / (1 << k)


def plant_loglinear(X, loci: Sequence[int], lam: float, rng=None, *,
                    target: int | None = None, inplace: bool = False):
    """Set the top-order log-linear coefficient of ``loci`` to ``lam``.

    The coefficient is ``lambda = 2^-k sum_x s_x ln c_x`` (effect coding, ±1
    per site; the k-way term in ``ln m_x = ... + lambda * s_x``).  The (k-1)-way
    margins are held exactly fixed, so the new table is ``c + D s`` with D the
    integer nearest to the real root of ``2^-k sum s ln(c + d s) = lam``
    (strictly inside the feasible range, so all cells stay >= 1 where possible).
    Same mechanism and guarantees as :func:`plant_xor`.  Returns
    ``(X_new, PlantTruth)`` with ``realized`` = coefficient of the final table.
    """
    rng = _rng(rng)
    X, loci, target = _prepare(X, loci, target, rng, inplace)
    k = len(loci)
    s = _sign_vector(k).astype(float)
    before = _table(X, loci)
    c = before.astype(float)
    lo = -float(np.min(c[s > 0]))
    hi = float(np.min(c[s < 0]))
    if hi - lo < 2:
        raise ValueError("table margins leave no room for a log-linear plant")

    def h(d):
        return float(np.sum(s * np.log(c + d * s))) / (1 << k) - lam

    w = hi - lo
    a, b = lo + 1e-9 * w, hi - 1e-9 * w
    if h(a) > 0:
        d = a
    elif h(b) < 0:
        d = b
    else:
        d = optimize.brentq(h, a, b, xtol=1e-12)
    D = int(round(d))
    D = min(max(D, int(math.ceil(lo)) + 1), int(math.floor(hi)) - 1)
    n = _shift(X, loci, target, D, rng)
    after = _table(X, loci)
    return X, PlantTruth("loglinear", loci, target, D, n, before, after, float(lam),
                         _loglin_lambda(after))


# ---------------------------------------------------------------------------
# Groups with block log-linear models (M9 group contrast gates)
# ---------------------------------------------------------------------------

def block_loglinear_probs(k: int, theta: float, main, pair=None) -> np.ndarray:
    """Probabilities of the 2^k patterns (cell bit j = site j) of the log-linear model
    ``ln p(x) = const + sum_j main_j x_j + sum_{i<j} pair_ij x_i x_j + (theta / 2^k) s_x``.

    ``theta`` is on the engine's scale: the k-way log contrast ``sum_x s_x ln p(x)``
    (:func:`hgsse.reference.g2_stratified`'s theta); for k = 2 the pairwise term is the
    k-way term, so ``pair`` must be None.  ``main``: (k,) logits; ``pair``: (k, k) (upper
    triangle used) or None.  Higher non-top orders are zero."""
    x = np.arange(1 << k)
    bits = ((x[:, None] >> np.arange(k)[None, :]) & 1).astype(float)
    eta = bits @ np.asarray(main, dtype=float).reshape(k)
    if pair is not None:
        if k == 2:
            raise ValueError("for k = 2 the pairwise term is the k-way term: use theta")
        P = np.asarray(pair, dtype=float).reshape(k, k)
        for i in range(k):
            for j in range(i + 1, k):
                eta = eta + P[i, j] * bits[:, i] * bits[:, j]
    eta = eta + float(theta) / (1 << k) * _sign_vector(k)
    p = np.exp(eta - eta.max())
    return p / p.sum()


def binary_groups_blocks(sizes: Sequence[int], n_blocks: int, k: int, theta, *,
                         maf=(0.1, 0.5), pair_sd: float = 0.0, group_maf_shift: float = 0.0,
                         seed=None):
    """Samples of several groups whose sites come in independent blocks of k consecutive
    sites, each block drawn from :func:`block_loglinear_probs` (M9 contrast gates).

    ``sizes``: samples per group; ``theta``: k-way log contrast per (group, block) (scalar,
    (G,), (n_blocks,) or (G, n_blocks)); main effects are the logits of per-site
    frequencies from :func:`draw_freqs` (shared by the groups) plus, per group, a
    ``N(0, group_maf_shift)`` logit shift per site (different marginals per group); pairwise
    terms ``N(0, pair_sd)`` drawn independently per group and block (different LD per group;
    ignored for k = 2).  Sites of different blocks are independent, so a tuple that spans
    blocks has no k-way term in any group.

    Returns ``(X (M, n_blocks * k) uint8, groups (M,) int64, truth dict)``; ``truth`` has
    ``theta`` (G, n_blocks), ``probs`` (G, n_blocks, 2^k), ``block_loci`` (n_blocks, k).
    """
    rng = _rng(seed)
    sizes = [int(s) for s in sizes]
    G = len(sizes)
    L = n_blocks * k
    t = np.asarray(theta, dtype=float)
    if t.ndim == 0:
        th = np.full((G, n_blocks), float(t))
    elif t.ndim == 1 and t.size == G:          # per group (checked first)
        th = np.repeat(t[:, None], n_blocks, axis=1)
    elif t.ndim == 1 and t.size == n_blocks:   # per block, shared by the groups
        th = np.repeat(t[None, :], G, axis=0)
    elif t.shape == (G, n_blocks):
        th = t.copy()
    else:
        raise ValueError("theta must be a scalar, (G,), (n_blocks,) or (G, n_blocks)")
    f = draw_freqs(L, maf, rng)
    base = np.log(f / (1 - f))
    probs = np.empty((G, n_blocks, 1 << k))
    X = np.empty((sum(sizes), L), dtype=np.uint8)
    groups = np.repeat(np.arange(G, dtype=np.int64), sizes)
    pw = 1 << np.arange(k)
    row = 0
    for g in range(G):
        logit = base + (rng.normal(0.0, group_maf_shift, L) if group_maf_shift > 0 else 0.0)
        for b in range(n_blocks):
            sl = slice(b * k, (b + 1) * k)
            pair = rng.normal(0.0, pair_sd, (k, k)) if (pair_sd > 0 and k > 2) else None
            p = block_loglinear_probs(k, th[g, b], logit[sl], pair)
            probs[g, b] = p
            cells = rng.choice(1 << k, size=sizes[g], p=p)
            X[row:row + sizes[g], sl] = ((cells[:, None] & pw[None, :]) > 0).astype(np.uint8)
        row += sizes[g]
    loci = np.arange(L).reshape(n_blocks, k)
    return X, groups, dict(theta=th, probs=probs, block_loci=loci, sizes=sizes)


# ---------------------------------------------------------------------------
# Decoys and benchmark
# ---------------------------------------------------------------------------

def insert_decoy(X, start: int, size: int, flip_rate: float = 0.02, rng=None,
                 inplace: bool = False):
    """Overwrite columns ``start+1 .. start+size-1`` with a noisy-copy chain:
    ``X[:, j] = X[:, j-1] XOR Bernoulli(flip_rate)``.

    Tuples entirely inside the clique form an exact Markov chain (no k-way
    interaction for k >= 3; g2 ~ chi2_1) yet have large |coinfo|.  Tuples that
    mix clique sites with the site after the clique are only interaction-free if
    the background is independent of the clique (e.g. iid); on an LD background
    use :func:`make_benchmark`, which builds cliques into the chain itself.
    """
    rng = _rng(rng)
    X = np.asarray(X)
    if not inplace:
        X = X.copy()
    for j in range(start + 1, start + size):
        X[:, j] = X[:, j - 1] ^ (rng.random(X.shape[0]) < flip_rate)
    return X, DecoyTruth(tuple(range(start, start + size)), None, flip_rate)


def make_benchmark(M: int = 1000, L: int = 200, plants: Sequence = (3,), eps=0.5,
                   plant_span: int = 6, plant_loci: Sequence | None = None,
                   plant_maf: float = 0.5, n_decoys: int = 3, decoy_size: int = 5,
                   decoy_rho: float = 0.95, decoy_maf: float = 0.4, rho: float = 0.3,
                   maf=(0.2, 0.5), eps_mode: str = "added", parity="auto",
                   on_infeasible: str = "raise", seed=0):
    """LD background + decoy cliques + planted XORs, with ground truth.

    * Background: one Markov chain (:func:`binary_ld`) with lag-1 correlation
      ``rho``.  Decoy cliques are segments of ``decoy_size`` consecutive sites
      with frequency ``decoy_maf`` and lag-1 correlation ``decoy_rho`` built into
      the same chain, so before planting the whole dataset is an exact Markov
      chain: no tuple has a k-way interaction.
    * Plants: ``plants`` lists the orders k; each plant is placed at random in a
      free region with loci ``a, a+o_1, .., a+o_{k-1}``, ``o_{k-1} <= plant_span``
      (or give ``plant_loci`` explicitly — any geometry, e.g. split).  Plant sites
      have frequency ``plant_maf``.  ``eps`` is a float or one value per plant;
      planted with :func:`plant_xor` (``eps_mode`` default ``"added"``,
      ``parity`` default ``"auto"``, ``on_infeasible`` passed through).
    Regions of plants and decoys are separated by >= ``plant_span`` sites.

    Returns ``(X, BenchmarkTruth)``.
    """
    rng = _rng(seed)
    f = draw_freqs(L, maf, rng)
    r = np.full(max(L - 1, 0), float(rho))
    occupied = np.zeros(L, dtype=bool)
    pad = plant_span

    def place(width: int) -> int:
        cand = [a for a in range(0, L - width + 1)
                if not occupied[max(0, a - pad):min(L, a + width + pad)].any()]
        if not cand:
            raise ValueError("benchmark too crowded; increase L")
        a = int(rng.choice(cand))
        occupied[a:a + width] = True
        return a

    if plant_loci is None:
        plant_loci = []
        for k in plants:
            a = place(plant_span + 1)
            offs = np.sort(rng.choice(np.arange(1, plant_span + 1), size=k - 1, replace=False))
            plant_loci.append(tuple([a] + [a + int(o) for o in offs]))
    else:
        plant_loci = [tuple(sorted(int(x) for x in pl)) for pl in plant_loci]
        for pl in plant_loci:
            occupied[min(pl):max(pl) + 1] = True
    decoys = []
    for _ in range(n_decoys):
        a = place(decoy_size)
        f[a:a + decoy_size] = decoy_maf
        r[a:a + decoy_size - 1] = decoy_rho
        decoys.append(DecoyTruth(tuple(range(a, a + decoy_size)), decoy_rho, None))
    for pl in plant_loci:
        f[list(pl)] = plant_maf
    X, bg = binary_ld(M, L, maf=f, rho=r, seed=rng)
    eps_list = np.broadcast_to(np.asarray(eps, dtype=float), (len(plant_loci),))
    truths = []
    for pl, e in zip(plant_loci, eps_list):
        X, t = plant_xor(X, pl, float(e), rng, eps_mode=eps_mode, parity=parity,
                         on_infeasible=on_infeasible, inplace=True)
        truths.append(t)
    return X, BenchmarkTruth(bg, decoys, truths, seed)
