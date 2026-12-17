"""Sample hygiene helpers (M7.2): duplicates, identity clusters, relatedness, alignment cleaning.

Every test in HGSSE assumes independent samples.  Real data break that in three common
ways, and each needs a different tool (docs/STATISTICS.md, "Related samples"):

* **Exact duplicates** (PCR duplicates, repeated reads, identical sequences):
  :func:`collapse_duplicates`, then scan the unique rows.
* **Relatedness** (siblings, tetrads, close relatives): one sample per related group
  (:func:`one_per_group`), not strata.  Families are far smaller than any sensible
  ``min_stratum_size``, and strata of size 2–4 are dropped by the engine or, if kept, give
  a biased common-effect estimate (Neyman–Scott).  :func:`relatedness` measures it and can
  infer groups.
* **Redundancy in alignments** (near-identical sequences, clades): :func:`identity_clusters`,
  either as a filter (one representative per cluster) or as sample strata
  (``scan(..., strata=clusters.labels)`` after :func:`strata_from_groups`).
* **Gappy alignments**: :func:`clean_alignment` drops gappy columns and fragment rows.

No sample weights: the engine counts samples.  Everything here is NumPy only (no compiled
extension needed) and deterministic (seeded where random).

Input forms (``seq``) accepted everywhere: a 2-D integer / boolean / float array, a 2-D
array of single characters (``"S1"`` / ``"U1"``), a list (or 1-D array) of equal-length
strings or bytes.  Outputs that return rows return them in the input's form.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "Duplicates", "collapse_duplicates",
    "IdentityClusters", "identity_clusters", "pairwise_identity",
    "Relatedness", "relatedness",
    "CleanAlignment", "clean_alignment",
    "GroupStrata", "strata_from_groups", "one_per_group", "compare_groups",
    "DEFAULT_MISSING_CHARS",
]

#: Characters treated as missing in character input unless ``missing=`` says otherwise.
#: ``N`` (DNA) and ``X`` (protein) are *not* included by default because ``N`` is
#: asparagine in protein alignments; pass ``missing="-.N"`` or ``missing="-.X"`` explicitly.
DEFAULT_MISSING_CHARS = "-."


# ---------------------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------------------
def _is_string_rows(seq) -> bool:
    if isinstance(seq, (list, tuple)):
        return len(seq) > 0 and all(isinstance(s, (str, bytes)) for s in seq)
    if isinstance(seq, np.ndarray):
        return seq.ndim == 1 and seq.dtype.kind in "SUO"
    return False


def _string_rows_to_matrix(rows) -> np.ndarray | None:
    """Equal-length strings / bytes -> (M, L) uint8 (ASCII) or uint32 (other) matrix; None if
    the lengths differ."""
    rows = list(rows)
    if not rows:
        return np.zeros((0, 0), np.uint8)
    lens = {len(r) for r in rows}
    if len(lens) != 1:
        return None
    L = lens.pop()
    if all(isinstance(r, bytes) for r in rows):
        return np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(len(rows), L).copy()
    rows = [r.decode("latin-1") if isinstance(r, bytes) else str(r) for r in rows]
    joined = "".join(rows)
    if joined.isascii():
        return np.frombuffer(joined.encode("ascii"), dtype=np.uint8).reshape(len(rows), L).copy()
    return np.frombuffer(joined.encode("utf-32-le"), dtype=np.uint32).reshape(len(rows), L).copy()


def _as_matrix(seq) -> tuple[np.ndarray, str]:
    """2-D matrix view of ``seq`` and its kind: ``"char"`` (code points), ``"int"``,
    ``"float"``."""
    if _is_string_rows(seq):
        m = _string_rows_to_matrix(seq.tolist() if isinstance(seq, np.ndarray) else seq)
        if m is None:
            raise ValueError("sequences have different lengths")
        return m, "char"
    arr = np.asarray(seq)
    if arr.ndim != 2:
        raise ValueError(f"seq must be 2-D (samples x sites) or a list of strings, got shape "
                         f"{arr.shape}")
    k = arr.dtype.kind
    if k == "S":
        if arr.dtype.itemsize != 1:
            raise ValueError("character input must hold one character per element")
        return np.ascontiguousarray(arr).view(np.uint8), "char"
    if k == "U":
        if arr.dtype.itemsize != 4:
            raise ValueError("character input must hold one character per element")
        return np.ascontiguousarray(arr).view(np.uint32), "char"
    if k == "b":
        return arr.astype(np.uint8), "int"
    if k in "iu":
        return arr, "int"
    if k == "f":
        return arr, "float"
    raise TypeError(f"unsupported dtype {arr.dtype}")


def _take_rows(seq, idx):
    """Rows ``idx`` of ``seq`` in the input's form."""
    idx = np.asarray(idx, dtype=np.int64)
    if isinstance(seq, (list, tuple)):
        return [seq[int(i)] for i in idx]
    return np.asarray(seq)[idx]


def _take_cells(seq, rows, cols):
    """Sub-matrix ``seq[rows][:, cols]`` in the input's form."""
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    if _is_string_rows(seq):
        lst = seq.tolist() if isinstance(seq, np.ndarray) else list(seq)
        out = []
        for i in rows:
            s = lst[int(i)]
            if isinstance(s, bytes):
                out.append(bytes(s[int(c)] for c in cols))
            else:
                out.append("".join(s[int(c)] for c in cols))
        if isinstance(seq, np.ndarray):
            return np.asarray(out, dtype=seq.dtype if out else seq.dtype)
        return out
    return np.asarray(seq)[np.ix_(rows, cols)]


def _codes(seq, missing=None) -> tuple[np.ndarray, int]:
    """Dense symbol codes (M, L) int16 in ``0..S-1`` with -1 for missing, and S.

    Missing: integer input -- negative values, plus any value in ``missing``; float input --
    NaN, plus ``missing``; character input -- the characters of ``missing`` (default
    :data:`DEFAULT_MISSING_CHARS`)."""
    m, kind = _as_matrix(seq)
    M, L = m.shape
    if kind == "char":
        chars = DEFAULT_MISSING_CHARS if missing is None else missing
        miss_vals = [ord(c) if isinstance(c, str) else int(c) for c in chars]
        v = m.astype(np.int64)
        miss = np.isin(v, miss_vals) if miss_vals else np.zeros(v.shape, bool)
    elif kind == "float":
        miss = ~np.isfinite(m)
        if missing is not None:
            miss |= np.isin(m, np.asarray(list(missing), dtype=np.float64))
        v = np.where(miss, 0, m)
        if np.any(v != np.round(v)):
            raise ValueError("float input must hold integral codes (or NaN for missing)")
        v = v.astype(np.int64)
    else:
        v = m.astype(np.int64)
        miss = v < 0
        if missing is not None:
            miss |= np.isin(v, np.asarray(list(missing), dtype=np.int64))
    present = np.unique(v[~miss]) if M and L else np.zeros(0, np.int64)
    S = int(present.size)
    if S > 32767:
        raise ValueError("too many distinct symbols")
    codes = np.full((M, L), -1, dtype=np.int16)
    if S:
        codes[~miss] = np.searchsorted(present, v[~miss]).astype(np.int16)
    return codes, max(S, 1)


# ---------------------------------------------------------------------------------------
# Duplicates
# ---------------------------------------------------------------------------------------
@dataclass
class Duplicates:
    """Result of :func:`collapse_duplicates`.  Unpacks as ``unique, counts, index``.

    unique : the distinct rows, in order of first occurrence, in the input's form
    counts : (n_unique,) int64 number of copies of each distinct row
    index  : (M,) int64 position in ``unique`` of every input row (``unique[index]``
             reproduces the input)
    first  : (n_unique,) int64 input row of each distinct row's first occurrence
    """

    unique: object
    counts: np.ndarray
    index: np.ndarray
    first: np.ndarray

    def __iter__(self):
        return iter((self.unique, self.counts, self.index))

    @property
    def n_samples(self) -> int:
        return int(self.index.shape[0])

    @property
    def n_unique(self) -> int:
        return int(self.counts.shape[0])

    @property
    def duplicate_fraction(self) -> float:
        """1 - n_unique / n_samples (the share of rows that are extra copies)."""
        return 1.0 - self.n_unique / self.n_samples if self.n_samples else 0.0

    def summary(self) -> dict:
        c = self.counts
        return dict(n_samples=self.n_samples, n_unique=self.n_unique,
                    duplicate_fraction=self.duplicate_fraction,
                    max_count=int(c.max()) if c.size else 0,
                    n_rows_with_copies=int(np.sum(c > 1)),
                    frac_samples_in_top1pct_rows=(
                        float(np.sort(c)[::-1][:max(1, c.size // 100)].sum() / c.sum())
                        if c.size else 0.0))


def collapse_duplicates(seq) -> Duplicates:
    """Collapse identical rows (samples) of ``seq``.

    Rows are identical when every element is equal (missing symbols compare as ordinary
    symbols; for float input ``-0.0`` equals ``0.0`` and NaNs in the same places are equal).
    Deterministic: distinct rows are listed in order of their first occurrence.  Works on
    integer / character matrices and on lists of strings (equal lengths are hashed as one
    byte block per row: about 0.1 s for 100,000 reads of length 40; unequal-length strings
    fall back to a dictionary).

    Duplicates (PCR jackpots, repeated reads) inflate every order of the k-way test: a row
    present c times contributes its combination c times.  Scan ``result.unique``; the
    counts are reported for information and are *not* used as weights.
    """
    if _is_string_rows(seq):
        rows = seq.tolist() if isinstance(seq, np.ndarray) else list(seq)
        m = _string_rows_to_matrix(rows)
        if m is None:   # unequal lengths: dictionary
            pos: dict = {}
            index = np.empty(len(rows), np.int64)
            first = []
            for i, r in enumerate(rows):
                j = pos.get(r)
                if j is None:
                    j = pos[r] = len(first)
                    first.append(i)
                index[i] = j
            first = np.asarray(first, np.int64)
            counts = np.bincount(index, minlength=first.size).astype(np.int64)
            return Duplicates(_take_rows(seq, first), counts, index, first)
    else:
        m, kind = _as_matrix(seq)
        if kind == "float":
            m = np.where(np.isnan(m), np.nan, m + 0.0)   # canonical -0.0 / NaN bytes
    M = m.shape[0]
    if M == 0:
        z = np.zeros(0, np.int64)
        return Duplicates(_take_rows(seq, z), z, z, z)
    m = np.ascontiguousarray(m)
    width = m.dtype.itemsize * m.shape[1]
    v = m.view(np.dtype((np.void, width))).reshape(M) if width else np.zeros(M, np.int8)
    _, first, inv, counts = np.unique(v, return_index=True, return_inverse=True,
                                      return_counts=True)
    inv = inv.reshape(-1)
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    first = first[order].astype(np.int64)
    return Duplicates(_take_rows(seq, first), counts[order].astype(np.int64),
                      rank[inv].astype(np.int64), first)


# ---------------------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------------------
def _onehot(codes: np.ndarray, S: int) -> tuple[np.ndarray, np.ndarray]:
    """(B, L*S) float32 one-hot of the present symbols and (B, L) float32 presence."""
    B, L = codes.shape
    X = np.zeros((B, L * S), np.float32)
    r, c = np.nonzero(codes >= 0)
    X[r, c * S + codes[r, c]] = 1.0
    return X, (codes >= 0).astype(np.float32)


def _identity(Xa, Ga, Xb, Gb, L, ignore_missing):
    """Identity in float64 (the float32 products are exact integer counts)."""
    match = (Xa @ Xb.T).astype(np.float64)
    if ignore_missing:
        over = (Ga @ Gb.T).astype(np.float64)
        return np.where(over > 0, match / np.maximum(over, 1.0), 0.0)
    return match / float(max(L, 1))


def pairwise_identity(a, b=None, *, ignore_missing: bool = True, missing=None) -> np.ndarray:
    """Identity matrix between the rows of ``a`` and ``b`` (default ``a``): see
    :func:`identity_clusters` for the definition.  Dense; for moderate sizes."""
    if b is None:
        ca, S = _codes(a, missing)
        cb = ca
    else:
        # encode both together so that symbol codes agree
        ma, _ = _as_matrix(a)
        stacked = (list(a) + list(b)) if _is_string_rows(a) else np.concatenate(
            [np.asarray(a), np.asarray(b)])
        c, S = _codes(stacked, missing)
        ca, cb = c[:ma.shape[0]], c[ma.shape[0]:]
    Xa, Ga = _onehot(ca, S)
    Xb, Gb = (Xa, Ga) if b is None else _onehot(cb, S)
    return _identity(Xa, Ga, Xb, Gb, ca.shape[1], ignore_missing).astype(np.float64)


@dataclass
class IdentityClusters:
    """Result of :func:`identity_clusters`.

    labels : (M,) int64 cluster per sample, 0..n_clusters-1 in order of the representatives
    representatives : (n_clusters,) int64 sample index of each cluster's representative
        (its first member in input order); keep these rows for a redundancy filter
    sizes : (n_clusters,) int64 cluster sizes
    identity : (M,) float64 identity of each sample to its representative (1 for
        representatives)
    """

    labels: np.ndarray
    representatives: np.ndarray
    sizes: np.ndarray
    identity: np.ndarray
    threshold: float
    ignore_missing: bool
    assign: str
    seconds: float = 0.0

    @property
    def n_clusters(self) -> int:
        return int(self.representatives.shape[0])

    def keep_mask(self) -> np.ndarray:
        """Boolean mask of the representatives (one sample per cluster)."""
        m = np.zeros(self.labels.shape[0], bool)
        m[self.representatives] = True
        return m

    def strata(self, min_size: int | None = None, small: str = "merge") -> "GroupStrata":
        """Cluster labels as ``strata=`` labels (:func:`strata_from_groups`)."""
        return strata_from_groups(self.labels, min_size=min_size, small=small)

    def summary(self) -> dict:
        s = self.sizes
        return dict(threshold=self.threshold, ignore_missing=self.ignore_missing,
                    assign=self.assign, n_samples=int(self.labels.shape[0]),
                    n_clusters=self.n_clusters, n_singletons=int(np.sum(s == 1)),
                    largest=int(s.max()) if s.size else 0,
                    n_clusters_ge_20=int(np.sum(s >= 20)),
                    frac_samples_in_clusters_ge_20=float(s[s >= 20].sum() / max(s.sum(), 1)),
                    seconds=self.seconds)


def identity_clusters(seq, threshold: float, *, ignore_missing: bool = True, missing=None,
                      assign: str = "best", block: int = 1024) -> IdentityClusters:
    """Greedy identity clustering in input order (deterministic).

    **Identity** of two samples is the fraction of identical positions:

    * ``ignore_missing=True`` (default): identical observed symbols divided by the
      number of positions observed in *both* samples (positions missing in either are
      ignored); 0 when the two share no observed position.
    * ``ignore_missing=False``: identical observed symbols divided by the full length L.
      A missing position never matches anything, not even another missing one, so fragments
      have low identity to everything.

    Missing symbols: negative integer codes (and NaN for floats); for character input the
    characters in ``missing`` (default ``"-."``; pass e.g. ``"-.X"`` for protein or
    ``"-.N"`` for DNA).  Integer ``missing`` values are added to the negative codes.

    **Algorithm** (CD-HIT-like greedy): samples are visited in input order; a sample whose
    identity to some existing representative is ``>= threshold`` joins a cluster (with
    ``assign="best"`` the most identical representative, ties to the earliest; with
    ``assign="first"`` the earliest representative above the threshold), otherwise it
    becomes a new representative.  The first sample is always a representative, so the set
    of representatives is exactly the classic greedy redundancy filter "keep a sequence if
    its identity to every kept sequence is < threshold".  Order the input (for example the
    query first, or by decreasing coverage) to control which member represents a cluster.

    Vectorised in blocks of ``block`` samples (one-hot float32 matrix products against the
    representatives; memory about ``n_representatives * L * n_symbols * 4`` bytes).

    Use ``result.representatives`` as a redundancy filter, or ``result.labels`` as
    ``strata=`` (via :func:`strata_from_groups`; clusters below ``min_stratum_size`` are
    otherwise dropped by the engine).
    """
    import time

    t0 = time.time()
    thr = float(threshold)
    if not 0.0 <= thr <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if assign not in ("best", "first"):
        raise ValueError("assign must be 'best' or 'first'")
    codes, S = _codes(seq, missing)
    M, L = codes.shape
    labels = np.full(M, -1, np.int64)
    ident = np.zeros(M, np.float64)
    reps: list[int] = []
    cap = 256
    RX = np.zeros((cap, L * S), np.float32)
    RG = np.zeros((cap, L), np.float32)
    nrep = 0
    for s in range(0, M, block):
        X, G = _onehot(codes[s:s + block], S)
        B = X.shape[0]
        if nrep:
            P = _identity(X, G, RX[:nrep], RG[:nrep], L, ignore_missing)
            if assign == "best":
                pj = P.argmax(axis=1)
                pv = P[np.arange(B), pj]
            else:
                ok = P >= thr
                pj = np.where(ok.any(axis=1), ok.argmax(axis=1), 0)
                pv = np.where(ok.any(axis=1), P[np.arange(B), pj], -1.0)
        else:
            pj = np.zeros(B, np.int64)
            pv = np.full(B, -1.0)
        Q = _identity(X, G, X, G, L, ignore_missing)
        new_local: list[int] = []        # block rows that became representatives
        new_cid: list[int] = []
        for a in range(B):
            best_v, best_c = (pv[a], int(pj[a])) if pv[a] >= thr else (-1.0, -1)
            if new_local:
                qv = Q[a, new_local]
                if assign == "best":
                    j = int(qv.argmax())
                    if qv[j] >= thr and qv[j] > best_v:
                        best_v, best_c = float(qv[j]), new_cid[j]
                elif best_c < 0:
                    hit = np.flatnonzero(qv >= thr)
                    if hit.size:
                        best_v, best_c = float(qv[hit[0]]), new_cid[int(hit[0])]
            if best_c >= 0:
                labels[s + a] = best_c
                ident[s + a] = best_v
            else:
                cid = len(reps)
                reps.append(s + a)
                labels[s + a] = cid
                ident[s + a] = 1.0
                new_local.append(a)
                new_cid.append(cid)
        if new_local:
            need = nrep + len(new_local)
            if need > RX.shape[0]:
                newcap = max(need, 2 * RX.shape[0])
                RX = np.concatenate([RX[:nrep], np.zeros((newcap - nrep, L * S), np.float32)])
                RG = np.concatenate([RG[:nrep], np.zeros((newcap - nrep, L), np.float32)])
            RX[nrep:need] = X[new_local]
            RG[nrep:need] = G[new_local]
            nrep = need
    reps_arr = np.asarray(reps, np.int64)
    sizes = np.bincount(labels, minlength=reps_arr.size).astype(np.int64)
    return IdentityClusters(labels, reps_arr, sizes, ident, thr, bool(ignore_missing), assign,
                            seconds=time.time() - t0)


# ---------------------------------------------------------------------------------------
# Relatedness
# ---------------------------------------------------------------------------------------
_Q_LEVELS = (0.0001, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 0.9999)
_NBINS = 10000


@dataclass
class Relatedness:
    """Result of :func:`relatedness` (``to_dict()`` for a JSON-safe summary).

    Pairwise identity-by-state (IBS) = fraction of markers at which two samples carry the
    same symbol (markers missing in either sample ignored).  ``groups`` holds connected
    components of the pairs selected by ``group`` (None if not requested).
    """

    n_samples: int
    n_markers_ibs: int
    all_pairs: bool
    n_pairs: int
    ibs_mean: float
    ibs_sd: float
    ibs_min: float
    ibs_max: float
    quantiles: dict
    expected_ibs_mean: float
    expected_ibs_sd: float
    low: float
    high: float
    n_pairs_low: int
    n_pairs_high: int
    n_pairs_low_expected: float
    n_pairs_high_expected: float
    freq_sd_observed: float | None
    freq_sd_binomial: float | None
    expected_freq: float | None
    n_markers_freq: int
    group: str | None = None
    groups: np.ndarray | None = field(default=None, repr=False)
    seconds: float = 0.0

    @property
    def freq_sd_ratio(self) -> float | None:
        if self.freq_sd_observed is None or not self.freq_sd_binomial:
            return None
        return self.freq_sd_observed / self.freq_sd_binomial

    @property
    def n_groups(self) -> int | None:
        return None if self.groups is None else int(self.groups.max() + 1 if self.groups.size else 0)

    @property
    def group_size_counts(self) -> dict | None:
        if self.groups is None:
            return None
        sz = np.bincount(self.groups)
        return {int(s): int(c) for s, c in enumerate(np.bincount(sz)) if c and s}

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in (
            "n_samples", "n_markers_ibs", "all_pairs", "n_pairs", "ibs_mean", "ibs_sd",
            "ibs_min", "ibs_max", "expected_ibs_mean", "expected_ibs_sd", "low", "high",
            "n_pairs_low", "n_pairs_high", "n_pairs_low_expected", "n_pairs_high_expected",
            "freq_sd_observed", "freq_sd_binomial", "expected_freq", "n_markers_freq",
            "group", "seconds")}
        d["quantiles"] = {str(k): v for k, v in self.quantiles.items()}
        d["freq_sd_ratio"] = self.freq_sd_ratio
        d["n_groups"] = self.n_groups
        d["group_size_counts"] = self.group_size_counts
        return d


def _first_appearance(labels: np.ndarray) -> np.ndarray:
    """Relabel to 0..G-1 in order of first appearance."""
    _, first, inv = np.unique(labels, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    return rank[inv.reshape(-1)].astype(np.int64)


def relatedness(seq, *, low: float = 0.30, high: float = 0.70, ibs_markers=None,
                group: str | None = None, expected_freq: float | None = 0.5,
                max_pairs: int = 50_000_000, n_pairs: int = 200_000, seed: int = 0,
                missing=None, block: int = 512) -> Relatedness:
    """Relatedness diagnostic for haplotype / binary data (any alphabet works for IBS).

    **Pairwise IBS** on the markers ``ibs_markers`` (an int step, e.g. 10 for every 10th
    marker, an index array, or None for all): all pairs when ``M(M-1)/2 <= max_pairs``
    (blocked one-hot matrix products: exact counts), otherwise ``n_pairs`` random pairs
    (seeded).  Reported: mean, SD, extreme values, quantiles, and the numbers of pairs below
    ``low`` (the *low tail*) and above ``high`` (the *high tail*), next to the counts a
    normal distribution with the bulk's median and robust SD (from the interquartile range)
    would put there.  Close relatives and duplicates make a heavy high tail.  Complementary
    samples make a heavy *low* tail: spores of one yeast tetrad are 2:2 at every locus, so
    sibling spores share fewer alleles than unrelated ones.  ``expected_ibs_mean`` /
    ``_sd`` are the values for independent samples and independent markers given the
    observed frequencies (LD widens the real spread, so the SD is a lower bound).

    **Allele-frequency dispersion** (binary data, all markers): SD across markers of the
    observed frequency of the second symbol, against the binomial sampling SD
    ``sqrt(p (1 - p) / M)`` at ``expected_freq``.  This is meaningful when every marker has
    the same expected frequency (a cross: 0.5).  An observed SD well *below* the binomial
    one is the tetrad signature: 2:2 segregation pins each tetrad at 0.5.  Pass
    ``expected_freq=None`` for natural populations (the check is skipped).

    **Groups** (optional, all-pairs mode only): connected components of the pairs with
    IBS < ``low`` (``group="low"``), > ``high`` (``"high"``) or either (``"both"``);
    labels 0..G-1 in order of first appearance, singletons included.  Use them with
    :func:`one_per_group`.
    """
    import time

    t0 = time.time()
    if group not in (None, "low", "high", "both"):
        raise ValueError("group must be None, 'low', 'high' or 'both'")
    codes_all, S = _codes(seq, missing)
    M, Lall = codes_all.shape
    # allele-frequency dispersion (binary data)
    fsd_obs = fsd_bin = None
    if S <= 2 and Lall:
        obs = codes_all >= 0
        nobs = obs.sum(axis=0)
        okm = nobs > 0
        f = (codes_all == 1).sum(axis=0)[okm] / nobs[okm]
        fsd_obs = float(f.std()) if f.size else None
        if expected_freq is not None and f.size:
            p0 = float(expected_freq)
            fsd_bin = float(np.sqrt(p0 * (1 - p0) / np.mean(nobs[okm])))
    if ibs_markers is None:
        codes = codes_all
    elif np.isscalar(ibs_markers):
        codes = codes_all[:, ::int(ibs_markers)]
    else:
        codes = codes_all[:, np.asarray(ibs_markers, dtype=np.int64)]
    codes = np.ascontiguousarray(codes)
    L = codes.shape[1]
    # expected IBS for independent samples / markers
    obs = codes >= 0
    nobs = np.maximum(obs.sum(axis=0), 1)
    q = np.zeros(L)
    for s_ in range(S):
        p = (codes == s_).sum(axis=0) / nobs
        q += p * p
    e_mean = float(q.mean()) if L else float("nan")
    e_sd = float(np.sqrt(np.sum(q * (1 - q))) / L) if L else float("nan")

    total_pairs = M * (M - 1) // 2
    all_pairs = total_pairs <= int(max_pairs)
    if group is not None and not all_pairs:
        raise ValueError("grouping needs all pairs: raise max_pairs or pass group=None")
    hist = np.zeros(_NBINS + 1, np.int64)
    s1 = s2 = 0.0
    vmin, vmax = np.inf, -np.inf
    n_low = n_high = 0
    edges_i, edges_j = [], []
    no_missing = bool(obs.all())
    binary_fast = S <= 2 and no_missing

    def accumulate(v, ii=None, jj=None):
        nonlocal s1, s2, vmin, vmax, n_low, n_high
        if v.size == 0:
            return
        hist[:] += np.bincount(np.minimum((v * _NBINS).astype(np.int64), _NBINS),
                               minlength=_NBINS + 1)
        s1 += float(v.sum())
        s2 += float(np.square(v).sum())
        vmin = min(vmin, float(v.min()))
        vmax = max(vmax, float(v.max()))
        lo = v < low
        hi = v > high
        n_low += int(lo.sum())
        n_high += int(hi.sum())
        if group is not None and ii is not None:
            sel = lo if group == "low" else hi if group == "high" else (lo | hi)
            if sel.any():
                edges_i.append(ii[sel])
                edges_j.append(jj[sel])

    if all_pairs:
        if binary_fast:
            P = codes.astype(np.float32) * 2 - 1
        else:
            X, G = _onehot(codes, S)
        for s in range(0, M, block):
            e = min(M, s + block)
            if binary_fast:
                ID = ((P[s:e] @ P[s:].T).astype(np.float64) + L) / (2.0 * L)
            else:
                ID = _identity(X[s:e], G[s:e], X[s:], G[s:], L, True)
            ii, jj = np.triu_indices(e - s, 1, m=M - s)
            v = ID[ii, jj].astype(np.float64)
            accumulate(v, ii + s, jj + s)
        npairs = total_pairs
    else:
        rng = np.random.default_rng(seed)
        npairs = int(n_pairs)
        i = rng.integers(0, M, npairs)
        j = rng.integers(0, M - 1, npairs)
        j = np.where(j >= i, j + 1, j)
        for s in range(0, npairs, 4096):
            a, b = codes[i[s:s + 4096]], codes[j[s:s + 4096]]
            both = (a >= 0) & (b >= 0)
            same = (a == b) & both
            v = same.sum(axis=1) / np.maximum(both.sum(axis=1), 1)
            accumulate(v.astype(np.float64))
    n = max(npairs, 1)
    mean = s1 / n
    sd = float(np.sqrt(max(s2 / n - mean * mean, 0.0)))
    cdf = np.cumsum(hist)
    quant = {}
    for ql in _Q_LEVELS:
        b = int(np.searchsorted(cdf, ql * cdf[-1], side="left")) if cdf[-1] else 0
        quant[ql] = (b + 0.5) / _NBINS
    # normal reference from the bulk (median, IQR / 1.349)
    from math import erf, sqrt

    med = quant[0.5]
    rsd = max((quant[0.75] - quant[0.25]) / 1.349, 1e-12)

    def ncdf(x):
        return 0.5 * (1 + erf((x - med) / (rsd * sqrt(2))))

    groups = None
    if group is not None:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        ei = np.concatenate(edges_i) if edges_i else np.zeros(0, np.int64)
        ej = np.concatenate(edges_j) if edges_j else np.zeros(0, np.int64)
        A = coo_matrix((np.ones(ei.size), (ei, ej)), shape=(M, M))
        _, lab = connected_components(A, directed=False)
        groups = _first_appearance(lab)
    return Relatedness(
        n_samples=int(M), n_markers_ibs=int(L), all_pairs=bool(all_pairs), n_pairs=int(npairs),
        ibs_mean=float(mean), ibs_sd=sd, ibs_min=float(vmin), ibs_max=float(vmax),
        quantiles=quant, expected_ibs_mean=e_mean, expected_ibs_sd=e_sd,
        low=float(low), high=float(high), n_pairs_low=int(n_low), n_pairs_high=int(n_high),
        n_pairs_low_expected=float(npairs * ncdf(low)),
        n_pairs_high_expected=float(npairs * (1 - ncdf(high))),
        freq_sd_observed=fsd_obs, freq_sd_binomial=fsd_bin,
        expected_freq=None if expected_freq is None else float(expected_freq),
        n_markers_freq=int(Lall), group=group, groups=groups, seconds=time.time() - t0)


# ---------------------------------------------------------------------------------------
# Groups -> selections and strata
# ---------------------------------------------------------------------------------------
def one_per_group(groups, *, seed: int = 0, method: str = "random") -> np.ndarray:
    """Sorted sample indices with exactly one sample per group label.

    ``method="random"``: a uniformly random member (seeded, deterministic);
    ``"first"``: the first member in input order.  Every distinct label is a group,
    singletons included.  This is the remedy for relatedness (siblings, tetrads, close
    relatives): strata cannot express groups this small (see :func:`strata_from_groups`).
    """
    g = np.asarray(groups)
    if g.ndim != 1:
        raise ValueError("groups must be 1-D")
    if g.size == 0:
        return np.zeros(0, np.int64)
    _, inv = np.unique(g, return_inverse=True)
    inv = inv.reshape(-1)
    if method == "first":
        key = np.arange(g.size, dtype=np.float64)
    elif method == "random":
        key = np.random.default_rng(seed).random(g.size)
    else:
        raise ValueError("method must be 'random' or 'first'")
    order = np.lexsort((key, inv))
    start = np.r_[True, inv[order][1:] != inv[order][:-1]]
    return np.sort(order[start]).astype(np.int64)


@dataclass
class GroupStrata:
    """Result of :func:`strata_from_groups`.

    labels : (M,) int64 stratum label per sample (pass as ``strata=``; with
        ``small="drop"`` pass ``labels[keep]`` and scan the rows ``keep``)
    keep : (M,) bool samples to keep (all True unless ``small="drop"``)
    sizes : stratum sizes (over kept samples), in label order of ``np.unique(labels[keep])``
    """

    labels: np.ndarray
    keep: np.ndarray
    sizes: np.ndarray
    min_size: int
    small: str
    n_groups: int
    n_large_groups: int
    n_small_groups: int
    n_samples_small: int
    n_strata: int
    n_counted: int
    warnings: list = field(default_factory=list)

    def summary(self) -> dict:
        return dict(min_size=self.min_size, small=self.small, n_groups=self.n_groups,
                    n_large_groups=self.n_large_groups, n_small_groups=self.n_small_groups,
                    n_samples_small=self.n_samples_small, n_strata=self.n_strata,
                    n_counted=self.n_counted, n_kept=int(self.keep.sum()),
                    sizes_min=int(self.sizes.min()) if self.sizes.size else 0,
                    sizes_max=int(self.sizes.max()) if self.sizes.size else 0,
                    warnings=list(self.warnings))


def strata_from_groups(groups, *, min_size: int | None = None, small: str = "merge",
                       max_strata: int | None = None) -> GroupStrata:
    """Turn group labels (clusters, families, batches) into ``strata=`` labels.

    The engine leaves strata smaller than ``min_stratum_size`` (default 20) out entirely,
    so groups below ``min_size`` (default: the same 20) need a decision:

    * ``small="merge"`` (default): all small groups become one shared stratum (label -1).
      That stratum is a pooled remainder, not a group: the structure *between* the small
      groups stays in it.  If it is itself smaller than ``min_size`` it is flagged.
    * ``small="drop"``: their samples are removed (``keep`` False).
    * ``small="keep"``: labels unchanged; the engine will skip the small strata, so those
      samples contribute nothing (flagged).

    Large groups keep their own stratum (labels 0..G-1 in order of first appearance).
    Warnings flag the cases where strata cannot express the structure: most samples in
    small groups (typical for families: siblings, tetrads), or more strata than the engine's
    limit (1024).
    """
    from .strata import DEFAULT_MIN_STRATUM_SIZE, MAX_STRATA

    ms = DEFAULT_MIN_STRATUM_SIZE if min_size is None else int(min_size)
    mx = MAX_STRATA if max_strata is None else int(max_strata)
    if small not in ("merge", "drop", "keep"):
        raise ValueError("small must be 'merge', 'drop' or 'keep'")
    g = _first_appearance(np.asarray(groups).reshape(-1))
    M = g.size
    sz = np.bincount(g) if M else np.zeros(0, np.int64)
    big = sz >= ms
    is_small = ~big[g] if M else np.zeros(0, bool)
    keep = np.ones(M, bool)
    if small == "merge":
        newlab = np.full(sz.size, -1, np.int64)
        newlab[big] = np.arange(int(big.sum()))
        labels = newlab[g]
    elif small == "drop":
        newlab = np.full(sz.size, -1, np.int64)
        newlab[big] = np.arange(int(big.sum()))
        labels = newlab[g]
        keep = ~is_small
    else:
        labels = g.copy()
    _, sizes = np.unique(labels[keep], return_counts=True)
    n_small_samples = int(is_small.sum())
    warns = []
    if M and n_small_samples > 0.5 * M:
        warns.append(f"{n_small_samples} of {M} samples are in groups smaller than "
                     f"min_size={ms}: strata cannot express this structure (de-duplicate "
                     f"with one_per_group instead)")
    if small == "merge" and n_small_samples and n_small_samples < ms:
        warns.append(f"the merged stratum of small groups has {n_small_samples} < {ms} "
                     "samples and will be skipped by the engine")
    if small == "keep" and n_small_samples:
        warns.append(f"{int((~big).sum())} groups ({n_small_samples} samples) are below "
                     f"min_size={ms} and will be skipped by the engine")
    if sizes.size > mx:
        warns.append(f"{sizes.size} strata exceed the engine's limit of {mx}")
    return GroupStrata(labels=labels, keep=keep, sizes=sizes.astype(np.int64), min_size=ms,
                       small=small, n_groups=int(sz.size), n_large_groups=int(big.sum()),
                       n_small_groups=int((~big).sum()), n_samples_small=n_small_samples,
                       n_strata=int(sizes.size), n_counted=int(np.sum(sizes >= ms)),
                       warnings=warns)


def compare_groups(inferred, truth) -> dict:
    """Agreement of an inferred grouping with the true one (same length, any labels).

    Pair-level: ``pair_precision`` (share of inferred same-group pairs that are true
    same-group pairs), ``pair_recall`` (share of true pairs recovered), ``adjusted_rand``;
    group-level: ``frac_true_groups_exact`` (true groups reproduced exactly),
    ``frac_inferred_pure`` (inferred groups inside one true group), and the counts."""
    a = _first_appearance(np.asarray(inferred).reshape(-1))
    b = _first_appearance(np.asarray(truth).reshape(-1))
    if a.size != b.size:
        raise ValueError("inferred and truth must have the same length")
    n = a.size

    def c2(x):
        x = np.asarray(x, np.float64)
        return x * (x - 1) / 2

    ab = a * (int(b.max()) + 1 if n else 1) + b
    _, nij = np.unique(ab, return_counts=True)
    na = np.bincount(a)
    nb = np.bincount(b)
    s_ij, s_a, s_b = c2(nij).sum(), c2(na).sum(), c2(nb).sum()
    tot = c2(n)
    exp = s_a * s_b / tot if tot else 0.0
    mx = 0.5 * (s_a + s_b)
    ari = (s_ij - exp) / (mx - exp) if mx != exp else 1.0
    # exact groups: identical member sets
    key_a = {}
    for i, x in enumerate(a):
        key_a.setdefault(int(x), []).append(i)
    key_b = {}
    for i, x in enumerate(b):
        key_b.setdefault(int(x), []).append(i)
    sets_a = {tuple(v) for v in key_a.values()}
    exact = sum(1 for v in key_b.values() if tuple(v) in sets_a)
    pure = sum(1 for v in key_a.values() if np.unique(b[v]).size == 1)
    return dict(n_samples=int(n), n_inferred=int(na.size), n_true=int(nb.size),
                pair_precision=float(s_ij / s_a) if s_a else None,
                pair_recall=float(s_ij / s_b) if s_b else None,
                adjusted_rand=float(ari),
                frac_true_groups_exact=float(exact / nb.size) if nb.size else None,
                frac_inferred_pure=float(pure / na.size) if na.size else None)


# ---------------------------------------------------------------------------------------
# Alignment cleaning
# ---------------------------------------------------------------------------------------
@dataclass
class CleanAlignment:
    """Result of :func:`clean_alignment`.

    rows, cols : kept row / column indices (sorted); matrix : the cleaned alignment in the
    input's form; col_gap_threshold : the column threshold actually used; report : what was
    discarded (counts, gap rates before / after).
    """

    rows: np.ndarray
    cols: np.ndarray
    matrix: object
    col_gap_threshold: float
    report: dict


def clean_alignment(seq, *, max_col_gap=0.1, max_row_gap: float = 0.1,
                    min_cols: int | None = None, missing=None) -> CleanAlignment:
    """Drop gappy columns, then fragment rows.

    1. Column gap fraction over all rows; keep columns with gap fraction ``<= max_col_gap``.
       ``max_col_gap`` may be a sequence of increasing thresholds (a ladder): the first one
       that keeps at least ``min_cols`` columns is used, else the last one.
    2. Row gap fraction over the kept columns; keep rows with gap fraction
       ``<= max_row_gap``.

    Missing / gap symbols as in :func:`identity_clusters` (character default ``"-."``;
    pass ``missing="-.X"`` to treat unknown residues as gaps, or integer codes with -1).
    Remaining gaps (at most ``max_row_gap`` per row) are left in the matrix; impute them
    (``missing="major"``) only when rare.  On gappy alignments this discards most columns:
    read ``report``.
    """
    codes, _ = _codes(seq, missing)
    M, L = codes.shape
    gap = codes < 0
    colg = gap.mean(axis=0) if M else np.zeros(L)
    ladder = [float(max_col_gap)] if np.isscalar(max_col_gap) else [float(x) for x in max_col_gap]
    if not ladder:
        raise ValueError("max_col_gap must be a float or a non-empty sequence")
    q = ladder[-1]
    if min_cols is None:
        q = ladder[0]
    else:
        for x in ladder:
            if np.sum(colg <= x) >= int(min_cols):
                q = x
                break
    cols = np.flatnonzero(colg <= q)
    rowg = gap[:, cols].mean(axis=1) if cols.size else np.ones(M)
    rows = np.flatnonzero(rowg <= float(max_row_gap))
    sub = gap[np.ix_(rows, cols)]
    report = dict(n_rows_in=int(M), n_cols_in=int(L), n_rows_kept=int(rows.size),
                  n_cols_kept=int(cols.size), n_rows_dropped=int(M - rows.size),
                  n_cols_dropped=int(L - cols.size), col_gap_threshold=q,
                  col_gap_ladder=ladder, min_cols=min_cols, max_row_gap=float(max_row_gap),
                  gap_rate_in=float(gap.mean()) if gap.size else 0.0,
                  gap_rate_kept_cols_all_rows=float(gap[:, cols].mean()) if cols.size and M else None,
                  residual_gap_rate=float(sub.mean()) if sub.size else None,
                  frac_cells_kept=float(rows.size * cols.size / max(M * L, 1)))
    return CleanAlignment(rows=rows.astype(np.int64), cols=cols.astype(np.int64),
                          matrix=_take_cells(seq, rows, cols), col_gap_threshold=q,
                          report=report)
