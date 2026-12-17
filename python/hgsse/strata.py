"""Sample-side strata (spec §15, M6): labels → stratum-sorted packed matrix for the engine.

``hgsse.scan(ds, topology, strata=labels)`` tests every candidate's k-way interaction
*conditional on a sample stratum* (batch, plate, population, cluster, ...): all lower-order
terms are free within each stratum and the k-way contrast is either shared across strata
(``strata_score="common"``, 1 df, the k-way analogue of Cochran–Mantel–Haenszel; default) or
free per stratum (``"sum"``, df = number of informative strata, ranked by p-value).  See
:func:`hgsse.reference.g2_stratified` for the exact definitions and edge cases and
docs/STATISTICS.md for when (not) to stratify.

This module only turns labels into the engine's layout (:class:`SampleStrata`).  How
labels are *derived* (principal components, clade cuts, ...) is deliberately outside the
engine; any integer or string array of length M, in the dataset's original sample order,
can be passed directly.

Layout (§15.2): samples are reordered so every stratum is a contiguous, 64-bit-word-aligned
range of each packed column (zero padding between strata).  The reordering is internal: no
output depends on it.  The sorted copy (:attr:`SampleStrata.native`) costs about as much
memory as the dataset's own bit matrix (plus < 64 padding bits per stratum and column).

Limits and costs
----------------
* At most :data:`MAX_STRATA` (1024) strata.  Compute grows with the number of *counted*
  strata (per-stratum reductions and a nested solve per candidate), so keep strata few.
* Strata smaller than ``min_stratum_size`` (default :data:`DEFAULT_MIN_STRATUM_SIZE` = 20)
  are left out entirely: with many tiny strata the unconditional common-effect MLE is
  biased (the Neyman–Scott problem of stratum-specific nuisance parameters), and a tiny
  stratum carries almost no information about a k-way term anyway.
* Stratification splits every 2^k table across strata: power drops, severely at k = 5–6
  where cells are already sparse, and in unstructured data it is pure loss.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._native import core

__all__ = ["SampleStrata", "encode_labels", "MAX_STRATA", "DEFAULT_MIN_STRATUM_SIZE",
           "STRATA_SCORES", "permute_within"]

MAX_STRATA = 1024
DEFAULT_MIN_STRATUM_SIZE = 20
STRATA_SCORES = ("common", "sum")


def encode_labels(labels, M: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Encode per-sample labels as int32 codes ``0..S-1`` (sorted unique values) and return
    ``(codes, names)``.  Accepts integer, boolean or string arrays (or lists); floats only
    when every value is integral.  Missing values (None, NaN) are rejected — give them their
    own label explicitly if that is what you mean."""
    arr = np.asarray(labels)
    if arr.ndim != 1:
        raise ValueError("strata labels must be a 1-D array with one entry per sample")
    if M is not None and arr.shape[0] != int(M):
        raise ValueError(f"strata labels have length {arr.shape[0]}, the dataset has M = {M} "
                         "samples (labels must be in the original sample order)")
    if arr.dtype.kind == "f":
        if not np.all(np.isfinite(arr)) or np.any(arr != np.round(arr)):
            raise ValueError("float strata labels must be finite integers")
        arr = arr.astype(np.int64)
    elif arr.dtype.kind == "O":
        if any(v is None or (isinstance(v, float) and v != v) for v in arr.tolist()):
            raise ValueError("strata labels must not contain None / NaN")
        arr = arr.astype(str)
    elif arr.dtype.kind not in "biuUS":
        raise TypeError(f"unsupported strata label dtype {arr.dtype}")
    names, codes = np.unique(arr, return_inverse=True)
    if names.shape[0] > MAX_STRATA:
        raise ValueError(f"{names.shape[0]} strata; at most {MAX_STRATA} are supported")
    return np.ascontiguousarray(codes.reshape(-1), dtype=np.int32), names


def permute_within(codes, rng) -> np.ndarray:
    """A random permutation of ``range(M)`` that maps every sample to a sample of the same
    stratum (used by ``null="block_permute"`` with strata)."""
    codes = np.asarray(codes)
    perm = np.arange(codes.shape[0])
    for g in np.unique(codes):
        idx = np.flatnonzero(codes == g)
        perm[idx] = idx[rng.permutation(idx.shape[0])]
    return perm


@dataclass
class SampleStrata:
    """Sample strata of a dataset, ready for the engine.

    codes : (M,) int32 stratum code per sample (original order); names : (S,) label values
    min_stratum_size : strata with fewer samples are uninformative (contribute nothing)
    native : ``hgsse._core.StratifiedBits`` (stratum-sorted bits + word layout), built by
        :meth:`build`.
    """

    codes: np.ndarray
    names: np.ndarray
    min_stratum_size: int = DEFAULT_MIN_STRATUM_SIZE
    native: object = field(default=None, repr=False)

    @classmethod
    def from_labels(cls, labels, bits=None, *, M: int | None = None,
                    min_stratum_size: int = DEFAULT_MIN_STRATUM_SIZE,
                    n_threads: int | None = None) -> "SampleStrata":
        """Encode ``labels`` and, if ``bits`` (a ``_core.BitMatrix``) is given, build the
        stratum-sorted copy of it."""
        if isinstance(labels, SampleStrata):
            labels = labels.codes
        mss = int(min_stratum_size)
        if mss < 0:
            raise ValueError("min_stratum_size must be >= 0")
        if M is None and bits is not None:
            M = int(bits.M)
        codes, names = encode_labels(labels, M)
        out = cls(codes, names, mss)
        if bits is not None:
            out.build(bits, n_threads=n_threads)
        return out

    @property
    def n_strata(self) -> int:
        return int(self.names.shape[0])

    @property
    def sizes(self) -> np.ndarray:
        return np.bincount(self.codes, minlength=self.n_strata).astype(np.int64)

    @property
    def n_counted(self) -> int:
        """Strata with at least ``min_stratum_size`` samples (the others are skipped)."""
        s = self.sizes
        return int(np.sum((s > 0) & (s >= self.min_stratum_size)))

    def build(self, bits, n_threads: int | None = None):
        self.native = core().stratify_bits(bits, self.codes, self.n_strata,
                                           int(self.min_stratum_size),
                                           0 if n_threads is None else int(n_threads))
        return self.native

    def annotate(self, columns, *, exact: bool = True, n_threads: int | None = None) -> dict:
        """Per-candidate stratified statistics (see ``_core.annotate_strata``)."""
        if self.native is None:
            raise RuntimeError("SampleStrata.build(bits) has not been called")
        cols = np.ascontiguousarray(np.asarray(columns, dtype=np.int64))
        return core().annotate_strata(self.native, cols, bool(exact),
                                      0 if n_threads is None else int(n_threads))

    def describe(self) -> dict:
        """JSON-friendly summary (stored in Parquet metadata)."""
        return dict(n_strata=self.n_strata, names=[_jsonable(x) for x in self.names.tolist()],
                    sizes=[int(x) for x in self.sizes],
                    min_stratum_size=int(self.min_stratum_size), n_counted=self.n_counted)


def _jsonable(x):
    if isinstance(x, (bytes, np.bytes_)):
        return x.decode(errors="replace")
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x
