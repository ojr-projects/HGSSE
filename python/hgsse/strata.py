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
           "STRATA_SCORES", "permute_within",
           # M6b helpers: deriving labels (see "Deriving strata" below)
           "LabelStrata", "strata_from_labels", "PCA", "principal_components",
           "strata_from_pcs", "strata_from_clades", "unpack_columns", "PCStrata",
           "CladeStrata", "StrataWarning", "remainder_heterogeneity",
           # M11 sparse strata
           "sparse_strata_columns", "SPARSE_MFC", "SPARSE_MIN_K", "SCORE_MIN_INFORMATIVE",
           "SPARSE_WARN_FRACTION"]

MAX_STRATA = 1024
DEFAULT_MIN_STRATUM_SIZE = 20
STRATA_SCORES = ("common", "sum")
#: A merged remainder holding more than this share of the samples is reported (M7.2b).
REMAINDER_WARN_FRACTION = 0.10
#: Heterogeneity check: warn when a remainder's member cells differ by at least this share
#: of the differentiation between the strata themselves (and by an Fst above the floor).
REMAINDER_HETEROGENEITY_RATIO = 0.5
REMAINDER_HETEROGENEITY_FLOOR = 0.005


#: M11 sparse strata: g2_common's χ²₁ p is anti-conservative at k >= SPARSE_MIN_K when the
#: hit's ``mfc`` (mean over informative strata of the smallest fitted null cell) is below
#: SPARSE_MFC (docs/STATISTICS.md "Sparse strata").
SPARSE_MFC = 3.0
SPARSE_MIN_K = 3
#: ``log10_p_score`` is NaN with fewer informative strata (its normal tail is not calibrated
#: there; read ``log10_p_exact``).
SCORE_MIN_INFORMATIVE = 3
#: annotate emits one :class:`StrataWarning` when at least this share of the retained hits
#: has ``sparse_strata``.
SPARSE_WARN_FRACTION = 0.10


class StrataWarning(UserWarning):
    """A stratum labelling pools different groups into a merged remainder of small cells
    (:func:`strata_from_labels`, :func:`remainder_heterogeneity`); M11: many retained hits
    have sparse strata (:func:`sparse_strata_columns`)."""


def sparse_strata_columns(sa: dict, k: int) -> dict:
    """M11 annotation columns from a stratified annotation dict (``_core.annotate_strata``):
    ``z_score`` (conditional score z, sign of theta), ``log10_p_score`` (its two-sided normal
    log10 p; NaN with fewer than :data:`SCORE_MIN_INFORMATIVE` informative strata, 0 with
    none), ``mfc`` and ``sparse_strata`` (k >= :data:`SPARSE_MIN_K`, at least one
    informative stratum and ``mfc`` < :data:`SPARSE_MFC`)."""
    ninf = np.asarray(sa["n_informative"], dtype=np.int64)
    z = np.asarray(sa["z_score"], dtype=np.float64)
    lp = np.asarray(sa["log10_p_score"], dtype=np.float64).copy()
    lp[(ninf > 0) & (ninf < SCORE_MIN_INFORMATIVE)] = np.nan
    mfc = np.asarray(sa["mfc"], dtype=np.float64)
    sparse = (int(k) >= SPARSE_MIN_K) & (ninf > 0) & (mfc < SPARSE_MFC)
    return dict(z_score=z, log10_p_score=lp, mfc=mfc, sparse_strata=sparse)


def sparse_strata_message(n_sparse: int, n: int, k: int) -> str | None:
    """The one summary warning of annotate (None below :data:`SPARSE_WARN_FRACTION`)."""
    if n <= 0 or n_sparse <= 0 or n_sparse < SPARSE_WARN_FRACTION * n:
        return None
    return (f"{n_sparse} of {n} retained hits (k = {k}) have sparse strata (mfc < "
            f"{SPARSE_MFC:g}: mean smallest fitted null cell per informative stratum): their "
            "asymptotic log10_p (g2_common, chi2_1) is anti-conservative; read log10_p_exact "
            "(valid at any size); log10_p_score is a diagnostic (near nominal at 5 %, "
            "anti-conservative at small p). "
            "Columns: sparse_strata, mfc, log10_p_score.")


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
        labels = _labels_of(labels)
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


# =======================================================================================
# Deriving strata (M6b, spec §15.3): labels, principal components, clade cuts
# =======================================================================================
#
# The engine takes any label per sample.  The helpers below derive labels and handle the
# cells that are too small to be counted (the engine skips strata below
# ``min_stratum_size``).  They return :class:`LabelStrata` objects, which ``scan(...,
# strata=obj)`` and ``twin_background(..., strata=obj)`` accept directly (their ``labels``
# are used; results with ``small="drop"`` must be applied to the kept rows by hand).
#
# Costs, and what strata cannot do (docs/STATISTICS.md, "Sample strata"):
# * every stratum splits each 2^k table, so finer strata cost power, severely at k >= 4
#   where per-stratum tables become sparse or separated (``n_informative`` drops and the
#   unidentifiable fraction rises), and the stratified scan's compute grows with the number
#   of counted strata;
# * strata remove structure *between* strata only.  A continuous ancestry gradient binned
#   into a few PC quantile bins keeps the within-bin part of the gradient
#   (:attr:`PCStrata.report` ``pc_variance_captured`` says how much of each PC the strata
#   explain); finer bins capture more of it at the price above.  A model-based correction on
#   the survivors (``hgsse.rescore``) is the alternative for continuous covariates.
# * strata do not address relatedness (use ``hgsse.samples.one_per_group``) or LD.


def _labels_of(x):
    """Labels from a helper result (LabelStrata / GroupStrata / IdentityClusters) or as is."""
    if x is None or isinstance(x, (np.ndarray, list, tuple)):
        return x
    lab = getattr(x, "labels", None)
    if lab is None:
        return x
    keep = getattr(x, "keep", None)
    if keep is not None and not np.all(np.asarray(keep)):
        raise ValueError("these strata were built with small='drop': scan the kept rows only "
                         "(pass result.labels[result.keep] and the rows result.keep)")
    return np.asarray(lab)


@dataclass
class LabelStrata:
    """Sample strata derived by :func:`strata_from_labels` (and the PC / clade helpers).

    labels : (M,) int64 stratum code per sample, ``0..n_strata-1`` (-1 for samples dropped
        with ``small="drop"``); pass as ``scan(..., strata=labels)`` (or the object itself)
    names : (n_strata,) str name of each code (``"EUR|GBR"``; a merged remainder of small
        cells is named after its parent with ``"*"``, e.g. ``"EUR|*"``, or ``"*"``)
    keep : (M,) bool samples kept (all True unless ``small="drop"``)
    sizes : (n_strata,) int64 samples per code
    report : dict, JSON-friendly summary (``summary()``); ``remainders`` lists every merged
        remainder (name, size, share of samples, number of member cells)
    cells : (M,) int64 index of each sample's finest label cell (the crossed labels before
        merging; -1 for dropped samples), used by :func:`remainder_heterogeneity`
    """

    labels: np.ndarray
    names: np.ndarray
    keep: np.ndarray
    sizes: np.ndarray
    min_size: int
    small: str
    report: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    cells: np.ndarray | None = field(default=None, repr=False)

    @property
    def n_strata(self) -> int:
        return int(self.names.shape[0])

    @property
    def n_counted(self) -> int:
        """Strata with at least ``min_size`` samples (the engine counts only those when
        ``min_stratum_size == min_size``)."""
        return int(np.sum(self.sizes >= self.min_size))

    def named_labels(self) -> np.ndarray:
        """(M,) the stratum name of every sample (``""`` for dropped samples)."""
        out = np.full(self.labels.shape[0], "", dtype=object)
        ok = self.labels >= 0
        out[ok] = self.names[self.labels[ok]]
        return out

    def summary(self) -> dict:
        return dict(self.report, n_strata=self.n_strata, n_counted=self.n_counted,
                    min_size=int(self.min_size), small=self.small,
                    names=[str(x) for x in self.names], sizes=[int(x) for x in self.sizes],
                    n_kept=int(self.keep.sum()), warnings=list(self.warnings))

    to_dict = summary


def _label_columns(labels):
    """-> (list of (M,) str arrays, list of column names)."""
    if isinstance(labels, dict):
        names = [str(k) for k in labels]
        cols = [np.asarray(v) for v in labels.values()]
    elif isinstance(labels, (list, tuple)) and labels and np.ndim(labels[0]) == 1 \
            and not isinstance(labels[0], (str, bytes)):
        cols = [np.asarray(v) for v in labels]
        names = [f"label{i}" for i in range(len(cols))]
    else:
        arr = np.asarray(labels)
        if arr.ndim == 1:
            cols, names = [arr], ["label"]
        elif arr.ndim == 2:
            cols = [arr[:, j] for j in range(arr.shape[1])]
            names = [f"label{j}" for j in range(arr.shape[1])]
        else:
            raise ValueError("labels must be 1-D, 2-D (M, n_columns), a list of 1-D arrays "
                             "or a dict of named 1-D arrays")
    if not cols:
        raise ValueError("no label columns")
    M = cols[0].shape[0]
    out = []
    for c, nm in zip(cols, names):
        if c.ndim != 1 or c.shape[0] != M:
            raise ValueError(f"label column {nm!r} must be 1-D with {M} entries")
        if c.dtype.kind == "O" and any(v is None or (isinstance(v, float) and v != v)
                                       for v in c.tolist()):
            raise ValueError(f"label column {nm!r} contains None / NaN: give missing values "
                             "their own label explicitly")
        if c.dtype.kind == "f" and not np.all(np.isfinite(c)):
            raise ValueError(f"label column {nm!r} contains NaN / inf")
        out.append(np.asarray([_jsonable(v) for v in c.tolist()]).astype(str))
    return out, names


def strata_from_labels(labels, *, min_size: int | None = None, small: str = "merge",
                       sep: str = "|", _origin: str = "labels") -> LabelStrata:
    """Sample strata from one or several label columns (batch, plate, population, ...).

    ``labels``: a 1-D array (one label per sample, original sample order), or several
    columns to **cross** (a 2-D ``(M, m)`` array, a list of 1-D arrays, or a dict
    ``{"superpop": ..., "pop": ...}``), ordered from coarse to fine.  Every combination of
    the columns that occurs is a cell; cell names join the values with ``sep``.

    Cells smaller than ``min_size`` (default :data:`DEFAULT_MIN_STRATUM_SIZE`, the engine's
    default ``min_stratum_size``) are not counted by the engine, so they need a decision:

    * ``small="merge"`` (default): hierarchical fallback.  A small cell is merged into the
      remainder of its parent (the cell without its last column, named ``"parent|*"``);
      a remainder that is still small falls back one level further, and at the top level
      into one global remainder ``"*"``.  With one column this is the single-remainder rule
      of :func:`hgsse.samples.strata_from_groups`.  A remainder is a pooled set, not a
      group: structure between the merged cells stays inside it.  **Use hierarchical
      labels** (``{"region": ..., "population": ...}``, coarse to fine) when there are many
      small groups: small populations then pool within their region (``"EUR|*"``), not into
      one global remainder of every continent (HGDP: flat population labels gave tail
      inflation 3.66, region strata 1.13).  A :class:`StrataWarning` is emitted when a
      remainder holds more than 10 % of the samples or is the largest stratum, and when
      single-column labels produce a global remainder of several cells; with genotypes,
      :func:`remainder_heterogeneity` (run by ``scan`` and ``structure_report``) checks
      whether a remainder pools differentiated groups.
    * ``small="drop"``: samples of small cells get label -1 and ``keep`` False; scan the
      kept rows with ``labels[keep]``.
    * ``small="keep"``: cells are left as they are and the engine skips the small ones
      (their samples contribute nothing; flagged in ``warnings``).

    Returns a :class:`LabelStrata` (codes sorted by name).  Integer, string or boolean
    labels; None / NaN are rejected (label missing values explicitly).
    """
    ms = DEFAULT_MIN_STRATUM_SIZE if min_size is None else int(min_size)
    if ms < 0:
        raise ValueError("min_size must be >= 0")
    if small not in ("merge", "drop", "keep"):
        raise ValueError("small must be 'merge', 'drop' or 'keep'")
    cols, colnames = _label_columns(labels)
    M = cols[0].shape[0]
    m = len(cols)
    # cell key at each depth d (1..m): the first d columns joined
    keys = [cols[0]]
    for j in range(1, m):
        keys.append(np.char.add(np.char.add(keys[-1], sep), cols[j]))
    full = keys[-1]
    _, cell_inv, cell_sz = np.unique(full, return_inverse=True, return_counts=True)
    n_cells = int(cell_sz.size)
    small_cell = (cell_sz < ms)[cell_inv.reshape(-1)]
    warns: list[str] = []
    keep = np.ones(M, bool)
    if small == "keep" or not small_cell.any():
        assigned = full.astype(object)
    elif small == "drop":
        keep = ~small_cell
        assigned = np.where(keep, full, "").astype(object)
    else:  # hierarchical merge
        assigned = full.astype(object)
        depth = np.full(M, m, np.int64)
        for d in range(m, 0, -1):
            at = depth == d
            if not at.any():
                continue
            u, inv, cnt = np.unique(assigned[at].astype(str), return_inverse=True,
                                    return_counts=True)
            sm = (cnt < ms)[inv.reshape(-1)]
            if not sm.any():
                continue
            idx = np.flatnonzero(at)[sm]
            depth[idx] = d - 1
            if d - 1 >= 1:
                assigned[idx] = np.char.add(np.char.add(keys[d - 2][idx], sep), "*")
            else:
                assigned[idx] = "*"
            # a fallback group at depth d-1 that coincides with an existing big cell name
            # cannot happen: "*" is never a label value produced above (checked below).
        if any(np.any(c == "*") for c in cols):
            warns.append("a label value '*' collides with the merged-remainder name")
    if small == "drop":
        names, inv = np.unique(assigned[keep].astype(str), return_inverse=True)
        codes = np.full(M, -1, np.int64)
        codes[keep] = inv.reshape(-1)
    else:
        names, inv = np.unique(assigned.astype(str), return_inverse=True)
        codes = inv.reshape(-1).astype(np.int64)
    sizes = np.bincount(codes[codes >= 0], minlength=names.size).astype(np.int64)
    cells = np.where(keep, cell_inv.reshape(-1), -1).astype(np.int64)
    remainders = []
    if small == "merge":
        remainders = _remainder_summary(names, sizes, codes, cells, M, sep)
        for msg in _remainder_warnings(remainders, sizes, M, m, _origin):
            warns.append(msg)
            import warnings as _w
            _w.warn(msg, StrataWarning, stacklevel=2)
    n_small_samples = int(small_cell.sum())
    if M and n_small_samples > 0.5 * M:
        warns.append(f"{n_small_samples} of {M} samples are in cells smaller than "
                     f"min_size={ms}: strata cannot express this structure (for families "
                     "de-duplicate with hgsse.samples.one_per_group instead)")
    if small != "drop" and np.any(sizes < ms):
        nsm = int(np.sum(sizes < ms))
        warns.append(f"{nsm} strata ({int(sizes[sizes < ms].sum())} samples) are below "
                     f"min_size={ms} and will be skipped by the engine")
    if names.size > MAX_STRATA:
        warns.append(f"{names.size} strata exceed the engine's limit of {MAX_STRATA}")
    report = dict(method="labels", columns=colnames, n_cells=n_cells,
                  n_small_cells=int(np.sum(cell_sz < ms)),
                  n_samples_small_cells=n_small_samples, remainders=remainders)
    return LabelStrata(labels=codes, names=np.asarray(names, dtype=object), keep=keep,
                       sizes=sizes, min_size=ms, small=small, report=report, warnings=warns,
                       cells=cells)


def _is_remainder(name: str, sep: str) -> bool:
    return name == "*" or name.endswith(sep + "*")


def _remainder_summary(names, sizes, codes, cells, M, sep) -> list:
    out = []
    for i, nm in enumerate(names.tolist()):
        nm = str(nm)
        if not _is_remainder(nm, sep):
            continue
        member = np.unique(cells[codes == i])
        out.append(dict(name=nm, code=int(i), size=int(sizes[i]),
                        fraction=float(sizes[i] / max(M, 1)), n_cells=int(member.size),
                        top_level=nm == "*"))
    return out


def _remainder_warnings(remainders, sizes, M, n_columns, origin) -> list:
    msgs = []
    largest = int(sizes.max()) if sizes.size else 0
    for r in remainders:
        if r["n_cells"] < 2:
            continue
        why = []
        if r["fraction"] > REMAINDER_WARN_FRACTION:
            why.append(f"holds {100 * r['fraction']:.0f} % of the samples")
        if r["size"] >= largest and sizes.size > 1:
            why.append("is the largest stratum")
        flat = r["top_level"] and n_columns == 1 and origin == "labels"
        if not why and not flat:
            continue
        msg = (f"merged remainder {r['name']!r} pools {r['n_cells']} small cells "
               f"({r['size']} samples)" + (" and " + " and ".join(why) if why else "")
               + ": structure between the pooled cells stays inside this stratum and "
               "inflates the stratified test")
        if flat:
            msg += (". Single-column labels pool every small group into one global "
                    "remainder; pass hierarchical labels, coarse to fine, e.g. "
                    "strata_from_labels({'region': region, 'population': population}), so "
                    "small groups pool within their parent ('EUR|*')")
        elif origin == "labels" and r["top_level"]:
            msg += ("; small top-level groups pool across parents: consider small='drop' "
                    "or a smaller min_size")
        elif origin == "labels":
            msg += ("; consider finer parent labels, small='drop', or a smaller min_size")
        else:
            msg += ("; consider fewer, larger groups (coarser bins / clusters), small='drop' "
                    "or a smaller min_size")
        msgs.append(msg)
    return msgs


def remainder_heterogeneity(strata, data, *, n_columns: int = 2000, warn: bool = True,
                            stacklevel: int = 2) -> dict:
    """Cheap genotype check of merged remainders (M7.2b): does a remainder pool groups that
    differ as much as the strata themselves?

    For each merged remainder of ``strata`` (a :class:`LabelStrata` from
    :func:`strata_from_labels`, ``small="merge"``) the 1-site allele-frequency variance
    between its member cells (the label cells merged into it) is turned into an
    Fst-like differentiation (``Σ n_c (p_c − p̄)² / N`` minus its sampling expectation
    ``(C − 1) p̄(1 − p̄) / N``, over ``p̄(1 − p̄)``, ratio of sums over up to ``n_columns``
    evenly spaced valid columns) and compared with the same quantity between the counted
    strata (``fst_between``: the differentiation the stratification removes). A strata
    made of single label cells has no internal heterogeneity by construction, so a
    remainder is flagged as the most heterogeneous stratum when its Fst is at least
    ``REMAINDER_HETEROGENEITY_RATIO`` (0.5) of ``fst_between`` and above
    ``REMAINDER_HETEROGENEITY_FLOOR`` (0.005); a :class:`StrataWarning` is emitted
    (``warn``). ``data``: a :class:`hgsse.Dataset`, ``_core.BitMatrix`` or (M, L) array.
    Returns a JSON-friendly dict (``remainders`` with ``fst`` and ``flag``, ``fst_between``,
    ``flag``, ``message``); ``flag`` False and no remainders when there is nothing to check.
    """
    out = dict(fst_between=None, remainders=[], flag=False, message=None)
    rem = (getattr(strata, "report", None) or {}).get("remainders") or []
    cells = getattr(strata, "cells", None)
    rem = [r for r in rem if r["n_cells"] >= 2]
    if cells is None or not rem:
        return out
    labels = np.asarray(strata.labels)
    if isinstance(data, np.ndarray):
        valid = np.arange(data.shape[1])
    else:
        cv = getattr(data, "col_valid", None)
        n_all = int(getattr(getattr(data, "bits", data), "n_cols"))
        valid = np.flatnonzero(np.asarray(cv) != 0) if cv is not None else np.arange(n_all)
    if valid.size == 0:
        return out
    sel = valid[np.unique(np.linspace(0, valid.size - 1, min(int(n_columns), valid.size))
                          .round().astype(np.int64))]
    X = unpack_columns(data, sel).astype(np.float64)                 # (M, n)
    ok = labels >= 0

    def fst(groups, mask):
        g = groups[mask]
        Xg = X[mask]
        _, inv = np.unique(g, return_inverse=True)
        inv = inv.reshape(-1)
        C = int(inv.max()) + 1 if inv.size else 0
        if C < 2:
            return None
        n_c = np.bincount(inv, minlength=C).astype(np.float64)
        sums = np.zeros((C, Xg.shape[1]))
        np.add.at(sums, inv, Xg)
        N = n_c.sum()
        pbar = sums.sum(axis=0) / N
        p_c = sums / n_c[:, None]
        between = (n_c[:, None] * (p_c - pbar[None, :]) ** 2).sum(axis=0) / N
        het = pbar * (1 - pbar)
        num = float(np.sum(between - (C - 1) / N * het))
        den = float(np.sum(het))
        return num / den if den > 0 else None

    sizes = np.asarray(strata.sizes)
    counted = ok.copy()
    counted[ok] = sizes[labels[ok]] >= int(strata.min_size)
    fb = fst(labels, counted)
    out["fst_between"] = fb
    rows = []
    for r in rem:
        f = fst(cells, labels == r["code"])
        flag = (f is not None and fb is not None and fb > 0
                and f >= REMAINDER_HETEROGENEITY_RATIO * fb
                and f > REMAINDER_HETEROGENEITY_FLOOR)
        rows.append(dict(name=r["name"], size=r["size"], n_cells=r["n_cells"], fst=f,
                         ratio=(f / fb) if (f is not None and fb) else None, flag=bool(flag)))
    out["remainders"] = rows
    bad = [r for r in rows if r["flag"]]
    if bad:
        worst = max(bad, key=lambda r: r["fst"])
        out["flag"] = True
        out["message"] = (
            f"merged remainder {worst['name']!r} is the most heterogeneous stratum: its "
            f"{worst['n_cells']} member cells differ by Fst {worst['fst']:.3f}, "
            f"{worst['ratio']:.2f} x the differentiation between the strata "
            f"({fb:.3f}); the stratified test sees that structure inside it. Use "
            "hierarchical labels (e.g. {'region': ..., 'population': ...}) so small "
            "groups pool within their parent, or drop them (small='drop')")
        if warn:
            import warnings as _w
            _w.warn(out["message"], StrataWarning, stacklevel=int(stacklevel))
    return out


# ---------------------------------------------------------------------------------------
# Principal components of the packed / binary matrix
# ---------------------------------------------------------------------------------------
def unpack_columns(data, columns) -> np.ndarray:
    """(M, len(columns)) uint8 0/1 values of the given columns, in the original sample
    order, from a :class:`hgsse.Dataset`, a ``_core.BitMatrix`` (unpacked from the packed
    words, only those columns) or a 2-D NumPy array (sliced)."""
    cols = np.asarray(columns, dtype=np.int64).reshape(-1)
    if isinstance(data, np.ndarray):
        return np.ascontiguousarray(data[:, cols])
    bits = getattr(data, "bits", data)
    M = int(bits.M)
    if cols.size == 0:
        return np.zeros((M, 0), np.uint8)
    w = np.ascontiguousarray(np.asarray(bits.words)[cols])            # (n, W64) uint64
    b = np.unpackbits(w.view(np.uint8), axis=1, bitorder="little")   # bit i = sample i
    return np.ascontiguousarray(b[:, :M].T)


@dataclass
class PCA:
    """Principal components of the (centred, optionally standardised) sample × column
    matrix, from :func:`principal_components`.

    scores : (M, n_pcs) float64 sample coordinates (``U_j s_j / sqrt(n_columns)``)
    eigenvalues : (n_pcs,) ``s_j² / n_columns``
    variance_explained : (n_pcs,) share of the total variance of the matrix
    columns : (n_columns,) int64 column indices used
    params : dict of the settings; seconds : wall time
    """

    scores: np.ndarray
    eigenvalues: np.ndarray
    variance_explained: np.ndarray
    columns: np.ndarray
    params: dict
    seconds: float = 0.0

    @property
    def n_pcs(self) -> int:
        return int(self.scores.shape[1])

    def to_dict(self) -> dict:
        return dict(n_pcs=self.n_pcs, n_columns=int(self.columns.size),
                    variance_explained=[float(x) for x in self.variance_explained],
                    eigenvalues=[float(x) for x in self.eigenvalues],
                    params=self.params, seconds=float(self.seconds))


def _ld_prune(X: np.ndarray, r2_max: float, window: int) -> np.ndarray:
    """Greedy in-order LD pruning: keep a column if its r² with each of the last ``window``
    kept columns is below ``r2_max``.  X: (M, n) float32 standardised columns."""
    M, n = X.shape
    kept: list[int] = []
    for j in range(n):
        if kept:
            prev = X[:, kept[-window:]]
            r = (X[:, j] @ prev) / M
            if np.any(r * r >= r2_max):
                continue
        kept.append(j)
    return np.asarray(kept, np.int64)


def principal_components(data, n_pcs: int = 10, *, n_columns: int = 3000,
                         select: str = "even", r2_max: float = 0.2, ld_window: int = 50,
                         min_maf: float = 0.01, standardize: bool = True, n_iter: int = 4,
                         oversample: int = 10, seed: int = 0,
                         columns=None) -> PCA:
    """Principal components of the samples from the binary matrix (randomised SVD).

    ``data``: a :class:`hgsse.Dataset` (packed bits; only the chosen columns are unpacked),
    a ``_core.BitMatrix`` or an (M, L) NumPy array (0/1, or any numeric coding such as
    0/1/2 genotypes).  Columns are those valid (for a Dataset) with minor-allele frequency
    ``>= min_maf``; of these ``n_columns`` are used, chosen by ``select``:

    * ``"even"`` (default): evenly spaced along the column index (a distance thinning:
      neighbouring, LD-correlated columns are rarely both chosen);
    * ``"random"``: uniform without replacement (seeded);
    * ``"ld"``: evenly thinned to ``4 * n_columns``, then greedy in-order LD pruning (keep a
      column if r² < ``r2_max`` with each of the last ``ld_window`` kept), then evenly
      thinned to ``n_columns``.  Use it for dense haplotype data, where LD blocks otherwise
      produce PCs that describe a single haplotype block instead of ancestry.
    * ``columns=``: an explicit list (overrides ``select``).

    Each column is centred, and with ``standardize`` scaled by ``sqrt(p (1 - p))``
    (the usual genotype standardisation).  The top ``n_pcs`` singular vectors come from a
    randomised range finder (``n_pcs + oversample`` random directions, ``n_iter`` power
    iterations with re-orthonormalisation; Halko, Martinsson & Tropp 2011), so the result
    is deterministic given ``seed`` and accurate for the leading, well-separated
    components; signs are fixed so that each PC's largest-magnitude sample score is
    positive.  M = 6,400 × 3,000 columns takes about a second.
    """
    import time

    t0 = time.perf_counter()
    if select not in ("even", "random", "ld"):
        raise ValueError("select must be 'even', 'random' or 'ld'")
    n_pcs = int(n_pcs)
    if n_pcs < 1:
        raise ValueError("n_pcs must be >= 1")
    is_np = isinstance(data, np.ndarray)
    if is_np:
        if data.ndim != 2:
            raise ValueError("a NumPy input must be a 2-D (M, L) array")
        M, ncols_all = data.shape
        valid = np.ones(ncols_all, bool)
        mean_all = data.mean(axis=0, dtype=np.float64)
        lo = float(np.min(data)) if data.size else 0.0
        hi = float(np.max(data)) if data.size else 1.0
        span = (hi - lo) if hi > lo else 1.0
        freq = (mean_all - lo) / span
    else:
        bits = getattr(data, "bits", data)
        M, ncols_all = int(bits.M), int(bits.n_cols)
        valid = (np.asarray(data.col_valid) != 0) if hasattr(data, "col_valid") \
            else np.ones(ncols_all, bool)
        if hasattr(data, "col_freq"):
            freq = np.asarray(data.col_freq, dtype=np.float64)
        else:
            freq = np.asarray(bits.col_popcounts(), dtype=np.float64) / max(M, 1) \
                if hasattr(bits, "col_popcounts") else None
    if columns is not None:
        cand = np.asarray(columns, dtype=np.int64).reshape(-1)
        sel_mode = "explicit"
    else:
        ok = valid.copy()
        if freq is not None:
            ok &= np.minimum(freq, 1.0 - freq) >= float(min_maf)
        cand = np.flatnonzero(ok)
        sel_mode = select
    if cand.size == 0:
        raise ValueError("no columns pass the MAF filter")
    rng = np.random.default_rng(seed)

    def even(idx, n):
        if idx.size <= n:
            return idx
        return idx[np.unique(np.linspace(0, idx.size - 1, n).round().astype(np.int64))]

    if columns is None:
        if select == "even":
            cand = even(cand, n_columns)
        elif select == "random":
            if cand.size > n_columns:
                cand = np.sort(rng.choice(cand, size=n_columns, replace=False))
        else:
            cand = even(cand, 4 * n_columns)
    X = (np.asarray(data[:, cand], dtype=np.float32) if is_np
         else unpack_columns(data, cand).astype(np.float32))
    mu = X.mean(axis=0)
    X -= mu
    if standardize:
        if is_np:
            p = np.clip((mu - lo) / span, 1e-6, 1 - 1e-6)
            sd = np.sqrt(p * (1.0 - p)) * span
        else:
            sd = np.sqrt(np.clip(mu * (1.0 - mu), 1e-12, None))
        sd = np.where(sd > 0, sd, 1.0).astype(np.float32)
        X /= sd
    if columns is None and select == "ld":
        Xs = X if standardize else X / np.maximum(X.std(axis=0), 1e-12)
        keep = _ld_prune(Xs, float(r2_max), int(ld_window))
        keep = even(keep, n_columns)
        X = np.ascontiguousarray(X[:, keep])
        cand = cand[keep]
    n = X.shape[1]
    l = min(n_pcs + int(oversample), n, M)
    if n_pcs > l:
        raise ValueError(f"n_pcs={n_pcs} exceeds the matrix rank bound {l}")
    Om = rng.standard_normal((n, l)).astype(np.float32)
    Y = X @ Om
    Q, _ = np.linalg.qr(Y)
    for _ in range(int(n_iter)):
        Z = X.T @ Q
        Z, _ = np.linalg.qr(Z)
        Q, _ = np.linalg.qr(X @ Z)
    B = (Q.T @ X).astype(np.float64)
    Ub, s, _ = np.linalg.svd(B, full_matrices=False)
    U = (Q.astype(np.float64) @ Ub)[:, :n_pcs]
    s = s[:n_pcs]
    for j in range(n_pcs):          # deterministic sign
        if U[np.argmax(np.abs(U[:, j])), j] < 0:
            U[:, j] = -U[:, j]
    total = float(np.sum(X.astype(np.float64) ** 2))
    scores = U * (s / np.sqrt(n))
    params = dict(n_columns=int(n), select=sel_mode, r2_max=float(r2_max),
                  ld_window=int(ld_window), min_maf=float(min_maf),
                  standardize=bool(standardize), n_iter=int(n_iter),
                  oversample=int(oversample), seed=int(seed))
    return PCA(scores=scores, eigenvalues=s ** 2 / n,
               variance_explained=(s ** 2) / total if total > 0 else np.zeros_like(s),
               columns=cand.astype(np.int64), params=params,
               seconds=time.perf_counter() - t0)


def _kmeans(Z: np.ndarray, k: int, seed: int, n_init: int = 4, max_iter: int = 100):
    """Lloyd's k-means with k-means++ seeding; best of ``n_init`` (deterministic)."""
    rng = np.random.default_rng(seed)
    M = Z.shape[0]
    best = (np.inf, None)
    for _ in range(max(1, int(n_init))):
        C = np.empty((k, Z.shape[1]))
        C[0] = Z[rng.integers(M)]
        d2 = np.sum((Z - C[0]) ** 2, axis=1)
        for j in range(1, k):
            pr = d2 / d2.sum() if d2.sum() > 0 else np.full(M, 1.0 / M)
            C[j] = Z[rng.choice(M, p=pr)]
            d2 = np.minimum(d2, np.sum((Z - C[j]) ** 2, axis=1))
        lab = None
        for _it in range(int(max_iter)):
            D = ((Z[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
            new = D.argmin(axis=1)
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            for j in range(k):
                m = lab == j
                if m.any():
                    C[j] = Z[m].mean(axis=0)
        inertia = float(((Z - C[lab]) ** 2).sum())
        if inertia < best[0]:
            best = (inertia, lab.copy())
    # relabel clusters by decreasing size (ties: first appearance) for stable codes
    lab = best[1]
    sz = np.bincount(lab, minlength=k)
    first = np.array([np.argmax(lab == j) if sz[j] else M for j in range(k)])
    order = np.lexsort((first, -sz))
    remap = np.empty(k, np.int64)
    remap[order] = np.arange(k)
    return remap[lab], best[0]


@dataclass
class PCStrata(LabelStrata):
    """:class:`LabelStrata` from principal components (:func:`strata_from_pcs`); ``pca``
    holds the components (``pca.scores`` are also usable as covariates for
    :func:`hgsse.rescore.logistic_kway`)."""

    pca: PCA | None = None


def strata_from_pcs(data, n_pcs: int = 2, method: str = "bins", *, n_bins=2,
                    n_clusters: int | None = None, min_size: int | None = None,
                    small: str = "merge", pca: PCA | None = None, seed: int = 0,
                    kmeans_n_init: int = 4, **pca_kwargs) -> PCStrata:
    """Sample strata from the principal components of the data (:func:`principal_components`).

    ``method="bins"``: each of the first ``n_pcs`` PCs is cut into ``n_bins`` quantile bins
    (an int, or one count per PC) and the bins are crossed (up to ``prod(n_bins)`` cells;
    small cells merged as in :func:`strata_from_labels`).  ``method="kmeans"``: k-means
    with ``n_clusters`` clusters on the first ``n_pcs`` scores (k-means++, best of
    ``kmeans_n_init``, seeded).  Pass ``pca=`` to reuse components (e.g. computed once on
    all samples); ``pca_kwargs`` go to :func:`principal_components`.

    ``report`` adds ``variance_explained`` and ``pc_variance_captured``: for each PC the
    share of its variance that lies *between* the strata (R² of the PC on the stratum
    labels).  A continuous gradient cut into b quantile bins keeps roughly ``1/b²`` of its
    variance inside the bins (a uniform gradient: 75 % captured with 2 bins, 89 % with 3);
    that residue is structure the stratified test still sees.  Finer bins capture more
    but split every table further: power drops (worst at k ≥ 4) and compute grows with
    the number of counted strata, so prefer the coarsest strata that bring λ_q95 near 1
    at the orders you scan (:func:`hgsse.calibrate.structure_report`).
    """
    if method not in ("bins", "kmeans"):
        raise ValueError("method must be 'bins' or 'kmeans'")
    n_pcs = int(n_pcs)
    if pca is None:
        pca = principal_components(data, n_pcs=n_pcs, seed=seed, **pca_kwargs)
    elif pca_kwargs:
        raise ValueError("pass either pca= or PCA keyword arguments, not both")
    if n_pcs > pca.n_pcs:
        raise ValueError(f"n_pcs={n_pcs} but the PCA has {pca.n_pcs} components")
    Z = pca.scores[:, :n_pcs]
    if method == "bins":
        nb = np.broadcast_to(np.asarray(n_bins, dtype=np.int64), (n_pcs,))
        if np.any(nb < 1):
            raise ValueError("n_bins must be >= 1")
        cols = {}
        for j in range(n_pcs):
            q = np.quantile(Z[:, j], np.linspace(0, 1, int(nb[j]) + 1)[1:-1])
            cols[f"PC{j + 1}"] = np.searchsorted(q, Z[:, j], side="right")
        st = strata_from_labels(cols, min_size=min_size, small=small, _origin="pcs")
        extra = dict(n_bins=[int(x) for x in nb])
    else:
        if n_clusters is None or int(n_clusters) < 1:
            raise ValueError("method='kmeans' needs n_clusters >= 1")
        lab, inertia = _kmeans(Z, int(n_clusters), seed, n_init=kmeans_n_init)
        st = strata_from_labels(lab, min_size=min_size, small=small, _origin="pcs")
        extra = dict(n_clusters=int(n_clusters), inertia=float(inertia))
    captured = []
    ok = st.labels >= 0
    for j in range(pca.n_pcs):
        z = pca.scores[ok, j]
        tot = float(np.var(z)) * z.size
        if tot <= 0:
            captured.append(None)
            continue
        g = st.labels[ok]
        cnt = np.bincount(g, minlength=st.n_strata).astype(np.float64)
        mu = np.bincount(g, weights=z, minlength=st.n_strata) / np.maximum(cnt, 1)
        between = float(np.sum(cnt * (mu - z.mean()) ** 2))
        captured.append(between / tot)
    report = dict(st.report, method=f"pcs_{method}", n_pcs=n_pcs, **extra,
                  variance_explained=[float(x) for x in pca.variance_explained],
                  pc_variance_captured=captured, pca=pca.to_dict())
    return PCStrata(labels=st.labels, names=st.names, keep=st.keep, sizes=st.sizes,
                    min_size=st.min_size, small=st.small, report=report,
                    warnings=st.warnings, cells=st.cells, pca=pca)


# ---------------------------------------------------------------------------------------
# Clades (alignments)
# ---------------------------------------------------------------------------------------
@dataclass
class CladeStrata(LabelStrata):
    """:class:`LabelStrata` from identity clusters (:func:`strata_from_clades`);
    ``clusters`` is the :class:`hgsse.samples.IdentityClusters` (None for a supplied tree
    cut)."""

    clusters: object = None


def strata_from_clades(seq=None, threshold: float | None = None, *,
                       n_clades: int | None = None, labels=None,
                       min_size: int | None = None, small: str = "merge",
                       max_search: int = 12, **cluster_kwargs) -> CladeStrata:
    """Clade strata for alignments: a thin wrapper over identity clustering.

    * ``threshold``: greedy identity clusters at this identity
      (:func:`hgsse.samples.identity_clusters`, CD-HIT-like, deterministic in input order;
      ``cluster_kwargs`` such as ``missing="-.X"`` go there);
    * ``n_clades``: bisect the threshold (at most ``max_search`` clusterings) for the
      clustering whose number of clusters with at least ``min_size`` members is closest to
      ``n_clades`` (ties: the lower threshold; approximate, the count is not monotone);
    * ``labels``: an externally supplied clade labelling, for example a cut of a
      phylogenetic tree (FastTree / IQ-TREE) at some depth; used as is.

    Clusters below ``min_size`` are merged into one remainder (``small="merge"``), dropped or
    kept, as in :func:`strata_from_labels`.  Identity clusters are not clades in the
    phylogenetic sense, and clade strata only partly address phylogeny: shared ancestry
    *inside* each clade still makes sites co-vary (validation/results/msa.md: clade strata
    remove a median 74 % of the excess and leave λ_q95 1.7–88).
    """
    if labels is not None:
        st = strata_from_labels(labels, min_size=min_size, small=small, _origin="clades")
        rep = dict(st.report, method="clades_supplied")
        return CladeStrata(labels=st.labels, names=st.names, keep=st.keep, sizes=st.sizes,
                           min_size=st.min_size, small=st.small, report=rep,
                           warnings=st.warnings, cells=st.cells, clusters=None)
    from .samples import identity_clusters

    if seq is None:
        raise ValueError("pass the alignment (seq) or labels=")
    ms = DEFAULT_MIN_STRATUM_SIZE if min_size is None else int(min_size)
    tried = []
    if threshold is not None:
        cl = identity_clusters(seq, float(threshold), **cluster_kwargs)
        thr = float(threshold)
    elif n_clades is not None:
        target = int(n_clades)
        lo, hi = 0.0, 1.0
        best = None
        for _ in range(int(max_search)):
            mid = 0.5 * (lo + hi)
            c = identity_clusters(seq, mid, **cluster_kwargs)
            n_big = int(np.sum(c.sizes >= ms))
            tried.append(dict(threshold=mid, n_clusters=c.n_clusters, n_large=n_big))
            key = (abs(n_big - target), mid)
            if best is None or key < best[0]:
                best = (key, c, mid)
            if n_big == target:
                break
            if n_big < target:
                lo = mid
            else:
                hi = mid
        _, cl, thr = best
    else:
        raise ValueError("pass threshold=, n_clades= or labels=")
    st = strata_from_labels(cl.labels, min_size=ms, small=small, _origin="clades")
    rep = dict(st.report, method="clades_identity", threshold=thr,
               n_clusters=cl.n_clusters, n_large_clusters=int(np.sum(cl.sizes >= ms)),
               search=tried)
    return CladeStrata(labels=st.labels, names=st.names, keep=st.keep, sizes=st.sizes,
                       min_size=st.min_size, small=st.small, report=rep,
                       warnings=st.warnings, cells=st.cells, clusters=cl)
