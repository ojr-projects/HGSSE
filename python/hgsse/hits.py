"""Annotated hits (spec §6, last bullet) and Arrow / Parquet / pandas export.

:func:`annotate` turns a raw :class:`hgsse.scan.ScanResult` into :class:`Hits`: the raw
top-K arrays (``rank``, ``loci``, ``columns``, ``score``; :class:`Hits` subclasses
:class:`hgsse.scan.HitArrays`) plus, per hit,

=====================  ===============================================================
``table``              (n, 2^k) int64 cell table (cell bit j = value at site j)
``g2, delta, z``       log-linear k-way LRT, delta* (samples), signed z
``unidentifiable``     both a +cell and a −cell empty (g2 = 0 by convention)
``coinfo, parity``     descriptive co-information (bits) and Walsh coefficient
``log10_p``            asymptotic χ²₁ log10 p
``log10_p_exact``      exact conditional two-sided log10 p (spec §4.5)
``log10_p_bonf``       Bonferroni over ``n_evaluated`` (asymptotic p)
``log10_p_exact_bonf`` Bonferroni over ``n_evaluated`` (exact p)
``log10_p_exact_testable_bonf``  Bonferroni over ``n_testable = n_evaluated -
                       n_unidentifiable`` (exact p; unidentifiable tables cannot reject)
``log10_p_min``        (``tarone="full"`` only, M12) log10 of the smallest exact p the
                       hit's (k−1)-margins allow
``log10_p_exact_tarone_bonf``  (``tarone="full"`` only) exact p times the full-Tarone
                       denominator ``n_testable_tarone`` (compare with
                       ``log10(tarone_alpha)``)
``log10_q_bh``         Benjamini–Hochberg over ``n_evaluated`` (asymptotic p; see
                       :func:`hgsse.calibrate.bh_log10_tail` — ``bh_exact`` marks values
                       that are exact rather than upper bounds)
``orig_pos``           (n, k) original input site index of each locus
``channel``            (n, k) channel of each column; ``label`` (n, k) "orig_pos:label"
``log10_p_gc``         genomic-control adjusted log10 p (only with a histogram)
local null columns     ``stratum_region``, ``stratum_maf_bin``, ``stratum_span_bin``,
                       ``stratum_level``, ``stratum_n``, ``lambda_local`` (unclamped;
                       p-values use max(lambda, 1)), ``lambda_local_censored`` (lower
                       bound), ``log10_p_local``, ``log10_p_local_bonf`` (with
                       ``local_null``)
permutation columns    ``efdr``, ``efdr_censored``, ``efdr_null_mean`` (mean null count
                       ``>= score``) with ``null="block_permute"``
twin columns           ``twin_*``, ``lambda_twin``, ``log10_p_twin``, ``log10_p_twin_bonf``,
                       ``log10_p_twin_f`` after :meth:`Hits.twins` (matched local
                       background; see :func:`hgsse.calibrate.twin_background`)
=====================  ===============================================================

Sample strata (M6, ``scan(..., strata=labels)``)
------------------------------------------------
Unstratified scans keep exactly the columns above.  With sample strata the test is the
stratified one, and the generic columns refer to it, so filters written for unstratified
output keep working and select on the stratified test:

=========================  ===========================================================
``g2``                     ``g2_common`` (1-df common-effect statistic)
``z``                      ``sign(theta) sqrt(g2_common)``
``unidentifiable``         no informative stratum (all statistics 0)
``log10_p``                χ²₁ of ``g2_common``
``log10_p_exact``          exact conditional p of the common effect (§15.1 convolution)
``log10_p_bonf``,          Bonferroni / BH as above, on the common p-values
``log10_p_exact_bonf``,
``log10_q_bh``
``g2_common, theta``       common statistic and theta_hat (k-way log contrast; ±inf
                           under separation in every informative stratum)
``g2_sum, g2_het``         per-stratum G² summed (df = n_informative) and heterogeneity
                           (``g2_sum - g2_common``, df = n_informative - 1)
``n_informative``          strata that contributed
``log10_p_sum``,           χ²_{n_inf} of ``g2_sum``, χ²_{n_inf-1} of ``g2_het``
``log10_p_het``
``z_score``,               M11 conditional score of the common effect: ``Σ_h E_h[u] /
``log10_p_score``          sqrt(Σ_h Var_h[u])`` under each informative stratum's exact
                           conditional null (sign of theta) and its two-sided normal
                           log10 p (NaN with fewer than 3 informative strata)
``mfc``                    mean over informative strata of the smallest fitted null cell
                           ``min_x (c_x − δ_h(0) s_x)``
``sparse_strata``          k ≥ 3 and ``mfc`` < 3: the χ²₁ ``log10_p`` is anti-conservative;
                           read ``log10_p_exact`` (``log10_p_score`` is near nominal at
                           5 % but anti-conservative at small p).  One
                           ``StrataWarning`` when ≥ 10 % of the hits are flagged
``g2_pooled``,             the unstratified (pooled-table) statistics for comparison;
``delta_pooled``,          ``table``, ``coinfo`` and ``parity`` are also pooled
``z_pooled``,
``log10_p_pooled``
per-stratum (on request)   ``strata_table`` (n, S, 2^k), ``strata_g2``,
                           ``strata_delta_null``, ``strata_delta_common``,
                           ``strata_informative`` (n, S); with ``strata_tables=True``
=========================  ===========================================================

Group contrast (M9, ``scan(..., contrast=labels)``)
---------------------------------------------------
The generic columns refer to the contrast test (does the k-way term differ between
groups?); docs/STATISTICS.md "Group contrast" has the definitions:

=============================  =======================================================
``g2``, ``g2_contrast``        LRT of one k-way term shared by all groups against one per
                               group (lower-order terms free per group × stratum)
``df``                         informative groups − 1 (varies between hits when G > 2)
``z``, ``z_contrast``          two groups: ``sign(theta_diff) sqrt(g2_contrast)``; NaN
                               for G > 2
``theta_diff``                 two groups: theta(other) − theta(reference) (±inf, NaN)
``unidentifiable``             fewer than 2 informative groups (untestable; g2 = 0)
``log10_p``,                   χ²_df of ``g2_contrast``
``log10_p_contrast``
``log10_p_exact``              exact conditional p (two groups without strata:
                               Zelen-type; M9c: also within strata and for G > 2, on
                               the group totals); 0 (p = 1) when untestable, NaN
                               when capped or with ``exact_p=False``
``exact_capped``               the exact p exceeded its work cap
                               (``hgsse.contrast.EXACT_MAX_POINTS``): log10_p_exact is
                               NaN, use the asymptotic log10_p (M15: G >= 3 only, or
                               a two-group table whose tilted bound is not certified;
                               ``meta["contrast"]["exact_methods"]`` counts how the
                               exact p of the hits was computed)
``n_informative_groups``,      groups / (group × stratum) cells that contributed
``n_informative_cells``
``g2_sum, g2_common,``         the per-cell statistics over all cells (§ sample strata)
``theta_common``
``theta_group, g2_group,``     (n, G) per-group common fits (group order:
``log10_p_group``,             ``meta["contrast"]["groups"]``, reference first)
``n_informative_cells_group``
``group_table``                (n, G, 2^k) per-group tables
``theta_<g>, g2_<g>,``         the same per group, when every group name is a valid
``log10_p_<g>``                identifier and no column name collides
``g2_pooled`` ...              the unstratified pooled-table statistics, as above
``cell_table``                 (n, G·S, 2^k) per-cell tables with ``strata_tables=True``
``carried_by``                 direction (M9b, str): the group whose within-group term
                               is larger (by ``g2_g``), ``"reversed"`` (two groups, both
                               ``|z_g| >= 2`` with opposite signs) or ``"neither"`` (no
                               ``|z_g| >= 2``); see :func:`carried_by`;
                               :meth:`Hits.is_carried_by` gives the mask
=============================  =======================================================

The contrast tests whether the k-way term **differs** between groups; it does not remove
structure present in a reference group. A reference term that another group amplifies,
weakens or reverses is a legitimate hit, so reading a hit needs its direction
(``carried_by``, ``theta_<g>``).

Bonferroni columns use ``n_evaluated``; ``log10_p_exact_testable_bonf`` uses
``n_testable`` = candidates informative in at least two groups. BH is exact over the
retained prefix only for two groups (with G > 2 df vary, so the ranking by ``g2`` is not a
p-value ranking). ``Hits.meta["contrast"]`` records the groups, reference, sizes, strata
used / left out and the counts.

Complete-case datasets (M7.3, ``missing="complete_case"``)
---------------------------------------------------------
Every table is the candidate's complete-case table (samples present at all k loci) and
``m_complete`` (n,) is its total; with ``strata_tables=True`` also ``strata_m_complete``
(n, S), the per-stratum complete counts. Candidates that are not informative
(``m_complete < min_complete`` or unidentifiable) have g2 = 0 and ``unidentifiable``.
``Hits.meta["complete_case"]`` records ``min_complete`` and the presence summary.

There is no ``delta`` column with strata (the shift is per stratum; see
``strata_delta_*``).  ``Hits.meta["sample_strata"]`` records the strata names, sizes,
``min_stratum_size``, the score rule and ``n_unidentifiable``.

Scan metadata (topology, metric, ``device`` (used), ``device_requested`` and
``device_reason`` (see :func:`hgsse.scan.select_device`), counts incl. ``n_unidentifiable`` / ``n_testable`` /
``truncated``, dataset summary, ``lambda_gc`` / ``lambda_q95`` with their ``*_censored``
flags, versions, nulls) is kept in ``Hits.meta`` and written to the Parquet/Arrow schema
metadata under the key ``hgsse`` (JSON).
"""

from __future__ import annotations

import json
import math
import platform
from dataclasses import dataclass, field

import numpy as np

from ._native import core
from .scan import HitArrays

__all__ = ["Hits", "annotate", "describe_topology", "read_parquet", "META_KEY", "clump",
           "Clumps", "verify", "loglinear_no_kway_g2", "TopKBufferWarning"]


class TopKBufferWarning(UserWarning):
    """More than half of the retained (top-K) hits of a truncated scan are exact-Bonferroni
    significant: the scan ranks by g2, the exact p is not monotone in g2, so the retained
    set may be cutting into the significant set. Raise ``top_k`` (docs/API.md ``top_k``)."""

META_KEY = b"hgsse"
# Columns that hold one value per site (n, k) or per cell (n, 2^k): exported as lists.
_LIST_COLS = ("loci", "columns", "orig_pos", "channel", "label", "table",
              # M6 per-stratum columns (multi-dimensional ones are flattened per row)
              "strata_table", "strata_g2", "strata_delta_null", "strata_delta_common",
              "strata_informative", "strata_m_complete",
              # M9 contrast per-group / per-cell columns
              "theta_group", "g2_group", "log10_p_group", "n_informative_cells_group",
              "group_table", "cell_table",
              # M7.4 verify()
              "dp_table", "dp_symbols", "verify_table")


@dataclass
class Hits(HitArrays):
    """Annotated top-K hits. Base arrays as :class:`HitArrays`; the annotation columns
    live in ``data`` and are also attributes (``hits.g2``, ``hits["g2"]``)."""

    data: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def __getattr__(self, name):
        data = self.__dict__.get("data")
        if data is not None and name in data:
            return data[name]
        raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")

    def __getitem__(self, name: str):
        if name in ("rank", "loci", "columns", "score"):
            return getattr(self, name)
        return self.data[name]

    @property
    def column_names(self) -> list[str]:
        return ["rank", "score", "loci", "columns"] + list(self.data)

    @property
    def k(self) -> int:
        return int(self.loci.shape[1]) if self.loci.ndim == 2 else 0

    # -- matched local background ------------------------------------------------
    def twins(self, ds, n_twins: int = 8, **kwargs):
        """Draw ``n_twins`` matched twins per hit (:func:`hgsse.calibrate.twin_background`)
        and add the per-hit twin columns to this table (``twin_n``, ``twin_mean``,
        ``twin_median``, ``twin_sd``, ``twin_contrast``, ``twin_ratio``, ``twin_rank``,
        ``twin_emp_p``, ``twin_lambda``, ``twin_shortfall``, ``twin_widen_level``,
        ``twin_n_eligible``, ``twin_min_shift``, ``twin_min_shift_level``, ``twin_max_shift``,
        ``twin_score`` / ``twin_g2`` / ``twin_z`` / ``twin_columns`` / ``twin_shift`` as
        per-twin lists, ``log10_p_twin_f``; and, from the pooled twins, ``lambda_twin``,
        ``log10_p_twin`` and ``log10_p_twin_bonf``) and the summary to ``meta["twins"]``.

        Hits were selected by their score on this data, so they beat their twins by
        construction: a :class:`hgsse.calibrate.TwinSelectionWarning` is emitted and the
        aggregate p-values are withheld. Use the pooled lambda (``log10_p_twin``) for
        calibration. ``blocks`` defaults to the scan topology's block sizes. Returns the
        :class:`hgsse.calibrate.TwinResult`.

        Hits of a scan with sample strata score targets and twins with the scan's stratified
        statistic (same strata, ``min_stratum_size`` and ``strata_score``) unless ``strata``
        is passed explicitly (``strata=False``: unstratified twins)."""
        from .calibrate import twin_background

        if "contrast" in self.meta:
            raise NotImplementedError("twins() is not supported for contrast scans (M9)")
        _inherit_strata(self, kwargs)
        if kwargs.get("blocks") is None:
            bs = (self.meta.get("topology") or {}).get("block_sizes")
            kwargs["blocks"] = tuple(bs) if bs else None
        kwargs.setdefault("selected", True)
        kwargs.setdefault("stacklevel", 3)
        mc = (self.meta.get("complete_case") or {}).get("min_complete")
        if mc is not None:  # M7.3: twins use the scan's complete-count floor
            kwargs.setdefault("min_complete", int(mc))
        tr = twin_background(ds, self, n_twins, **kwargs)
        self.data.update(tr.hit_columns(n_evaluated=self.meta.get("n_evaluated")))
        self.meta["twins"] = _clean(tr.to_dict())
        return tr

    # -- two-stage hook (M6b) -----------------------------------------------------
    def rescore(self, ds, fn, **kwargs) -> dict:
        """Rescore (a subset of) these hits with a user function: the two-stage hook
        (:func:`hgsse.rescore.rescore`; e.g. ``fn = hgsse.rescore.logistic_kway(pcs)``).
        Adds ``{name}_log10_p``, ``{name}_log10_p_bonf`` (Bonferroni over the scan's
        ``n_evaluated``) and the function's other outputs as columns."""
        from .rescore import rescore as _rescore

        return _rescore(self, ds, fn, **kwargs)

    # -- clumping (M7.4) -----------------------------------------------------------
    def clump(self, distance: int, mask=None) -> "Clumps":
        """Greedy index-distance clumping of these hits (:func:`clump`): adds the columns
        ``clump_index`` (bool, index hit), ``clump_id`` (0.. in order of strength, -1 for
        hits outside ``mask``), ``clump_index_row`` (row of the hit's index hit in this
        table, -1 outside ``mask``), ``clump_index_rank`` (its candidate rank) and
        ``clump_size`` (members of the hit's clump, 0 outside ``mask``), and the summary to
        ``meta["clump"]``.  ``mask`` (bool, length n) restricts clumping to a subset, e.g.
        the Bonferroni-significant hits.  Returns the :class:`Clumps` over the whole table
        (rows outside ``mask``: not index, ``clump_id`` = ``index_of`` = -1, size 0)."""
        n = len(self)
        sel = np.ones(n, bool) if mask is None else np.asarray(mask, dtype=bool).reshape(-1)
        if sel.shape[0] != n:
            raise ValueError("mask must have one entry per hit")
        rows = np.flatnonzero(sel)
        k = self.k
        c = clump(np.asarray(self.loci).reshape(n, k)[rows], distance,
                  score=np.asarray(self.score)[rows], rank=np.asarray(self.rank)[rows])
        is_idx = np.zeros(n, bool)
        cid = np.full(n, -1, np.int64)
        irow = np.full(n, -1, np.int64)
        size = np.zeros(n, np.int64)
        is_idx[rows] = c.is_index
        cid[rows] = c.clump_id
        irow[rows] = rows[c.index_of]
        size[rows] = c.clump_size
        self.data["clump_index"] = is_idx
        self.data["clump_id"] = cid
        self.data["clump_index_row"] = irow
        ranks = np.asarray(self.rank, dtype=np.int64)
        self.data["clump_index_rank"] = (np.where(irow >= 0, ranks[np.maximum(irow, 0)], -1)
                                         if n else np.zeros(0, np.int64))
        self.data["clump_size"] = size
        self.meta["clump"] = _clean(dict(c.summary(), n_hits_clumped=int(rows.size),
                                         masked=mask is not None))
        return Clumps(is_index=is_idx, index_of=irow, clump_id=cid, clump_size=size,
                      distance=c.distance)

    # -- direction of contrast hits (M9b) ------------------------------------------
    def is_carried_by(self, group) -> np.ndarray:
        """Boolean mask (one entry per hit) of contrast hits whose ``carried_by`` is
        ``group``: a group label as passed to ``contrast=`` (any type; compared as its
        string), ``"reversed"`` or ``"neither"``. Use it to subset columns
        (``hits.g2[hits.is_carried_by("selected")]``) or as ``mask=`` of :meth:`clump`.
        Raises ValueError for a value that is not a group of this scan or a reserved one."""
        if "contrast" not in self.meta or "carried_by" not in self.data:
            raise ValueError("is_carried_by() needs the hits of a contrast scan "
                             "(scan(..., contrast=labels))")
        names = [str(_name_of(x)) for x in self.meta["contrast"].get("groups", [])]
        g = str(_name_of(group))
        if g in (CARRIED_REVERSED, CARRIED_NEITHER) or g in names:
            key = g          # a group named "reversed" / "neither": pass "group:<name>"
        elif g.startswith("group:") and g[6:] in names:
            key = g
        else:
            raise ValueError(f"{group!r} is not a contrast group ({names}) nor "
                             f"{CARRIED_REVERSED!r} / {CARRIED_NEITHER!r}")
        return np.asarray(self.data["carried_by"]).astype(str) == key

    # -- verification against the original symbols (M7.4) ----------------------
    def verify(self, seq, ds, **kwargs) -> dict:
        """:func:`verify` these hits against the original ``seq`` (adds the columns)."""
        return verify(self, seq, ds, **kwargs)

    # -- export ----------------------------------------------------------------
    def to_arrow(self):
        """``pyarrow.Table``; per-site / per-cell columns as list columns; ``meta`` stored
        as JSON in the schema metadata (key ``hgsse``)."""
        import pyarrow as pa

        arrays, names = [], []
        for name in self.column_names:
            v = self[name]
            arrays.append(_to_arrow_array(pa, v, name in _LIST_COLS or np.ndim(v) == 2))
            names.append(name)
        tbl = pa.table(arrays, names=names)
        md = {META_KEY: json.dumps(self.meta, default=_json_default).encode()}
        return tbl.replace_schema_metadata(md)

    def to_parquet(self, path, **kwargs) -> None:
        """Write to Parquet with pyarrow (metadata included)."""
        import pyarrow.parquet as pq

        pq.write_table(self.to_arrow(), path, **kwargs)

    def to_pandas(self):
        """pandas DataFrame (list columns become object columns of numpy arrays);
        ``df.attrs['hgsse']`` holds the metadata. Requires pandas."""
        try:
            import pandas  # noqa: F401
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("Hits.to_pandas() needs pandas; use to_arrow() instead") from e
        df = self.to_arrow().to_pandas()
        df.attrs["hgsse"] = self.meta
        return df


def _to_arrow_array(pa, v, as_list: bool):
    v = np.asarray(v)
    if as_list and v.ndim > 2:
        v = v.reshape(v.shape[0], -1)
    if as_list and v.ndim == 2:
        n, w = v.shape
        flat = v.reshape(-1)
        values = pa.array(flat.tolist() if flat.dtype.kind in "OU" else flat)
        offsets = pa.array(np.arange(0, n * w + 1, w, dtype=np.int32) if n else
                           np.zeros(1, dtype=np.int32))
        return pa.ListArray.from_arrays(offsets, values)
    if v.dtype.kind in "OU":
        return pa.array(v.tolist())
    return pa.array(v)


def read_parquet(path):
    """Read a Parquet file written by :meth:`Hits.to_parquet`:
    returns ``(pyarrow.Table, meta dict)``."""
    import pyarrow.parquet as pq

    tbl = pq.read_table(path)
    md = tbl.schema.metadata or {}
    meta = json.loads(md[META_KEY].decode()) if META_KEY in md else {}
    return tbl, meta


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (tuple, set)):
        return list(o)
    return str(o)


def _clean(x):
    """Recursively make a value JSON-safe (non-finite floats -> None)."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        f = float(x)
        return f if math.isfinite(f) else None
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    return x


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------
def describe_topology(topo) -> dict:
    """JSON-friendly description of a :class:`hgsse.Topology` (builder + parameters when
    known, block sizes, gaps, pattern rows; explicit tables when small)."""
    d = dict(repr=repr(topo), k=topo.k, n_blocks=topo.n_blocks,
             block_sizes=list(topo.block_sizes),
             gaps=[[g[0], g[1]] for g in topo.gaps],
             pattern_rows=[int(P.shape[0]) for P in topo.patterns])
    spec = getattr(topo, "_spec", None)
    if spec is not None:
        d["builder"] = spec[0]
        d["params"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in spec[1].items()}
    elif sum(int(P.size) for P in topo.patterns) <= 5000:
        d["patterns"] = [P.tolist() for P in topo.patterns]
    return d


def dataset_summary(ds) -> dict:
    maf = np.minimum(ds.col_freq, 1.0 - ds.col_freq)[ds.col_valid.astype(bool)]
    return dict(M=int(ds.M), L=int(ds.L), c=int(ds.c), n_cols=int(ds.n_cols),
                n_valid_cols=int(ds.n_valid_cols), n_sites_input=int(ds.n_sites_input),
                alphabet=ds.alphabet.name, alphabet_symbols=list(ds.alphabet.symbols),
                reduction=ds.reduction, missing=ds.missing, min_maf=float(ds.min_maf),
                compact=bool(ds.compact), channel_labels=list(ds.channel_labels),
                maf_median=float(np.median(maf)) if maf.size else None,
                missing_rate=float(np.mean(ds.missing_frac)) if ds.L else 0.0)


def _versions() -> dict:
    import numpy
    from . import __version__
    v = dict(hgsse=__version__, numpy=numpy.__version__, python=platform.python_version())
    try:
        import pyarrow
        v["pyarrow"] = pyarrow.__version__
    except ImportError:  # pragma: no cover
        pass
    return v


# ---------------------------------------------------------------------------
# Annotation
# ---------------------------------------------------------------------------
def _column_labels(ds, columns: np.ndarray) -> np.ndarray:
    if columns.size == 0:
        return np.empty(columns.shape, dtype=object)
    uniq, inv = np.unique(columns, return_inverse=True)
    labs = np.array([ds.column_label(int(c)) for c in uniq], dtype=object)
    return labs[inv].reshape(columns.shape)


def annotate(res, ds=None, *, exact: bool = True, local_null=None, permutation_null=None,
             gc_clamp: bool = True, n_threads: int | None = None, scan_args: dict | None = None,
             bits=None, strata_tables: bool = False) -> Hits:
    """Annotate the hits of a :class:`hgsse.scan.ScanResult` (see the module docstring).

    ``ds`` (a :class:`hgsse.Dataset`) supplies the packed bits, ``orig_pos`` and labels; if
    None, pass ``bits`` and the dataset-dependent columns are omitted. ``exact=False`` skips
    the exact conditional p-value (NaN). ``local_null``: a
    :class:`hgsse.calibrate.LocalNull`; ``permutation_null``: a
    :class:`hgsse.calibrate.PermutationNull`.

    Results of a scan with sample strata (``res.extra["sample_strata"]``) get the
    stratified columns described in the module docstring; ``strata_tables=True`` adds the
    per-stratum tables and fits.
    """
    from . import calibrate as cal

    h = res.hits
    k = int(res.k)
    n = len(h)
    bm = ds.bits if ds is not None else bits
    if bm is None:
        raise ValueError("annotate needs a dataset or bits")
    cols = np.ascontiguousarray(np.asarray(h.columns, dtype=np.int64).reshape(n, k))
    nt = 0 if n_threads is None else int(n_threads)
    extra = getattr(res, "extra", None) or {}
    from . import complete_case as _cc
    cc = _cc.is_complete_case(ds)  # M7.3: tables over each candidate's complete set
    if cc:
        a = _cc.annotate_columns(ds, cols, exact=exact, n_threads=n_threads,
                                 min_complete=extra.get("min_complete"))
    else:
        a = core().annotate_columns(bm, cols, bool(exact), nt)
    n_eval = int(res.n_evaluated)
    sample_ss = extra.get("sample_strata")
    is_contrast = extra.get("strata_score") == "contrast"
    if is_contrast:  # M9: generic columns refer to the group contrast
        ca = _annotate_contrast(sample_ss, ds, cols, exact=exact, n_threads=n_threads)
        pooled = a
        a = dict(pooled)
        a["g2"], a["z"] = ca["g2_contrast"], ca["z_contrast"]
        a["unidentifiable"] = (ca["n_informative_groups"] < 2).astype(np.uint8)
        a["log10_p"] = ca["log10_p_contrast"]
        a["log10_p_exact"] = ca["log10_p_exact"]
    elif sample_ss is not None:  # M6: generic columns refer to the stratified test
        sa = (_cc.annotate_strata(sample_ss, ds, cols, exact=exact, n_threads=n_threads) if cc
              else sample_ss.annotate(cols, exact=exact, n_threads=n_threads))
        pooled = a
        a = dict(pooled)
        a["g2"], a["z"] = sa["g2_common"], sa["z"]
        a["unidentifiable"] = (sa["n_informative"] == 0).astype(np.uint8)
        a["log10_p"] = sa["log10_p_common"]
        a["log10_p_exact"] = sa["log10_p_exact"]

    data = {}
    data["table"] = a["table"]
    for key in ("g2", "delta", "z"):
        data[key] = a[key]
    data["unidentifiable"] = a["unidentifiable"].astype(bool)
    data["coinfo"] = a["coinfo"]
    data["parity"] = a["parity"]
    data["log10_p"] = a["log10_p"]
    data["log10_p_exact"] = a["log10_p_exact"]
    data["log10_p_bonf"] = cal.bonferroni_log10(a["log10_p"], n_eval)
    data["log10_p_exact_bonf"] = cal.bonferroni_log10(a["log10_p_exact"], n_eval)
    n_unid = int(extra.get("n_unidentifiable", 0))
    n_testable = max(n_eval - n_unid, 0)
    data["log10_p_exact_testable_bonf"] = cal.bonferroni_log10(a["log10_p_exact"], n_testable)
    tarone = extra.get("tarone")
    if tarone is not None:  # M12 full Tarone (opt-in)
        _tarone_columns(data, a, sa if (sample_ss is not None and not is_contrast) else None,
                        sample_ss, tarone, n_threads)
    prefix = res.metric == "g2" and (sample_ss is None or extra.get("strata_score") == "common"
                                     or (is_contrast and sample_ss.n_groups == 2))
    q, ex = cal.bh_log10_tail(a["log10_p"], max(n_eval, n), is_prefix=prefix)
    data["log10_q_bh"] = q
    data["bh_exact"] = ex
    if cc:
        data["m_complete"] = np.asarray(a["m_complete"], dtype=np.int64)
    if is_contrast:
        del data["delta"]
        _contrast_columns(data, ca, pooled, sample_ss, strata_tables)
    elif sample_ss is not None:
        del data["delta"]
        for key in ("g2_common", "theta", "g2_sum", "g2_het", "n_informative", "log10_p_sum",
                    "log10_p_het"):
            data[key] = sa[key]
        from .strata import sparse_strata_columns  # M11: conditional score, sparse strata
        data.update(sparse_strata_columns(sa, k))
        data["g2_pooled"] = pooled["g2"]
        data["delta_pooled"] = pooled["delta"]
        data["z_pooled"] = pooled["z"]
        data["log10_p_pooled"] = pooled["log10_p"]
        if strata_tables:
            for key in ("strata_table", "strata_g2", "strata_delta_null",
                        "strata_delta_common"):
                data[key] = sa[key]
            data["strata_informative"] = sa["strata_informative"].astype(bool)
            if cc:  # per-stratum complete counts
                data["strata_m_complete"] = np.asarray(sa["strata_table"]).sum(axis=-1)

    if ds is not None:
        loci = np.asarray(h.loci, dtype=np.int64).reshape(n, k)
        data["orig_pos"] = ds.orig_pos[loci] if n else np.zeros((0, k), dtype=np.int64)
        data["channel"] = cols % ds.c
        data["label"] = _column_labels(ds, cols)

    lam = res.lambda_gc
    if lam is not None and np.isfinite(lam):
        data["log10_p_gc"] = cal.gc_adjust_log10_p(a["g2"], lam, clamp=gc_clamp)

    if local_null is not None:
        asg = local_null.assign(np.asarray(h.loci).reshape(n, k), cols)
        data["stratum_region"] = asg["region"]
        data["stratum_maf_bin"] = asg["maf_bin"]
        data["stratum_span_bin"] = asg["span_bin"]
        data["stratum_level"] = asg["level"]
        data["stratum_n"] = asg["n"]
        data["lambda_local"] = asg["lam"]
        data["lambda_local_censored"] = asg["censored"]
        lp = local_null.adjust_log10_p(a["g2"], asg["lam"])
        data["log10_p_local"] = lp
        data["log10_p_local_bonf"] = cal.bonferroni_log10(lp, n_eval)

    if permutation_null is not None:
        sc = np.asarray(h.score, dtype=np.float64)
        e, c = permutation_null.efdr(sc)
        data["efdr"] = e
        data["efdr_censored"] = c
        data["efdr_null_mean"] = permutation_null.null_counts(sc)[0]

    meta = dict(
        format="hgsse.hits/1",
        metric=res.metric, k=k, n_hits=n,
        n_evaluated=n_eval, n_skipped_invalid=int(res.n_skipped_invalid),
        n_candidates=int(res.n_candidates),
        topology=describe_topology(res.topology),
        device=res.device, device_requested=getattr(res, "device_requested", None),
        device_reason=getattr(res, "device_reason", None),
        path=res.path, n_threads=int(res.n_threads),
        seconds=float(res.seconds),
        lambda_gc=lam,
        lambda_gc_censored=getattr(res, "lambda_gc_censored", None),
        lambda_q95=getattr(res, "lambda_q95", None),
        lambda_q95_censored=getattr(res, "lambda_q95_censored", None),
        n_unidentifiable=n_unid, n_testable=n_testable,
        truncated=getattr(res, "truncated", None),
        histogram=None if res.histogram is None else np.asarray(res.histogram).tolist(),
        dataset=dataset_summary(ds) if ds is not None else None,
        versions=_versions(),
        multiple_testing=dict(
            n_tests=n_eval, n_testable=n_testable,
            bh="asymptotic p over the retained tail with the exact total count; "
               "bh_exact marks exact values, others are upper bounds"),
    )
    if scan_args:
        meta["scan_args"] = scan_args
    if local_null is not None:
        meta["local_null"] = local_null.describe()
    if permutation_null is not None:
        meta["permutation_null"] = permutation_null.describe()
    if is_contrast:
        meta["contrast"] = dict(
            sample_ss.describe(), n_untestable=int(extra.get("n_unidentifiable", 0)),
            n_testable=n_testable,
            statistic="g2_contrast: one k-way term shared by all groups vs one per group, "
                      "lower-order terms free per group (x stratum); df = informative "
                      "groups - 1",
            multiple_testing="Bonferroni over n_evaluated (asymptotic) and n_testable "
                             "(candidates informative in >= 2 groups; exact p)",
            carried_by_rule=(f"z_g = sign(theta_g) sqrt(g2_g) per group; 'neither' if every "
                             f"|z_g| < {CARRIED_BY_Z:g}; two groups: 'reversed' if both "
                             f"|z_g| >= {CARRIED_BY_Z:g} with opposite signs; otherwise the "
                             "group with the largest g2_g (G > 2: descriptive)"),
            carried_by_counts=_counts(data.get("carried_by")))
        if exact:  # M15: how each hit's exact p was computed
            meth = np.asarray(ca.get("exact_method", np.zeros(0, np.int8)))
            meta["contrast"]["exact_methods"] = dict(
                trivial=int(np.sum(meth == 0)),
                enumeration=int(np.sum((meth == 1) & ~data["exact_capped"])),
                tilted=int(np.sum(meth == 2)), capped=int(np.sum(data["exact_capped"])))
    elif sample_ss is not None:
        from . import strata as _st
        n_sparse = int(np.count_nonzero(data["sparse_strata"]))
        meth = np.asarray(sa.get("exact_method", np.zeros(0, np.int8)))
        meta["sample_strata"] = dict(
            sample_ss.describe(), score=extra.get("strata_score", "common"),
            n_unidentifiable=int(extra.get("n_unidentifiable", 0)),
            multiple_testing="Bonferroni / BH on the common-effect p-values",
            n_sparse_strata=n_sparse,
            sparse_strata_rule=(f"k >= {_st.SPARSE_MIN_K} and mfc < {_st.SPARSE_MFC:g} (mean "
                                "smallest fitted null cell per informative stratum)"),
            exact_methods=dict(closed=int(np.sum(meth == 0)), convolution=int(np.sum(meth == 1)),
                               tilted=int(np.sum(meth == 2))) if exact else None)
        msg = _st.sparse_strata_message(n_sparse, n, k)
        if msg is not None:
            import warnings as _w
            _w.warn(msg, _st.StrataWarning, stacklevel=3)
    if cc:
        meta["complete_case"] = _cc.describe(ds, extra.get("min_complete"),
                                             extra.get("n_unidentifiable"))
    if tarone is not None:  # M12
        meta["multiple_testing"].update(
            n_testable_tarone=int(tarone["n_testable_tarone"]),
            tarone_alpha=float(tarone["alpha"]),
            tarone="full Tarone: Bonferroni of the exact p over n_testable_tarone, valid at "
                   "tarone_alpha (docs/STATISTICS.md)")
        meta["tarone"] = _tarone_meta(tarone)
    _topk_buffer_check(data, res, n)
    meta = _clean(meta)
    out = Hits(rank=h.rank, loci=h.loci, columns=h.columns, score=h.score, data=data,
               meta=meta)
    if sample_ss is not None and not is_contrast:  # M6b: twins() / rescore() reuse strata
        out._sample_strata = sample_ss
        out._strata_score = extra.get("strata_score", "common")
    return out


def _tarone_columns(data: dict, a: dict, sa, sample_ss, tarone: dict, n_threads) -> None:
    """M12 columns ``log10_p_min`` and ``log10_p_exact_tarone_bonf``."""
    from . import calibrate as cal
    nt = 0 if n_threads is None else int(n_threads)
    if sa is not None:
        tab = np.ascontiguousarray(np.asarray(sa["strata_table"], dtype=np.int64))
        mss = int(sample_ss.min_stratum_size)
    else:
        tab = np.ascontiguousarray(np.asarray(a["table"], dtype=np.int64))
        mss = 0
    if tab.shape[0] == 0:
        data["log10_p_min"] = np.zeros(0, dtype=np.float64)
    else:
        data["log10_p_min"] = np.asarray(core().tarone_log10_p_min(tab, mss, nt))
    data["log10_p_exact_tarone_bonf"] = cal.bonferroni_log10(
        a["log10_p_exact"], max(int(tarone["n_testable_tarone"]), 1))


def _tarone_meta(tarone: dict) -> dict:
    """JSON summary of ``extra["tarone"]`` (histogram stored sparsely: enough to recompute
    the denominator for another alpha with :func:`hgsse.scan.tarone_solve`)."""
    h = np.asarray(tarone["histogram"], dtype=np.int64)
    nz = np.flatnonzero(h)
    return dict({k: v for k, v in tarone.items() if k != "histogram"},
                histogram_bins=nz.tolist(), histogram_counts=h[nz].tolist(),
                histogram_size=int(h.size))


#: Share of exact-Bonferroni-significant retained hits above which annotation warns that
#: top_k may be truncating the significant set (statistical audit Q2).
TOPK_BUFFER_SHARE = 0.5


def _topk_buffer_check(data: dict, res, n: int, alpha: float = 0.05) -> None:
    """One :class:`TopKBufferWarning` when a truncated scan's retained hits are more than
    half exact-Bonferroni significant (``log10_p_exact_testable_bonf <= log10(alpha)``)."""
    if not getattr(res, "truncated", None) or n == 0:
        return
    lp = np.asarray(data.get("log10_p_exact_testable_bonf", ()), dtype=np.float64)
    if lp.size != n or not np.isfinite(lp).any():
        return
    n_sig = int(np.sum(lp <= math.log10(alpha)))
    if n_sig > TOPK_BUFFER_SHARE * n:
        from .scan import _warn_user
        _warn_user(f"{n_sig} of the {n} retained hits are exact-Bonferroni significant at "
                   f"alpha = {alpha:g} and more candidates qualified (truncated): the scan "
                   "ranks by g2 and the exact p is not monotone in g2, so the retained set "
                   "may be cutting into the significant set. Raise top_k to at least twice "
                   "the number of significant hits wanted (10-50x for an exact-p top list "
                   "on sparse designs); docs/API.md top_k", TopKBufferWarning, 4)


def _annotate_contrast(cs, ds, cols, *, exact: bool, n_threads) -> dict:
    """``ContrastStrata.annotate`` on ordinary or (complete-case datasets) complete-case
    cell tables."""
    from . import complete_case as _cc
    if _cc.is_complete_case(ds):
        sp = _cc.stratify_presence(cs, ds.presence, n_threads)
        return cs.annotate(cols, exact=exact, n_threads=n_threads, presence_strata=sp,
                           c=int(ds.c))
    return cs.annotate(cols, exact=exact, n_threads=n_threads)


#: Per-group column stems of a contrast scan (``theta_<group>`` etc.).
_CONTRAST_GROUP_STEMS = ("theta", "g2", "log10_p")


def _contrast_columns(data: dict, ca: dict, pooled: dict, cs, strata_tables: bool) -> None:
    """Contrast annotation columns (M9; module docstring)."""
    from .reference import asymptotic_log10_p
    for key in ("g2_contrast", "df", "z_contrast", "theta_diff", "n_informative_groups",
                "n_informative_cells", "g2_sum", "g2_common", "theta_common"):
        data[key] = ca[key]
    data["log10_p_contrast"] = ca["log10_p_contrast"]
    data["exact_capped"] = np.asarray(ca["exact_capped"]).astype(bool)
    if cs.n_groups != 2:   # signed quantities are two-group only
        data["z_contrast"] = np.full_like(np.asarray(ca["z_contrast"], dtype=np.float64), np.nan)
        data["theta_diff"] = np.full_like(np.asarray(ca["theta_diff"], dtype=np.float64), np.nan)
    th = np.asarray(ca["theta_group"], dtype=np.float64)
    g2g = np.asarray(ca["g2_group"], dtype=np.float64)
    lpg = np.array([[asymptotic_log10_p(float(v)) for v in row] for row in g2g]).reshape(g2g.shape)
    data["theta_group"] = th
    data["g2_group"] = g2g
    data["log10_p_group"] = lpg
    data["n_informative_cells_group"] = np.asarray(ca["n_informative_cells_group"], np.int64)
    data["group_table"] = ca["group_table"]
    names = [str(_name_of(x)) for x in cs.group_names.tolist()]
    safe = all(n.isidentifier() for n in names) and len(set(names)) == len(names)
    if safe:
        new = {f"{stem}_{n}" for stem in _CONTRAST_GROUP_STEMS for n in names}
        safe = not (new & set(data)) and not (new & set(pooled))
    if safe:
        for j, n in enumerate(names):
            data[f"theta_{n}"] = th[:, j]
            data[f"g2_{n}"] = g2g[:, j]
            data[f"log10_p_{n}"] = lpg[:, j]
    data["carried_by"] = carried_by(th, g2g, names)
    data["g2_pooled"] = pooled["g2"]
    data["delta_pooled"] = pooled["delta"]
    data["z_pooled"] = pooled["z"]
    data["log10_p_pooled"] = pooled["log10_p"]
    if strata_tables:
        data["cell_table"] = ca["cell_table"]


def _counts(v) -> dict:
    if v is None:
        return {}
    u, c = np.unique(np.asarray(v).astype(str), return_counts=True)
    return {str(a): int(b) for a, b in zip(u, c)}


#: ``carried_by`` (M9b): a group's within-group term counts as nominally significant when
#: ``|z_g| = sqrt(g2_g) >= CARRIED_BY_Z`` (two-sided p <= 0.046 on its own).
CARRIED_BY_Z = 2.0
#: Reserved ``carried_by`` values (never a group name: see :func:`carried_by`).
CARRIED_REVERSED = "reversed"
CARRIED_NEITHER = "neither"


def carried_by(theta_group, g2_group, names, z_min: float = CARRIED_BY_Z) -> np.ndarray:
    """Direction of contrast hits (M9b): (n,) array of str.

    ``z_g = sign(theta_g) sqrt(g2_g)`` is the signed within-group 1-df test of group g
    (columns ``theta_group`` / ``g2_group``; NaN counts as 0). Per hit:

    * ``"neither"`` when no group is nominally significant alone (every ``|z_g| < z_min``,
      including untestable hits): the groups differ, but neither term is clear by itself;
    * ``"reversed"`` (two groups) when both groups are nominally significant
      (``|z_g| >= z_min``) with opposite signs;
    * otherwise the name (``str``) of the group with the largest within-group ``g2``: both
      terms have the same sign, or one is ~0 (not significant). For G > 2 this is the
      group with the largest ``g2_g`` (descriptive only: it does not say which pairs of
      groups differ, and "reversed" is not used).

    A group literally named ``"reversed"`` or ``"neither"`` is shown as ``"group:<name>"``.
    """
    th = np.asarray(theta_group, dtype=np.float64)
    g2 = np.asarray(g2_group, dtype=np.float64)
    n = th.shape[0] if th.ndim else 0
    G = len(names)
    if n == 0:
        return np.zeros(0, dtype=object).astype(str)
    th = th.reshape(n, G)
    g2 = np.nan_to_num(g2.reshape(n, G), nan=0.0, posinf=np.inf)
    g2 = np.maximum(g2, 0.0)
    absz = np.sqrt(g2)
    sig = absz >= float(z_min)
    sgn = np.sign(np.nan_to_num(th, nan=0.0))
    labels = [f"group:{x}" if x in (CARRIED_REVERSED, CARRIED_NEITHER) else str(x)
              for x in names]
    best = np.argmax(g2, axis=1)
    out = np.array(labels, dtype=object)[best]
    out[~sig.any(axis=1)] = CARRIED_NEITHER
    if G == 2:
        rev = sig.all(axis=1) & (sgn[:, 0] * sgn[:, 1] < 0)
        out[rev] = CARRIED_REVERSED
    return out.astype(str)


def _name_of(x):
    if isinstance(x, (bytes, np.bytes_)):
        return x.decode(errors="replace")
    return x


def _inherit_strata(hits, kwargs: dict) -> None:
    """Default ``strata`` / ``strata_score`` of a twins call from the scan (M6b)."""
    if "strata" in kwargs:
        if kwargs["strata"] is False:
            kwargs["strata"] = None
        return
    ss = getattr(hits, "_sample_strata", None)
    if ss is not None:
        kwargs["strata"] = ss
        kwargs.setdefault("strata_score", getattr(hits, "_strata_score", "common"))


# ---------------------------------------------------------------------------
# Clumping (M7.4): LD / overlap echoes of stronger hits
# ---------------------------------------------------------------------------
@dataclass
class Clumps:
    """Result of :func:`clump`, aligned with the input hits.

    is_index : (n,) bool  the hit starts a clump
    index_of : (n,) int64 position (in the input arrays) of the hit's index hit (itself
               for index hits; -1 for hits excluded by a mask)
    clump_id : (n,) int64 clump number, 0.. in order of index-hit strength (-1 if excluded)
    clump_size : (n,) int64 number of hits in the hit's clump (0 if excluded)
    """

    is_index: np.ndarray
    index_of: np.ndarray
    clump_id: np.ndarray
    clump_size: np.ndarray
    distance: int

    @property
    def n_index(self) -> int:
        return int(self.is_index.sum())

    @property
    def n_echo(self) -> int:
        return int(np.sum((self.clump_id >= 0) & ~self.is_index))

    @property
    def index_positions(self) -> np.ndarray:
        """Positions of the index hits, strongest first."""
        pos = np.flatnonzero(self.is_index)
        return pos[np.argsort(self.clump_id[pos], kind="stable")]

    def summary(self) -> dict:
        sz = self.clump_size[self.is_index]
        return dict(distance=int(self.distance), n_index=self.n_index, n_echo=self.n_echo,
                    max_clump_size=int(sz.max()) if sz.size else 0,
                    rule="greedy by (score desc, rank asc); echo iff every site is within "
                         "`distance` loci of the corresponding site of a stronger index hit")


def clump(loci, distance: int, *, score=None, rank=None) -> Clumps:
    """Greedy index-distance clumping of hits (plain arrays or :class:`Hits` columns).

    Hits are visited by (``score`` descending, ``rank`` ascending); without ``score`` the
    input order is the strength order (scan output is already sorted that way).  A hit is
    an **echo** when each of its k sites is within ``distance`` loci of the corresponding
    site (same position in the sorted site tuple) of a stronger **index** hit; it joins the
    strongest such index hit's clump.  Otherwise it becomes a new index hit.  Echoes never
    start or extend clumps (no chaining).

    Distances are in loci (the scan's locus indices, ``hits.loci``), not columns, so all
    channels of a one-hot locus are distance 0 apart and multi-block tuples are compared
    site by site.  Ties in score are broken by rank, matching the scan's hit order.
    ``loci``: (n, k) integer array.  Cost: about n x (index hits near the first site).
    """
    L = np.asarray(loci, dtype=np.int64)
    if L.ndim == 1:
        L = L.reshape(-1, 1)
    n = L.shape[0]
    d = int(distance)
    if d < 0:
        raise ValueError("distance must be >= 0")
    if score is not None:
        sc = np.asarray(score, dtype=np.float64).reshape(-1)
        rk = (np.arange(n, dtype=np.int64) if rank is None
              else np.asarray(rank, dtype=np.int64).reshape(-1))
        if sc.shape[0] != n or rk.shape[0] != n:
            raise ValueError("score and rank must have one entry per hit")
        order = np.lexsort((rk, -sc))
    else:
        order = np.arange(n)
    is_index = np.zeros(n, bool)
    index_of = np.full(n, -1, np.int64)
    clump_id = np.full(n, -1, np.int64)
    # index hits bucketed by first site // (d + 1): candidates lie in buckets b-1, b, b+1
    width = d + 1
    buckets: dict[int, list[int]] = {}
    n_clumps = 0
    for i in order:
        row = L[i]
        b = int(row[0]) // width if row.size else 0
        cand = []
        for bb in (b - 1, b, b + 1):
            lst = buckets.get(bb)
            if lst:
                cand.extend(lst)
        best = -1
        if cand:
            ca = np.asarray(cand, dtype=np.int64)
            ok = (np.abs(L[ca] - row).max(axis=1) <= d) if row.size else np.ones(ca.size, bool)
            if ok.any():
                hit = ca[ok]
                best = int(hit[np.argmin(clump_id[hit])])   # strongest index hit
        if best >= 0:
            index_of[i] = best
            clump_id[i] = clump_id[best]
        else:
            is_index[i] = True
            index_of[i] = i
            clump_id[i] = n_clumps
            n_clumps += 1
            buckets.setdefault(b, []).append(int(i))
    sizes = np.bincount(clump_id[clump_id >= 0], minlength=n_clumps)
    clump_size = np.where(clump_id >= 0, sizes[np.maximum(clump_id, 0)] if n else 0, 0)
    return Clumps(is_index=is_index, index_of=index_of, clump_id=clump_id,
                  clump_size=np.asarray(clump_size, dtype=np.int64), distance=d)


# ---------------------------------------------------------------------------
# verify (M7.4): dominant-pair sub-table and omnibus check on the original symbols
# ---------------------------------------------------------------------------
def _ipf_no_kway(obs: np.ndarray, k: int, tol: float = 1e-10, max_iter: int = 500):
    """Fitted counts of the no-k-way-interaction log-linear model (every (k-1)-way margin
    fixed) by iterative proportional fitting; ``obs`` has shape (B, d_1, ..., d_k)."""
    obs = np.asarray(obs, dtype=np.float64)
    fit = np.ones_like(obs) * (obs.sum(axis=tuple(range(1, k + 1)), keepdims=True)
                               / max(int(np.prod(obs.shape[1:])), 1))
    margins = [obs.sum(axis=j + 1, keepdims=True) for j in range(k)]
    scale = max(float(obs.sum(axis=tuple(range(1, k + 1))).max()), 1.0)
    for _ in range(max_iter):
        prev = fit
        for j in range(k):
            fm = fit.sum(axis=j + 1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio = np.where(fm > 0, margins[j] / np.where(fm > 0, fm, 1.0), 0.0)
            fit = fit * ratio
        if np.max(np.abs(fit - prev)) <= tol * scale:
            break
    return fit


def _g2_dev(obs: np.ndarray, fit: np.ndarray, k: int) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(obs > 0, obs * np.log(np.where(obs > 0, obs, 1.0) /
                                           np.where(fit > 0, fit, 1.0)), 0.0)
    return np.maximum(2.0 * t.sum(axis=tuple(range(1, k + 1))), 0.0)


def loglinear_no_kway_g2(table, *, n_boot: int = 200, seed=0) -> tuple[float, float]:
    """Omnibus test of "no k-way interaction" on a k-dimensional contingency table of any
    shape: G² of the log-linear model with every (k−1)-way margin fixed (IPF fit), and a
    **parametric-bootstrap** p-value ``(1 + #{G²_b >= G²}) / (n_boot + 1)`` from
    multinomial tables drawn from the fitted model (each refitted). No χ² p-value with
    nominal df is given: sparse multi-symbol tables make it unreliable. Returns (G², p);
    p is NaN when ``n_boot == 0``."""
    obs = np.asarray(table, dtype=np.float64)
    k = obs.ndim
    fit = _ipf_no_kway(obs[None], k)
    g2 = float(_g2_dev(obs[None], fit, k)[0])
    if n_boot <= 0:
        return g2, float("nan")
    n = int(round(obs.sum()))
    if n == 0:
        return g2, 1.0
    rng = np.random.default_rng(seed)
    p = (fit[0] / fit[0].sum()).reshape(-1)
    p = p / p.sum()
    sims = rng.multinomial(n, p, size=int(n_boot)).reshape((int(n_boot),) + obs.shape)
    gb = _g2_dev(sims, _ipf_no_kway(sims, k), k)
    pval = (1.0 + float(np.sum(gb >= g2 * (1.0 - 1e-9) - 1e-9))) / (n_boot + 1.0)
    return g2, pval


def _raw_codes(seq, ds) -> np.ndarray:
    from .dataset import _encode_codes
    codes = _encode_codes(seq, ds.alphabet)
    if codes.shape != (ds.M, ds.n_sites_input):
        raise ValueError(f"seq has shape {codes.shape}; the dataset was built from "
                         f"({ds.M}, {ds.n_sites_input})")
    return codes


def verify(hits, seq, ds, *, n_boot: int = 200, seed=0, min_freq: float | None = None,
           alpha: float = 0.05, max_omnibus_cells: int = 50_000,
           n_omnibus: int | None = None, add_columns: bool = True,
           n_threads: int | None = None) -> dict:
    """Check hits against the original symbols (spec §16.6).

    ``seq`` is the array the dataset ``ds`` was built from (no codes are stored). For each
    hit the columns' bits are recomputed from ``seq`` with the dataset's alphabet, missing
    policy and channel map (:attr:`hgsse.Dataset.channel_map`) and compared with the packed
    matrix (``ValueError`` on a mismatch: wrong ``seq``); ``verify_table`` is the
    recomputed binary table (complete-case data: over the complete samples).

    **Primary output — dominant-pair sub-table.** At each site the channel splits the
    symbols into class 0 and class 1; keep the commonest symbol of each class (``dp_symbols``
    ``"class0|class1"``), drop the samples carrying any other symbol (or missing) at any of
    the k sites, and test the k-way interaction of the remaining 2^k table: ``dp_g2``,
    ``dp_z``, ``dp_log10_p`` (χ²₁), ``dp_log10_p_exact`` (exact conditional, spec §4.5),
    ``dp_m`` samples kept and ``dp_frac_kept`` (of M). A binary hit that is a collapse
    artefact (a mixture of minor symbols) has a null sub-table; an allele-specific
    interaction of the dominant symbols keeps it. ``dp_confirmed``: ``dp_log10_p_exact <=
    log10(alpha / n_hits)`` (Bonferroni over the hits verified). The sub-table shares its
    samples with the hit's table, so this is a specificity check, not an independent
    replication.

    **Secondary output — omnibus.** The table of each site's active symbols (frequency
    >= ``min_freq``, default the dataset's ``min_maf``; the dominant pair always) plus an
    "other" class: G² of the no-k-way-interaction log-linear model (``omni_g2``) with a
    parametric-bootstrap p-value from ``n_boot`` tables (``omni_log10_p_boot``; NaN when the
    table has more than ``max_omnibus_cells`` cells). No χ² p-value with nominal df is
    reported (the multi-symbol tables are sparse). ``n_omnibus``: compute it for the first
    ``n_omnibus`` hits only (the strongest; NaN for the rest), to bound the bootstrap cost.

    Missing entries are excluded from both tables (except under ``missing="symbol"``, where
    missing is a symbol). Sample strata are ignored (pooled tables). Adds the columns to
    ``hits`` (``add_columns``) and a summary to ``hits.meta["verify"]``; returns the
    columns as a dict.
    """
    from . import reference as ref
    from .strata import unpack_columns

    del n_threads
    if ds.channel_map is None:
        raise ValueError("verify needs a Dataset built by Dataset.from_numpy (channel map)")
    n = len(hits)
    k = int(np.asarray(hits.loci).shape[1]) if n else int(getattr(hits, "k", 0))
    codes = _raw_codes(seq, ds)
    S = ds.alphabet.size
    sym_miss = ds.missing == "symbol"
    S_all = S + 1 if sym_miss else S            # codes that count as symbols
    cmap = np.asarray(ds.channel_map)
    mf = float(ds.min_maf if min_freq is None else min_freq)
    loci = np.asarray(hits.loci, dtype=np.int64).reshape(n, k)
    cols = np.asarray(hits.columns, dtype=np.int64).reshape(n, k)
    ch = cols % ds.c
    opos = np.asarray(ds.orig_pos)[loci] if n else np.zeros((0, k), np.int64)

    # -- recompute bits of every column used and compare with the packed matrix --------
    ucols = np.unique(cols)
    packed = unpack_columns(ds, ucols)
    pres_all = ds.unpack_presence() if ds.presence is not None else None
    cache = {}
    for j, col in enumerate(ucols):
        l, chn = divmod(int(col), ds.c)
        raw = codes[:, int(ds.orig_pos[l])]
        miss = raw < 0
        if ds.missing in ("major", "drop_site"):
            x = np.where(miss, int(ds.major[l]), raw)
        elif ds.missing in ("symbol", "complete_case"):
            x = np.where(miss, S, raw)
        else:
            x = raw
        m = cmap[0 if cmap.shape[0] == 1 else l, chn]
        b = m[np.clip(x, 0, m.shape[0] - 1)].astype(np.uint8)
        if np.any(x >= m.shape[0]) or np.any(x < 0):
            raise ValueError(f"seq has missing entries at input site {int(ds.orig_pos[l])}; "
                             f"the dataset was built with missing={ds.missing!r}")
        if not np.array_equal(b, packed[:, j]):
            raise ValueError(f"seq does not match the dataset at column {int(col)} (input "
                             f"site {int(ds.orig_pos[l])}): pass the array ds was built from")
        cache[int(col)] = b

    rng = np.random.default_rng(seed)
    out = {key: np.full(n, np.nan) for key in (
        "dp_g2", "dp_z", "dp_log10_p", "dp_log10_p_exact", "dp_frac_kept", "omni_g2",
        "omni_log10_p_boot")}
    out["dp_m"] = np.zeros(n, np.int64)
    out["omni_m"] = np.zeros(n, np.int64)
    out["omni_cells"] = np.zeros(n, np.int64)
    out["dp_table"] = np.zeros((n, 1 << k), np.int64)
    out["verify_table"] = np.zeros((n, 1 << k), np.int64)
    out["dp_symbols"] = np.empty((n, k), dtype=object)
    syms = list(ds.alphabet.symbols) + (["missing"] if sym_miss else [])
    seeds = rng.integers(0, 2**63 - 1, size=max(n, 1))
    for i in range(n):
        Xb = np.stack([cache[int(cols[i, j])] for j in range(k)], axis=1)
        if pres_all is not None:
            okc = pres_all[:, loci[i]].all(axis=1)
            Xb = Xb[okc]
        out["verify_table"][i] = ref.cell_table(Xb, range(k))
        X = np.stack([codes[:, int(opos[i, j])] for j in range(k)], axis=1).astype(np.int64)
        if sym_miss:
            X = np.where(X < 0, S, X)
        dom = np.full((k, 2), -1, np.int64)
        okrow = np.ones(ds.M, bool)
        active = []
        for j in range(k):
            x = X[:, j]
            cnt = np.bincount(x[x >= 0], minlength=S_all)[:S_all]
            m = cmap[0 if cmap.shape[0] == 1 else loci[i, j], ch[i, j], :S_all].astype(bool)
            for cls_, member in ((0, ~m), (1, m)):
                cc = np.where(member, cnt, -1)
                if cc.max() > 0:
                    dom[j, cls_] = int(np.argmax(cc))
            nobs = max(int(cnt.sum()), 1)
            act = set(np.flatnonzero(cnt >= max(mf * nobs, 1e-12) - 1e-9).tolist()) if mf > 0 \
                else set(np.flatnonzero(cnt > 0).tolist())
            act |= {int(d) for d in dom[j] if d >= 0}
            active.append(sorted(act))
            okrow &= x >= 0
            out["dp_symbols"][i, j] = (f"{syms[dom[j, 0]] if dom[j, 0] >= 0 else '-'}|"
                                       f"{syms[dom[j, 1]] if dom[j, 1] >= 0 else '-'}")
        # dominant-pair sub-table
        if (dom >= 0).all():
            keep = np.all((X == dom[:, 0][None, :]) | (X == dom[:, 1][None, :]), axis=1)
            sub = (X[keep] == dom[:, 1][None, :]).astype(np.uint8)
            tab = ref.cell_table(sub, range(k)) if sub.shape[0] else np.zeros(1 << k, np.int64)
            out["dp_table"][i] = tab
            out["dp_m"][i] = int(keep.sum())
            out["dp_frac_kept"][i] = keep.mean()
            if keep.sum() > 0:
                a = core().annotate_columns(core().BitMatrix(np.ascontiguousarray(sub)),
                                            np.arange(k, dtype=np.int64)[None, :], True, 1)
                out["dp_g2"][i] = float(a["g2"][0])
                out["dp_z"][i] = float(a["z"][0])
                out["dp_log10_p"][i] = float(a["log10_p"][0])
                out["dp_log10_p_exact"][i] = float(a["log10_p_exact"][0])
        # omnibus: active symbols + "other"
        Xo = X[okrow]
        shape, idx = [], np.zeros(Xo.shape[0], np.int64)
        for j in range(k):
            act = active[j]
            lut = np.full(S_all, len(act), np.int64)
            lut[act] = np.arange(len(act))
            v = lut[Xo[:, j]]
            d = len(act) + (1 if np.any(v == len(act)) else 0)
            v = np.minimum(v, d - 1)
            idx = idx * d + v
            shape.append(d)
        ncell = int(np.prod(shape))
        out["omni_m"][i] = int(Xo.shape[0])
        out["omni_cells"][i] = ncell
        do_omni = n_omnibus is None or i < int(n_omnibus)
        if do_omni and ncell <= max_omnibus_cells and Xo.shape[0] > 0 and min(shape) >= 2:
            tab = np.bincount(idx, minlength=ncell).reshape(shape)
            g2, p = loglinear_no_kway_g2(tab, n_boot=n_boot, seed=int(seeds[i]))
            out["omni_g2"][i] = g2
            out["omni_log10_p_boot"][i] = math.log10(p) if p == p else float("nan")
    thr = math.log10(alpha / max(n, 1))
    out["dp_confirmed"] = np.nan_to_num(out["dp_log10_p_exact"], nan=0.0) <= thr
    out["verify_bits_ok"] = np.ones(n, bool)
    summary = dict(
        n_hits=n, n_boot=int(n_boot), min_freq=mf, alpha=float(alpha),
        n_dp_confirmed=int(out["dp_confirmed"].sum()),
        dp_confirmation_rate=float(out["dp_confirmed"].mean()) if n else None,
        median_dp_frac_kept=float(np.nanmedian(out["dp_frac_kept"])) if n else None,
        rule="dominant pair: commonest symbol of each channel class per site, other samples "
             "dropped, 1-df g2 + exact conditional p; confirmed iff exact p <= alpha / n_hits."
             " omnibus: active symbols + other, no-k-way log-linear G2, parametric bootstrap")
    if add_columns and hasattr(hits, "data"):
        for key, v in out.items():
            hits.data[key] = v
        hits.meta["verify"] = _clean(summary)
    out["summary"] = summary
    return out
