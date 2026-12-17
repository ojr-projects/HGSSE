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
``g2_pooled``,             the unstratified (pooled-table) statistics for comparison;
``delta_pooled``,          ``table``, ``coinfo`` and ``parity`` are also pooled
``z_pooled``,
``log10_p_pooled``
per-stratum (on request)   ``strata_table`` (n, S, 2^k), ``strata_g2``,
                           ``strata_delta_null``, ``strata_delta_common``,
                           ``strata_informative`` (n, S); with ``strata_tables=True``
=========================  ===========================================================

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

Scan metadata (topology, metric, counts incl. ``n_unidentifiable`` / ``n_testable`` /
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
           "Clumps"]

META_KEY = b"hgsse"
# Columns that hold one value per site (n, k) or per cell (n, 2^k): exported as lists.
_LIST_COLS = ("loci", "columns", "orig_pos", "channel", "label", "table",
              # M6 per-stratum columns (multi-dimensional ones are flattened per row)
              "strata_table", "strata_g2", "strata_delta_null", "strata_delta_common",
              "strata_informative", "strata_m_complete")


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
    if sample_ss is not None:  # M6: generic columns refer to the stratified test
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
    prefix = res.metric == "g2" and (sample_ss is None or extra.get("strata_score") == "common")
    q, ex = cal.bh_log10_tail(a["log10_p"], max(n_eval, n), is_prefix=prefix)
    data["log10_q_bh"] = q
    data["bh_exact"] = ex
    if cc:
        data["m_complete"] = np.asarray(a["m_complete"], dtype=np.int64)
    if sample_ss is not None:
        del data["delta"]
        for key in ("g2_common", "theta", "g2_sum", "g2_het", "n_informative", "log10_p_sum",
                    "log10_p_het"):
            data[key] = sa[key]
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
        device=res.device, path=res.path, n_threads=int(res.n_threads),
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
    if sample_ss is not None:
        meta["sample_strata"] = dict(
            sample_ss.describe(), score=extra.get("strata_score", "common"),
            n_unidentifiable=int(extra.get("n_unidentifiable", 0)),
            multiple_testing="Bonferroni / BH on the common-effect p-values")
    if cc:
        meta["complete_case"] = _cc.describe(ds, extra.get("min_complete"),
                                             extra.get("n_unidentifiable"))
    meta = _clean(meta)
    out = Hits(rank=h.rank, loci=h.loci, columns=h.columns, score=h.score, data=data,
               meta=meta)
    if sample_ss is not None:   # M6b: twins() / rescore() reuse the scan's strata
        out._sample_strata = sample_ss
        out._strata_score = extra.get("strata_score", "common")
    return out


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
