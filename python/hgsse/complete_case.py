"""Complete-case counting (spec §16.5, M7.3): helpers behind ``missing="complete_case"``.

A dataset built with ``Dataset.from_numpy(..., missing="complete_case")`` keeps missing
entries missing: value bits are 0 where a sample is missing and ``ds.presence`` (one packed
column per locus, shared by its channels) records the observed samples. ``hgsse.scan`` then
counts every candidate's 2^k table over its **complete set**, the samples present at all k of
its loci:

    N(T) = popcount(AND_{j in T} v_j  AND  AND_{j not in T} p_j),   N(∅) = m_complete,

and the cells follow by the usual Möbius inversion. g2, delta, z, the exact conditional
p-value and the unidentifiable rule apply to that table unchanged
(:mod:`hgsse.reference` holds the executable definitions).

* **Informative.** A candidate is a test iff ``m_complete >= min_complete`` (default 1,
  ``scan(..., min_complete=)``) and its table is identifiable; otherwise it scores 0 and is
  counted in ``n_unidentifiable`` (so ``n_testable`` excludes it; there is no third
  counter). With sample strata each stratum's table is its complete-case table and a
  stratum is informative iff its complete count is ``>= min_stratum_size`` and its table is
  identifiable; the unstratified case is exactly the one-stratum case.
* **Validity.** Complete-case analysis preserves "no k-way interaction" whenever the
  probability of being complete at the k sites factorises into terms that each involve at
  most k − 1 of the sites' values (multiplying the joint distribution by such a function
  adds no k-way term). Missingness that depends on nothing, on each site's own residue, on
  a sample covariate shared across sites (e.g. a fragment / clade that is gapped in a block
  of columns — the gap artefact of raw alignments) or on fewer than k residues jointly is
  fine. It fails only when missingness depends on all k residues jointly at full order (a
  selection on the k-way pattern). It removes the gap artefact, not phylogeny.
* **Cost.** 2^k AND-popcounts per candidate against 2^(k-1) for the ordinary fast path
  (about 2x at c = 1; the presence half is shared across the channels of a one-hot locus);
  CPU only: ``device="auto"`` (the default) runs it on the CPU (``device_reason``
  "complete_case is CPU-only", with a ``DeviceFallbackWarning`` when the GPU would otherwise
  have been used); an explicit ``device="cuda"`` raises NotImplementedError; metric g2 only.
* **Not supported.** ``null="block_permute"`` (raises); a gap channel under ``onehot``
  (indel co-occurrence is out of scope here; use ``missing="symbol"``).
"""

from __future__ import annotations

import numpy as np

from ._native import core

__all__ = ["DEFAULT_MIN_COMPLETE", "is_complete_case", "check_scan", "stratify_presence",
           "annotate_columns", "annotate_strata", "describe"]

DEFAULT_MIN_COMPLETE = 1


def is_complete_case(ds) -> bool:
    """True if ``ds`` is a ``missing="complete_case"`` dataset (it carries ``presence``)."""
    return ds is not None and getattr(ds, "presence", None) is not None


def check_scan(*, metric: str, device: str, min_complete=None) -> int:
    """Validate scan options for a complete-case dataset; returns ``min_complete``."""
    if device == "cuda":
        raise NotImplementedError(
            "complete-case counting (missing='complete_case') is implemented on the CPU only; "
            "use device='cpu' (a CUDA port is deferred, spec §16.5)")
    if metric != "g2":
        raise ValueError("complete-case counting needs metric='g2' (coinfo / parity are not "
                         "defined on per-candidate sample sets here)")
    mc = DEFAULT_MIN_COMPLETE if min_complete is None else int(min_complete)
    if mc < 0:
        raise ValueError("min_complete must be >= 0")
    return mc


def stratify_presence(sample_strata, presence, n_threads: int | None = None):
    """Build (once) the stratum-sorted copy of ``presence`` matching ``sample_strata``'s
    layout and keep it on the object as ``native_presence``."""
    sp = getattr(sample_strata, "native_presence", None)
    if sp is None:
        sp = core().stratify_bits(presence, sample_strata.codes, sample_strata.n_strata,
                                  int(sample_strata.min_stratum_size),
                                  0 if n_threads is None else int(n_threads))
        sample_strata.native_presence = sp
    sp.min_stratum_size = int(sample_strata.min_stratum_size)
    return sp


def annotate_columns(ds, columns, *, exact: bool = True, n_threads: int | None = None,
                     min_complete: int | None = None, bits=None) -> dict:
    """``_core.annotate_columns`` for ``ds`` (or raw ``bits``), on complete-case tables when
    ``ds`` is a complete-case dataset (then with an extra ``m_complete`` column; candidates
    that are not informative under ``min_complete`` get g2 = 0 and ``unidentifiable``)."""
    cols = np.ascontiguousarray(np.asarray(columns, dtype=np.int64))
    nt = 0 if n_threads is None else int(n_threads)
    if not is_complete_case(ds):
        return core().annotate_columns(ds.bits if ds is not None else bits, cols, bool(exact), nt)
    mc = DEFAULT_MIN_COMPLETE if min_complete is None else int(min_complete)
    return core().annotate_columns_cc(ds.bits, ds.presence, int(ds.c), cols, mc, bool(exact), nt)


def annotate_strata(sample_strata, ds, columns, *, exact: bool = True,
                    n_threads: int | None = None) -> dict:
    """``SampleStrata.annotate`` on per-stratum complete-case tables (complete-case datasets)
    or the ordinary ones."""
    if not is_complete_case(ds):
        return sample_strata.annotate(columns, exact=exact, n_threads=n_threads)
    sp = stratify_presence(sample_strata, ds.presence, n_threads)
    cols = np.ascontiguousarray(np.asarray(columns, dtype=np.int64))
    return core().annotate_strata_cc(sample_strata.native, sp, int(ds.c), cols, bool(exact),
                                     0 if n_threads is None else int(n_threads))


def describe(ds, min_complete: int | None = None, n_unidentifiable: int | None = None) -> dict:
    """JSON-friendly summary for ``Hits.meta["complete_case"]``."""
    npres = np.asarray(ds.n_present)
    d = dict(min_complete=int(DEFAULT_MIN_COMPLETE if min_complete is None else min_complete),
             max_missing=getattr(ds, "max_missing", None),
             n_present_min=int(npres.min()) if npres.size else 0,
             n_present_median=float(np.median(npres)) if npres.size else 0.0,
             rule="table over the samples present at all k loci; informative iff "
                  "m_complete >= min_complete (strata: complete count >= min_stratum_size) "
                  "and identifiable; uninformative candidates count as unidentifiable")
    if n_unidentifiable is not None:
        d["n_unidentifiable"] = int(n_unidentifiable)
    return d
