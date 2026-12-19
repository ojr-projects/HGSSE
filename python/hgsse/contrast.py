"""Group contrast (plan §18, M9): does a k-way term differ between groups of samples?

``hgsse.scan(ds, topology, k, contrast=labels)`` scores every candidate by ``g2_contrast``,
the likelihood-ratio test of

* **null**: one k-way log-linear term theta shared by all groups, against
* **alternative**: one theta_g per group,

with every lower-order term (all site subsets of size < k) free in every group (with
``strata=``: free in every group x stratum cell, theta_g shared across the strata of a
group). df = (informative groups) - 1, so 1 df for two groups. Without strata the statistic
is the strata heterogeneity statistic ``g2_het`` with the groups as strata. With strata

    g2_contrast = sum_g g2_common(group g over its strata) - g2_common(all cells),

and a stratum takes part only if every group has at least ``min_stratum_size`` samples in
it (the others are left out and reported in ``describe()``). The executable definition is
:func:`hgsse.reference.g2_contrast`; docs/STATISTICS.md ("Group contrast") has the limits.

This module only builds the engine's layout: the cells are sample strata of a
:class:`hgsse.strata.SampleStrata` (``ContrastStrata`` subclasses it), marked with their
group, so the stratum-sorted packed matrix, both CPU scan paths, the complete-case counting
and the CUDA strata kernels are reused.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._native import core
from .strata import DEFAULT_MIN_STRATUM_SIZE, MAX_STRATA, SampleStrata, _jsonable, _labels_of, \
    encode_labels

__all__ = ["ContrastStrata", "DEFAULT_MIN_GROUP_SIZE", "EXACT_MAX_POINTS", "EXACT_METHODS",
           "build_contrast"]

#: Default ``min_group_size``: the stratum minimum (20 samples).
DEFAULT_MIN_GROUP_SIZE = DEFAULT_MIN_STRATUM_SIZE

#: Work cap of the exact conditional contrast p-value per hit (M9c): weights evaluated +
#: convolution products + enumerated lattice points. Beyond it ``log10_p_exact`` is NaN and
#: ``exact_capped`` True (use the asymptotic ``log10_p``). Read at annotation time. Since M15
#: two groups (with or without strata) switch to the tilted computation instead when the
#: predicted enumeration work exceeds the cap, so only three or more groups (or a two-group
#: table whose tilted bound cannot be certified) are still capped.
EXACT_MAX_POINTS = 20_000_000

#: Exact-p computations of a contrast annotation (``exact_method`` codes, M15).
EXACT_METHODS = {-1: "not computed", 0: "trivial", 1: "enumeration", 2: "tilted"}


@dataclass
class ContrastStrata(SampleStrata):
    """Engine layout of a group contrast: one engine stratum per (group, sample stratum)
    cell, code ``g * n_sample_strata + h`` (``h = 0`` without strata), group order =
    ``group_names`` (the reference group first).

    group_names : (G,) group labels, reference first, the others in sorted order
    reference : the reference group's label
    strata_names : (S,) sample-stratum labels, or None without strata
    cell_group : (G * S,) group of each cell, -1 for cells of left-out strata
    group_sizes : (G,) samples per group; min_group_size : the minimum (ValueError below)
    stratum_used : (S,) bool, the stratum contains every group (with >= min_stratum_size)
    """

    group_names: np.ndarray = None
    reference: object = None
    strata_names: np.ndarray | None = None
    cell_group: np.ndarray = None
    group_sizes: np.ndarray = None
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE
    stratum_used: np.ndarray | None = None
    warnings: list = field(default_factory=list)

    @property
    def n_groups(self) -> int:
        return int(self.group_names.shape[0])

    @property
    def stratified(self) -> bool:
        return self.strata_names is not None

    @property
    def n_counted(self) -> int:
        """Cells the engine counts (size >= min_stratum_size, not left out)."""
        s = self.sizes
        return int(np.sum((s > 0) & (s >= self.min_stratum_size) & (self.cell_group >= 0)))

    @property
    def exact_available(self) -> bool:
        """An exact conditional p-value is defined for this design: always since M9c (any
        number of groups, with or without strata). Per hit it may still be capped
        (``exact_capped``, see :data:`EXACT_MAX_POINTS`)."""
        return True

    @property
    def exact_kind(self) -> str:
        """Which exact conditional test applies (docs/STATISTICS.md, "Group contrast")."""
        if self.n_groups == 2 and not self.stratified:
            return "two-group conditional (Zelen-type)"
        if self.n_groups == 2:
            return "two-group conditional within strata (group totals over strata)"
        return (f"{self.n_groups}-group conditional (group totals"
                + (" over strata)" if self.stratified else ")"))

    def build(self, bits, n_threads: int | None = None):
        super().build(bits, n_threads=n_threads)
        self.native.set_contrast_groups(
            np.ascontiguousarray(self.cell_group, dtype=np.int32).tolist(), self.n_groups)
        return self.native

    def annotate(self, columns, *, exact: bool = True, n_threads: int | None = None,
                 presence_strata=None, c: int = 1, max_points: int | None = None,
                 exact_method: str = "auto", switch_work: float | None = None) -> dict:
        """Per-candidate contrast statistics (``_core.annotate_contrast``). ``max_points``:
        work cap of the exact p per candidate (default :data:`EXACT_MAX_POINTS`).
        ``exact_method`` ("auto", "enumeration", "tilted") and ``switch_work`` (default: the
        cap) choose the two-group computation (M15); the result's ``exact_method`` array
        records the one used per candidate (:data:`EXACT_METHODS`)."""
        if self.native is None:
            raise RuntimeError("ContrastStrata.build(bits) has not been called")
        cols = np.ascontiguousarray(np.asarray(columns, dtype=np.int64))
        mp = EXACT_MAX_POINTS if max_points is None else int(max_points)
        if mp < 1:
            raise ValueError("max_points must be >= 1")
        sw = -1.0 if switch_work is None else float(switch_work)
        return core().annotate_contrast(self.native, cols, bool(exact) and self.exact_available,
                                        0 if n_threads is None else int(n_threads),
                                        presence_strata, int(c), mp, str(exact_method), sw)

    def describe(self) -> dict:
        S = 1 if self.strata_names is None else int(self.strata_names.shape[0])
        sizes = self.sizes.reshape(self.n_groups, S)
        d = dict(groups=[_jsonable(x) for x in self.group_names.tolist()],
                 reference=_jsonable(self.reference),
                 group_sizes=[int(x) for x in self.group_sizes],
                 min_group_size=int(self.min_group_size),
                 min_stratum_size=int(self.min_stratum_size),
                 n_cells_counted=self.n_counted,
                 exact_p=self.exact_kind,
                 exact_max_points=int(EXACT_MAX_POINTS),
                 exact_computation=("enumeration below the work cap, tilted windows with a "
                                    "certified bound above it (M15)" if self.n_groups == 2 else
                                    "enumeration (capped beyond exact_max_points)"))
        if self.stratified:
            used = np.asarray(self.stratum_used, dtype=bool)
            d.update(strata=[_jsonable(x) for x in self.strata_names.tolist()],
                     n_strata=S, n_strata_used=int(used.sum()),
                     strata_skipped=[_jsonable(x) for x in self.strata_names[~used].tolist()],
                     n_samples_skipped=int(sizes[:, ~used].sum()),
                     cell_sizes=sizes.tolist())
        if self.warnings:
            d["warnings"] = list(self.warnings)
        return d


def _encode_groups(labels, M: int, reference):
    codes, names = encode_labels(labels, M)
    if names.shape[0] < 2:
        raise ValueError(f"contrast needs at least two groups; the labels have "
                         f"{names.shape[0]} distinct value(s)")
    if reference is not None:
        ref = np.asarray([reference]).astype(names.dtype) if names.dtype.kind in "US" \
            else np.asarray([reference])
        hit = np.flatnonzero(names == ref[0])
        if hit.size == 0:
            raise ValueError(f"reference {reference!r} is not one of the group labels "
                             f"{[_jsonable(x) for x in names.tolist()]}")
        r = int(hit[0])
        order = np.concatenate([[r], [i for i in range(names.shape[0]) if i != r]]).astype(np.int64)
    else:
        order = np.arange(names.shape[0], dtype=np.int64)
    remap = np.empty_like(order)
    remap[order] = np.arange(order.shape[0])
    return remap[codes].astype(np.int64), names[order]


def build_contrast(labels, bits=None, *, M: int | None = None, strata=None,
                   min_group_size: int | None = None,
                   min_stratum_size: int | None = None, reference=None,
                   n_threads: int | None = None, stacklevel: int = 3) -> ContrastStrata:
    """Build the :class:`ContrastStrata` of ``labels`` (one group label per sample, original
    order; any integer / string / boolean array) and optional sample ``strata``.

    * Groups are ordered reference first (``reference=``, default the first label in sorted
      order), then the others in sorted order; for two groups theta_diff and z_contrast are
      ``theta_other - theta_reference``.
    * A group with fewer than ``min_group_size`` samples (default 20) raises ValueError; groups
      are never merged.
    * With ``strata``, a stratum takes part only if every group has at least
      ``min_stratum_size`` (default 20) samples in it; the others are left out (a warning
      names them) and a group left with no stratum raises ValueError.
    """
    if bits is not None and M is None:
        M = int(bits.M)
    if M is None:
        raise ValueError("pass bits or M")
    if isinstance(labels, SampleStrata):
        raise TypeError("contrast= takes group labels, not a SampleStrata")
    mg = DEFAULT_MIN_GROUP_SIZE if min_group_size is None else int(min_group_size)
    if mg < 1:
        raise ValueError("min_group_size must be >= 1")
    gcode, gnames = _encode_groups(_labels_of(labels), M, reference)
    G = int(gnames.shape[0])
    gsize = np.bincount(gcode, minlength=G).astype(np.int64)
    small = np.flatnonzero(gsize < mg)
    if small.size:
        desc = ", ".join(f"{_jsonable(gnames[i])!r} ({int(gsize[i])})" for i in small)
        raise ValueError(f"contrast groups below min_group_size={mg}: {desc}; groups are not "
                         "merged (pool or drop them explicitly, or lower min_group_size)")
    warns: list[str] = []
    if strata is None:
        if min_stratum_size is not None:
            raise ValueError("min_stratum_size applies to strata=; without strata use "
                             "min_group_size")
        S = 1
        snames = None
        scode = np.zeros(M, np.int64)
        mss = mg                       # each group is one cell
        used = None
    else:
        mss = DEFAULT_MIN_STRATUM_SIZE if min_stratum_size is None else int(min_stratum_size)
        if mss < 0:
            raise ValueError("min_stratum_size must be >= 0")
        sc, snames = encode_labels(_labels_of(strata), M)
        scode = sc.astype(np.int64)
        S = int(snames.shape[0])
    if G * S > MAX_STRATA:
        raise ValueError(f"{G} groups x {S} strata = {G * S} cells; at most {MAX_STRATA} are "
                         "supported")
    cell = gcode * S + scode
    csize = np.bincount(cell, minlength=G * S).reshape(G, S)
    if strata is not None:
        used = np.all(csize >= max(1, mss), axis=0)
        if not used.any():
            raise ValueError(f"no stratum contains every group with >= {mss} samples: the "
                             "contrast cannot be formed within strata")
        if not used.all():
            skipped = [_jsonable(x) for x in snames[~used].tolist()]
            nsk = int(csize[:, ~used].sum())
            warns.append(f"{int((~used).sum())} of {S} strata lack a group (fewer than "
                         f"min_stratum_size={mss} samples of some group) and are left out of "
                         f"the contrast ({nsk} samples): {skipped[:10]}"
                         + (" ..." if len(skipped) > 10 else ""))
        cell_group = np.array([g if used[h] else -1 for g in range(G) for h in range(S)],
                              dtype=np.int64)
    else:
        cell_group = np.arange(G, dtype=np.int64)
    out = ContrastStrata(codes=np.ascontiguousarray(cell, dtype=np.int32),
                         names=np.arange(G * S), min_stratum_size=mss,
                         group_names=gnames, reference=_jsonable(gnames[0]),
                         strata_names=snames, cell_group=cell_group, group_sizes=gsize,
                         min_group_size=mg, stratum_used=used, warnings=warns)
    if warns:
        from .scan import _warn_user
        for w in warns:
            _warn_user("contrast: " + w, UserWarning, stacklevel)
    if bits is not None:
        out.build(bits, n_threads=n_threads)
    return out
