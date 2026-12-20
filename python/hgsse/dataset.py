"""Ingestion: alphabets, missing-data policy, alphabet reduction, filtering, bit packing.

Implements spec §3.1 (loci, channels, columns) and §3.3 (``Dataset.from_numpy``).

Pipeline
--------
1. ``seq`` (M, N) -> integer symbol codes in ``[0, S)``, ``-1`` = missing (any value or
   character outside the alphabet, including ``-``, ``N``, ``X``).
2. Missing policy -> codes in ``[0, S')`` with ``S' = S + 1`` under ``missing="symbol"``
   (code ``S`` is the missing symbol) and ``S' = S`` otherwise.
3. Reduction -> a per-locus 0/1 *channel map* of shape ``(c, S')``: channel ``ch`` of
   locus ``l`` is 1 for a sample iff ``map[l, ch, code] == 1``. Every reduction (including
   the locus-dependent ``major_minor``) is expressed this way, so channel counts follow
   directly from per-site symbol counts and the dense 0/1 matrix is only built for loci
   that survive filtering.
4. Frequency filter: channel valid iff ``min_maf <= freq <= 1 - min_maf`` where
   ``freq = ones / M`` (a 1e-12 tolerance absorbs float rounding at the boundaries).
5. Compaction: ``compact=True`` drops loci with no valid channel; ``compact=False`` keeps all.
6. Packing into a ``_core.BitMatrix`` with column ``= locus * c + channel``.

``missing="complete_case"`` (M7.3, spec §16.5) keeps missing entries missing instead of
imputing them: value bits are 0 where a sample is missing and a second ``BitMatrix``
(:attr:`Dataset.presence`, one column per locus, shared by its channels) records which
samples are observed. Channel frequencies (and so the MAF filter, ``col_freq``, MAF strata
and the tuner) use the samples present at each locus; the scan then counts every candidate
over the samples present at all of its loci (see :func:`hgsse.scan`).
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ._native import core

__all__ = ["Alphabet", "Dataset", "REDUCTIONS", "MISSING_POLICIES", "resolve_alphabet",
           "AlphabetReport", "AlphabetWarning", "DuplicateReport",
           "DUPLICATE_WARN_FRACTION", "DUPLICATE_STRONG_FRACTION"]

REDUCTIONS = (
    "native",
    "major_minor",
    "R/Y",
    "S/W",
    "M/K",
    "physicochemical",
    "onehot",
    "auto",
)
MISSING_POLICIES = ("error", "major", "symbol", "drop_site", "complete_case")

# Comparison slack for the MAF filter so that e.g. 1/20 passes min_maf=0.05 regardless of
# how the two doubles were rounded.
_MAF_TOL = 1e-12
# Upper bound on the size (bytes) of the dense temporary built per packing chunk.
_CHUNK_BYTES = 1 << 26

_DNA_SYMBOLS = ("A", "C", "G", "T")
_PROTEIN_SYMBOLS = tuple("ACDEFGHIKLMNPQRSTVWY")

# Nucleotide binary collapses: symbol -> class (index order A, C, G, T); label = class 1.
_NUCLEOTIDE_COLLAPSES = {
    "R/Y": ((0, 1, 0, 1), "Y"),  # R = {A, G} -> 0, Y = {C, T/U} -> 1
    "S/W": ((1, 0, 0, 1), "W"),  # S = {G, C} -> 0, W = {A, T/U} -> 1
    "M/K": ((0, 0, 1, 1), "K"),  # M = {A, C} -> 0, K = {G, T/U} -> 1
}

MISSING_LABEL = "missing"

#: Binary reductions of a multi-symbol alphabet (one channel per locus).
_BINARY_COLLAPSES = ("major_minor", "R/Y", "S/W", "M/K", "physicochemical")
#: Alphabet warning: a binary collapse with more than this share of polymorphic loci
#: carrying three or more symbols above ``min_maf``.
ALPHABET_WARN_FRACTION = 0.5


#: Duplicate-row line of the pre-flight report: warn above this share of extra copies ...
DUPLICATE_WARN_FRACTION = 0.05
#: ... and use stronger wording above this one.
DUPLICATE_STRONG_FRACTION = 0.20


class AlphabetWarning(UserWarning):
    """A binary reduction collapses a mostly multi-allelic dataset (pre-flight alphabet
    report, :meth:`Dataset.alphabet_report`). Silence with
    ``warnings.simplefilter("ignore", hgsse.dataset.AlphabetWarning)``."""


@dataclass
class AlphabetReport:
    """Pre-flight alphabet report of a :class:`Dataset` (spec §16.6), per locus:

    n_symbols : (L,) int       symbols with frequency >= ``min_freq`` among the observed
                               samples (missing entries excluded)
    third_freq : (L,) float    frequency of the third commonest symbol (0 with < 3 symbols)
    class_share : (L, c, 2)    share of class 0 / class 1 of each channel held by its
                               commonest symbol (NaN for an empty class); a binary hit is
                               about a mixture when the share is well below 1
    multi_allelic : (L,) bool  ``n_symbols >= 3``

    Summary fields: ``n_polymorphic`` (loci with >= 2 symbols above ``min_freq``),
    ``frac_multi_allelic`` (of the polymorphic loci), ``median_third_freq``,
    ``median_class1_share`` (channel 0's class 1), ``binary_reduction`` (a one-channel
    collapse of an alphabet with more than two symbols) and ``warn`` (binary reduction and
    ``frac_multi_allelic > 0.5``: most loci are multi-allelic, so binary hits can be
    collapse artefacts; check them with :func:`hgsse.hits.verify`). ``onehot`` does not
    avoid this: a one-hot channel is "letter a versus the rest", itself a merge at a site
    with three or more letters, so k >= 3 one-hot hits on such data need the same check
    (docs/STATISTICS.md "One-hot channels are merges too").
    """

    n_symbols: np.ndarray
    third_freq: np.ndarray
    class_share: np.ndarray
    multi_allelic: np.ndarray
    min_freq: float
    reduction: str
    alphabet: str
    binary_reduction: bool
    n_polymorphic: int
    frac_multi_allelic: float
    median_third_freq: float
    median_class1_share: float
    warn: bool

    @property
    def message(self) -> str:
        return (f"{100 * self.frac_multi_allelic:.0f} % of {self.n_polymorphic} polymorphic "
                f"loci carry 3+ symbols above {self.min_freq:g} but reduction="
                f"{self.reduction!r} collapses each locus to two classes (median third-symbol "
                f"frequency {self.median_third_freq:.3f}, commonest symbol holds a median "
                f"{100 * self.median_class1_share:.0f} % of class 1): binary hits may be "
                "collapse artefacts; check them with hgsse.hits.verify(hits, seq, ds) "
                "(one-hot channels are merges too at multi-letter sites)")

    def to_dict(self) -> dict:
        def fl(x):
            x = float(x)
            return x if np.isfinite(x) else None
        return dict(min_freq=float(self.min_freq), reduction=self.reduction,
                    alphabet=self.alphabet, binary_reduction=bool(self.binary_reduction),
                    n_loci=int(self.n_symbols.size), n_polymorphic=int(self.n_polymorphic),
                    frac_multi_allelic=fl(self.frac_multi_allelic),
                    median_third_freq=fl(self.median_third_freq),
                    median_class1_share=fl(self.median_class1_share),
                    n_symbols_counts={int(v): int(n) for v, n in
                                      zip(*np.unique(self.n_symbols, return_counts=True))},
                    warn=bool(self.warn), message=self.message if self.warn else None)

    def summary(self) -> str:
        d = self.to_dict()
        lines = [f"alphabet report ({self.alphabet}, reduction={self.reduction!r}, "
                 f"min_freq={self.min_freq:g}): {d['n_loci']} loci, {self.n_polymorphic} "
                 f"polymorphic, {100 * self.frac_multi_allelic:.1f} % multi-allelic",
                 f"  symbols above min_freq per locus: {d['n_symbols_counts']}",
                 f"  median third-symbol frequency {self.median_third_freq:.3f}; commonest "
                 f"symbol's median share of class 1: {self.median_class1_share:.3f}"]
        if self.warn:
            lines.append("  WARNING: " + self.message)
        return "\n".join(lines)


@dataclass
class DuplicateReport:
    """Duplicate-row line of the pre-flight report (:meth:`Dataset.duplicate_report`,
    spec §16.17 M7.4b): samples whose packed rows are identical on every column of the
    dataset (and, for complete-case data, with the same missing entries).

    n_samples, n_unique : rows and distinct rows
    duplicate_fraction : ``1 - n_unique / n_samples`` (the share of extra copies, as
        :attr:`hgsse.samples.Duplicates.duplicate_fraction`)
    max_copies : copies of the most repeated row; n_rows_with_copies : distinct rows
        present more than once
    level : ``"ok"``, ``"warn"`` (above :data:`DUPLICATE_WARN_FRACTION`, 5 %) or
        ``"strong"`` (above :data:`DUPLICATE_STRONG_FRACTION`, 20 %)

    Rows are compared through two independent 64-bit hashes of the packed words (exact up
    to a 2^-128 collision chance). Loci removed by ``compact=True`` (no valid column) are
    not compared, so rows differing only there count as duplicates: they are duplicates
    for every test the scan can run.
    """

    n_samples: int
    n_unique: int
    duplicate_fraction: float
    max_copies: int
    n_rows_with_copies: int
    n_columns: int
    level: str
    seconds: float = 0.0

    @property
    def warn(self) -> bool:
        return self.level != "ok"

    @property
    def message(self) -> str:
        base = (f"{100 * self.duplicate_fraction:.1f} % of the {self.n_samples} samples are "
                f"extra copies of another row ({self.n_unique} distinct rows; the most "
                f"repeated row occurs {self.max_copies} times)")
        if self.level == "strong":
            return (base + ": duplicate rows (PCR jackpots, repeated reads) inflate every "
                    "order of the k-way test and dominate the hit list (SELEX raw reads: up "
                    "to 16,611 three-way Bonferroni hits that mostly vanished after "
                    "de-duplication). Collapse them before scanning: "
                    "hgsse.samples.collapse_duplicates(seq).unique")
        if self.level == "warn":
            return (base + ": duplicates inflate the k-way tests; consider scanning the "
                    "distinct rows (hgsse.samples.collapse_duplicates)")
        return base

    def to_dict(self) -> dict:
        return dict(n_samples=int(self.n_samples), n_unique=int(self.n_unique),
                    duplicate_fraction=float(self.duplicate_fraction),
                    max_copies=int(self.max_copies),
                    n_rows_with_copies=int(self.n_rows_with_copies),
                    n_columns=int(self.n_columns), level=self.level, warn=self.warn,
                    message=self.message if self.warn else None,
                    seconds=float(self.seconds))

    def summary(self) -> str:
        line = (f"duplicate rows: {100 * self.duplicate_fraction:.1f} % "
                f"({self.n_samples - self.n_unique} of {self.n_samples} samples are extra "
                f"copies; {self.n_rows_with_copies} rows repeated, max {self.max_copies})")
        if self.level == "strong":
            return line + "\n  STRONG WARNING: " + self.message
        if self.level == "warn":
            return line + "\n  WARNING: " + self.message
        return line


def _splitmix64(z: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def packed_row_hashes(bits, presence=None, *, chunk_bytes: int = 1 << 25) -> np.ndarray:
    """(M, 2) uint64: two independent hashes of every sample's row of a packed
    ``_core.BitMatrix`` (and of its presence matrix, if given). One pass over the matrix
    in column chunks of at most ``chunk_bytes`` unpacked bytes: O(M * n_cols)."""
    M = int(bits.M)
    h = np.empty((M, 2), dtype=np.uint64)
    h[:, 0] = np.uint64(0x243F6A8885A308D3)
    h[:, 1] = np.uint64(0x13198A2E03707344)
    step = max(64, (int(chunk_bytes) // max(M, 1)) // 64 * 64)
    for src in (bits, presence):
        if src is None:
            continue
        words = np.asarray(src.words)                                # (n_cols, W64)
        n = words.shape[0]
        for a in range(0, n, step):
            w = np.ascontiguousarray(words[a:a + step])
            b = np.unpackbits(w.view(np.uint8), axis=1, bitorder="little")[:, :M]
            rows = np.packbits(b.T, axis=1, bitorder="little")       # (M, ceil(nc / 8))
            pad = (-rows.shape[1]) % 8
            if pad:
                rows = np.concatenate([rows, np.zeros((M, pad), np.uint8)], axis=1)
            v = np.ascontiguousarray(rows).view(np.uint64)           # (M, nw)
            for j in range(v.shape[1]):
                x = v[:, j]
                h[:, 0] = _splitmix64(h[:, 0] ^ x)
                h[:, 1] = _splitmix64((h[:, 1] + x) ^ np.uint64(0xA4093822299F31D0))
        # separate the two matrices
        h[:, 0] = _splitmix64(h[:, 0] ^ np.uint64(n))
    return h


# ---------------------------------------------------------------------------
# Alphabets
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Alphabet:
    """An ordered symbol set. Integer input codes index into ``symbols``.

    ``case_insensitive`` and ``aliases`` only affect character input. Built-ins:
    ``binary`` ("0", "1"), ``DNA`` (A C G T, U aliases T), ``protein`` (20 amino acids).
    """

    name: str
    symbols: tuple[str, ...]
    case_insensitive: bool = False
    aliases: Mapping[str, str] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.symbols)

    def char_lut(self) -> np.ndarray:
        """256-entry byte -> code table, -1 for characters outside the alphabet."""
        lut = np.full(256, -1, dtype=np.int16)
        entries = [(s, i) for i, s in enumerate(self.symbols)]
        entries += [(a, self.symbols.index(t)) for a, t in self.aliases.items()]
        for sym, code in entries:
            if len(sym) != 1 or ord(sym) > 127:
                raise ValueError(
                    f"alphabet {self.name!r}: character input needs single ASCII-character "
                    f"symbols, got {sym!r}"
                )
            variants = {sym, sym.upper(), sym.lower()} if self.case_insensitive else {sym}
            for v in variants:
                lut[ord(v)] = code
        return lut


BINARY = Alphabet("binary", ("0", "1"))
DNA = Alphabet("DNA", _DNA_SYMBOLS, case_insensitive=True, aliases={"U": "T"})
PROTEIN = Alphabet("protein", _PROTEIN_SYMBOLS, case_insensitive=True)
_BUILTIN_ALPHABETS = {"binary": BINARY, "dna": DNA, "protein": PROTEIN}


def resolve_alphabet(alphabet: str | Sequence[str] | Alphabet) -> Alphabet:
    """Accept a built-in name (case-insensitive), an explicit symbol list, or an Alphabet."""
    if isinstance(alphabet, Alphabet):
        return alphabet
    if isinstance(alphabet, str):
        try:
            return _BUILTIN_ALPHABETS[alphabet.lower()]
        except KeyError:
            raise ValueError(
                f"unknown alphabet {alphabet!r}; use 'binary', 'DNA', 'protein' or an "
                "explicit list of symbols"
            ) from None
    symbols = tuple(str(s) for s in alphabet)
    if len(symbols) < 2:
        raise ValueError("an explicit alphabet needs at least 2 symbols")
    if len(set(symbols)) != len(symbols):
        raise ValueError(f"duplicate symbols in alphabet {symbols!r}")
    return Alphabet("custom", symbols)


# ---------------------------------------------------------------------------
# Input decoding
# ---------------------------------------------------------------------------
def _encode_codes(seq, alpha: Alphabet) -> np.ndarray:
    """Map ``seq`` to an int16 (M, N) array of codes in [0, S), -1 for missing."""
    # A list/1-D array of equal-length strings is accepted as M sequences.
    if isinstance(seq, (list, tuple)) and seq and all(isinstance(s, (str, bytes)) for s in seq):
        seq = _rows_to_chars(seq)
    arr = np.asarray(seq)
    if arr.dtype.kind in "SU" and arr.ndim == 1:
        arr = _rows_to_chars(arr.tolist())

    if arr.ndim != 2:
        raise ValueError(f"seq must be 2-D (M, N), got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"seq must have at least one sample and one site, got {arr.shape}")

    kind = arr.dtype.kind
    if kind in "SU":
        if kind == "U":
            if arr.dtype.itemsize != 4:
                raise ValueError("character input must hold one character per element")
            cp = arr.view(np.uint32)  # UCS-4 code points
            if (cp > 127).any():
                raise ValueError("character input must be ASCII")
            raw = cp.astype(np.uint8)
        else:
            if arr.dtype.itemsize != 1:
                raise ValueError("character input must hold one character per element")
            raw = arr.view(np.uint8)
        return alpha.char_lut()[raw]
    if kind == "b":
        arr = arr.astype(np.uint8)
        kind = "u"
    if kind in "iu":
        bad = (arr < 0) | (arr >= alpha.size)
        codes = np.where(bad, 0, arr).astype(np.int16)  # in-range values fit in int16
        codes[bad] = -1
        return codes
    raise TypeError(
        f"seq must contain integer codes or characters, got dtype {arr.dtype}"
    )


def _rows_to_chars(rows: Sequence[str | bytes]) -> np.ndarray:
    encoded = [r.encode("ascii") if isinstance(r, str) else bytes(r) for r in rows]
    lengths = {len(r) for r in encoded}
    if len(lengths) != 1:
        raise ValueError(f"sequences have different lengths: {sorted(lengths)}")
    if lengths == {0}:
        raise ValueError("sequences are empty")
    return np.frombuffer(b"".join(encoded), dtype=np.uint8).reshape(len(encoded), -1).view("S1")


def _symbol_counts(codes: np.ndarray, n_symbols: int) -> np.ndarray:
    """(N, n_symbols) int64 per-site counts of codes in [0, n_symbols); ignores -1."""
    M, N = codes.shape
    width = n_symbols + 1  # slot 0 collects code -1
    flat = (codes.astype(np.int64) + 1) + width * np.arange(N, dtype=np.int64)[None, :]
    counts = np.bincount(flat.ravel(), minlength=N * width).reshape(N, width)
    return counts[:, 1:]


def _major(counts: np.ndarray) -> np.ndarray:
    """Most frequent symbol per site; ties go to the lowest code."""
    return np.argmax(counts, axis=1).astype(np.int64)


# ---------------------------------------------------------------------------
# reduction="auto" hook
# ---------------------------------------------------------------------------
def _resolve_auto_reduction(
    *, alphabet: Alphabet, counts: np.ndarray, n_missing: np.ndarray, M: int, k: int | None
) -> str:
    """Pick a concrete reduction for ``reduction="auto"``.

    Delegates to ``hgsse.tuner.choose_reduction`` (same keyword signature, returns a
    reduction name) when that module exists. Otherwise falls back to the stub below.
    """
    if importlib.util.find_spec("hgsse.tuner") is not None:
        from . import tuner  # noqa: PLC0415  (optional, provided by a later milestone)

        chooser = getattr(tuner, "choose_reduction", None)
        if chooser is not None:
            return chooser(alphabet=alphabet, counts=counts, n_missing=n_missing, M=M, k=k)
    return _auto_reduction_stub(alphabet=alphabet, counts=counts, n_missing=n_missing, M=M, k=k)


def _auto_reduction_stub(
    *, alphabet: Alphabet, counts: np.ndarray, n_missing: np.ndarray, M: int, k: int | None
) -> str:
    """STUB for spec §7's alphabet rule, to be superseded by ``tuner.choose_reduction``.

    Ignores ``k`` and the expected-minimum-cell power test. Rule: 2-symbol alphabets ->
    ``native``; otherwise ``major_minor`` if most sites are effectively biallelic (second
    allele >= 90% of non-major observations), else ``onehot``.
    """
    del n_missing, M, k
    if alphabet.size == 2:
        return "native"
    srt = np.sort(counts, axis=1)[:, ::-1]
    non_major = srt[:, 1:].sum(axis=1)
    poly = non_major > 0
    if not poly.any():
        return "major_minor"
    share = srt[poly, 1] / non_major[poly]
    return "major_minor" if np.mean(share >= 0.9) > 0.5 else "onehot"


# ---------------------------------------------------------------------------
# Channel maps (one per reduction)
# ---------------------------------------------------------------------------
def _physicochemical_classes(classes, alpha: Alphabet) -> np.ndarray:
    """``classes`` -> length-S 0/1 vector. Accepts {symbol: 0|1} covering the alphabet,
    or an iterable of the symbols forming class 1."""
    if classes is None:
        raise ValueError("reduction='physicochemical' requires classes=")
    index = {s: i for i, s in enumerate(alpha.symbols)}
    if alpha.case_insensitive:
        index.update({s.lower(): i for s, i in list(index.items())})
    vec = np.zeros(alpha.size, dtype=np.uint8)
    if isinstance(classes, Mapping):
        seen = set()
        for sym, cls in classes.items():
            if sym not in index:
                raise ValueError(f"classes: symbol {sym!r} is not in the alphabet")
            if cls not in (0, 1):
                raise ValueError(f"classes: class for {sym!r} must be 0 or 1, got {cls!r}")
            vec[index[sym]] = cls
            seen.add(index[sym])
        if len(seen) != alpha.size:
            missing = [alpha.symbols[i] for i in range(alpha.size) if i not in seen]
            raise ValueError(f"classes: no class given for symbols {missing}")
    elif isinstance(classes, Iterable):
        for sym in classes:
            if sym not in index:
                raise ValueError(f"classes: symbol {sym!r} is not in the alphabet")
            vec[index[sym]] = 1
    else:
        raise TypeError("classes must be a {symbol: 0|1} mapping or an iterable of symbols")
    return vec


def _channel_map(
    reduction: str,
    alpha: Alphabet,
    major: np.ndarray,
    missing_symbol: bool,
    classes,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return (map, channel_labels). ``map`` is uint8 of shape (1 or N, c, S')."""
    S = alpha.size
    Sx = S + 1 if missing_symbol else S

    def uniform(cls_vec: np.ndarray) -> np.ndarray:
        return np.asarray(cls_vec, dtype=np.uint8).reshape(1, 1, Sx)

    if reduction == "native":
        if S != 2:
            raise ValueError(
                f"reduction='native' needs a binary (2-symbol) alphabet, got {alpha.name!r} "
                f"with {S} symbols"
            )
        return uniform([0, 1]), (alpha.symbols[1],)

    if reduction == "major_minor":
        # Class 0 = the site's major symbol, class 1 = everything else (incl. missing).
        cmap = (np.arange(Sx)[None, :] != major[:, None]).astype(np.uint8)
        return cmap[:, None, :], ("minor",)

    if reduction in _NUCLEOTIDE_COLLAPSES:
        if alpha.symbols != _DNA_SYMBOLS:
            raise ValueError(f"reduction={reduction!r} needs alphabet='DNA'")
        vec, label = _NUCLEOTIDE_COLLAPSES[reduction]
        return uniform(vec), (label,)

    if reduction == "physicochemical":
        return uniform(_physicochemical_classes(classes, alpha)), ("class1",)

    if reduction == "onehot":
        labels = alpha.symbols + ((MISSING_LABEL,) if missing_symbol else ())
        return np.eye(Sx, dtype=np.uint8)[None, :, :], labels

    raise AssertionError(reduction)


def _dedup_complements(valid: np.ndarray, ones: np.ndarray, n_present: np.ndarray,
                       cmap: np.ndarray, N: int) -> int:
    """Exact-complement channel de-duplication (spec §16.6), in place on ``valid`` (N, c).

    Channels a < b of a locus are exact complements when their symbol sets are disjoint
    (``cmap``, (1 or N, c, S')) and ``ones[:, a] + ones[:, b] == n_present`` (they then
    partition the samples present at the locus). Of such a valid pair the channel with
    the higher frequency is invalidated (on a tie: b). Returns the number invalidated."""
    c = valid.shape[1]
    cm = np.broadcast_to(cmap.astype(bool), (N,) + cmap.shape[1:])
    n_drop = 0
    for a in range(c):
        for b in range(a + 1, c):
            disjoint = ~np.any(cm[:, a, :] & cm[:, b, :], axis=1)
            pair = (valid[:, a] & valid[:, b] & disjoint
                    & (ones[:, a] + ones[:, b] == n_present))
            if not pair.any():
                continue
            drop_b = ones[:, b] >= ones[:, a]
            valid[pair & drop_b, b] = False
            valid[pair & ~drop_b, a] = False
            n_drop += int(pair.sum())
    return n_drop


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class Dataset:
    """A filtered, reduced and bit-packed sample-by-locus matrix (spec §3).

    Attributes
    ----------
    M : int                 number of samples
    L : int                 number of loci (after compaction, if enabled)
    c : int                 channels per locus (1 for binary collapses, |Σ| (+1) for onehot)
    n_cols : int            ``L * c``; column index = ``locus * c + channel``
    orig_pos : int64 (L,)   original site index (input column) of each locus
    col_valid : uint8 (n_cols,)   1 iff the channel passes the frequency filter
    col_freq : float64 (n_cols,)  fraction of samples with bit 1
    channel_labels : tuple[str, ...] (c,)  what bit 1 means for each channel
    major : int64 (L,)      major symbol code per locus (after missing handling)
    missing_frac : float64 (L,)  fraction of missing input entries per locus
    presence : hgsse._core.BitMatrix | None  (``missing="complete_case"`` only) one column
                            per locus, bit 1 = sample observed; value bits are 0 where it is 0
    n_present : int64 (L,)  samples observed per locus (M for every other policy); the
                            denominator of ``col_freq``
    symbol_counts : int64 (L, |Σ|)  per-locus counts of each real symbol over the observed
                            samples (before any imputation; missing entries excluded)
    channel_map : uint8 (1 or L, c, S')  the reduction as a 0/1 map: channel ``ch`` of locus
                            ``l`` is 1 for a sample with code ``s`` iff
                            ``channel_map[l or 0, ch, s]``; codes ``0..|Σ|-1`` are the
                            symbols, code ``|Σ|`` (if present) is missing under
                            ``missing="symbol"`` / ``"complete_case"``
    n_complement_dropped : int  channels invalidated as exact complements of another valid
                            channel of their locus (``dedup_complements``)
    alphabet, reduction, missing, min_maf, compact : the (resolved) ingestion settings
    bits : hgsse._core.BitMatrix  packed (n_cols, W64) words, shared zero-copy with _core
    """

    def __init__(
        self,
        *,
        bits,
        c: int,
        orig_pos: np.ndarray,
        col_valid: np.ndarray,
        col_freq: np.ndarray,
        channel_labels: tuple[str, ...],
        major: np.ndarray,
        missing_frac: np.ndarray,
        alphabet: Alphabet,
        reduction: str,
        missing: str,
        min_maf: float,
        compact: bool,
        n_sites_input: int,
        presence=None,
        n_present: np.ndarray | None = None,
        max_missing: float | None = None,
        symbol_counts: np.ndarray | None = None,
        channel_map: np.ndarray | None = None,
        n_complement_dropped: int = 0,
    ) -> None:
        self.bits = bits
        self.M = int(bits.M)
        self.c = int(c)
        self.n_cols = int(bits.n_cols)
        self.L = self.n_cols // self.c
        self.orig_pos = orig_pos
        self.col_valid = col_valid
        self.col_freq = col_freq
        self.channel_labels = channel_labels
        self.major = major
        self.missing_frac = missing_frac
        self.alphabet = alphabet
        self.reduction = reduction
        self.missing = missing
        self.min_maf = min_maf
        self.compact = compact
        self.n_sites_input = n_sites_input
        self.presence = presence
        self.max_missing = max_missing
        if n_present is None:
            n_present = np.full(self.L, self.M, dtype=np.int64)
        self.n_present = np.asarray(n_present, dtype=np.int64)
        self.symbol_counts = symbol_counts
        self.channel_map = channel_map
        self.n_complement_dropped = int(n_complement_dropped)
        for a in (orig_pos, col_valid, col_freq, major, missing_frac, self.n_present,
                  symbol_counts, channel_map):
            if a is not None:
                a.setflags(write=False)

    # -- construction -------------------------------------------------------
    @classmethod
    def from_numpy(
        cls,
        seq,
        alphabet: str | Sequence[str] | Alphabet = "binary",
        reduction: str = "native",
        min_maf: float = 0.05,
        missing: str = "error",
        compact: bool = True,
        *,
        classes=None,
        max_missing: float | None = None,
        auto_k: int | None = None,
        dedup_complements: bool = True,
    ) -> "Dataset":
        """Build a Dataset from a (M, N) array (spec §3.3).

        Parameters
        ----------
        seq : array-like (M, N)
            Integer codes (indices into the alphabet's symbols; anything outside
            ``[0, |Σ|)`` is missing), or single characters (``S1``/``U1``), or a list of M
            equal-length strings. Characters outside the alphabet are missing.
        alphabet : "binary" | "DNA" | "protein" | list of symbols | Alphabet
        reduction : one of ``REDUCTIONS``
        min_maf : channel valid iff ``min_maf <= freq <= 1 - min_maf``
        missing : "error" | "major" | "symbol" | "drop_site" | "complete_case"
            ``"complete_case"`` (M7.3): no imputation; value bits are 0 where missing and
            :attr:`presence` records the observed samples per locus. Frequencies, the MAF
            filter and ``col_freq`` use the samples present at each locus; scans count each
            candidate over the samples present at all of its loci (CPU, metric g2; see
            docs/STATISTICS.md for when this is valid). ``onehot`` has no gap channel in
            this mode (indel co-occurrence is out of scope; use ``missing="symbol"``).
        compact : drop loci with no valid channel and renumber (default) or keep all
        classes : for ``physicochemical``: {symbol: 0|1} for every symbol, or the set of
            symbols forming class 1
        max_missing : for ``missing="drop_site"``: loci with missing fraction above this
            are dropped (all their channels invalid); the rest are imputed to the major
            (default 0.1). For ``missing="complete_case"``: optional, same rule (loci with
            missing fraction above it are dropped, nothing is imputed); default None keeps
            every locus. Ignored by the other policies.
        auto_k : interaction order passed to the ``reduction="auto"`` rule
        dedup_complements : exact-complement channel de-duplication (default on): when two
            valid channels of a locus have disjoint symbol sets and counts summing to the
            samples present at the locus (they are bitwise complements, e.g. both one-hot
            channels of a biallelic site), the one with the higher frequency (on a tie the
            later channel) is made invalid. Its tests are the mirror of the other's (same
            g2, opposite delta), so this removes duplicate tests and mirror hits; it only
            changes ``col_valid``, so ``n_evaluated + n_skipped_invalid == topo.count``
            still holds. Generic over reductions (only multi-channel ones can trigger it).
            ``n_complement_dropped`` counts the invalidated channels.

        A binary reduction of a mostly multi-allelic dataset issues an
        :class:`AlphabetWarning` (pre-flight report, :meth:`alphabet_report`).
        """
        alpha = resolve_alphabet(alphabet)
        if reduction not in REDUCTIONS:
            raise ValueError(f"unknown reduction {reduction!r}; expected one of {REDUCTIONS}")
        if missing not in MISSING_POLICIES:
            raise ValueError(f"unknown missing policy {missing!r}; expected one of {MISSING_POLICIES}")
        if not (0.0 <= float(min_maf) <= 0.5):
            raise ValueError(f"min_maf must be in [0, 0.5], got {min_maf}")
        if max_missing is not None and not (0.0 <= float(max_missing) <= 1.0):
            raise ValueError(f"max_missing must be in [0, 1], got {max_missing}")
        if classes is not None and reduction not in ("physicochemical", "auto"):
            raise ValueError("classes= is only used with reduction='physicochemical'")

        codes = _encode_codes(seq, alpha)
        M, N = codes.shape
        S = alpha.size
        miss = codes < 0
        n_missing = miss.sum(axis=0)
        counts = _symbol_counts(codes, S)  # real symbols only, before imputation
        counts_real = counts

        if reduction == "auto":
            reduction = _resolve_auto_reduction(
                alphabet=alpha, counts=counts, n_missing=n_missing, M=M, k=auto_k
            )
            if reduction not in REDUCTIONS or reduction == "auto":
                raise RuntimeError(f"auto reduction hook returned invalid {reduction!r}")

        # -- missing policy --------------------------------------------------
        major = _major(counts)
        dropped = np.zeros(N, dtype=bool)
        missing_symbol = False
        complete_case = missing == "complete_case"
        if missing == "error":
            if n_missing.any():
                site = int(np.flatnonzero(n_missing)[0])
                sample = int(np.flatnonzero(miss[:, site])[0])
                raise ValueError(
                    f"{int(n_missing.sum())} missing/out-of-alphabet entries (first at sample "
                    f"{sample}, site {site}); choose missing='major', 'symbol' or 'drop_site'"
                )
        elif missing == "symbol":
            if reduction not in ("major_minor", "onehot"):
                raise ValueError(
                    f"missing='symbol' is only defined for reduction='major_minor' (missing "
                    f"joins class 1) and 'onehot' (extra channel), not {reduction!r}"
                )
            missing_symbol = True
            codes = np.where(miss, np.int16(S), codes)
        elif complete_case:
            # No imputation: missing entries get the extra code S, which every channel map
            # sends to 0 (a zero column appended below); presence is packed separately.
            if max_missing is not None:
                dropped = n_missing > float(max_missing) * M
            codes = np.where(miss, np.int16(S), codes)
        else:  # "major" or "drop_site": impute to the site's major symbol
            if missing == "drop_site":
                mm = 0.1 if max_missing is None else float(max_missing)
                dropped = n_missing > mm * M
            if n_missing.any():
                codes = np.where(miss, major[None, :].astype(np.int16), codes)
                counts = counts.copy()
                counts[np.arange(N), major] += n_missing
        Sx = S + 1 if missing_symbol else S
        counts_x = np.concatenate([counts, n_missing[:, None]], axis=1) if missing_symbol else counts

        # -- reduction -> channel map, channel counts, validity ---------------
        cmap, labels = _channel_map(reduction, alpha, major, missing_symbol, classes)
        c = cmap.shape[1]
        ones = np.einsum("ls,lcs->lc", counts_x, np.broadcast_to(cmap, (N, c, Sx)))
        n_present_all = np.full(N, M, dtype=np.int64)
        if complete_case:
            # frequencies over the samples present at each locus (0 if none is present)
            n_present_all = (M - n_missing).astype(np.int64)
            freq_all = ones / np.maximum(n_present_all, 1)[:, None]
            cmap = np.concatenate([cmap, np.zeros(cmap.shape[:2] + (1,), np.uint8)], axis=2)
            Sx = S + 1
        else:
            freq_all = ones / M  # (N, c)
        lo = float(min_maf) - _MAF_TOL
        hi = 1.0 - float(min_maf) + _MAF_TOL
        valid_all = (freq_all >= lo) & (freq_all <= hi)
        valid_all[dropped] = False
        n_comp = 0
        if dedup_complements and c > 1:
            n_comp = _dedup_complements(valid_all, ones, n_present_all, cmap, N)

        loci = np.flatnonzero(valid_all.any(axis=1)) if compact else np.arange(N)
        L = loci.size

        # -- dense 0/1 (M, L*c), built in chunks of loci, then packed in C++ --
        dense = np.empty((M, L * c), dtype=np.uint8)
        per_chunk = max(1, _CHUNK_BYTES // max(1, M * c * max(Sx, 2)))
        uniform = cmap.shape[0] == 1
        for start in range(0, L, per_chunk):
            sel = loci[start : start + per_chunk]
            sub_codes = codes[:, sel]  # (M, n)
            if uniform:
                # cmap[0][:, code] -> (c, M, n)
                block = cmap[0][:, sub_codes].transpose(1, 2, 0)
            else:
                block = cmap[sel[None, :], :, sub_codes]  # (M, n, c)
            dense[:, start * c : (start + sel.size) * c] = block.reshape(M, sel.size * c)

        bits = core().BitMatrix(dense)
        del dense
        presence = None
        if complete_case:
            presence = core().BitMatrix(np.ascontiguousarray((~miss[:, loci]).astype(np.uint8)))

        cmap_kept = cmap if cmap.shape[0] == 1 else cmap[loci]
        ds = cls(
            bits=bits,
            c=c,
            orig_pos=loci.astype(np.int64),
            col_valid=valid_all[loci].reshape(-1).astype(np.uint8),
            col_freq=freq_all[loci].reshape(-1).astype(np.float64),
            channel_labels=tuple(labels),
            major=major[loci],
            missing_frac=(n_missing[loci] / M).astype(np.float64),
            alphabet=alpha,
            reduction=reduction,
            missing=missing,
            min_maf=float(min_maf),
            compact=bool(compact),
            n_sites_input=N,
            presence=presence,
            n_present=n_present_all[loci],
            max_missing=None if max_missing is None else float(max_missing),
            symbol_counts=np.ascontiguousarray(counts_real[loci]),
            channel_map=np.ascontiguousarray(cmap_kept),
            n_complement_dropped=n_comp,
        )
        if reduction in _BINARY_COLLAPSES and S > 2 and L:
            rep = ds.alphabet_report()
            if rep.warn:
                import warnings
                warnings.warn(rep.message, AlphabetWarning, stacklevel=2)
        return ds

    # -- helpers ------------------------------------------------------------
    def alphabet_report(self, min_freq: float | None = None) -> AlphabetReport:
        """Pre-flight alphabet report (spec §16.6): per locus the number of symbols above
        ``min_freq`` (default: the dataset's ``min_maf``, or "present" if that is 0), the
        third-symbol frequency and the share of each channel class held by its commonest
        symbol; ``warn`` when a binary reduction is used and most polymorphic loci are
        multi-allelic. See :class:`AlphabetReport`."""
        if self.symbol_counts is None or self.channel_map is None:
            raise ValueError("this Dataset carries no symbol counts / channel map")
        mf = float(self.min_maf if min_freq is None else min_freq)
        cnt = np.asarray(self.symbol_counts, dtype=np.int64)
        L, S = cnt.shape
        nobs = cnt.sum(axis=1)
        freq = cnt / np.maximum(nobs, 1)[:, None]
        above = (freq >= mf - _MAF_TOL) & (cnt > 0) if mf > 0 else cnt > 0
        nsym = above.sum(axis=1).astype(np.int64)
        srt = np.sort(freq, axis=1)[:, ::-1]
        third = srt[:, 2] if S >= 3 else np.zeros(L)
        cm = np.broadcast_to(self.channel_map[..., :S], (L, self.c, S)).astype(bool)
        share = np.full((L, self.c, 2), np.nan)
        for cls_ in (0, 1):
            member = cm if cls_ == 1 else ~cm
            cc = np.where(member, cnt[:, None, :], 0)
            tot = cc.sum(axis=2)
            with np.errstate(invalid="ignore", divide="ignore"):
                share[:, :, cls_] = np.where(tot > 0, cc.max(axis=2) / np.maximum(tot, 1),
                                             np.nan)
        multi = nsym >= 3
        poly = nsym >= 2
        npoly = int(poly.sum())
        frac = float(multi[poly].mean()) if npoly else 0.0
        binary = self.c == 1 and self.alphabet.size > 2 and self.reduction in _BINARY_COLLAPSES
        s1 = share[:, 0, 1][poly] if npoly else np.zeros(0)
        s1 = s1[np.isfinite(s1)]
        return AlphabetReport(
            n_symbols=nsym, third_freq=third, class_share=share, multi_allelic=multi,
            min_freq=mf, reduction=self.reduction, alphabet=self.alphabet.name,
            binary_reduction=bool(binary), n_polymorphic=npoly, frac_multi_allelic=frac,
            median_third_freq=float(np.median(third[poly])) if npoly else 0.0,
            median_class1_share=float(np.median(s1)) if s1.size else float("nan"),
            warn=bool(binary and frac > ALPHABET_WARN_FRACTION))

    def duplicate_report(self) -> DuplicateReport:
        """Pre-flight duplicate-row line (spec §16.17 M7.4b): the exact share of samples
        that are extra copies of another row (all columns; complete-case data: with the
        same missing entries), with a warning above 5 % naming
        :func:`hgsse.samples.collapse_duplicates` and stronger wording above 20 %. One pass
        over the packed matrix (O(M * n_cols), about a second for 10^9 bits); opt-in here
        and in :func:`hgsse.tuner.auto_tune` (``duplicates=False`` skips it). See
        :class:`DuplicateReport`. A sibling of :meth:`alphabet_report`: both are
        pre-flight checks, but the alphabet report reads symbol counts while this one
        reads the packed rows."""
        import time

        t0 = time.perf_counter()
        M = int(self.M)
        if M == 0:
            return DuplicateReport(0, 0, 0.0, 0, 0, int(self.n_cols), "ok", 0.0)
        h = packed_row_hashes(self.bits, self.presence)
        _, counts = np.unique(h, axis=0, return_counts=True)
        nu = int(counts.size)
        frac = 1.0 - nu / M
        level = ("strong" if frac > DUPLICATE_STRONG_FRACTION else
                 "warn" if frac > DUPLICATE_WARN_FRACTION else "ok")
        return DuplicateReport(n_samples=M, n_unique=nu, duplicate_fraction=float(frac),
                               max_copies=int(counts.max()),
                               n_rows_with_copies=int(np.sum(counts > 1)),
                               n_columns=int(self.n_cols), level=level,
                               seconds=time.perf_counter() - t0)

    def unpack(self) -> np.ndarray:
        """Dense (M, n_cols) uint8 0/1 copy of the packed matrix (for tests / oracles)."""
        return self.bits.unpack()

    @property
    def complete_case(self) -> bool:
        """True for ``missing="complete_case"`` datasets (they carry :attr:`presence`)."""
        return self.presence is not None

    def unpack_presence(self) -> np.ndarray:
        """Dense (M, L) uint8 presence matrix (all ones unless ``missing="complete_case"``)."""
        if self.presence is None:
            return np.ones((self.M, self.L), dtype=np.uint8)
        return self.presence.unpack()

    @property
    def words(self) -> np.ndarray:
        """Read-only zero-copy uint64 view (n_cols, W64) of the packed matrix."""
        return self.bits.words

    @property
    def W64(self) -> int:
        return int(self.bits.W64)

    @property
    def n_valid_cols(self) -> int:
        return int(self.col_valid.sum())

    def column(self, locus: int, channel: int = 0) -> int:
        """Column index of (locus, channel)."""
        if not (0 <= locus < self.L and 0 <= channel < self.c):
            raise IndexError(f"(locus={locus}, channel={channel}) out of range")
        return locus * self.c + channel

    def column_label(self, col: int) -> str:
        """Human-readable label ``"<orig_pos>:<channel label>"`` for a column."""
        locus, ch = divmod(int(col), self.c)
        label = self.channel_labels[ch]
        if self.reduction == "major_minor":
            label = f"not-{self.alphabet.symbols[self.major[locus]]}"
        return f"{int(self.orig_pos[locus])}:{label}"

    def __repr__(self) -> str:
        return (
            f"Dataset(M={self.M}, L={self.L}, c={self.c}, n_cols={self.n_cols}, "
            f"valid={self.n_valid_cols}, alphabet={self.alphabet.name!r}, "
            f"reduction={self.reduction!r}, missing={self.missing!r}, min_maf={self.min_maf})"
        )
