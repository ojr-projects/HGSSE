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

__all__ = ["Alphabet", "Dataset", "REDUCTIONS", "MISSING_POLICIES", "resolve_alphabet"]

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
        for a in (orig_pos, col_valid, col_freq, major, missing_frac, self.n_present):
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

        return cls(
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
        )

    # -- helpers ------------------------------------------------------------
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
