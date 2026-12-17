"""Dataset ingestion (spec §3.1, §3.3) against a deliberately naive per-site implementation."""

import subprocess
import sys
import textwrap
import types
from importlib.machinery import ModuleSpec
from pathlib import Path

import numpy as np
import pytest

import hgsse
from hgsse import Dataset

DNA = ("A", "C", "G", "T")
PROTEIN = tuple("ACDEFGHIKLMNPQRSTVWY")
BINARY_COLLAPSE = {
    "R/Y": {"C", "T"},  # Y = class 1
    "S/W": {"A", "T"},  # W = class 1
    "M/K": {"G", "T"},  # K = class 1
}
TOL = 1e-12


# ---------------------------------------------------------------------------
# Naive reference: one site at a time, Python lists, no vectorisation.
# ---------------------------------------------------------------------------
def naive(rows, symbols, reduction, *, min_maf=0.05, missing="error", compact=True,
          classes=None, max_missing=0.1, dedup_complements=True):
    """``rows`` is an (M, N) nested list of symbols, None = missing.

    ``dedup_complements`` (M7.4): of two valid channels of a locus whose bits are exact
    complements of each other, the one with the higher frequency (tie: the later) is
    invalid (checked bit by bit here).

    Returns dict(dense, orig_pos, col_valid, col_freq, c, labels, major) or raises ValueError.
    """
    M, N = len(rows), len(rows[0])
    if missing == "symbol" and reduction not in ("major_minor", "onehot"):
        raise ValueError("symbol policy undefined")
    if reduction == "onehot":
        channels = list(symbols) + ([None] if missing == "symbol" else [])
        labels = tuple(list(symbols) + (["missing"] if missing == "symbol" else []))
    else:
        channels = [0]
        labels = None
    per_locus = []
    for j in range(N):
        col = [rows[m][j] for m in range(M)]
        nmiss = sum(v is None for v in col)
        if missing == "error" and nmiss:
            raise ValueError("missing data")
        counts = [sum(v == s for v in col) for s in symbols]
        major = symbols[counts.index(max(counts))]  # first maximal symbol in alphabet order
        dropped = missing == "drop_site" and nmiss / M > max_missing
        if missing in ("major", "drop_site"):
            col = [major if v is None else v for v in col]
        chan_bits = []
        for ch in channels:
            if reduction == "native":
                bits = [int(v == symbols[1]) for v in col]
            elif reduction == "major_minor":
                bits = [int(v != major) for v in col]  # None (symbol policy) -> 1
            elif reduction in BINARY_COLLAPSE:
                bits = [int(v in BINARY_COLLAPSE[reduction]) for v in col]
            elif reduction == "physicochemical":
                bits = [int(v in classes) for v in col]
            elif reduction == "onehot":
                bits = [int(v == ch) for v in col]
            else:
                raise AssertionError(reduction)
            chan_bits.append(bits)
        per_locus.append((j, chan_bits, dropped, major))

    dense_cols, orig_pos, valid, freq, majors = [], [], [], [], []
    for j, chan_bits, dropped, major in per_locus:
        f = [sum(b) / M for b in chan_bits]
        v = [int((min_maf - TOL <= x <= 1 - min_maf + TOL) and not dropped) for x in f]
        if dedup_complements:
            for a in range(len(chan_bits)):
                for b in range(a + 1, len(chan_bits)):
                    if v[a] and v[b] and all(x + y == 1 for x, y in
                                             zip(chan_bits[a], chan_bits[b])):
                        if sum(chan_bits[b]) >= sum(chan_bits[a]):
                            v[b] = 0
                        else:
                            v[a] = 0
        if compact and not any(v):
            continue
        orig_pos.append(j)
        majors.append(major)
        dense_cols.extend(chan_bits)
        valid.extend(v)
        freq.extend(f)
    dense = np.array(dense_cols, dtype=np.uint8).T.reshape(M, len(dense_cols))
    return dict(dense=dense, orig_pos=np.array(orig_pos, dtype=np.int64),
                col_valid=np.array(valid, dtype=np.uint8), col_freq=np.array(freq),
                c=len(channels), labels=labels, major=majors)


def random_rows(M, N, symbols, *, missing_rate=0.0, seed=0, missing_tokens=("-", "N")):
    """Skewed per-site symbol frequencies (some near-monomorphic) plus missing tokens.

    With missing_rate > 0, site N//2 is additionally ~60% missing (exercises drop_site).
    Returns (rows with None for missing, the same as characters).
    """
    rng = np.random.default_rng(seed)
    rows = [[None] * N for _ in range(M)]
    for j in range(N):
        p = rng.dirichlet(np.full(len(symbols), 0.3))
        draws = rng.choice(len(symbols), size=M, p=p)
        for m in range(M):
            rows[m][j] = None if rng.random() < missing_rate else symbols[draws[m]]
    if missing_rate > 0:
        for m in range(M):
            if rng.random() < 0.6:
                rows[m][N // 2] = None
    chars = [[missing_tokens[(m + j) % len(missing_tokens)] if v is None else v
              for j, v in enumerate(r)] for m, r in enumerate(rows)]
    return rows, chars


def check_against_naive(ds, ref):
    assert ds.c == ref["c"]
    assert ds.L == len(ref["orig_pos"])
    assert ds.n_cols == ds.L * ds.c
    np.testing.assert_array_equal(ds.orig_pos, ref["orig_pos"])
    np.testing.assert_array_equal(ds.col_valid, ref["col_valid"])
    np.testing.assert_allclose(ds.col_freq, ref["col_freq"], rtol=0, atol=1e-15)
    np.testing.assert_array_equal(ds.unpack(), ref["dense"])
    np.testing.assert_allclose(ds.col_freq, ds.unpack().mean(axis=0), rtol=0, atol=1e-15)
    assert ds.bits.padding_is_zero()
    if ref["labels"] is not None:
        assert ds.channel_labels == ref["labels"]


# ---------------------------------------------------------------------------
# Every reduction x missing policy x compact, against the naive implementation
# ---------------------------------------------------------------------------
DNA_REDUCTIONS = ["major_minor", "R/Y", "S/W", "M/K", "onehot", "physicochemical"]
POLICIES = ["error", "major", "symbol", "drop_site"]
PHYS_DNA = {"A", "G"}


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("missing", POLICIES)
@pytest.mark.parametrize("reduction", DNA_REDUCTIONS)
def test_dna_reductions_match_naive(reduction, missing, compact):
    M, N = 67, 24
    rate = 0.0 if missing == "error" else 0.08
    rows, chars = random_rows(M, N, DNA, missing_rate=rate, seed=11)
    classes = PHYS_DNA if reduction == "physicochemical" else None
    kw = dict(min_maf=0.05, missing=missing, compact=compact, classes=classes, max_missing=0.3)
    try:
        ref = naive(rows, DNA, reduction, **kw)
    except ValueError:
        with pytest.raises(ValueError):
            Dataset.from_numpy(np.array(chars, dtype="S1"), "DNA", reduction, **kw)
        return
    ds = Dataset.from_numpy(np.array(chars, dtype="S1"), "DNA", reduction, **kw)
    check_against_naive(ds, ref)
    assert ds.reduction == reduction and ds.missing == missing
    # Integer-code input gives the same result (missing = out-of-range code).
    codes = np.array([[255 if v is None else DNA.index(v) for v in r] for r in rows], np.uint8)
    ds2 = Dataset.from_numpy(codes, "DNA", reduction, **kw)
    np.testing.assert_array_equal(ds2.unpack(), ds.unpack())
    np.testing.assert_array_equal(ds2.col_valid, ds.col_valid)


@pytest.mark.parametrize("missing", POLICIES)
@pytest.mark.parametrize("reduction", ["native", "major_minor", "onehot"])
def test_binary_reductions_match_naive(reduction, missing):
    M, N = 65, 30
    rows, _ = random_rows(M, N, ("0", "1"), missing_rate=0.0 if missing == "error" else 0.05,
                          seed=5)
    codes = np.array([[-1 if v is None else int(v) for v in r] for r in rows], dtype=np.int8)
    kw = dict(min_maf=0.1, missing=missing, max_missing=0.5)
    try:
        ref = naive(rows, ("0", "1"), reduction, **kw)
    except ValueError:
        with pytest.raises(ValueError):
            Dataset.from_numpy(codes, "binary", reduction, **kw)
        return
    check_against_naive(Dataset.from_numpy(codes, "binary", reduction, **kw), ref)


@pytest.mark.parametrize("missing", ["major", "symbol", "drop_site"])
@pytest.mark.parametrize("reduction", ["major_minor", "onehot", "physicochemical"])
def test_protein_reductions_match_naive(reduction, missing):
    M, N = 90, 12
    rows, chars = random_rows(M, N, PROTEIN, missing_rate=0.04, seed=8,
                              missing_tokens=("-", "X", "*"))
    classes = set("AILMFVW") if reduction == "physicochemical" else None
    kw = dict(min_maf=0.02, missing=missing, classes=classes, max_missing=0.5)
    try:
        ref = naive(rows, PROTEIN, reduction, **kw)
    except ValueError:
        with pytest.raises(ValueError):
            Dataset.from_numpy(chars, "protein", reduction, **kw)
        return
    check_against_naive(Dataset.from_numpy(chars, "protein", reduction, **kw), ref)


def test_explicit_alphabet():
    syms = ("a", "b", "c")
    rows, chars = random_rows(50, 10, syms, missing_rate=0.05, seed=2, missing_tokens=("?",))
    ref = naive(rows, syms, "onehot", missing="symbol", min_maf=0.0, compact=False)
    ds = Dataset.from_numpy(np.array(chars, dtype="U1"), list(syms), "onehot",
                            missing="symbol", min_maf=0.0, compact=False)
    check_against_naive(ds, ref)
    assert ds.channel_labels == ("a", "b", "c", "missing")
    # explicit alphabets are case-sensitive: "A" is missing
    with pytest.raises(ValueError, match="missing"):
        Dataset.from_numpy([["a", "A"], ["b", "c"]], list(syms), "onehot")


# ---------------------------------------------------------------------------
# Layout, labels, filtering, compaction
# ---------------------------------------------------------------------------
def test_onehot_layout_and_labels():
    seq = ["ACGTA", "CCGTA", "GCGAA", "TCTTC"]
    ds = Dataset.from_numpy(seq, "DNA", "onehot", min_maf=0.0, compact=False)
    assert (ds.M, ds.L, ds.c, ds.n_cols) == (4, 5, 4, 20)
    assert ds.channel_labels == DNA
    dense = ds.unpack()
    arr = np.array([list(s) for s in seq])
    for locus in range(ds.L):
        for ch, sym in enumerate(DNA):
            col = locus * ds.c + ch
            assert ds.column(locus, ch) == col
            np.testing.assert_array_equal(dense[:, col], arr[:, locus] == sym)
    # Each locus has exactly one hot channel per sample.
    np.testing.assert_array_equal(dense.reshape(4, 5, 4).sum(axis=2), 1)
    assert ds.column_label(2 * 4 + 3) == "2:T"


def test_maf_filter_boundaries():
    M = 20
    # site j has j ones (j = 0..20)
    x = np.zeros((M, M + 1), dtype=np.uint8)
    for j in range(M + 1):
        x[:j, j] = 1
    ds = Dataset.from_numpy(x, "binary", "native", min_maf=0.05, compact=False)
    expect = np.array([0] + [1] * 19 + [0], dtype=np.uint8)  # 1/20 and 19/20 are valid
    np.testing.assert_array_equal(ds.col_valid, expect)
    np.testing.assert_allclose(ds.col_freq, np.arange(M + 1) / M)

    ds = Dataset.from_numpy(x, "binary", "native", min_maf=0.25, compact=True)
    np.testing.assert_array_equal(ds.orig_pos, np.arange(5, 16))
    assert ds.col_valid.all()
    np.testing.assert_array_equal(ds.unpack(), x[:, 5:16])

    ds = Dataset.from_numpy(x, "binary", "native", min_maf=0.0)
    assert ds.L == M + 1 and ds.col_valid.all()  # min_maf=0 keeps monomorphic sites


def test_compact_on_off_orig_pos():
    rng = np.random.default_rng(1)
    x = (rng.random((40, 12)) < 0.5).astype(np.uint8)
    x[:, [0, 4, 5, 11]] = 0  # monomorphic -> invalid
    on = Dataset.from_numpy(x, "binary", "native")
    off = Dataset.from_numpy(x, "binary", "native", compact=False)
    keep = np.array([1, 2, 3, 6, 7, 8, 9, 10])
    np.testing.assert_array_equal(on.orig_pos, keep)
    np.testing.assert_array_equal(on.unpack(), x[:, keep])
    assert on.col_valid.all()
    np.testing.assert_array_equal(off.orig_pos, np.arange(12))
    np.testing.assert_array_equal(off.unpack(), x)
    np.testing.assert_array_equal(off.col_valid, np.isin(np.arange(12), keep))


def test_onehot_partial_validity_keeps_locus():
    # Locus valid if any channel valid; invalid channels stay in place with col_valid 0.
    rows = ["AAAAAAAAAACCCCCCCCCG"[i] + "A" for i in range(20)]  # site0: A10 C9 G1, site1 mono
    ds = Dataset.from_numpy(rows, "DNA", "onehot", min_maf=0.1)
    assert ds.L == 1 and ds.c == 4
    np.testing.assert_array_equal(ds.orig_pos, [0])
    np.testing.assert_array_equal(ds.col_valid, [1, 1, 0, 0])  # G at 5% and T at 0% invalid


def test_drop_site_invalidates_site():
    x = np.array([[0, 1], [1, -1], [0, -1], [1, 0]], dtype=np.int8)  # site 1: 50% missing
    ds = Dataset.from_numpy(x, "binary", "native", missing="drop_site", max_missing=0.4,
                            min_maf=0.0, compact=False)
    np.testing.assert_array_equal(ds.col_valid, [1, 0])
    np.testing.assert_allclose(ds.missing_frac, [0.0, 0.5])
    ds = Dataset.from_numpy(x, "binary", "native", missing="drop_site", max_missing=0.5,
                            min_maf=0.0)
    np.testing.assert_array_equal(ds.col_valid, [1, 1])  # 0.5 is not > 0.5: imputed instead
    np.testing.assert_array_equal(ds.unpack()[:, 1], [1, 0, 0, 0])  # 1:1 tie -> major "0"


def test_major_minor_tie_and_labels():
    # Site: C,C,T,T -> tie; major is the lowest code (C); bit 1 = not-C.
    ds = Dataset.from_numpy(["C", "C", "T", "T"], "DNA", "major_minor", min_maf=0.0)
    np.testing.assert_array_equal(ds.unpack()[:, 0], [0, 0, 1, 1])
    assert ds.channel_labels == ("minor",)
    assert ds.column_label(0) == "0:not-C"
    assert ds.major[0] == DNA.index("C")


def test_major_minor_symbol_policy_missing_joins_class1():
    ds = Dataset.from_numpy(["A", "A", "-", "G"], "DNA", "major_minor", min_maf=0.0,
                            missing="symbol")
    np.testing.assert_array_equal(ds.unpack()[:, 0], [0, 0, 1, 1])


def test_character_input_forms_agree():
    seq = ["ACGU", "acgt", "TTGA", "CANA"]
    a = Dataset.from_numpy(seq, "DNA", "onehot", min_maf=0.0, missing="major", compact=False)
    b = Dataset.from_numpy(np.array([list(s) for s in seq]), "DNA", "onehot", min_maf=0.0,
                           missing="major", compact=False)
    c = Dataset.from_numpy(np.array([list(s) for s in seq], dtype="S1"), "DNA", "onehot",
                           min_maf=0.0, missing="major", compact=False)
    np.testing.assert_array_equal(a.unpack(), b.unpack())
    np.testing.assert_array_equal(a.unpack(), c.unpack())
    # U == T and lowercase accepted: row 0 and row 1 are identical.
    np.testing.assert_array_equal(a.unpack()[0], a.unpack()[1])
    np.testing.assert_allclose(a.missing_frac, [0, 0, 0.25, 0])


def test_bool_input_and_attributes():
    x = np.random.default_rng(0).random((130, 9)) < 0.4
    ds = Dataset.from_numpy(x, "binary", "native", min_maf=0.0)
    np.testing.assert_array_equal(ds.unpack(), x.astype(np.uint8))
    assert ds.W64 == 8 and ds.words.shape == (9, 8)
    assert not ds.words.flags.writeable
    assert ds.words.ctypes.data == ds.bits.words.ctypes.data
    assert ds.channel_labels == ("1",)
    for attr in ("orig_pos", "col_valid", "col_freq"):
        assert not getattr(ds, attr).flags.writeable
    assert "Dataset(M=130" in repr(ds)


def test_all_loci_filtered():
    ds = Dataset.from_numpy(np.zeros((10, 3), np.uint8), "binary", "native")
    assert ds.L == 0 and ds.n_cols == 0 and ds.unpack().shape == (10, 0)


# ---------------------------------------------------------------------------
# reduction="auto"
# ---------------------------------------------------------------------------
def test_auto_stub_rule():
    rng = np.random.default_rng(3)
    biallelic = np.where(rng.random((200, 30)) < 0.3, 2, 0)  # A/G only
    assert Dataset.from_numpy(biallelic, "DNA", "auto").reduction == "major_minor"
    multi = rng.integers(0, 4, (200, 30))
    assert Dataset.from_numpy(multi, "DNA", "auto").reduction == "onehot"
    assert Dataset.from_numpy(rng.integers(0, 2, (50, 5)), "binary", "auto").reduction == "native"


def test_auto_uses_tuner_hook(monkeypatch):
    calls = {}

    def choose_reduction(*, alphabet, counts, n_missing, M, k):
        calls.update(alphabet=alphabet.name, shape=counts.shape, M=M, k=k)
        return "R/Y"

    fake = types.ModuleType("hgsse.tuner")
    fake.__spec__ = ModuleSpec("hgsse.tuner", None)
    fake.choose_reduction = choose_reduction
    monkeypatch.setitem(sys.modules, "hgsse.tuner", fake)
    monkeypatch.setattr(hgsse, "tuner", fake, raising=False)
    x = np.random.default_rng(0).integers(0, 4, (40, 7))
    ds = Dataset.from_numpy(x, "DNA", "auto", auto_k=5)
    assert ds.reduction == "R/Y"
    assert calls == dict(alphabet="DNA", shape=(7, 4), M=40, k=5)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs, exc, match",
    [
        (dict(alphabet="RNA"), ValueError, "unknown alphabet"),
        (dict(alphabet=["A"]), ValueError, "at least 2"),
        (dict(alphabet=["A", "A"]), ValueError, "duplicate"),
        (dict(reduction="lossless_onehot"), ValueError, "unknown reduction"),
        (dict(missing="ignore"), ValueError, "unknown missing"),
        (dict(min_maf=0.6), ValueError, "min_maf"),
        (dict(min_maf=-0.1), ValueError, "min_maf"),
        (dict(reduction="native"), ValueError, "binary"),
        (dict(reduction="physicochemical"), ValueError, "classes"),
        (dict(reduction="physicochemical", classes={"A": 1}), ValueError, "no class"),
        (dict(reduction="physicochemical", classes={"Z"}), ValueError, "not in the alphabet"),
        (dict(reduction="physicochemical", classes={"A": 2, "C": 0, "G": 0, "T": 0}),
         ValueError, "0 or 1"),
        (dict(reduction="major_minor", classes={"A"}), ValueError, "classes"),
        (dict(reduction="R/Y", missing="symbol"), ValueError, "symbol"),
        (dict(reduction="M/K", missing="symbol"), ValueError, "symbol"),
        (dict(reduction="major_minor"), ValueError, "missing"),  # has an N, missing="error"
        (dict(reduction="onehot", missing="drop_site", max_missing=2.0), ValueError,
         "max_missing"),
    ],
)
def test_errors(kwargs, exc, match):
    args = dict(alphabet="DNA", reduction="onehot", missing="major")
    if "reduction" in kwargs and "missing" not in kwargs:
        args["missing"] = "error" if kwargs["reduction"] == "major_minor" else "major"
    args.update(kwargs)
    with pytest.raises(exc, match=match):
        Dataset.from_numpy(["ACGT", "ACGN", "TTGA"], **args)


def test_collapse_needs_dna():
    with pytest.raises(ValueError, match="DNA"):
        Dataset.from_numpy(["AC", "DE"], "protein", "R/Y")


def test_native_symbol_policy_is_error():
    with pytest.raises(ValueError, match="symbol"):
        Dataset.from_numpy(np.array([[0, 1], [1, 0]]), "binary", "native", missing="symbol")


@pytest.mark.parametrize(
    "seq, exc",
    [
        (np.zeros(5, dtype=np.uint8), ValueError),          # 1-D codes
        (np.zeros((2, 3, 4), dtype=np.uint8), ValueError),  # 3-D
        (np.zeros((0, 4), dtype=np.uint8), ValueError),     # no samples
        (np.zeros((4, 0), dtype=np.uint8), ValueError),     # no sites
        (np.zeros((4, 3), dtype=np.float64), TypeError),    # floats
        (["ACG", "AC"], ValueError),                        # ragged
        (np.array([["AC", "GT"]]), ValueError),             # multi-char elements
        ([["A", "é"]], ValueError),                         # non-ASCII
    ],
)
def test_bad_input(seq, exc):
    with pytest.raises(exc):
        Dataset.from_numpy(seq, "DNA", "onehot", missing="major")


# ---------------------------------------------------------------------------
# Package import without the extension
# ---------------------------------------------------------------------------
def test_import_without_core():
    code = textwrap.dedent(
        """
        import sys, importlib.abc
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "hgsse._core":
                    raise ImportError("blocked for test")
        sys.meta_path.insert(0, Block())
        import hgsse, hgsse.dataset
        assert not hgsse.core_available() and not hgsse.has_cuda()
        try:
            hgsse.Dataset.from_numpy([[0, 1], [1, 0]], "binary", "native")
        except ImportError as e:
            assert "scripts/build.sh" in str(e), e
        else:
            raise SystemExit("expected ImportError")
        print("ok")
        """
    )
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, "-c", code], cwd=root / "python",
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"
