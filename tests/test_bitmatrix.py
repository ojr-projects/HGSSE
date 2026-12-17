"""BitMatrix (spec §3.2): layout, alignment, padding invariant, pack/unpack round trip."""

import gc

import numpy as np
import pytest

from hgsse import _core  # noqa: E402  (fail loudly if the extension is missing)
BitMatrix = _core.BitMatrix

AWKWARD_M = [1, 63, 64, 65, 1000, 4097]


def expected_w64(M):
    w = -(-M // 64)
    return -(-w // 8) * 8


def random_dense(M, n_cols, p=0.5, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((M, n_cols)) < p).astype(np.uint8)


def naive_unpack(words, M):
    """Decode words with the documented bit order: bit m%64 of word m//64 is sample m."""
    m = np.arange(M)
    return ((words[:, m // 64] >> (m % 64).astype(np.uint64)) & np.uint64(1)).T.astype(np.uint8)


@pytest.mark.parametrize("M", AWKWARD_M)
@pytest.mark.parametrize("n_cols", [1, 7, 33])
def test_round_trip(M, n_cols):
    dense = random_dense(M, n_cols, seed=M * 100 + n_cols)
    bm = BitMatrix(dense)
    assert (bm.M, bm.n_cols) == (M, n_cols)
    out = bm.unpack()
    assert out.dtype == np.uint8 and out.shape == (M, n_cols)
    np.testing.assert_array_equal(out, dense)
    np.testing.assert_array_equal(naive_unpack(bm.words, M), dense)
    np.testing.assert_array_equal(bm.col_popcounts(), dense.sum(axis=0))


@pytest.mark.parametrize("M", AWKWARD_M)
def test_layout_alignment_and_w64(M):
    bm = BitMatrix(random_dense(M, 5, seed=M))
    w = bm.words
    assert bm.W64 == expected_w64(M)
    assert bm.W64 % 8 == 0 and bm.W64 * 64 >= M
    assert w.dtype == np.uint64
    assert w.shape == (5, bm.W64)
    assert w.flags.c_contiguous
    assert w.ctypes.data % 64 == 0
    # every column starts on a 64-byte boundary
    assert all((w[j:].ctypes.data % 64) == 0 for j in range(5))


@pytest.mark.parametrize("M", AWKWARD_M)
def test_padding_bits_zero(M):
    # All-ones input is the worst case for padding leaks.
    bm = BitMatrix(np.ones((M, 4), dtype=np.uint8))
    w = bm.words
    assert bm.padding_is_zero()
    total_bits = np.unpackbits(w.view(np.uint8), axis=1, bitorder="little")
    assert total_bits.shape == (4, bm.W64 * 64)
    assert total_bits[:, :M].all()
    assert not total_bits[:, M:].any()
    np.testing.assert_array_equal(bm.col_popcounts(), [M] * 4)


def test_words_view_is_read_only_and_zero_copy():
    bm = BitMatrix(random_dense(100, 3))
    w1, w2 = bm.words, bm.words
    assert not w1.flags.writeable
    with pytest.raises(ValueError):
        w1[0, 0] = 1
    assert w1.ctypes.data == w2.ctypes.data  # same buffer, no copy


def test_words_view_keeps_owner_alive():
    dense = random_dense(200, 4, seed=3)
    bm = BitMatrix(dense)
    w = bm.words
    del bm
    gc.collect()
    np.testing.assert_array_equal(naive_unpack(w, 200), dense)


def test_unpack_returns_independent_copy():
    dense = random_dense(70, 2, seed=4)
    bm = BitMatrix(dense)
    out = bm.unpack()
    out[:] = 0
    np.testing.assert_array_equal(bm.unpack(), dense)


@pytest.mark.parametrize("order", ["F", "strided", "negative"])
def test_non_contiguous_input(order):
    base = random_dense(130, 12, seed=5)
    if order == "F":
        arr = np.asfortranarray(base)
    elif order == "strided":
        arr = base[::2, ::3]
    else:
        arr = base[::-1, ::-2]
    np.testing.assert_array_equal(BitMatrix(arr).unpack(), arr)


def test_zero_columns():
    bm = BitMatrix(np.zeros((10, 0), dtype=np.uint8))
    assert bm.n_cols == 0 and bm.W64 == 8
    assert bm.words.shape == (0, 8)
    assert bm.unpack().shape == (10, 0)


def test_rejects_non_binary_values():
    dense = random_dense(80, 3)
    dense[77, 1] = 2
    with pytest.raises(ValueError, match="0 or 1"):
        BitMatrix(dense)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((4, 3), dtype=np.int64),
        np.zeros((4, 3), dtype=bool),
        np.zeros(12, dtype=np.uint8),
        np.zeros((2, 2, 3), dtype=np.uint8),
    ],
)
def test_rejects_wrong_dtype_or_ndim(bad):
    with pytest.raises(TypeError):
        BitMatrix(bad)


def test_repr_and_has_cuda():
    assert "M=65" in repr(BitMatrix(np.zeros((65, 2), dtype=np.uint8)))
    assert isinstance(_core.has_cuda(), bool)
    assert _core.omp_max_threads() >= 1
