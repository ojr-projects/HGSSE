"""M7.4 hits.clump: greedy index-distance clumping of hits."""

import numpy as np
import pytest

import hgsse
from hgsse.hits import Clumps, clump


def _private_clump(loci, d):
    """The private copy formerly in validation/human_ld.py and validation/yeast.py."""
    loci = np.asarray(loci, dtype=np.int64)
    idx = []
    for i in range(loci.shape[0]):
        if idx:
            D = np.abs(loci[idx] - loci[i]).max(axis=1)
            if (D <= d).any():
                continue
        idx.append(i)
    return len(idx), int(loci.shape[0] - len(idx)), idx


def _brute(loci, d):
    """Reference with the strongest-index assignment, in input order."""
    n = loci.shape[0]
    index_of = np.full(n, -1)
    reps = []
    for i in range(n):
        for r in reps:                       # reps in strength order: first match wins
            if np.abs(loci[r] - loci[i]).max() <= d:
                index_of[i] = r
                break
        else:
            reps.append(i)
            index_of[i] = i
    return index_of, reps


@pytest.mark.parametrize("k", [1, 2, 3, 5])
@pytest.mark.parametrize("d", [0, 1, 5, 100])
def test_clump_reproduces_private_counts(k, d):
    rng = np.random.default_rng(10 * k + d)
    for _ in range(5):
        n = 300
        start = rng.integers(0, 400, n)
        loci = np.sort(start[:, None] + rng.integers(0, 40, (n, k)), axis=1)
        n_idx, n_echo, pos = _private_clump(loci, d)
        c = clump(loci, d)
        assert c.n_index == n_idx and c.n_echo == n_echo
        np.testing.assert_array_equal(np.flatnonzero(c.is_index), pos)
        np.testing.assert_array_equal(c.index_positions, pos)
        ref, reps = _brute(loci, d)
        np.testing.assert_array_equal(c.index_of, ref)
        assert c.clump_size.sum() == np.bincount(c.clump_id).dot(np.bincount(c.clump_id))
        np.testing.assert_array_equal(c.clump_id[reps], np.arange(len(reps)))


def test_clump_ordering_by_score_then_rank():
    loci = np.array([[10, 20], [11, 21], [50, 60], [12, 19]])
    # hit 1 is strongest; ties between hits 0 and 3 broken by rank (3 has the lower rank)
    score = np.array([5.0, 9.0, 1.0, 5.0])
    rank = np.array([7, 3, 1, 2])
    c = clump(loci, 2, score=score, rank=rank)
    assert c.is_index.tolist() == [False, True, True, False]
    assert c.index_of.tolist() == [1, 1, 2, 1]
    assert c.clump_id.tolist() == [0, 0, 1, 0]
    assert c.clump_size.tolist() == [3, 3, 1, 3]
    # without score: input order is the strength order
    c2 = clump(loci, 2)
    assert c2.is_index.tolist() == [True, False, True, False]
    # exact ties in score and rank order: equal-score hits by rank asc
    c3 = clump(np.array([[0, 5], [1, 6]]), 1, score=[2.0, 2.0], rank=[9, 4])
    assert c3.is_index.tolist() == [False, True]


def test_clump_multiblock_site_by_site():
    # two-block tuples: echoes need every site close, not just the first block
    loci = np.array([[10, 11, 500, 501],
                     [12, 13, 502, 503],     # echo of 0 (all sites within 2)
                     [10, 11, 900, 901],     # first block identical, second far: index
                     [11, 12, 899, 902]])    # echo of 2
    c = clump(loci, 2)
    assert c.is_index.tolist() == [True, False, True, False]
    assert c.index_of.tolist() == [0, 0, 2, 2]
    # no chaining: an echo does not capture further hits
    chain = np.array([[0, 10], [3, 13], [6, 16]])
    c = clump(chain, 3)
    assert c.is_index.tolist() == [True, False, True]


def test_clump_strongest_index_wins():
    loci = np.array([[0, 100], [6, 106], [3, 103]])   # 2 is near both index hits
    c = clump(loci, 3)
    assert c.is_index.tolist() == [True, True, False]
    assert c.index_of[2] == 0


def test_clump_empty_and_errors():
    c = clump(np.zeros((0, 3), np.int64), 5)
    assert c.n_index == 0 and c.n_echo == 0 and isinstance(c, Clumps)
    with pytest.raises(ValueError):
        clump(np.zeros((2, 2)), -1)
    with pytest.raises(ValueError):
        clump(np.zeros((2, 2)), 1, score=[1.0])


def _onehot_hits():
    rng = np.random.default_rng(3)
    M, L = 600, 12
    X = rng.choice(list("ACGT"), (M, L))
    # couple sites 3 and 5 strongly (all channels respond)
    X[:, 5] = np.where(rng.random(M) < 0.8, X[:, 3], X[:, 5])
    ds = hgsse.Dataset.from_numpy(X.astype("U1"), alphabet="DNA", reduction="onehot",
                                  min_maf=0.05)
    res = hgsse.scan(ds, hgsse.Topology.window(2, 4), top_k=200, device="cpu", exact_p=False)
    return ds, res.hits


def test_hits_clump_onehot_distance_in_loci():
    ds, h = _onehot_hits()
    assert ds.c == 4
    n = len(h)
    c = h.clump(0)
    # distance 0 in loci: every hit on the same locus pair is one clump, whatever the
    # channels (columns differ by up to 3 within a locus, so a column distance would split)
    keys = {tuple(r) for r in np.asarray(h.loci).tolist()}
    assert c.n_index == len(keys)
    top_pair = tuple(np.asarray(h.loci)[0])
    same = np.all(np.asarray(h.loci) == top_pair, axis=1)
    assert same.sum() > 1
    assert np.all(h["clump_index_row"][same] == 0)
    assert np.all(h["clump_size"][same] == same.sum())
    # columns present and exported
    for col in ("clump_index", "clump_id", "clump_index_row", "clump_index_rank", "clump_size"):
        assert col in h.column_names and h[col].shape == (n,)
    assert h.meta["clump"]["n_index"] == c.n_index
    tbl = h.to_arrow()
    assert "clump_index" in tbl.column_names
    assert h["clump_index_rank"][0] == h.rank[0]


def test_hits_clump_mask():
    ds, h = _onehot_hits()
    n = len(h)
    m = np.zeros(n, bool)
    m[: n // 2] = True
    c = h.clump(1, mask=m)
    assert np.all(h["clump_id"][~m] == -1) and not h["clump_index"][~m].any()
    assert np.all(h["clump_size"][~m] == 0)
    ref = clump(np.asarray(h.loci)[m], 1)
    assert c.n_index == ref.n_index and c.n_echo == ref.n_echo
    # index rows point into the full table
    rows = h["clump_index_row"][m]
    assert np.all(h["clump_index"][rows])
    with pytest.raises(ValueError):
        h.clump(1, mask=np.ones(n + 1, bool))
