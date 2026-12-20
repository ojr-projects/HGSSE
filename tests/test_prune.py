"""M18: enumeration pruning on the CPU fast path is invisible in every output.

``scan(..., prune=True)`` (the default) skips candidates proven untestable (a partial tuple's
table with an empty cell, at any depth; a column pair with an empty 2x2 cell, k >= 3; per
stratum / per group with ``strata=`` / ``contrast=``; over the complete set with
complete-case data). Every output must be bit-identical with ``prune=False``: hits (rank,
loci, columns, score bits), n_evaluated, n_skipped_invalid, n_unidentifiable,
n_bound_skipped, truncated, the z histogram, the local-null (stratified) histograms and the
full-Tarone histogram. The reference brute force stays the oracle for small cases.

Every test runs twice: with the engine's cost gate (the default: per thread it chooses the
pruned or the unpruned flush of each placement group by measured time, so whether anything
is skipped is not deterministic) and with the testing switch HGSSE_PRUNE_GATE=0 (every
group pruned). Pruning is asserted to happen only in the second run.
"""

import numpy as np
import pytest

import hgsse
from hgsse import reference as R
from hgsse._native import core
from hgsse.scan import scan_bits
from hgsse.topology import Topology


_GATE = {"forced": True}


@pytest.fixture(autouse=True, params=["forced", "gated"])
def prune_gate(request, monkeypatch):
    """forced: HGSSE_PRUNE_GATE=0 (every placement group pruned); gated: the default."""
    if request.param == "forced":
        monkeypatch.setenv("HGSSE_PRUNE_GATE", "0")
    else:
        monkeypatch.delenv("HGSSE_PRUNE_GATE", raising=False)
    _GATE["forced"] = request.param == "forced"
    yield request.param


def _pruned(res) -> bool:
    """res skipped something; only asserted when every group is pruned."""
    return res.extra["n_pruned"] > 0 or not _GATE["forced"]


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def _binary(kind, M, N, seed):
    rng = np.random.default_rng(seed)
    if kind == "dense":
        f = rng.uniform(0.2, 0.5, N)
    elif kind == "sparse":
        f = np.exp(rng.uniform(np.log(0.01), np.log(0.15), N))
    elif kind == "mixed":
        f = np.where(np.arange(N) % 7 < 3, rng.uniform(0.2, 0.5, N),
                     np.exp(rng.uniform(np.log(0.01), np.log(0.1), N)))
    else:
        raise ValueError(kind)
    X = (rng.random((M, N)) < f).astype(np.uint8)
    if kind != "dense":  # LD: some columns are noisy copies of a neighbour
        for j in range(1, N):
            if rng.random() < 0.3:
                X[:, j] = X[:, j - 1] ^ (rng.random(M) < 0.02)
    X[:, N // 2] = 0  # a constant column (invalid under any MAF filter)
    return X


def _codes(kind, M, N, seed):
    """DNA codes; 'sparse' has skewed letter frequencies (rare one-hot channels)."""
    rng = np.random.default_rng(seed)
    out = np.empty((M, N), dtype=np.int16)
    for j in range(N):
        if kind == "dense":
            p = rng.dirichlet([3, 3, 3, 3])
        else:
            p = np.array([0.86, 0.08, 0.04, 0.02])[rng.permutation(4)]
        out[:, j] = rng.choice(4, size=M, p=p)
    return out


TOPOS = {
    2: [Topology.window(2, 6), Topology.split((1, 1), inner_w=1, gap_min=2, gap_max=5)],
    3: [Topology.window(3, 6), Topology.split((2, 1), inner_w=3, gap_min=1, gap_max=4),
        Topology.dilated(3, 2, 3, 9),
        Topology.from_patterns([[[1, 2], [1, 4], [2, 5], [3, 4]]])],
    4: [Topology.window(4, 6), Topology.split((2, 2), inner_w=3, gap_min=1, gap_max=3),
        Topology.dilated(4, 2, 2, 6)],
    5: [Topology.window(5, 7), Topology.split((3, 2), inner_w=3, gap_min=1, gap_max=2)],
    6: [Topology.window(6, 8), Topology.split((2, 2, 2), inner_w=2, gap_min=1, gap_max=2)],
}


def _score_bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def assert_same(a, b, *, bound=True):
    """a (prune on) and b (prune off) agree in every output."""
    assert np.array_equal(a.hits.rank, b.hits.rank)
    assert np.array_equal(a.hits.loci, b.hits.loci)
    assert np.array_equal(a.hits.columns, b.hits.columns)
    assert np.array_equal(_score_bits(a.hits.score), _score_bits(b.hits.score))
    assert a.n_evaluated == b.n_evaluated
    assert a.n_skipped_invalid == b.n_skipped_invalid
    assert a.extra["n_unidentifiable"] == b.extra["n_unidentifiable"]
    assert a.truncated == b.truncated
    if bound and a.n_threads == 1:  # one thread: its top-K evolves identically, so even
        # the bound-skip count agrees (with more threads it depends on the scheduling)
        assert a.extra["n_bound_skipped"] == b.extra["n_bound_skipped"]
    if a.histogram is None:
        assert b.histogram is None
    else:
        np.testing.assert_array_equal(a.histogram, b.histogram)
    for key in ("strat_histogram", "strat_unidentifiable"):
        assert (key in a.extra) == (key in b.extra)
        if key in a.extra:
            np.testing.assert_array_equal(a.extra[key], b.extra[key])
    assert ("tarone" in a.extra) == ("tarone" in b.extra)
    if "tarone" in a.extra:
        ta, tb = a.extra["tarone"], b.extra["tarone"]
        np.testing.assert_array_equal(ta["histogram"], tb["histogram"])
        for key in ("n_testable_tarone", "n_tarone_family", "n_certain", "n_exact", "n_bound"):
            assert ta[key] == tb[key], key
    assert b.extra["n_pruned"] == 0
    assert 0 <= a.extra["n_pruned"] <= a.extra["n_unidentifiable"]


def _bits_pair(X, c, valid, topo, n_threads=6, **kw):
    bits = core().BitMatrix(np.ascontiguousarray(X, dtype=np.uint8))
    a = scan_bits(bits, c, valid, topo, device="cpu", n_threads=n_threads, prune=True, **kw)
    b = scan_bits(bits, c, valid, topo, device="cpu", n_threads=n_threads, prune=False, **kw)
    return a, b


def _valid_maf(X, lo):
    f = X.mean(axis=0)
    return ((f >= lo) & (f <= 1 - lo)).astype(np.uint8)


# ---------------------------------------------------------------------------
# plain g2: every k, every topology, dense / sparse, top-K / histogram / local null
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("kind", ["dense", "sparse", "mixed"])
def test_plain_bit_identical(k, kind):
    M, N = (160, 26) if k <= 4 else (120, 20)
    X = _binary(kind, M, N, seed=100 * k + len(kind))
    valid = _valid_maf(X, 0.01)
    for ti, topo in enumerate(TOPOS[k]):
        for kw in (dict(top_k=7), dict(top_k=7, min_score=0.5), dict(top_k=0),
                   dict(top_k=10**6), dict(top_k=40, histogram=True),
                   dict(top_k=5, min_score=0.0), dict(top_k=5, tarone="full")):
            for nt in (1, 6):
                a, b = _bits_pair(X, 1, valid, topo, n_threads=nt, **kw)
                assert_same(a, b)
    if kind != "dense" and k >= 3:
        a, _ = _bits_pair(X, 1, valid, TOPOS[k][0], top_k=5)
        assert _pruned(a)


@pytest.mark.parametrize("k", [3, 4, 5])
@pytest.mark.parametrize("kind", ["dense", "sparse"])
def test_onehot_bit_identical(k, kind):
    """c = 4 one-hot channels (complement dedup and MAF filter leave invalid columns)."""
    M, N = (150, 14) if k <= 4 else (120, 10)
    for min_maf in (0.01, 0.05):
        ds = hgsse.Dataset.from_numpy(_codes(kind, M, N, seed=7 * k), alphabet="DNA",
                                      reduction="onehot", min_maf=min_maf)
        topo = TOPOS[k][0] if k != 5 else Topology.window(5, 6)
        for kw in (dict(top_k=9), dict(top_k=9, histogram=True), dict(top_k=10**6),
                   dict(top_k=3, min_score=1.0), dict(top_k=4, tarone="full")):
            for nt in (1, 6):
                a = hgsse.scan(ds, topo, annotate=False, device="cpu", n_threads=nt, **kw)
                b = hgsse.scan(ds, topo, annotate=False, device="cpu", n_threads=nt,
                               prune=False, **kw)
                assert_same(a, b)
    if kind == "sparse":
        assert _pruned(a)


def test_reference_oracle_sparse():
    """Small sparse cases against the brute force (every evaluated candidate's score)."""
    for k, W, seed in ((3, 5, 1), (4, 5, 2), (5, 6, 3)):
        X = _binary("sparse", 70, 14, seed)
        valid = _valid_maf(X, 0.02)
        topo_ref = R.window(k, W)
        topo = Topology.from_reference(topo_ref)
        L = X.shape[1]
        ref = R.brute_force_scan(X, topo_ref, "g2", top_k=topo_ref.count(L, 1) + 1,
                                 c=1, col_valid=valid, histogram=True)
        a, b = _bits_pair(X, 1, valid, topo, top_k=10**6, histogram=True)
        assert_same(a, b)
        assert _pruned(a)
        assert a.n_evaluated == ref.n_evaluated
        assert a.n_skipped_invalid == ref.n_skipped_invalid
        assert a.extra["n_unidentifiable"] == ref.extra["n_unidentifiable"]
        np.testing.assert_array_equal(a.histogram, ref.histogram)
        assert [int(r) for r in a.hits.rank] == [h.rank for h in ref.hits]
        np.testing.assert_allclose(a.hits.score, [h.score for h in ref.hits], rtol=1e-9,
                                   atol=1e-9)


def test_simple_path_agrees():
    """The simple path is never pruned and agrees with the pruned fast path."""
    X = _binary("sparse", 140, 24, 5)
    valid = _valid_maf(X, 0.01)
    bits = core().BitMatrix(X)
    for topo in (Topology.window(3, 7), Topology.window(4, 6)):
        a = scan_bits(bits, 1, valid, topo, device="cpu", top_k=50, histogram=True)
        s = scan_bits(bits, 1, valid, topo, device="cpu", top_k=50, histogram=True,
                      path="simple")
        assert _pruned(a) and s.extra["n_pruned"] == 0
        assert a.n_evaluated == s.n_evaluated
        assert a.extra["n_unidentifiable"] == s.extra["n_unidentifiable"]
        np.testing.assert_array_equal(a.histogram, s.histogram)
        assert np.array_equal(a.hits.rank, s.hits.rank)


# ---------------------------------------------------------------------------
# top-K edge cases: zero-score untestable candidates must fill a non-full top-K exactly
# ---------------------------------------------------------------------------
def test_topk_filled_by_untestable():
    """All candidates untestable or few testable: top_k larger than the testable count,
    min_score = 0 (zero-score candidates qualify) and > 0, single and many threads."""
    rng = np.random.default_rng(11)
    M, N = 60, 18
    X = (rng.random((M, N)) < 0.03).astype(np.uint8)
    X[:, 0] = 0
    X[:3, 0] = 1
    for topo in (Topology.window(3, 5), Topology.window(4, 5), Topology.window(5, 6)):
        for top_k in (1, 3, 25, 200, 10**6):
            for kw in ({}, dict(min_score=0.0), dict(min_score=1e-12), dict(min_score=2.0)):
                for nt in (1, 6):
                    a, b = _bits_pair(X, 1, None, topo, n_threads=nt, top_k=top_k, **kw)
                    assert_same(a, b)
        a, b = _bits_pair(X, 1, None, topo, top_k=10**6)
        assert _pruned(a)
        assert (a.hits.score == 0.0).sum() > 0  # zero-score candidates were retained


def test_all_empty_prefixes():
    """Every column constant (all-zero / all-one) or with a single one (in the same row):
    at k >= 3 every candidate is pruned at depth 0 or 1; counts and hits still match."""
    M, N = 40, 12
    X = np.zeros((M, N), dtype=np.uint8)
    X[:, 1::3] = 1
    X[5, 2::3] = 1
    for k in (2, 3, 4):
        topo = Topology.window(k, 5)
        for kw in (dict(top_k=10), dict(top_k=10**6, histogram=True), dict(top_k=0)):
            a, b = _bits_pair(X, 1, None, topo, **kw)
            assert_same(a, b)
            if k >= 3:  # (k = 2: two single-one columns give an identifiable table)
                assert a.extra["n_unidentifiable"] == a.n_evaluated
                assert a.extra["n_pruned"] == a.n_evaluated


def test_local_null_exact():
    """local_null (per-candidate MAF / span strata) is handled exactly (pruned candidates
    are recorded one by one into their strata)."""
    X = _binary("mixed", 200, 40, 21)
    ds = hgsse.Dataset.from_numpy(X, alphabet="binary", min_maf=0.01)
    for topo in (Topology.window(3, 6), Topology.window(4, 6)):
        a = hgsse.scan(ds, topo, top_k=20, local_null=True, annotate=False, device="cpu")
        b = hgsse.scan(ds, topo, top_k=20, local_null=True, annotate=False, device="cpu",
                       prune=False)
        assert_same(a, b)
        assert _pruned(a)


# ---------------------------------------------------------------------------
# strata, contrast, complete-case
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_strata_bit_identical(k):
    X = _binary("mixed", 240, 22, 30 + k)
    ds = hgsse.Dataset.from_numpy(X, alphabet="binary", min_maf=0.01)
    rng = np.random.default_rng(k)
    labels = rng.integers(0, 4, ds.M)
    labels[:10] = 9  # a stratum below min_stratum_size (not counted)
    for topo in TOPOS[k][:2]:
        for score in ("common", "sum"):
            for kw in (dict(top_k=8), dict(top_k=8, histogram=True), dict(top_k=10**6),
                       dict(top_k=5, tarone="full"), dict(top_k=5, min_score=0.0)):
                for nt in (1, 6):
                    a = hgsse.scan(ds, topo, strata=labels, strata_score=score, annotate=False,
                                   device="cpu", n_threads=nt, **kw)
                    b = hgsse.scan(ds, topo, strata=labels, strata_score=score, annotate=False,
                                   device="cpu", n_threads=nt, prune=False, **kw)
                    assert_same(a, b)
    if k >= 3:
        assert _pruned(a)


def test_strata_many_slots_wide_masks():
    """More than 8 counted strata (64-bit pair masks) and more than 64 (no pruning)."""
    rng = np.random.default_rng(41)
    X = (rng.random((1400, 14)) < rng.uniform(0.004, 0.03, 14)).astype(np.uint8)
    ds = hgsse.Dataset.from_numpy(X, alphabet="binary", min_maf=0.002)
    topo = Topology.window(3, 5)
    for n_strata, mss, pruned in ((12, 20, True), (70, 5, False)):
        labels = np.arange(ds.M) % n_strata
        a = hgsse.scan(ds, topo, strata=labels, min_stratum_size=mss, top_k=10,
                       annotate=False, device="cpu")
        b = hgsse.scan(ds, topo, strata=labels, min_stratum_size=mss, top_k=10,
                       annotate=False, device="cpu", prune=False)
        assert_same(a, b)
        assert _pruned(a) if pruned else a.extra["n_pruned"] == 0


@pytest.mark.parametrize("k", [2, 3, 4])
def test_contrast_bit_identical(k):
    X = _binary("mixed", 260, 20, 50 + k)
    ds = hgsse.Dataset.from_numpy(X, alphabet="binary", min_maf=0.01)
    rng = np.random.default_rng(100 + k)
    groups = rng.integers(0, 3, ds.M)
    strata = rng.integers(0, 2, ds.M)
    topo = TOPOS[k][0]
    for extra_kw in (dict(), dict(strata=strata, min_stratum_size=15)):
        for g in (groups, groups % 2):
            for kw in (dict(top_k=8), dict(top_k=10**6), dict(top_k=6, min_score=0.0)):
                if len(np.unique(g)) == 2 and not extra_kw:
                    kws = [kw, dict(kw, histogram=True)]
                else:
                    kws = [kw]
                for kk in kws:
                    for nt in (1, 6):
                        a = hgsse.scan(ds, topo, contrast=g, annotate=False, device="cpu",
                                       n_threads=nt, min_group_size=10, **extra_kw, **kk)
                        b = hgsse.scan(ds, topo, contrast=g, annotate=False, device="cpu",
                                       n_threads=nt, min_group_size=10, prune=False,
                                       **extra_kw, **kk)
                        assert_same(a, b)
    if k >= 3:
        assert _pruned(a)


def _cc_dataset(M, N, seed, rate=0.1):
    codes = _codes("sparse", M, N, seed).astype(np.int16)
    rng = np.random.default_rng(seed)
    codes[rng.random((M, N)) < rate] = -1
    return hgsse.Dataset.from_numpy(codes, alphabet="DNA", reduction="major_minor",
                                    missing="complete_case", min_maf=0.01)


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_complete_case_bit_identical(k):
    ds = _cc_dataset(220, 18, 60 + k)
    topo = TOPOS[k][0] if k < 5 else Topology.window(5, 6)
    rng = np.random.default_rng(k)
    labels = rng.integers(0, 3, ds.M)
    groups = rng.integers(0, 2, ds.M)
    cases = [dict(min_complete=1), dict(min_complete=150), dict(min_complete=1, histogram=True),
             dict(min_complete=1, tarone="full"), dict(min_complete=1, min_score=0.0),
             dict(strata=labels, min_stratum_size=20), dict(contrast=groups, min_group_size=20)]
    for kw in cases:
        for top_k in (6, 10**6):
            for nt in (1, 6):
                a = hgsse.scan(ds, topo, top_k=top_k, annotate=False, device="cpu",
                               n_threads=nt, **kw)
                b = hgsse.scan(ds, topo, top_k=top_k, annotate=False, device="cpu",
                               n_threads=nt, prune=False, **kw)
                assert_same(a, b)
    if k >= 3:
        a = hgsse.scan(ds, topo, top_k=5, annotate=False, device="cpu", min_complete=150)
        assert _pruned(a)


@pytest.mark.parametrize("nt", [1, 6])
def test_complete_case_table_gate_switches(nt):
    """Complete-case table checks are gated (off for 4096 prefixes after 256 checks that find
    < 1 % dead): alternating dense / sparse regions switch the gate off and on, so a dead
    prefix can be found partway through the combos that share it. The skipped rest of such a
    block must start at the current combo (the earlier ones were already scored)."""
    rng = np.random.default_rng(5)
    M, N = 260, 480
    dense = _codes("dense", M, N, 7)
    sparse = _codes("sparse", M, N, 8)
    region = (np.arange(N) // 80) % 2 == 1
    codes = np.where(region[None, :], sparse, dense).astype(np.int16)
    codes[rng.random((M, N)) < 0.08] = -1
    ds = hgsse.Dataset.from_numpy(codes, alphabet="DNA", reduction="onehot",
                                  missing="complete_case", min_maf=0.01)
    topo = Topology.window(4, 5)
    for kw in (dict(top_k=10**7), dict(top_k=20), dict(histogram=True, top_k=0)):
        a = hgsse.scan(ds, topo, annotate=False, device="cpu", n_threads=nt, **kw)
        b = hgsse.scan(ds, topo, annotate=False, device="cpu", n_threads=nt, prune=False, **kw)
        assert_same(a, b)
        assert _pruned(a)


# ---------------------------------------------------------------------------
# switches
# ---------------------------------------------------------------------------
def test_not_pruned_modes():
    """Other metrics and the simple path are never pruned (n_pruned = 0)."""
    X = _binary("sparse", 120, 16, 70)
    bits = core().BitMatrix(X)
    topo = Topology.window(3, 5)
    for kw in (dict(metric="parity"), dict(metric="coinfo"), dict(path="simple")):
        a = scan_bits(bits, 1, None, topo, device="cpu", top_k=5, **kw)
        assert a.extra["n_pruned"] == 0


@pytest.mark.gpu
def test_gpu_ignores_prune():
    X = _binary("sparse", 300, 30, 71)
    bits = core().BitMatrix(X)
    topo = Topology.window(3, 6)
    g1 = scan_bits(bits, 1, None, topo, device="cuda", top_k=10, prune=True)
    g0 = scan_bits(bits, 1, None, topo, device="cuda", top_k=10, prune=False)
    cp = scan_bits(bits, 1, None, topo, device="cpu", top_k=10)
    assert g1.extra["n_pruned"] == 0 and g0.extra["n_pruned"] == 0
    assert np.array_equal(g1.hits.rank, g0.hits.rank)
    assert np.array_equal(g1.hits.rank, cp.hits.rank)
    assert g1.extra["n_unidentifiable"] == cp.extra["n_unidentifiable"]
