"""M9c: the GPU contrast screen (certified contrast bound, ordered host rescoring).

Gate A1 (identity): GPU and CPU contrast scans return identical hits (ranks, loci, columns,
bit-identical exact scores, order) and counters on a randomized design over k = 2..6, 2-4
groups, with and without strata, including unidentifiable tables (rare variants) and strata
left out for lack of a group; with the ordered rescoring active (no debug_verify) and with
debug_verify (every survivor's bounds checked against the CPU's g2_contrast, g2_sum and
g2_het), and with debug_screen_all (every candidate's bounds checked). Adversarial ties:
duplicated and near-duplicated columns put exact ties and near-ties on the top-K boundary.
"""

import warnings

import numpy as np
import pytest

import hgsse
from hgsse import synth as S
from hgsse.contrast import build_contrast
from hgsse.scan import scan_bits
from hgsse.topology import Topology

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")]


def _cuda_ok():
    from hgsse.scan_cuda import cuda_usable
    return cuda_usable()


if not _cuda_ok():  # pragma: no cover
    pytestmark.append(pytest.mark.skip(reason="no CUDA device"))


def gpu(bits, c, cv, topo, cs, **kw):
    from hgsse.scan_cuda import scan_bits_cuda
    return scan_bits_cuda(bits, c, cv, topo, sample_strata=cs, strata_score="contrast", **kw)


def cpu(bits, c, cv, topo, cs, **kw):
    return scan_bits(bits, c, cv, topo, sample_strata=cs, strata_score="contrast",
                     device="cpu", **kw)


def assert_same(a, b):
    np.testing.assert_array_equal(a.hits.rank, b.hits.rank)
    np.testing.assert_array_equal(a.hits.loci, b.hits.loci)
    np.testing.assert_array_equal(a.hits.columns, b.hits.columns)
    np.testing.assert_array_equal(a.hits.score, b.hits.score)  # bit-identical doubles
    assert a.n_evaluated == b.n_evaluated
    assert a.n_skipped_invalid == b.n_skipped_invalid
    assert a.extra["n_unidentifiable"] == b.extra["n_unidentifiable"]


W_BY_K = {2: 10, 3: 6, 4: 5, 5: 6, 6: 6}


def _design(k, G, stratified, seed):
    rng = np.random.default_rng(seed)
    sizes = [int(x) for x in rng.integers(150, 600, G)]
    theta = np.zeros(G)
    theta[rng.integers(0, G)] = rng.uniform(1.5, 3.0)
    X, groups, _ = S.binary_groups_blocks(sizes, 8, k, theta=theta, pair_sd=0.4,
                                          group_maf_shift=0.4, maf=(0.03, 0.5), seed=seed)
    M = X.shape[0]
    strata = None
    if stratified:
        strata = rng.integers(0, 3, M)
        # a small extra stratum (some group lacks >= 20 samples there): left out
        strata[rng.choice(M, 25, replace=False)] = 3
    return hgsse.Dataset.from_numpy(X), groups, strata


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("G", [2, 3, 4])
@pytest.mark.parametrize("stratified", [False, True])
def test_randomized_identity(k, G, stratified):
    ds, groups, strata = _design(k, G, stratified, seed=100 * k + 10 * G + stratified)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cs = build_contrast(groups, ds.bits, strata=strata,
                            min_stratum_size=None if strata is None else 20)
    topo = Topology.window(k, W_BY_K[k])
    small = dict(initial_batch=700, block_threads=32, target_launch_seconds=1e-5)
    for top_k, kw in ((1, {}), (15, {}), (60, small), (15, dict(small, capacity=1))):
        b = cpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=top_k)
        a = gpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=top_k, **kw)      # ordered rescoring
        assert_same(a, b)
        a = gpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=top_k, debug_verify=True, **kw)
        assert_same(a, b)
    if len(b.hits):
        ms = float(np.quantile(b.hits.score, 0.3))
        b = cpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=10 ** 6, min_score=ms)
        a = gpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=10 ** 6, min_score=ms, **small)
        assert_same(a, b)


@pytest.mark.parametrize("k", [2, 3, 4, 6])
@pytest.mark.parametrize("stratified", [False, True])
def test_every_candidate_bound_certified(k, stratified):
    """debug_screen_all + debug_verify: every candidate is a survivor and its screen value,
    g2_sum bound and stage-1 primal bound are checked against the CPU (sparse and dense
    tables, unidentifiable cells, three groups)."""
    ds, groups, strata = _design(k, 3, stratified, seed=7 + k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cs = build_contrast(groups, ds.bits, strata=strata,
                            min_stratum_size=None if strata is None else 20)
    topo = Topology.window(k, W_BY_K[k])
    a = gpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=10, debug_verify=True,
            debug_screen_all=True)
    b = cpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=10)
    assert_same(a, b)
    assert a.extra["cuda_stats"]["n_verified"] >= a.n_evaluated


def _tied_dataset(k, n_dup, seed, stratified):
    """Columns 0..L0-1 random; then n_dup exact copies of a block of columns and n_dup
    copies with one sample flipped (near-ties): many candidates share or nearly share the
    top contrast score."""
    rng = np.random.default_rng(seed)
    M = 900
    groups = rng.integers(0, 2, M)
    L0 = 12
    X = (rng.random((M, L0)) < rng.uniform(0.2, 0.5, L0)).astype(np.uint8)
    # a block with a group-specific k-way term: parity of k columns in group 1
    base = (rng.random((M, k)) < 0.5).astype(np.uint8)
    sel = groups == 1
    flip = (base[sel].sum(axis=1) % 2 == 1) & (rng.random(sel.sum()) < 0.5)
    idx = np.flatnonzero(sel)[flip]
    base[idx, 0] ^= 1
    blocks = [X]
    for d in range(n_dup):
        blk = base.copy()
        if d % 2 == 1:
            blk[rng.integers(0, M), rng.integers(0, k)] ^= 1   # near-tie
        blocks.append(blk)
        blocks.append((rng.random((M, 2)) < 0.4).astype(np.uint8))  # spacer
    Xf = np.concatenate(blocks, axis=1)
    strata = rng.integers(0, 2, M) if stratified else None
    return hgsse.Dataset.from_numpy(Xf), groups, strata


@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("stratified", [False, True])
def test_adversarial_ties_at_topk_boundary(k, stratified):
    ds, groups, strata = _tied_dataset(k, 8, seed=k, stratified=stratified)
    cs = build_contrast(groups, ds.bits, strata=strata)
    topo = Topology.window(k, k + 3)
    full = cpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=10 ** 6)
    sc = np.asarray(full.hits.score)
    # top_k values that cut through groups of tied / near-tied scores
    _, first = np.unique(-sc, return_index=True)
    cuts = sorted({int(i) + 1 for i in first[:12]} | {3, 5})
    ties = int(np.sum(sc[:-1] == sc[1:]))
    assert ties > 0  # the design does produce exact ties
    for top_k in cuts:
        for kw in ({}, dict(initial_batch=300, block_threads=32, target_launch_seconds=1e-5),
                   dict(capacity=1, block_threads=32)):
            b = cpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=top_k)
            a = gpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=top_k, **kw)
            assert_same(a, b)
            a = gpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=top_k, margin=0.0, **kw)
            assert_same(a, b)
        b = cpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=10 ** 6, min_score=float(sc[top_k - 1]))
        a = gpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=10 ** 6, min_score=float(sc[top_k - 1]))
        assert_same(a, b)


def test_ordered_rescoring_skips_and_counts():
    """On an ordinary scan the host rescoring stops early (n_rescore_skipped > 0) and the
    kernel screen keeps survivors after the first launch close to top_k."""
    rng = np.random.default_rng(1)
    M, L = 2048, 400
    X = (rng.random((M, L)) < rng.uniform(0.1, 0.5, L)).astype(np.uint8)
    ds = hgsse.Dataset.from_numpy(X)
    cs = build_contrast(rng.integers(0, 2, M), ds.bits)
    topo = Topology.window(3, 20)
    a = gpu(ds.bits, 1, None, topo, cs, top_k=50)
    b = cpu(ds.bits, 1, None, topo, cs, top_k=50)
    assert_same(a, b)
    st = a.extra["cuda_stats"]
    assert st["n_rescore_skipped"] > 0
    assert st["n_rescore_skipped"] < st["n_survivors"]
