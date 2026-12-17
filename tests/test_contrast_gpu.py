"""M9: group contrast on the CUDA engine against the CPU engine.

Identity gate: hits (ranks, loci, columns, bit-identical scores), n_evaluated,
n_skipped_invalid and n_unidentifiable (fewer than two informative groups) equal the CPU's
for k = 2..6, two and several groups, with and without strata (left-out strata included),
window / split topologies, c = 1 and onehot with invalid columns, min_score and forced
overflow. Every GPU scan runs with debug_verify: the host then checks every survivor's
screen value against the CPU's g2_contrast and g2_sum and the number of informative cells.
"""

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

SMALL = dict(initial_batch=1500, capacity=1, block_threads=32, target_launch_seconds=1e-5)


def gpu(bits, c, cv, topo, cs, **kw):
    from hgsse.scan_cuda import scan_bits_cuda
    kw.setdefault("debug_verify", True)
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


@pytest.mark.parametrize("k,W", [(2, 8), (3, 6), (4, 5), (5, 5), (6, 6)])
@pytest.mark.parametrize("design", ["two", "three", "two_strata"])
def test_cuda_matches_cpu(k, W, design):
    rng = np.random.default_rng(10 * k + len(design))
    X, groups, _ = S.binary_groups_blocks([700, 260, 140], 10, k,
                                          theta=np.array([0.0, 2.0, -1.0]), pair_sd=0.3,
                                          group_maf_shift=0.4, seed=k)
    ds = hgsse.Dataset.from_numpy(X)
    M = ds.M
    strata = None
    if design == "two":
        lab = (groups > 0).astype(int)
    elif design == "three":
        lab = groups
    else:
        lab = (groups > 0).astype(int)
        strata = rng.integers(0, 3, M)
        strata[rng.choice(M, 15, replace=False)] = 3        # tiny stratum: left out
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cs = build_contrast(lab, ds.bits, strata=strata,
                            min_stratum_size=None if strata is None else 20)
    topo = Topology.window(k, W)
    for top_k in (1, 7, 40):
        a = gpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=top_k)
        b = cpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=top_k)
        assert_same(a, b)
    a = gpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=50, **SMALL)
    b = cpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=50)
    assert_same(a, b)
    ms = float(np.quantile(b.hits.score, 0.5)) if len(b.hits) else 1.0
    a = gpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=10 ** 6, min_score=ms)
    b = cpu(ds.bits, 1, ds.col_valid, topo, cs, top_k=10 ** 6, min_score=ms)
    assert_same(a, b)


def test_cuda_matches_cpu_onehot_split_untestable():
    """Onehot with invalid columns, a split topology, and many untestable candidates (a
    group with rare variants: tables unidentifiable in that group)."""
    rng = np.random.default_rng(3)
    codes = S.dna_background(900, 30, maf=(0.02, 0.5), seed=3)[0]
    ds = hgsse.Dataset.from_numpy(codes, alphabet="DNA", reduction="onehot", min_maf=0.03,
                                  compact=False)
    lab = np.where(rng.random(900) < 0.06, "small", "big")
    cs = build_contrast(lab, ds.bits)
    for topo in (Topology.window(3, 3), Topology.split((2, 1), inner_w=2, gap_min=2,
                                                       gap_max=6)):
        a = gpu(ds.bits, 4, ds.col_valid, topo, cs, top_k=25)
        b = cpu(ds.bits, 4, ds.col_valid, topo, cs, top_k=25)
        assert_same(a, b)
        assert b.extra["n_unidentifiable"] > 0


def test_scan_api_devices_agree_and_auto():
    X, groups, _ = S.binary_groups_blocks([1500, 400], 40, 3, theta=np.array([0.0, 2.5]),
                                          seed=9)
    ds = hgsse.Dataset.from_numpy(X)
    topo = Topology.window(3, 8)
    a = hgsse.scan(ds, topo, contrast=groups, top_k=20, device="cuda")
    b = hgsse.scan(ds, topo, contrast=groups, top_k=20, device="cpu")
    np.testing.assert_array_equal(a.hits.rank, b.hits.rank)
    np.testing.assert_array_equal(a.hits.score, b.hits.score)
    np.testing.assert_array_equal(a.hits.log10_p_exact, b.hits.log10_p_exact)
    assert a.device == "cuda" and a.n_unidentifiable == b.n_unidentifiable
    with pytest.raises(NotImplementedError):
        hgsse.scan(ds, topo, contrast=groups, histogram=True, device="cuda")
    import warnings
    from hgsse.scan import DeviceFallbackWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeviceFallbackWarning)
        r = hgsse.scan(ds, topo, contrast=groups, histogram=True, device="auto")
    assert r.device == "cpu"
