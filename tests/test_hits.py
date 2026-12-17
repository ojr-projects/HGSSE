"""M4: annotated hits (spec §6 last bullet) and Arrow / Parquet / pandas export."""

import json
import math

import numpy as np
import pytest

import hgsse
from hgsse import calibrate as cal
from hgsse import hits as H
from hgsse import reference as R
from hgsse import synth as S
from hgsse.scan import HitArrays
from hgsse.topology import Topology

pytestmark = pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")


def onehot_ds(M=300, L=40, seed=0):
    codes, _ = S.dna_background(M, L, maf=(0.1, 0.5), rho=0.2, third_allele_rate=0.15,
                                seed=seed)
    ds = hgsse.Dataset.from_numpy(codes, alphabet="DNA", reduction="onehot", min_maf=0.08,
                                  compact=False)
    assert 0 < ds.col_valid.sum() < ds.n_cols
    return ds


def ld_ds(M=400, L=80, seed=0, **kw):
    X, _ = S.binary_ld(M, L, rho=0.4, seed=seed, **kw)
    return hgsse.Dataset.from_numpy(X)


# ---------------------------------------------------------------------------
# Annotation values
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("make,topo", [
    (lambda: ld_ds(), Topology.window(3, 6)),
    (lambda: ld_ds(M=200, L=30, seed=2), Topology.window(5, 7)),
    (lambda: onehot_ds(), Topology.window(2, 4)),
    (lambda: onehot_ds(M=250, L=25, seed=3), Topology.split((2, 1), inner_w=3, gap_min=2,
                                                            gap_max=6)),
])
def test_annotation_matches_oracle(make, topo):
    ds = make()
    res = hgsse.scan(ds, topo, top_k=40, histogram=True)
    h = res.hits
    assert isinstance(h, H.Hits) and isinstance(h, HitArrays)
    X = ds.unpack()
    k = topo.k
    assert h.table.shape == (len(h), 1 << k)
    for i in range(len(h)):
        cols = [int(c) for c in h.columns[i]]
        t = R.cell_table(X, cols)
        np.testing.assert_array_equal(h.table[i], t)
        g = R.g2(t)
        assert math.isclose(h.g2[i], g.g2, rel_tol=1e-9, abs_tol=1e-9 * ds.M)
        assert math.isclose(h.score[i], h.g2[i], rel_tol=0, abs_tol=0)  # same function
        assert math.isclose(h.delta[i], g.delta, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(h.z[i], g.z, rel_tol=1e-9, abs_tol=1e-9)
        assert bool(h.unidentifiable[i]) == g.unidentifiable
        assert math.isclose(h.coinfo[i], R.coinfo(t), rel_tol=1e-9, abs_tol=1e-12)
        assert math.isclose(h.parity[i], R.parity(t), rel_tol=1e-12, abs_tol=1e-15)
        assert math.isclose(h.log10_p[i], R.asymptotic_log10_p(g.g2), rel_tol=1e-9,
                            abs_tol=1e-12)
        assert math.isclose(h.log10_p_exact[i], R.exact_log10_p(t), rel_tol=1e-9,
                            abs_tol=1e-12)
        loci = h.loci[i]
        np.testing.assert_array_equal(h.orig_pos[i], ds.orig_pos[loci])
        np.testing.assert_array_equal(h.channel[i], h.columns[i] % ds.c)
        assert list(h.label[i]) == [ds.column_label(c) for c in cols]
    n = res.n_evaluated
    np.testing.assert_allclose(h.log10_p_bonf, np.minimum(h.log10_p + math.log10(n), 0))
    np.testing.assert_allclose(h.log10_p_exact_bonf,
                               np.minimum(h.log10_p_exact + math.log10(n), 0))
    assert res.lambda_gc is not None and "log10_p_gc" in h.data


def test_bh_over_retained_tail_vs_full_bh():
    ds = ld_ds(M=300, L=60, seed=5)
    topo = Topology.window(3, 5)
    full = hgsse.scan(ds, topo, top_k=topo.count(ds.L), exact_p=False)
    assert len(full.hits) == full.n_evaluated
    p_all = 10.0 ** full.hits.log10_p
    q_full = cal.bh_adjust(p_all)
    # all retained: exact everywhere
    assert full.hits.bh_exact.all()
    np.testing.assert_allclose(10.0 ** full.hits.log10_q_bh, q_full, rtol=1e-9, atol=1e-300)
    by_rank = dict(zip(full.hits.rank.tolist(), q_full))
    for top_k in (1, 10, 200):
        part = hgsse.scan(ds, topo, top_k=top_k, exact_p=False)
        q_true = np.array([by_rank[r] for r in part.hits.rank.tolist()])
        q_part = 10.0 ** part.hits.log10_q_bh
        ex = part.hits.bh_exact
        np.testing.assert_allclose(q_part[ex], q_true[ex], rtol=1e-9)
        assert np.all(q_part >= q_true * (1 - 1e-9))  # always a valid upper bound


def test_bh_tail_with_signal_is_exact_for_strong_hits():
    X, _ = S.binary_ld(1000, 120, rho=0.3, maf=(0.3, 0.5), seed=1)
    for j, loci in enumerate([(10, 12, 15), (50, 51, 54), (90, 93, 95)]):
        X, _ = S.plant_xor(X, loci, 0.4, rng=j, eps_mode="added")
    ds = hgsse.Dataset.from_numpy(X)
    res = hgsse.scan(ds, Topology.window(3, 6), top_k=100)
    h = res.hits
    assert h.bh_exact[:3].all() and (h.log10_q_bh[:3] < -5).all()


def test_coinfo_scan_bh_flags_upper_bounds_and_aliases():
    ds = ld_ds(M=300, L=40)
    r1 = hgsse.scan(ds, Topology.window(3, 5), metric="interaction_info", top_k=20)
    r2 = hgsse.scan(ds, Topology.window(3, 5), metric="coinfo", top_k=20)
    assert r1.metric == "coinfo"
    np.testing.assert_array_equal(r1.hits.rank, r2.hits.rank)
    assert not r1.hits.bh_exact.any()          # retained set is not a p-value prefix
    assert r1.lambda_gc is None
    r3 = hgsse.scan(ds, Topology.window(3, 5), metric="walsh_parity", top_k=5)
    assert r3.metric == "parity"


def test_raw_scan_bits_unchanged_and_annotate_false():
    ds = ld_ds()
    raw = hgsse.scan(ds, Topology.window(3, 6), top_k=10, annotate=False)
    assert type(raw.hits) is HitArrays
    ann = hgsse.scan(ds, Topology.window(3, 6), top_k=10)
    np.testing.assert_array_equal(raw.hits.rank, ann.hits.rank)
    np.testing.assert_array_equal(raw.hits.score, ann.hits.score)
    assert ann.hits.to_list() == raw.hits.to_list()
    with pytest.raises(TypeError):
        raw.to_arrow()


def test_large_top_k_annotation_is_fast():
    import time
    ds = ld_ds(M=1000, L=1000, seed=4)
    t0 = time.perf_counter()
    res = hgsse.scan(ds, Topology.window(4, 10), top_k=50_000)
    assert len(res.hits) == 50_000
    assert time.perf_counter() - t0 < 30
    assert np.isfinite(res.hits.log10_p_exact).all()


def test_lambda_gc_matches_brute_force_median():
    ds = ld_ds(M=600, L=150, seed=7, maf=(0.2, 0.5))
    topo = Topology.window(3, 6)
    res = hgsse.scan(ds, topo, top_k=topo.count(ds.L), histogram=True, exact_p=False)
    g = res.hits.g2[~res.hits.unidentifiable]
    lam_true = np.median(g) / cal.CHI2_1_MEDIAN
    assert res.extra["n_unidentifiable"] == int(res.hits.unidentifiable.sum())
    assert abs(res.lambda_gc - lam_true) < 0.02 * lam_true
    assert hgsse.scan(ds, topo, top_k=1).lambda_gc is None


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def _scan_for_export(tmp_path):
    ds = onehot_ds(M=300, L=30, seed=9)
    res = hgsse.scan(ds, Topology.window(3, 4), top_k=60, local_null=dict(min_count=50))
    return ds, res


def test_parquet_round_trip(tmp_path):
    pa = pytest.importorskip("pyarrow")
    ds, res = _scan_for_export(tmp_path)
    path = tmp_path / "hits.parquet"
    res.to_parquet(path)
    tbl, meta = H.read_parquet(path)
    h = res.hits
    assert tbl.num_rows == len(h)
    assert tbl.column_names == h.column_names
    for name in h.column_names:
        got = tbl.column(name).to_pylist()
        exp = np.asarray(h[name])
        if exp.ndim == 2:
            assert got == exp.tolist(), name
        elif exp.dtype.kind == "f":
            np.testing.assert_array_equal(np.array(got, dtype=float), exp)
        else:
            assert got == exp.tolist(), name
    assert meta == json.loads(json.dumps(h.meta))
    assert meta["n_evaluated"] == res.n_evaluated
    assert meta["n_skipped_invalid"] == res.n_skipped_invalid
    assert meta["metric"] == "g2" and meta["k"] == 3
    assert meta["topology"]["builder"] == "window"
    assert meta["topology"]["params"] == {"k": 3, "W": 4, "g_max": None}
    assert meta["dataset"]["M"] == ds.M and meta["dataset"]["reduction"] == "onehot"
    assert math.isclose(meta["lambda_gc"], res.lambda_gc)
    assert meta["versions"]["hgsse"] == hgsse.__version__
    assert meta["local_null"]["region_size"] == res.local_null.region_size
    assert len(meta["histogram"]) == 582
    # the Arrow table carries the same metadata
    arrow = res.to_arrow()
    assert isinstance(arrow, pa.Table)
    assert json.loads(arrow.schema.metadata[b"hgsse"]) == meta


def test_parquet_empty_hits(tmp_path):
    ds = ld_ds(M=200, L=20)
    res = hgsse.scan(ds, Topology.window(3, 4), top_k=0)
    res.to_parquet(tmp_path / "e.parquet")
    tbl, meta = H.read_parquet(tmp_path / "e.parquet")
    assert tbl.num_rows == 0 and meta["n_hits"] == 0


def test_to_pandas(tmp_path):
    pd = pytest.importorskip("pandas")
    ds, res = _scan_for_export(tmp_path)
    df = res.to_pandas()
    assert isinstance(df, pd.DataFrame) and len(df) == len(res.hits)
    assert df.attrs["hgsse"]["metric"] == "g2"
