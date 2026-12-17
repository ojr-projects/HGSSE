"""M7.3: complete-case counting (spec §16.5, ``missing="complete_case"``; oracle + CPU).

Oracle identities (counting identity against direct enumeration, no-missing reduction,
strata additivity); the C++ tables and statistics against the oracle; the CPU scan against
the brute-force complete-case scans over the decision's matrix (no strata / 2 / 4 strata,
k = 2..4 in full and k = 5-6 as smoke tests, both scan paths, window and split, c = 1 and
onehot, random and structured missingness incl. block deletions, loci with no missing,
samples missing everywhere); no missing data -> identical to the ordinary scan; data model;
Python API; the statistical property (block deletions tied to a latent group inflate the
imputing policies, complete-case is calibrated and keeps power) and the documented limit
(missingness depending jointly on all k residues creates a k-way term; per-site or
fewer-than-k joint missingness does not).
"""

import math

import numpy as np
import pytest

import hgsse
from hgsse import reference as R
from hgsse import synth as S
from hgsse._native import core
from hgsse.topology import Topology

DNA = np.array(list("ACGT"))


def _close(a, b, rel=1e-9, abs_=1e-9):
    a, b = float(a), float(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))


# ---------------------------------------------------------------------------
# Data generators
# ---------------------------------------------------------------------------
def _dna_codes(M, N, seed, maf=(0.05, 0.5)):
    codes, _ = S.dna_background(M, N, maf=maf, seed=seed)
    return np.asarray(codes, dtype=np.int16)


def _missing_random(M, N, rate, rng):
    return rng.random((M, N)) < rate


def _missing_blocks(M, N, rng, n_blocks=4, frac=0.25, width=(2, 6)):
    """Block deletions: each block deletes a contiguous run of columns in a random subset
    of samples (structured, correlated across sites)."""
    miss = np.zeros((M, N), dtype=bool)
    for _ in range(n_blocks):
        w = int(rng.integers(width[0], width[1] + 1))
        a = int(rng.integers(0, max(1, N - w)))
        rows = rng.random(M) < frac
        miss[np.ix_(rows, np.arange(a, min(N, a + w)))] = True
    return miss


def _apply(codes, miss, *, clean_loci=(), dead_rows=()):
    seq = codes.copy()
    miss = miss.copy()
    for l in clean_loci:
        miss[:, l] = False            # loci with no missing data
    for r in dead_rows:
        miss[r, :] = True             # samples missing everywhere
    seq[miss] = -1
    return seq


def _cc_ds(seq, reduction="major_minor", **kw):
    kw.setdefault("min_maf", 0.05)
    return hgsse.Dataset.from_numpy(seq, alphabet="DNA", reduction=reduction,
                                    missing="complete_case", **kw)


# ---------------------------------------------------------------------------
# Oracle identities
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("c", [1, 3])
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_oracle_counting_identity(k, c):
    """N(T) by direct AND of values and presences, Möbius-inverted, equals the table of the
    complete rows; N(0) = m_complete."""
    rng = np.random.default_rng(10 * k + c)
    M, L = 90, 7
    P = (rng.random((M, L)) < 0.75).astype(np.uint8)
    P[:, 2] = 1
    X = (rng.random((M, L * c)) < 0.4).astype(np.uint8) & np.repeat(P, c, axis=1)
    for _ in range(6):
        loci = np.sort(rng.choice(L, size=k, replace=False))
        cols = [int(l) * c + int(rng.integers(0, c)) for l in loci]
        n = R.and_monomials_complete_case(X, P, cols, c)
        t = R.complete_case_table(X, P, cols, c)
        np.testing.assert_array_equal(R.mobius_superset(n), t)
        assert n[0] == t.sum() == R.m_complete(P, loci)
        # equivalent form: counts within the all-present mask
        rows = R.complete_mask(P, loci)
        np.testing.assert_array_equal(n, R.and_monomials(X[rows], cols))


def test_oracle_no_missing_reduces_exactly():
    rng = np.random.default_rng(1)
    X = (rng.random((120, 10)) < 0.35).astype(np.uint8)
    P = np.ones((120, 10), np.uint8)
    for k in (2, 3, 4):
        cols = list(range(k))
        np.testing.assert_array_equal(R.complete_case_table(X, P, cols), R.cell_table(X, cols))
        np.testing.assert_array_equal(R.and_monomials_complete_case(X, P, cols),
                                      R.and_monomials(X, cols))
    topo = R.window(3, 4)
    a = R.brute_force_scan(X, topo, top_k=40, histogram=True)
    b = R.brute_force_scan_complete_case(X, P, topo, top_k=40, histogram=True)
    assert a.hits == b.hits and a.n_evaluated == b.n_evaluated
    np.testing.assert_array_equal(a.histogram, b.histogram)
    assert a.extra["n_unidentifiable"] == b.extra["n_unidentifiable"]
    labels = rng.integers(0, 3, 120)
    a = R.brute_force_scan_stratified(X, topo, labels, top_k=40, histogram=True,
                                      min_stratum_size=10)
    b = R.brute_force_scan_stratified_complete_case(X, P, topo, labels, top_k=40,
                                                    histogram=True, min_stratum_size=10)
    assert a.hits == b.hits
    np.testing.assert_array_equal(a.histogram, b.histogram)


def test_oracle_strata_add_up_and_floor():
    rng = np.random.default_rng(2)
    M, L = 100, 6
    P = (rng.random((M, L)) < 0.7).astype(np.uint8)
    X = (rng.random((M, L)) < 0.5).astype(np.uint8) & P
    labels = rng.integers(0, 4, M)
    cols = [0, 2, 5]
    st = R.complete_case_stratum_tables(X, P, cols, labels, n_strata=4)
    np.testing.assert_array_equal(st.sum(axis=0), R.complete_case_table(X, P, cols))
    t = R.complete_case_table(X, P, cols)
    g = R.g2(t)
    assert R.complete_case_g2(t, 1) == g
    floor = R.complete_case_g2(t, int(t.sum()) + 1)
    assert floor.unidentifiable and floor.g2 == 0.0 and floor.z == 0.0
    # with values present but X > P the oracle refuses
    Xbad = X.copy()
    Xbad[P == 0] = 1
    with pytest.raises(ValueError, match="missing"):
        R.complete_case_table(Xbad, P, cols)


# ---------------------------------------------------------------------------
# C++ tables, statistics and annotation against the oracle
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("reduction", ["major_minor", "onehot"])
def test_cpp_tables_and_annotation_match_oracle(reduction):
    rng = np.random.default_rng(3)
    codes = _dna_codes(400, 14, seed=3)
    miss = _missing_random(400, 14, 0.12, rng) | _missing_blocks(400, 14, rng)
    ds = _cc_ds(_apply(codes, miss, clean_loci=(0,), dead_rows=(5, 6)), reduction)
    X, P, c = ds.unpack(), ds.unpack_presence(), ds.c
    core().validate_presence(ds.bits, ds.presence, c)
    cand = []
    for k in range(1, 7):
        for _ in range(8):
            loci = np.sort(rng.choice(ds.L, size=k, replace=False))
            cand.append([int(l) * c + int(rng.integers(0, c)) for l in loci])
    for cols in cand:
        np.testing.assert_array_equal(
            core().cell_table_cc(ds.bits, ds.presence, c, np.array(cols, np.int64)),
            R.complete_case_table(X, P, cols, c))
        np.testing.assert_array_equal(
            core().and_monomials_cc(ds.bits, ds.presence, c, np.array(cols, np.int64)),
            R.and_monomials_complete_case(X, P, cols, c))
    for k in (2, 3, 4, 5, 6):
        rows = [cc for cc in cand if len(cc) == k]
        for mc in (1, 150):
            a = core().annotate_columns_cc(ds.bits, ds.presence, c, np.array(rows, np.int64),
                                           mc, True, 2)
            for i, cols in enumerate(rows):
                t = R.complete_case_table(X, P, cols, c)
                np.testing.assert_array_equal(a["table"][i], t)
                assert a["m_complete"][i] == t.sum()
                r = R.complete_case_g2(t, mc)
                assert bool(a["unidentifiable"][i]) == r.unidentifiable
                assert _close(a["g2"][i], r.g2) and _close(a["z"][i], r.z)
                assert _close(a["delta"][i], r.delta)
                if not r.unidentifiable:
                    assert _close(a["log10_p_exact"][i], R.exact_log10_p(t), 1e-7, 1e-9)
                else:
                    assert a["log10_p_exact"][i] == 0.0


def test_cpp_validate_presence_rejects():
    X = np.zeros((70, 4), np.uint8)
    X[3, 1] = 1
    P = np.ones((70, 4), np.uint8)
    P[3, 1] = 0
    with pytest.raises(ValueError, match="missing"):
        core().validate_presence(core().BitMatrix(X), core().BitMatrix(P), 1)
    with pytest.raises(ValueError, match="one column per locus"):
        core().validate_presence(core().BitMatrix(X), core().BitMatrix(P[:, :2]), 1)


def test_cpp_stratified_cc_tables_match_oracle():
    rng = np.random.default_rng(4)
    codes = _dna_codes(300, 10, seed=4)
    miss = _missing_blocks(300, 10, rng, n_blocks=5, frac=0.3)
    ds = _cc_ds(_apply(codes, miss), "onehot")
    X, P, c = ds.unpack(), ds.unpack_presence(), ds.c
    labels = rng.integers(0, 4, 300).astype(np.int32)
    sb = core().stratify_bits(ds.bits, labels, 4, 0, 1)
    sp = core().stratify_bits(ds.presence, labels, 4, 0, 1)
    for _ in range(30):
        k = int(rng.integers(2, 5))
        loci = np.sort(rng.choice(ds.L, size=k, replace=False))
        cols = np.array([int(l) * c + int(rng.integers(0, c)) for l in loci], np.int64)
        np.testing.assert_array_equal(
            core().cell_tables_stratified_cc(sb, sp, c, cols, True),
            R.complete_case_stratum_tables(X, P, list(cols), labels, c, 4))


# ---------------------------------------------------------------------------
# Scan against the brute-force oracles (decision 4 matrix)
# ---------------------------------------------------------------------------
def _assert_hits_match(res, ref_all, top_k, rtol=1e-9, atol=1e-9):
    """Same hit set and order as the oracle up to ties within tolerance (the stratified
    statistic agrees to ~1e-12, which can swap near-ties)."""
    got = res.hits.to_list()
    exp = ref_all[:top_k]
    assert len(got) == len(exp)
    by_rank = {h.rank: h for h in ref_all}
    for rk, l, c, sc in got:
        h = by_rank[rk]
        assert l == h.loci and c == h.columns
        assert _close(sc, h.score, rtol, atol)
    if [g[0] for g in got] == [e.rank for e in exp]:
        return
    for g, e in zip(got, exp):
        assert _close(g[3], e.score, rtol, atol), (g, e)


def _check(ds, topo_native, topo_ref, *, labels=None, n_strata=None, mss=10, top_k=15,
           min_complete=None, paths=("fast", "simple"), min_score=None):
    X, P, c = ds.unpack(), ds.unpack_presence(), ds.c
    if labels is None:
        ref = R.brute_force_scan_complete_case(
            X, P, topo_ref, top_k=10**9, c=c, col_valid=ds.col_valid, histogram=True,
            min_score=min_score, min_complete=1 if min_complete is None else min_complete)
    else:
        ref = R.brute_force_scan_stratified_complete_case(
            X, P, topo_ref, labels, top_k=10**9, c=c, col_valid=ds.col_valid,
            histogram=True, n_strata=n_strata, min_stratum_size=mss, min_score=min_score)
    outs = []
    for path in paths:
        for hist, nt in ((True, 1), (False, 3), (False, 1)):
            kw = dict(strata=labels, min_stratum_size=mss) if labels is not None else {}
            if min_complete is not None:
                kw["min_complete"] = min_complete
            r = hgsse.scan(ds, topo_native, top_k=top_k, histogram=hist, path=path,
                           n_threads=nt, annotate=False, min_score=min_score, **kw)
            assert r.n_evaluated == ref.n_evaluated
            assert r.n_skipped_invalid == ref.n_skipped_invalid
            assert r.n_evaluated + r.n_skipped_invalid == topo_native.count(ds.L, ds.c)
            assert r.n_unidentifiable == ref.extra["n_unidentifiable"]
            _assert_hits_match(r, ref.hits, top_k)
            if hist:
                np.testing.assert_array_equal(r.histogram, ref.histogram)
            outs.append(r)
    for r in outs[1:]:   # identical across paths, threads and histogram on/off
        np.testing.assert_array_equal(r.hits.rank, outs[0].hits.rank)
        np.testing.assert_array_equal(r.hits.score, outs[0].hits.score)
    return outs[0]


def _matrix_ds(kind, reduction, seed):
    rng = np.random.default_rng(seed)
    M, N = (220, 16) if reduction == "major_minor" else (180, 9)
    codes = _dna_codes(M, N, seed=seed)
    if kind == "random":
        miss = _missing_random(M, N, 0.15, rng)
    elif kind == "blocks":
        miss = _missing_blocks(M, N, rng, n_blocks=5, frac=0.3)
    else:  # mixed, with clean loci and dead rows
        miss = _missing_random(M, N, 0.05, rng) | _missing_blocks(M, N, rng)
    return _cc_ds(_apply(codes, miss, clean_loci=(1, 4), dead_rows=(0, 7)), reduction,
                  compact=False), rng


@pytest.mark.parametrize("n_strata", [None, 2, 4])
@pytest.mark.parametrize("kind", ["random", "blocks", "mixed"])
@pytest.mark.parametrize("k", [2, 3, 4])
def test_scan_matches_oracle_window_c1(k, kind, n_strata):
    ds, rng = _matrix_ds(kind, "major_minor", 100 * k + len(kind))
    W = {2: 5, 3: 4, 4: 5}[k]
    labels = None if n_strata is None else rng.integers(0, n_strata, ds.M)
    _check(ds, Topology.window(k, W), R.window(k, W), labels=labels, n_strata=n_strata,
           mss=8)


@pytest.mark.parametrize("n_strata", [None, 2, 4])
@pytest.mark.parametrize("k", [2, 3])
def test_scan_matches_oracle_onehot(k, n_strata):
    ds, rng = _matrix_ds("mixed", "onehot", 7 + k)
    assert ds.c == 4 and "missing" not in ds.channel_labels
    W = 3
    labels = None if n_strata is None else rng.integers(0, n_strata, ds.M)
    _check(ds, Topology.window(k, W), R.window(k, W), labels=labels, n_strata=n_strata,
           mss=6, top_k=12)


@pytest.mark.parametrize("n_strata", [None, 2, 4])
def test_scan_matches_oracle_split(n_strata):
    ds, rng = _matrix_ds("blocks", "major_minor", 31)
    labels = None if n_strata is None else rng.integers(0, n_strata, ds.M)
    _check(ds, Topology.split((2, 2), inner_w=3, gap_min=2, gap_max=6),
           R.split((2, 2), inner_w=3, gap_min=2, gap_max=6), labels=labels,
           n_strata=n_strata, mss=8)
    _check(ds, Topology.split((2, 1), inner_w=3, gap_min=1, gap_max=5),
           R.split((2, 1), inner_w=3, gap_min=1, gap_max=5), labels=labels,
           n_strata=n_strata, mss=8, min_score=1.0, top_k=1000)


def test_scan_matches_oracle_onehot_k4_split():
    ds, _ = _matrix_ds("random", "onehot", 5)
    _check(ds, Topology.split((2, 2), inner_w=2, gap_min=1, gap_max=3),
           R.split((2, 2), inner_w=2, gap_min=1, gap_max=3), top_k=10, paths=("fast",))


@pytest.mark.parametrize("n_strata", [None, 3])
@pytest.mark.parametrize("k", [5, 6])
def test_scan_matches_oracle_smoke_k56(k, n_strata):
    rng = np.random.default_rng(50 + k)
    codes = _dna_codes(200, k + 3, seed=50 + k, maf=(0.3, 0.5))
    miss = _missing_random(200, k + 3, 0.05, rng) | _missing_blocks(200, k + 3, rng,
                                                                     n_blocks=2, frac=0.2)
    ds = _cc_ds(_apply(codes, miss), compact=False)
    labels = None if n_strata is None else rng.integers(0, n_strata, ds.M)
    _check(ds, Topology.window(k, k + 1), R.window(k, k + 1), labels=labels,
           n_strata=n_strata, mss=5, top_k=8)


def test_min_complete_floor_matches_oracle_and_counters():
    ds, _ = _matrix_ds("blocks", "major_minor", 77)
    topo = Topology.window(3, 4)
    for mc in (0, 150, 190, 10**6):
        r = _check(ds, topo, R.window(3, 4), min_complete=mc, top_k=10)
        assert r.n_evaluated + r.n_skipped_invalid == topo.count(ds.L, ds.c)
    r = hgsse.scan(ds, topo, top_k=5, min_complete=10**6, histogram=True)
    assert r.n_unidentifiable == r.n_evaluated and r.n_testable == 0
    assert np.all(r.hits.score == 0.0)


# ---------------------------------------------------------------------------
# No missing data: identical to the ordinary scan
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("reduction", ["major_minor", "onehot"])
def test_no_missing_equals_ordinary_scan(reduction):
    codes = _dna_codes(260, 14, seed=9)
    d0 = hgsse.Dataset.from_numpy(codes, alphabet="DNA", reduction=reduction)
    d1 = _cc_ds(codes, reduction)
    np.testing.assert_array_equal(d0.unpack(), d1.unpack())
    np.testing.assert_array_equal(d0.col_freq, d1.col_freq)
    np.testing.assert_array_equal(d0.col_valid, d1.col_valid)
    assert d1.unpack_presence().all()
    labels = np.random.default_rng(0).integers(0, 3, 260)
    topos = [Topology.window(3, 4), Topology.split((2, 1), inner_w=3, gap_min=2, gap_max=5)]
    if reduction == "major_minor":
        topos.append(Topology.window(4, 5))
    for topo in topos:
        for path in ("fast", "simple"):
            for kw in ({}, dict(strata=labels, min_stratum_size=10)):
                for hist in (False, True):
                    a = hgsse.scan(d0, topo, top_k=30, histogram=hist, path=path,
                                   local_null=dict(region_size=4) if hist else None, **kw)
                    b = hgsse.scan(d1, topo, top_k=30, histogram=hist, path=path,
                                   local_null=dict(region_size=4) if hist else None, **kw)
                    np.testing.assert_array_equal(a.hits.rank, b.hits.rank)
                    np.testing.assert_array_equal(a.hits.score, b.hits.score)
                    assert a.n_evaluated == b.n_evaluated
                    assert a.n_unidentifiable == b.n_unidentifiable
                    np.testing.assert_array_equal(a.hits.table, b.hits.table)
                    np.testing.assert_array_equal(a.hits.log10_p_exact, b.hits.log10_p_exact)
                    assert np.all(b.hits.m_complete == 260)
                    if hist:
                        np.testing.assert_array_equal(a.histogram, b.histogram)
                        np.testing.assert_array_equal(a.extra["strat_histogram"],
                                                      b.extra["strat_histogram"])


def test_bound_skipping_exact_with_per_candidate_counts():
    """Bounds are functions of the table only; skipping must not change any result when
    tables have different totals."""
    rng = np.random.default_rng(12)
    codes = _dna_codes(900, 80, seed=12)
    miss = _missing_blocks(900, 80, rng, n_blocks=20, frac=0.35, width=(3, 12))
    ds = _cc_ds(_apply(codes, miss))
    topo = Topology.window(3, 8)
    labels = rng.integers(0, 3, ds.M)
    for kw in ({}, dict(strata=labels), dict(strata=labels, strata_score="sum")):
        a = hgsse.scan(ds, topo, top_k=20, annotate=False, n_threads=1, **kw)
        b = hgsse.scan(ds, topo, top_k=20, annotate=False, histogram=True, **kw)
        c = hgsse.scan(ds, topo, top_k=20, annotate=False, path="simple", **kw)
        np.testing.assert_array_equal(a.hits.rank, b.hits.rank)
        np.testing.assert_array_equal(a.hits.score, b.hits.score)
        np.testing.assert_array_equal(a.hits.rank, c.hits.rank)
        np.testing.assert_array_equal(a.hits.score, c.hits.score)
        assert a.n_unidentifiable == b.n_unidentifiable
        assert a.extra["n_bound_skipped"] > a.n_evaluated // 3


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
def test_dataset_complete_case_model():
    rng = np.random.default_rng(5)
    M, N = 200, 12
    codes = _dna_codes(M, N, seed=5)
    miss = _missing_random(M, N, 0.2, rng)
    miss[:, 3] = rng.random(M) < 0.9           # a hopeless locus
    seq = _apply(codes, miss)
    chars = np.where(seq >= 0, DNA[np.clip(seq, 0, 3)], "-")
    for inp in (seq, chars):
        for red in ("major_minor", "onehot", "R/Y"):
            ds = _cc_ds(inp, red, compact=False)
            X, P = ds.unpack(), ds.unpack_presence()
            np.testing.assert_array_equal(P, (~miss).astype(np.uint8))
            np.testing.assert_array_equal(ds.n_present, (~miss).sum(axis=0))
            assert (X <= np.repeat(P, ds.c, axis=1)).all()      # value bits 0 where missing
            assert ds.presence.padding_is_zero() and ds.complete_case
            np.testing.assert_allclose(
                ds.col_freq, X.sum(axis=0) / np.repeat(ds.n_present, ds.c), atol=1e-15)
            if red == "onehot":
                assert ds.c == 4 and ds.channel_labels == tuple("ACGT")
                np.testing.assert_array_equal(X.reshape(M, N, 4).sum(axis=2), P)
            if red == "major_minor":  # major and minor over present samples only
                for l in range(N):
                    present = codes[~miss[:, l], l]
                    maj = np.argmax(np.bincount(present, minlength=4))
                    np.testing.assert_array_equal(X[~miss[:, l], l], present != maj)
            ok = (ds.col_freq >= 0.05 - 1e-12) & (ds.col_freq <= 0.95 + 1e-12)
            # M7.4 exact-complement dedup: of two valid channels of a locus that are
            # complements over its present samples, the more frequent one (tie: the
            # later) is invalid
            okr = ok.reshape(N, ds.c)
            for l in range(N):
                for a in range(ds.c):
                    for b in range(a + 1, ds.c):
                        xa, xb = X[:, l * ds.c + a], X[:, l * ds.c + b]
                        if okr[l, a] and okr[l, b] and np.array_equal(xa + xb, P[:, l]):
                            okr[l, b if xb.sum() >= xa.sum() else a] = False
            np.testing.assert_array_equal(ds.col_valid.astype(bool), okr.reshape(-1))
    # max_missing (optional): drop hopeless loci, impute nothing
    ds = _cc_ds(seq, compact=False, max_missing=0.5)
    assert not ds.col_valid[3] and ds.col_valid.reshape(-1)[[0, 1, 2]].any()
    np.testing.assert_array_equal(ds.unpack_presence(), (~miss).astype(np.uint8))
    assert ds.max_missing == 0.5
    assert _cc_ds(seq, compact=False).col_valid[3] in (0, 1)   # default keeps every locus
    # other policies are unchanged: drop_site default still 0.1
    d = hgsse.Dataset.from_numpy(seq, alphabet="DNA", reduction="major_minor",
                                 missing="drop_site", compact=False)
    assert d.presence is None and d.max_missing is None
    np.testing.assert_array_equal(d.col_valid.astype(bool), ~(miss.mean(axis=0) > 0.1) &
                                  d.col_valid.astype(bool))
    assert not d.col_valid[3]
    assert d.unpack_presence().all()


# ---------------------------------------------------------------------------
# Python API: annotation, export, local null, twins, clump, errors
# ---------------------------------------------------------------------------
def test_api_hits_parquet_twins_localnull(tmp_path):
    rng = np.random.default_rng(6)
    codes = _dna_codes(500, 60, seed=6)
    miss = _missing_blocks(500, 60, rng, n_blocks=12, frac=0.3, width=(3, 8))
    ds = _cc_ds(_apply(codes, miss))
    X, P = ds.unpack(), ds.unpack_presence()
    topo = Topology.window(3, 5)
    r = hgsse.scan(ds, topo, top_k=25, local_null=True, max_log10_p_bonf=0.0)
    h = r.hits
    assert r.truncated is not None and r.lambda_q95 is not None
    for i in range(len(h)):
        cols = list(h.columns[i])
        t = R.complete_case_table(X, P, cols, ds.c)
        np.testing.assert_array_equal(h.table[i], t)
        assert h.m_complete[i] == t.sum() == R.m_complete(P, h.loci[i])
        assert _close(h.g2[i], R.g2(t).g2)
    assert h.meta["complete_case"]["min_complete"] == 1
    assert h.meta["scan_args"]["complete_case"] is True
    assert "log10_p_local" in h.column_names
    h.to_parquet(tmp_path / "cc.parquet")
    tbl, meta = hgsse.hits.read_parquet(tmp_path / "cc.parquet")
    assert tbl.column("m_complete").to_pylist() == [int(x) for x in h.m_complete]
    assert meta["complete_case"]["min_complete"] == 1
    cl = h.clump(2)
    assert cl.n_index >= 1
    with pytest.warns(hgsse.calibrate.TwinSelectionWarning):
        tr = r.twins(4)
    tc = tr.twin_columns[tr.n_found > 0]
    if tc.size:  # twins are scored on complete-case tables
        row = tc[0][tc[0][:, 0] >= 0][0]
        t = R.complete_case_table(X, P, list(row), ds.c)
        g = R.g2(t).g2
        assert any(_close(g, x) for x in tr.twin_g2[tr.n_found > 0][0])
    # strata + per-stratum complete counts
    labels = rng.integers(0, 2, ds.M)
    r2 = hgsse.scan(ds, topo, top_k=10, strata=labels, min_stratum_size=10, strata_tables=True)
    h2 = r2.hits
    np.testing.assert_array_equal(h2.strata_m_complete.sum(axis=1), h2.m_complete)
    for i in range(len(h2)):
        np.testing.assert_array_equal(
            h2.strata_table[i],
            R.complete_case_stratum_tables(X, P, list(h2.columns[i]), labels, ds.c, 2))
        rr = R.g2_stratified(h2.strata_table[i], 10)
        assert _close(h2.g2[i], rr.g2_common)
        assert _close(h2.log10_p_exact[i], R.exact_log10_p_stratified(h2.strata_table[i], 10),
                      1e-7, 1e-9)
    h2.to_parquet(tmp_path / "cc2.parquet")


def test_errors_and_unsupported():
    ds, _ = _matrix_ds("random", "major_minor", 3)
    topo = Topology.window(2, 3)
    with pytest.raises(NotImplementedError, match="CPU only"):
        hgsse.scan(ds, topo, device="cuda")
    with pytest.raises(ValueError, match="g2"):
        hgsse.scan(ds, topo, metric="coinfo")
    with pytest.raises(ValueError, match="block_permute"):
        hgsse.scan(ds, Topology.split((1, 1), inner_w=1, gap_min=2), null="block_permute")
    with pytest.raises(ValueError, match="complete-case"):
        hgsse.calibrate.block_permute_null(ds, Topology.split((1, 1), inner_w=1, gap_min=2))
    with pytest.raises(ValueError, match="min_stratum_size"):
        hgsse.scan(ds, topo, strata=np.zeros(ds.M, int), min_complete=5)
    d0 = hgsse.Dataset.from_numpy(_dna_codes(50, 5, seed=1), alphabet="DNA",
                                  reduction="major_minor")
    with pytest.raises(ValueError, match="complete-case"):
        hgsse.scan(d0, topo, min_complete=3)
    with pytest.raises(ValueError, match="symbol"):
        hgsse.Dataset.from_numpy(np.array([[0, 1], [1, -1]]), missing="symbol")


def test_tuner_on_complete_case_data():
    rng = np.random.default_rng(8)
    codes = _dna_codes(300, 80, seed=8)
    ds = _cc_ds(_apply(codes, _missing_blocks(300, 80, rng, n_blocks=10, frac=0.3)))
    ld = hgsse.tuner.ld_decay(ds, max_lag=20, n_anchors=50)
    assert len(ld["r2"]) > 0 and np.isfinite(ld["background"])
    pf = hgsse.auto_tune(ds, budget_minutes=0.05, ks=(2, 3), benchmark=False,
                         require_power=False, families=("window",))
    assert pf.dataset_summary["complete_case"] is True
    assert pf.dataset_summary["n_present_median"] <= ds.M
    rate = hgsse.tuner.throughput(3, M=256, complete_case=True)
    assert rate > 0


# ---------------------------------------------------------------------------
# Statistical property: correlated missingness independent of residues
# ---------------------------------------------------------------------------
def _block_deletion_data(M, L, seed, *, n_groups=6, frac=0.25, width=(4, 10), plant=None):
    """Residues independent of everything (DNA, MAF 0.1-0.5, no LD); latent groups of
    samples (fragments / clades), each deleting a contiguous block of columns. Optionally
    plant a 3-way XOR among `plant` loci (before deletion)."""
    rng = np.random.default_rng(seed)
    codes = _dna_codes(M, L, seed=seed, maf=(0.1, 0.5))
    if plant is not None:
        X = (codes == 0).astype(np.uint8)      # binary view used only for the plant
        Xp, _ = S.plant_xor(X, plant, 0.35, rng=rng, parity="auto", on_infeasible="clip")
        for l in plant:
            ch = Xp[:, l] != X[:, l]
            codes[ch, l] = np.where(Xp[ch, l] == 1, 0, 1 + (codes[ch, l] % 3))
    miss = np.zeros((M, L), dtype=bool)
    for g in range(n_groups):
        rows = rng.random(M) < frac
        w = int(rng.integers(width[0], width[1] + 1))
        a = int(rng.integers(0, L - w))
        miss[np.ix_(rows, np.arange(a, a + w))] = True
    seq = codes.copy()
    seq[miss] = -1
    return seq, miss


def _bonf_count(r):
    return int(np.sum(r.hits.log10_p_bonf < math.log10(0.05)))


@pytest.mark.parametrize("k", [2, 3])
def test_block_deletions_inflate_imputation_not_complete_case(k):
    """Missingness shared across sites through a latent group (block deletions) but
    independent of the residues: major / symbol imputation create interaction between the
    deleted columns (the deleted group is a point mass), complete-case is exactly null."""
    W = {2: 8, 3: 6}[k]
    topo = Topology.window(k, W)
    lam, fp = {}, {}
    for seed in range(3):
        seq, _ = _block_deletion_data(1500, 70, 100 + seed)
        for pol in ("major", "symbol", "complete_case"):
            ds = hgsse.Dataset.from_numpy(seq, alphabet="DNA", reduction="major_minor",
                                          missing=pol, min_maf=0.05)
            r = hgsse.scan(ds, topo, top_k=500, histogram=True, max_log10_p_bonf=0.0)
            lam.setdefault(pol, []).append(r.lambda_q95)
            fp.setdefault(pol, []).append(_bonf_count(r))
    for pol in ("major", "symbol"):
        assert np.median(lam[pol]) > 1.5, (pol, lam)
        assert min(fp[pol]) > 0, (pol, fp)
    assert all(0.85 <= x <= 1.2 for x in lam["complete_case"]), lam
    assert sum(f > 0 for f in fp["complete_case"]) <= 1, fp   # nominal family-wise 5 %


@pytest.mark.parametrize("k", [2, 3, 4])
def test_block_deletions_complete_case_fwer(k):
    """Family-wise rate over 20 datasets (nominal 5 %; <= 3 of 20 allowed) and median
    lambda_q95 within 0.9-1.1 (the imputing policies reject in 9-20 of 20 at k = 2-4)."""
    topo = Topology.window(k, {2: 8, 3: 6, 4: 5}[k])
    n_fp, lams = 0, []
    for seed in range(20):
        seq, _ = _block_deletion_data(1500, 70, 500 + seed)
        ds = _cc_ds(seq)
        r = hgsse.scan(ds, topo, top_k=100, histogram=True, max_log10_p_bonf=0.0)
        n_fp += _bonf_count(r) > 0
        lams.append(r.lambda_q95)
    assert n_fp <= 3 and 0.9 <= float(np.median(lams)) <= 1.1, (n_fp, lams)


def test_planted_interaction_recovered_under_block_deletions():
    rng = np.random.default_rng(7)
    M, L, plant = 2000, 70, (30, 32, 35)
    X, _ = S.binary_iid(M, L, maf=(0.2, 0.5), seed=7)
    X, _ = S.plant_xor(X, plant, 0.25, rng=rng, parity="auto", on_infeasible="clip")
    _, miss = _block_deletion_data(M, L, 7)
    miss[np.ix_(rng.random(M) < 0.25, np.arange(29, 37))] = True   # over the plant
    seq = X.astype(np.int16)
    seq[miss] = -1
    ds = hgsse.Dataset.from_numpy(seq, alphabet="binary", reduction="native",
                                  missing="complete_case")
    r = hgsse.scan(ds, Topology.window(3, 6), top_k=5)
    assert tuple(int(x) for x in r.hits.orig_pos[0]) == plant
    assert r.hits.log10_p_bonf[0] < -3
    assert r.hits.m_complete[0] < 1600


# ---------------------------------------------------------------------------
# The documented limit: missingness that depends on all k residues jointly
# ---------------------------------------------------------------------------
def _g2_of_triple(X, miss):
    """Complete-case g2 of the three binary sites of X under missingness ``miss``."""
    seq = X.astype(np.int16)
    seq[miss] = -1
    ds = hgsse.Dataset.from_numpy(seq, alphabet="binary", reduction="native",
                                  missing="complete_case", min_maf=0.0)
    assert ds.L == 3
    r = hgsse.scan(ds, Topology.window(3, 2), top_k=1)
    return float(r.hits.g2[0]), int(r.hits.m_complete[0])


def test_documented_limit_joint_k_way_missingness():
    rng = np.random.default_rng(42)
    M = 20000
    X = (rng.random((M, 3)) < 0.5).astype(np.uint8)     # independent sites: no interaction
    par = (X.sum(axis=1) % 2).astype(bool)
    q = 0.5
    # (a) missing at site 0 when the 3-site parity is odd (prob q): joint in all k residues
    miss_joint = np.zeros((M, 3), bool)
    miss_joint[:, 0] = par & (rng.random(M) < q)
    # (b) each site missing depending on its own residue
    miss_own = np.zeros((M, 3), bool)
    for j in range(3):
        miss_own[:, j] = rng.random(M) < np.where(X[:, j] == 1, 0.4, 0.05)
    # (c) site 2 missing depending jointly on the other two residues (k - 1 sites)
    miss_two = np.zeros((M, 3), bool)
    miss_two[:, 2] = (X[:, 0] & X[:, 1]).astype(bool) & (rng.random(M) < 0.6)
    # (d) block deletion shared by all three sites, independent of residues
    miss_block = np.zeros((M, 3), bool)
    miss_block[rng.random(M) < 0.4, :] = True
    g_joint, _ = _g2_of_triple(X, miss_joint)
    assert g_joint > 300              # selection on the k-way pattern: a spurious k-way term
    for miss in (miss_own, miss_two, miss_block):
        g, m = _g2_of_triple(X, miss)
        assert g < 15.0 and m < M     # chi2_1: p > 1e-4; no k-way term created


def test_twins_with_strata_on_complete_case_data():
    """§16.14 open item: twin_background with sample strata on a complete-case dataset
    scores targets and twins with the stratified statistic on per-stratum complete-case
    tables (complete_case.annotate_strata), exactly as the stratified scan annotates."""
    from hgsse import complete_case as CC
    from hgsse.calibrate import TwinSelectionWarning, twin_background
    rng = np.random.default_rng(8)
    M, N = 300, 50
    codes = _dna_codes(M, N, seed=8)
    seq = _apply(codes, _missing_blocks(M, N, rng))
    ds = _cc_ds(seq)
    labels = rng.integers(0, 3, M)
    topo = Topology.window(2, 4)
    r = hgsse.scan(ds, topo, top_k=10, strata=labels, min_stratum_size=10)
    with pytest.warns(TwinSelectionWarning):
        tr = r.twins(4, max_shift=20)
    # targets: the scan's stratified g2 (g2_common)
    np.testing.assert_allclose(tr.target_g2, r.hits.g2, rtol=1e-12, atol=1e-12)
    assert tr.params["strata"]["complete_case"] is True
    # twins: per-stratum complete-case tables
    ss = r.hits._sample_strata
    ok = tr.n_found > 0
    assert ok.any()
    tc = tr.twin_columns[ok][:, 0, :]
    sa = CC.annotate_strata(ss, ds, tc, exact=False)
    np.testing.assert_allclose(tr.twin_g2[ok][:, 0], sa["g2_common"], rtol=1e-12, atol=1e-12)
    # differs from the imputation-free unstratified complete-case score in general
    plain = CC.annotate_columns(ds, tc, exact=False)
    assert not np.allclose(plain["g2"], sa["g2_common"])
    # sum score and direct call with labels
    tr2 = twin_background(ds, tc, 2, strata=labels, min_stratum_size=10, strata_score="sum",
                          selected=False, max_shift=20)
    assert np.all(np.isfinite(tr2.target_g2))
    with pytest.raises(ValueError, match="min_stratum_size"):
        twin_background(ds, tc, 2, strata=labels, min_complete=5, selected=False)
