"""M7.4: pre-flight alphabet report, hits.verify and exact-complement dedup (spec §16.6)."""

import math
import warnings

import numpy as np
import pytest

import hgsse
from hgsse import reference as R
from hgsse.dataset import AlphabetWarning
from hgsse.hits import loglinear_no_kway_g2, verify
from hgsse.topology import Topology

DNA = np.array(list("ACGT"))


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AlphabetWarning)
        return fn(*a, **k)


# ---------------------------------------------------------------------------
# Pre-flight alphabet report
# ---------------------------------------------------------------------------
def test_alphabet_report_against_naive_and_warning():
    rng = np.random.default_rng(0)
    M, N = 400, 30
    codes = np.stack([rng.choice(4, size=M, p=rng.dirichlet(np.full(4, 0.7)))
                      for _ in range(N)], axis=1)
    codes[rng.random(codes.shape) < 0.05] = -1
    for red in ("major_minor", "R/Y", "onehot"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ds = hgsse.Dataset.from_numpy(codes, "DNA", red, missing="major", min_maf=0.05)
        rep = ds.alphabet_report()
        np.testing.assert_array_equal(ds.symbol_counts.sum(axis=1),
                                      (codes[:, ds.orig_pos] >= 0).sum(axis=0))
        for i, l in enumerate(ds.orig_pos):
            x = codes[:, l]
            x = x[x >= 0]
            f = np.bincount(x, minlength=4) / x.size
            assert rep.n_symbols[i] == int(np.sum(f >= 0.05))
            assert rep.third_freq[i] == pytest.approx(np.sort(f)[::-1][2])
            for ch in range(ds.c):
                m = np.asarray(ds.channel_map)[0 if ds.channel_map.shape[0] == 1 else i, ch, :4]
                for cls_ in (0, 1):
                    cnt = np.bincount(x, minlength=4)[m == cls_]
                    exp = cnt.max() / cnt.sum() if cnt.sum() else np.nan
                    np.testing.assert_allclose(rep.class_share[i, ch, cls_], exp)
        poly = rep.n_symbols >= 2
        assert rep.frac_multi_allelic == pytest.approx(np.mean(rep.n_symbols[poly] >= 3))
        assert rep.frac_multi_allelic > 0.5
        binary = red != "onehot"
        assert rep.binary_reduction == binary and rep.warn == binary
        aw = [x for x in w if issubclass(x.category, AlphabetWarning)]
        assert len(aw) == (1 if binary else 0)
        if binary:
            assert "hgsse.hits.verify" in str(aw[0].message)
        d = rep.to_dict()
        assert d["warn"] == binary and d["n_loci"] == ds.L
        assert "alphabet report" in rep.summary()


def test_alphabet_report_quiet_on_biallelic_and_binary():
    rng = np.random.default_rng(1)
    codes = np.where(rng.random((300, 20)) < 0.3, 2, 0)          # A/G only
    with warnings.catch_warnings():
        warnings.simplefilter("error", AlphabetWarning)
        ds = hgsse.Dataset.from_numpy(codes, "DNA", "major_minor")
        assert not ds.alphabet_report().warn
        assert ds.alphabet_report().frac_multi_allelic == 0.0
        hgsse.Dataset.from_numpy((rng.random((50, 10)) < 0.4).astype(np.uint8))
    # the channel map is kept (classes are no longer discarded)
    ds = _quiet(hgsse.Dataset.from_numpy, DNA[rng.integers(0, 4, (60, 8))], "DNA",
                "physicochemical", classes={"A", "G"})
    np.testing.assert_array_equal(ds.channel_map[0, 0, :4], [1, 0, 1, 0])


# ---------------------------------------------------------------------------
# verify(): planted plants on multi-allelic DNA
# ---------------------------------------------------------------------------
def _mixture(M, rng):
    """Collapse artefact: site 1 = A (major) / C / G; C shifts site 2, G shifts site 3
    (pairwise terms only, so the full symbol table has no 3-way term). Collapsing C and G
    into one class creates a 3-way term in the binary table."""
    s1 = rng.choice(3, size=M, p=[0.5, 0.3, 0.2])
    s2 = np.where(rng.random(M) < np.where(s1 == 1, 0.7, 0.2), 2, 0)
    s3 = np.where(rng.random(M) < np.where(s1 == 2, 0.7, 0.2), 3, 1)
    return np.stack([s1, s2, s3], axis=1)


def _allele_specific(M, rng):
    """A genuine 3-way term among the dominant symbols (A/C at site 1, A/G, C/T); the
    third symbol of site 1 (G) carries none."""
    s1 = rng.choice(3, size=M, p=[0.5, 0.3, 0.2])
    s2 = rng.integers(0, 2, M) * 2
    sign = np.where((s1 == 1) == (s2 == 2), 1.0, -1.0)
    s3 = np.where(rng.random(M) < np.where(s1 == 2, 0.5, 0.5 + 0.2 * sign), 3, 1)
    return np.stack([s1, s2, s3], axis=1)


def _plant(make, seed, M=4000):
    rng = np.random.default_rng(seed)
    seq = np.concatenate([make(M, rng), rng.integers(0, 4, size=(M, 6))], axis=1)
    ds = _quiet(hgsse.Dataset.from_numpy, seq, "DNA", "major_minor")
    res = hgsse.scan(ds, Topology.window(3, 2), top_k=5, device="cpu")
    return seq, ds, res


def test_verify_tables_agree_with_oracle():
    for make, seed in ((_mixture, 1), (_allele_specific, 2)):
        seq, ds, res = _plant(make, seed)
        v = verify(res.hits, seq, ds, n_boot=50)
        X = ds.unpack()
        for i in range(len(res.hits)):
            cols = res.hits.columns[i]
            exp = R.cell_table(X, cols)
            np.testing.assert_array_equal(v["verify_table"][i], exp)
            np.testing.assert_array_equal(res.hits.table[i], exp)
            # dominant-pair sub-table, naive
            S = seq[:, ds.orig_pos[res.hits.loci[i]]]
            dom = []
            for j in range(3):
                l = res.hits.loci[i, j]
                cnt = np.bincount(S[:, j], minlength=4)
                m = ds.channel_map[0 if ds.channel_map.shape[0] == 1 else l, 0, :4]
                dom.append((int(np.argmax(np.where(m == 0, cnt, -1))),
                            int(np.argmax(np.where(m == 1, cnt, -1)))))
            keep = np.all([(S[:, j] == d0) | (S[:, j] == d1) for j, (d0, d1)
                           in enumerate(dom)], axis=0)
            sub = np.stack([(S[keep, j] == dom[j][1]) for j in range(3)], 1).astype(int)
            tab = R.cell_table(sub, range(3))
            np.testing.assert_array_equal(v["dp_table"][i], tab)
            g = R.g2(tab)
            assert v["dp_g2"][i] == pytest.approx(g.g2, rel=1e-9, abs=1e-9)
            assert v["dp_log10_p_exact"][i] == pytest.approx(R.exact_log10_p(tab), abs=1e-9)
            assert v["dp_m"][i] == keep.sum()
            assert v["dp_frac_kept"][i] == pytest.approx(keep.mean())


def test_verify_flags_mixture_artefact():
    seq, ds, res = _plant(_mixture, 1)
    h = res.hits
    assert tuple(h.loci[0]) == (0, 1, 2) and h.log10_p_exact_bonf[0] < -4   # binary hit
    v = h.verify(seq, ds, n_boot=200, seed=3)
    assert v["dp_symbols"][0].tolist() == ["A|C", "A|G", "C|T"]
    assert v["dp_log10_p_exact"][0] > -1.3 and not v["dp_confirmed"][0]     # null sub-table
    assert v["omnibus_log10_p_boot"][0] > -1.3                                  # null omnibus
    assert "dp_g2" in h.data and h.meta["verify"]["n_hits"] == len(h)


def test_verify_confirms_allele_specific_interaction(tmp_path):
    seq, ds, res = _plant(_allele_specific, 2)
    h = res.hits
    assert tuple(h.loci[0]) == (0, 1, 2)
    v = h.verify(seq, ds, n_boot=200, seed=3)
    assert v["dp_confirmed"][0] and v["dp_log10_p_exact"][0] < -20
    assert v["dp_g2"][0] > h.g2[0]                       # stronger without the diluting G
    assert v["omnibus_log10_p_boot"][0] == pytest.approx(math.log10(1 / 201))   # bootstrap floor
    # the columns export (list columns) and the summary goes to the metadata
    h.to_parquet(tmp_path / "v.parquet")
    tbl, meta = hgsse.hits.read_parquet(tmp_path / "v.parquet")
    assert meta["verify"]["n_dp_confirmed"] >= 1 and "dp_symbols" in tbl.column_names


def test_verify_rejects_wrong_seq_and_handles_missing():
    seq, ds, res = _plant(_mixture, 1)
    bad = seq.copy()
    bad[:, 0] = (bad[:, 0] + 1) % 4
    with pytest.raises(ValueError, match="does not match"):
        verify(res.hits, bad, ds)
    with pytest.raises(ValueError, match="shape"):
        verify(res.hits, seq[:, :-1], ds)
    # missing entries: excluded from both tables; complete-case dataset works too
    rng = np.random.default_rng(4)
    s2 = seq.copy()
    s2[rng.random(s2.shape) < 0.05] = -1
    for missing in ("major", "complete_case", "symbol"):
        d2 = _quiet(hgsse.Dataset.from_numpy, s2, "DNA", "major_minor", missing=missing)
        r2 = hgsse.scan(d2, Topology.window(3, 2), top_k=3, device="cpu")
        v = verify(r2.hits, s2, d2, n_boot=20)
        np.testing.assert_array_equal(v["verify_table"], np.asarray(r2.hits.table))
        if missing != "symbol":    # samples missing at any of the k sites are excluded
            obs = np.array([np.all(s2[:, d2.orig_pos[lc]] >= 0, axis=1).sum()
                            for lc in r2.hits.loci])
            np.testing.assert_array_equal(v["omnibus_m"] + v["omnibus_dropped"], obs)
            assert np.all(v["dp_m"] <= obs)


def test_loglinear_no_kway_matches_binary_g2():
    rng = np.random.default_rng(5)
    for k in (2, 3, 4):
        for _ in range(5):
            t = rng.integers(1, 60, size=1 << k)
            g, p = loglinear_no_kway_g2(t.reshape((2,) * k), n_boot=0)
            assert g == pytest.approx(R.g2(t).g2, rel=1e-6, abs=1e-7)
            assert math.isnan(p)
    # bootstrap p under the null is not small; under a strong term it hits the floor
    tab = rng.multinomial(2000, np.full(27, 1 / 27)).reshape(3, 3, 3)
    assert loglinear_no_kway_g2(tab, n_boot=99, seed=1)[1] > 0.01
    i, j, l = np.indices((2, 2, 2))
    tab = np.where((i ^ j ^ l) == 0, 400, 100)                # pure 3-way (parity) term
    assert loglinear_no_kway_g2(tab, n_boot=99, seed=1)[1] == pytest.approx(0.01)


# ---------------------------------------------------------------------------
# Exact-complement dedup at ingestion
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [2, 3])
def test_dedup_removes_exactly_the_mirror_hits(k):
    rng = np.random.default_rng(10 + k)
    M, N = 500, 14
    pairs = np.array([[0, 2], [1, 3], [0, 1], [2, 3]])        # A/G, C/T, A/C, G/T sites
    which = rng.integers(0, 4, N)
    p = rng.uniform(0.15, 0.5, N)
    b = (rng.random((M, N)) < p).astype(int)
    b[:, 3] ^= b[:, 4] & (b[:, 5] if k == 3 else 1)           # a planted term
    seq = pairs[which][np.arange(N)[None, :], b]
    topo = Topology.window(k, 4)
    off = hgsse.Dataset.from_numpy(seq, "DNA", "onehot", dedup_complements=False)
    on = hgsse.Dataset.from_numpy(seq, "DNA", "onehot")
    assert off.n_valid_cols == 2 * on.n_valid_cols and on.n_complement_dropped == on.L
    # the more frequent channel of each pair is the one dropped
    f = on.col_freq.reshape(on.L, 4)
    v_on, v_off = on.col_valid.reshape(on.L, 4).astype(bool), off.col_valid.reshape(on.L, 4)
    assert np.all(f[v_on] <= 0.5 + 1e-12) and np.all(v_on.sum(axis=1) == 1)
    big = 10 ** 6
    r_off = hgsse.scan(off, topo, top_k=big, annotate=False, device="cpu")
    r_on = hgsse.scan(on, topo, top_k=big, annotate=False, device="cpu")
    for r, d in ((r_off, off), (r_on, on)):
        assert r.n_evaluated + r.n_skipped_invalid == topo.count(d.L, d.c)
    assert r_off.n_evaluated == (2 ** k) * r_on.n_evaluated
    # every deduplicated test is present without dedup with the same score, and every
    # extra test of the undeduplicated scan is a mirror (same loci, same g2)
    on_by_loci = {tuple(l): s for l, s in zip(r_on.hits.loci.tolist(), r_on.hits.score)}
    assert len(on_by_loci) == len(r_on.hits)                  # one test per locus tuple
    cnt = {}
    for l, s in zip(r_off.hits.loci.tolist(), r_off.hits.score):
        assert s == pytest.approx(on_by_loci[tuple(l)], rel=1e-9, abs=1e-9)
        cnt[tuple(l)] = cnt.get(tuple(l), 0) + 1
    assert set(cnt) == set(on_by_loci) and set(cnt.values()) == {2 ** k}
    assert np.all(v_off[v_on])


def test_dedup_is_generic_and_keeps_counts_invariant():
    # three symbols at some loci: no exact complement there, nothing dropped
    rng = np.random.default_rng(3)
    seq = rng.choice(3, size=(300, 10), p=[0.5, 0.3, 0.2])
    seq[:, 0] = np.where(rng.random(300) < 0.4, 1, 0)        # one biallelic locus
    ds = hgsse.Dataset.from_numpy(seq, "DNA", "onehot")
    assert ds.n_complement_dropped == 1
    assert ds.col_valid.reshape(ds.L, 4)[0].sum() == 1
    # missing="symbol": a site without missing entries has an invalid missing channel,
    # its two symbols are complements; with missing entries they are not
    s2 = seq.copy()
    s2[:5, 0] = -1
    d2 = hgsse.Dataset.from_numpy(s2, "DNA", "onehot", missing="symbol", min_maf=0.0)
    assert d2.col_valid.reshape(d2.L, 5)[0, :2].sum() == 2     # A and C both kept
    # complete-case: complements over the present samples
    d3 = hgsse.Dataset.from_numpy(s2, "DNA", "onehot", missing="complete_case")
    assert d3.col_valid.reshape(d3.L, 4)[0].sum() == 1
    topo = Topology.window(2, 3)
    for d in (ds, d2, d3):
        r = hgsse.scan(d, topo, top_k=5, device="cpu")
        assert r.n_evaluated + r.n_skipped_invalid == topo.count(d.L, d.c)


# ---------------------------------------------------------------------------
# M7.4b: duplicate-row line of the pre-flight report
# ---------------------------------------------------------------------------
def _with_copies(rng, M_unique, L, n_copies, p=0.3):
    X = (rng.random((M_unique, L)) < p).astype(np.uint8)
    if n_copies:
        X = np.concatenate([X, X[rng.integers(0, M_unique, n_copies)]])
    return X[rng.permutation(X.shape[0])]


@pytest.mark.parametrize("n_copies,level", [(0, "ok"), (10, "ok"), (40, "warn"),
                                            (150, "strong")])
def test_duplicate_report_matches_collapse_duplicates(n_copies, level):
    from hgsse.samples import collapse_duplicates
    rng = np.random.default_rng(n_copies)
    X = _with_copies(rng, 400, 300, n_copies)
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.05)
    rep = ds.duplicate_report()
    d = collapse_duplicates(X)
    assert rep.n_unique == d.n_unique and rep.n_samples == X.shape[0]
    assert rep.duplicate_fraction == pytest.approx(d.duplicate_fraction)
    assert rep.max_copies == int(d.counts.max())
    assert rep.n_rows_with_copies == int(np.sum(d.counts > 1))
    assert rep.level == level and rep.warn == (level != "ok")
    js = rep.to_dict()
    assert js["level"] == level and js["n_columns"] == ds.n_cols
    s = rep.summary()
    if level == "warn":
        assert "WARNING" in s and "STRONG" not in s and "collapse_duplicates" in s
    elif level == "strong":
        assert "STRONG WARNING" in s and "collapse_duplicates" in s
    else:
        assert "WARNING" not in s and js["message"] is None


def test_duplicate_report_many_columns_and_complete_case():
    rng = np.random.default_rng(1)
    # > 64 * chunk columns: rows that differ only in the last column are distinct
    X = _with_copies(rng, 50, 3000, 0)
    X = np.concatenate([X, X[:5]])
    X[-5:, -1] ^= 1
    X[-1, -1] ^= 1                                           # one exact copy is left
    ds = hgsse.Dataset.from_numpy(X, compact=False)
    from hgsse.dataset import packed_row_hashes
    h_small = packed_row_hashes(ds.bits, chunk_bytes=64)     # many chunks: same hashes
    np.testing.assert_array_equal(h_small, packed_row_hashes(ds.bits))
    assert ds.duplicate_report().n_unique == 54
    # complete-case data: missing entries are part of the row
    codes = rng.integers(0, 2, (120, 40))
    codes = np.concatenate([codes, codes[:20]])
    codes[-10:, 3] = -1                                      # 10 copies now differ (missing)
    cc = hgsse.Dataset.from_numpy(codes, missing="complete_case", min_maf=0.0)
    rep = cc.duplicate_report()
    assert rep.n_unique == 130 and rep.n_samples == 140


def test_duplicate_line_in_tuner_report():
    from hgsse.tuner import auto_tune
    rng = np.random.default_rng(2)
    X = _with_copies(rng, 300, 200, 200)                      # 40 % copies
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.05)
    pf = auto_tune(ds, budget_minutes=0.05, ks=(2, 3), benchmark=False, device="cpu")
    dr = pf.dataset_summary["duplicate_report"]
    assert dr["level"] == "strong" and dr["duplicate_fraction"] == pytest.approx(0.4)
    assert any(n.startswith("duplicates (STRONG WARNING)") and "collapse_duplicates" in n
               for n in pf.notes)
    assert "collapse_duplicates" in pf.summary()
    pf2 = auto_tune(ds, budget_minutes=0.05, ks=(2,), benchmark=False, device="cpu",
                    duplicates=False)
    assert "duplicate_report" not in pf2.dataset_summary
    assert not any(n.startswith("duplicates") for n in pf2.notes)
    clean = hgsse.Dataset.from_numpy(_with_copies(rng, 300, 200, 0), min_maf=0.05)
    pf3 = auto_tune(clean, budget_minutes=0.05, ks=(2,), benchmark=False, device="cpu")
    assert pf3.dataset_summary["duplicate_report"]["level"] == "ok"
    assert not any(n.startswith("duplicates") for n in pf3.notes)
