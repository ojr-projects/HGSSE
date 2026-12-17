"""M6b: strata helpers (labels, principal components, clades) and the structure report.

Synthetic, seeded and fast.
"""

import json
import warnings

import numpy as np
import pytest

import hgsse
from hgsse import calibrate as cal
from hgsse import strata as hst
from hgsse import synth as S


# ---------------------------------------------------------------------------
# strata_from_labels
# ---------------------------------------------------------------------------
def test_labels_single_column_merge_drop_keep():
    lab = np.array(["a"] * 30 + ["b"] * 25 + ["c"] * 5 + ["d"] * 3)
    m = hst.strata_from_labels(lab, min_size=20)
    assert list(m.names) == ["*", "a", "b"]
    assert list(m.sizes) == [8, 30, 25]
    assert m.keep.all() and m.n_counted == 2
    assert any("skipped" in x for x in m.warnings)          # remainder of 8 < 20
    d = hst.strata_from_labels(lab, min_size=20, small="drop")
    assert d.keep.sum() == 55 and np.all(d.labels[~d.keep] == -1)
    assert list(d.names) == ["a", "b"]
    k = hst.strata_from_labels(lab, min_size=20, small="keep")
    assert list(k.names) == ["a", "b", "c", "d"] and k.n_counted == 2
    # named labels round-trip
    assert np.array_equal(m.named_labels()[:30], np.array(["a"] * 30, dtype=object))
    json.dumps(m.summary())


def test_labels_crossing_hierarchical_merge():
    rng = np.random.default_rng(0)
    sup = np.array(["EUR"] * 100 + ["AFR"] * 100 + ["AMR"] * 15)
    pop = np.concatenate([rng.choice(["GBR", "FIN"], 100), np.r_[["YRI"] * 90, ["ASW"] * 10],
                          ["PUR"] * 15])
    st = hst.strata_from_labels({"super": sup, "pop": pop}, min_size=20)
    names = set(st.names)
    assert "AFR|YRI" in names and "AFR|*" not in names     # ASW (10) alone < 20 ...
    # ... falls back to its parent remainder "AFR|*" (10 < 20) and then to the global "*"
    assert "*" in names
    assert st.sizes[list(st.names).index("*")] == 10 + 15    # ASW + AMR (15 < 20)
    assert st.report["columns"] == ["super", "pop"] and st.report["n_cells"] == 5
    # 2-D array and list forms agree with the dict form
    st2 = hst.strata_from_labels(np.stack([sup, pop], 1), min_size=20)
    st3 = hst.strata_from_labels([sup, pop], min_size=20)
    assert np.array_equal(st.labels, st2.labels) and np.array_equal(st.labels, st3.labels)


def test_labels_parent_remainder_kept_when_large():
    sup = np.array(["A"] * 60)
    sub = np.array(["x"] * 30 + ["y"] * 10 + ["z"] * 20)
    st = hst.strata_from_labels({"s": sup, "t": sub}, min_size=20)
    # z (20) is large enough: only y falls back, and A|* (10) is small -> global "*"
    assert dict(zip(st.names, st.sizes)) == {"A|x": 30, "A|z": 20, "*": 10}
    sub = np.array(["x"] * 30 + ["y"] * 10 + ["w"] * 15 + ["v"] * 5)
    with pytest.warns(hst.StrataWarning, match="holds 50 %"):   # M7.2b: a large remainder
        st = hst.strata_from_labels({"s": sup, "t": sub}, min_size=20)
    # y, w and v are small; their parent remainder A|* (30) is large enough to be counted
    assert dict(zip(st.names, st.sizes)) == {"A|x": 30, "A|*": 30}
    assert st.n_counted == 2 and len(st.warnings) == 1
    assert st.warnings[0].startswith("merged remainder 'A|*'")


def test_labels_errors():
    with pytest.raises(ValueError):
        hst.strata_from_labels(np.array([1.0, np.nan]))
    with pytest.raises(ValueError):
        hst.strata_from_labels(["a", "b"], small="nope")
    with pytest.raises(ValueError):
        hst.strata_from_labels({"a": np.zeros(3), "b": np.zeros(4)})


def test_scan_accepts_helper_results_and_rejects_drop():
    X, bg = S.binary_mixture(400, 60, K=2, fst=0.1, seed=1)
    ds = hgsse.Dataset.from_numpy(X)
    topo = hgsse.Topology.window(2, 5)
    st = hst.strata_from_labels(bg.extra["labels"])
    a = hgsse.scan(ds, topo, strata=st, top_k=10)
    b = hgsse.scan(ds, topo, strata=st.labels, top_k=10)
    assert np.array_equal(a.hits.rank, b.hits.rank) and np.allclose(a.hits.score, b.hits.score)
    lab = bg.extra["labels"].copy()
    lab[:5] = 7
    d = hst.strata_from_labels(lab, small="drop")
    with pytest.raises(ValueError, match="small='drop'"):
        hgsse.scan(ds, topo, strata=d, top_k=10)


# ---------------------------------------------------------------------------
# PCA and PC strata
# ---------------------------------------------------------------------------
def test_unpack_columns_matches_dataset():
    X, _ = S.binary_iid(130, 40, seed=2)
    ds = hgsse.Dataset.from_numpy(X)
    cols = [0, 3, 17, 39]
    assert np.array_equal(hst.unpack_columns(ds, cols), ds.unpack()[:, cols])
    assert np.array_equal(hst.unpack_columns(ds.bits, cols), ds.unpack()[:, cols])
    assert np.array_equal(hst.unpack_columns(X, cols), X[:, cols])


def test_pca_matches_exact_svd_and_is_deterministic():
    X, _ = S.binary_mixture(600, 300, K=3, fst=0.1, seed=3)
    ds = hgsse.Dataset.from_numpy(X)
    p = hst.principal_components(ds, n_pcs=3, n_columns=10000, n_iter=6)
    cols = p.columns
    Z = ds.unpack()[:, cols].astype(float)      # dataset columns (the MAF filter may drop loci)
    mu = Z.mean(0)
    Z = (Z - mu) / np.sqrt(mu * (1 - mu))
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    for j in range(2):     # two well-separated leading components
        c = abs(np.corrcoef(U[:, j], p.scores[:, j])[0, 1])
        assert c > 0.999
        assert abs(p.eigenvalues[j] - s[j] ** 2 / cols.size) / p.eigenvalues[j] < 1e-3
    assert np.allclose(p.variance_explained[:2], s[:2] ** 2 / np.sum(Z ** 2), rtol=1e-3)
    p2 = hst.principal_components(ds, n_pcs=3, n_columns=10000, n_iter=6)
    assert np.array_equal(p.scores, p2.scores)
    # numpy input gives the same components
    p3 = hst.principal_components(ds.unpack(), n_pcs=3, n_columns=10000, n_iter=6)
    assert np.allclose(p3.scores, p.scores, atol=1e-6)


def test_pca_column_selection_modes():
    X, _ = S.binary_ld(400, 500, rho=0.9, seed=4)
    ds = hgsse.Dataset.from_numpy(X)
    e = hst.principal_components(ds, 2, n_columns=100, select="even")
    r = hst.principal_components(ds, 2, n_columns=100, select="random", seed=1)
    ld = hst.principal_components(ds, 2, n_columns=100, select="ld", r2_max=0.1)
    assert e.columns.size == 100 and r.columns.size == 100
    assert np.all(np.diff(e.columns) > 0) and np.all(np.diff(r.columns) > 0)
    assert ld.columns.size <= 100
    # LD pruning: kept neighbours are weakly correlated
    Z = ds.unpack()[:, ld.columns].astype(float)
    c = np.corrcoef(Z.T)
    assert np.all(np.abs(np.diag(c, 1)) ** 2 < 0.1 + 1e-9)
    ex = hst.principal_components(ds, 2, columns=[1, 5, 9, 200, 300])
    assert ex.columns.tolist() == [1, 5, 9, 200, 300]


def test_pca_speed_at_validation_scale():
    rng = np.random.default_rng(0)
    X = (rng.random((6400, 3000)) < 0.3).astype(np.uint8)
    ds = hgsse.Dataset.from_numpy(X)
    p = hst.principal_components(ds, 10, n_columns=3000)
    assert p.seconds < 20.0
    assert p.scores.shape == (6400, 10)


def test_pc_strata_recover_populations():
    X, bg = S.binary_mixture(1500, 300, K=3, fst=0.1, seed=5)
    ds = hgsse.Dataset.from_numpy(X)
    km = hst.strata_from_pcs(ds, n_pcs=2, method="kmeans", n_clusters=3, seed=0)
    t = bg.extra["labels"]
    ct = np.array([[np.sum((t == a) & (km.labels == b)) for b in range(3)] for a in range(3)])
    assert np.all(ct.max(axis=1) / ct.sum(axis=1) > 0.98)    # clusters = populations
    km2 = hst.strata_from_pcs(ds, n_pcs=2, method="kmeans", n_clusters=3, seed=0)
    assert np.array_equal(km.labels, km2.labels)
    bins = hst.strata_from_pcs(ds, n_pcs=2, n_bins=3, pca=km.pca)
    assert bins.report["n_cells"] <= 9 and bins.report["method"] == "pcs_bins"
    cap = bins.report["pc_variance_captured"]
    assert 0.5 < cap[0] <= 1.0 and 0.5 < cap[1] <= 1.0
    json.dumps(bins.summary())
    with pytest.raises(ValueError):
        hst.strata_from_pcs(ds, method="kmeans")
    with pytest.raises(ValueError):
        hst.strata_from_pcs(ds, n_pcs=5, pca=km.pca)


def test_pc_bins_capture_only_part_of_a_gradient():
    X, bg = S.binary_gradient(3000, 300, fst=0.3, seed=6)
    ds = hgsse.Dataset.from_numpy(X)
    pca = hst.principal_components(ds, 2)
    assert abs(np.corrcoef(pca.scores[:, 0], bg.extra["ancestry"])[0, 1]) > 0.9
    cap = [hst.strata_from_pcs(ds, 1, n_bins=b, pca=pca).report["pc_variance_captured"][0]
           for b in (2, 3, 8)]
    # a uniform gradient keeps ~1/b^2 of its variance inside b quantile bins
    assert cap[0] == pytest.approx(0.75, abs=0.05)
    assert cap[1] == pytest.approx(0.89, abs=0.04)
    assert cap[0] < cap[1] < cap[2] < 1.0


def test_binary_gradient_generator():
    X, bg = S.binary_gradient(500, 50, fst=0.2, seed=7)
    assert X.shape == (500, 50) and X.dtype == np.uint8 and bg.kind == "gradient"
    a = bg.extra["ancestry"]
    assert a.shape == (500,) and 0 <= a.min() and a.max() <= 1
    X2, _ = S.binary_gradient(500, 50, fst=0.2, seed=7)
    assert np.array_equal(X, X2)
    Xa, bga = S.binary_gradient(10, 5, ancestry=np.zeros(10), seed=1)
    assert np.allclose(bga.extra["ancestry"], 0)


# ---------------------------------------------------------------------------
# Clades
# ---------------------------------------------------------------------------
def _clade_alignment(seed=0):
    rng = np.random.default_rng(seed)
    roots = rng.integers(0, 20, size=(3, 60))
    rows = []
    for c in range(3):
        for _ in range(40):
            r = roots[c].copy()
            flip = rng.random(60) < 0.1
            r[flip] = rng.integers(0, 20, flip.sum())
            rows.append(r)
    return np.array(rows), np.repeat(np.arange(3), 40)


def test_strata_from_clades_threshold_n_clades_and_labels():
    seq, truth = _clade_alignment()
    a = hst.strata_from_clades(seq, 0.6)
    assert a.n_counted == 3 and a.clusters is not None
    ct = np.array([[np.sum((truth == i) & (a.labels == j)) for j in range(a.n_strata)]
                   for i in range(3)])
    assert np.all(ct.max(axis=1) == 40)
    b = hst.strata_from_clades(seq, n_clades=3)
    assert b.n_counted == 3 and b.report["search"]
    c = hst.strata_from_clades(labels=truth)
    assert c.report["method"] == "clades_supplied" and c.n_counted == 3 and c.clusters is None
    with pytest.raises(ValueError):
        hst.strata_from_clades(seq)


# ---------------------------------------------------------------------------
# structure_report
# ---------------------------------------------------------------------------
def test_structure_report_mixture_recommends_strata():
    X, bg = S.binary_mixture(2000, 300, K=2, fst=0.1, seed=8)
    ds = hgsse.Dataset.from_numpy(X)
    rep = cal.structure_report(ds, ks=(2, 3), strata={"true": bg.extra["labels"]},
                               n_candidates=3000, n_twin_targets=300, seed=1)
    rows = {(r["k"], r["labeling"]): r for r in rep.rows}
    assert rows[(2, "none")]["lambda_q95"] > 2 and rows[(2, "none")]["n_bonferroni"] > 0
    assert rows[(2, "true")]["lambda_q95"] < 1.15 and rows[(2, "true")]["n_bonferroni"] == 0
    assert rows[(2, "none")]["lambda_q95_censored"] is False
    for r in rep.rows:
        for key in ("rej_05", "rej_01", "rej_001", "testable_fraction", "lambda_gc"):
            assert r[key] is not None
    assert rows[(2, "true")]["rej_05"] < 0.08
    assert "strata" in rep.treatments and "'true'" in rep.recommendation
    tw = {(t["k"], t["labeling"]): t for t in rep.twins}
    assert tw[(2, "none")]["lambda_q95"] > 2 and tw[(2, "true")]["lambda_q95"] < 1.3
    s = json.dumps(rep.to_dict())
    assert "recommendation" in s
    txt = rep.summary()
    assert "Recommendation" in txt and "λ_q95" in txt


def test_structure_report_clean_data_says_none_and_sample_mode(capsys):
    X, _ = S.binary_iid(1500, 200, seed=9)
    ds = hgsse.Dataset.from_numpy(X)
    rep = cal.structure_report(ds, ks=(2, 3), n_candidates=3000, twins=False, scan=False)
    assert rep.treatments == ["none"]
    assert all(r.get("lambda_source") == "sample" for r in rep.rows)
    rep.print()
    assert "No structure inflation" in capsys.readouterr().out


def _sibling_data(n_fam=150, sibs=3, L=400, seed=0):
    """Haplotype families: each child copies blocks of 20 loci from one of its two
    parents' haplotypes (so siblings share about half their blocks), plus unrelated
    founders. Returns (X, family labels)."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(0.1, 0.5, L)
    X, fam = [], []
    for i in range(n_fam):
        par = (rng.random((2, L)) < f).astype(np.uint8)
        for _ in range(sibs):
            pick = np.repeat(rng.integers(0, 2, L // 20 + 1), 20)[:L]
            X.append(par[pick, np.arange(L)])
            fam.append(i)
    founders = (rng.random((200, L)) < f).astype(np.uint8)
    X = np.concatenate([np.array(X), founders])
    fam = np.concatenate([fam, n_fam + np.arange(200)])
    return X, fam


def test_structure_report_flags_relatedness_on_sibling_data():
    """§16.14: relatedness is identified as a cause on data without duplicate rows, from
    identity-by-state (no labels) and from family labels."""
    X, fam = _sibling_data()
    ds = hgsse.Dataset.from_numpy(X)
    assert cal._dup_fraction(ds) == 0.0                  # no duplicate rows
    rep = cal.structure_report(ds, ks=(2, 3), n_candidates=2000, twins=False, scan=False)
    rel = rep.relatedness
    assert rel["source"] == "ibs" and rel["flag"] and rel["high_flag"]
    assert rel["n_pairs_high"] > 100 * max(rel["n_pairs_expected_each"], 0.01)
    assert "dedup" in rep.treatments
    assert "one sample per family" in rep.recommendation
    assert any("high-identity pairs" in x for x in rep.findings)
    # with labels
    rep2 = cal.structure_report(ds, ks=(2,), n_candidates=1000, twins=False, scan=False,
                                groups=fam)
    assert rep2.relatedness["source"] == "groups" and rep2.relatedness["flag"]
    assert rep2.relatedness["n_related"] == 150 * 2 and "dedup" in rep2.treatments
    # one per family removes the flag
    keep = hgsse.samples.one_per_group(fam)
    ds1 = hgsse.Dataset.from_numpy(X[keep])
    r1 = cal.relatedness_check(ds1)
    assert not r1["flag"], r1["finding"]
    assert not cal.relatedness_check(ds1, groups=fam[keep])["flag"]
    with pytest.raises(ValueError):
        cal.relatedness_check(ds, groups=fam[:-1])
    json.dumps(rep.to_dict())


def test_relatedness_check_quiet_on_unrelated_and_structured_data():
    X, _ = S.binary_iid(800, 300, seed=12)
    assert not cal.relatedness_check(hgsse.Dataset.from_numpy(X))["flag"]
    X, _ = S.binary_mixture(800, 300, K=2, fst=0.1, seed=13)
    assert not cal.relatedness_check(hgsse.Dataset.from_numpy(X))["flag"]
    # a cross: tetrad-like frequency pinning is flagged through the dispersion check
    rng = np.random.default_rng(3)
    L = 300
    # 100 tetrads of 4 spores, 2:2 segregation at every locus
    Xc = np.concatenate([np.array([rng.permutation([0, 0, 1, 1]) for _ in range(L)]).T
                         for _ in range(100)]).astype(np.uint8)
    rc = cal.relatedness_check(hgsse.Dataset.from_numpy(Xc), expected_freq=0.5)
    assert rc["dispersion_flag"] and rc["flag"]


def test_structure_report_duplicates_and_explicit_topologies():
    X, _ = S.binary_iid(400, 120, seed=10)
    X = np.concatenate([X, X[:100]])            # 20 % duplicates
    ds = hgsse.Dataset.from_numpy(X)
    topo = {2: hgsse.Topology.split((1, 1), inner_w=1, gap_min=60)}
    rep = cal.structure_report(ds, topo, ks=(2,), n_candidates=1000, twins=False)
    assert "dedup" in rep.treatments
    with pytest.raises(ValueError):
        cal.structure_report(ds, {2: hgsse.Topology.window(3, 4)}, ks=(2,), twins=False)


# ---------------------------------------------------------------------------
# M7.2b: small-stratum merging warnings (flat vs hierarchical labels)
# ---------------------------------------------------------------------------
_HIER_SIZES = [[150, 150] + [12] * 10 for _ in range(4)]   # 4 regions, 2 big + 10 small pops


@pytest.fixture(scope="module")
def hierarchy():
    X, bg = S.binary_hierarchy(2000, _HIER_SIZES, fst_region=0.15, fst_pop=0.01,
                               maf=(0.1, 0.5), seed=0)
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
    region = np.array([f"R{x}" for x in bg.extra["region"]])
    pop = np.array([f"P{x}" for x in bg.extra["population"]])
    return ds, region, pop


def test_binary_hierarchy_truth():
    X, bg = S.binary_hierarchy(300, [[40, 10], [30]], fst_region=0.2, fst_pop=0.02, seed=1)
    assert X.shape == (80, 300) and X.dtype == np.uint8
    assert np.array_equal(np.bincount(bg.extra["population"]), [40, 10, 30])
    assert np.array_equal(np.bincount(bg.extra["region"]), [50, 30])
    assert bg.extra["region_freq"].shape == (2, 300) and bg.extra["pop_freq"].shape == (3, 300)


def test_flat_labels_warn_hierarchical_do_not(hierarchy):
    ds, region, pop = hierarchy
    with pytest.warns(hst.StrataWarning) as rec:
        flat = hst.strata_from_labels(pop)
    msg = " ".join(str(w.message) for w in rec)
    assert "29 % of the samples" in msg and "largest stratum" in msg
    assert "'region'" in msg and "'population'" in msg        # the hierarchical form
    rem = flat.report["remainders"]
    assert len(rem) == 1 and rem[0]["name"] == "*" and rem[0]["n_cells"] == 40
    assert rem[0]["top_level"] and any("hierarchical" in w for w in flat.warnings)
    assert flat.cells.shape == (ds.M,) and flat.cells.max() == 47
    with warnings.catch_warnings():
        warnings.simplefilter("error", hst.StrataWarning)
        hier = hst.strata_from_labels({"region": region, "population": pop})
        chk_h = hst.remainder_heterogeneity(hier, ds)
    assert sorted(r["name"] for r in hier.report["remainders"]) == \
        ["R0|*", "R1|*", "R2|*", "R3|*"]
    assert not chk_h["flag"] and all(r["ratio"] < 0.25 for r in chk_h["remainders"])
    # genotype check: the flat remainder pools regions
    with pytest.warns(hst.StrataWarning, match="most heterogeneous"):
        chk_f = hst.remainder_heterogeneity(flat, ds)
    r = chk_f["remainders"][0]
    print(f"\nflat remainder Fst {r['fst']:.3f} vs between strata "
          f"{chk_f['fst_between']:.3f}; hierarchical remainders "
          f"{[round(x['fst'], 3) for x in chk_h['remainders']]} vs "
          f"{chk_h['fst_between']:.3f}")
    assert chk_f["flag"] and r["ratio"] > 0.5
    json.dumps(chk_f), json.dumps(flat.summary())


def test_flat_labels_inflate_scan_hierarchical_do_not(hierarchy):
    ds, region, pop = hierarchy
    topo = hgsse.Topology.window(2, 10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", hst.StrataWarning)
        flat = hst.strata_from_labels(pop)
    with pytest.warns(hst.StrataWarning, match="most heterogeneous"):
        rf = hgsse.scan(ds, topo, top_k=10, histogram=True, strata=flat, device="cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("error", hst.StrataWarning)
        hier = hst.strata_from_labels({"region": region, "population": pop})
        rh = hgsse.scan(ds, topo, top_k=10, histogram=True, strata=hier, device="cpu")
    r0 = hgsse.scan(ds, topo, top_k=10, histogram=True, device="cpu")
    print(f"\nlambda_q95: none {r0.lambda_q95:.2f}, flat labels {rf.lambda_q95:.2f}, "
          f"hierarchical {rh.lambda_q95:.2f}")
    assert r0.lambda_q95 > 3
    assert rf.lambda_q95 > 1.4                 # the pooled global remainder
    assert 0.9 < rh.lambda_q95 < 1.15


def test_remainder_warnings_thresholds_and_structure_report(hierarchy):
    # a small remainder of a single-column labelling of few cells: still loud (flat)
    lab = np.array(["a"] * 100 + ["b"] * 100 + ["c"] * 5 + ["d"] * 5)
    with pytest.warns(hst.StrataWarning, match="hierarchical"):
        hst.strata_from_labels(lab, min_size=20)
    # hierarchical labels with a large remainder: warned for its size, no flat advice
    reg = np.array(["X"] * 60 + ["Y"] * 150)
    sub = np.array([f"s{i % 6}" for i in range(60)] + ["big"] * 150)
    with pytest.warns(hst.StrataWarning, match="holds 29 %") as rec:
        st = hst.strata_from_labels({"r": reg, "s": sub}, min_size=20)
    assert "X|*" in st.names and not any("hierarchical" in str(w.message) for w in rec)
    # a single small cell merged alone is not a pooled remainder: no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error", hst.StrataWarning)
        hst.strata_from_labels(np.array(["a"] * 100 + ["b"] * 100 + ["c"] * 5), min_size=20)
        hst.strata_from_labels(lab, min_size=20, small="keep")
    # structure_report reports the heterogeneous remainder as a finding
    ds, region, pop = hierarchy
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", hst.StrataWarning)
        flat = hst.strata_from_labels(pop)
        rep = cal.structure_report(ds, ks=(2,), strata={"flat": flat}, n_candidates=2000,
                                   twins=False, scan=False, relatedness=False)
    assert rep.params["remainder_checks"]["flat"]["flag"]
    assert any("most heterogeneous" in f for f in rep.findings)
