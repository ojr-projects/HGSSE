"""M7.2 sample hygiene helpers (hgsse.samples): synthetic, seeded, fast."""

import itertools

import numpy as np
import pytest

import hgsse
from hgsse import samples as S


# ---------------------------------------------------------------------------------------
# collapse_duplicates
# ---------------------------------------------------------------------------------------
def test_collapse_duplicates_int_first_occurrence_order():
    X = np.array([[0, 1, 1], [1, 1, 0], [0, 1, 1], [2, 0, 0], [1, 1, 0], [0, 1, 1]])
    d = S.collapse_duplicates(X)
    u, c, idx = d
    np.testing.assert_array_equal(u, X[[0, 1, 3]])
    np.testing.assert_array_equal(c, [3, 2, 1])
    np.testing.assert_array_equal(idx, [0, 1, 0, 2, 1, 0])
    np.testing.assert_array_equal(d.first, [0, 1, 3])
    np.testing.assert_array_equal(u[idx], X)
    assert d.n_unique == 3 and d.n_samples == 6
    assert d.duplicate_fraction == pytest.approx(0.5)
    assert d.summary()["max_count"] == 3


@pytest.mark.parametrize("form", ["list_str", "list_bytes", "array_U", "array_S1", "array_U1"])
def test_collapse_duplicates_input_forms(form):
    rng = np.random.default_rng(1)
    base = ["".join(rng.choice(list("ACGT"), 12)) for _ in range(50)]
    reads = [base[i] for i in rng.integers(0, 50, 400)]
    if form == "list_str":
        seq = reads
    elif form == "list_bytes":
        seq = [r.encode() for r in reads]
    elif form == "array_U":
        seq = np.array(reads)
    elif form == "array_S1":
        seq = np.array([list(r) for r in reads], dtype="S1")
    else:
        seq = np.array([list(r) for r in reads], dtype="U1")
    d = S.collapse_duplicates(seq)
    # reference: dict in first-occurrence order
    ref = {}
    for r in reads:
        ref[r] = ref.get(r, 0) + 1
    assert d.n_unique == len(ref)
    np.testing.assert_array_equal(d.counts, list(ref.values()))
    if form.startswith("list"):
        assert isinstance(d.unique, list)
        back = [d.unique[i] for i in d.index]
        assert back == list(seq)
    else:
        np.testing.assert_array_equal(np.asarray(d.unique)[d.index], seq)
    # deterministic
    d2 = S.collapse_duplicates(seq)
    np.testing.assert_array_equal(d.index, d2.index)


def test_collapse_duplicates_unequal_lengths_and_floats():
    d = S.collapse_duplicates(["AC", "ACG", "AC", "T"])
    assert d.unique == ["AC", "ACG", "T"]
    np.testing.assert_array_equal(d.counts, [2, 1, 1])
    F = np.array([[0.0, np.nan], [-0.0, np.nan], [1.0, 2.0]])
    d = S.collapse_duplicates(F)
    np.testing.assert_array_equal(d.counts, [2, 1])


def test_collapse_duplicates_feeds_dataset():
    rng = np.random.default_rng(2)
    base = ["".join(rng.choice(list("ACGT"), 10)) for _ in range(300)]
    reads = [base[i] for i in rng.integers(0, 300, 1000)]
    d = S.collapse_duplicates(reads)
    ds = hgsse.Dataset.from_numpy(d.unique, alphabet="DNA", reduction="R/Y", min_maf=0.0)
    assert ds.M == d.n_unique == len(set(reads))


# ---------------------------------------------------------------------------------------
# identity
# ---------------------------------------------------------------------------------------
def _ident_ref(a, b, ignore_missing):
    both = (a >= 0) & (b >= 0)
    same = (a == b) & both
    if ignore_missing:
        return same.sum() / both.sum() if both.sum() else 0.0
    return same.sum() / a.size


def _greedy_ref(codes, thr, ignore_missing=True, assign="best"):
    reps, labels = [], []
    for i in range(codes.shape[0]):
        ids = [_ident_ref(codes[i], codes[r], ignore_missing) for r in reps]
        ok = [j for j, v in enumerate(ids) if v >= thr]
        if not ok:
            labels.append(len(reps))
            reps.append(i)
        elif assign == "first":
            labels.append(ok[0])
        else:
            labels.append(int(np.argmax(ids)))
    return np.array(labels), np.array(reps)


def _clustered_codes(rng, M=120, L=30, n_clades=6, mut=0.08, gap=0.1, S_=5):
    roots = rng.integers(0, S_, (n_clades, L))
    lab = rng.integers(0, n_clades, M)
    X = roots[lab].copy()
    flip = rng.random((M, L)) < mut
    X[flip] = rng.integers(0, S_, int(flip.sum()))
    X[rng.random((M, L)) < gap] = -1
    return X.astype(np.int16), lab


@pytest.mark.parametrize("ignore_missing", [True, False])
@pytest.mark.parametrize("assign", ["best", "first"])
@pytest.mark.parametrize("block", [7, 1024])
def test_identity_clusters_matches_bruteforce(ignore_missing, assign, block):
    rng = np.random.default_rng(3)
    X, _ = _clustered_codes(rng)
    for thr in (0.5, 0.75, 0.9):
        ref_lab, ref_rep = _greedy_ref(X, thr, ignore_missing, assign)
        ic = S.identity_clusters(X, thr, ignore_missing=ignore_missing, assign=assign,
                                 block=block)
        np.testing.assert_array_equal(ic.representatives, ref_rep)
        np.testing.assert_array_equal(ic.labels, ref_lab)
        assert ic.sizes.sum() == X.shape[0]
        np.testing.assert_array_equal(ic.labels[ic.representatives], np.arange(ic.n_clusters))
        assert np.all(ic.identity[ic.representatives] == 1.0)
        assert np.all(ic.identity >= thr - 1e-12)
        assert ic.keep_mask().sum() == ic.n_clusters


def test_identity_clusters_recovers_clades_and_characters():
    rng = np.random.default_rng(4)
    X, lab = _clustered_codes(rng, M=200, L=60, n_clades=4, mut=0.05, gap=0.05, S_=20)
    ic = S.identity_clusters(X, 0.7)
    assert ic.n_clusters == 4
    assert S.compare_groups(ic.labels, lab)["adjusted_rand"] == pytest.approx(1.0)
    # the same alignment as characters ('-' = gap) gives the same clusters
    AA = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    chars = np.where(X >= 0, AA[np.maximum(X, 0)], "-").astype("U1")
    ic2 = S.identity_clusters(chars, 0.7)
    np.testing.assert_array_equal(ic.labels, ic2.labels)
    strings = ["".join(r) for r in chars]
    np.testing.assert_array_equal(S.identity_clusters(strings, 0.7).labels, ic.labels)
    # threshold 1.0 on duplicates == collapse_duplicates (no missing)
    Y = rng.integers(0, 3, (60, 5))
    Y[30:] = Y[:30]
    np.testing.assert_array_equal(S.identity_clusters(Y, 1.0).labels,
                                  S.collapse_duplicates(Y).index)


def test_identity_missing_conventions():
    a = np.array([[0, 1, 2, -1], [0, 1, -1, -1]])
    P = S.pairwise_identity(a)
    assert P[0, 1] == pytest.approx(1.0)               # 2 of 2 shared observed positions
    P = S.pairwise_identity(a, ignore_missing=False)
    assert P[0, 1] == pytest.approx(0.5)               # 2 of L = 4
    assert P[1, 1] == pytest.approx(0.5)               # missing never matches missing
    # explicit missing characters
    c = ["AC-N", "ACGN"]
    assert S.pairwise_identity(c)[0, 1] == pytest.approx(1.0)
    assert S.pairwise_identity(c, missing="-N")[0, 1] == pytest.approx(1.0)
    assert S.pairwise_identity(c, ignore_missing=False, missing="-N")[0, 1] == pytest.approx(0.5)
    # no overlap -> 0
    assert S.pairwise_identity(np.array([[0, -1], [-1, 0]]))[0, 1] == 0.0


def test_identity_clusters_strata_helper():
    rng = np.random.default_rng(5)
    X, _ = _clustered_codes(rng, M=150, n_clades=3, mut=0.03, gap=0.0)
    X = np.concatenate([X, rng.integers(0, 5, (10, X.shape[1])).astype(np.int16)])
    ic = S.identity_clusters(X, 0.8)
    gs = ic.strata(min_size=20)
    assert gs.n_large_groups == 3
    assert gs.n_strata == 4                   # 3 clades + merged remainder of singletons
    assert np.sum(gs.labels == -1) == 10


# ---------------------------------------------------------------------------------------
# relatedness
# ---------------------------------------------------------------------------------------
def _tetrads(rng, n_tetrads=60, L=400):
    """Haploid spores of a cross: each tetrad is 2:2 at every marker."""
    rows, fam = [], []
    for t in range(n_tetrads):
        a = rng.integers(0, 2, L)
        b = rng.integers(0, 2, L)          # second pair: independent assortment per marker
        rows += [a, 1 - a, b, 1 - b]
        fam += [t] * 4
    return np.array(rows, np.uint8), np.array(fam)


def test_relatedness_tetrad_signature_and_groups():
    rng = np.random.default_rng(6)
    X, fam = _tetrads(rng)
    r = S.relatedness(X, group="low", low=0.3, high=0.7)
    # complementary spores: IBS 0 -> heavy low tail, no high tail
    assert r.n_pairs_low >= 120 and r.n_pairs_high == 0
    assert r.all_pairs and r.n_pairs == X.shape[0] * (X.shape[0] - 1) // 2
    assert r.freq_sd_observed == pytest.approx(0.0, abs=1e-12)   # pinned at 0.5
    assert r.freq_sd_ratio < 0.1
    # groups: each complementary pair is linked; the pairs of a tetrad are unrelated, so
    # groups are halves of tetrads -> precision 1, recall 1/3 (2 of 6 pairs per tetrad)
    cmp = S.compare_groups(r.groups, fam)
    assert cmp["pair_precision"] == pytest.approx(1.0)
    assert cmp["pair_recall"] == pytest.approx(1 / 3)
    d = r.to_dict()
    assert d["n_groups"] == 120 and d["group_size_counts"] == {2: 120}


def test_relatedness_brute_force_and_sampled():
    rng = np.random.default_rng(7)
    X = rng.integers(0, 2, (50, 80)).astype(np.int8)
    X[5] = X[4]                                    # a duplicate pair (IBS 1)
    X[rng.random(X.shape) < 0.05] = -1             # missing -> one-hot path
    r = S.relatedness(X, low=0.4, high=0.9, expected_freq=None)
    v = np.array([_ident_ref(X[i], X[j], True) for i, j in itertools.combinations(range(50), 2)])
    assert r.n_pairs == v.size
    assert r.ibs_mean == pytest.approx(v.mean())
    assert r.ibs_sd == pytest.approx(v.std())
    assert r.n_pairs_high == int(np.sum(v > 0.9)) >= 1
    assert r.n_pairs_low == int(np.sum(v < 0.4))
    assert r.freq_sd_binomial is None
    assert abs(r.quantiles[0.5] - np.median(v)) < 2e-3
    # sampled mode is seeded and close
    rs = S.relatedness(X, max_pairs=10, n_pairs=5000, seed=1)
    rs2 = S.relatedness(X, max_pairs=10, n_pairs=5000, seed=1)
    assert not rs.all_pairs and rs.ibs_mean == rs2.ibs_mean
    assert abs(rs.ibs_mean - v.mean()) < 0.01
    with pytest.raises(ValueError):
        S.relatedness(X, max_pairs=10, group="low")
    # marker step
    r10 = S.relatedness(X, ibs_markers=2)
    assert r10.n_markers_ibs == 40 and r10.n_markers_freq == 80


# ---------------------------------------------------------------------------------------
# groups -> selections / strata
# ---------------------------------------------------------------------------------------
def test_one_per_group():
    g = np.array([3, 3, 1, 1, 1, 7, 3, 9])
    sel = S.one_per_group(g, seed=0)
    assert sel.size == 4 and np.unique(g[sel]).size == 4
    np.testing.assert_array_equal(sel, S.one_per_group(g, seed=0))
    np.testing.assert_array_equal(S.one_per_group(g, method="first"), [0, 2, 5, 7])
    # random choice is spread over members
    picks = {tuple(S.one_per_group(g, seed=s).tolist()) for s in range(40)}
    assert len(picks) >= 4
    g2 = np.array(["a", "b", "a"])
    assert S.one_per_group(g2, method="first").tolist() == [0, 1]


def test_strata_from_groups_modes():
    g = np.array([0] * 30 + [1] * 25 + [2] * 3 + [3] * 2 + [4] * 4)
    m = S.strata_from_groups(g, min_size=20)
    assert m.n_large_groups == 2 and m.n_small_groups == 3 and m.n_samples_small == 9
    assert set(m.labels.tolist()) == {0, 1, -1} and m.n_strata == 3 and m.n_counted == 2
    assert any("will be skipped" in w for w in m.warnings)
    d = S.strata_from_groups(g, min_size=20, small="drop")
    assert d.keep.sum() == 55 and set(d.labels[d.keep].tolist()) == {0, 1}
    k = S.strata_from_groups(g, min_size=20, small="keep")
    assert k.n_strata == 5 and k.n_counted == 2
    # family-sized groups: strata cannot express them
    fam = np.repeat(np.arange(100), 4)
    f = S.strata_from_groups(fam)
    assert f.n_large_groups == 0 and any("cannot express" in w for w in f.warnings)
    with pytest.raises(ValueError):
        S.strata_from_groups(g, small="nope")


def test_compare_groups():
    t = np.array([0, 0, 0, 1, 1, 2])
    c = S.compare_groups(t, t)
    assert c["adjusted_rand"] == pytest.approx(1.0) and c["frac_true_groups_exact"] == 1.0
    c = S.compare_groups(np.arange(6), t)       # all singletons
    assert c["pair_precision"] is None and c["pair_recall"] == 0.0
    c = S.compare_groups([0, 0, 1, 1, 1, 2], t)
    assert c["pair_precision"] == pytest.approx(2 / 4)
    assert c["pair_recall"] == pytest.approx(2 / 4)
    assert c["frac_true_groups_exact"] == pytest.approx(1 / 3)


# ---------------------------------------------------------------------------------------
# clean_alignment
# ---------------------------------------------------------------------------------------
def test_clean_alignment_rows_cols_and_report():
    rows = ["ACDEF-", "ACDEFG", "A-----", "ACDQFG", "ACD-FG"]
    cl = S.clean_alignment(rows, max_col_gap=0.25, max_row_gap=0.2)
    # column gaps: 0, .2, .2, .4, .2, .4 -> keep 0,1,2,4; then row 2 has 3/4 gaps
    np.testing.assert_array_equal(cl.cols, [0, 1, 2, 4])
    np.testing.assert_array_equal(cl.rows, [0, 1, 3, 4])
    assert cl.matrix == ["ACDF", "ACDF", "ACDF", "ACDF"]
    rep = cl.report
    assert rep["n_rows_dropped"] == 1 and rep["n_cols_dropped"] == 2
    assert rep["residual_gap_rate"] == 0.0
    # ladder with min_cols relaxes the column threshold
    cl2 = S.clean_alignment(rows, max_col_gap=(0.1, 0.3, 0.5), min_cols=5, max_row_gap=0.5)
    assert cl2.col_gap_threshold == 0.5 and cl2.cols.size == 6
    cl3 = S.clean_alignment(rows, max_col_gap=(0.1, 0.15), min_cols=5)
    assert cl3.col_gap_threshold == 0.15       # none reaches min_cols -> last value
    # character matrix input returns a matrix; X as missing on request
    A = np.array([list(r) for r in ["AXC", "AAC", "A-C"]], dtype="S1")
    c4 = S.clean_alignment(A, max_col_gap=0.0, missing="-X")
    np.testing.assert_array_equal(c4.cols, [0, 2])
    assert c4.matrix.shape == (3, 2)


def test_clean_alignment_matches_ad_hoc_rule():
    """The rule validation/msa.py used before M7.2 (core columns, then <= 10 % row gaps)."""
    rng = np.random.default_rng(8)
    codes = rng.integers(0, 20, (300, 90)).astype(np.int8)
    colrate = rng.uniform(0, 0.6, 90)
    codes[rng.random(codes.shape) < colrate] = -1
    codes[:20, 10:70] = -1                     # fragments
    gap = codes < 0
    gf = gap.mean(axis=0)
    q = next((q for q in (0.1, 0.2, 0.3, 0.5, 0.7) if np.sum(gf <= q) >= 30), 0.9)
    cc = np.flatnonzero(gf <= q)
    rr = np.flatnonzero(gap[:, cc].mean(axis=1) <= 0.1)
    cl = S.clean_alignment(codes, max_col_gap=(0.1, 0.2, 0.3, 0.5, 0.7, 0.9), min_cols=30,
                           max_row_gap=0.1)
    np.testing.assert_array_equal(cl.cols, cc)
    np.testing.assert_array_equal(cl.rows, rr)
    np.testing.assert_array_equal(cl.matrix, codes[np.ix_(rr, cc)])


def test_lazy_export():
    assert hgsse.samples is S
