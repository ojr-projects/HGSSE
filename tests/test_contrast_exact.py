"""M9c: exact conditional p-value of the group contrast beyond two unstratified groups.

Gate B1: the engine (``_core.exact_log10_p_contrast``, truncated enumeration) agrees with the
pure-Python reference (``reference.exact_log10_p_contrast_cells``, full supports) and with an
independent brute force over every cell's shift (all u vectors with sum 0, aggregated by
group totals) to 1e-9 in log10 p on small tables; with Monte Carlo draws of the conditional
null on moderate tables. Two groups of one cell each reproduce the M9 function bit for bit.
Gate B2 (quick form): on sparse null tables the exact p rejects at most at the nominal rate.
"""

import itertools
import math
import warnings

import numpy as np
import pytest
from scipy import special

import hgsse
from hgsse import reference as R
from hgsse import synth as S

pytestmark = pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")


def core():
    from hgsse._native import core as c
    return c()


def engine(t, g, G, min_size=1, max_points=None):
    kw = {} if max_points is None else dict(max_points=max_points)
    return core().exact_log10_p_contrast(np.ascontiguousarray(t, dtype=np.int64),
                                         np.ascontiguousarray(g, dtype=np.int32), G, min_size,
                                         **kw)


def brute_force(t, g, G, min_size=1):
    """Independent definition: every cell's own support, all u vectors with sum 0."""
    t = np.asarray(t, dtype=np.int64)
    g = np.asarray(g)
    inf = R.stratum_informative(t, min_size) & (g >= 0)
    k = R._k_of(t[0])
    s = R.sign_vector(k)
    cells = np.flatnonzero(inf)
    gids = sorted({int(g[i]) for i in cells})
    if len(gids) < 2:
        return 0.0
    sup = []
    for i in cells:
        lo = -int(np.min(t[i][s < 0]))
        hi = int(np.min(t[i][s > 0]))
        sup.append(range(lo, hi + 1))
    mass = {}
    for u in itertools.product(*sup):
        if sum(u) != 0:
            continue
        lw = 0.0
        for i, ui in zip(cells, u):
            lw -= float(np.sum(special.gammaln(t[i] - ui * s + 1.0)))
        V = tuple(sum(ui for i, ui in zip(cells, u) if g[i] == j) for j in gids)
        mass[V] = np.logaddexp(mass.get(V, -np.inf), lw)
    lp = np.array(list(mass.values()))
    lp0 = mass[tuple(0 for _ in gids)]
    sel = lp <= lp0 + math.log1p(1e-7)
    return min(0.0, float(special.logsumexp(lp[sel]) - special.logsumexp(lp)) / math.log(10))


def _cases():
    rng = np.random.default_rng(2024)
    out = []
    # (k, groups of cells, max count); every design of Part B, small enough for brute force
    designs = [
        (2, [0, 0, 1, 1]),            # two groups x 2 strata
        (2, [0, 0, 0, 1, 1, 1]),      # two groups x 3 strata
        (3, [0, 0, 1, 1]),
        (2, [0, 1, 2]),               # three groups, no strata
        (2, [0, 1, 2, 3]),            # four groups
        (3, [0, 1, 2]),
        (2, [0, 0, 1, 1, 2, 2]),      # three groups x 2 strata
        (2, [0, -1, 1, 1, 2]),        # a left-out cell, unequal strata per group
    ]
    for k, g in designs:
        for rep in range(6):
            hi = 4 if len(g) >= 5 else 6
            t = rng.integers(0, hi + 1, size=(len(g), 1 << k))
            if rep == 0:
                t[0, :] = 0
                t[0, -1] = 3                    # unidentifiable cell
            if rep == 1:
                t[:, 0] += 15                   # unbalanced
            out.append((k, np.asarray(g), t))
    return out


@pytest.mark.parametrize("case", range(48))
def test_b1_engine_reference_brute_force(case):
    k, g, t = _cases()[case]
    G = int(g.max()) + 1
    bf = brute_force(t, g, G)
    ref = R.exact_log10_p_contrast_cells(t, g, G, 1)
    e = engine(t, g, G)
    assert not e["capped"]
    assert abs(ref - bf) <= 1e-9
    assert abs(e["log10_p"] - bf) <= 1e-9


def test_two_groups_one_cell_bit_identical_to_m9():
    rng = np.random.default_rng(5)
    for k in (2, 3, 4):
        for _ in range(20):
            t = rng.integers(0, 30, size=(2, 1 << k))
            old = core().exact_log10_p_contrast2(t[0], t[1], 1)
            new = engine(t, [0, 1], 2)["log10_p"]
            assert new == old
            assert abs(new - R.exact_log10_p_contrast(t[0], t[1], 1)) <= 1e-9


def test_untestable_and_min_size():
    t = np.array([[3, 4, 5, 6], [0, 0, 0, 9], [2, 2, 2, 2]])
    assert engine(t, [0, 1, 1], 2)["log10_p"] == engine(t, [0, -1, 1], 2)["log10_p"]
    assert engine(t, [0, 1, -1], 2)["log10_p"] == 0.0     # second group unidentifiable
    assert engine(t, [0, 1, 2], 3, min_size=10)["log10_p"] == 0.0  # only one cell >= 10
    assert R.exact_log10_p_contrast_cells(t, [0, 1, -1], 2, 1) == 0.0


def test_cap_reports_nan():
    rng = np.random.default_rng(1)
    t = rng.integers(200, 400, size=(4, 4))
    e = engine(t, [0, 1, 2, 3], 4, max_points=1000)
    assert e["capped"] and math.isnan(e["log10_p"])
    e2 = engine(t, [0, 1, 2, 3], 4)
    assert not e2["capped"] and e2["log10_p"] <= 0.0


@pytest.mark.parametrize("k,g,n", [(2, [0, 0, 1, 1], 40), (2, [0, 1, 2], 40),
                                   (3, [0, 1, 2, 3], 25), (2, [0, 0, 1, 1, 2, 2], 30)])
def test_engine_matches_reference_moderate(k, g, n):
    """Moderate tables (supports in the tens to hundreds): engine (truncated) = reference
    (full supports)."""
    rng = np.random.default_rng(len(g) * 10 + k)
    g = np.asarray(g)
    for _ in range(4):
        t = rng.integers(n // 4, n, size=(len(g), 1 << k))
        ref = R.exact_log10_p_contrast_cells(t, g, int(g.max()) + 1, 1)
        e = engine(t, g, int(g.max()) + 1)
        assert abs(e["log10_p"] - ref) <= 1e-9


@pytest.mark.parametrize("k,g", [(2, [0, 0, 1, 1]), (2, [0, 1, 2]), (3, [0, 0, 1, 1, 2, 2])])
def test_monte_carlo_conditional_null(k, g):
    """Monte Carlo of the conditional null (independent cell shifts kept when they sum to 0):
    the fraction of draws at most as probable as the observed point matches the exact p."""
    rng = np.random.default_rng(7 + k + len(g))
    g = np.asarray(g)
    G = int(g.max()) + 1
    t = rng.integers(3, 25, size=(len(g), 1 << k))
    t[0] += np.array([6, 0, 0, 6] * (1 << (k - 2)))  # some contrast, p well inside (0, 1)
    p = 10 ** engine(t, g, G)["log10_p"]
    V = R.exact_contrast_null_sample(t, g, G, 1, n=4000, rng=11)
    # log P(V) from the reference's group weights
    s = R.sign_vector(k)
    inf = R.stratum_informative(t, 1)
    sup = [R._group_log_weights(t, np.flatnonzero(inf & (g == j)), s) for j in range(G)]

    def lp(v):
        return sum(w[x - lo] for (lo, w), x in zip(sup, v))
    lp0 = lp([0] * G)
    hits = np.mean([lp(v) <= lp0 + math.log1p(1e-7) for v in V])
    se = math.sqrt(max(p * (1 - p), 1e-4) / len(V))
    assert abs(hits - p) <= 4.5 * se, (hits, p)


def test_b2_quick_sparse_null_not_anticonservative():
    """Sparse null tables (three groups x two strata sharing one k-way term): the exact p
    rejects at <= 5 % + binomial error."""
    rng = np.random.default_rng(3)
    k = 2
    rej, n = 0, 300
    for rep in range(n):
        tabs = []
        x = np.arange(1 << k)
        bits = (x[:, None] >> np.arange(k)) & 1
        for cell in range(6):
            beta = rng.normal(0.0, 0.7, k)           # main effects free per cell
            m = np.exp(bits @ beta + 0.8 * R.sign_vector(k) / 4)   # shared k-way term
            tabs.append(rng.poisson(m * rng.uniform(1.0, 4.0)))
        t = np.asarray(tabs)
        lp = engine(t, [0, 0, 1, 1, 2, 2], 3)["log10_p"]
        rej += lp <= math.log10(0.05)
    assert rej / n <= 0.05 + 2 * math.sqrt(0.05 * 0.95 / n)


def _scan_ds(seed=4):
    X, groups, _ = S.binary_groups_blocks([500, 300, 250], 8, 2,
                                          theta=np.array([0.0, 2.0, 0.0]), seed=seed)
    return hgsse.Dataset.from_numpy(X), groups


def test_scan_hits_exact_for_every_design():
    ds, groups = _scan_ds()
    topo = hgsse.Topology.window(2, 4)
    rng = np.random.default_rng(0)
    strata = rng.integers(0, 2, ds.M)
    for lab, st in ((groups, None), ((groups > 0).astype(int), strata), (groups, strata)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            h = hgsse.scan(ds, topo, contrast=lab, strata=st, top_k=10, device="cpu").hits
        assert np.all(np.isfinite(h.log10_p_exact))
        assert not np.any(h.exact_capped)
        assert "conditional" in h.meta["contrast"]["exact_p"]
        # the column equals the engine on the hit's cell tables
        cs = hgsse.contrast.build_contrast(lab, ds.bits, strata=st)
        a = cs.annotate(np.asarray(h.columns), exact=True)
        np.testing.assert_array_equal(a["log10_p_exact"], h.log10_p_exact)
        for i in range(len(h)):
            ref = R.exact_log10_p_contrast_cells(a["cell_table"][i], cs.cell_group,
                                                 cs.n_groups, cs.min_stratum_size)
            assert abs(ref - h.log10_p_exact[i]) <= 1e-9


def test_scan_exact_capped_column():
    ds, groups = _scan_ds(5)
    topo = hgsse.Topology.window(2, 4)
    import hgsse.contrast as C
    old = C.EXACT_MAX_POINTS
    try:
        C.EXACT_MAX_POINTS = 10
        h = hgsse.scan(ds, topo, contrast=groups, top_k=5, device="cpu").hits
    finally:
        C.EXACT_MAX_POINTS = old
    assert np.all(h.exact_capped) and np.all(np.isnan(h.log10_p_exact))
    assert np.all(np.isfinite(h.log10_p))


@pytest.mark.parametrize("g", [[0, 1, 2], [0, 1, 2, 3], [0, 0, 1, 1], [0, 0, 1, 1, 2, 2]])
def test_engine_matches_reference_strong_contrast(g):
    """Tiny p (the engine walks only the flanks of each slice beyond the threshold): engine =
    reference (full supports) to 1e-9 in log10 p, from p ~ 0.5 down to p < 1e-20."""
    rng = np.random.default_rng(len(g))
    g = np.asarray(g)
    G = int(g.max()) + 1
    s = R.sign_vector(2)
    seen_small = False
    for eff in (0, 6, 15, 30, 50):
        for _ in range(2):
            t = rng.integers(15, 40, size=(len(g), 4))
            t[g == 0] += np.maximum(eff * s, 0)            # group 0: strong positive term
            t[g == G - 1] += np.maximum(-eff * s, 0)       # last group: negative term
            ref = R.exact_log10_p_contrast_cells(t, g, G, 1)
            e = engine(t, g, G)
            assert not e["capped"]
            assert abs(e["log10_p"] - ref) <= 1e-9 * max(1.0, abs(ref)), (eff, ref, e)
            seen_small |= ref < -20
    assert seen_small
