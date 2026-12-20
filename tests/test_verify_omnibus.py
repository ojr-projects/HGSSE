"""M17: hits.verify omnibus on the full letter table (no merging of rare letters).

docs/investigations/onehot_collapse.md: a one-hot (or any binary) channel of a multi-letter
site is a merge, so pairwise-only data give k >= 3 binary hits. The M7.4 omnibus merged the
rare letters into one "other" class and rejected such hits; the M17 omnibus drops the samples
carrying those letters instead and must be null on pairwise-only data, keep its power on a
genuine k-way term among the letters, and leave binary data unchanged.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest
from scipy import stats

import hgsse
from hgsse import Topology
from hgsse.hits import _no_kway_df, loglinear_no_kway_g2, verify

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "validation", "investigations", "onehot_collapse"))
import common as C  # noqa: E402  (the investigation's exact Potts samplers)


def _scan_top(X, r, k, min_maf=0.05):
    letters = [chr(65 + a) for a in range(r)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = hgsse.Dataset.from_numpy(X, letters, "onehot", min_maf=min_maf)
        res = hgsse.scan(ds, Topology.window(k, k - 1), top_k=1, device="cpu", n_threads=1)
    return ds, res.hits, letters


def _old_omnibus_chi2(X, active, letters):
    """The M7.4 table (kept letters + one merged "other" class) and its nominal-df χ² p."""
    k = X.shape[1]
    shape, idx = [], np.zeros(X.shape[0], np.int64)
    for j in range(k):
        act = [letters.index(s) for s in active[j].split(",")]
        lut = np.full(len(letters), len(act), np.int64)
        lut[act] = np.arange(len(act))
        v = lut[X[:, j]]
        d = len(act) + int(np.any(v == len(act)))
        idx = idx * d + np.minimum(v, d - 1)
        shape.append(d)
    tab = np.bincount(idx, minlength=int(np.prod(shape))).reshape(shape)
    g2, _ = loglinear_no_kway_g2(tab, n_boot=0)
    return float(stats.chi2.sf(g2, int(np.prod([d - 1 for d in shape]))))


def _pairwise_reps(r, k, n_rep, M, sigma_h, rare, seed):
    new_chi2, new_boot, old, dropped = [], [], [], []
    rng = np.random.default_rng(seed)
    for _ in range(n_rep):
        h, J = C.draw_model(rng, k, r, sigma_h, 1.0, "clique")   # strong couplings, all pairs
        if rare:
            for i in range(k):
                h[i][-2:] -= 2.5          # two rare letters per site: M7.4 merged them
        X = C.sample_rows(rng, C.joint(h, J, k, r), M)
        ds, hits, letters = _scan_top(X, r, k)
        if len(hits) == 0:
            continue
        v = verify(hits, X, ds, n_boot=100, seed=1, add_columns=False)
        assert v["omnibus_status"][0] == "ok"
        new_chi2.append(v["omnibus_log10_p"][0])
        new_boot.append(v["omnibus_log10_p_boot"][0])
        dropped.append(v["omnibus_dropped"][0])
        old.append(_old_omnibus_chi2(X.astype(np.int64), v["omnibus_symbols"][0], letters))
    return np.array(new_chi2), np.array(new_boot), np.array(old), np.array(dropped)


@pytest.mark.parametrize("r,sigma_h,rare", [(4, 0.5, True), (20, 1.0, False)])
def test_omnibus_null_on_pairwise_only_potts(r, sigma_h, rare):
    """(i) Pairwise-only data, strong couplings, M = 1e5: about nominal at 5 %, where the
    merged-"other" omnibus rejects most tuples."""
    n_rep = 30
    nc, nb, old, dropped = _pairwise_reps(r, 3, n_rep, 100_000, sigma_h, rare, seed=17 + r)
    assert len(nc) >= 25
    lim = stats.binom.ppf(0.99, len(nc), 0.05)            # binomial tolerance at 5 %
    assert np.sum(nc <= math.log10(0.05)) <= lim
    assert np.sum(nb <= math.log10(0.05)) <= lim
    assert np.mean(old <= 0.05) >= 0.6                     # the M7.4 table: the artefact
    assert np.mean(dropped > 0) >= 0.8                     # samples dropped, not merged


@pytest.mark.parametrize("r,k,M,w", [(4, 3, 50_000, 0.5), (20, 3, 100_000, 0.8)])
def test_omnibus_detects_genuine_kway_term(r, k, M, w):
    """(ii) A planted k-way term among the letters (one cell, on the commonest letters) on
    a moderately coupled pairwise background is detected by the fixed omnibus."""
    rng = np.random.default_rng(5)
    h, J = C.draw_model(rng, k, r, 0.5 if r == 4 else 1.0, 0.3, "clique")
    P = C.joint(h, J, k, r)
    top = tuple(int(np.argmax(P.sum(axis=tuple(a for a in range(k) if a != i))))
                for i in range(k))
    T = np.zeros((r,) * k)
    T[top] = w
    P = P * np.exp(T)
    X = C.sample_rows(rng, P / P.sum(), M)
    ds, hits, _ = _scan_top(X, r, k)
    v = verify(hits, X, ds, n_boot=100, seed=2, add_columns=False)
    assert v["omnibus_status"][0] == "ok"
    assert v["omnibus_log10_p"][0] < -6
    assert v["omnibus_log10_p_boot"][0] == pytest.approx(math.log10(1 / 101))


# M7.4 omnibus values (omni_g2, omni_log10_p_boot, omni_m, omni_cells) recorded from the
# pre-fix code on binary data: the fix must reproduce them exactly.
_GOLDEN = {
    "native_k2": dict(
        g2=[8.283945410121717, 6.323505455371702, 2.9438795502345343, 2.752157155650373,
            1.5500100666828232, 1.320872623906702],
        p=[-1.7075701760979363, -1.4065401804339552, -1.2304489213782739,
           -0.8624721360836796, -1.0086001717619175, -0.6283889300503115], cells=4),
    "native_k3": dict(
        g2=[4.215765521516172, 4.042252765581267, 3.607371315637124, 2.839818957510378,
            2.7679044250252787, 2.7528934842121124],
        p=[-1.2304489213782739, -1.7075701760979363, -0.9294189257142927,
           -1.105510184769974, -0.7075701760979364, -1.0086001717619175], cells=8),
    "native_k4": dict(
        g2=[8.182749767490652, 5.2561572405647325, 4.320439749212348, 3.6879576880755085,
            3.1542987610021083, 2.904049646693746],
        p=[-1.4065401804339552, -1.7075701760979363, -1.105510184769974,
           -0.9294189257142927, -0.8624721360836796, -0.8624721360836796], cells=16),
    "dna_biallelic_k3": dict(
        g2=[6.139623658001106, 1.623695927552978, 1.2539489000444046, 1.0738934625714744,
            0.5642399943713619],
        p=[-1.4065401804339552, -0.6283889300503115, -0.6661774909397113,
           -0.5034501934420116, -0.3458423400803435], cells=8),
}


def _binary_cases():
    rng = np.random.default_rng(11)
    X = (rng.random((3000, 8)) < 0.4).astype(np.uint8)
    X[:, 2] ^= (X[:, 0] & X[:, 1] & (rng.random(3000) < 0.5)).astype(np.uint8)
    for k in (2, 3, 4):
        ds = hgsse.Dataset.from_numpy(X, "binary", "native")
        res = hgsse.scan(ds, Topology.window(k, k + 1), top_k=6, device="cpu")
        yield f"native_k{k}", X, ds, res.hits, 7
    rng = np.random.default_rng(12)
    S = np.where(rng.random((2000, 6)) < 0.3, 2, 0)       # strictly biallelic A/G
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = hgsse.Dataset.from_numpy(S, "DNA", "major_minor")
    res = hgsse.scan(ds, Topology.window(3, 3), top_k=5, device="cpu")
    yield "dna_biallelic_k3", S, ds, res.hits, 1


def test_omnibus_unchanged_on_binary_data():
    """(iii) Binary sites: nothing to merge or drop, values identical to the M7.4 code."""
    for name, X, ds, hits, seed in _binary_cases():
        v = verify(hits, X, ds, n_boot=50, seed=seed, add_columns=False)
        g = _GOLDEN[name]
        np.testing.assert_allclose(v["omnibus_g2"], g["g2"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(v["omnibus_log10_p_boot"], g["p"], rtol=0, atol=1e-12)
        assert np.all(v["omnibus_dropped"] == 0) and np.all(v["omnibus_m"] == X.shape[0])
        assert np.all(v["omnibus_cells"] == g["cells"])
        assert np.all(v["omnibus_df"] == 1) and np.all(v["omnibus_status"] == "ok")
        assert np.all(v["omnibus_converged"])


def _kept(v, letters, k):
    return [[letters.index(s) for s in v["omnibus_symbols"][0][j].split(",")] for j in range(k)]


def test_omnibus_sparse_20_letter_fields():
    """(iv) A sparse 20-letter table: kept letters, dropped rows, df and the χ² flag."""
    rng = np.random.default_rng(8)
    M, r, k = 3000, 20, 3
    w = np.r_[40.0, 30.0, 20.0, 12.0, 8.0, 5.0, np.full(14, 0.3)]
    X = np.stack([rng.choice(r, size=M, p=w / w.sum()) for _ in range(k)], axis=1)
    X[:, 1] = np.where(rng.random(M) < 0.3, X[:, 0], X[:, 1])        # some pair structure
    ds, hits, letters = _scan_top(X, r, k, min_maf=0.03)
    dom = [s.split("|") for s in verify(hits, X, ds, n_boot=0, add_columns=False)[
        "dp_symbols"][0]]

    # without sparsity trimming: every letter with frequency >= min_freq is kept
    v = verify(hits, X, ds, n_boot=30, seed=3, add_columns=False, omnibus_min_mean=0)
    kept = _kept(v, letters, k)
    for j in range(k):
        f = np.bincount(X[:, j], minlength=r) / M
        assert set(kept[j]) == set(np.flatnonzero(f >= 0.03)) | {letters.index(d) for d in dom[j]}
    keep = np.all([np.isin(X[:, j], kept[j]) for j in range(k)], axis=0)
    assert v["omnibus_status"][0] == "ok"
    assert v["omnibus_dropped"][0] == M - keep.sum() > 0
    assert v["omnibus_m"][0] == keep.sum()
    assert v["omnibus_cells"][0] == np.prod([len(a) for a in kept])
    assert 0 < v["omnibus_df"][0] <= np.prod([len(a) - 1 for a in kept])
    assert v["omnibus_chi2_doubtful"][0] and v["omnibus_min_expected"][0] < 1
    assert np.isfinite(v["omnibus_log10_p"][0]) and np.isfinite(v["omnibus_log10_p_boot"][0])

    # trimming: rare letters are dropped until the mean cell is expected to hold
    # omnibus_min_mean samples under independence; the dominant pair is always kept
    vd = verify(hits, X, ds, n_boot=30, seed=3, add_columns=False, omnibus_min_mean=40)
    kd = _kept(vd, letters, k)
    f = [np.bincount(X[:, j], minlength=r) / M for j in range(k)]
    mean = [sum(f[j][a] for a in kd[j]) / len(kd[j]) for j in range(k)]
    protected = [{letters.index(d) for d in dom[j]} for j in range(k)]
    assert M * np.prod(mean) >= 40 or all(set(kd[j]) <= protected[j] or len(kd[j]) <= 2
                                          for j in range(k))
    for j in range(k):
        assert set(kd[j]) <= set(kept[j]) and protected[j] <= set(kd[j])
        rest = set(kept[j]) - set(kd[j])       # dropped letters are rarer than kept ones
        free = set(kd[j]) - protected[j]
        if rest and free:
            assert max(f[j][a] for a in rest) <= min(f[j][a] for a in free)
    keep = np.all([np.isin(X[:, j], kd[j]) for j in range(k)], axis=0)
    assert vd["omnibus_dropped"][0] == M - keep.sum() > v["omnibus_dropped"][0]
    assert vd["omnibus_df"][0] == np.prod([len(a) - 1 for a in kd]) >= 1   # no zero cells
    # the default (omnibus_min_mean = 10) is already met here: nothing beyond min_freq
    assert _kept(verify(hits, X, ds, n_boot=0, add_columns=False), letters, k) == kept

    # a sparser table (10 equally common letters, M = 400): zero fitted cells reduce df;
    # default trimming cannot reach a mean of 10 and stops at the dominant pair
    rng = np.random.default_rng(9)
    M2 = 400
    w2 = np.r_[np.full(10, 8.0), np.ones(10)]
    X2 = np.stack([rng.choice(r, size=M2, p=w2 / w2.sum()) for _ in range(k)], axis=1)
    X2[:, 1] = np.where(rng.random(M2) < 0.4, X2[:, 0], X2[:, 1])
    ds2, hits2, _ = _scan_top(X2, r, k, min_maf=0.03)
    v2 = verify(hits2, X2, ds2, n_boot=30, seed=3, add_columns=False, omnibus_min_mean=0)
    k2 = _kept(v2, letters, k)
    assert 0 < v2["omnibus_df"][0] < np.prod([len(a) - 1 for a in k2])   # zero fitted cells
    assert v2["omnibus_chi2_doubtful"][0] and np.isfinite(v2["omnibus_log10_p_boot"][0])
    v2d = verify(hits2, X2, ds2, n_boot=0, add_columns=False)
    dom2 = [s.split("|") for s in v2d["dp_symbols"][0]]
    assert [sorted(a) for a in _kept(v2d, letters, k)] == [
        sorted(letters.index(d) for d in dj) for dj in dom2]
    assert v2d["omnibus_chi2_doubtful"][0]

    # min_freq = 0 and no trimming: every observed letter is kept, nothing is dropped
    v0 = verify(hits, X, ds, n_boot=0, min_freq=0.0, omnibus_min_mean=0, add_columns=False)
    assert v0["omnibus_dropped"][0] == 0 and v0["omnibus_m"][0] == M
    assert math.isnan(v0["omnibus_log10_p_boot"][0])
    # statuses: beyond n_omnibus, above max_omnibus_cells
    assert verify(hits, X, ds, n_boot=0, n_omnibus=0, add_columns=False)[
        "omnibus_status"][0] == "skipped"
    vt = verify(hits, X, ds, n_boot=0, max_omnibus_cells=4, add_columns=False)
    assert vt["omnibus_status"][0] == "too_large" and math.isnan(vt["omnibus_g2"][0])
    # the summary counts statuses; the symbols column exports as a list column
    h = hits
    verify(h, X, ds, n_boot=0)
    assert h.meta["verify"]["omnibus_status"] == {"ok": 1}
    assert h.to_arrow().column("omnibus_symbols").type.value_type is not None


def test_no_kway_df_zero_adjustment():
    """df = cells with a positive fit − rank of the margin design on them: nominal for a
    positive table; a zero 2-margin cell of a 3x3x3 table removes 3 cells and 1 parameter."""
    rng = np.random.default_rng(1)
    t = rng.integers(5, 50, size=(3, 3, 3)).astype(float)
    assert _no_kway_df(t, 3) == (8.0, 0)
    t[0, 0, :] = 0
    from hgsse.hits import _ipf_no_kway
    fit, _, conv = _ipf_no_kway(t[None], 3, return_info=True)
    assert conv
    assert _no_kway_df(fit[0], 3) == (6.0, 3)


def test_omnibus_independent_of_blas_threads():
    """The fit uses no BLAS: identical output with 1 and 4 BLAS / OpenMP threads."""
    code = (
        "import sys, warnings; sys.path.insert(0, %r); sys.path.insert(0, %r)\n"
        "import numpy as np, hgsse, common as C\n"
        "from hgsse.hits import verify\n"
        "rng = np.random.default_rng(3)\n"
        "h, J = C.draw_model(rng, 3, 20, 1.0, 1.0, 'clique')\n"
        "X = C.sample_rows(rng, C.joint(h, J, 3, 20), 20000)\n"
        "warnings.simplefilter('ignore')\n"
        "ds = hgsse.Dataset.from_numpy(X, [chr(65 + a) for a in range(20)], 'onehot', min_maf=0.03)\n"
        "res = hgsse.scan(ds, hgsse.Topology.window(3, 2), top_k=2, device='cpu', n_threads=1)\n"
        "v = verify(res.hits, X, ds, n_boot=40, seed=4, add_columns=False)\n"
        "print(repr([float(x) for x in v['omnibus_g2']] + [float(x) for x in v['omnibus_df']]"
        " + [float(x) for x in v['omnibus_log10_p']] + [float(x) for x in v['omnibus_log10_p_boot']]))\n"
    ) % (os.path.join(ROOT, "python"),
         os.path.join(ROOT, "validation", "investigations", "onehot_collapse"))
    outs = []
    for nt in ("1", "4"):
        env = dict(os.environ, OMP_NUM_THREADS=nt, OPENBLAS_NUM_THREADS=nt, MKL_NUM_THREADS=nt)
        outs.append(subprocess.run([sys.executable, "-c", code], env=env, check=True,
                                   capture_output=True, text=True).stdout)
    assert outs[0] == outs[1] and outs[0].startswith("[")
