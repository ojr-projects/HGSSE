"""M7.10 Task 1: the aggregate twins test at k = 4 under LD on the default widening.

Regression seen on real data (validation/results/twins.md Q1, EUR founders k = 4): after
M7.6b turned widening on at k >= 3 with levels that also relax the MAF tolerance, z_rank had
mean +0.25 on a null. Cause: the targets that are short of twins at level 0 are the sparse
ones (rare sites); relaxing their MAF tolerance pairs them with more common, less sparse
twins, and the null g2 of a sparse 2^4 table is larger, so the targets rank high. The default
(``widen="auto"``) now widens the shift range only.

Synthetic design isolating the mechanism: two independent LD chains ("chromosomes") with
site frequencies on four classes {0.03, 0.2, 0.35, 0.5} that are further apart than the
default ``maf_tol`` (0.1), so the level-0 match is within the class; k = 4 cross tuples
(a pair in LD on each chain, independent block shifts), pre-specified, valid and
identifiable."""

import numpy as np
import pytest

import hgsse
from hgsse import synth

pytestmark = pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")

if hgsse.core_available():
    from hgsse._native import core
    from hgsse.calibrate import _DEFAULT_WIDEN, twin_background

M, L1, PAD = 600, 3000, 1700
CLASSES = np.array([0.03, 0.2, 0.35, 0.5])
CLASS_P = np.array([0.4, 0.2, 0.2, 0.2])


def _freqs(rng, L):
    m = rng.choice(CLASSES, size=L, p=CLASS_P)
    return np.where(rng.random(L) < 0.5, m, 1 - m)


def _data(seed):
    xa, _ = synth.binary_ld(M=M, L=L1, maf=_freqs, rho=0.5, seed=seed)
    xb, _ = synth.binary_ld(M=M, L=L1, maf=_freqs, rho=0.5, seed=seed + 10_000)
    X = np.concatenate([xa, np.zeros((M, PAD), np.uint8), xb], axis=1)   # pad = invalid
    return hgsse.Dataset.from_numpy(X, min_maf=0.01, compact=False)


def _targets(ds, rng, n):
    """Valid, identifiable cross tuples: a pair within 10 loci on each chain."""
    valid = np.asarray(ds.col_valid) != 0
    out, got = [], 0
    while got < n:
        m = 4 * n
        a = rng.integers(0, L1 - 10, m)
        b = rng.integers(0, L1 - 10, m) + L1 + PAD
        T = np.stack([a, a + rng.integers(1, 11, m), b, b + rng.integers(1, 11, m)], axis=1)
        T = np.ascontiguousarray(T[valid[T].all(axis=1)])
        u = np.asarray(core().annotate_columns(ds.bits, T, False, 0)["unidentifiable"])
        out.append(T[u == 0])
        got += int((u == 0).sum())
    return np.concatenate(out)[:n]


def _z_rank(n_sets, **kw):
    z, found = [], []
    for s in range(n_sets):
        if s % 4 == 0:
            ds = _data(s)
        T = _targets(ds, np.random.default_rng(1000 + s), 200)
        tr = twin_background(ds, T, blocks=(2, 2), block_shift="independent", seed=s,
                             n_permutations=0, selected=False, **kw)
        z.append(tr.aggregate["z_rank"])
        found.append(tr.n_found.mean())
    return np.array(z), float(np.mean(found))


@pytest.mark.slow
def test_k4_null_calibrated_on_default_widening():
    # 200 sets of 200 targets: the SE of the mean z_rank is ~0.07, so a +0.25 shift fails
    z, found = _z_rank(200)
    print(f"\ndefault widen: z_rank mean {z.mean():+.3f} sd {z.std(ddof=1):.2f} "
          f"rej {np.mean(z > 1.645):.3f}, twins found {found:.2f}")
    assert abs(z.mean()) < 0.15
    assert 0.8 < z.std(ddof=1) < 1.2
    assert np.mean(z > 1.645) < 0.08
    assert found > 7.8                       # no pool shortfall


@pytest.mark.slow
def test_k4_tolerance_widening_reproduces_the_bias():
    """The pre-M7.10 levels (widen=True: MAF tolerance x2, x4) on the same design."""
    z, found = _z_rank(60, widen=_DEFAULT_WIDEN)
    print(f"\ntolerance widening: z_rank mean {z.mean():+.3f}, twins found {found:.2f}")
    assert z.mean() > 0.15 and found > 7.9
