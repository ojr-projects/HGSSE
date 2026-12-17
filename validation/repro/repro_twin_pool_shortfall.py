# FIXED in M7.6b (pool drawn in rounds, calibrate._twin_pool_rounds; tests/test_twins_defaults.py):
# after the fix both draws below find 8.00 twins per target.
#
# Minimal reproduction: twin_background's replacement pool for unidentifiable twins is fixed at
# n_twins + n_twins // 2 + 2 candidate shifts (14 for n_twins = 8). When most nearby tuples are
# unidentifiable (k = 4 under strong LD: ~94 % of random EUR chr21 x chr22 2+2 tuples), targets
# get ~1 twin although hundreds of eligible identifiable shifts exist. widen=True only adds three
# more pools of 14. Found in validation/twins.py (M7.6); synthetic data here.
#
# Proposed fix (calibrate.twin_background): draw the pool in rounds -- for targets that still
# have fewer than n_twins identifiable twins after a pool, score the next pool of eligible shifts
# in key order (e.g. doubling n_pool up to the number of eligible shifts, or a cap such as
# 64 * n_twins), before moving to the next widen level. Key order and nestedness are unchanged
# (the first n identifiable twins in key order are the same for every pool size), so results
# for targets that are already complete do not change.
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "python"))
import numpy as np, hgsse
from hgsse import calibrate as cal
from hgsse._native import core

rng = np.random.default_rng(0)
M, Lc = 800, 600
# two "chromosomes" of LD blocks: haplotypes copied from 2 founders per 30-locus block, 0.5 % noise
X = np.zeros((M, 2 * Lc), np.uint8)
for b in range(0, 2 * Lc, 30):
    f = rng.integers(0, 2, (2, 30), dtype=np.uint8)
    X[:, b:b + 30] = f[rng.integers(0, 2, M)] ^ (rng.random((M, 30)) < 0.005)
ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
n = 3000
s1, s2 = rng.integers(0, Lc - 6, n), rng.integers(Lc, 2 * Lc - 6, n)
T = np.stack([s1, s1 + rng.integers(1, 6, n), s2, s2 + rng.integers(1, 6, n)], 1)
T = T[np.asarray(ds.col_valid)[T].all(1)]
a = core().annotate_columns(ds.bits, np.ascontiguousarray(T), False, 0)
print(f"unidentifiable fraction of random 2+2 tuples: {a['unidentifiable'].mean():.3f}")
T = T[a["unidentifiable"] == 0][:200]
kw = dict(blocks=(2, 2), block_shift="independent", n_permutations=0, max_shift=200)
for w in (None, True):
    tr = cal.twin_background(ds, T, 8, widen=w, **kw)
    print(f"n_twins=8 widen={w}: mean twins found {tr.n_found.mean():.2f}, "
          f"short {tr.shortfall.mean():.1%}")
# the same targets with a deeper pool (n_twins=64, keep the first 8 in key order)
tr = cal.twin_background(ds, T, 64, **kw)
print(f"n_twins=64 (pool 98): targets with >= 8 identifiable twins "
      f"{np.mean(tr.n_found >= 8):.1%}; mean found {tr.n_found.mean():.1f}")
