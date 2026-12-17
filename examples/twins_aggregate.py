"""Matched local background ("k-twins"): an aggregate test of many weak, pre-specified
targets, and the pooled-twin calibration of scan hits.

    .venv/bin/python examples/twins_aggregate.py

3000 target triples are fixed in advance (think: tuples anchored at known events). Each
carries a weak 3-way interaction, far below any Bonferroni threshold on its own. Each
target is compared with n nearby, frequency-matched twin triples of the same shape, and the
per-target contrasts are summed. Takes a few seconds on a CPU.
"""

import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import hgsse  # noqa: E402
from hgsse import synth  # noqa: E402
from hgsse.calibrate import log10_p_chi2_1, twin_background  # noqa: E402

# 1. LD background with 3000 pre-specified target triples (offsets 0, 1, 3), each with a
#    weak planted 3-way term (about 3 samples per cell out of 2000).
X, _ = synth.binary_ld(M=2000, L=30_200, maf=(0.25, 0.5), rho=0.3, seed=11)
rng = np.random.default_rng(0)
starts = np.arange(100, 30_100, 10)
targets = np.stack([starts, starts + 1, starts + 3], axis=1)
for t in targets:
    synth.plant_xor(X, tuple(int(x) for x in t), 0.012, rng, eps_mode="added",
                    parity="auto", inplace=True, on_infeasible="clip")
ds = hgsse.Dataset.from_numpy(X, alphabet="binary", min_maf=0.05, compact=False)

# 2. Individually, no target is significant (Bonferroni over the 3000 targets alone).
#    selected=False declares the targets pre-specified (chosen without looking at this data).
tr = twin_background(ds, targets, n_twins=8, units="loci", seed=1, selected=False)
n_sig = int(np.sum(log10_p_chi2_1(tr.target_g2) < np.log10(0.05 / len(targets))))
print(f"targets passing Bonferroni individually: {n_sig} of {len(targets)}")

# 3. Aggregate: each target ranked among its own twins (z_rank, the primary test), summed
#    over the set. The targets cover 30 % of the loci, so exclude_targets="auto" lets twins
#    sit on other targets' loci.
print(tr.summary())
for n in (1, 8):
    a = twin_background(ds, targets, n_twins=n, units="loci", seed=1, selected=False,
                        n_permutations=0).aggregate
    print(f"n_twins={n}: aggregate z_rank = {a['z']:.2f} (p = {a['p']:.1e}); "
          f"secondary z_paired = {a['z_paired']:.2f}")
assert tr.aggregate["p"] < 1e-8
print("aggregate test detects the weak targets")

# 4. Scan hits are selected by their score: their aggregate contrast is not a test (a
#    TwinSelectionWarning is raised and the p-values are withheld), but their pooled twins
#    are a matched null for rescaling (columns lambda_twin / log10_p_twin).
res = hgsse.scan(ds, hgsse.Topology.window(3, 4), top_k=50, histogram=True)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", hgsse.calibrate.TwinSelectionWarning)
    ht = res.twins(n_twins=8)
print(f"scan hits: pooled-twin lambda (q95) = {ht.pooled['lambda_q95']:.3f}, "
      f"lambda_gc = {res.lambda_gc:.3f}; top hit log10_p_twin_bonf = "
      f"{res.hits.log10_p_twin_bonf[0]:.2f}")
