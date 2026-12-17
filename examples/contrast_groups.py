"""Group contrast: which 3-way terms differ between a selected and a reference library?

    .venv/bin/python examples/contrast_groups.py

A reference library (2000 samples) and a selected library (800 samples) of 90 binary sites
in 30 independent blocks of 3. Both libraries carry the same strong 3-way term in block 4
(structure of the input library that selection did not change); only the selected library
has a 3-way term in block 17. Margins and pairwise terms differ between the libraries.
An ordinary scan of the pooled samples finds both blocks; the contrast scan finds only the
one that differs. Takes a few seconds on a CPU.
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import hgsse  # noqa: E402
from hgsse import synth  # noqa: E402

theta = np.zeros((2, 30))
theta[:, 4] = 4.0            # shared by both libraries: not a contrast
theta[1, 17] = 3.0           # selected library only
X, groups, truth = synth.binary_groups_blocks([2000, 800], 30, 3, theta, maf=(0.25, 0.5),
                                              pair_sd=0.3, group_maf_shift=0.3, seed=3)
labels = np.where(groups == 0, "ref", "sel")
ds = hgsse.Dataset.from_numpy(X)
topo = hgsse.Topology.window(3, 5)
shared = tuple(int(x) for x in truth["block_loci"][4])
selected = tuple(int(x) for x in truth["block_loci"][17])

# 1. Pooled scan: both planted blocks are interactions of the pooled samples.
pooled = hgsse.scan(ds, topo, top_k=5).hits
top2 = {tuple(int(x) for x in pooled.loci[i]) for i in range(2)}
print(f"pooled scan, top two hits: {sorted(top2)}")
assert top2 == {shared, selected}

# 2. Contrast scan: one 3-way term shared by both libraries against one per library.
res = hgsse.scan(ds, topo, contrast=labels, reference="ref", top_k=5)
h = res.hits
top = tuple(int(x) for x in h.loci[0])
print(f"contrast scan, top hit = {top}: g2_contrast = {h.g2_contrast[0]:.1f} (df {h.df[0]}), "
      f"log10_p_bonf = {h.log10_p_bonf[0]:.1f}, exact log10 p = {h.log10_p_exact[0]:.1f}")
print(f"  theta_ref = {h.theta_ref[0]:.2f} (g2_ref = {h.g2_ref[0]:.1f}), "
      f"theta_sel = {h.theta_sel[0]:.2f} (g2_sel = {h.g2_sel[0]:.1f}), "
      f"z_contrast = {h.z_contrast[0]:.1f}")
assert top == selected and h.log10_p_bonf[0] < math.log10(0.05)

# 3. The shared block is not a contrast hit.
in_hits = [tuple(int(x) for x in row) == shared for row in h.loci]
sig = h.log10_p_bonf < math.log10(0.05)
assert not np.any(np.array(in_hits) & sig)
print(f"shared block {shared} significant in the contrast: no "
      f"({res.n_testable} testable candidates)")
print("contrast scan finds the selected-only term")
