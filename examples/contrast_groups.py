"""Group contrast: which 3-way terms differ between a selected and a reference library?

    .venv/bin/python examples/contrast_groups.py

A reference library (2000 samples) and a selected library (800 samples) of 90 binary sites
in 30 independent blocks of 3. Both libraries carry the same strong 3-way term in block 4
(structure of the input library that selection did not change); only the selected library
has a 3-way term in block 17. Margins and pairwise terms differ between the libraries.
An ordinary scan of the pooled samples finds both blocks; the contrast scan finds only the
one that differs. Takes a few seconds on a CPU.

The contrast tests whether a term DIFFERS; it does not remove reference structure. Block 24
carries a reference term that selection reverses: a legitimate contrast hit, which the
``carried_by`` column marks "reversed" (block 17 is carried by "sel"). Read contrast hits
with their direction.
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
theta[:, 24] = (3.0, -3.0)   # reference term reversed by selection: a contrast hit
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
reversed_ = tuple(int(x) for x in truth["block_loci"][24])

# 2. Contrast scan: one 3-way term shared by both libraries against one per library.
res = hgsse.scan(ds, topo, contrast=labels, reference="ref", top_k=5)
h = res.hits
rows = {tuple(int(x) for x in r): i for i, r in enumerate(h.loci)}
print(f"contrast scan, top two hits: {[tuple(int(x) for x in h.loci[j]) for j in range(2)]}")
assert {tuple(int(x) for x in h.loci[i]) for i in range(2)} == {selected, reversed_}
i = rows[selected]
print(f"selected-only block {selected}: g2_contrast = {h.g2_contrast[i]:.1f} (df {h.df[i]}), "
      f"log10_p_bonf = {h.log10_p_bonf[i]:.1f}, exact log10 p = {h.log10_p_exact[i]:.1f}")
print(f"  theta_ref = {h.theta_ref[i]:.2f} (g2_ref = {h.g2_ref[i]:.1f}), "
      f"theta_sel = {h.theta_sel[i]:.2f} (g2_sel = {h.g2_sel[i]:.1f}), "
      f"z_contrast = {h.z_contrast[i]:.1f}, carried_by = {str(h.carried_by[i])!r}")
assert h.log10_p_bonf[i] < math.log10(0.05) and h.carried_by[i] == "sel"

# 3. The shared block is not a contrast hit.
in_hits = [tuple(int(x) for x in row) == shared for row in h.loci]
sig = h.log10_p_bonf < math.log10(0.05)
assert not np.any(np.array(in_hits) & sig)
print(f"shared block {shared} significant in the contrast: no "
      f"({res.n_testable} testable candidates)")

# 4. Direction: the reversed reference term is a contrast hit, marked "reversed".
row = [i for i, r in enumerate(h.loci) if tuple(int(x) for x in r) == reversed_]
assert row and sig[row[0]] and h.carried_by[row[0]] == "reversed"
print(f"reversed block {reversed_}: theta_ref = {h.theta_ref[row[0]]:.2f}, "
      f"theta_sel = {h.theta_sel[row[0]]:.2f}, carried_by = {str(h.carried_by[row[0]])!r}")
print(f"significant hits carried by 'sel': "
      f"{int(np.sum(sig & h.is_carried_by('sel')))}, 'reversed': "
      f"{int(np.sum(sig & h.is_carried_by('reversed')))}")
print("contrast scan finds the selected-only term and the reversed reference term")
