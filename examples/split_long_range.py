"""Long-range interaction: two pairs of nearby sites, far apart, found with a split
topology chosen by the auto-tuner.

A 4-way interaction is planted at sites (a, a+3) and (b, b+4) with b - a in the
thousands. A window topology wide enough to contain both pairs would have to cover every
4-site set within that distance (far too many candidates); a 2+2 split topology only
enumerates pairs of short blocks, with an outer gap between them.

    .venv/bin/python examples/split_long_range.py            # L = 6000 loci
    HGSSE_EXAMPLE_SMALL=1 .venv/bin/python examples/split_long_range.py   # L = 1500 (tests)

Uses the GPU when available, otherwise the CPU (HGSSE_EXAMPLE_DEVICE=cpu|cuda overrides).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import hgsse  # noqa: E402
from hgsse import synth  # noqa: E402
from hgsse.scan_cuda import cuda_usable  # noqa: E402

small = os.environ.get("HGSSE_EXAMPLE_SMALL", "") not in ("", "0")
device = os.environ.get("HGSSE_EXAMPLE_DEVICE") or ("cuda" if cuda_usable() else "cpu")
M, L = 1024, (1500 if small else 6000)

# 1. Background with LD (lag-1 correlation 0.4, so LD decays within a few sites), and a
#    planted 4-way interaction between two short blocks far apart.
X, _ = synth.binary_ld(M, L, maf=(0.25, 0.5), rho=0.4, seed=11)
a, b = L // 10, L // 10 + (L * 6) // 10
loci = (a, a + 3, b, b + 4)
X, plant = synth.plant_xor(X, loci, eps=0.5, rng=np.random.default_rng(3), eps_mode="added",
                           parity="auto", on_infeasible="clip")
print(f"planted 2+2 interaction at {plant.loci} (outer gap {b - (a + 3)} loci), "
      f"realised parity strength {plant.realized:.2f}")
ds = hgsse.Dataset.from_numpy(X)

# 2. Auto-tune: measures LD decay and device throughput, then proposes topologies that fit
#    the time budget and pass a power check. Restrict to 2+2 split topologies here (left
#    to itself the tuner prefers 1+3 / 3+1 splits: same reach, fewer candidates).
budget = 0.25 if device == "cuda" else (0.1 if small else 1.0)
portfolio = hgsse.auto_tune(ds, budget_minutes=budget, device=device, ks=(4,),
                            families=("split",), split_shapes=[(2, 2)])
portfolio.print_summary()
if len(portfolio) == 0:
    sys.exit("no 2+2 split profile fits the budget; increase budget_minutes")
profile = portfolio[portfolio.names[0]]
print(f"\nusing profile {profile.name}: {profile.topology()}, "
      f"{profile.candidates:,} candidates, estimated {profile.est_seconds:.1f} s")

# 3. Scan with the profile (it supplies topology, metric and histogram setting).
res = hgsse.scan(ds, profile=profile, top_k=10, device=device)
hits = res.hits
print(f"scanned {res.n_evaluated:,} candidates in {res.seconds:.1f} s on {res.device}; "
      f"lambda_gc = {res.lambda_gc:.3f}")
for i in range(3):
    print(f"  {i + 1}. sites {tuple(int(x) for x in hits.orig_pos[i])}  g2 = {hits.g2[i]:.1f}  "
          f"Bonferroni log10 p = {hits.log10_p_bonf[i]:.1f}  "
          f"exact log10 p = {hits.log10_p_exact[i]:.1f}")
top = tuple(int(x) for x in hits.orig_pos[0])
assert top == plant.loci, (top, plant.loci)
print(f"top hit = planted sites {top}")
