"""HGSSE quick start: find a planted 3-way interaction in synthetic data.

Run from the repository root after building (scripts/build.sh):

    .venv/bin/python examples/quickstart.py

Runs on the CPU in a few seconds; if the CUDA backend is available the same scan is
repeated on the GPU, which returns the identical hit list.
"""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import hgsse  # noqa: E402
from hgsse import synth  # noqa: E402

# 1. Synthetic data: 2000 samples x 300 biallelic sites with linkage disequilibrium (LD)
#    between neighbouring sites, and a 3-way XOR-type interaction planted at sites
#    120, 123, 127. Planting changes only the 3-way term: every single-site frequency and
#    every pairwise table of the three sites is exactly what it was before.
X, background = synth.binary_ld(M=2000, L=300, maf=(0.2, 0.5), rho=0.4, seed=1)
X, plant = synth.plant_xor(X, loci=(120, 123, 127), eps=0.25, rng=np.random.default_rng(2),
                           eps_mode="added", parity="auto")
print(f"planted 3-way interaction at sites {plant.loci}")

# 2. Ingest: X is a (samples, sites) 0/1 matrix, so the alphabet is binary and needs no
#    reduction. Sites with minor-allele frequency below min_maf are filtered out.
ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=0.05)
print(ds)

# 3. Topology: every set of 3 sites whose first and last site are at most 10 apart.
topo = hgsse.Topology.window(k=3, W=10)
print(f"{topo}: {topo.count(ds.L, ds.c):,} candidate triples")

# 4. Scan: score every candidate with the g2 interaction statistic, keep the top 20.
#    histogram=True also records the distribution of all scores (used for lambda_gc).
res = hgsse.scan(ds, topo, metric="g2", top_k=20, histogram=True)
hits = res.hits
print(f"scanned {res.n_evaluated:,} candidates in {res.seconds:.2f} s on {res.device}; "
      f"lambda_gc = {res.lambda_gc:.3f}")
print(" rank  sites            g2      delta   log10 p  log10 p (Bonferroni)")
for i in range(5):
    print(f"{i + 1:5d}  {str(tuple(int(x) for x in hits.orig_pos[i])):15s} "
          f"{hits.g2[i]:7.1f} {hits.delta[i]:8.1f} {hits.log10_p[i]:9.2f} "
          f"{hits.log10_p_bonf[i]:10.2f}")
top = tuple(int(x) for x in hits.orig_pos[0])
assert top == plant.loci, (top, plant.loci)
print(f"top hit = planted sites {top}")

# 5. The same scan on the GPU, if available: the hit list is identical (same candidates,
#    same scores to the last bit, same order).
from hgsse.scan_cuda import cuda_usable  # noqa: E402

if cuda_usable():
    gres = hgsse.scan(ds, topo, metric="g2", top_k=20, histogram=True, device="cuda")
    assert np.array_equal(gres.hits.rank, res.hits.rank)
    assert np.array_equal(gres.hits.score, res.hits.score)
    print(f"GPU scan: identical hits in {gres.seconds:.2f} s")
else:
    print("GPU scan skipped (CUDA backend not built or no device)")

# 6. Export the annotated hits (needs pyarrow). The scan settings, counts and lambda_gc
#    travel with the table as JSON metadata.
try:
    import pyarrow  # noqa: F401
except ImportError:
    print("pyarrow not installed: Parquet export skipped")
else:
    from hgsse.hits import read_parquet

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "hits.parquet")
        res.to_parquet(path)
        table, meta = read_parquet(path)
        print(f"wrote {table.num_rows} hits with {table.num_columns} columns; "
              f"metadata n_evaluated = {meta['n_evaluated']:,}")
