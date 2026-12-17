# Minimal reproduction: GPU g2 histogram bins a wrong z for a near-degenerate 2^3 table.
import sys; sys.path.insert(0, "/home/oliver/code/HGSSE/python")
import numpy as np, hgsse
from hgsse._native import core
table = [537, 2, 2, 0, 73, 87, 139, 2]          # cell x: bit j = value at site j
rows = np.array([[(x >> j) & 1 for j in range(3)] for x, n in enumerate(table) for _ in range(n)], dtype=np.uint8)
ds = hgsse.Dataset.from_numpy(rows, min_maf=0.0)
topo = hgsse.Topology.window(3, 2)               # exactly one candidate
g2, delta, z, unid = core().g2(np.asarray(table, dtype=np.int64))
print("exact (CPU core): g2 =", g2, "z =", z, "unidentifiable =", unid)
for dev in ("cpu", "cuda"):
    r = hgsse.scan(ds, topo, top_k=1, histogram=True, device=dev)
    b = int(np.flatnonzero(r.histogram)[0])
    lo = -12 + 0.05 * (b - 1)
    print(f"{dev:4s}: histogram bin {b} (z in [{lo:.2f}, {lo + 0.05:.2f})), top-hit g2 = {r.hits.g2[0]:.6f}")
