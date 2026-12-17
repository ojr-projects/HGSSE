# GPU throughput collapses for small L with large pattern tables (k = 5).
import sys, time, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "python"))
import numpy as np, hgsse
rng = np.random.default_rng(0)
for L, W in [(800, 40), (8000, 20), (80000, 10)]:
    ds = hgsse.Dataset.from_numpy((rng.random((2110, L)) < 0.5).astype(np.uint8))
    topo = hgsse.Topology.window(5, W)
    out = []
    for dev in ("cpu", "cuda"):
        hgsse.scan(ds, topo, top_k=100, device=dev, exact_p=False)
        t0 = time.time(); r = hgsse.scan(ds, topo, top_k=100, device=dev, exact_p=False)
        out.append(f"{dev} {r.n_evaluated / (time.time() - t0):.2e}/s")
    print(L, W, topo.patterns[0].shape[0], "rows", out)
