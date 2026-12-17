# Minimal reproduction: histogram-based lambda_gc / lambda_q95 / local-null lambdas silently
# saturate at 144/0.455 = 316.6 and 144/3.84 = 37.5 when the quantile lies beyond |z| = 12.
# (M7.1: tail bins out to |z| = 65536, overflow-bin quantiles flagged *_censored; both devices.)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "python"))
import numpy as np, hgsse
from hgsse import calibrate as cal
rng = np.random.default_rng(0)
M, L = 20000, 30
base = rng.integers(0, 2, M)
X = np.array([base ^ (rng.random(M) < 0.05) for _ in range(L)]).T.astype(np.uint8)  # strong pairwise LD
ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native")
for dev in ("cpu", "cuda"):
    res = hgsse.scan(ds, hgsse.Topology.window(2, L - 1), top_k=1000, local_null=True, device=dev)
    print(dev, "lambda_gc (histogram):", res.lambda_gc, "censored:", res.lambda_gc_censored)
    print(dev, "lambda_q95 (histogram):", res.lambda_q95, "censored:", res.lambda_q95_censored)
    print(dev, "true median g2 / 0.4549:", np.median(res.hits.g2) / cal.CHI2_1_MEDIAN)
    print(dev, "local-null lambdas:", np.unique(np.round(res.hits.lambda_local, 3)),
          "censored:", np.unique(res.hits.lambda_local_censored))
