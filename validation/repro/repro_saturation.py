# Minimal reproduction: histogram-based lambda_gc / lambda_q95 / local-null lambdas silently
# saturate at 144/0.455 = 316.6 and 144/3.84 = 37.5 when the quantile lies beyond |z| = 12.
import sys; sys.path.insert(0, "/home/oliver/code/HGSSE/python")
import numpy as np, hgsse
from hgsse import calibrate as cal
rng = np.random.default_rng(0)
M, L = 20000, 30
base = rng.integers(0, 2, M)
X = np.array([base ^ (rng.random(M) < 0.05) for _ in range(L)]).T.astype(np.uint8)  # strong pairwise LD
ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native")
res = hgsse.scan(ds, hgsse.Topology.window(2, L - 1), top_k=1000, local_null=True)
print("lambda_gc (histogram):", res.lambda_gc)               # 316.55... = 12^2 / 0.4549
print("lambda_q95 (histogram):", cal.lambda_from_histogram(res.histogram, 0.95))  # 37.49
print("true median g2 / 0.4549:", np.median(res.hits.g2) / cal.CHI2_1_MEDIAN)
print("local-null lambdas:", np.unique(np.round(res.hits.lambda_local, 3)))
