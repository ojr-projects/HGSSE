# lambda_gc / local-null lambda silently saturate when the quantile falls in the |z| >= 12 bin.
import sys; sys.path.insert(0, "/home/oliver/code/HGSSE/python")
import numpy as np, hgsse
rng = np.random.default_rng(0)
X = np.repeat(rng.random((5000, 1)) < 0.4, 50, axis=1)
X = (X ^ (rng.random(X.shape) < 0.01)).astype(np.uint8)          # 50 near-identical columns
r = hgsse.scan(hgsse.Dataset.from_numpy(X), hgsse.Topology.window(2, 10), histogram=True,
               local_null=True, top_k=5)
print("lambda_gc", r.lambda_gc, "(true >=", np.median(r.hits.g2) / 0.4549, ")")
print("local lambda_global", r.local_null.lambda_global, "(capped at 144/3.841)")
