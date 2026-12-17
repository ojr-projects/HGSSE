# lambda_gc / local-null lambda silently saturate when the quantile falls in the |z| >= 12 bin.
# (M7.1: the histogram has log-spaced tail bins out to |z| = 65536 and lambdas whose quantile
# lies in the overflow bin are flagged *_censored; printed for both devices.)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "python"))
import numpy as np, hgsse
rng = np.random.default_rng(0)
X = np.repeat(rng.random((5000, 1)) < 0.4, 50, axis=1)
X = (X ^ (rng.random(X.shape) < 0.01)).astype(np.uint8)          # 50 near-identical columns
for dev in ("cpu", "cuda"):
    r = hgsse.scan(hgsse.Dataset.from_numpy(X), hgsse.Topology.window(2, 10), histogram=True,
                   local_null=True, top_k=5, device=dev)
    print(dev, "lambda_gc", r.lambda_gc, "censored", r.lambda_gc_censored,
          "(true >=", np.median(r.hits.g2) / 0.4549, ")")
    print(dev, "local lambda_global", r.local_null.lambda_global, "censored",
          r.local_null.lambda_global_censored, "(was capped at 144/3.841)")
