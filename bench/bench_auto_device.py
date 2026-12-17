#!/usr/bin/env python
"""CPU/GPU crossover for the ``device="auto"`` size rule (M7.9, spec §16.13).

Times the same window scan on both devices (best of 3, warm GPU, all CPU threads) over a
grid of k, M and L, for top-K scans, histogram scans (``hist``) and sample strata
(``--strata S``, S random strata). Prints one line per configuration: candidates C, C x M,
CPU and GPU seconds and the CPU / GPU ratio. The thresholds in
``hgsse.scan.AUTO_GPU_MIN_CANDIDATES`` come from these runs (``bench/RESULTS.md``).

Usage:  .venv/bin/python bench/bench_auto_device.py [hist] [--strata S]
"""

import argparse
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import numpy as np  # noqa: E402

from hgsse.scan import scan_bits  # noqa: E402
from hgsse.strata import SampleStrata  # noqa: E402
from hgsse.topology import Topology  # noqa: E402
from hgsse.tuner import _random_bits  # noqa: E402


def best(f, rep=3):
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
    return min(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="topk", choices=("topk", "hist"))
    ap.add_argument("--strata", type=int, default=0)
    ap.add_argument("--Ms", default="256,1024,4096")
    ap.add_argument("--Ls", default="200,1000,5000,20000,80000")
    a = ap.parse_args()
    hist = a.mode == "hist"
    warnings.simplefilter("ignore")
    bits = _random_bits(256, 100, 1)
    t0 = time.perf_counter()
    scan_bits(bits, 1, None, Topology.window(2, 5), device="cuda", top_k=10)
    print(f"first CUDA call (context set-up): {time.perf_counter() - t0:.3f} s")
    for k, W in [(2, 200), (3, 30), (4, 15), (5, 10)]:
        topo = Topology.window(k, W)
        for M in (int(x) for x in a.Ms.split(",")):
            for L in (int(x) for x in a.Ls.split(",")):
                C = topo.count(L, 1)
                if C * M > 3e12:
                    continue
                bits = _random_bits(M, L, seed=L + M)
                kw = dict(top_k=100, histogram=hist)
                if a.strata:
                    lab = np.random.default_rng(1).integers(0, a.strata, M)
                    kw["sample_strata"] = SampleStrata.from_labels(lab, bits,
                                                                   min_stratum_size=20)
                tc = best(lambda: scan_bits(bits, 1, None, topo, device="cpu", **kw))
                tg = best(lambda: scan_bits(bits, 1, None, topo, device="cuda", **kw))
                print(f"k={k} M={M} L={L} C={C:.3g} CxM={C * M:.3g} cpu={tc:.4f} "
                      f"gpu={tg:.4f} ratio={tc / tg:.2f}", flush=True)
                if tc > 20:
                    break


if __name__ == "__main__":
    main()
