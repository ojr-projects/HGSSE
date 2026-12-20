"""Speed of the table-kernel prototype against the real engine, same inputs as M14.

For every configuration: the real engine (hgsse.scan, contrast, CPU, 6 threads, top_k=100,
as M14; engine seconds and wall including Dataset build) and the prototype in several
counting x statistic modes (see table_kernel.cpp). The 1-minute load average is recorded
before every run. Output: results/speed.jsonl (one JSON object per run).
Usage: python speed.py [--quick]
"""
import json
import os
import subprocess
import sys
import time
from math import comb

import numpy as np
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import head_to_head as hh  # noqa: E402
import hgsse  # noqa: E402

BIN = os.path.join(HERE, "table_kernel")
DATA = os.path.join(HERE, "..", "..", "cache", "table_kernel")
OUT = os.path.join(HERE, "results", "speed.jsonl")
THREADS = 6


def emit(d):
    with open(OUT, "a") as f:
        f.write(json.dumps(d) + "\n")
    print(json.dumps({k: d[k] for k in d if k in ("data", "k", "L", "tool", "mode", "stat",
                                                   "tuples_per_s", "load", "best")}),
          flush=True)


def proto(data, file, k, mode, stat, cut, L):
    load = os.getloadavg()[0]
    out = subprocess.run([BIN, file, str(k), mode, stat, str(THREADS), str(cut), str(L)],
                         capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    d.update(data=data, tool="prototype", load=load)
    emit(d)


def engine(data, k, L, build, y):
    load = os.getloadavg()[0]
    t0 = time.perf_counter()
    ds = build()
    t1 = time.perf_counter()
    kw = dict(contrast=np.asarray(y)) if y is not None else {}
    with hh.quiet():
        r = hgsse.scan(ds, hh.topo_all(k, ds.L), top_k=100, device="cpu", n_threads=THREADS,
                       annotate=True, **kw)
    t2 = time.perf_counter()
    n = comb(L, k)
    tool = "HGSSE engine (cpu, contrast, top_k=100)" if y is not None else "HGSSE engine (cpu, plain g2, top_k=100)"
    emit(dict(data=data, tool=tool, k=k, L=L, load=load,
              n_tuples=n, engine_s=float(r.seconds), wall_s=t2 - t0, build_s=t1 - t0,
              tuples_per_s=n / (t2 - t0), tuples_per_s_engine=n / float(r.seconds),
              n_evaluated=int(r.n_evaluated), best=float(np.max(r.hits["score"]))))


def cuts(L, k, c):
    n = comb(L, k)
    return dict(chan=float(chi2.isf(0.05 / (n * c ** k), 1)),
                omni=float(chi2.isf(0.05 / n, (c - 1) ** k)))


def main():
    quick = "--quick" in sys.argv
    g = hh.load_gametes(hh.GAMETES_SETS[-1])
    Y = hh.load_yeast()
    keep, yb, _ = hh.binarise(Y["traits"]["CopperSulfate"])
    plan = []
    # (data, file, c, k, L, modes)
    full = [("engine", "none"), ("mono1", "none"), ("mono2", "none"), ("engine", "chanb"),
            ("mono1", "chanb"), ("mono1", "omnib"), ("mono2", "omnib"), ("mono1", "mi")]
    binary = [("engine", "none"), ("mono1", "none"), ("mono2", "none"), ("engine", "chanb"),
              ("mono1", "omnib"), ("mono2", "omnib"), ("mono1", "mi")]
    plain = [("engine", "none"), ("mono1", "none"), ("engine", "chanpb"), ("mono1", "chanpb"),
             ("mono1", "omnipb"), ("mono1", "omnip")]
    plan += [("gametes1000", "gametes1000.bin", 3, 2, 1000, full + [("mono1", "omni")])]
    plan += [("gametes1000", "gametes1000.bin", 3, 3, 300, full + [("mono1", "omni"), ("engine", "chan")])]
    plan += [("gametes1000", "gametes1000.bin", 3, 3, 1000, full)]
    plan += [("gametes1000", "gametes1000.bin", 3, 4, 100, full + [("mono1", "omni")])]
    plan += [("gametes1000_g1", "gametes1000_g1.bin", 3, 3, 300, plain)]
    plan += [("gametes1000_g1", "gametes1000_g1.bin", 3, 4, 100, plain)]
    plan += [("yeast", "yeast_28220.bin", 2, 2, 28220, binary)]
    plan += [("yeast", "yeast_2000.bin", 2, 3, 2000, binary)]
    plan += [("yeast", "yeast_5000.bin", 2, 3, 5000, [("mono2", "omnib")])]
    plan += [("yeast", "yeast_400.bin", 2, 4, 400, binary)]
    if quick:
        plan = [p for p in plan if p[4] <= 300]
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
        plan = [p for p in plan if p[0] == only]
    if "--harness" in sys.argv:  # counting-harness check: one group, plain g2 engine scan
        G = g["G"][:, :300]
        engine("gametes1000_g1", 3, 300, lambda: hh.gametes_dataset(G), None)
        for mode in ("engine", "mono1", "mono2"):
            proto("gametes1000_g1", os.path.join(DATA, "gametes1000_g1.bin"), 3, mode, "none", 0, 300)
        return
    for data, file, c, k, L, modes in plan:
        cu = cuts(L, k, c)
        if data.startswith("gametes1000"):
            G, y = g["G"][:, :L], (g["y"] if data == "gametes1000" else None)
            build = lambda G=G: hh.gametes_dataset(G)
        else:
            idx = np.arange(hh.YEAST_SHAPE[1]) if L == hh.YEAST_SHAPE[1] else hh.thin(hh.YEAST_SHAPE[1], L)
            X, y = Y["X"][keep][:, idx], yb
            build = lambda X=X: hh.binary_dataset(X)
        if not (data == "yeast" and L == 5000):
            engine(data, k, L, build, y)
        for mode, stat in modes:
            cut = cu["chan"] if stat.startswith("chan") else cu["omni"] if stat.startswith("omni") else 0
            if stat in ("chan", "omni", "omnip"):
                cut = 0
            proto(data, os.path.join(DATA, file), k, mode, stat, cut, L)


if __name__ == "__main__":
    main()
