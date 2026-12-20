"""Split the engine's per-channel-test CPU cost into counting and scoring (investigation only).

Runs the real engine (hgsse.scan, CPU, 6 threads) on the M14 GAMETES 1000-SNP set (one-hot,
3 channels per SNP) and on thinned yeast markers (haploid, 1 channel per marker) with:
  contrast g2 (what M14 timed), plain g2 (no phenotype), coinfo and parity.
parity is popcount(XOR) only, so its rate approximates the counting floor of the scan loop.
Output: JSON lines on stdout. Usage: python engine_profile.py [n_gametes_markers] [n_yeast]
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))  # validation/
import head_to_head as hh  # noqa: E402
import hgsse  # noqa: E402


def run(ds, k, y, metric, threads=6, reps=3):
    topo = hh.topo_all(k, ds.L)
    kw = dict(top_k=100, device="cpu", n_threads=threads, annotate=False)
    if y is not None:
        kw["contrast"] = np.asarray(y)
    if metric != "g2":
        kw["metric"] = metric
    ts, r = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        with hh.quiet():
            r = hgsse.scan(ds, topo, **kw)
        ts.append(time.perf_counter() - t0)
    return dict(wall=float(np.median(ts)), engine=float(r.seconds), n_eval=int(r.n_evaluated))


def main():
    ng = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    ny = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    g = hh.load_gametes(hh.GAMETES_SETS[-1])
    G, y = g["G"][:, :ng], g["y"]
    ds = hh.gametes_dataset(G)
    for k in (2, 3):
        for metric, yy in (("g2", y), ("g2", None), ("coinfo", None), ("parity", None)):
            la = os.getloadavg()[0]
            r = run(ds, k, yy, metric)
            n_tup = hh._ncomb(ng, k)
            print(json.dumps(dict(data="gametes1000", markers=ng, M=len(y), k=k, metric=metric,
                                  contrast=yy is not None, load=la, snp_tuples=n_tup,
                                  tuples_per_s=n_tup / r["wall"],
                                  tests_per_s=r["n_eval"] / r["wall"], **r)), flush=True)
    Y = hh.load_yeast()
    keep, yb, _ = hh.binarise(Y["traits"]["CopperSulfate"])
    idx = hh.thin(hh.YEAST_SHAPE[1], ny)
    X = Y["X"][keep][:, idx]
    dsy = hh.binary_dataset(X)
    for metric, yy in (("g2", yb), ("g2", None), ("coinfo", None), ("parity", None)):
        la = os.getloadavg()[0]
        r = run(dsy, 3, yy, metric)
        n_tup = hh._ncomb(ny, 3)
        print(json.dumps(dict(data="yeast", markers=ny, M=len(yb), k=3, metric=metric,
                              contrast=yy is not None, load=la, snp_tuples=n_tup,
                              tuples_per_s=n_tup / r["wall"],
                              tests_per_s=r["n_eval"] / r["wall"], **r)), flush=True)


if __name__ == "__main__":
    main()
