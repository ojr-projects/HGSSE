"""Time per permutation for the WY prototype and for a top-1 'min-p only' scan.

For each case: median over R permuted label vectors of
  * prototype : scan(contrast=perm, top_k=30, exact p for the 30 retained)  [what real_wy.py does]
  * top1      : scan(contrast=perm, top_k=1, exact_p=False, annotate=False) [the asymptotic
                family minimum only; the CPU bound skip then skips the full solve for every
                candidate that cannot beat the running maximum, the analogue of FastWY's
                decreasing-threshold pruning]
on CPU (6 threads) and, when the GPU is free, on CUDA.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

import wy_common as wc
from wy_common import hgsse


def cases(which):
    out = []
    if "yeast" in which:
        import head_to_head as hh
        Y = hh.load_yeast()
        keep, y, _ = hh.binarise(Y["traits"]["CopperSulfate"])
        X = Y["X"][keep]
        for k, nm in ((2, 5000), (2, 28220), (3, 300), (3, 1000)):
            idx = np.arange(X.shape[1]) if nm >= X.shape[1] else hh.thin(X.shape[1], nm)
            ds = hh.binary_dataset(X[:, idx])
            out.append((f"yeast k={k} markers={len(idx)}", ds, hh.topo_all(k, ds.L), y, None))
    if "selex" in which:
        import selex_replicates as sr
        from hgsse import samples as hs
        lib = sr.load_library("ELK1_TCGGAA20NAGT_AG")
        fg = lib["fg_dedup"]
        bg = hs.collapse_duplicates(lib["bg"]).unique
        seqs = list(bg) + list(fg)
        y = np.array(["bg"] * len(bg) + ["fg"] * len(fg))
        with wc.quiet():
            ds = hgsse.Dataset.from_numpy(seqs, alphabet="DNA", reduction="onehot",
                                          missing="major", min_maf=sr.MIN_MAF, compact=False)
        for k in (2, 3):
            out.append((f"selex ELK1 k={k}", ds, hgsse.Topology.window(k, ds.L - 1), y, "bg"))
    return out


def one(ds, topo, y, ref, device, mode, rng, threads):
    yp = wc.permute_within(y, None, rng)
    kw = dict(contrast=yp, device=device, n_threads=threads, metric="g2")
    if ref is not None:
        kw["reference"] = ref
    if mode == "prototype":
        kw.update(top_k=30, exact_p=True, annotate=True)
    else:
        kw.update(top_k=1, exact_p=False, annotate=False)
    t0 = time.perf_counter()
    with wc.quiet():
        r = hgsse.scan(ds, topo, **kw)
    return time.perf_counter() - t0, float(r.seconds), int(r.extra.get("n_bound_skipped", -1) or -1), int(r.n_evaluated)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="yeast,selex")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--devices", default="cpu,cuda")
    ap.add_argument("--max-cpu-secs", type=float, default=30.0)
    a = ap.parse_args()
    rows = []
    for name, ds, topo, y, ref in cases(a.which):
        for device in a.devices.split(","):
            for mode in ("prototype", "top1"):
                if device == "cuda" and wc.gpu_busy():
                    print(f"{name} {device} {mode}: GPU busy, skipped", flush=True)
                    rows.append(dict(case=name, device=device, mode=mode, skipped="gpu busy"))
                    continue
                rng = np.random.default_rng(5)
                w, e, sk = [], [], []
                for i in range(a.reps):
                    dt, es, nsk, ne = one(ds, topo, y, ref, device, mode, rng, wc.THREADS)
                    w.append(dt)
                    e.append(es)
                    sk.append(nsk)
                    if device == "cpu" and dt > a.max_cpu_secs:
                        break
                row = dict(case=name, device=device, mode=mode, reps=len(w),
                           wall_median=float(np.median(w)), engine_median=float(np.median(e)),
                           n_bound_skipped_median=float(np.median(sk)), n_evaluated=ne)
                rows.append(row)
                print(row, flush=True)
                wc.jdump(os.path.join(wc.RESULTS, "timing.json"), rows)


if __name__ == "__main__":
    main()
