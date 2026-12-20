"""Yeast WY on the GPU in short chunks (dense marker sets), plus CPU/GPU time per permutation.

Before every chunk the GPU is checked: if yeast_k3.py or binding_k34 is running, wait
(sleep and re-check). Each chunk is kept well under 5 minutes.

Usage: gpu_yeast.py --config k2_all|k2_10000|k3_1000 --perms N --chunk C
Results are appended per chunk to results/gpu_yeast_<config>.json (resumable).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import wy_common as wc

CONFIGS = {"k2_all": (2, 28220), "k2_10000": (2, 10000), "k2_5000": (2, 5000),
           "k3_1000": (3, 1000), "k3_300": (3, 300), "k3_2000": (3, 2000)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--trait", default="CopperSulfate")
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    import head_to_head as hh
    k, nm = CONFIGS[a.config]
    path = os.path.join(wc.RESULTS, f"gpu_yeast_{a.config}_{a.trait}_{a.device}.json")
    st = json.load(open(path)) if os.path.exists(path) else dict(mins_a=[], mins_e=[], secs=[],
                                                                 engine_secs=[])
    Y = hh.load_yeast()
    keep, y, _ = hh.binarise(Y["traits"][a.trait])
    X = Y["X"][keep]
    idx = np.arange(X.shape[1]) if nm >= X.shape[1] else hh.thin(X.shape[1], nm)
    ds = hh.binary_dataset(X[:, idx])
    topo = hh.topo_all(k, ds.L)
    rng = np.random.default_rng(a.seed)
    for _ in range(len(st["mins_a"])):      # advance the stream when resuming
        wc.permute_within(y, None, rng)
    while len(st["mins_a"]) < a.perms:
        if a.device == "cuda":
            while wc.gpu_busy():
                print("GPU busy (other run); waiting 300 s", flush=True)
                time.sleep(300)
        if "obs" not in st:
            o, _ = wc.scan_minp(ds, topo, contrast=y, top_k=30, device=a.device,
                                threads=a.threads)
            st["obs"] = o
        n = min(a.chunk, a.perms - len(st["mins_a"]))
        t0 = time.time()
        for _ in range(n):
            o, _ = wc.scan_minp(ds, topo, contrast=wc.permute_within(y, None, rng), top_k=30,
                                device=a.device, threads=a.threads)
            st["mins_a"].append(o["min_log10_p"])
            st["mins_e"].append(o["min_log10_p_exact"])
            st["secs"].append(o["secs"])
            st["engine_secs"].append(o["engine_secs"])
        print(f"{a.config} {a.device}: {len(st['mins_a'])}/{a.perms} chunk {time.time() - t0:.0f}s",
              flush=True)
        st.update(config=a.config, k=k, markers=int(len(idx)), trait=a.trait, M=int(X.shape[0]),
                  device=a.device, threads=a.threads)
        wc.jdump(path, st)
    obs = st["obs"]
    sa = wc.summarize(st["mins_a"], obs["n_evaluated"])
    se = wc.summarize(st["mins_e"], obs["n_testable"])
    st.update(asymptotic=sa, exact=se, secs_per_perm_median=float(np.median(st["secs"])),
              engine_secs_per_perm_median=float(np.median(st["engine_secs"])))
    wc.jdump(path, st)
    print(f"{a.config}: fold asym {sa['fold_vs_bonf']:.2f} [{sa['fold_vs_bonf_lo']:.2f},"
          f"{sa['fold_vs_bonf_hi']:.2f}] exact {se['fold_vs_bonf']:.2f} [{se['fold_vs_bonf_lo']:.2f},"
          f"{se['fold_vs_bonf_hi']:.2f}] t/perm {np.median(st['secs']):.3f}s "
          f"(engine {np.median(st['engine_secs']):.3f}s)")


if __name__ == "__main__":
    main()
