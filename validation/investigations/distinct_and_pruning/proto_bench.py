"""Wall-clock of the prefix-empty skip in the standalone C++ prototype (proto_prune.cpp),
single thread, best of REPS, on the measure.py datasets. Compiled into the scratch build dir
(g++ -O3 -march=native). -> results/proto_bench.json

usage: proto_bench.py [--reps 3]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile

import numpy as np

import common as C
import datasets as D

OUT = os.path.join(C.HERE, "results")
BUILD = os.path.join(C.REPO, "validation", "cache", "distinct_and_pruning", "build")


def dump(ds, path):
    valid = np.flatnonzero(ds.col_valid)
    locus = (valid // ds.c).astype(np.int64)
    W = np.ascontiguousarray(ds.words[valid])
    with open(path, "wb") as f:
        np.array([ds.M, W.shape[1], ds.L, valid.shape[0]], np.int64).tofile(f)
        locus.tofile(f)
        W.tofile(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(BUILD, exist_ok=True)
    exe = os.path.join(BUILD, "proto_prune")
    subprocess.check_call(["g++", "-O3", "-march=native", "-std=c++20", "-o", exe,
                           os.path.join(C.HERE, "proto_prune.cpp")])
    load = os.getloadavg()
    cfgs = [
        (lambda: D.yeast(pruned=True), [(3, 30), (4, 12), (5, 8), (6, 8)]),
        (lambda: D.yeast(3000), [(3, 30), (4, 12), (5, 8)]),
        (lambda: D.g1k_common(1500, "EUR"), [(3, 30), (4, 12), (5, 8)]),
        (lambda: D.g1k_rare(3000, 0.002), [(3, 30), (4, 12), (5, 8)]),
        (lambda: D.synth_rare(), [(3, 30), (4, 12), (5, 8)]),
        (lambda: D.selex("ALX3_TGCAAG20NGA_AE"), [(3, 19), (4, 19), (5, 6)]),
        (lambda: D.msa("fs_fam_3uyi_3uyi"), [(3, 8), (4, 6), (5, 5)]),
        (lambda: D.msa("fs_fam_3uyi_3uyi", min_maf=0.01), [(3, 4), (4, 3)]),
    ]
    out = dict(loadavg_start=load, records=[])
    for mk, tops in cfgs:
        spec = mk()
        with tempfile.NamedTemporaryFile(dir=BUILD, suffix=".bin", delete=False) as tf:
            path = tf.name
        dump(spec["ds"], path)
        for k, W in tops:
            r = json.loads(subprocess.check_output([exe, path, str(k), str(W), str(args.reps)]))
            r["dataset"] = spec["name"]
            r["frac_skip_prefix"] = r["skip_prefix"] / max(1, r["n_eval"])
            r["frac_skip_pair"] = r["skip_pair"] / max(1, r["n_eval"])
            r["speedup_prefix"] = r["t_base"] / r["t_prefix"]
            r["speedup_pairs"] = r["t_base"] / r["t_pairs"]
            print(json.dumps(r), flush=True)
            out["records"].append(r)
        os.unlink(path)
    out["loadavg_end"] = os.getloadavg()
    json.dump(out, open(os.path.join(OUT, "proto_bench.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
