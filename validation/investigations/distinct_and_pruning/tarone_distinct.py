"""Distinct-partition counting on top of full Tarone, on real data (Q1b/d): exact unbinned
p_min of every testable candidate (Python, engine rule), Tarone j* over all testable
candidates and over one representative per partition class; Bonferroni denominators for
comparison. Cross-check: our j* over all testable versus the engine's binned
n_testable_tarone (which may be at most ~0.012 decades larger). -> results/tarone_distinct.json
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

import common as C
import datasets as D
from measure import enumerate_valid

OUT = os.path.join(C.HERE, "results")


def main():
    cfgs = [(lambda: D.yeast(3000), [(3, 30)]),
            (lambda: D.g1k_common(1500, "EUR"), [(3, 30), (4, 12)]),
            (lambda: D.g1k_rare(3000, 0.01), [(2, 50), (3, 30)]),
            (lambda: D.g1k_rare(3000, 0.002), [(2, 50), (3, 30)]),
            (lambda: D.synth_rare(), [(3, 30)])]
    recs = []
    for mk, tops in cfgs:
        spec = mk()
        ds = spec["ds"]
        cls, _, _ = C.column_classes(ds)
        for k, W in tops:
            topo, cols = enumerate_valid(ds, k, W)
            res = C.hgsse.scan(ds, topo, top_k=0, n_threads=6, device="cpu", tarone="full")
            cells = C.cell_tables(ds.words, cols, ds.M)
            test = ~C.unidentifiable(cells, k)
            tc, tcols = cells[test], cols[test]
            lpm = np.array([C.log10_pmin_exact(t, k) for t in tc])
            key = np.sort(cls[tcols], axis=1)
            _, first = np.unique(key, axis=0, return_index=True)
            r = dict(dataset=spec["name"], k=k, W=W, n_evaluated=int(cols.shape[0]),
                     n_testable=int(test.sum()), D_partition=int(first.shape[0]),
                     engine_n_testable_tarone=int(res.n_testable_tarone))
            for a in (0.05,):
                j, _ = C.tarone_j(lpm, a)
                jp, _ = C.tarone_j(lpm[first], a)
                r["j_tarone"] = int(j)
                r["j_tarone_partition"] = int(jp)
                r["decades_partition_vs_testable"] = math.log10(r["n_testable"] / max(1, r["D_partition"]))
                r["decades_tarone_vs_testable"] = math.log10(r["n_testable"] / j)
                r["decades_tarone_partition_vs_tarone"] = math.log10(j / jp)
            print(json.dumps(r), flush=True)
            recs.append(r)
    json.dump(recs, open(os.path.join(OUT, "tarone_distinct.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
