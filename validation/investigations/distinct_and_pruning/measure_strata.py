"""Prefix-empty pruning with sample strata (Q2b/c): 1000 Genomes chr21, all labelled
haplotypes, five super-populations as strata (min_stratum_size 20). A candidate is untestable
when no stratum is informative; a stratum is uninformative for every extension of a prefix
when its prefix table has an empty cell, so a prefix can be skipped when that holds in every
active stratum. Cross-checked against the engine's n_unidentifiable. -> results/measure_strata.json
"""
from __future__ import annotations

import json
import os

import numpy as np

import common as C
import datasets as D
from measure import enumerate_valid

OUT = os.path.join(C.HERE, "results")


def main():
    spec = D.g1k_common(1500, "ALL", strata=True)
    ds, lab = spec["ds"], spec["strata"]
    recs = []
    for k, W in [(3, 30), (4, 12), (5, 8)]:
        topo, cols = enumerate_valid(ds, k, W)
        res = C.hgsse.scan(ds, topo, top_k=0, n_threads=6, device="cpu", strata=lab,
                           min_stratum_size=20)
        N = cols.shape[0]
        assert res.n_evaluated == N
        all_pre = np.ones(N, bool)
        all_unid = np.ones(N, bool)
        for h in np.unique(lab):
            m = lab == h
            if m.sum() < 20:
                continue
            cells = C.cell_tables(ds.words, cols, ds.M, rows_mask=m)
            all_pre &= C.prefix_empty(cells, k)
            all_unid &= C.unidentifiable(cells, k)
        assert int(all_unid.sum()) == int(res.n_unidentifiable), (all_unid.sum(), res.n_unidentifiable)
        assert not (all_pre & ~all_unid).any()
        # unstratified, same rows, for comparison
        cells = C.cell_tables(ds.words, cols, ds.M)
        r = dict(dataset=spec["name"] + "_5strata", k=k, W=W, M=int(ds.M), n_evaluated=int(N),
                 n_untestable_strata=int(all_unid.sum()),
                 frac_untestable_strata=float(all_unid.mean()),
                 frac_prefix_empty_all_strata=float(all_pre.mean()),
                 frac_unidentifiable_pooled=float(C.unidentifiable(cells, k).mean()),
                 frac_prefix_empty_pooled=float(C.prefix_empty(cells, k).mean()))
        print(json.dumps(r), flush=True)
        recs.append(r)
    json.dump(recs, open(os.path.join(OUT, "measure_strata.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
