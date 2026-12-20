"""Does hits.verify's omnibus test inherit the merge artefact through its "other" class?

verify's omnibus tests the no-k-way model on each site's ACTIVE symbols (freq >= min_freq,
default min_maf = 0.05) plus one "other" class that merges the rest.  On a 20-letter
alphabet many letters are rare, so "other" is a merge.  Here: 20-letter, k = 3 Potts
models (strong couplings, all pairs), M = 1e5; the no-3-way G2 on (a) the full 20^3 table
and (b) the active + other table, with chi2 reference (dense tables; df from the table
shape), and hgsse.hits.loglinear_no_kway_g2's bootstrap p on (b) for a subset.
Also the same with min_freq = 0 (no merging).  Output: results/omnibus_other.json.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "python"))
import common as C  # noqa: E402

SEED = 20261220


def g2_test(T):
    for ax in range(T.ndim):
        keep = T.sum(axis=tuple(a for a in range(T.ndim) if a != ax)) > 0
        T = np.compress(keep, T, axis=ax)
    fit = C.ipf_no_kway(T, tol=1e-9, max_iter=5000)
    m = T > 0
    g2 = float(2 * np.sum(T[m] * np.log(T[m] / fit[m])))
    df = int(np.prod([s - 1 for s in T.shape]))
    return g2, df, float(stats.chi2.sf(g2, df))


def merge_other(T, marg_list, min_freq):
    k = T.ndim
    for ax in range(k):
        f = marg_list[ax]
        act = np.flatnonzero(f >= min_freq)
        oth = np.flatnonzero(f < min_freq)
        parts = [np.take(T, act, axis=ax)]
        if oth.size:
            parts.append(np.take(T, oth, axis=ax).sum(axis=ax, keepdims=True))
        T = np.concatenate(parts, axis=ax)
    return T


def main():
    import hgsse.hits as hh
    rng = np.random.default_rng(SEED)
    rows = []
    for rep in range(40):
        h, J = C.draw_model(rng, 3, 20, 1.0, 1.0, "clique")
        P = C.joint(h, J, 3, 20)
        X = C.sample_rows(rng, P, 100_000)
        idx = (X[:, 0].astype(np.int64) * 20 + X[:, 1]) * 20 + X[:, 2]
        T = np.bincount(idx, minlength=8000).reshape(20, 20, 20).astype(float)
        margs = [T.sum(axis=tuple(a for a in range(3) if a != ax)) / T.sum() for ax in range(3)]
        full = g2_test(T)
        To = merge_other(T, margs, 0.05)
        oth = g2_test(To)
        # exact population ncp of the merged table under the true model
        Pm = merge_other(P, [P.sum(axis=tuple(a for a in range(3) if a != ax)) for ax in range(3)], 0.05)
        ncp_pop = C.full_table_ncp(Pm)
        rec = dict(rep=rep, full_g2=full[0], full_df=full[1], full_p=full[2],
                   other_shape=list(To.shape), other_g2=oth[0], other_df=oth[1], other_p=oth[2],
                   other_ncp_per_sample=ncp_pop, other_noncentrality_at_M=ncp_pop * 100_000)
        if rep < 10:
            g2b, pb = hh.loglinear_no_kway_g2(To, n_boot=100, seed=rep)
            rec["other_boot_p"] = float(pb)
        rows.append(rec)
        print(rep, f"full p={full[2]:.3g} (df {full[1]})", f"other p={oth[2]:.3g} shape {To.shape}",
              f"ncp*M={ncp_pop * 1e5:.1f}", rec.get("other_boot_p"), flush=True)
    fp = np.array([r["full_p"] for r in rows])
    op = np.array([r["other_p"] for r in rows])
    summ = dict(n=len(rows), full_rej_0p05=float(np.mean(fp <= 0.05)), other_rej_0p05=float(np.mean(op <= 0.05)),
                other_rej_0p001=float(np.mean(op <= 1e-3)),
                median_other_noncentrality=float(np.median([r["other_noncentrality_at_M"] for r in rows])))
    print(summ)
    with open(os.path.join(HERE, "results", "omnibus_other.json"), "w") as f:
        json.dump(dict(seed=SEED, summary=summ, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
