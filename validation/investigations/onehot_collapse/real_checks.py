"""Real-data checks for the one-hot collapse investigation.

1. Pairwise coupling sizes: distribution of |log OR| between valid one-hot channels of two
   sites, in SELEX background reads (all position pairs), cleaned MSAs (pairs within 8 and
   within 30 columns), and in the synthetic Potts models of simulate.py (coupled pairs) --
   to place the synthetic "weak / moderate / strong" couplings on the real scale.
2. The k = 3 onehot Bonferroni hits of the SELEX backgrounds (selex.md reports 6 for ATF7
   and 11 for BARHL2, bg_full): re-scan with the public API and test every hit on the full
   4^3 table (no-3-way G2, IPF, chi2 with 27 df, M large) and with hgsse.hits.verify.  A
   merge artefact has a null full-table test.

Inputs read-only (see real_pairwise.py).  Output: results/real_checks.json.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "python"))
import common as C  # noqa: E402
import real_pairwise as RP  # noqa: E402

SEED = 20261220


def pair_log_ors(codes, r, pairs, min_maf=0.05):
    M = codes.shape[0]
    out = []
    for i, j in pairs:
        T = np.bincount(codes[:, i] * r + codes[:, j], minlength=r * r).reshape(r, r) / M
        fi, fj = T.sum(1), T.sum(0)
        for a in np.flatnonzero((fi >= min_maf) & (fi <= 1 - min_maf)):
            for b in np.flatnonzero((fj >= min_maf) & (fj <= 1 - min_maf)):
                n11 = T[a, b]
                n10 = fi[a] - n11
                n01 = fj[b] - n11
                n00 = 1 - fi[a] - fj[b] + n11
                if min(n11, n10, n01, n00) <= 0:
                    continue
                out.append(abs(math.log(n11 * n00 / (n10 * n01))))
    return np.array(out)


def q(x):
    return {f"q{int(p * 100)}": float(np.quantile(x, p)) for p in (0.5, 0.9, 0.99)} | {
        "max": float(x.max()), "n": int(x.size)}


def couplings(rng):
    res = {}
    for tf in RP.SELEX_TFS[:2]:
        codes = RP.read_fasta_codes(os.path.join(RP.SELEX, tf, "bg.fa")).astype(np.int64)
        L = codes.shape[1]
        res[f"selex_bg/{tf}"] = q(pair_log_ors(codes, 4, itertools.combinations(range(L), 2)))
        res[f"selex_bg/{tf}/adjacent"] = q(pair_log_ors(codes, 4, [(i, i + 1) for i in range(L - 1)]))
    import hgsse.samples as hs
    lut = np.full(256, -1, dtype=np.int16)
    for i, ch in enumerate(RP.AA):
        lut[ord(ch)] = i
    for fam in RP.MSA_FAMS:
        A = np.load(os.path.join(RP.MSA_CACHE, f"msa_{fam}.npy"))
        codes = lut[A.view(np.uint8).reshape(A.shape)]
        cl = hs.clean_alignment(codes, max_col_gap=(0.1, 0.2, 0.3, 0.5, 0.7, 0.9), min_cols=60,
                                max_row_gap=0.1)
        X = cl.matrix.astype(np.int64)
        for j in range(X.shape[1]):
            g = X[:, j] < 0
            if g.any():
                X[g, j] = np.bincount(X[~g, j], minlength=20).argmax()
        L = X.shape[1]
        for W in (8, 30):
            pairs = [(i, j) for i in range(L) for j in range(i + 1, min(L, i + W + 1))]
            res[f"msa_clean/{fam}/W{W}"] = q(pair_log_ors(X, 20, pairs))
        res[f"msa_clean/{fam}/shuffled_W8"] = q(pair_log_ors(
            RP.column_shuffle(X, rng), 20, [(i, j) for i in range(L) for j in range(i + 1, min(L, i + 9))]))
        res[f"msa_clean/{fam}/W8"]["M"] = int(X.shape[0])
    # synthetic: exact pairwise log ORs between coupled sites (no sampling)
    for r in (4, 20):
        for name, sj in (("weak", 0.1), ("moderate", 0.3), ("strong", 1.0)):
            vals = []
            for _ in range(200 if r == 4 else 40):
                h, J = C.draw_model(rng, 2, r, 0.5 if r < 20 else 1.0, sj, "chain")
                P = C.joint(h, J, 2, r)
                fi, fj = P.sum(1), P.sum(0)
                for a in np.flatnonzero(fi >= 0.05):
                    for b in np.flatnonzero(fj >= 0.05):
                        n11 = P[a, b]
                        n10, n01 = fi[a] - n11, fj[b] - n11
                        n00 = 1 - fi[a] - fj[b] + n11
                        vals.append(abs(math.log(n11 * n00 / (n10 * n01))))
            res[f"synthetic/r{r}/{name}"] = q(np.array(vals))
    return res


def selex_hits():
    import warnings
    import hgsse
    import hgsse.hits as hh
    warnings.simplefilter("ignore")
    out = []
    for tf in RP.SELEX_TFS[:2]:
        codes = RP.read_fasta_codes(os.path.join(RP.SELEX, tf, "bg.fa"))
        M, L = codes.shape
        ds = hgsse.Dataset.from_numpy(codes, alphabet="DNA", reduction="onehot", min_maf=0.05)
        res = hgsse.scan(ds, hgsse.Topology.window(3, L - 1), top_k=2000, device="cpu", n_threads=2,
                         histogram=True)
        h = res.hits
        bonf = np.asarray(h.log10_p_bonf) <= math.log10(0.05)
        sel = np.flatnonzero(bonf)
        v = hh.verify(h, codes, ds, n_boot=200, seed=SEED, add_columns=False, n_omnibus=len(sel) + 1) \
            if sel.size else None
        rows = []
        for i in sel:
            loci = [int(x) for x in h.loci[i]]
            idx = codes[:, loci[0]].astype(np.int64) * 16 + codes[:, loci[1]] * 4 + codes[:, loci[2]]
            T = np.bincount(idx, minlength=64).reshape(4, 4, 4).astype(float)
            fit = C.ipf_no_kway(T, tol=1e-10, max_iter=5000)
            m = T > 0
            g2 = float(2 * np.sum(T[m] * np.log(T[m] / fit[m])))
            # the exact induced term predicted from the tuple's full-table pairwise projection
            Q = fit / fit.sum()
            maps = [np.eye(4, dtype=np.uint8)[int(np.asarray(h.channel)[i][j])] for j in range(3)]
            t_pred = C.collapse(Q, maps)
            rows.append(dict(label=[str(x) for x in h.label[i]], g2=float(h.g2[i]),
                             log10_p=float(h.log10_p[i]), log10_p_bonf=float(h.log10_p_bonf[i]),
                             full_g2=g2, full_df=27, full_log10_p=float(stats.chi2.logsf(g2, 27) / math.log(10)),
                             pred_ncp_from_pairwise=C.ncp_per_sample(t_pred),
                             pred_g2_from_pairwise=M * C.ncp_per_sample(t_pred),
                             dp_confirmed=bool(v["dp_confirmed"][i]) if v else None,
                             dp_log10_p_exact=float(v["dp_log10_p_exact"][i]) if v else None,
                             omni_log10_p_boot=float(v["omni_log10_p_boot"][i]) if v else None))
        out.append(dict(tf=tf, M=M, L=L, n_evaluated=int(res.n_evaluated), n_testable=int(res.n_testable),
                        lambda_gc=res.lambda_gc, lambda_q95=res.lambda_q95, n_bonferroni=int(sel.size),
                        hits=rows))
        print(tf, M, res.n_evaluated, sel.size, flush=True)
        for rr in rows:
            print("  ", rr["label"], f"g2={rr['g2']:.1f}", f"full log10p={rr['full_log10_p']:.2f}",
                  f"pred_g2_pairwise={rr['pred_g2_from_pairwise']:.3f}", "dp", rr["dp_confirmed"],
                  f"omni={rr['omni_log10_p_boot']}", flush=True)
    return out


def main():
    rng = np.random.default_rng(SEED)
    cp = couplings(rng)
    for k_, v in cp.items():
        print(k_, v)
    sh = selex_hits()
    with open(os.path.join(HERE, "results", "real_checks.json"), "w") as f:
        json.dump(dict(seed=SEED, couplings=cp, selex_hits=sh), f, indent=1)


if __name__ == "__main__":
    main()
