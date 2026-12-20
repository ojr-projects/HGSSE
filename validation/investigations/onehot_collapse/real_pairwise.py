"""Step 4 sizing on real data: how big is the merge artefact implied by the REAL pairwise
structure of SELEX background reads and of the cleaned Pfam-type MSAs?

For every position k-tuple the full r^k table of observed symbols is projected onto the
no-k-way (pairwise-only for k = 3) log-linear model by IPF on the full table: this is the
maximum-entropy model with the data's own (k-1)-margins and NO k-way term among the
symbols.  That model is then collapsed with the scan's reduction (onehot channel tuples,
major_minor, R/Y) and the per-sample non-centrality ncp1 of each collapsed 2^k table is
computed exactly.  At the dataset's M this predicts the rejection rate and the expected
number of Bonferroni calls that come purely from merging (no true k-way term among
symbols).  A column-shuffled copy of the same data gives the sampling-noise floor.

Inputs (read-only): /home/oliver/data/selex/<TF>/bg.fa, and the parsed MSA caches
/home/oliver/code/HGSSE/validation/cache/msa_<family>.npy used by validation/msa.py.
Output: results/real_pairwise.json.  Deterministic (seed 20261220).
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import time

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

SEED = 20261220
OUT = os.path.join(C.HERE, "results")
SELEX = "/home/oliver/data/selex"
SELEX_TFS = ["ATF7_TGGGCG30NCGT_AI", "BARHL2_TCCAGT40NGAC_AI", "ALX3_TGCAAG20NGA_AE"]
MSA_CACHE = "/home/oliver/code/HGSSE/validation/cache"
MSA_FAMS = ["fs_fam_3uyi_3uyi", "fs_fam_4aal_4aan", "fs_fam_1miq_1qs8", "fs_fam_4cmq_4zt0"]
AA = "ACDEFGHIKLMNPQRSTVWY"
MIN_MAF = 0.05


# ---------------------------------------------------------------------------
# batched exact machinery
# ---------------------------------------------------------------------------
def ipf_batch(T, n_iter=300, tol=1e-12):
    """No-k-way projection of a batch T of shape (n, r1, ..., rk), each a probability table."""
    k = T.ndim - 1
    fit = np.ones_like(T) / np.prod(T.shape[1:])
    for _ in range(n_iter):
        worst = 0.0
        for ax in range(1, k + 1):
            tgt = T.sum(axis=ax, keepdims=True)
            cur = fit.sum(axis=ax, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                fit = fit * np.where(cur > 0, tgt / cur, 0.0)
            worst = max(worst, float(np.abs(cur - tgt).max()))
        if worst < tol:
            break
    return fit


def kl2(T, fit):
    k = T.ndim - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(T > 0, T * np.log(T / np.where(fit > 0, fit, 1.0)), 0.0)
    return 2.0 * v.reshape(v.shape[0], -1).sum(axis=1)


def theta_batch(T2):
    """T2 shape (n, 2, ..., 2) indexed [y0, y1, ...]."""
    k = T2.ndim - 1
    s = np.ones((2,) * k)
    for idx in itertools.product((0, 1), repeat=k):
        s[idx] = (-1) ** (k - sum(idx))
    with np.errstate(divide="ignore"):
        return (np.log(T2) * s).reshape(T2.shape[0], -1).sum(axis=1)


def full_tables(codes, tuples, r):
    """Empirical probability tables (n, r, ..., r) for position tuples (codes 0..r-1)."""
    M = codes.shape[0]
    k = tuples.shape[1]
    out = np.zeros((len(tuples), r ** k))
    for i, t in enumerate(tuples):
        idx = np.zeros(M, dtype=np.int64)
        for j in t:
            idx = idx * r + codes[:, j]
        out[i] = np.bincount(idx, minlength=r ** k)
    return (out / M).reshape((len(tuples),) + (r,) * k)


def collapse_channels(P, maps):
    """P: (n, r, ..., r).  maps[j]: (c_j, r) 0/1 channel maps of site j.
    Returns (n, c_0, ..., c_{k-1}, 2, ..., 2): for every channel tuple, its 2^k table."""
    k = P.ndim - 1
    T = P
    for j in range(k):
        m = maps[j].astype(float)                     # (c, r)
        A = np.stack([1.0 - m, m], axis=-1)           # (c, r, 2)
        # contract axis (1 + j) [which, after previous steps, is still at position 1 + j]
        T = np.tensordot(T, A, axes=([1 + j], [1]))   # appends (c, 2) at the end
        T = np.moveaxis(T, -2, 1 + j)                 # channel axis back into place
    # now shape (n, c0..c_{k-1}, 2_0, ..., 2_{k-1})
    return T


def size_artefact(codes, tuples, r, maps_fn, M, n_family, chunk=200, label=""):
    """Returns per-tuple arrays of ncp1 and |theta| over valid channel tuples."""
    ncps, ths = [], []
    t0 = time.time()
    for s in range(0, len(tuples), chunk):
        tup = tuples[s:s + chunk]
        P = full_tables(codes, tup, r)
        Q = ipf_batch(P)                               # no-k-way model on the FULL alphabet
        Q = Q / Q.reshape(len(tup), -1).sum(axis=1).reshape((-1,) + (1,) * (P.ndim - 1))
        for i in range(len(tup)):
            maps = maps_fn(P[i:i + 1], tup[i])         # list of (c_j, r) valid channel maps
            if any(m.shape[0] == 0 for m in maps):
                continue
            T = collapse_channels(Q[i:i + 1], maps)[0]
            k = P.ndim - 1
            T2 = T.reshape((-1,) + (2,) * k)
            F = ipf_batch(T2)
            ncps.append(kl2(T2, F))
            ths.append(np.abs(theta_batch(T2)))
    ncp = np.concatenate(ncps) if ncps else np.zeros(0)
    th = np.concatenate(ths) if ths else np.zeros(0)
    print(f"  {label}: {len(tuples)} position tuples, {ncp.size} channel tuples, "
          f"{time.time() - t0:.1f}s", flush=True)
    return summarise(ncp, th, M, n_family)


def summarise(ncp, th, M, n_family):
    lam = M * ncp
    a_bonf = 0.05 / max(n_family, 1)
    out = dict(n_channel_tuples=int(ncp.size), M=int(M), n_family=int(n_family),
               ncp1_median=float(np.median(ncp)), ncp1_q99=float(np.quantile(ncp, 0.99)),
               ncp1_max=float(ncp.max()), abs_theta_median=float(np.median(th)),
               abs_theta_q99=float(np.quantile(th, 0.99)), abs_theta_max=float(th.max()),
               M_ncp_max=float(lam.max()))
    for a in (0.05, 1e-3):
        out[f"pred_rate_{a:g}"] = float(np.mean(stats.ncx2.sf(stats.chi2.isf(a, 1), 1, np.maximum(lam, 1e-12))))
    pb = stats.ncx2.sf(stats.chi2.isf(a_bonf, 1), 1, np.maximum(lam, 1e-12))
    out["pred_bonf_calls_sampled"] = float(pb.sum())
    out["pred_bonf_calls_scaled"] = float(pb.sum() - a_bonf * pb.size)   # excess over the null
    # predicted lambda_q95 of the mixture of noncentral chi2_1(lam): solve P(X > q) = 0.05
    from scipy import optimize
    f = lambda q: np.mean(stats.ncx2.sf(q, 1, np.maximum(lam, 1e-12))) - 0.05  # noqa: E731
    out["pred_lambda_q95"] = float(optimize.brentq(f, 0.1, 1e4) / stats.chi2.isf(0.05, 1))
    return out


# ---------------------------------------------------------------------------
# maps (valid channels as in the engine: min_maf <= freq <= 1 - min_maf)
# ---------------------------------------------------------------------------
def onehot_maps_fn(r):
    eye = np.eye(r, dtype=np.uint8)

    def fn(P1, tup):
        k = P1.ndim - 1
        maps = []
        for j in range(k):
            marg = P1[0].sum(axis=tuple(a for a in range(k) if a != j))
            ok = (marg >= MIN_MAF) & (marg <= 1 - MIN_MAF)
            sel = eye[ok]
            # exact-complement dedup: a site with exactly two present letters keeps one channel
            if ok.sum() == 2 and np.isclose(marg[ok].sum(), 1.0):
                sel = sel[:1]
            maps.append(sel)
        return maps
    return fn


def major_minor_fn(P1, tup):
    k = P1.ndim - 1
    maps = []
    for j in range(k):
        marg = P1[0].sum(axis=tuple(a for a in range(k) if a != j))
        m = np.ones((1, marg.size), dtype=np.uint8)
        m[0, int(np.argmax(marg))] = 0
        f = float(1 - marg.max())
        maps.append(m if MIN_MAF <= f <= 1 - MIN_MAF else m[:0])
    return maps


def ry_fn(P1, tup):
    k = P1.ndim - 1
    m = np.array([[0, 1, 0, 1]], dtype=np.uint8)      # A C G T -> Y = {C, T}
    maps = []
    for j in range(k):
        marg = P1[0].sum(axis=tuple(a for a in range(k) if a != j))
        f = float(marg[1] + marg[3])
        maps.append(m if MIN_MAF <= f <= 1 - MIN_MAF else m[:0])
    return maps


# ---------------------------------------------------------------------------
def read_fasta_codes(path):
    lut = np.full(256, 255, dtype=np.uint8)
    for i, ch in enumerate("ACGT"):
        lut[ord(ch)] = i
        lut[ord(ch.lower())] = i
    seqs = []
    with open(path) as f:
        for line in f:
            if not line.startswith(">"):
                seqs.append(line.strip())
    A = np.frombuffer("".join(seqs).encode(), dtype=np.uint8).reshape(len(seqs), -1)
    return lut[A]


def column_shuffle(codes, rng):
    B = codes.copy()
    for j in range(B.shape[1]):
        B[:, j] = B[rng.permutation(B.shape[0]), j]
    return B


def all_tuples(L, k, W=None):
    if W is None:
        return np.array(list(itertools.combinations(range(L), k)), dtype=np.int64)
    out = []
    for a in range(L):
        for rest in itertools.combinations(range(a + 1, min(L, a + W + 1)), k - 1):
            out.append((a,) + rest)
    return np.array(out, dtype=np.int64)


def selex_part(rng, res):
    for tf in SELEX_TFS:
        codes = read_fasta_codes(os.path.join(SELEX, tf, "bg.fa"))
        assert codes.max() < 4, "non-ACGT symbol"
        M, L = codes.shape
        print(tf, M, L, flush=True)
        shuf = column_shuffle(codes, rng)
        for k in (3, 4):
            tuples = all_tuples(L, k)
            if k == 4:
                # every quadruple would take long in Python: a fixed random subset of 3,000
                sub = np.sort(rng.choice(len(tuples), size=min(3000, len(tuples)), replace=False))
                n_pos_all = len(tuples)
                tuples = tuples[sub]
            else:
                n_pos_all = len(tuples)
            for red, fn, c in (("onehot", onehot_maps_fn(4), 4), ("major_minor", major_minor_fn, 1),
                               ("R/Y", ry_fn, 1)):
                n_family = n_pos_all * c ** k     # upper bound on the scan's n_evaluated
                for which, X in (("real", codes), ("column_shuffled", shuf)):
                    s = size_artefact(X, tuples, 4, fn, M, n_family, label=f"{tf} k={k} {red} {which}")
                    s.update(dataset=f"selex_bg/{tf}", k=k, reduction=red, data=which,
                             n_position_tuples_sized=int(len(tuples)), n_position_tuples_scan=int(n_pos_all))
                    if k == 4:
                        # scale the expected-call count from the sampled quadruples to all of them
                        f = n_pos_all / len(tuples)
                        s["pred_bonf_calls_sampled"] *= f
                        s["pred_bonf_calls_scaled"] *= f
                    res.append(s)
                    print("   ", {x: s[x] for x in ("ncp1_max", "M_ncp_max", "pred_rate_0.001",
                                                    "pred_bonf_calls_scaled", "pred_lambda_q95")}, flush=True)


def selex_fg_part(rng, res):
    """Selected (fg) reads, PCR duplicates collapsed (np.unique rows), raw read frame, k = 3:
    the motif gives strong pairwise structure (selex.md section 2 / selex_contrast)."""
    for tf in SELEX_TFS[:2]:
        codes = read_fasta_codes(os.path.join(SELEX, tf, "fg.fa"))
        codes = codes[(codes < 4).all(axis=1)]
        codes = np.unique(codes, axis=0)
        M, L = codes.shape
        print(tf, "fg dedup", M, L, flush=True)
        shuf = column_shuffle(codes, rng)
        tuples = all_tuples(L, 3)
        for red, fn, c in (("onehot", onehot_maps_fn(4), 4), ("R/Y", ry_fn, 1)):
            for which, X in (("real", codes), ("column_shuffled", shuf)):
                s = size_artefact(X, tuples, 4, fn, M, len(tuples) * c ** 3,
                                  label=f"{tf} fg_dedup k=3 {red} {which}")
                s.update(dataset=f"selex_fg_dedup/{tf}", k=3, reduction=red, data=which,
                         n_position_tuples_sized=int(len(tuples)), n_position_tuples_scan=int(len(tuples)))
                res.append(s)
                print("   ", {x: s[x] for x in ("ncp1_max", "M_ncp_max", "pred_rate_0.001",
                                                "pred_bonf_calls_scaled", "pred_lambda_q95")}, flush=True)


def msa_part(rng, res, designs=None, n_max=3000):
    sys.path.insert(0, "/home/oliver/code/HGSSE/.claude/worktrees/agent-a1707188ceb9ac383/python")
    import hgsse.samples as hs
    lut = np.full(256, -1, dtype=np.int16)
    for i, ch in enumerate(AA):
        lut[ord(ch)] = i
    for fam in MSA_FAMS:
        A = np.load(os.path.join(MSA_CACHE, f"msa_{fam}.npy"))
        codes = lut[A.view(np.uint8).reshape(A.shape)]
        cl = hs.clean_alignment(codes, max_col_gap=(0.1, 0.2, 0.3, 0.5, 0.7, 0.9), min_cols=60,
                                max_row_gap=0.1)
        X = cl.matrix.astype(np.int64)
        # residual gaps imputed to the column's major residue (as msa.py, missing="major")
        for j in range(X.shape[1]):
            g = X[:, j] < 0
            if g.any():
                X[g, j] = np.bincount(X[~g, j], minlength=20).argmax()
        M, L = X.shape
        print(fam, M, L, flush=True)
        shuf = column_shuffle(X, rng)
        if designs is None:
            designs = ((3, 8, "onehot", onehot_maps_fn(20), 20),
                       (3, 30, "major_minor", major_minor_fn, 1))
        for k, W, red, fn, c in designs:
            tuples = all_tuples(L, k, W)
            n_pos_all = len(tuples)
            if len(tuples) > n_max:
                tuples = tuples[np.sort(rng.choice(len(tuples), n_max, replace=False))]
            n_family = n_pos_all * c ** k
            for which, Xd in (("real", X), ("column_shuffled", shuf)):
                s = size_artefact(Xd, tuples, 20, fn, M, n_family, chunk=20 if k == 3 else 2,
                                  label=f"{fam} k={k} W={W} {red} {which}")
                f = n_pos_all / len(tuples)
                s["pred_bonf_calls_sampled"] *= f
                s["pred_bonf_calls_scaled"] *= f
                s.update(dataset=f"msa_clean/{fam}", k=k, W=W, reduction=red, data=which,
                         n_position_tuples_sized=int(len(tuples)), n_position_tuples_scan=int(n_pos_all))
                res.append(s)
                print("   ", {x: s[x] for x in ("ncp1_max", "M_ncp_max", "pred_rate_0.001",
                                                "pred_bonf_calls_scaled", "pred_lambda_q95")}, flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    res = []
    parts = sys.argv[1:] or ["selex", "msa"]
    if "selex" in parts:
        selex_part(rng, res)
    if "msa" in parts:
        msa_part(rng, res)
    if "selexfg" in parts:
        selex_fg_part(rng, res)
    if "msa4" in parts:
        # k = 4, major_minor, window W = 12 as in validation/msa.py; 300 random quadruples
        # per family (each needs a 20^4-cell IPF)
        msa_part(rng, res, designs=((4, 12, "major_minor", major_minor_fn, 1),), n_max=300)
    tag = "_".join(parts)
    with open(os.path.join(OUT, f"real_pairwise_{tag}.json"), "w") as f:
        json.dump(dict(seed=SEED, min_maf=MIN_MAF, records=res), f, indent=1)


if __name__ == "__main__":
    main()
