"""Step 1: exact (no sampling) size of the k-way term induced by merging categories of a
pairwise-only log-linear model.

Outputs results/exact.json and prints the tables used in docs/investigations/onehot_collapse.md:
  A. closed-form 3-letter, 3-site chain example (theta and ncp per sample vs J);
  B. structural zero checks (conditions under which the collapsed k-way term vanishes);
  C. random Potts models: distribution of |theta| and ncp per sample over valid channel
     tuples, for onehot / major_minor / R/Y, chain / clique / star, r = 3, 4, 20, k = 3, 4,
     plus the predicted rejection rate at M = 1e3..1e6 (alpha = 0.05, 1e-3, 5e-8).
Deterministic (seed 20261220).  Run: python exact.py
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

SEED = 20261220
SIGMAS = {"weak": 0.1, "moderate": 0.3, "strong": 1.0}
MS = [1_000, 10_000, 100_000, 1_000_000]
ALPHAS = [0.05, 1e-3, 5e-8]
OUT = os.path.join(C.HERE, "results")


def closed_form_chain(J: float):
    """Sites 1-2-3, letters {A,B,C}, zero fields, J12(B,B) = J23(B,B) = J, all else 0.
    Channels: site1 = B, site2 = A (so site 2's class 0 = {B, C} is merged), site3 = B.
    Given X2 = A sites 1 and 3 are independent, so theta = -log OR(Y1, Y3 | Y2 = 0), a
    two-component mixture over X2 in {B, C}."""
    e = math.exp(J)
    pB = e / (e + 2.0)            # P(X1 = B | X2 = B)
    pC = 1.0 / 3.0                # P(X1 = B | X2 = C)
    wB_raw, wC_raw = (e + 2.0) ** 2, 9.0     # unnormalised weights of X2 = B, C
    wB, wC = wB_raw / (wB_raw + wC_raw), wC_raw / (wB_raw + wC_raw)
    P11 = wB * pB ** 2 + wC * pC ** 2
    P10 = wB * pB * (1 - pB) + wC * pC * (1 - pC)
    P00 = wB * (1 - pB) ** 2 + wC * (1 - pC) ** 2
    theta_cf = -math.log(P11 * P00 / P10 ** 2)
    # exact cross-check by enumeration
    h = [np.zeros(3)] * 3
    Jm = np.zeros((3, 3))
    Jm[1, 1] = J
    P = C.joint(h, {(0, 1): Jm, (1, 2): Jm}, 3, 3)
    eye = np.eye(3, dtype=np.uint8)
    t = C.collapse(P, [eye[1], eye[0], eye[1]])
    # pairwise log OR of the coupled channels for reference (site1=B vs site2=B)
    P12 = P.sum(axis=2)
    b = np.array([0, 1, 0], dtype=bool)
    n11 = P12[np.ix_(b, b)].sum()
    n10 = P12[np.ix_(b, ~b)].sum()
    n01 = P12[np.ix_(~b, b)].sum()
    n00 = P12[np.ix_(~b, ~b)].sum()
    lor12 = math.log(n11 * n00 / (n10 * n01))
    return dict(J=J, theta_closed_form=theta_cf, theta_enumerated=C.theta(t),
                ncp_per_sample=C.ncp_per_sample(t), pair_log_or_B_B=lor12,
                m_for_50pct_power_at_5e8=m_for_power(C.ncp_per_sample(t), 5e-8, 0.5))


def m_for_power(ncp1: float, alpha: float, power: float) -> float:
    if ncp1 <= 0:
        return float("inf")
    from scipy import optimize, stats
    crit = stats.chi2.isf(alpha, 1)
    f = lambda lam: stats.ncx2.sf(crit, 1, lam) - power  # noqa: E731
    lam = optimize.brentq(f, 1e-9, 1e6)
    return lam / ncp1


def structural_checks(rng):
    """Cases where the merged k-way term must vanish, and generic cases where it does not."""
    out = []
    r = 4
    eye = C.onehot_maps(r)

    def max_abs_theta(P):
        return max(abs(C.theta(t)) for _, t in C.channel_tuples(P, [eye] * P.ndim, 0.0))

    # 1. generic clique, k = 3
    h, J = C.draw_model(rng, 3, r, 0.5, 1.0, "clique")
    out.append(("k=3 clique, generic J (sd 1)", max_abs_theta(C.joint(h, J, 3, r))))
    # 2. chain, k = 3, generic
    h, J = C.draw_model(rng, 3, r, 0.5, 1.0, "chain")
    out.append(("k=3 chain 0-1-2, generic J", max_abs_theta(C.joint(h, J, 3, r))))
    # 3. chain with the middle site lumpable: J01(:, x1) and J12(x1, :) identical for all x1
    #    except one letter (so every one-hot class 0 at site 1 is homogeneous except via that letter)
    h = [rng.normal(0, 0.5, r) for _ in range(3)]
    a = rng.normal(0, 1, r)
    b = rng.normal(0, 1, r)
    J01 = np.zeros((r, r))
    J12 = np.zeros((r, r))
    J01[:, 0] = a        # only letter 0 at the middle site couples
    J12[0, :] = b
    P = C.joint(h, {(0, 1): J01, (1, 2): J12}, 3, r)
    # channel tuples whose middle channel is letter 0: class 0 = {1,2,3}, homogeneous -> zero
    th_mid0 = max(abs(C.theta(C.collapse(P, [eye[i], eye[0], eye[j]]))) for i in range(r) for j in range(r))
    th_mid1 = max(abs(C.theta(C.collapse(P, [eye[i], eye[1], eye[j]]))) for i in range(r) for j in range(r))
    out.append(("k=3 chain, middle couples via one letter; middle channel = that letter (class 0 homogeneous)", th_mid0))
    out.append(("same model, middle channel = another letter (class 0 mixes the coupled letter)", th_mid1))
    # 4. chain whose middle site has only 2 letters (no merge at the middle)
    h, J = C.draw_model(rng, 3, r, 0.5, 1.0, "chain")
    h[1] = np.array([0.0, 0.0, -60.0, -60.0])   # middle letters 2, 3 essentially absent
    P = C.joint(h, J, 3, r)
    vals = [abs(C.theta(C.collapse(P, [eye[i], eye[0], eye[j]]))) for i in range(r) for j in range(r)]
    out.append(("k=3 chain, middle site biallelic (2 letters present)", max(vals)))
    # 5. disconnected: edge 0-1 only, site 2 free
    h, J = C.draw_model(rng, 3, r, 0.5, 1.0, "chain")
    J.pop((1, 2))
    out.append(("k=3, one edge only (site 2 independent)", max_abs_theta(C.joint(h, J, 3, r))))
    # 6. k = 4 chain, k = 4 star (centre merged)
    h, J = C.draw_model(rng, 4, r, 0.5, 1.0, "chain")
    out.append(("k=4 chain 0-1-2-3, generic J", max_abs_theta(C.joint(h, J, 4, r))))
    h, J = C.draw_model(rng, 4, r, 0.5, 1.0, "star")
    out.append(("k=4 star centred on site 0, generic J", max_abs_theta(C.joint(h, J, 4, r))))
    # 7. k = 4 chain with sites 1 and 2 (interior) biallelic: no merge at interior sites
    h, J = C.draw_model(rng, 4, r, 0.5, 1.0, "chain")
    h[1] = np.array([0.0, 0.0, -60.0, -60.0])
    h[2] = np.array([0.0, 0.0, -60.0, -60.0])
    P = C.joint(h, J, 4, r)
    vals = [abs(C.theta(C.collapse(P, [eye[i], eye[0], eye[0], eye[j]]))) for i in range(r) for j in range(r)]
    out.append(("k=4 chain, both interior sites biallelic (only leaves merged)", max(vals)))
    # 8. full-table no-k-way test on generic clique models (must be exactly 0)
    h, J = C.draw_model(rng, 3, r, 0.5, 1.0, "clique")
    out.append(("full 4^3 table, k=3 clique: ncp of the (r-1)^k-df test", C.full_table_ncp(C.joint(h, J, 3, r))))
    h, J = C.draw_model(rng, 4, r, 0.5, 1.0, "clique")
    out.append(("full 4^4 table, k=4 clique: ncp of the (r-1)^k-df test", C.full_table_ncp(C.joint(h, J, 4, r))))
    return [dict(case=c, value=v) for c, v in out]


RY = [np.array([0, 1, 0, 1], dtype=np.uint8)]          # ACGT -> R/Y (bit 1 = C or T)


def major_minor_maps(P):
    k = P.ndim
    maps = []
    for i in range(k):
        marg = P.sum(axis=tuple(a for a in range(k) if a != i))
        m = np.ones(P.shape[0], dtype=np.uint8)
        m[int(np.argmax(marg))] = 0
        maps.append([m])
    return maps


def grid(rng, n_models):
    rows = []
    for r in (3, 4, 20):
        for k in (3, 4):
            if r == 20 and k == 4:
                continue        # 20^4 x up to 20^4 tuples: skipped (cost), k = 3 shown
            for topo in ("chain", "clique") + (("star",) if k == 4 else ()):
                for sname, sj in SIGMAS.items():
                    nm = n_models if r < 20 else max(10, n_models // 10)
                    sh = 0.5 if r < 20 else 1.0
                    vals = {"onehot": [], "major_minor": []}
                    if r == 4:
                        vals["R/Y"] = []
                    full = []
                    for _ in range(nm):
                        h, J = C.draw_model(rng, k, r, sh, sj, topo)
                        P = C.joint(h, J, k, r)
                        for _, t in C.channel_tuples(P, [C.onehot_maps(r)] * k, 0.05):
                            vals["onehot"].append((abs(C.theta(t)), C.ncp_per_sample(t)))
                        for _, t in C.channel_tuples(P, major_minor_maps(P), 0.05):
                            vals["major_minor"].append((abs(C.theta(t)), C.ncp_per_sample(t)))
                        if r == 4:
                            for _, t in C.channel_tuples(P, [RY] * k, 0.05):
                                vals["R/Y"].append((abs(C.theta(t)), C.ncp_per_sample(t)))
                        if r <= 4:
                            full.append(C.full_table_ncp(P))
                    for red, v in vals.items():
                        if not v:
                            continue
                        a = np.array(v)
                        rec = dict(r=r, k=k, topology=topo, coupling=sname, sigma_j=sj,
                                   reduction=red, n_models=nm, n_tuples=len(a),
                                   abs_theta_median=float(np.median(a[:, 0])),
                                   abs_theta_q90=float(np.quantile(a[:, 0], 0.9)),
                                   abs_theta_max=float(a[:, 0].max()),
                                   ncp1_median=float(np.median(a[:, 1])),
                                   ncp1_q90=float(np.quantile(a[:, 1], 0.9)),
                                   ncp1_max=float(a[:, 1].max()),
                                   full_table_ncp1_max=float(max(full)) if full else None)
                        for M in MS:
                            for al in ALPHAS:
                                rec[f"pred_rate_M{M}_a{al:g}"] = float(np.mean(
                                    [C.power_1df(M * n, al) for n in a[:, 1]]))
                        rows.append(rec)
                        print(r, k, topo, sname, red, len(a),
                              f"|th| med {rec['abs_theta_median']:.2e} q90 {rec['abs_theta_q90']:.2e}",
                              f"ncp1 med {rec['ncp1_median']:.2e} q90 {rec['ncp1_q90']:.2e}",
                              " ".join(f"{rec[f'pred_rate_M{M}_a0.001']:.3f}" for M in MS), flush=True)
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    cf = [closed_form_chain(J) for J in (0.25, 0.5, 1.0, 2.0, 3.0)]
    for c in cf:
        print(c)
    sc = structural_checks(rng)
    for s in sc:
        print(f"{s['value']:.3e}  {s['case']}")
    n_models = int(os.environ.get("N_MODELS", "100"))
    g = grid(rng, n_models)
    with open(os.path.join(OUT, "exact.json"), "w") as f:
        json.dump(dict(seed=SEED, sigmas=SIGMAS, closed_form=cf, structural=sc, grid=g), f, indent=1)


if __name__ == "__main__":
    main()
