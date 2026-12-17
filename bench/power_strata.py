#!/usr/bin/env python
"""Power cost of sample strata (M6, spec §15.4) on planted XOR signals.

For each order k = 2..5, background (iid or LD), number of *random* (uninformative) strata
S in {1, 2, 4, 8} and placement of the signal ("all": planted in every sample; "one": planted
only inside stratum 0 with the same number of moved samples, i.e. eps_one = S * eps, clipped
to feasibility), the planted tuple's statistics are computed with the oracle
(hgsse.reference) and compared at a Bonferroni threshold for N_TESTS = 1e6 tests:

  unstrat : pooled g2 (chi^2_1)              common : g2_common (chi^2_1)
  sum     : g2_sum ~ chi^2_{n_informative}

Reported per cell: power (fraction of replicates past the threshold) and the mean
detection z (normal quantile of the p-value, so the three rules are comparable).

Usage: .venv/bin/python bench/power_strata.py [--reps 200] [--M 2000]
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from hgsse import reference as R  # noqa: E402
from hgsse import synth as S  # noqa: E402

N_TESTS = 1e6
EPS = {2: 0.16, 3: 0.11, 4: 0.115, 5: 0.12}


def zq(log10_p: float) -> float:
    """Normal quantile of a (two-sided) p-value given as log10 p (stable)."""
    lp = log10_p * math.log(10.0) - math.log(2.0)
    return float(-stats.norm.ppf(math.exp(lp))) if lp > -700 else math.sqrt(-2.0 * lp)


def one_rep(rng, M, k, S_, where, background):
    L = k + 2
    if background == "iid":
        X, _ = S.binary_iid(M, L, maf=(0.3, 0.5), seed=rng)
    else:
        X, _ = S.binary_ld(M, L, maf=(0.3, 0.5), rho=0.5, seed=rng)
    loci = list(range(1, k + 1))
    strata = rng.integers(0, S_, M)
    eps = EPS[k]
    if where == "all" or S_ == 1:
        Xp, _ = S.plant_xor(X, loci, eps, rng=rng, parity="auto", on_infeasible="clip")
    else:
        Xp = X.copy()
        idx = np.flatnonzero(strata == 0)
        sub, _ = S.plant_xor(X[idx], loci, min(0.95, S_ * eps), rng=rng, parity="auto",
                             on_infeasible="clip")
        Xp[idx] = sub
    t = R.stratum_tables(Xp, loci, strata, S_)
    pooled = R.g2(t.sum(axis=0))
    r = R.g2_stratified(t, R.DEFAULT_MIN_STRATUM_SIZE)
    p = R.stratified_log10_p(r)
    return dict(unstrat=R.asymptotic_log10_p(pooled.g2), common=p["common"], sum=p["sum"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--M", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    thr = math.log10(0.05 / N_TESTS)
    print(f"M = {args.M}, reps = {args.reps}, Bonferroni over {N_TESTS:.0e} tests "
          f"(log10 p <= {thr:.2f}); eps by k = {EPS}; random strata, min_stratum_size = "
          f"{R.DEFAULT_MIN_STRATUM_SIZE}")
    print(f"{'bg':>4} {'k':>2} {'S':>2} {'signal':>6} | {'power unstrat':>13} {'common':>7} "
          f"{'sum':>7} | {'mean z unstrat':>14} {'common':>7} {'sum':>7}")
    rng = np.random.default_rng(args.seed)
    for background in ("iid", "ld"):
        for k in (2, 3, 4, 5):
            for S_ in (1, 2, 4, 8):
                for where in (("all",) if S_ == 1 else ("all", "one")):
                    res = [one_rep(rng, args.M, k, S_, where, background)
                           for _ in range(args.reps)]
                    pw = {m: np.mean([r[m] <= thr for r in res]) for m in res[0]}
                    zz = {m: np.mean([zq(r[m]) for r in res]) for m in res[0]}
                    print(f"{background:>4} {k:>2} {S_:>2} {where:>6} | {pw['unstrat']:>13.2f} "
                          f"{pw['common']:>7.2f} {pw['sum']:>7.2f} | {zz['unstrat']:>14.2f} "
                          f"{zz['common']:>7.2f} {zz['sum']:>7.2f}", flush=True)


if __name__ == "__main__":
    main()
