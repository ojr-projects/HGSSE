# FIXED in M7.10 (widen="auto" widens only the shift range at k >= 4, calibrate._AUTO_WIDEN;
# tests/test_twins_k4_calibration.py).
#
# Regression: after M7.6b the aggregate twins test on the real EUR founders k = 4 null of
# validation/twins.py Q1 (chr21 x chr22 2+2 tuples, independent block shifts) had z_rank mean
# +0.25 (40 of 500 sets rejected at 5 %). This script toggles one twins setting at a time on that
# design (default: 300 sets x 200 targets, a few minutes; needs the 1000 Genomes slice
# cached by validation/human_ld.py, see docs/VALIDATION_DATA.md).
#
# Cause: widen=True's levels ((2, 1), (2, 2), (4, 4)), the M7.6b default at k >= 3, relax the
# MAF tolerance for the targets that are short of twins at level 0. Those are the sparse ones
# (rare sites; most 2^4 tables of rare sites are unidentifiable), and with a looser tolerance
# their identifiable twins are drawn from more common, less sparse sites. The null g2 of a sparse
# identifiable 2^4 table is larger (synthetic: mean chi2_1 CDF of g2 0.80 at min MAF 0.01 vs 0.51
# at 0.3), so these targets rank above their twins. The fixed M7.6b pool hid it (targets with
# few twins weigh little in z_rank, those with none are not used). Pool rounds, exclude_targets
# and max_shift are not the cause (rows below).
#
# Results (EUR founders, k = 4, 300 sets, binomial 95 % range of 5 % rejections 8-23):
#   variant                                    z_rank mean   sd    rej  twins found
#   M7.6b defaults (rounds + widen True)          +0.272    1.03   25     7.99
#   widen off                                      -0.010    1.01   17     2.75
#   exclude_targets=False (M7.6b otherwise)        +0.275    1.00   28     8.00
#   max_shift=200 (same as the default here)       +0.272    1.03   25     7.99
#   fixed pool (pre-M7.6b), widen True             +0.136    1.01   17     1.94
#   fixed pool, widen off (pre-M7.6b defaults)     +0.002    1.00   17     1.12
#   deep pool (n_twins 64, first 8), widen True    +0.066    1.03   15     7.99
#   tolerance-only levels ((1, 2), (1, 4))         +0.248    1.00   27     7.58
#   shift-only levels x2, x4, x8                   +0.102    0.99   17     7.42
#   shift-only levels x2 .. x16 (M7.10 default)    +0.107    0.98   14     7.82
#   shift-only, then tolerance (k = 3 levels)      +0.162    0.98   19     8.00
#   AFR founders: M7.6b +0.089 (found 8.00), M7.10 +0.056 (8.00)
#   EUR k = 3 (blocks 1+2): M7.6b -0.024, M7.10 -0.020 (8.00 found both)
import argparse
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
sys.path.insert(0, os.path.join(HERE, ".."))

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import hgsse.calibrate as cal  # noqa: E402
import twins as T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sets", type=int, default=300)
ap.add_argument("--subset", default="EUR_F")
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--only", default=None, help="semicolon-separated variant names")
args = ap.parse_args()
warnings.simplefilter("ignore")

hd = T.human_data(5000)
X = hd["H"][T.human_mask(hd, args.subset)]
ds = T.dset(T.pad_chr(X, hd["n1"]))
gen = T.gen_cross(hd["n1"], hd["n2"], args.k)
orig_rounds = cal._twin_pool_rounds


def fixed_pool(*a, **kw):                      # the pre-M7.6b pool: one draw, no rounds
    return orig_rounds(*a, **dict(kw, exclude_unidentifiable=False))


VARIANTS = {
    "M7.6b defaults (widen True)": dict(widen=True),
    "widen off": dict(widen=None),
    "exclude_targets False": dict(widen=True, exclude_targets=False),
    "max_shift 200": dict(widen=True, max_shift=200),
    "fixed pool, widen True": dict(widen=True, _fixed=True),
    "fixed pool, widen off": dict(widen=None, _fixed=True),
    "deep pool, widen True": dict(widen=True, _deep=True),
    "tolerance-only levels": dict(widen=((1, 2), (1, 4))),
    "shift-only x2..x8": dict(widen=((2, 1), (4, 1), (8, 1))),
    "shift-only, then tolerance (k = 3 levels)": dict(widen=cal._AUTO_WIDEN_K3),
    "M7.10 default (auto)": dict(),
}
for name, kw in VARIANTS.items():
    if args.only and name not in args.only.split(";"):
        continue
    kw = dict(kw)
    fixed, deep = kw.pop("_fixed", False), kw.pop("_deep", False)
    cal._twin_pool_rounds = fixed_pool if fixed else orig_rounds
    rng = np.random.default_rng(11 + args.k)
    z, found, t0 = [], [], time.time()
    for s in range(args.sets):
        tg = T.draw_identifiable(ds, gen, 200, rng)
        tr = T.tb(ds, tg, T.DEEP if deep else 8, seed=(11 + args.k) * 1000 + s,
                  blocks=T.CROSS_BLOCKS[args.k], block_shift="independent", **kw)
        if deep:
            r = T.first_n(tr, 8)
            z.append(r["aggregate"]["z_rank"])
            found.append(r["n_found"].mean())
        else:
            z.append(tr.aggregate["z_rank"])
            found.append(tr.n_found.mean())
    z = np.array(z)
    lo, hi = stats.binom.interval(0.95, z.size, 0.05)
    print(f"{name:32s} z_rank {z.mean():+.3f} sd {z.std(ddof=1):.2f} rej {(z > 1.645).sum()} "
          f"[{lo:.0f}-{hi:.0f}] found {np.mean(found):.2f} ({time.time() - t0:.0f} s)", flush=True)
cal._twin_pool_rounds = orig_rounds
