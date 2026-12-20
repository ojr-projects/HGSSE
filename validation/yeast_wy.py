#!/usr/bin/env python
"""M21: all-marker pairwise (k = 2) contrast scans of the yeast BY x RM cross with the
Westfall-Young permutation threshold (``scan(..., contrast=y, fwer="permutation")``, M19).

Run from the repository root (the virtualenv is the main checkout's .venv):

    .venv/bin/python validation/yeast_wy.py            # full  -> results/yeast_wy.{json,md}
    .venv/bin/python validation/yeast_wy.py --quick    # quick -> results/yeast_wy.quick.*
    .venv/bin/python validation/yeast_wy.py --assemble-only   # re-assemble from the cache

Question. For every trait with a published QTL-QTL list (Bloom et al. 2015,
``bloom2015_int.txt``: 19 traits, 266 pairs), how many published pairs does an exhaustive
scan of ALL marker pairs detect at the WY permutation threshold, against exact Bonferroni,
and how many extra calls lie NOT near any published pair of that trait (potential false
positives or novel pairs; both counts are reported, neither is interpreted as a discovery)?

PROTOCOL (fixed and committed with the --quick results before the full run; do not edit
after the fact; amendments go to a dated "Amendments" list below)
=========================================================================================

Data (read-only inputs; loaders shared with validation/head_to_head.py and yeast_k3.py).
  * Discovery: the 2,110-segregant development split (28,220 haploid markers, bit 1 = RM,
    no missing genotypes; family_id = tetrad), as in M14 / M16.
  * Replication: the 2,280 segregants of the full 4,390 panel that are not in the
    development split (yeast_k3.load_full_panel, which checks that the split is an exact
    subset in genotypes, traits and whole tetrads). Note: the published list was derived
    from the full panel, so replication of calls that match a published pair is not
    independent of the list; replication of unpublished calls is.
  * Published list as in head_to_head.load_yeast (1-based marker indices, checked against
    chromosome and position).

Trait -> groups (as head_to_head.binarise, M14): high = trait value above the median of the
non-missing segregants (ties at the median go low); missing values dropped. The same rule is
applied inside the replication half.

Scan. All C(L, 2) pairs of the L markers passing min_maf 0.05 in the analysed segregants
(L = 28,220 for every trait in the full run; quick mode: every 4th marker, the M14 grid);
topology window(2, L-1) as in wy_contrast.py G3 / investigation (L pattern rows; fits in
memory). ``contrast=y``, exact conditional p (default), ``fwer="permutation"``,
``n_perm=1000``, ``perm_seed=2026`` (the M19 G3 seed, so CopperSulfate is directly
comparable), ``wy_depth=5000``, ``top_k=5000``, device cuda (6 threads). wy_depth = 5000
instead of the default 50 because the shipped rule only calls hits ranked below wy_depth
(the screened family): at full marker density one strong locus pair occupies hundreds of
ranks, so depth 50 would cap the number of locus pairs that can be called. Measured cost on
CopperSulfate (5 permutations): 0.12 / 0.20 / 0.39 s per permutation at depth 50 / 5,000 /
20,000, minimiser ranks 0-2 at every depth (the screened minimum did not change).

Calls (alpha = 0.05).
  * WY: ``log10_p_wy <= log10(0.05)`` (only hits ranked < wy_depth can be called).
  * Exact Bonferroni: ``log10_p_exact_testable_bonf <= log10(0.05)`` on the same top-5,000
    list (Bonferroni over n_testable; n_testable vs n_evaluated is reported; M14 used
    n_evaluated, equal here unless reported otherwise).
  * Truncation: if hit #5,000 is itself a call, the call counts are lower bounds (flagged).

Matching (head_to_head.match_published, M14): a published pair (q1, q2) is FOUND if at
least one called output pair has one end on q1's chromosome within +-50 kb of q1 and the
other end on q2's chromosome within +-50 kb of q2 (either orientation). An output pair is
"near a published pair" by the same rule against any published pair of the SAME trait;
EXTRA calls = called pairs near no published pair of that trait (also reported: how many
of them are near a published pair of another trait).

Clustering of calls into locus pairs (linked markers give many correlated calls per locus
pair).
  * Primary (M14 rule): greedy clumping in score order; a pair joins the first index pair
    whose two ends are each within 50 kb of its two ends on the same chromosomes (either
    orientation) (head_to_head.clump_pairs).
  * Secondary (LD rule): greedy in score order; a pair joins the first index pair with
    |r| >= 0.5 between corresponding ends (either orientation), r = genotype correlation in
    the discovery segregants. At full density 50 kb is ~18 cM in yeast and |r| at 50 kb is
    still high, so the LD rule merges more.
  Reported: called clumps / LD clusters, and how many of each contain no pair near a
  published pair of the trait.

Gates.
  G1 calibration on real genotypes (held-out null). For every trait, 20 null traits (quick:
     5): the trait values permuted WITHIN TETRADS (yeast_k3.permute_within; missing values
     stay in place, so the group sizes equal the real trait's), binarised by the same rule,
     scanned with the identical pipeline (top_k = wy_depth), and the screened statistic
     (minimum exact p over the wy_depth best by g2_contrast, asymptotic p where the exact p
     is capped: the WY rule) compared with the REAL trait's WY permutation minima (valid:
     the real trait's label permutations have the same law as the null trait's, since the
     group sizes are equal). A null trait rejects if its adjusted p <= 0.05. Within-tetrad
     permutation keeps any tetrad and plate (batch) clustering of the trait (tetrads are
     nested in plates), so this null is MORE structured than the free label permutation
     the threshold uses: it tests exchangeability, not just the arithmetic. Gate: rejection
     rate over all null traits <= the one-sided binomial 95 % limit of a 5 % rate. Caveat:
     null traits of one trait share that trait's threshold (correlated within trait); the
     per-trait counts are reported.
  G2 threshold ratio: CopperSulfate at 28,220 markers, WY / exact-Bonferroni fold
     reproduces M19 (219.4x, 95 % MC [204.2, 339.7], depth 50, same seed): pass if this
     run's fold lies in M19's interval or 219.4 lies in this run's interval. (Not evaluable
     in quick mode: reported only.)
  G3 replication of calls in the held-out 2,280 segregants. Candidates: the lead pair of
     every WY-called 50-kb clump (all traits). Each is tested in the replication half
     (median split inside the half) with the exact contrast p. Replicated = same sign of
     theta_diff and p <= 0.05 / (number of candidates). Reported (not gated: there is no
     pass value for a discovery rate): replication rate overall and split Bonferroni-called /
     WY-only and published-matching / unpublished, with the null expectation (a candidate
     with no effect replicates with probability (0.05 / n) / 2; nominal same-sign p < 0.05
     with 0.025). Baseline: the lead pairs of the 10 best NON-called clumps per trait, same
     test. The published Ethanol pair is the positive control (yeast_k3).
  G4 determinism: same seed gives identical permutation minima, minimiser ranks, adjusted p
     and hit ranks at OMP_NUM_THREADS = 3 vs 6 (CPU subprocesses; CopperSulfate, 2,000
     evenly spaced markers, n_perm = 30, wy_depth = 200; and with strata=plate on 300 evenly
     spaced markers, the stratified contrast being slow, see Exchangeability).
  G5 depth diagnostic: every run's minimiser ranks (max, boundary flag). A flagged trait is
     re-run with wy_depth = 20,000 and both results are reported (the re-run's calls replace
     the primary only in a separate column). Gate: no flagged run remains flagged after the
     re-run.

Exchangeability (checked from data on disk, before any scan). Segregant IDs "PP_WW" encode
the plate PP (50 plates, 5-68 segregants); tetrads (family_id) are nested in plates. Per
trait: one-way ANOVA of the trait by plate, chi-square of the binarised trait by plate, and
the within-tetrad intraclass correlation (with 2:2 segregation an additive genetic trait has
a NEGATIVE sib correlation, about -h^2/3; a positive ICC would indicate tetrad-level batch
effects). A trait is flagged for plate structure if the plate ANOVA p or the binarised
chi-square p is < 0.05 / 19. Pre-scan result: CobaltChloride (binarised chi-square p = 1e-6),
YNB (ANOVA p = 6e-13, chi-square p = 1e-7) and YPD (ANOVA p = 3e-4) are flagged; no trait has
a positive tetrad ICC (-0.22 to -0.002).
  The planned remedy, re-running flagged traits with ``strata=plate``, is NOT feasible at
  this size: measured before any full scan (YPD, 2 groups x 50 plates, min_stratum_size 5,
  annotate off), the stratified contrast costs ~33 us per pair on 6 CPU threads and ~55 us
  on the GPU (300 markers: 1.5 / 2.2 s; 1,000 markers: 16.7 / 27.6 s; unstratified 0.02 s),
  i.e. ~4 h per scan at 28,220 markers and ~4,000 h for 1,000 permutations. Instead, for
  each flagged trait:
  (a) plate-adjusted run: the trait minus its plate mean (non-missing segregants), then
      the same median split and the same unstratified WY scan; thresholds, calls and
      published pairs found are compared with the primary run;
  (b) G1b: 100 within-tetrad permuted null traits (tetrads are nested in plates, so each
      null trait keeps the plate composition of high / low exactly) against the primary
      run's WY minima; gate as G1 on the pooled 300 (the first 20 per flagged trait are
      also part of G1).
  The determinism check G4 still exercises strata=plate (300 markers).

k = 2 hits here are on binary (haploid) genotypes: the one-hot channel-merge artefact of
multi-letter alphabets does not apply.

GPU use: every GPU unit (one trait's WY run, one trait's null set, one plate-adjusted run) is a
subprocess wrapped in ``flock <scratchpad>/gpu.lock``, started only when no
``binding_k34`` / ``yeast_k3.py`` process is running. Results are cached per unit in
validation/cache/yeast_wy/<mode>/ so a restart resumes.

Amendments: (none)
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "6")
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, HERE)

import hgsse  # noqa: E402
import head_to_head as h2h  # noqa: E402

RESULTS = os.path.join(HERE, "results")
CACHE = os.path.join(HERE, "cache", "yeast_wy")
GPU_LOCK = "/tmp/claude-1000/s/340738835001/scratchpad/gpu.lock"
GPU_RIVALS = "binding_k34|yeast_k3.py"

ALPHA = 0.05
LA = math.log10(ALPHA)
MIN_MAF = 0.05
MATCH_BP = 50_000
CLUMP_BP = 50_000
LD_R = 0.5
PERM_SEED = 2026
NULL_SEED = 21
STRATA_MIN = 5
RERUN_DEPTH = 20_000
N_BASELINE = 10
THREADS = 6
M19_COPPER = (219.4, 204.2, 339.7)
PLATE_FLAG_P = 0.05 / 19

FULL = dict(n_perm=1000, depth=5000, n_null=20, n_null_flagged=100, step=1, traits=None)
QUICK = dict(n_perm=200, depth=1000, n_null=5, n_null_flagged=10, step=4,
             traits=["CopperSulfate", "Ethanol", "YPD"])


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


# =======================================================================================
# data
# =======================================================================================
_Y = None


def yeast():
    """head_to_head.load_yeast + tetrad (family) and plate codes of the dev segregants."""
    global _Y
    if _Y is None:
        Y = h2h.load_yeast()
        prow = [ln.rstrip("\n").split("\t") for ln in open(h2h.YEAST_PHENO)]
        jf = prow[0].index("family_id")
        ids = [r[0] for r in prow[1:]]
        _, fam = np.unique([r[jf] for r in prow[1:]], return_inverse=True)
        _, plate = np.unique([s.split("_")[0] for s in ids], return_inverse=True)
        Y.update(ids=ids, fam=fam.astype(np.int64), plate=plate.astype(np.int64))
        _Y = Y
    return _Y


def marker_idx(step):
    return np.arange(0, h2h.YEAST_SHAPE[1], step)


def dataset(X):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return hgsse.Dataset.from_numpy(np.ascontiguousarray(X, dtype=np.uint8),
                                        min_maf=MIN_MAF, compact=False)


def topo(L):
    return hgsse.Topology.window(2, L - 1, max_rows=10**9)


def exchangeability(Y):
    out = {}
    plate, fam = Y["plate"], Y["fam"]
    nest = sum(len(np.unique(plate[fam == f])) > 1 for f in np.unique(fam))
    for tr in sorted(Y["published"]):
        t = Y["traits"][tr]
        k = ~np.isnan(t)
        y = (t[k] > np.median(t[k])).astype(int)
        pk = plate[k]
        gs = [t[k][pk == p] for p in np.unique(pk)]
        F, pF = stats.f_oneway(*gs)
        tab = np.array([[np.sum((pk == q) & (y == 1)), np.sum((pk == q) & (y == 0))]
                        for q in np.unique(pk)])
        pchi = float(stats.chi2_contingency(tab)[1])
        ff, tt = fam[k], t[k]
        uf, inv, cnt = np.unique(ff, return_inverse=True, return_counts=True)
        gm = np.bincount(inv, tt) / cnt
        msb = np.sum(cnt * (gm - tt.mean()) ** 2) / (len(uf) - 1)
        msw = np.sum((tt - gm[inv]) ** 2) / (len(tt) - len(uf))
        n0 = (len(tt) - np.sum(cnt ** 2) / len(tt)) / (len(uf) - 1)
        icc = (msb - msw) / (msb + (n0 - 1) * msw)
        out[tr] = dict(n=int(k.sum()), plate_anova_F=float(F), plate_anova_p=float(pF),
                       plate_chi2_binarised_p=pchi, tetrad_icc=float(icc),
                       flagged=bool(min(pF, pchi) < PLATE_FLAG_P))
    return dict(per_trait=out, n_plates=int(len(np.unique(plate))),
                n_tetrads=int(len(np.unique(fam))), tetrads_spanning_plates=int(nest),
                plate_sizes=[int(x) for x in np.bincount(plate)],
                flag_rule=f"plate ANOVA p or binarised chi-square p < {PLATE_FLAG_P:.4g}",
                flagged=[t for t, d in out.items() if d["flagged"]])


# =======================================================================================
# GPU workers (each runs in its own flock-held subprocess)
# =======================================================================================
def _unit_path(mode, name):
    d = os.path.join(CACHE, mode)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def plate_adjusted(t, plate):
    """Trait minus its plate mean over non-missing segregants (missing stay missing)."""
    out = t.copy()
    k = ~np.isnan(t)
    for q in np.unique(plate[k]):
        m = k & (plate == q)
        out[m] = t[m] - t[m].mean()
    return out


def worker_trait(mode, trait, depth, strata, device, plateadj=False):
    cfg = QUICK if mode == "quick" else FULL
    Y = yeast()
    idx = marker_idx(cfg["step"])
    t = Y["traits"][trait]
    if plateadj:
        t = plate_adjusted(t, Y["plate"])
    keep, y, med = h2h.binarise(t)
    ds = dataset(Y["X"][keep][:, idx])
    kw = {}
    tag = f"{trait}_d{depth}"
    if strata:
        kw = dict(strata=Y["plate"][keep], min_stratum_size=STRATA_MIN)
        tag += "_plate"
    if plateadj:
        tag += "_plateadj"
    t0 = time.time()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        r = hgsse.scan(ds, topo(ds.L), contrast=y, top_k=depth, device=device,
                       n_threads=THREADS, fwer="permutation", n_perm=cfg["n_perm"],
                       perm_seed=PERM_SEED, wy_depth=depth, **kw)
    wall = time.time() - t0
    h, w = r.hits, r.wy
    loc = np.asarray(h.loci, dtype=np.int64)
    lo, hi = w.threshold_ci(ALPHA)
    meta = dict(trait=trait, mode=mode, depth=depth, strata=bool(strata),
                plate_adjusted=bool(plateadj), device=w.device,
                n_samples=int(keep.sum()), n_high=int(y.sum()), median=float(med),
                L=int(ds.L), L_valid=int(np.sum(ds.col_valid)), n_perm=int(w.n_perm),
                seed=int(w.seed), n_testable=int(r.n_testable), n_evaluated=int(r.n_evaluated),
                n_tests_bonf=int(w.n_tests_bonf), truncated=bool(r.truncated),
                log10_threshold=float(w.threshold(ALPHA)), log10_threshold_ci=[lo, hi],
                fold=float(w.fold_vs_bonferroni(ALPHA)),
                fold_ci=[10 ** (lo - math.log10(ALPHA / w.n_tests_bonf)),
                         10 ** (hi - math.log10(ALPHA / w.n_tests_bonf))],
                boundary=w.boundary, n_exhausted=int(np.sum(w.exhausted)),
                seconds=wall, seconds_perm=float(w.seconds),
                seconds_per_perm_median=float(w.seconds_per_perm_median),
                warnings=sorted({f"{x.category.__name__}: {str(x.message)[:200]}" for x in wl}))
    if strata:
        from hgsse.contrast import build_contrast
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cs = build_contrast(y, ds.bits, strata=kw["strata"], min_stratum_size=STRATA_MIN)
        used = np.asarray(cs.stratum_used, bool)
        pl = kw["strata"]
        meta["strata_info"] = dict(n_strata_used=int(used.sum()), n_strata=int(used.size),
                                   n_samples_in_used=int(np.isin(pl, np.flatnonzero(used)).sum()))
    np.savez(_unit_path(mode, tag + ".npz"),
             a=idx[loc[:, 0]], b=idx[loc[:, 1]], score=np.asarray(h.score, float),
             lpe=np.asarray(h.log10_p_exact, float), lpa=np.asarray(h.log10_p_contrast, float),
             theta=np.asarray(h.theta_diff, float),
             lpb=np.asarray(h.log10_p_exact_testable_bonf, float),
             lpb_eval=np.asarray(h.log10_p_exact_bonf, float),
             stat=np.asarray(w.log10_p_stat, float), wy=np.asarray(w.log10_p_wy, float),
             minima=w.min_log10_p, ranks=w.minimiser_rank, exhausted=w.exhausted)
    with open(_unit_path(mode, tag + ".json"), "w") as f:
        json.dump(meta, f, indent=1, default=float)
    log(f"{tag}: fold {meta['fold']:.1f} [{meta['fold_ci'][0]:.1f}, {meta['fold_ci'][1]:.1f}] "
        f"max rank {w.boundary['max_rank']} flagged {w.boundary['flagged']} "
        f"{w.seconds_per_perm_median:.3f} s/perm, {wall:.0f} s")


def _screened_stat(h, depth):
    le = np.asarray(h.log10_p_exact, float)[:depth]
    la = np.asarray(h.log10_p_contrast, float)[:depth]
    st = np.where(np.isfinite(le), le, la)
    return float(min(np.min(st), 0.0)) if st.size else 0.0


def worker_null(mode, trait, depth, device, n_null):
    import yeast_k3 as yk
    cfg = QUICK if mode == "quick" else FULL
    Y = yeast()
    idx = marker_idx(cfg["step"])
    t = Y["traits"][trait]
    # one stream per trait (seed sequence keyed by the trait's position in the sorted list)
    ti = sorted(Y["published"]).index(trait)
    rng = np.random.default_rng([NULL_SEED, ti])
    stats_, nh, secs = [], [], []
    for _ in range(n_null):
        tp = yk.permute_within(t, Y["fam"], rng)
        keep, y, _ = h2h.binarise(tp)
        t0 = time.time()
        ds = dataset(Y["X"][keep][:, idx])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = hgsse.scan(ds, topo(ds.L), contrast=y, top_k=depth, device=device,
                           n_threads=THREADS)
        stats_.append(_screened_stat(r.hits, depth))
        nh.append(int(y.sum()))
        secs.append(time.time() - t0)
    np.savez(_unit_path(mode, f"{trait}_null_d{depth}.npz"), stat=np.array(stats_),
             n_high=np.array(nh), seconds=np.array(secs))
    log(f"{trait} null: {len(stats_)} null traits, min stat {min(stats_):.2f}, "
        f"{np.median(secs):.1f} s each")


def det_worker(path, strata):
    Y = yeast()
    keep, y, _ = h2h.binarise(Y["traits"]["CopperSulfate"])
    idx = h2h.thin(h2h.YEAST_SHAPE[1], 300 if strata else 2000)
    ds = dataset(Y["X"][keep][:, idx])
    kw = dict(strata=Y["plate"][keep], min_stratum_size=STRATA_MIN) if strata else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = hgsse.scan(ds, topo(ds.L), contrast=y, top_k=200, device="cpu",
                       fwer="permutation", n_perm=30, perm_seed=5, wy_depth=200, **kw)
    np.savez(path, minima=r.wy.min_log10_p, ranks=r.wy.minimiser_rank,
             wy=np.asarray(r.hits.log10_p_wy), rank=np.asarray(r.hits.rank),
             score=np.asarray(r.hits.score), n_threads=np.array([r.n_threads]))


# =======================================================================================
# driver helpers
# =======================================================================================
def gpu_rivals() -> list[str]:
    r = subprocess.run(["pgrep", "-af", GPU_RIVALS], capture_output=True, text=True)
    return [ln for ln in r.stdout.splitlines() if "pgrep" not in ln]


def gpu_unit(args_list):
    """Run one GPU unit of this script under flock, after the rivals have finished."""
    waited = 0
    while gpu_rivals():
        if waited % 600 == 0:
            log(f"GPU rivals running ({gpu_rivals()[0][:80]}); waiting")
        time.sleep(60)
        waited += 60
    cmd = ["flock", GPU_LOCK, sys.executable, os.path.abspath(__file__)] + args_list
    subprocess.run(cmd, check=True, cwd=REPO)


def load_unit(mode, tag):
    p = _unit_path(mode, tag + ".npz")
    j = _unit_path(mode, tag + ".json")
    if not os.path.exists(p):
        return None
    z = dict(np.load(p))
    if os.path.exists(j):
        z["meta"] = json.load(open(j))
    return z


def g4(log_):
    import tempfile
    res = {}
    with tempfile.TemporaryDirectory(dir="/tmp/claude-1000/s/340738835001/scratchpad") as td:
        for strata in (False, True):
            outs = {}
            for nt in (3, 6):
                p = os.path.join(td, f"det_{int(strata)}_{nt}.npz")
                env = dict(os.environ, OMP_NUM_THREADS=str(nt))
                subprocess.run([sys.executable, os.path.abspath(__file__), "--det-worker", p,
                                "1" if strata else "0"], check=True, env=env, cwd=REPO)
                outs[nt] = dict(np.load(p))
            a, b = outs[3], outs[6]
            same = all(np.array_equal(a[k], b[k], equal_nan=True)
                       for k in ("minima", "ranks", "wy", "rank", "score"))
            key = "plate_strata" if strata else "no_strata"
            res[key] = dict(n_threads=[int(a["n_threads"][0]), int(b["n_threads"][0])],
                            identical=bool(same), n_hits=int(len(a["rank"])))
            log_(f"G4 {key}: threads {res[key]['n_threads']} identical={same}")
    res["passed"] = all(v["identical"] for v in res.values() if isinstance(v, dict))
    return res


# =======================================================================================
# analysis
# =======================================================================================
def near_published(a, b, chrom, pos, pubs, window=MATCH_BP):
    """bool (n,): output pair near any published pair of ``pubs``."""
    m = np.zeros(len(a), bool)
    for mm in h2h.match_published(a, b, chrom, pos, pubs, window):
        m[mm] = True
    return m


def ld_clusters(a, b, X):
    """Greedy LD clustering (score order): a pair joins the first index pair whose ends
    correlate |r| >= LD_R with its ends (either orientation). Returns cluster id per pair."""
    n = len(a)
    cl = np.full(n, -1, np.int64)
    Xs = X.astype(np.float64)
    cache = {}

    def col(j):
        if j not in cache:
            v = Xs[:, j] - Xs[:, j].mean()
            s = np.sqrt((v * v).sum())
            cache[j] = v / s if s > 0 else v
        return cache[j]

    def r(i, j):
        return abs(float(col(i) @ col(j)))

    idx_a, idx_b = [], []
    for i in range(n):
        for c, (ia, ib) in enumerate(zip(idx_a, idx_b)):
            if (r(a[i], ia) >= LD_R and r(b[i], ib) >= LD_R) or \
               (r(a[i], ib) >= LD_R and r(b[i], ia) >= LD_R):
                cl[i] = c
                break
        else:
            cl[i] = len(idx_a)
            idx_a.append(a[i])
            idx_b.append(b[i])
    return cl


def analyse_run(z, Y, tr, X_dev):
    chrom, pos = Y["chrom"], Y["pos"]
    pubs = Y["published"][tr]
    others = [q for t2, qs in Y["published"].items() if t2 != tr for q in qs]
    a, b = z["a"], z["b"]
    sig_wy = np.nan_to_num(z["wy"], nan=0.0) <= LA + 1e-12
    sig_bf = z["lpb"] <= LA
    out = {}
    is_index, clump = h2h.clump_pairs(a, b, chrom, pos, CLUMP_BP)
    near = near_published(a, b, chrom, pos, pubs)
    near_other = near_published(a, b, chrom, pos, others)
    matches = h2h.match_published(a, b, chrom, pos, pubs, MATCH_BP)
    for name, sig in (("wy", sig_wy), ("bonf", sig_bf)):
        found = [bool(len(mm) and sig[mm].any()) for mm in matches]
        si = sig & is_index
        # a clump counts as near a published pair if any of its called pairs is near one
        sig_clumps = np.unique(clump[sig])
        clump_near = {c: bool(np.any(near[(clump == c) & sig])) for c in sig_clumps}
        d = dict(n_calls=int(sig.sum()), n_found=int(sum(found)),
                 found=[i for i, f in enumerate(found) if f],
                 n_extra_calls=int(np.sum(sig & ~near)),
                 n_extra_calls_near_other_trait=int(np.sum(sig & ~near & near_other)),
                 n_extra_calls_cross_chr=int(np.sum(sig & ~near & (chrom[a] != chrom[b]))),
                 n_clumps=int(len(sig_clumps)),
                 n_clumps_extra=int(sum(not v for v in clump_near.values())),
                 n_index_called=int(si.sum()),
                 last_listed_called=bool(sig[-1]) if len(sig) else False)
        if sig.any():
            sel = np.flatnonzero(sig)
            cl = ld_clusters(a[sel], b[sel], X_dev)
            ucl = np.unique(cl)
            d["n_ld_clusters"] = int(len(ucl))
            d["n_ld_clusters_extra"] = int(sum(not np.any(near[sel][cl == c]) for c in ucl))
        else:
            d["n_ld_clusters"] = d["n_ld_clusters_extra"] = 0
        out[name] = d
    # lead pairs of clumps for replication: index pairs in score order
    leads = []
    for i in np.flatnonzero(is_index):
        c = clump[i]
        leads.append(dict(i=int(i), a=int(a[i]), b=int(b[i]), clump=int(c),
                          called_wy=bool(np.any(sig_wy[clump == c])),
                          called_bonf=bool(np.any(sig_bf[clump == c])),
                          # called clump: any CALLED pair near a published pair; else any pair
                          near_pub=bool(np.any(near[clump == c] & sig_wy[clump == c])
                                        if np.any(sig_wy[clump == c])
                                        else np.any(near[clump == c])),
                          theta=float(z["theta"][i]), lpe=float(z["lpe"][i]),
                          lpwy=float(z["wy"][i]) if np.isfinite(z["wy"][i]) else None))
    out["leads"] = leads
    out["published_found_detail"] = [
        dict(q1=int(q["q1"]), q2=int(q["q2"]), lod=float(q["lod"]),
             cross_chr=bool(q["chr1"] != q["chr2"]),
             best_rank=(int(mm[0]) + 1) if len(mm) else None,
             best_log10_p_exact=float(np.min(z["lpe"][mm])) if len(mm) else None,
             best_log10_p_wy=(float(np.nanmin(z["wy"][mm])) if len(mm)
                              and np.any(np.isfinite(z["wy"][mm])) else None),
             wy=bool(len(mm) and sig_wy[mm].any()), bonf=bool(len(mm) and sig_bf[mm].any()))
        for q, mm in zip(pubs, matches)]
    return out


def pair_rep(G, rows, y, a, b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = hgsse.Dataset.from_numpy(np.ascontiguousarray(G[np.ix_(rows, [a, b])],
                                                           dtype=np.uint8),
                                      min_maf=0.0, compact=False)
        r = hgsse.scan(ds, hgsse.Topology.window(2, 1, max_rows=10), contrast=y, top_k=1,
                       device="cpu", n_threads=1)
    h = r.hits
    if len(h) == 0:
        return dict(g2=0.0, log10_p_exact=0.0, theta=float("nan"))
    return dict(g2=float(h.score[0]), log10_p_exact=float(h.log10_p_exact[0]),
                theta=float(h.theta_diff[0]))


def replication(per_trait, Y, log_):
    import yeast_k3 as yk
    frec, full = yk.load_full_panel(Y, Y["ids"], Y["fam"])
    out = dict(usable=bool(frec["usable"]), n_replication=int(frec["n_replication"]),
               checks={k: v for k, v in frec["checks"].items() if isinstance(v, bool)})
    if not frec["usable"]:
        return out
    rr = full["rep_rows"]
    G = full["G"]
    cands, base = [], []
    for tr, d in per_trait.items():
        leads = d["analysis"]["leads"]
        called = [c for c in leads if c["called_wy"]]
        cands += [dict(c, trait=tr) for c in called]
        base += [dict(c, trait=tr) for c in [c for c in leads if not c["called_wy"]][:N_BASELINE]]
    n = max(len(cands), 1)
    thr = math.log10(ALPHA / n)
    groups = {}
    for tr in per_trait:
        t = full["traits"][tr][rr]
        keep, y, _ = h2h.binarise(t)
        groups[tr] = (rr[keep], y)
    rows = []
    for kind, lst in (("candidate", cands), ("baseline", base)):
        for c in lst:
            rows_k, y = groups[c["trait"]]
            p = pair_rep(G, rows_k, y, c["a"], c["b"])
            same = bool(np.sign(p["theta"]) == np.sign(c["theta"]) and np.isfinite(p["theta"]))
            rows.append(dict(kind=kind, trait=c["trait"], a=c["a"], b=c["b"],
                             chr_a=int(Y["chrom"][c["a"]]), pos_a=int(Y["pos"][c["a"]]),
                             chr_b=int(Y["chrom"][c["b"]]), pos_b=int(Y["pos"][c["b"]]),
                             called_wy=c["called_wy"], called_bonf=c["called_bonf"],
                             near_pub=c["near_pub"], disc_log10_p_exact=c["lpe"],
                             disc_log10_p_wy=c["lpwy"], disc_theta=c["theta"],
                             rep_log10_p_exact=p["log10_p_exact"], rep_theta=p["theta"],
                             same_sign=same, replicated=bool(same and p["log10_p_exact"] <= thr),
                             nominal=bool(same and p["log10_p_exact"] <= LA)))

    def summ(sel):
        k = len(sel)
        return dict(n=k, n_replicated=int(sum(r["replicated"] for r in sel)),
                    n_nominal_same_sign=int(sum(r["nominal"] for r in sel)),
                    n_same_sign=int(sum(r["same_sign"] for r in sel)))

    C = [r for r in rows if r["kind"] == "candidate"]
    B = [r for r in rows if r["kind"] == "baseline"]
    out.update(n_candidates=len(C), log10_rep_threshold=thr,
               null_expect=dict(replicated=(ALPHA / n) / 2, nominal_same_sign=ALPHA / 2,
                                same_sign=0.5),
               all=summ(C), bonf_called=summ([r for r in C if r["called_bonf"]]),
               wy_only=summ([r for r in C if not r["called_bonf"]]),
               published=summ([r for r in C if r["near_pub"]]),
               unpublished=summ([r for r in C if not r["near_pub"]]),
               baseline=summ(B), rows=rows)
    # positive control
    q = max(Y["published"]["Ethanol"], key=lambda q: q["lod"])
    keep, y, _ = h2h.binarise(full["traits"]["Ethanol"][rr])
    out["positive_control"] = dict(q1=q["q1"], q2=q["q2"], lod=q["lod"],
                                   **pair_rep(G, rr[keep], y, q["q1"], q["q2"]))
    log_(f"G3 replication: {out['all']} baseline {out['baseline']}")
    return out


def upper95(n, p=ALPHA):
    return float(stats.binom.ppf(0.95, n, p)) / n


def cp(x, n):
    lo = stats.beta.ppf(0.025, x, n - x + 1) if x > 0 else 0.0
    hi = stats.beta.ppf(0.975, x + 1, n - x) if x < n else 1.0
    return [float(lo), float(hi)]


# =======================================================================================
# main
# =======================================================================================
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--assemble-only", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--worker", choices=["trait", "null"])
    p.add_argument("--trait")
    p.add_argument("--depth", type=int)
    p.add_argument("--strata", action="store_true")
    p.add_argument("--plateadj", action="store_true")
    p.add_argument("--n-null", type=int)
    p.add_argument("--det-worker", nargs=2)
    a = p.parse_args(argv)
    mode = "quick" if a.quick else "full"
    if a.det_worker:
        det_worker(a.det_worker[0], a.det_worker[1] == "1")
        return
    if a.worker == "trait":
        worker_trait(mode, a.trait, a.depth, a.strata, a.device, a.plateadj)
        return
    if a.worker == "null":
        worker_null(mode, a.trait, a.depth, a.device, a.n_null)
        return

    cfg = QUICK if a.quick else FULL
    os.makedirs(RESULTS, exist_ok=True)
    stem = os.path.join(RESULTS, "yeast_wy" + (".quick" if a.quick else ""))
    Y = yeast()
    traits = cfg["traits"] or sorted(Y["published"])
    depth = cfg["depth"]
    t_start = time.time()
    exch = exchangeability(Y)
    log(f"exchangeability: flagged {exch['flagged']}")

    def ensure(tag, args_list):
        if load_unit(mode, tag) is None:
            if a.assemble_only:
                return
            gpu_unit(args_list + (["--quick"] if a.quick else []) + ["--device", a.device])

    # 1. primary runs, 2. null sets, 3. plate-adjusted runs, 4. depth re-runs
    for tr in traits:
        ensure(f"{tr}_d{depth}", ["--worker", "trait", "--trait", tr, "--depth", str(depth)])
    for tr in traits:
        nn = cfg["n_null_flagged"] if tr in exch["flagged"] else cfg["n_null"]
        ensure(f"{tr}_null_d{depth}", ["--worker", "null", "--trait", tr, "--depth", str(depth),
                                       "--n-null", str(nn)])
    for tr in traits:
        if tr in exch["flagged"]:
            ensure(f"{tr}_d{depth}_plateadj", ["--worker", "trait", "--trait", tr, "--depth",
                                               str(depth), "--plateadj"])
    reruns = []
    for tr in traits:
        z = load_unit(mode, f"{tr}_d{depth}")
        if z is not None and z["meta"]["boundary"]["flagged"]:
            reruns.append(tr)
            ensure(f"{tr}_d{RERUN_DEPTH}", ["--worker", "trait", "--trait", tr, "--depth",
                                            str(RERUN_DEPTH)])

    # ---------------------------------------------------------------- assemble
    idx_all = marker_idx(cfg["step"])
    out = dict(mode=mode, commit=h2h._git_commit(), hgsse_version=hgsse.__version__,
               config=dict(cfg, alpha=ALPHA, perm_seed=PERM_SEED, null_seed=NULL_SEED,
                           match_bp=MATCH_BP, clump_bp=CLUMP_BP, ld_r=LD_R,
                           strata_min=STRATA_MIN, rerun_depth=RERUN_DEPTH,
                           markers=int(len(idx_all))),
               exchangeability=exch, traits={})
    per_trait = {}
    for tr in traits:
        z = load_unit(mode, f"{tr}_d{depth}")
        if z is None:
            log(f"missing primary run for {tr}")
            continue
        keep, _, _ = h2h.binarise(Y["traits"][tr])
        X_dev = Y["X"][keep]
        an = analyse_run(z, Y, tr, X_dev)
        m = z["meta"]
        rec = dict(meta=m, n_published=len(Y["published"][tr]), analysis=an)
        # check: the WY observed statistic equals the screened exact statistic of the hits
        st_h = np.where(np.isfinite(z["lpe"]), z["lpe"], z["lpa"])[:depth]
        rec["stat_check"] = bool(np.allclose(np.nanmin(z["stat"]), np.min(st_h)))
        nz = load_unit(mode, f"{tr}_null_d{depth}")
        if nz is not None:
            ms = np.sort(z["minima"])
            cnt = np.searchsorted(ms, nz["stat"], side="right")
            adj_all = (1 + cnt) / (len(ms) + 1)
            adj = adj_all[:cfg["n_null"]]
            rec["null"] = dict(n=int(len(adj)), n_reject=int(np.sum(adj <= ALPHA + 1e-12)),
                               min_adj_p=float(adj.min()),
                               n_high_equal=bool(np.all(nz["n_high"] == m["n_high"])))
            if len(adj_all) > len(adj):
                rec["null_flagged"] = dict(n=int(len(adj_all)),
                                           n_reject=int(np.sum(adj_all <= ALPHA + 1e-12)))
        zs = load_unit(mode, f"{tr}_d{depth}_plateadj")
        if zs is not None:
            rec["plate"] = dict(meta=zs["meta"],
                                analysis={k: v for k, v in analyse_run(zs, Y, tr, X_dev).items()
                                          if k != "leads"})
        zr = load_unit(mode, f"{tr}_d{RERUN_DEPTH}")
        if zr is not None:
            rec["rerun"] = dict(meta=zr["meta"],
                                analysis={k: v for k, v in analyse_run(zr, Y, tr, X_dev).items()
                                          if k != "leads"})
        per_trait[tr] = rec
        log(f"{tr}: fold {m['fold']:.1f}, WY calls {an['wy']['n_calls']} found "
            f"{an['wy']['n_found']}/{rec['n_published']}, Bonf calls {an['bonf']['n_calls']} "
            f"found {an['bonf']['n_found']}")
    out["traits"] = per_trait

    # G1
    nn = [d["null"] for d in per_trait.values() if "null" in d]
    N = sum(d["n"] for d in nn)
    R = sum(d["n_reject"] for d in nn)
    out["G1"] = dict(n_null_traits=N, n_reject=R, rate=R / N if N else None,
                     ci95=cp(R, N) if N else None, limit=upper95(N) if N else None,
                     per_trait={t: d["null"]["n_reject"] for t, d in per_trait.items()
                                if "null" in d},
                     n_traits_with_reject=sum(1 for d in nn if d["n_reject"]),
                     passed=bool(N and R / N <= upper95(N)))
    nb = {t: d["null_flagged"] for t, d in per_trait.items() if "null_flagged" in d}
    Nb = sum(d["n"] for d in nb.values())
    Rb = sum(d["n_reject"] for d in nb.values())
    out["G1b"] = dict(n_null_traits=Nb, n_reject=Rb, per_trait=nb,
                      rate=Rb / Nb if Nb else None, ci95=cp(Rb, Nb) if Nb else None,
                      limit=upper95(Nb) if Nb else None,
                      passed=bool(Rb / Nb <= upper95(Nb)) if Nb else None)
    # G2
    cu = per_trait.get("CopperSulfate")
    g2 = dict(reference=M19_COPPER)
    if cu is not None and not a.quick:
        f, (lo, hi) = cu["meta"]["fold"], cu["meta"]["fold_ci"]
        g2.update(fold=f, fold_ci=[lo, hi], L=cu["meta"]["L_valid"],
                  passed=bool(M19_COPPER[1] <= f <= M19_COPPER[2] or lo <= M19_COPPER[0] <= hi))
    elif cu is not None:
        g2.update(fold=cu["meta"]["fold"], fold_ci=cu["meta"]["fold_ci"],
                  L=cu["meta"]["L_valid"], passed=None, note="quick mode: thinned markers; "
                  "not comparable")
    out["G2"] = g2
    # G3
    out["G3"] = replication(per_trait, Y, log)
    # G4
    out["G4"] = g4(log)
    # G5
    g5 = dict(per_trait={t: dict(max_rank=d["meta"]["boundary"]["max_rank"],
                                 flagged=d["meta"]["boundary"]["flagged"],
                                 n_near_low=d["meta"]["boundary"]["n_near_low"],
                                 rerun_max_rank=(d["rerun"]["meta"]["boundary"]["max_rank"]
                                                 if "rerun" in d else None),
                                 rerun_flagged=(d["rerun"]["meta"]["boundary"]["flagged"]
                                                if "rerun" in d else None))
                         for t, d in per_trait.items()},
              reruns=reruns)
    g5["passed"] = all((not v["flagged"]) or (v["rerun_flagged"] is False)
                       for v in g5["per_trait"].values())
    out["G5"] = g5
    # totals
    tot = dict(n_published=sum(d["n_published"] for d in per_trait.values()))
    for k in ("wy", "bonf"):
        for f in ("n_found", "n_calls", "n_extra_calls", "n_clumps", "n_clumps_extra",
                  "n_ld_clusters", "n_ld_clusters_extra"):
            tot[f"{k}_{f}"] = sum(d["analysis"][k][f] for d in per_trait.values())
    tot["n_traits_truncated"] = sum(d["analysis"]["wy"]["last_listed_called"]
                                    for d in per_trait.values())
    out["totals"] = tot
    out["seconds_total_assemble"] = time.time() - t_start
    # drop leads from json (kept in replication rows)
    for d in per_trait.values():
        d["analysis"] = {k: v for k, v in d["analysis"].items() if k != "leads"}
    with open(stem + ".json", "w") as f:
        json.dump(out, f, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    write_md(out, stem + ".md")
    log(f"wrote {stem}.json / .md")


# =======================================================================================
# report
# =======================================================================================
CHR = "I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI".split()


def write_md(o, path):
    cfg = o["config"]
    L = [f"# M21: yeast BYxRM all-pairs (k = 2) contrast scans with the WY permutation "
         f"threshold ({o['mode']})", "",
         f"Generated by `validation/yeast_wy.py`; commit {o['commit']}, hgsse "
         f"{o['hgsse_version']}. Protocol: the script docstring. {cfg['markers']:,} markers, "
         f"n_perm = {cfg['n_perm']}, wy_depth = top_k = {cfg['depth']}, perm_seed = "
         f"{cfg['perm_seed']}, alpha = {cfg['alpha']}. Timings are from a shared, loaded "
         "machine (other agents running).", "",
         "Binarisation: high = trait value above the median of the non-missing segregants "
         "(ties low), missing dropped (M14 rule). Matching: a published pair is found when a "
         "called pair has its two ends within +-50 kb of the two published markers (either "
         "orientation; head_to_head.py rule). Extra calls: called pairs near no published "
         "pair of the same trait. Clumps: greedy 50-kb clumps (M14); LD clusters: greedy, "
         "|r| >= 0.5 at both ends. k = 2 hits are on binary genotypes, so the one-hot "
         "channel-merge artefact does not apply.", ""]
    t = o["totals"]
    L += ["## Summary", "",
          f"Published pairs found: **WY {t['wy_n_found']} / {t['n_published']}**, exact "
          f"Bonferroni {t['bonf_n_found']} / {t['n_published']}. Calls (pairs): WY "
          f"{t['wy_n_calls']:,}, Bonferroni {t['bonf_n_calls']:,}; extra calls (near no "
          f"published pair of the trait): WY {t['wy_n_extra_calls']:,}, Bonferroni "
          f"{t['bonf_n_extra_calls']:,}. Called 50-kb clumps: WY {t['wy_n_clumps']} "
          f"({t['wy_n_clumps_extra']} with no published pair), Bonferroni {t['bonf_n_clumps']} "
          f"({t['bonf_n_clumps_extra']}). LD clusters: WY {t['wy_n_ld_clusters']} "
          f"({t['wy_n_ld_clusters_extra']} extra), Bonferroni {t['bonf_n_ld_clusters']} "
          f"({t['bonf_n_ld_clusters_extra']}). Traits whose hit #{cfg['depth']} is itself a "
          f"WY call (counts are lower bounds): {t['n_traits_truncated']}.", ""]
    L += ["## Per trait", "",
          "| trait | M (high) | published | WY/Bonf fold [95 % MC] | z Bonf / z WY | calls Bonf / WY "
          "| found Bonf / WY | extra calls Bonf / WY | clumps Bonf / WY (extra) | LD clusters "
          "Bonf / WY (extra) | max minimiser rank | null rejects | s / perm |",
          "|---|---|---:|---|---|---|---|---|---|---|---:|---|---:|"]
    for tr, d in o["traits"].items():
        m, an = d["meta"], d["analysis"]
        zb = -stats.norm.ppf(ALPHA / m["n_tests_bonf"] / 2)
        zw = -stats.norm.ppf(10 ** m["log10_threshold"] / 2)
        nl = d.get("null", {})
        L.append(f"| {tr} | {m['n_samples']} ({m['n_high']}) | {d['n_published']} | "
                 f"{m['fold']:.1f} [{m['fold_ci'][0]:.1f}, {m['fold_ci'][1]:.1f}] | "
                 f"{zb:.2f} / {zw:.2f} | {an['bonf']['n_calls']} / {an['wy']['n_calls']} | "
                 f"{an['bonf']['n_found']} / {an['wy']['n_found']} | "
                 f"{an['bonf']['n_extra_calls']} / {an['wy']['n_extra_calls']} | "
                 f"{an['bonf']['n_clumps']} / {an['wy']['n_clumps']} "
                 f"({an['bonf']['n_clumps_extra']} / {an['wy']['n_clumps_extra']}) | "
                 f"{an['bonf']['n_ld_clusters']} / {an['wy']['n_ld_clusters']} "
                 f"({an['bonf']['n_ld_clusters_extra']} / {an['wy']['n_ld_clusters_extra']}) | "
                 f"{m['boundary']['max_rank']} | {nl.get('n_reject', '-')} / {nl.get('n', '-')} | "
                 f"{m['seconds_per_perm_median']:.3f} |")
    L += ["", "Published pairs found (trait: published-list index, LOD, WY / Bonferroni):", ""]
    for tr, d in o["traits"].items():
        f = [(i, q) for i, q in enumerate(d["analysis"]["published_found_detail"])
             if q["wy"] or q["bonf"]]
        if f:
            L.append(f"- {tr}: " + "; ".join(
                f"#{i} (LOD {q['lod']:.1f}, {'cross' if q['cross_chr'] else 'same'}-chr, "
                f"best log10 p {q['best_log10_p_exact']:.2f}, WY {'yes' if q['wy'] else 'no'} / "
                f"Bonf {'yes' if q['bonf'] else 'no'})" for i, q in f))
    L += [""]
    # exchangeability
    e = o["exchangeability"]
    L += ["## Exchangeability", "",
          f"{e['n_plates']} plates (segregant ID prefix; sizes {min(e['plate_sizes'])}-"
          f"{max(e['plate_sizes'])}), {e['n_tetrads']} tetrads, tetrads spanning plates: "
          f"{e['tetrads_spanning_plates']}. Flag rule: {e['flag_rule']}. Flagged: "
          f"{', '.join(e['flagged']) or 'none'}.", "",
          "| trait | plate ANOVA F (p) | binarised plate chi-square p | tetrad ICC | flagged |",
          "|---|---|---:|---:|---|"]
    for tr, d in e["per_trait"].items():
        L.append(f"| {tr} | {d['plate_anova_F']:.2f} ({d['plate_anova_p']:.2g}) | "
                 f"{d['plate_chi2_binarised_p']:.2g} | {d['tetrad_icc']:.3f} | "
                 f"{'yes' if d['flagged'] else ''} |")
    L += ["", "With 2:2 segregation an additive genetic trait has a negative sib correlation "
          "(about -h^2/3); every ICC is negative, so there is no sign of tetrad-level batch "
          "effects. Plate F < 1 for most traits is what whole tetrads with negative sib "
          "correlation per plate produce.", ""]
    sr = [(tr, d) for tr, d in o["traits"].items() if "plate" in d]
    if sr:
        L += ["`strata=plate` was not feasible (stratified contrast ~33 us per pair on the CPU, "
              "~55 us on the GPU with 50 plates: ~4 h per full scan). Flagged traits were "
              "instead re-run on the plate-adjusted trait (trait minus plate mean, then the "
              "median split; unstratified WY):", "",
              "| trait | run | fold [95 % MC] | calls Bonf / WY | found Bonf / WY | extra calls "
              "WY | clumps WY (extra) |", "|---|---|---|---|---|---|---|"]
        for tr, d in sr:
            for lab, m, an in (("unstratified", d["meta"], d["analysis"]),
                               ("plate-adjusted", d["plate"]["meta"], d["plate"]["analysis"])):
                L.append(f"| {tr} | {lab} | {m['fold']:.1f} [{m['fold_ci'][0]:.1f}, "
                         f"{m['fold_ci'][1]:.1f}] | {an['bonf']['n_calls']} / "
                         f"{an['wy']['n_calls']} | {an['bonf']['n_found']} / "
                         f"{an['wy']['n_found']} | {an['wy']['n_extra_calls']} | "
                         f"{an['wy']['n_clumps']} ({an['wy']['n_clumps_extra']}) |")
        L += [""]
    # gates
    g1, g2, g3, g4, g5 = o["G1"], o["G2"], o["G3"], o["G4"], o["G5"]
    pf = {True: "PASS", False: "FAIL", None: "not evaluated"}
    L += ["## Gates", "",
          f"**G1 calibration (within-tetrad permuted null traits vs the real trait's WY "
          f"threshold): {pf[g1['passed']]}.** {g1['n_reject']} of {g1['n_null_traits']} null "
          f"traits rejected (rate {g1['rate']:.3f}, 95 % CP "
          f"[{g1['ci95'][0]:.3f}, {g1['ci95'][1]:.3f}]; limit {g1['limit']:.3f}); traits with "
          f"a rejection: {g1['n_traits_with_reject']}.", ""]
    g1b = o.get("G1b", {})
    if g1b.get("n_null_traits"):
        L += [f"**G1b plate-flagged traits ({', '.join(g1b['per_trait'])}; within-tetrad "
              f"nulls keep each plate's high / low composition): {pf[g1b['passed']]}.** "
              f"{g1b['n_reject']} of {g1b['n_null_traits']} rejected (rate {g1b['rate']:.3f}, "
              f"95 % CP [{g1b['ci95'][0]:.3f}, {g1b['ci95'][1]:.3f}]; limit "
              f"{g1b['limit']:.3f}); per trait: " + ", ".join(
                  f"{t} {d['n_reject']}/{d['n']}" for t, d in g1b["per_trait"].items()) + ".",
              ""]
    if g2.get("passed") is not None:
        L.append(f"**G2 CopperSulfate fold at {g2['L']:,} markers: {pf[g2['passed']]}.** "
                 f"{g2['fold']:.1f} [{g2['fold_ci'][0]:.1f}, {g2['fold_ci'][1]:.1f}] vs M19 "
                 f"{g2['reference'][0]} [{g2['reference'][1]}, {g2['reference'][2]}].")
    else:
        L.append(f"**G2: not evaluated ({g2.get('note', 'no CopperSulfate run')}).** "
                 f"Fold here {g2.get('fold', float('nan')):.1f}.")
    L += [""]
    if g3.get("usable"):
        def fr(s):
            return (f"{s['n_replicated']} / {s['n']} replicated, {s['n_nominal_same_sign']} "
                    f"nominal same-sign, {s['n_same_sign']} same sign")
        pc = g3["positive_control"]
        L += [f"**G3 replication in the held-out {g3['n_replication']:,} segregants "
              f"(reported, not gated).** Candidates = lead pairs of WY-called clumps: "
              f"{g3['n_candidates']}; replication threshold log10 p <= "
              f"{g3['log10_rep_threshold']:.2f} with the same sign. Null expectation per "
              f"candidate: replicated {g3['null_expect']['replicated']:.2g}, nominal same-sign "
              f"{g3['null_expect']['nominal_same_sign']}, same sign 0.5.", "",
              f"- all candidates: {fr(g3['all'])}",
              f"- Bonferroni-called: {fr(g3['bonf_called'])}",
              f"- WY-only: {fr(g3['wy_only'])}",
              f"- near a published pair: {fr(g3['published'])}",
              f"- not near a published pair: {fr(g3['unpublished'])}",
              f"- baseline (best {N_BASELINE} non-called clumps per trait): {fr(g3['baseline'])}",
              f"- positive control (published Ethanol pair, LOD {pc['lod']:.1f}): log10 p "
              f"{pc['log10_p_exact']:.2f}", "",
              "| trait | pair | Bonf | near published | disc log10 p | disc log10 p_wy | rep "
              "log10 p | same sign | replicated |", "|---|---|---|---|---:|---:|---:|---|---|"]
        for r in g3["rows"]:
            if r["kind"] != "candidate":
                continue
            L.append(f"| {r['trait']} | chr{CHR[r['chr_a'] - 1]}:{r['pos_a']} x "
                     f"chr{CHR[r['chr_b'] - 1]}:{r['pos_b']} | {'yes' if r['called_bonf'] else ''}"
                     f" | {'yes' if r['near_pub'] else ''} | {r['disc_log10_p_exact']:.2f} | "
                     f"{(r['disc_log10_p_wy'] if r['disc_log10_p_wy'] is not None else float('nan')):.2f}"
                     f" | {r['rep_log10_p_exact']:.2f} | {'yes' if r['same_sign'] else 'no'} | "
                     f"{'yes' if r['replicated'] else 'no'} |")
    else:
        L.append("**G3: replication half not usable.**")
    L += ["", f"**G4 determinism (OMP 3 vs 6, CPU): {pf[g4['passed']]}.** "
          + "; ".join(f"{k}: identical = {v['identical']} ({v['n_hits']} hits)"
                      for k, v in g4.items() if isinstance(v, dict)), "",
          f"**G5 depth diagnostic: {pf[g5['passed']]}.** Max minimiser rank per trait: "
          + ", ".join(f"{t} {v['max_rank']}" + (" (flagged)" if v["flagged"] else "")
                      for t, v in g5["per_trait"].items())
          + (f". Re-runs at wy_depth = {cfg['rerun_depth']}: " + ", ".join(
              f"{t} max rank {g5['per_trait'][t]['rerun_max_rank']}, flagged "
              f"{g5['per_trait'][t]['rerun_flagged']}" for t in g5["reruns"])
             if g5["reruns"] else ". No run was flagged."), ""]
    rr = [(tr, d) for tr, d in o["traits"].items() if "rerun" in d]
    for tr, d in rr:
        an = d["rerun"]["analysis"]
        L.append(f"- {tr} at wy_depth {cfg['rerun_depth']}: fold {d['rerun']['meta']['fold']:.1f}, "
                 f"calls Bonf / WY {an['bonf']['n_calls']} / {an['wy']['n_calls']}, found "
                 f"{an['bonf']['n_found']} / {an['wy']['n_found']}")
    chk = [tr for tr, d in o["traits"].items() if not d.get("stat_check", True)]
    L += ["", f"Statistic check (WY observed statistic = screened exact statistic of the "
          f"listed hits): {'all traits' if not chk else 'FAILED for ' + ', '.join(chk)}.", ""]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
