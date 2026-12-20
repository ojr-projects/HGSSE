"""M19 gates: the Westfall-Young permutation threshold of contrast scans
(``scan(..., contrast=labels, fwer="permutation")``, docs/STATISTICS.md "Permutation
threshold").

Run from the repository root (the virtualenv is the main checkout's .venv):

    .venv/bin/python validation/wy_contrast.py            # full  -> results/wy_contrast.{json,md}
    .venv/bin/python validation/wy_contrast.py --quick    # minutes -> results/wy_contrast.quick.*
    .venv/bin/python validation/wy_contrast.py --only g1,g4 --procs 6
    .venv/bin/python validation/wy_contrast.py --only g5 --base /path/to/main/python

Sections (``--only`` merges into an existing result file, so sections can be run apart):
  g1  FWER on synthetic nulls at alpha = 0.05: k = 2 and 3; independent and strongly linked
      sites (lag-1 r = 0.8); no strata (random balanced labels), two populations as strata
      with labels independent of them, and labels confounded with the strata (75 / 25);
      permutation within strata whenever strata= is given. One WY threshold per dataset from
      its own permutations; a dataset rejects if any observed hit has p_wy <= alpha. Gate:
      the rejection rate is within the one-sided binomial 95 % limit of a 5 % rate. Also a
      three-group null cell (reported, not gated) and the exact-Bonferroni FWER for reference.
  g2  power: a contrast interaction planted in group 1 only (k = 2 and 3, independent and
      linked); detection = the planted tuple's hit has p_wy <= alpha (WY) or
      log10_p_exact_testable_bonf <= log10 alpha (Bonferroni). Gate: WY >= Bonferroni in
      every cell, strictly higher in the linked cells; the median threshold ratio
      t_WY / (alpha / n_testable) is reported.
  g3  yeast BYxRM (the investigation's loader: binarised trait, evenly thinned markers,
      MAF >= 0.05, every pair): k = 2 at 5,000 markers, CopperSulfate / Lactate / Diamide;
      the threshold ratio against the investigation's ~18-21x.
  g4  determinism: identical minima and adjusted p at OMP_NUM_THREADS = 3 and 6 (subprocesses,
      n_threads unset), and CPU vs GPU when the GPU is free.
  g5  default path unchanged: representative scans without fwer= compared column by column
      with a base build (``--base``: the python/ directory of main with the same _core) and,
      within this build, with the same scans run with fwer="permutation".

Threads: --threads per scan (default 1 for the many small g1 / g2 scans, run in --procs
worker processes; 6 for g3). Data: synthetic, plus the yeast cross for g3 (read-only).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results")
ALPHA = 0.05
LA = math.log10(ALPHA)

# yeast (the investigation's loader, validation/head_to_head.py; read-only inputs)
YEAST_DIR = "/home/oliver/code/Multicollis-maximalis/scratch/09_scalefree_me/dev"
YEAST_GENO = os.path.join(YEAST_DIR, "dev_geno.bin")
YEAST_PHENO = os.path.join(YEAST_DIR, "dev_pheno.tsv")
YEAST_SHAPE = (2110, 28220)
YEAST_MIN_MAF = 0.05
#: investigation table C.1 (exact p, J = 1000, top-30): fold [95 % MC]
YEAST_REPORT = {"CopperSulfate": (17.6, 16.5, 27.8), "Lactate": (21.1, 19.4, 33.8),
                "Diamide": (20.0, 12.7, 31.4)}


def _setup_path(python_dir):
    sys.path.insert(0, python_dir)


def gpu_busy() -> bool:
    r = subprocess.run(["pgrep", "-af", "yeast_k3.py|binding_k34"], capture_output=True,
                       text=True)
    return any("pgrep" not in ln for ln in r.stdout.splitlines())


def cp(x, n):
    lo = stats.beta.ppf(0.025, x, n - x + 1) if x > 0 else 0.0
    hi = stats.beta.ppf(0.975, x + 1, n - x) if x < n else 1.0
    return float(lo), float(hi)


def upper95(n, p=ALPHA, level=0.95):
    """One-sided binomial limit (default 95 %) of the rejection rate for a true rate p."""
    return float(stats.binom.ppf(level, n, p)) / n


# =======================================================================================
# Synthetic designs
# =======================================================================================
def chain(M, f, rho, rng):
    from hgsse.synth import _chain
    X, _ = _chain(M, np.asarray(f, float), np.asarray(rho, float), rng)
    return X


def make_ds(X):
    import hgsse
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return hgsse.Dataset.from_numpy(np.asarray(X, np.uint8), min_maf=0.05, compact=False)


def design(cell: dict, rng):
    """(X, labels, strata or None, planted loci or None) for one dataset of ``cell``."""
    M, L, k, rho = cell["M"], cell["L"], cell["k"], cell["rho"]
    mode = cell.get("strata", "none")
    G = cell.get("groups", 2)
    rr = np.full(L - 1, rho)
    if mode == "none":
        X = chain(M, rng.uniform(0.15, 0.5, L), rr, rng)
        y = rng.permutation(np.arange(M) % G)
        pop = None
    elif mode == "partial":
        # partial null (investigation C-part): the groups are not exchangeable, but no tested
        # term differs. k = 2: independent sites, different allele frequencies per group;
        # k = 3: each group its own Markov chain (different frequencies and LD; a chain has
        # no 3-way term)
        f0 = rng.uniform(0.15, 0.5, L)
        y = np.repeat([0, 1], M // 2)
        if k == 2:
            lg = np.log(f0 / (1 - f0))
            X = np.vstack([(rng.random((M // 2, L)) < 1 / (1 + np.exp(-(lg + rng.normal(
                0, 0.7, L))))).astype(np.uint8) for _ in range(2)])
        else:
            f1 = np.clip(f0 + rng.normal(0, 0.12, L), 0.1, 0.6)
            X = np.vstack([chain(M // 2, f0, np.full(L - 1, 0.85), rng),
                           chain(M // 2, f1, rng.uniform(0.2, 0.6, L - 1), rng)])
        pop = None
    else:
        pop = np.repeat([0, 1], M // 2)
        f = rng.uniform(0.15, 0.5, L)
        lg = np.log(f / (1 - f))
        X = np.empty((M, L), np.uint8)
        for p in (0, 1):
            fp = 1 / (1 + np.exp(-(lg + rng.normal(0, 0.8, L))))
            X[pop == p] = chain(M // 2, np.clip(fp, 0.05, 0.95), rr, rng)
        if mode == "confounded":
            y = (rng.random(M) < np.where(pop == 0, 0.75, 0.25)).astype(np.int64)
        else:
            y = rng.permutation(np.arange(M) % 2)
    loci = None
    if cell.get("lam"):
        from hgsse.synth import plant_loglinear
        loci = list(cell["loci"])
        g1 = np.flatnonzero(y == 1)
        Xg, _ = plant_loglinear(X[g1].copy(), loci, float(cell["lam"]), rng)
        X[g1] = Xg
    return X, y, pop, loci


def one_dataset(args):
    """One dataset: observed scan + WY; returns a small record."""
    import hgsse
    from hgsse.permutation import WYDepthWarning
    cell, seed, J, depth, threads = args
    rng = np.random.default_rng(seed)
    X, y, pop, loci = design(cell, rng)
    ds = make_ds(X)
    topo = hgsse.Topology.window(cell["k"], cell["L"] - 1)
    kw = dict(contrast=y, top_k=max(depth, 50), device="cpu", n_threads=threads,
              fwer="permutation", n_perm=J, perm_seed=seed, wy_depth=depth)
    if pop is not None:
        kw["strata"] = pop
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always", WYDepthWarning)
        r = hgsse.scan(ds, topo, **kw)
    flagged = any(issubclass(w.category, WYDepthWarning) for w in wl)
    h = r.hits
    lw = np.asarray(h.log10_p_wy, float)
    lb = np.asarray(h.log10_p_exact_testable_bonf, float)
    rec = dict(seed=int(seed), n_testable=int(r.n_testable), n_eval=int(r.n_evaluated),
               rej_wy=bool(np.nanmin(lw) <= LA + 1e-12) if lw.size else False,
               rej_bonf=bool(np.nanmin(lb) <= LA) if lb.size else False,
               fold=float(r.wy.fold_vs_bonferroni(ALPHA)),
               max_rank=int(r.wy.boundary["max_rank"]), flagged=bool(flagged),
               secs=float(r.wy.seconds))
    if loci is not None:
        want = sorted(loci)
        row = [i for i in range(len(h)) if sorted(int(v) for v in h.loci[i]) == want]
        i = row[0] if row else None
        rec.update(found=i is not None, rank=-1 if i is None else int(i),
                   det_wy=bool(i is not None and np.isfinite(lw[i]) and lw[i] <= LA + 1e-12),
                   det_bonf=bool(i is not None and lb[i] <= LA))
    return rec


def run_cells(cells, n_rep, J, depth, procs, threads, log, base_seed):
    from multiprocessing import get_context
    jobs, owners = [], []
    for ci, c in enumerate(cells):
        for r in range(n_rep):
            jobs.append((c, base_seed + 100_003 * ci + r, J, depth, threads))
            owners.append(ci)
    out = [[] for _ in cells]
    t0 = time.time()
    with get_context("spawn").Pool(procs, initializer=_setup_path,
                                   initargs=(os.path.join(REPO, "python"),)) as pool:
        for i, rec in enumerate(pool.imap(one_dataset, jobs, chunksize=4)):
            out[owners[i]].append(rec)
            if (i + 1) % max(1, len(jobs) // 20) == 0:
                log(f"  {i + 1}/{len(jobs)} datasets, {time.time() - t0:.0f} s")
    return out, time.time() - t0


def g1_cells(quick):
    cells = []
    for k in (2, 3):
        L = 24 if k == 2 else 14
        for linked in (False, True):
            for mode in ("none", "strata", "confounded"):
                cells.append(dict(name=f"k{k}-{'linked' if linked else 'indep'}-{mode}", k=k,
                                  L=L, M=600, rho=0.8 if linked else 0.0, strata=mode,
                                  gated=True))
    cells.append(dict(name="k2-linked-none-3groups", k=2, L=24, M=600, rho=0.8,
                      strata="none", groups=3, gated=False))
    cells.append(dict(name="k2-partial-freq", k=2, L=24, M=600, rho=0.0, strata="partial",
                      gated=False))
    cells.append(dict(name="k3-partial-chains", k=3, L=14, M=600, rho=0.85,
                      strata="partial", gated=False))
    return cells


def g1(quick, log, procs, threads):
    n_rep = 60 if quick else 1000
    J = 99 if quick else 499
    depth = 30
    cells = g1_cells(quick)
    recs, secs = run_cells(cells, n_rep, J, depth, procs, threads, log, 1_000)
    rows = []
    for c, rs in zip(cells, recs):
        n = len(rs)
        x = sum(r["rej_wy"] for r in rs)
        xb = sum(r["rej_bonf"] for r in rs)
        # quick mode is a smoke test (60 datasets per cell, 15 cells): 99.9 % limit
        lim = upper95(n, level=0.999 if quick else 0.95)
        rows.append(dict(cell=c["name"], k=c["k"], linked=c["rho"] > 0, strata=c["strata"],
                         groups=c.get("groups", 2), n=n, J=J, depth=depth,
                         n_tests=int(np.median([r["n_testable"] for r in rs])),
                         fwer_wy=x / n, fwer_wy_ci=cp(x, n), fwer_bonf_exact=xb / n,
                         upper95=lim, gated=c["gated"], passed=bool(x / n <= lim),
                         median_fold=float(np.median([r["fold"] for r in rs])),
                         max_minimiser_rank=int(max(r["max_rank"] for r in rs)),
                         n_flagged=int(sum(r["flagged"] for r in rs))))
        log(f"g1 {c['name']}: FWER_WY={x / n:.3f} [{rows[-1]['fwer_wy_ci'][0]:.3f}, "
            f"{rows[-1]['fwer_wy_ci'][1]:.3f}] (limit {lim:.3f}) Bonf={xb / n:.3f} "
            f"fold={rows[-1]['median_fold']:.2f} maxrank={rows[-1]['max_minimiser_rank']}")
    return dict(rows=rows, seconds=secs, limit_level=0.999 if quick else 0.95,
                passed=all(r["passed"] for r in rows if r["gated"]))


def g2_cells(quick):
    cells = []
    for k, L, loci in ((2, 60, (20, 41)), (3, 24, (5, 12, 19))):
        for linked in (False, True):
            lam = {(2, False): 0.32, (2, True): 0.32, (3, False): 0.32, (3, True): 0.32}[(k, linked)]
            cells.append(dict(name=f"k{k}-{'linked' if linked else 'indep'}", k=k, L=L,
                              M=1000, rho=0.9 if linked else 0.0, strata="none", lam=lam,
                              loci=loci))
    return cells


def g2(quick, log, procs, threads, lam_scale=1.0):
    n_rep = 40 if quick else 500
    J = 99 if quick else 499
    depth = 30
    cells = g2_cells(quick)
    for c in cells:
        c["lam"] *= lam_scale
    recs, secs = run_cells(cells, n_rep, J, depth, procs, threads, log, 7_000_000)
    rows = []
    for c, rs in zip(cells, recs):
        n = len(rs)
        w = sum(r["det_wy"] for r in rs)
        b = sum(r["det_bonf"] for r in rs)
        linked = c["rho"] > 0
        ok = (w >= b) and (w > b if linked else True)
        rows.append(dict(cell=c["name"], k=c["k"], linked=linked, n=n, J=J, lam=c["lam"],
                         n_tests=int(np.median([r["n_testable"] for r in rs])),
                         power_wy=w / n, power_bonf=b / n, passed=bool(ok),
                         found_in_buffer=sum(r["found"] and r["rank"] < depth for r in rs) / n,
                         median_fold=float(np.median([r["fold"] for r in rs])),
                         n_wy_not_bonf=int(sum(r["det_wy"] and not r["det_bonf"] for r in rs)),
                         n_bonf_not_wy=int(sum(r["det_bonf"] and not r["det_wy"] for r in rs))))
        log(f"g2 {c['name']}: power WY={w / n:.3f} Bonf={b / n:.3f} "
            f"fold={rows[-1]['median_fold']:.2f}")
    return dict(rows=rows, seconds=secs, passed=all(r["passed"] for r in rows))


# =======================================================================================
# Yeast
# =======================================================================================
def load_yeast():
    """Genotypes and traits as validation/head_to_head.py ``load_yeast`` (read-only)."""
    import re
    X = (np.fromfile(YEAST_GENO, dtype=np.int8).reshape(YEAST_SHAPE) == 1).astype(np.uint8)
    prow = [ln.rstrip("\n").split("\t") for ln in open(YEAST_PHENO)]
    traits = {}
    for j, h in enumerate(prow[0]):
        m = re.fullmatch(r"1_(.+)_1", h)
        if m:
            traits[m.group(1)] = np.array(
                [float(r[j]) if r[j] not in ("", "NA", "nan") else np.nan for r in prow[1:]])
    return X, traits


def yeast_case(trait, markers, k=2):
    import hgsse
    X, traits = load_yeast()
    t = traits[trait]
    keep = ~np.isnan(t)
    y = (t[keep] > float(np.median(t[keep]))).astype(np.int64)
    idx = np.unique(np.round(np.linspace(0, X.shape[1] - 1, markers)).astype(np.int64))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = hgsse.Dataset.from_numpy(X[keep][:, idx], min_maf=YEAST_MIN_MAF, compact=False)
    return ds, hgsse.Topology.window(k, ds.L - 1, max_rows=10**9), y


#: larger yeast cases (GPU only; investigation table C.1, exact p): (k, markers): fold [MC]
YEAST_LARGE = {(2, 10000): (43.6, 28.2, 70.9), (2, 28220): (221.0, 205.0, 349.0),
               (3, 1000): (5.34, 4.92, 5.76)}


def g3(quick, log, threads, device, large=False):
    import hgsse
    traits = ["CopperSulfate"] if quick else ["CopperSulfate", "Lactate", "Diamide"]
    J = 300 if quick else 1000
    cases = [(tr, 2, 5000, YEAST_REPORT[tr], True) for tr in traits]
    if large:
        cases += [("CopperSulfate", k, m, ref, False) for (k, m), ref in YEAST_LARGE.items()]
    rows = []
    for tr, k, markers, rep, gated in cases:
        ds, topo, y = yeast_case(tr, markers, k)
        dev = device
        if dev in ("auto", "cuda") and gpu_busy():
            log("  GPU busy (yeast_k3.py / binding_k34 running): CPU")
            dev = "cpu"
        t0 = time.time()
        r = hgsse.scan(ds, topo, contrast=y, top_k=100, device=dev, n_threads=threads,
                       fwer="permutation", n_perm=J, perm_seed=2026, wy_depth=50)
        w = r.wy
        lo, hi = w.threshold_ci(ALPHA)
        b = math.log10(ALPHA / w.n_tests_bonf)
        lw = np.asarray(r.hits.log10_p_wy, float)
        lb = np.asarray(r.hits.log10_p_exact_testable_bonf, float)
        fold = w.fold_vs_bonferroni(ALPHA)
        rows.append(dict(trait=tr, k=k, markers=markers, gated=gated,
                         L_valid=int(np.sum(ds.col_valid)),
                         M=int(ds.M), J=J, depth=50, device=w.device,
                         n_testable=int(r.n_testable), fold=fold,
                         fold_ci=[10 ** (lo - b), 10 ** (hi - b)],
                         report_fold=rep[0], report_ci=[rep[1], rep[2]],
                         z_bonf=float(-stats.norm.ppf(10 ** b / 2)),
                         z_wy=float(-stats.norm.ppf(10 ** w.threshold(ALPHA) / 2)),
                         max_minimiser_rank=int(w.boundary["max_rank"]),
                         boundary=w.boundary,
                         hits_wy=int(np.sum(lw <= LA + 1e-12)),
                         hits_bonf=int(np.sum(lb <= LA)),
                         seconds=time.time() - t0,
                         seconds_per_perm=w.seconds_per_perm_median,
                         est_seconds_upfront=w.est_seconds_upfront,
                         within_report_ci=bool(rep[1] <= fold <= rep[2])))
        log(f"g3 {tr} k={k} markers={markers}: fold={fold:.1f} [{rows[-1]['fold_ci'][0]:.1f}, "
            f"{rows[-1]['fold_ci'][1]:.1f}] (report {rep[0]} [{rep[1]}, {rep[2]}]) "
            f"dev={w.device} {w.seconds_per_perm_median:.3f} s/perm, "
            f"max rank {rows[-1]['max_minimiser_rank']}, hits WY/Bonf "
            f"{rows[-1]['hits_wy']}/{rows[-1]['hits_bonf']}")
    # tolerance: the fold lies within a factor 2 of ~20 (10-40), the report's own MC
    # intervals span 12.7-33.8
    ok = all(10.0 <= r["fold"] <= 40.0 for r in rows if r["gated"])
    return dict(rows=rows, passed=ok, tolerance="fold within [10, 40] (about 20x, factor 2)")


# =======================================================================================
# Determinism and default path
# =======================================================================================
def _det_case():
    """A moderate synthetic case (linked, strata) for the determinism checks."""
    import hgsse
    cell = dict(k=2, L=120, M=2000, rho=0.9, strata="confounded")
    X, y, pop, _ = design(cell, np.random.default_rng(77))
    return make_ds(X), hgsse.Topology.window(2, 119), y, pop


def det_worker(path, device):
    import hgsse
    ds, topo, y, pop = _det_case()
    r = hgsse.scan(ds, topo, contrast=y, strata=pop, top_k=100, device=device,
                   fwer="permutation", n_perm=60, perm_seed=5, wy_depth=40)
    np.savez(path, minima=r.wy.min_log10_p, ranks=r.wy.minimiser_rank,
             wy=np.asarray(r.hits.log10_p_wy), rank=np.asarray(r.hits.rank),
             n_threads=np.array([r.n_threads]), device=np.array([r.wy.device]))


def g4(quick, log, base_python):
    res = {}
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        def run(tag, nt, device):
            p = os.path.join(td, f"{tag}.npz")
            env = dict(os.environ, OMP_NUM_THREADS=str(nt))
            subprocess.run([sys.executable, os.path.abspath(__file__), "--det-worker", p,
                            device], check=True, env=env)
            return dict(np.load(p))
        a = run("t3", 3, "cpu")
        b = run("t6", 6, "cpu")
        same = all(np.array_equal(a[k], b[k], equal_nan=k == "wy")
                   for k in ("minima", "ranks", "wy", "rank"))
        res["threads"] = dict(n_threads=[int(a["n_threads"][0]), int(b["n_threads"][0])],
                              identical=bool(same))
        log(f"g4 threads {res['threads']['n_threads']}: identical={same}")
        import hgsse
        if hgsse.has_cuda() and not gpu_busy():
            g = run("gpu", 6, "cuda")
            same_g = all(np.array_equal(a[k], g[k], equal_nan=k == "wy")
                         for k in ("minima", "ranks", "wy", "rank"))
            res["cpu_gpu"] = dict(device=str(g["device"][0]), identical=bool(same_g))
            log(f"g4 cpu vs {g['device'][0]}: identical={same_g}")
        else:
            res["cpu_gpu"] = dict(skipped="no CUDA or GPU busy")
    res["passed"] = bool(res["threads"]["identical"]
                         and res["cpu_gpu"].get("identical", True))
    return res


G5_CASES = [
    dict(name="contrast k2 (2 groups)", k=2, contrast=True),
    dict(name="contrast k3 (2 groups)", k=3, contrast=True),
    dict(name="contrast k2 strata", k=2, contrast=True, strata=True),
    dict(name="contrast k2 3 groups", k=2, contrast=True, groups=3),
    dict(name="plain g2 k3", k=3, contrast=False),
    dict(name="strata-only k2", k=2, contrast=False, strata=True),
]


def g5_scans(fwer: bool):
    import hgsse
    out = {}
    for c in G5_CASES:
        cell = dict(k=c["k"], L=40 if c["k"] == 2 else 18, M=800, rho=0.7,
                    strata="confounded" if c.get("strata") else "none",
                    groups=c.get("groups", 2))
        X, y, pop, _ = design(cell, np.random.default_rng(31))
        ds = make_ds(X)
        topo = hgsse.Topology.window(c["k"], cell["L"] - 1)
        kw = dict(top_k=200, device="cpu", n_threads=2)
        if c["contrast"]:
            kw["contrast"] = y
            if fwer:
                kw.update(fwer="permutation", n_perm=20)
        if pop is not None:
            kw["strata"] = pop
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = hgsse.scan(ds, topo, **kw)
        d = {"rank": np.asarray(r.hits.rank), "score": np.asarray(r.hits.score),
             "counters": np.array([r.n_evaluated, r.n_skipped_invalid, r.n_testable])}
        for key, v in r.hits.data.items():
            if key == "log10_p_wy":
                continue
            v = np.asarray(v)
            if v.dtype.kind in "biuf":
                d["col_" + key] = v
            else:
                d["col_" + key] = v.astype(str)
        out[c["name"]] = d
    return out


def g5_worker(path):
    import pickle
    with open(path, "wb") as f:
        pickle.dump(g5_scans(False), f)


def _same(a, b):
    if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
        return False
    if a.dtype.kind == "f":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def g5(quick, log, base_python):
    import pickle
    mine = g5_scans(False)
    withwy = g5_scans(True)
    rows = []
    base = None
    if base_python:
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
            p = os.path.join(td, "base.pkl")
            subprocess.run([sys.executable, os.path.abspath(__file__), "--g5-worker", p,
                            "--base", base_python], check=True)
            with open(p, "rb") as f:
                base = pickle.load(f)
    for name, d in mine.items():
        row = dict(case=name, n_hits=int(d["rank"].shape[0]), n_columns=len(d))
        row["same_with_fwer"] = [k for k in d if not _same(d[k], withwy[name].get(k, np.zeros(0)))]
        if base is not None:
            b = base[name]
            row["diff_vs_base"] = sorted(set(k for k in set(d) | set(b)
                                             if k not in d or k not in b or not _same(d[k], b[k])))
        rows.append(row)
        log(f"g5 {name}: {row['n_hits']} hits, {row['n_columns']} arrays; differing with fwer: "
            f"{row['same_with_fwer'] or 'none'}"
            + (f"; vs base: {row['diff_vs_base'] or 'none'}" if base is not None else ""))
    ok = all(not r["same_with_fwer"] and not r.get("diff_vs_base") for r in rows)
    return dict(rows=rows, against=base_python or "(no base given)", passed=bool(ok))


# =======================================================================================
# Output
# =======================================================================================
def _conv(x):
    if isinstance(x, dict):
        return {str(k): _conv(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_conv(v) for v in x]
    if isinstance(x, np.ndarray):
        return _conv(x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        x = float(x)
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return x


def write_md(out, path):
    L = [f"# M19: Westfall-Young permutation threshold for contrast scans "
         f"({'quick' if out.get('quick') else 'full'})", "",
         f"Generated by `validation/wy_contrast.py`; {out.get('provenance', '')}. Timings "
         "were taken on a shared machine with other jobs running (load-affected).", ""]
    if "g1" in out:
        r = out["g1"]
        L += ["## G1 FWER on synthetic nulls (alpha = 0.05)", "",
              f"Gate: rejection rate <= the one-sided binomial "
              f"{100 * r.get('limit_level', 0.95):g} % limit of a 5 % rate. "
              f"**{'PASS' if r['passed'] else 'FAIL'}** ({r['seconds']:.0f} s).", "",
              "| cell | k | linked | strata | groups | datasets | J | tests | FWER WY [95 % CP] | limit | "
              "FWER exact Bonf | median WY/Bonf | max minimiser rank | flagged | gate |",
              "|---|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|"]
        for x in r["rows"]:
            L.append(f"| {x['cell']} | {x['k']} | {x['linked']} | {x['strata']} | {x['groups']} | "
                     f"{x['n']} | {x['J']} | {x['n_tests']} | {x['fwer_wy']:.3f} "
                     f"[{x['fwer_wy_ci'][0]:.3f}, {x['fwer_wy_ci'][1]:.3f}] | {x['upper95']:.3f} | "
                     f"{x['fwer_bonf_exact']:.3f} | {x['median_fold']:.2f} | "
                     f"{x['max_minimiser_rank']} | {x['n_flagged']} | "
                     f"{('pass' if x['passed'] else 'FAIL') if x['gated'] else 'not gated'} |")
        L.append("")
    if "g2" in out:
        r = out["g2"]
        L += ["## G2 power (planted contrast interaction in group 1)", "",
              f"Gate: WY >= exact Bonferroni in every cell, strictly higher in the linked "
              f"cells. **{'PASS' if r['passed'] else 'FAIL'}** ({r['seconds']:.0f} s).", "",
              "| cell | datasets | J | tests | lambda | power WY | power exact Bonf | WY only | "
              "Bonf only | median WY/Bonf threshold | planted in buffer | gate |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for x in r["rows"]:
            L.append(f"| {x['cell']} | {x['n']} | {x['J']} | {x['n_tests']} | {x['lam']:.3f} | "
                     f"{x['power_wy']:.3f} | {x['power_bonf']:.3f} | {x['n_wy_not_bonf']} | "
                     f"{x['n_bonf_not_wy']} | {x['median_fold']:.2f} | "
                     f"{x['found_in_buffer']:.3f} | {'pass' if x['passed'] else 'FAIL'} |")
        L.append("")
    if "g3" in out:
        r = out["g3"]
        L += ["## G3 yeast BYxRM (binarised trait as contrast)", "",
              f"Gate (k = 2, 5,000 markers): {r['tolerance']}. "
              f"**{'PASS' if r['passed'] else 'FAIL'}**. Larger cases (GPU) are reported, not "
              "gated. Report = investigation table C.1 (exact p, J = 1000, top-30).", "",
              "| trait | k | M | markers (valid) | tests | J | device | WY/Bonf [95 % MC] | report | "
              "z Bonf | z WY | hits WY / Bonf | max minimiser rank | s / perm |",
              "|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---|---:|---:|"]
        for x in r["rows"]:
            L.append(f"| {x['trait']} | {x.get('k', 2)} | {x['M']} | {x['markers']} ({x['L_valid']}) | {x['n_testable']:,} | {x['J']} | "
                     f"{x['device']} | {x['fold']:.1f} [{x['fold_ci'][0]:.1f}, "
                     f"{x['fold_ci'][1]:.1f}] | {x['report_fold']} [{x['report_ci'][0]}, "
                     f"{x['report_ci'][1]}] | {x['z_bonf']:.2f} | {x['z_wy']:.2f} | "
                     f"{x['hits_wy']} / {x['hits_bonf']} | {x['max_minimiser_rank']} | "
                     f"{x['seconds_per_perm']:.3f} |")
        L.append("")
    if "g4" in out:
        r = out["g4"]
        L += ["## G4 determinism", "",
              f"**{'PASS' if r['passed'] else 'FAIL'}**. Threads {r['threads']['n_threads']}: "
              f"identical = {r['threads']['identical']}. CPU vs GPU: "
              + (f"identical = {r['cpu_gpu']['identical']} ({r['cpu_gpu']['device']})"
                 if "identical" in r["cpu_gpu"] else r["cpu_gpu"].get("skipped", "")) + ".", ""]
    if "g5" in out:
        r = out["g5"]
        L += ["## G5 default path unchanged", "",
              f"**{'PASS' if r['passed'] else 'FAIL'}**. Base: {r['against']}.", "",
              "| scan | hits | arrays compared | differing with fwer= | differing vs base |",
              "|---|---:|---:|---|---|"]
        for x in r["rows"]:
            L.append(f"| {x['case']} | {x['n_hits']} | {x['n_columns']} | "
                     f"{', '.join(x['same_with_fwer']) or 'none'} | "
                     f"{', '.join(x.get('diff_vs_base', [])) or ('none' if 'diff_vs_base' in x else 'n/a')} |")
        L.append("")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--only", default="g1,g2,g3,g4,g5")
    p.add_argument("--procs", type=int, default=6)
    p.add_argument("--threads", type=int, default=1, help="threads per g1 / g2 scan")
    p.add_argument("--yeast-threads", type=int, default=6)
    p.add_argument("--device", default="auto", help="g3 device (auto / cpu / cuda)")
    p.add_argument("--yeast-large", action="store_true",
                   help="g3: also k = 2 at 10,000 / all markers and k = 3 at 1,000 (GPU)")
    p.add_argument("--base", default=None, help="python/ directory of a base (main) build")
    p.add_argument("--det-worker", nargs=2, default=None, help=argparse.SUPPRESS)
    p.add_argument("--g5-worker", default=None, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.det_worker:
        _setup_path(os.path.join(REPO, "python"))
        det_worker(*a.det_worker)
        return
    if a.g5_worker:
        _setup_path(a.base)
        g5_worker(a.g5_worker)
        return
    _setup_path(os.path.join(REPO, "python"))
    import hgsse

    def log(m):
        print(m, flush=True)

    tag = ".quick" if a.quick else ""
    jpath = os.path.join(RESULTS, f"wy_contrast{tag}.json")
    out = {}
    if os.path.exists(jpath):
        with open(jpath) as f:
            out = json.load(f)
    rev = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    out.update(quick=a.quick, provenance=f"commit {rev} (+ working tree), hgsse "
                                         f"{hgsse.__version__}, cuda={hgsse.has_cuda()}")
    t0 = time.time()
    for sec in a.only.split(","):
        ts = time.time()
        if sec == "g1":
            out["g1"] = g1(a.quick, log, a.procs, a.threads)
        elif sec == "g2":
            out["g2"] = g2(a.quick, log, a.procs, a.threads)
        elif sec == "g3":
            out["g3"] = g3(a.quick, log, a.yeast_threads, a.device, a.yeast_large)
        elif sec == "g4":
            out["g4"] = g4(a.quick, log, a.base)
        elif sec == "g5":
            out["g5"] = g5(a.quick, log, a.base)
        else:
            raise SystemExit(f"unknown section {sec}")
        out[sec]["wall_seconds"] = time.time() - ts
        os.makedirs(RESULTS, exist_ok=True)
        with open(jpath, "w") as f:
            json.dump(_conv(out), f, indent=1)
        write_md(out, os.path.join(RESULTS, f"wy_contrast{tag}.md"))
    log(f"done in {time.time() - t0:.0f} s: "
        + ", ".join(f"{s}={'PASS' if out[s]['passed'] else 'FAIL'}"
                    for s in ("g1", "g2", "g3", "g4", "g5") if s in out))


if __name__ == "__main__":
    main()
