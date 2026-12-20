"""hits.verify omnibus before and after the M17 fix (docs/investigations/onehot_collapse.md, "Fix").

Old omnibus (M7.4 to M16): the table of each site's active letters (frequency >= min_freq)
plus one "other" class that SUMS the remaining letters; no-k-way G2, parametric bootstrap.
New omnibus (M17): the same active letters less those too rare for the table, and samples
carrying any other letter are DROPPED (no merging); no-k-way G2 with zero-adjusted df and
chi2 p, plus the bootstrap.

Per replicate: a fresh k-site Potts model (common.py samplers), M rows drawn exactly, a
one-hot scan of the one position tuple (min_maf = 0.05), and hits.verify on two units.
The old omnibus is recomputed here from the same rows (merged-"other" table and
hgsse.hits.loglinear_no_kway_g2 with the seed verify uses, i.e. what the M7.4 code ran).

Artefact rows: pairwise-only models (no k-way term among the letters), strong couplings on
all pairs, M = 1e5. "4 letters" uses the report's fields (every letter active, so the old
omnibus had no "other" class); "4 letters, 2 rare" lowers two letters' fields by 2.5 so that
the old "other" class merges two letters. Power rows: the same pairwise model (moderate
couplings) plus a genuine k-way term among the letters, either one cell (+w at the
commonest letter of every site) or spread (a random zero-sum k-way tensor, SD tau).
Sparse rows: 20 letters, pairwise-only with moderate couplings, M = 2e3 and 1e4.

New omnibus: verify's defaults (omnibus_min_mean = 10); "untrimmed" = omnibus_min_mean = 0.
Units per replicate: "top" (the scan's strongest channel tuple) and "fixed" (each site's
commonest letter); see one_rep.

Usage (from this directory; CPU, 5 worker processes of 1 thread):
  omnibus_fix.py --workers 5                       -> results/omnibus_fix.json
  omnibus_fix.py --n-boot 0 --min-mean 5  --only "20 letters" --out omnibus_fix_minmean_5.json
  omnibus_fix.py --n-boot 0 --min-mean 20 --only "20 letters" --out omnibus_fix_minmean_20.json
--only filters by name; a configuration's seed depends only on its id and the replicate,
so the sensitivity runs see the same data as the main run.
  omnibus_fix.py --tables                          -> tables F1-F4 (markdown) from the JSON
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "python"))
import common as C  # noqa: E402

SEED = 20261220
M_ART = 100_000
N_BOOT = 200
MIN_MEAN = None   # None: verify's default omnibus_min_mean


def kway_tensor(rng, k, r, tau):
    T = rng.normal(0.0, tau, (r,) * k)
    for ax in range(k):          # sequential centring = projection on the pure k-way space
        T = T - T.mean(axis=ax, keepdims=True)
    return T


def make_model(rng, cfg):
    r, k = cfg["r"], cfg["k"]
    h, J = C.draw_model(rng, k, r, cfg["sigma_h"], cfg["sigma_j"], "clique")
    if cfg.get("rare"):
        for i in range(k):
            h[i][-2:] -= 2.5
    P = C.joint(h, J, k, r)
    plant = cfg.get("plant")
    if plant is not None:
        if plant == "cell":
            top = tuple(int(np.argmax(P.sum(axis=tuple(a for a in range(k) if a != i))))
                        for i in range(k))
            T = np.zeros((r,) * k)
            T[top] = cfg["w"]
        else:
            T = kway_tensor(rng, k, r, cfg["tau"])
        P = P * np.exp(T)
        P = P / P.sum()
    return P


def old_omnibus(X, active, n_boot, seed):
    """The M7.4 omnibus: active letters + merged 'other' class (verify's exact code path)."""
    import hgsse.hits as hh
    k = X.shape[1]
    shape, idx = [], np.zeros(X.shape[0], np.int64)
    S_all = int(X.max()) + 1
    for j in range(k):
        act = active[j]
        lut = np.full(max(S_all, max(act) + 1), len(act), np.int64)
        lut[act] = np.arange(len(act))
        v = lut[X[:, j]]
        d = len(act) + (1 if np.any(v == len(act)) else 0)
        v = np.minimum(v, d - 1)
        idx = idx * d + v
        shape.append(d)
    tab = np.bincount(idx, minlength=int(np.prod(shape))).reshape(shape)
    g2, p = hh.loglinear_no_kway_g2(tab, n_boot=n_boot, seed=seed)
    from scipy import stats
    df = int(np.prod([d - 1 for d in shape]))
    return g2, p, float(stats.chi2.sf(g2, df)), tuple(shape)


class _Tuple:
    """Minimal hit list (one row) for hits.verify: loci and columns of one channel tuple."""

    def __init__(self, loci, columns):
        self.loci = np.asarray([loci], dtype=np.int64)
        self.columns = np.asarray([columns], dtype=np.int64)

    def __len__(self):
        return 1


def _unit(X, ds, hits_like, alphabet, k, rep):
    from hgsse.hits import verify
    kw = {} if MIN_MEAN is None else dict(omnibus_min_mean=MIN_MEAN)
    v = verify(hits_like, X, ds, n_boot=N_BOOT, seed=rep, add_columns=False, **kw)
    # the M7.4 active letters (no sparsity trimming) and verify's per-hit bootstrap seed
    v0 = verify(hits_like, X, ds, n_boot=0, seed=rep, add_columns=False, omnibus_min_mean=0)
    seed_i = int(np.random.default_rng(rep).integers(0, 2**63 - 1, size=1)[0])
    syms = v0["omnibus_symbols"][0]
    active = [[alphabet.index(s) for s in str(syms[j]).split(",")] for j in range(k)]
    g2o, po, pco, shp = old_omnibus(X.astype(np.int64), active, N_BOOT, seed_i)
    return dict(new_g2=float(v["omnibus_g2"][0]), new_df=float(v["omnibus_df"][0]),
                new_log10_p=float(v["omnibus_log10_p"][0]),
                new_log10_p_boot=float(v["omnibus_log10_p_boot"][0]),
                new_dropped=int(v["omnibus_dropped"][0]), new_m=int(v["omnibus_m"][0]),
                new_doubtful=bool(v["omnibus_chi2_doubtful"][0]),
                new_status=str(v["omnibus_status"][0]),
                new_symbols=[str(x) for x in v["omnibus_symbols"][0]],
                untrimmed_g2=float(v0["omnibus_g2"][0]), untrimmed_df=float(v0["omnibus_df"][0]),
                untrimmed_log10_p=float(v0["omnibus_log10_p"][0]),
                old_g2=g2o, old_log10_p_boot=math.log10(po), old_p_chi2=pco,
                old_shape=list(shp), dp_log10_p_exact=float(v["dp_log10_p_exact"][0]))


def one_rep(cfg, rep):
    """Two units per replicate: 'top' = the scan's strongest channel tuple (selected on
    the same data, as in practice) and 'fixed' = the channel tuple of each site's
    commonest letter (chosen from one-site margins, not by its k-way statistic)."""
    import hgsse
    from hgsse import Topology
    rng = np.random.default_rng([SEED, cfg["id"], rep])
    P = make_model(rng, cfg)
    X = C.sample_rows(rng, P, cfg["M"])
    k = cfg["k"]
    alphabet = [chr(65 + a) for a in range(cfg["r"])]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = hgsse.Dataset.from_numpy(X, alphabet, "onehot", min_maf=0.05, compact=False)
        res = hgsse.scan(ds, Topology.window(k, k - 1), top_k=1, device="cpu", n_threads=1)
        hits = res.hits
        if len(hits) == 0 or ds.L != k:
            return None
        out = dict(hit_log10_p=float(hits.log10_p[0]))
        out["top"] = _unit(X, ds, hits, alphabet, k, rep)
        cols = []
        for j in range(k):
            order = np.argsort(-np.bincount(X[:, j], minlength=cfg["r"]), kind="stable")
            ok = [a for a in order if ds.col_valid[j * ds.c + a]]
            if not ok:
                return out
            cols.append(j * ds.c + int(ok[0]))
        out["fixed"] = _unit(X, ds, _Tuple(list(range(k)), cols), alphabet, k, rep)
    return out


def configs(quick):
    nA = 40 if quick else 200     # 4 letters
    nB = 20 if quick else 100     # 20 letters
    out = []
    base = [("4 letters", dict(r=4, sigma_h=0.5)),
            ("4 letters, 2 rare", dict(r=4, sigma_h=0.5, rare=True)),
            ("20 letters", dict(r=20, sigma_h=1.0))]
    for name, b in base:
        for k in (3, 4):
            out.append(dict(name=f"{name}, k={k}, pairwise-only (strong)", kind="artefact",
                            k=k, sigma_j=1.0, M=M_ART, n=nA if b["r"] == 4 else nB, **b))
    # sparse-table calibration: pairwise-only, moderate couplings, smaller M (20 letters)
    for k in (3, 4):
        for M in (2_000, 10_000):
            out.append(dict(name=f"20 letters, k={k}, pairwise-only (moderate), M={M:.0e}",
                            kind="null_sparse", r=20, k=k, sigma_h=1.0, sigma_j=0.3, M=M,
                            n=nB))
    # genuine k-way terms on a moderate pairwise background
    for r, sh, n in ((4, 0.5, nA // 2), (20, 1.0, nB // 2)):
        for k in (3, 4):
            for plant, par in (("cell", dict(w=0.15 if k == 3 else 0.2)),
                               ("spread", dict(tau=0.05 if r == 4 else 0.08))):
                for M in (10_000, 100_000):
                    out.append(dict(name=f"{r} letters, k={k}, planted {plant} "
                                         f"({', '.join(f'{a}={b}' for a, b in par.items())}), M={M:.0e}",
                                    kind="power", r=r, k=k, sigma_h=sh, sigma_j=0.3, M=M,
                                    plant=plant, n=n, **par))
    # a stronger single-cell term on 20 letters
    for k in (3, 4):
        out.append(dict(name=f"20 letters, k={k}, planted cell (w=0.5), M=1e+05", kind="power",
                        r=20, k=k, sigma_h=1.0, sigma_j=0.3, M=100_000, plant="cell", w=0.5,
                        n=nB // 2))
    for i, c in enumerate(out):
        c["id"] = i
    return out


def summarise(rows, alpha):
    a = math.log10(alpha)
    rows = [r for r in rows if r is not None]
    f = lambda key: float(np.mean([r[key] <= a for r in rows])) if rows else float("nan")
    return dict(n=len(rows), new_chi2=f("new_log10_p"), new_boot=f("new_log10_p_boot"),
                old_boot=f("old_log10_p_boot"), untrimmed_chi2=f("untrimmed_log10_p"),
                old_chi2=float(np.mean([r["old_p_chi2"] <= alpha for r in rows])) if rows else float("nan"))


def print_tables():
    """Markdown tables F1-F4 of the investigation's "Fix" section from the stored JSON."""
    R = os.path.join(HERE, "results") + os.sep
    m = json.load(open(R + "omnibus_fix.json"))
    mm = {x: {c["name"]: c for c in json.load(open(R + f"omnibus_fix_minmean_{x}.json"))["configs"]} for x in (5, 20)}


    def f(x):
        return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"


    def boot_n(c, u, alpha=0.05):
        rows = [r[u] for r in c["reps"] if r.get(u)]
        fin = [r["new_log10_p_boot"] for r in rows if not math.isnan(r["new_log10_p_boot"])]
        rate = (sum(v <= math.log10(alpha) for v in fin) / len(fin)) if fin else float("nan")
        return rate, len(fin), len(rows)


    print("ARTEFACT")
    print("| configuration | old omnibus (boot) | old (χ², nominal df) | new χ² | new bootstrap | new χ² at 0.1 % (old) | samples dropped | χ² flagged |")
    print("|---|---|---|---|---|---|---|---|")
    for c in m["configs"]:
        if c["kind"] != "artefact":
            continue
        x = c["top"]; a = x["at_0p05"]; b = x["at_0p001"]; br, nb, n = boot_n(c, "top")
        print(f"| {c['name'].replace(', pairwise-only (strong)', '')} | {f(a['old_boot'])} | {f(a['old_chi2'])} | {f(a['new_chi2'])} | {f(br)}{'' if nb == n else f' ({nb}/{n})'} | {f(b['new_chi2'])} ({f(b['old_chi2'])}) | {x['median_dropped_frac']*100:.0f} % | {x['frac_doubtful']*100:.0f} % |")
    print("\nSPARSE NULL")
    print("| configuration | unit | old (boot / χ²) | untrimmed χ² | new χ² | new bootstrap | df (median) | χ² flagged |")
    print("|---|---|---|---|---|---|---|---|")
    for c in m["configs"]:
        if c["kind"] != "null_sparse":
            continue
        for u in ("fixed", "top"):
            x = c[u]; a = x["at_0p05"]; br, nb, n = boot_n(c, u)
            print(f"| {c['name'].replace('20 letters, ', '').replace(', pairwise-only (moderate)', '')} | {u} | {f(a['old_boot'])} / {f(a['old_chi2'])} | {f(a['untrimmed_chi2'])} | {f(a['new_chi2'])} | {f(br)}{'' if nb == n else f' ({nb}/{n})'} | {x['median_new_df']:g} | {x['frac_doubtful']*100:.0f} % |")
    print("\nPOWER")
    print("| configuration | old (boot / χ²) | untrimmed χ² | new χ² | new bootstrap | new χ² at 0.1 % | dropped |")
    print("|---|---|---|---|---|---|---|")
    for c in m["configs"]:
        if c["kind"] != "power":
            continue
        x = c["fixed"]; a = x["at_0p05"]; b = x["at_0p001"]; br, nb, n = boot_n(c, "fixed")
        print(f"| {c['name']} | {f(a['old_boot'])} / {f(a['old_chi2'])} | {f(a['untrimmed_chi2'])} | {f(a['new_chi2'])} | {f(br)}{'' if nb == n else f' ({nb}/{n})'} | {f(b['new_chi2'])} | {x['median_dropped_frac']*100:.0f} % |")
    print("\nSENSITIVITY (fixed, new chi2 at 5%)")
    print("| configuration | 0 (untrimmed) | 5 | 10 (default) | 20 |")
    print("|---|---|---|---|---|")
    for c in m["configs"]:
        if not c["name"].startswith("20 letters"):
            continue
        n = c["name"]
        row = [c["fixed"]["at_0p05"]["untrimmed_chi2"], mm[5][n]["fixed"]["at_0p05"]["new_chi2"], c["fixed"]["at_0p05"]["new_chi2"], mm[20][n]["fixed"]["at_0p05"]["new_chi2"]]
        print(f"| {n} | " + " | ".join(f(v) for v in row) + " |")


def _task(args):
    cfg, rep = args
    os.environ["OMP_NUM_THREADS"] = "1"
    return cfg["id"], rep, one_rep(cfg, rep)


def main():
    global N_BOOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default=None, help="substring filter on config names")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-mean", type=float, default=None, help="verify omnibus_min_mean")
    ap.add_argument("--tables", action="store_true", help="print tables F1-F4 and exit")
    args = ap.parse_args()
    if args.tables:
        print_tables()
        return
    N_BOOT = args.n_boot
    global MIN_MEAN
    MIN_MEAN = args.min_mean
    cfgs = [c for c in configs(args.quick) if not args.only or args.only in c["name"]]
    tasks = [(c, rep) for c in cfgs for rep in range(c["n"])]
    t0 = time.time()
    res = {c["id"]: {} for c in cfgs}
    import multiprocessing as mp
    with mp.get_context("fork").Pool(args.workers, initializer=_init, initargs=(N_BOOT, MIN_MEAN)) as pool:
        for cid, rep, row in pool.imap_unordered(_task, tasks, chunksize=1):
            res[cid][rep] = row
    out = []
    for cfg in cfgs:
        reps = [res[cfg["id"]][rep] for rep in range(cfg["n"])]
        n_nohit = sum(r is None for r in reps)
        reps = [r for r in reps if r is not None]
        rec = dict(cfg, reps=reps, n_no_hit=n_nohit)
        for unit in ("top", "fixed"):
            rows = [r.get(unit) for r in reps]
            rows = [r for r in rows if r is not None]
            s05, s001 = summarise(rows, 0.05), summarise(rows, 0.001)
            rec[unit] = dict(at_0p05=s05, at_0p001=s001,
                             median_dropped_frac=float(np.median([r["new_dropped"] / cfg["M"] for r in rows])),
                             frac_doubtful=float(np.mean([r["new_doubtful"] for r in rows])),
                             median_new_df=float(np.median([r["new_df"] for r in rows])),
                             status=dict(zip(*np.unique([r["new_status"] for r in rows], return_counts=True))))
            rec[unit]["status"] = {str(a): int(b) for a, b in rec[unit]["status"].items()}
            print(f"{cfg['name']:<62} {unit:<5} n={s05['n']:>3}  5%: new chi2 {s05['new_chi2']:.3f} "
                  f"boot {s05['new_boot']:.3f} untrimmed chi2 {s05['untrimmed_chi2']:.3f} | old boot "
                  f"{s05['old_boot']:.3f} chi2 {s05['old_chi2']:.3f}  0.1% (chi2): new "
                  f"{s001['new_chi2']:.3f} old {s001['old_chi2']:.3f}  drop "
                  f"{rec[unit]['median_dropped_frac']:.3f} df {rec[unit]['median_new_df']:.0f} "
                  f"doubtful {rec[unit]['frac_doubtful']:.2f}", flush=True)
        out.append(rec)
    print(f"total {time.time() - t0:.0f} s")
    name = args.out or ("omnibus_fix_quick.json" if args.quick else "omnibus_fix.json")
    with open(os.path.join(HERE, "results", name), "w") as f:
        json.dump(dict(seed=SEED, n_boot=N_BOOT, M_artefact=M_ART, configs=out), f,
                  separators=(",", ":"))


def _init(n_boot, min_mean):
    global N_BOOT, MIN_MEAN
    N_BOOT = n_boot
    MIN_MEAN = min_mean
    warnings.simplefilter("ignore")


if __name__ == "__main__":
    main()
