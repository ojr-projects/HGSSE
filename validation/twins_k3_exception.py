#!/usr/bin/env python
"""Plan §21.6: evidence for the k = 3 tolerance exception of the staged twin search, and tests
of it on further datasets.

Run from the repository root (CPU):

    .venv/bin/python validation/twins_k3_exception.py              # full -> results/twins_k3_exception.{json,md}
    .venv/bin/python validation/twins_k3_exception.py --quick      # results/twins_k3_exception.quick.*
    .venv/bin/python validation/twins_k3_exception.py --md-only    # re-render the .md from the .json

Background. Under the default `search="staged"`, `widen="auto"` loosens the frequency (MAF)
tolerance only at k = 3: shift levels x2..x16, then `(16, 2)`, `(16, 4)` as a last resort, for
every target still short of twins. The same loosening was anti-conservative at k = 2 (HIVdb,
plan §20.4) and at k = 4 (1000 Genomes EUR, plan §16.16 / M7.10). The owner kept the k = 3
exception (2026-12-18) on condition that its evidence is recorded. This script

  E  (evidence) measures, for every k = 3 null calibration run so far under defaults, the share
     of targets whose kept twins came from a tolerance level (`params["n_widen_tol"]`) and the
     share whose twins actually differ from the target by more than `maf_tol` in some column
     ("effective" share; a target can sit at a tolerance level without using it, e.g. when every
     column has MAF ~0.5). Re-runs: the k = 3 synthetic designs of
     validation/repro/repro_twins_nearest.py (staged arm, same seeds) and the k = 3 Q1 rows of
     validation/twins.py (same seeds and targets); HIVdb is read from the stored
     validation/results/hivdb_twins.json (this script does not load the HIVdb data).
  S  (survey) goes through the registry (docs/VALIDATION_DATA.md; HIVdb and GB1 excluded) and
     measures, for random pre-specified k = 3 targets under pure defaults, L, the valid-column
     share, the share of targets at a tolerance level and the twins found. A dataset whose
     effective share is below TESTABLE_MIN cannot test the exception.
  N  (null) runs, on every dataset that can test it, a null calibration with random
     pre-specified targets (`selected=False`, pure defaults, n_sets per design): k = 3 defaults
     against k = 3 shift-only (`widen=((2,1),(4,1),(8,1),(16,1))`), and for contrast k = 2
     defaults against the opt-in k = 2 tolerance tail (`WIDEN_K2_TOLERANCE_TAIL`). Criterion
     per arm: z_rank mean within +-0.15 and the number of sets with p_rank < 0.05 inside the
     exact binomial 95 % range.

Nulls (the same rules as validation/twins.py Q1): cross-chromosome tuples inside one ancestry
(1000 Genomes founders, the neutral coalescent), phylogeny nulls simulated down the inferred
tree with the real gap pattern (validation/msa_phylo.py's AliSim replicates: sites independent
given the tree, so target and twins are exchangeable), and HGDP chr21 carrier genotypes with
the observed values permuted within each site (validation/hgdp_missing.py's
`shuffle_observed`: keeps every site's frequency and missingness, removes all dependence).
Rows on real data without such a construction (cleaned alignments) are reported but not gated:
random tuples there are not guaranteed null (phylogeny, contacts), so only the difference
between the two arms on the same targets is read, and where both arms move together the cause
is not the tolerance.

Conventions as the other validation scripts: external data are read-only (paths in
docs/VALIDATION_DATA.md), caches under validation/cache/ (gitignored), fixed seeds, every
number of the write-up read from the JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import warnings
import zlib
from multiprocessing import Pool

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "repro"))

import hgsse  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402

RESULTS = os.path.join(HERE, "results")
CACHE_DIR = os.path.join(HERE, "cache")
SEED = 20261218
MAF_TOL = 0.1                    # twin_background default (maf_match="abs")
SHIFT_ONLY = ((2.0, 1.0), (4.0, 1.0), (8.0, 1.0), (16.0, 1.0))
TAIL_K2 = cal.WIDEN_K2_TOLERANCE_TAIL
ARMS = {3: (("defaults", None), ("shift_only", SHIFT_ONLY)),
        2: (("defaults", None), ("k2_tail", TAIL_K2))}
CONFIRM_S0 = 100_000             # first set index of the confirmation runs
TESTABLE_MIN = 0.05              # effective tolerance share at k = 3 needed to test the exception
PAD = 4100                       # invalid loci between the two chromosome segments (> 16 x 200)
EPI = "/home/oliver/data/weft_shared/exploratory_atlas"
MSA_PHYLO_CACHE = [os.path.join(CACHE_DIR, "msa_phylo")]   # --msa-phylo-cache
MSA_PHYLO_SEED = 20261217        # validation/msa_phylo.py's default --seed (same cached files)
MSA_PHYLO_JOBS = [4]             # --phylo-jobs
MSA_FAMS = ["fs_fam_3uyi_3uyi", "fs_fam_4aal_4aan", "fs_fam_1miq_1qs8", "fs_fam_4cmq_4zt0"]
SELEX_TFS = ["ALX3_TGCAAG20NGA_AE", "ATF7_TGGGCG30NCGT_AI", "BARHL2_TCCAGT40NGAC_AI"]

D = {}                           # loaded data, shared with the workers by fork


def log(msg):
    print(msg, flush=True)


def rng_for(*parts):
    return np.random.default_rng([SEED] + [zlib.crc32(str(p).encode()) for p in parts])


# =======================================================================================
# Measurement of one twin_background result
# =======================================================================================
def tol_use(tr, ds):
    """(share of targets at a tolerance level, effective share among used targets, share of
    found twins with a column outside maf_tol)."""
    n = len(tr.n_found)
    at_tol = tr.params.get("n_widen_tol", 0) / max(n, 1)
    f = np.asarray(ds.col_freq, np.float64)
    maf = np.minimum(f, 1.0 - f)
    tc, tw = tr.target_columns, tr.twin_columns
    ok = tw >= 0
    d = np.abs(maf[np.where(ok, tw, 0)] - maf[tc][:, None, :])
    out = (d > MAF_TOL + 1e-9) & ok
    twin_out = out.any(axis=2) & ok.all(axis=2)
    used = tr.used
    eff = float(twin_out[used].any(axis=1).mean()) if used.any() else 0.0
    nt = int(ok.all(axis=2).sum())
    return at_tol, eff, (float(twin_out.sum() / nt) if nt else 0.0)


def one(tr, ds):
    a = tr.aggregate
    at_tol, eff, eff_tw = tol_use(tr, ds)
    return dict(z=a.get("z_rank", float("nan")), p=a.get("p_rank", float("nan")),
                found=float(tr.n_found.mean()), zero=float((tr.n_found == 0).mean()),
                used=int(tr.used.sum()), n=int(len(tr.n_found)), at_tol=at_tol, eff=eff,
                eff_twins=eff_tw)


def summarise(rows, arm):
    rows = [r[arm] for r in rows if r and arm in r]
    if not rows:
        return dict(n_sets=0, gate=False)
    z = np.array([r["z"] for r in rows], float)
    p = np.array([r["p"] for r in rows], float)
    ok = np.isfinite(z) & np.isfinite(p)
    n = int(ok.sum())
    rec = dict(n_sets=len(rows), n_sets_with_z=n,
               found=float(np.mean([r["found"] for r in rows])),
               zero=float(np.mean([r["zero"] for r in rows])),
               at_tol=float(np.mean([r["at_tol"] for r in rows])),
               eff=float(np.mean([r["eff"] for r in rows])),
               eff_twins=float(np.mean([r["eff_twins"] for r in rows])),
               used=float(np.mean([r["used"] for r in rows])))
    if n >= 2:
        rej = int((p[ok] < 0.05).sum())
        lo, hi = stats.binom.interval(0.95, n, 0.05)
        rec.update(z_mean=float(z[ok].mean()), z_sd=float(z[ok].std(ddof=1)),
                   z_se=float(z[ok].std(ddof=1) / np.sqrt(n)), rej=rej, rej_frac=rej / n,
                   binom95=[int(lo), int(hi)], gate_mean=bool(abs(z[ok].mean()) <= 0.15),
                   gate_rej=bool(lo <= rej <= hi))
        rec["gate"] = bool(rec["gate_mean"] and rec["gate_rej"])
        rec["status"] = ("within" if rec["gate"] else
                         "high" if (rej > hi or z[ok].mean() > 0.15) else "low")
    else:
        rec["gate"] = False
    return rec


def twins(ds, T, n_twins=8, **kw):
    kw.setdefault("n_permutations", 0)
    kw.setdefault("selected", False)
    kw.setdefault("n_threads", 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cal.twin_background(ds, T, n_twins, **kw)


# =======================================================================================
# Data
# =======================================================================================
def load_human():
    import twins as tw
    if "human" not in D:
        D["human"] = tw.human_data(5000)
    return D["human"]


def load_sim():
    import coalescent
    if "sim" not in D:
        sim = coalescent.build_model("OOA", 5000, 5.0e6, 0, log)
        sim["n1"] = int((sim["chrom"] == "chrA").sum())
        D["sim"] = sim
    return D["sim"]


def load_yeast():
    import twins as tw
    if "yeast" not in D:
        D["yeast"] = tw.yeast_data()
        D["yeast_layout"] = tw.yeast_layout(D["yeast"])
    return D["yeast"]


def load_selex(quick):
    import selex
    if "selex" not in D:
        out = {}
        for tf in SELEX_TFS:
            bg = selex.read_fasta(os.path.join(selex.SELEX_DIR, tf, "bg.fa"))
            r = np.random.default_rng(SEED + 9)
            nb = min(len(bg), 5000 if quick else 20000)
            out[tf] = [bg[i] for i in np.sort(r.choice(len(bg), nb, replace=False))]
        D["selex"] = out
    return D["selex"]


def load_msa():
    """Cleaned MSAs and their AliSim phylogeny nulls from validation/msa_phylo.py's cache; a
    missing tree or null is built there with msa_phylo's deterministic settings (single-threaded
    FastTree, one-thread AliSim, msa_phylo's default seed), so the same files come out of an
    empty cache."""
    import msa_phylo
    if "msa" not in D:
        msa_phylo.CACHE_DIR = MSA_PHYLO_CACHE[0]
        man = msa_phylo.read_manifest()
        files = [fam + ".a3m" for fam in MSA_FAMS]
        msa_phylo.build_trees([msa_phylo.prepare_clean(f, man, False, MSA_PHYLO_SEED)[-1]
                               for f in files], MSA_PHYLO_JOBS[0], log)
        out = {}
        for fam, fname in zip(MSA_FAMS, files):
            nl = msa_phylo.phylo_null(fname, man, False, MSA_PHYLO_SEED, 3, log)
            work = os.path.dirname(nl["tree"])
            fa = os.path.join(work, "clean.fa")
            n = sum(1 for line in open(fa) if line.startswith(">"))
            C = msa_phylo.read_fasta(fa, n)
            gap = msa_phylo.aa_codes(C) < 0
            nulls = []
            for sp in nl["sims"]:
                B = msa_phylo.read_fasta(sp, n).copy()
                B[gap] = b"-"
                nulls.append(B)
            A = np.load(os.path.join(MSA_PHYLO_CACHE[0], f"a3m_{fam}.npy"))
            out[fam] = dict(C=C, nulls=nulls, raw=A, phylo_files=nl["info"]["phylo_files"])
        D["msa"] = out
    return D["msa"]


def load_epistasis():
    if "epi" not in D:
        def rows(path):
            with open(path) as f:
                r = csv.reader(f)
                head = next(r)
                return head, list(r)
        h, R = rows(os.path.join(EPI, "ch65", "CH65.csv"))
        ch65 = np.array([[int(c) for c in r[h.index("variant")]] for r in R], np.uint8)
        h, R = rows(os.path.join(EPI, "eqfp611", "Poelwijk2019.csv"))
        pc = [i for i, c in enumerate(h) if c.startswith("pos")]
        eq = np.array([[int(r[i]) for i in pc] for r in R], np.uint8)
        h, R = rows(os.path.join(EPI, "tetrahymena", "Soo2021_30C.csv"))
        seqs = [r[h.index("sequences")] for r in R]
        te = np.frombuffer("".join(seqs).encode(), dtype="S1").reshape(len(seqs), -1)
        D["epi"] = dict(CH65=ch65, eqFP611=eq, Tetrahymena_30C=te)
    return D["epi"]


def load_hgdp():
    if "hgdp" not in D:
        z = np.load(os.path.join(CACHE_DIR, "hgdp_missing_slice_2000.npz"))
        D["hgdp"] = z["codes"].astype(np.int8)
    return D["hgdp"]


# =======================================================================================
# Designs: build(key, k, s) -> (ds, targets, twin kwargs, info)
# =======================================================================================
def _random_valid(ds, rng, n, k, c=1):
    v = np.flatnonzero(np.asarray(ds.col_valid) != 0)
    if c > 1:
        # one valid channel per locus, distinct loci
        loci = np.unique(v // c)
        T = []
        for _ in range(n):
            ll = np.sort(rng.choice(loci, k, replace=False))
            T.append([rng.choice(v[v // c == x]) for x in ll])
        return np.asarray(T, np.int64)
    return np.array([np.sort(rng.choice(v, k, replace=False)) for _ in range(n)], np.int64)


def _identifiable(ds, T):
    from hgsse._native import core
    T = np.ascontiguousarray(T, np.int64)
    return np.asarray(core().annotate_columns(ds.bits, T, False, 0)["unidentifiable"]) == 0


def _draw(ds, gen, n, rng, rounds=200):
    valid = np.asarray(ds.col_valid) != 0
    out, got = [], 0
    for _ in range(rounds):
        T = gen(rng, max(4 * n, 64))
        T = T[valid[T].all(axis=1)]
        if T.size:
            T = T[_identifiable(ds, T)]
        out.append(T)
        got += T.shape[0]
        if got >= n:
            break
    return np.concatenate(out)[:n]


def _seg_design(H, n1, n2, S, k, rng, min_maf, n_t):
    import twins as tw
    a = int(rng.integers(0, n1 - S))
    b = int(rng.integers(0, n2 - S))
    X = np.ascontiguousarray(np.concatenate(
        [H[:, a:a + S], np.zeros((H.shape[0], PAD), np.uint8), H[:, n1 + b:n1 + b + S]], axis=1))
    ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=min_maf,
                                  compact=False)
    T = _draw(ds, tw.gen_cross(S, S, k, pad=PAD), n_t, rng)
    valid = np.asarray(ds.col_valid) != 0
    info = dict(L_data=2 * S, valid_share=float((valid[:S].sum() + valid[S + PAD:].sum()) / (2 * S)))
    return ds, T, dict(blocks=tw.CROSS_BLOCKS[k], block_shift="independent"), info


def build(key, k, s):
    rng = rng_for(key, k, s)
    p = DESIGNS[key]
    kind, n_t = p["kind"], p.get("n_targets", 40)
    if kind == "g1k_seg":
        import twins as tw
        hd = D["human"]
        H = hd["H"][tw.human_mask(hd, p["sub"])]
        return _seg_design(H, hd["n1"], hd["n2"], p["S"], k, rng, p["min_maf"], n_t)
    if kind == "coal_seg":
        sim = D["sim"]
        H = sim["H"][sim["hap_pop"] == "EUR"]
        return _seg_design(H, sim["n1"], H.shape[1] - sim["n1"], p["S"], k, rng, p["min_maf"],
                           n_t)
    if kind == "yeast_cross":
        import twins as tw
        Xl, mol, segs, lom = D["yeast_layout"]
        ds = hgsse.Dataset.from_numpy(Xl, alphabet="binary", reduction="native", min_maf=0.05,
                                      compact=False)
        T = _draw(ds, tw.gen_yeast_cross(segs, k), n_t, rng)
        valid = np.asarray(ds.col_valid) != 0
        return ds, T, dict(blocks=(1,) * k, block_shift="independent"), dict(
            L_data=int((mol >= 0).sum()), valid_share=float(valid[mol >= 0].mean()))
    if kind == "selex_bg":
        import twins as tw
        reads = D["selex"][p["tf"]]
        ds = hgsse.Dataset.from_numpy(reads, alphabet="DNA", reduction="onehot", missing="major",
                                      min_maf=0.05, compact=False)
        T = _draw(ds, tw.gen_window([(0, ds.L)], k, 6, c=ds.c), n_t, rng)
        v = (np.asarray(ds.col_valid) != 0).reshape(ds.L, ds.c)
        return ds, T, dict(blocks=(k,)), dict(L_data=int(ds.L),
                                              valid_share=float(v.any(axis=1).mean()))
    if kind in ("msa_null", "msa_real", "msa_raw"):
        md = D["msa"][p["fam"]]
        if kind == "msa_null":
            A = md["nulls"][s % 3]
        elif kind == "msa_real":
            A = md["C"]
        else:
            A = md["raw"]
            if A.shape[0] > 5000:
                A = A[np.sort(rng_for("rawrows", p["fam"]).choice(A.shape[0], 5000, replace=False))]
        ds = hgsse.Dataset.from_numpy(A, alphabet="protein", reduction="major_minor",
                                      missing="major", min_maf=0.05, compact=False)
        T = _draw(ds, lambda r, m: _random_valid(ds, r, m, k), n_t, rng)
        return ds, T, {}, dict(L_data=int(ds.L),
                               valid_share=float((np.asarray(ds.col_valid) != 0).mean()))
    if kind == "epi":
        X = D["epi"][p["lib"]]
        Xb = X[rng.integers(0, X.shape[0], X.shape[0])]          # multinomial resample: null
        if Xb.dtype.kind == "S":
            ds = hgsse.Dataset.from_numpy(Xb, alphabet="DNA", reduction="onehot", min_maf=0.05,
                                          compact=False)
            c = ds.c
        else:
            ds = hgsse.Dataset.from_numpy(Xb, alphabet="binary", reduction="native",
                                          min_maf=0.05, compact=False)
            c = 1
        T = _draw(ds, lambda r, m: _random_valid(ds, r, m, k, c), n_t, rng)
        v = (np.asarray(ds.col_valid) != 0).reshape(ds.L, c)
        return ds, T, {}, dict(L_data=int(ds.L), valid_share=float(v.any(axis=1).mean()))
    if kind == "hgdp_shuffled":
        import hgdp_missing
        codes = hgdp_missing.shuffle_observed(D["hgdp"], rng)
        ds = hgsse.Dataset.from_numpy(codes, alphabet="binary", reduction="native", min_maf=0.05,
                                      missing="drop_site", max_missing=p["max_missing"],
                                      compact=False)
        import twins as tw
        T = _draw(ds, tw.gen_window([(0, ds.L)], k, 30), n_t, rng)
        return ds, T, {}, dict(L_data=int(ds.L),
                               valid_share=float((np.asarray(ds.col_valid) != 0).mean()))
    raise KeyError(key)


# Every design: kind, registry section, what makes it a null (None = not a null), loader.
DESIGNS = {}


def _add(key, **kw):
    DESIGNS[key] = kw


for _sub in ("EUR_F", "AFR_F"):
    for _S in (100, 300):
        _add(f"g1k_{_sub}_seg{_S}", kind="g1k_seg", sub=_sub, S=_S, min_maf=0.05,
             registry="1.1 + 1.2", null="cross-chromosome tuples, one ancestry (founders)",
             label=f"1000G {_sub[:3]} founders, chr21 x chr22 segments of {_S} SNPs, min_maf 0.05",
             load="human")
for _S in (100, 300):
    _add(f"coal_EUR_seg{_S}", kind="coal_seg", S=_S, min_maf=0.05, registry="1.4",
         null="cross-chromosome tuples, neutral simulation",
         label=f"coalescent OOA EUR, chrA x chrB segments of {_S} SNPs, min_maf 0.05", load="sim")
_add("yeast_cross", kind="yeast_cross", registry="2.1", n_targets=200,
     null="cross-chromosome tuples (twins.py Q1 layout), pure defaults",
     label="yeast BYxRM all segregants, k chromosomes", load="yeast")
for _tf in SELEX_TFS:
    _add(f"selex_bg_{_tf.split('_')[0]}", kind="selex_bg", tf=_tf, registry="4.1", n_targets=50,
         null="background (unselected) reads, window(k, 6) targets, pure defaults",
         label=f"HT-SELEX {_tf} background reads, onehot", load="selex")
for _fam in MSA_FAMS:
    _f = _fam.replace("fs_fam_", "")
    _add(f"msa_null_{_f}", kind="msa_null", fam=_fam, registry="3.1 + 3.3",
         null="AliSim phylogeny null (LG+C20+Gamma(alpha), spelled LG+G4{alpha}+C20, down the FastTree tree, real gap pattern)",
         label=f"{_f} cleaned MSA, phylogeny null replicates 1-3", load="msa")
    _add(f"msa_real_{_f}", kind="msa_real", fam=_fam, registry="3.1", null=None,
         label=f"{_f} cleaned MSA (real; not a null)", load="msa")
    _add(f"msa_raw_{_f}", kind="msa_raw", fam=_fam, registry="3.1", null=None, survey_only=True,
         label=f"{_f} raw gapped a3m (5,000 rows; real; not a null)", load="msa")
for _lib in ("CH65", "eqFP611", "Tetrahymena_30C"):
    _add(f"epi_{_lib}", kind="epi", lib=_lib, registry="5.1",
         null="complete library resampled with replacement",
         label=f"{_lib} complete library, multinomial resample", load="epi")
for _mm in (0.1, 0.3):
    _add(f"hgdp_shuffled_drop{_mm}", kind="hgdp_shuffled", max_missing=_mm, registry="1.3",
         null="values permuted within each site (keeps frequency and missingness)",
         label=f"HGDP chr21 carriers, missing='drop_site' max_missing {_mm}, shuffled",
         load="hgdp", n_targets=100)


def load_for(keys, quick):
    need = {DESIGNS[k]["load"] for k in keys}
    t0 = time.time()
    for nm, fn in (("human", load_human), ("sim", load_sim), ("yeast", load_yeast),
                   ("selex", lambda: load_selex(quick)), ("msa", load_msa),
                   ("epi", load_epistasis), ("hgdp", load_hgdp)):
        if nm in need:
            fn()
    log(f"data loaded ({', '.join(sorted(need))}) in {time.time() - t0:.1f} s")


# =======================================================================================
# Survey and null runs
# =======================================================================================
def run_set(job):
    key, k, s, arms = job
    warnings.simplefilter("ignore")
    try:
        ds, T, kw, info = build(key, k, s)
    except Exception as e:  # noqa: BLE001
        return dict(error=repr(e))
    info["M"] = int(ds.M)
    out = dict(info=info, n_targets=int(T.shape[0]))
    if T.shape[0] == 0:
        return out
    for arm, widen in arms:
        kk = dict(kw)
        if widen is not None:
            kk["widen"] = widen
        tr = twins(ds, T, seed=1000 * k + s, **kk)
        out[arm] = one(tr, ds)
    return out


def run_design(pool, key, k, n_sets, arms, s0=0):
    t0 = time.time()
    rows = pool.map(run_set, [(key, k, s, arms) for s in range(s0, s0 + n_sets)], chunksize=1)
    errs = [r["error"] for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    info = rows[0]["info"] if rows else {}
    rec = dict(design=key, label=DESIGNS[key]["label"], registry=DESIGNS[key]["registry"],
               null=DESIGNS[key]["null"], k=k, n_targets=DESIGNS[key].get("n_targets", 40),
               L_data=info.get("L_data"), M=info.get("M"),
               valid_share=float(np.mean([r["info"]["valid_share"] for r in rows])) if rows else None,
               errors=errs[:3], n_errors=len(errs),
               arms={a: summarise(rows, a) for a, _ in arms}, first_set=s0,
               seconds=round(time.time() - t0, 1))
    return rec


def survey(pool, args):
    out = []
    n = 4 if args.quick else args.survey_sets
    for key in DESIGNS:
        rec = run_design(pool, key, 3, n, (("defaults", None),))
        a = rec["arms"]["defaults"]
        rec["testable"] = bool(a.get("eff", 0.0) >= TESTABLE_MIN)
        out.append(rec)
        log(f"[survey] {key:28s} L {rec['L_data']} valid {rec['valid_share'] or 0:.2f} "
            f"found {a.get('found', float('nan')):.2f} at-tol {a.get('at_tol', 0):.3f} "
            f"eff {a.get('eff', 0):.3f} -> {'TESTABLE' if rec['testable'] else 'cannot test'} "
            f"({rec['seconds']} s){' ERR ' + str(rec['errors']) if rec['n_errors'] else ''}")
    return out


def nulls(pool, args, surv):
    out = []
    n = args.quick_sets if args.quick else args.n_sets
    keys = [r["design"] for r in surv if r["testable"]
            and not DESIGNS[r["design"]].get("survey_only")]
    for key in keys:
        for k in (3, 2):
            rec = run_design(pool, key, k, n, ARMS[k])
            rec["gated"] = DESIGNS[key]["null"] is not None
            out.append(rec)
            a, b = (rec["arms"][x] for x, _ in ARMS[k])
            log(f"[null] {key:28s} k={k} {ARMS[k][0][0]} z {a.get('z_mean', float('nan')):+.3f} "
                f"rej {a.get('rej')}/{a.get('n_sets_with_z')} found {a['found']:.2f} eff "
                f"{a['eff']:.2f} {a.get('status')} | {ARMS[k][1][0]} z "
                f"{b.get('z_mean', float('nan')):+.3f} rej {b.get('rej')}/{b.get('n_sets_with_z')} "
                f"found {b['found']:.2f} eff {b['eff']:.2f} {b.get('status')} ({rec['seconds']} s)")
    return out


def confirm(pool, args, nl):
    """Gated designs where an arm failed at n_sets: re-run both arms on n_confirm further,
    disjoint sets (set indices from CONFIRM_S0), decided before looking at which arm failed."""
    out = []
    n = args.quick_sets if args.quick else args.n_confirm
    for r in nl:
        if not r.get("gated") or all(a["gate"] for a in r["arms"].values()):
            continue
        k = r["k"]
        rec = run_design(pool, r["design"], k, n, ARMS[k], s0=CONFIRM_S0)
        rec["gated"] = True
        out.append(rec)
        a, b = (rec["arms"][x] for x, _ in ARMS[k])
        log(f"[confirm] {r['design']:28s} k={k} {ARMS[k][0][0]} z {a.get('z_mean', float('nan')):+.3f}"
            f" sd {a.get('z_sd', float('nan')):.3f} rej {a.get('rej')}/{a.get('n_sets_with_z')} "
            f"{a.get('binom95')} {a.get('status')} | {ARMS[k][1][0]} z "
            f"{b.get('z_mean', float('nan')):+.3f} sd {b.get('z_sd', float('nan')):.3f} rej "
            f"{b.get('rej')}/{b.get('n_sets_with_z')} {b.get('status')} ({rec['seconds']} s)")
    return out


# =======================================================================================
# Evidence: tolerance use in the k = 3 calibrations already on record
# =======================================================================================
def ev_synth_set(job):
    import repro_twins_nearest as rn
    fn, kw, s = job
    warnings.simplefilter("ignore")
    ds, T, tk = rn.FNS[fn](s, **kw)
    tr = cal.twin_background(ds, T, units="loci", seed=s, search="staged", **rn.QUIET, **tk)
    return dict(staged=one(tr, ds))


def evidence_synth(pool, args):
    import repro_twins_nearest as rn
    stored = {}
    p = os.path.join(RESULTS, "twins_nearest_synth.json")
    if os.path.exists(p):
        with open(p) as f:
            stored = {r["design"]: r["staged"] for r in json.load(f)["gate1"]}
    out = []
    n = 10 if args.quick else 200
    for name, fn, kw in rn.gate1_designs():
        if kw.get("k") != 3:
            continue
        t0 = time.time()
        rows = pool.map(ev_synth_set, [(fn, kw, s) for s in range(n)], chunksize=1)
        rec = dict(design=name, source="validation/repro/repro_twins_nearest.py (staged arm)",
                   **summarise(rows, "staged"), seconds=round(time.time() - t0, 1))
        st = stored.get(name)
        if st and not args.quick:
            rec["stored_z_mean"] = st.get("z_mean")
            rec["stored_rej"] = st.get("rej")
            rec["reproduces_stored"] = bool(st.get("rej") == rec.get("rej") and
                                            abs(st.get("z_mean", 9) - rec.get("z_mean", 0)) < 1e-6)
        out.append(rec)
        log(f"[E synth] {name:34s} z {rec.get('z_mean', float('nan')):+.3f} rej {rec.get('rej')}/"
            f"{rec.get('n_sets_with_z')} found {rec['found']:.2f} at-tol {rec['at_tol']:.3f} eff "
            f"{rec['eff']:.3f} {'pass' if rec['gate'] else 'FAIL'} "
            f"repro {rec.get('reproduces_stored')} ({rec['seconds']} s)")
    return out


def evidence_q1(args):
    """The k = 3 rows of validation/twins.py Q1 (same seeds, targets and settings)."""
    import twins as tw
    from hgsse import samples as hs
    from hgsse.strata import SampleStrata
    stored = {}
    p = os.path.join(RESULTS, "twins.json")
    if os.path.exists(p):
        with open(p) as f:
            for r in json.load(f)["q1"]:
                if r["k"] == 3:
                    stored[(r["regime"], r.get("variant"))] = r["z_rank"]
    hd = load_human()
    q = args.quick
    ns, nt = (10, 100) if q else (500, 200)
    rows = []

    def run(regime, variant, ds, gen, seed, n_sets, kw, strata=None):
        rng = np.random.default_rng(seed)
        res = []
        t0 = time.time()
        for s in range(n_sets):
            T = tw.draw_identifiable(ds, gen, nt, rng, strata)
            k2 = dict(kw)
            if strata is not None:
                k2["strata"] = strata
            tr = tw.tb(ds, T, 8, seed=seed * 1000 + s, **k2)
            res.append(dict(a=one(tr, ds)))
        rec = dict(regime=regime, variant=variant, n_targets=nt,
                   **summarise(res, "a"), seconds=round(time.time() - t0, 1))
        st = stored.get((regime, variant))
        if st and not q:
            rec["stored_z_mean"] = st.get("mean")
            rec["stored_rej"] = st.get("rej05")
        rows.append(rec)
        log(f"[E q1] {regime:28s} {variant:12s} z {rec.get('z_mean', float('nan')):+.3f} rej "
            f"{rec.get('rej')}/{rec.get('n_sets_with_z')} (stored {rec.get('stored_z_mean')}, "
            f"{rec.get('stored_rej')}) found {rec['found']:.2f} at-tol {rec['at_tol']:.3f} eff "
            f"{rec['eff']:.3f} ({rec['seconds']} s)")

    k = 3
    for sub in ("EUR_F", "AFR_F"):
        ds = tw.dset(tw.pad_chr(hd["H"][tw.human_mask(hd, sub)], hd["n1"]))
        run(f"human_{sub}_cross", "default", ds, tw.gen_cross(hd["n1"], hd["n2"], k), 11 + k, ns,
            dict(blocks=tw.CROSS_BLOCKS[k], block_shift="independent"))
    m = tw.human_mask(hd, "FOUNDERS")
    ds = tw.dset(tw.pad_chr(hd["H"][m], hd["n1"]))
    ss = SampleStrata.from_labels(hd["super"][m], ds.bits, n_threads=args.threads)
    for name, st in (("none", None), ("super", ss)):
        run("human_FOUNDERS_cross", f"strata={name}", ds, tw.gen_cross(hd["n1"], hd["n2"], k),
            31 + k, ns // 2, dict(blocks=tw.CROSS_BLOCKS[k], block_shift="independent"), st)
    ds = tw.dset(tw.pad_chr(hd["H"][tw.human_mask(hd, "EUR_F")], hd["n1"]))
    segs = [(0, hd["n1"]), (hd["n1"] + tw.PAD, hd["n2"])]
    run("human_EUR_F_window", "window W=30", ds, tw.gen_window(segs, 3, 30), 41, ns // 2,
        dict(blocks=(3,), block_shift="joint"))
    sim = load_sim()
    Xs = sim["H"][sim["hap_pop"] == "EUR"]
    dss = tw.dset(tw.pad_chr(Xs, sim["n1"]))
    segs = [(0, sim["n1"]), (sim["n1"] + tw.PAD, Xs.shape[1] - sim["n1"])]
    run("sim_OOA_EUR_window", "window W=30", dss, tw.gen_window(segs, 3, 30), 42, ns // 2,
        dict(blocks=(3,), block_shift="joint"))
    yd = load_yeast()
    Xl, mol, segs, lom = D["yeast_layout"]
    one_m = np.zeros(Xl.shape[0], bool)
    one_m[hs.one_per_group(yd["family"], seed=0)] = True
    for sub, msk in (("all", np.ones(Xl.shape[0], bool)), ("one_per_tetrad", one_m)):
        ds = tw.dset(Xl[msk], min_maf=0.05)
        run(f"yeast_{sub}_cross", "default", ds, tw.gen_yeast_cross(segs, k), 51 + k, ns,
            dict(blocks=(1,) * k, block_shift="independent", max_shift=tw.YEAST_MAX_SHIFT))

    class _A:
        seed = 0
        quick = q
    sel = tw.selex_load(tw.SELEX_TFS, _A)
    for tf in tw.SELEX_TFS:
        ds = hgsse.Dataset.from_numpy(sel[tf]["bg_sub"], alphabet="DNA", reduction="onehot",
                                      missing="major", min_maf=0.05, compact=False)
        run(f"selex_bg_{tf.split('_')[0]}", "default", ds,
            tw.gen_window([(0, ds.L)], k, 6, c=ds.c), 61 + k, ns,
            dict(blocks=(k,), block_shift="joint", exclude_targets=False, max_shift=int(ds.L)))
    return rows


def evidence_hivdb():
    p = os.path.join(RESULTS, "hivdb_twins.json")
    with open(p) as f:
        d = json.load(f)
    out = []
    for r in d["null_calibration"]:
        if r["arm"] in ("defaults", "shift_only") and r["k"] in (2, 3):
            lo, hi = r["binom95_count_range"]
            out.append(dict(dataset=r["dataset"], k=r["k"], mode=r["mode"], arm=r["arm"],
                            n_sets=r["n_sets_valid"], n_targets=r["n_targets_per_set"],
                            found=r["mean_n_found"], at_tol=r["widen_tol_frac"],
                            z_mean=r["z_rank_mean"], rej=r["n_rej_5pct_rank"], binom95=[lo, hi],
                            rej_frac=r["rej_5pct_rank_onesided"],
                            gate=bool(lo <= r["n_rej_5pct_rank"] <= hi
                                      and abs(r["z_rank_mean"]) <= 0.15),
                            inside_binom95=not r["outside_binom95"]))
    return dict(source="validation/results/hivdb_twins.json null_calibration[] (stored; "
                       "generated by validation/hivdb_twins.py in another session)",
                git_commit=d.get("git_commit"), rows=out)


# =======================================================================================
# Main
# =======================================================================================
def provenance():
    def git(*a):
        try:
            return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except Exception:  # pragma: no cover
            return None
    return dict(git_head=git("rev-parse", "HEAD"),
                engine_tree_dirty=bool(git("status", "--porcelain", "--", "python", "src")),
                hgsse_version=hgsse.__version__, numpy=np.__version__)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n-sets", type=int, default=200)
    ap.add_argument("--quick-sets", type=int, default=20)
    ap.add_argument("--survey-sets", type=int, default=20)
    ap.add_argument("--n-confirm", type=int, default=1000)
    ap.add_argument("--only", default=None, help="comma list of sections: e_synth,e_q1,survey,null,confirm")
    ap.add_argument("--designs", default=None, help="comma list of design keys (survey / null)")
    ap.add_argument("--md-only", action="store_true")
    ap.add_argument("--msa-phylo-cache", default=MSA_PHYLO_CACHE[0],
                    help="validation/msa_phylo.py's cache (MSA phylogeny nulls; built there if "
                         "missing; default %(default)s)")
    ap.add_argument("--phylo-jobs", type=int, default=MSA_PHYLO_JOBS[0],
                    help="FastTree trees built in parallel on a cache miss, one thread each")
    args = ap.parse_args(argv)
    MSA_PHYLO_CACHE[0] = os.path.abspath(args.msa_phylo_cache)
    MSA_PHYLO_JOBS[0] = args.phylo_jobs
    stem = os.path.join(RESULTS, "twins_k3_exception" + (".quick" if args.quick else ""))
    if args.md_only:
        with open(stem + ".json") as f:
            write_md(json.load(f), stem + ".md")
        return
    order = {d: i for i, d in enumerate(DESIGNS)}
    if args.designs:
        keep = set(args.designs.split(","))
        for key in list(DESIGNS):
            if key not in keep:
                DESIGNS.pop(key)
    secs = ["e_synth", "e_q1", "survey", "null", "confirm"]
    if args.only:
        secs = [s for s in secs if s in args.only.split(",")]
    out = {}
    if os.path.exists(stem + ".json") and (args.only or args.designs):
        with open(stem + ".json") as f:
            out = json.load(f)
    T0 = time.time()
    timing = dict(out.get("meta", {}).get("section_seconds", {}))
    out["e_hivdb"] = evidence_hivdb()
    # data first, then fork the workers, then any threaded native work in this process
    # (forking after OpenMP has started can hang the workers)
    load_for([k for k in DESIGNS] if {"survey", "null", "confirm"} & set(secs) else [],
             args.quick)
    with Pool(args.workers) as pool:
        if "e_q1" in secs:
            t0 = time.time()
            out["e_q1"] = evidence_q1(args)
            timing["e_q1"] = round(time.time() - t0, 1)
            _write(out, stem, args, timing, T0)
        if "e_synth" in secs:
            t0 = time.time()
            out["e_synth"] = evidence_synth(pool, args)
            timing["e_synth"] = round(time.time() - t0, 1)
            _write(out, stem, args, timing, T0)
        if "survey" in secs:
            t0 = time.time()
            surv = survey(pool, args)
            if args.designs and out.get("survey"):
                old = {r["design"]: r for r in out["survey"]}
                old.update({r["design"]: r for r in surv})
                surv = list(old.values())
            out["survey"] = surv
            timing["survey"] = round(time.time() - t0, 1)
            _write(out, stem, args, timing, T0)
        if "null" in secs:
            t0 = time.time()
            surv = [r for r in out.get("survey", []) if r["design"] in DESIGNS]
            nl = nulls(pool, args, surv)
            if args.designs and out.get("null"):
                nl = [r for r in out["null"] if r["design"] not in DESIGNS] + nl
                nl.sort(key=lambda r: (order.get(r["design"], len(order)), -r["k"]))
            out["null"] = nl
            timing["null"] = round(time.time() - t0, 1)
            _write(out, stem, args, timing, T0)
        if "confirm" in secs:
            t0 = time.time()
            nl = [r for r in out.get("null", []) if r["design"] in DESIGNS]
            cf = confirm(pool, args, nl)
            if args.designs and out.get("confirm"):
                # the re-run designs replace all their old confirm records (a design that now
                # passes at n_sets has none); the rest keep theirs, in the registry order
                cf = [r for r in out["confirm"] if r["design"] not in DESIGNS] + cf
                cf.sort(key=lambda r: (order.get(r["design"], len(order)), -r["k"]))
            out["confirm"] = cf
            timing["confirm"] = round(time.time() - t0, 1)
    _write(out, stem, args, timing, T0)
    log(f"wrote {stem}.json and {stem}.md in {time.time() - T0:.1f} s")


def _write(out, stem, args, timing, T0):
    out["meta"] = dict(regime="twins_k3_exception", script="validation/twins_k3_exception.py",
                       argv=sys.argv[1:], quick=args.quick, seed=SEED, maf_tol=MAF_TOL,
                       n_sets=args.quick_sets if args.quick else args.n_sets,
                       n_confirm=args.quick_sets if args.quick else args.n_confirm,
                       confirm_first_set=CONFIRM_S0,
                       survey_sets=4 if args.quick else args.survey_sets,
                       testable_min_effective_share=TESTABLE_MIN, pad=PAD,
                       arms={str(k): [[a, None if w is None else [list(x) for x in w]]
                                      for a, w in v] for k, v in ARMS.items()},
                       criterion="z_rank mean within +-0.15 and #(p_rank < 0.05) inside the "
                                 "exact binomial 95% range",
                       msa_phylo_files=({f: v["phylo_files"] for f, v in D["msa"].items()}
                                        if "msa" in D else out.get("meta", {}).get("msa_phylo_files")),
                       section_seconds=timing, sum_section_seconds=round(sum(timing.values()), 1),
                       total_seconds_this_invocation=round(time.time() - T0, 1),
                       provenance=provenance())
    clean = cal._clean_json(out)
    os.makedirs(RESULTS, exist_ok=True)
    with open(stem + ".json", "w") as f:
        json.dump(clean, f, indent=1)
    try:
        write_md(clean, stem + ".md")
    except Exception as e:  # the JSON is the record
        log(f"write_md failed: {e!r}")


# =======================================================================================
# Write-up (every number read from the JSON)
# =======================================================================================
def _f(x, nd=2, sign=False):
    if x is None:
        return "–"
    try:
        if not np.isfinite(x):
            return "–"
    except TypeError:
        return str(x)
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _pc(x, nd=0):
    return "–" if x is None else f"{100 * x:.{nd}f}%"


def _rej(a):
    if a.get("rej") is None:
        return "–"
    lo, hi = a["binom95"]
    return f"{a['rej']}/{a['n_sets_with_z']} [{lo}–{hi}]"


def _ok(a):
    if a.get("rej") is None:
        return "–"
    return "pass" if a["gate"] else f"**FAIL ({a.get('status')})**"


def table(head, rows):
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s + "\n"


def evidence_rows(out):
    """One row per k = 3 defaults calibration on record: (group, design, n sets, at tol,
    effective, found, z mean, rejections, gate, exercises)."""
    rows = []
    for r in out.get("e_hivdb", {}).get("rows", []):
        if r["k"] == 3 and r["arm"] == "defaults":
            rows.append(dict(group="HIVdb (real, stored)", design=f"{r['dataset']} {r['mode']}",
                             n_sets=r["n_sets"], at_tol=r["at_tol"], eff=None, found=r["found"],
                             z_mean=r["z_mean"], rej=r["rej"], n=r["n_sets"],
                             binom95=r["binom95"], gate=r["gate"]))
    for r in out.get("e_q1", []):
        rows.append(dict(group="twins.py Q1 (real)", design=f"{r['regime']} {r['variant']}",
                         n_sets=r["n_sets"], at_tol=r["at_tol"], eff=r["eff"], found=r["found"],
                         z_mean=r.get("z_mean"), rej=r.get("rej"), n=r.get("n_sets_with_z"),
                         binom95=r.get("binom95"), gate=r["gate"]))
    for r in out.get("e_synth", []):
        rows.append(dict(group="synthetic (repro_twins_nearest staged)", design=r["design"],
                         n_sets=r["n_sets"], at_tol=r["at_tol"], eff=r["eff"], found=r["found"],
                         z_mean=r.get("z_mean"), rej=r.get("rej"), n=r.get("n_sets_with_z"),
                         binom95=r.get("binom95"), gate=r["gate"]))
    for r in final_rows(out):
        if r["k"] == 3:
            a = r["arms"]["defaults"]
            grp = ("this script (confirmation run)" if r.get("first_set") else
                   "this script (null)")
            rows.append(dict(group=grp, design=r["design"],
                             n_sets=a["n_sets"], at_tol=a["at_tol"], eff=a["eff"],
                             found=a["found"], z_mean=a.get("z_mean"), rej=a.get("rej"),
                             n=a.get("n_sets_with_z"), binom95=a.get("binom95"), gate=a["gate"]))
    for r in rows:
        share = r["eff"] if r["eff"] is not None else r["at_tol"]
        r["exercises"] = bool(share >= TESTABLE_MIN)
    return rows


def final_rows(out):
    """Gated (design, k) records, the confirmation run replacing the 200-set one where it
    exists (both are kept in the JSON and the write-up)."""
    conf = {(r["design"], r["k"]): r for r in out.get("confirm", [])}
    return [conf.get((r["design"], r["k"]), r) for r in out.get("null", []) if r.get("gated")]


def verdict(out):
    """Per order: gated designs where the loosened arm fails (and how), where the tight arm
    fails, and where the loosened arm fails while the tight arm passes on the same targets."""
    res = {}
    for k in (3, 2):
        loose_arm = "defaults" if k == 3 else "k2_tail"
        tight_arm = "shift_only" if k == 3 else "defaults"
        v = dict(designs=0, loose_fail=[], tight_fail=[], against=[], anti=[], cons=[],
                 dz=[])
        for r in final_rows(out):
            if r["k"] != k:
                continue
            lo, ti = r["arms"][loose_arm], r["arms"][tight_arm]
            if lo.get("eff", 0) < TESTABLE_MIN:
                continue           # the loosening was not used: says nothing
            v["designs"] += 1
            v["dz"].append([r["design"], lo.get("z_mean", np.nan) - ti.get("z_mean", np.nan),
                            lo.get("z_se")])
            if not lo["gate"]:
                v["loose_fail"].append(f"{r['design']} ({lo.get('status')})")
                if ti["gate"]:
                    v["against"].append(r["design"])
                    (v["anti"] if lo.get("status") == "high" else v["cons"]).append(r["design"])
            if not ti["gate"]:
                v["tight_fail"].append(f"{r['design']} ({ti.get('status')})")
        res[k] = v
    return res


def _arm_row(r):
    (a1, _), (a2, _) = ARMS[r["k"]]
    A, B = r["arms"][a1], r["arms"][a2]
    loose, tight = (A, B) if r["k"] == 3 else (B, A)
    dz = (loose.get("z_mean", np.nan) - tight.get("z_mean", np.nan))
    return [r["design"], r["k"], "yes" if r.get("gated") else "not gated",
            f"{_f(A['found'])} / {_f(B['found'])}", f"{_pc(A['eff'])} / {_pc(B['eff'])}",
            f"{_f(A.get('z_mean'), 3, True)} / {_f(B.get('z_mean'), 3, True)}",
            f"{_f(A.get('z_sd'), 2)} / {_f(B.get('z_sd'), 2)}",
            f"{_rej(A)} / {_rej(B)}", f"{_ok(A)} / {_ok(B)}",
            f"{_f(dz, 3, True)} ± {_f(loose.get('z_se'), 3)}"]


ARM_HEAD = ["design", "k", "gated", "twins: arm 1 / arm 2", "effective share", "z_rank mean",
            "z_rank sd", "5% rej [range]", "gate", "Δz loosened − tight ± SE"]


def _limits_counts(out):
    sl = [r for r in out.get("e_synth", []) if r["design"].startswith("slow-LD")]
    hv = [r for r in out.get("e_hivdb", {}).get("rows", []) if r["k"] == 3]
    txt = ""
    if sl:
        txt += ("- `params[\"n_widen_tol\"]` also counts targets that are not used in the "
                "aggregate (unidentifiable targets still get twins drawn): on the slowly decaying "
                f"synthetic LD chains {_pc(min(r['at_tol'] for r in sl))}–"
                f"{_pc(max(r['at_tol'] for r in sl))} of targets sit at a tolerance level but at "
                f"most {_pc(max(r['eff'] for r in sl), 1)} of the used ones have a twin outside "
                "`maf_tol`. The effective share is the one that matters for the aggregate p; "
                "the slow-LD failures (z_rank "
                + " / ".join(_f(r.get("z_mean"), 2, True) for r in sl if not r["gate"])
                + ") are therefore not caused by the "
                "tolerance levels (the nearest-first search, which never loosens, fails the "
                "ρ 0.99 design as well, plan M10 log).\n")
    if hv:
        d = [r for r in hv if r["arm"] == "defaults"]
        so = [r for r in hv if r["arm"] == "shift_only"]
        txt += ("- HIVdb effective shares were not recorded by its script; its 'at tol' shares "
                f"are {_pc(min(r['at_tol'] for r in d))}–{_pc(max(r['at_tol'] for r in d))} "
                f"with {_f(min(r['found'] for r in d))}–{_f(max(r['found'] for r in d))} twins "
                f"found, against {_f(min(r['found'] for r in so))}–"
                f"{_f(max(r['found'] for r in so))} under shift-only, so most of its used "
                "targets do use the loosened match.\n")
    return txt


def write_md(out, path):
    m = out.get("meta", {})
    L = []
    w = L.append
    w("# k = 3 twins tolerance exception: evidence and further tests\n\n")
    w(f"Generated by `validation/twins_k3_exception.py` (quick {m.get('quick')}, seed "
      f"{m.get('seed')}, commit `{(m.get('provenance') or {}).get('git_head', '')[:9]}`). Every "
      "number below is read from the JSON. Plan §21.6.\n\n")
    w("Definitions. **at tol** = share of targets whose kept twins came from a tolerance level "
      "(`params[\"n_widen_tol\"]` / targets). **effective** = share of the used targets with at "
      f"least one twin whose MAF differs from the target's by more than `maf_tol` = {MAF_TOL} in "
      "some column (the loosening actually used). A row exercises the exception when its share "
      f"is at least {TESTABLE_MIN:.0%}. Gate per row: z_rank mean within ±0.15 and the number of "
      "sets with p_rank < 0.05 inside the exact binomial 95% range (in brackets).\n\n")

    ev = evidence_rows(out)
    w("## 1. Evidence: every k = 3 null calibration under defaults\n\n")
    w(table(["source", "design", "sets", "at tol", "effective", "twins / 8", "z_rank mean",
             "5% rej [range]", "gate", "exercises the exception"],
            [[r["group"], r["design"], r["n_sets"], _pc(r["at_tol"], 1),
              _pc(r["eff"], 1) if r["eff"] is not None else "–", _f(r["found"]),
              _f(r["z_mean"], 3, True),
              f"{r['rej']}/{r['n']} [{r['binom95'][0]}–{r['binom95'][1]}]"
              if r.get("rej") is not None else "–",
              "pass" if r["gate"] else "**FAIL**", "yes" if r["exercises"] else "no"]
             for r in ev]))
    ex = [r for r in ev if r["exercises"]]
    w(f"Rows that exercise the exception: {len(ex)} of {len(ev)}; of these "
      f"{sum(r['gate'] for r in ex)} pass. Rows that do not exercise it (share below "
      f"{TESTABLE_MIN:.0%}) say nothing about it: "
      + ", ".join(f"{r['group']}: {r['design']}" for r in ev if not r["exercises"]) + ".\n\n")
    fails = [r for r in ex if not r["gate"]]
    if fails:
        w("Failing rows that exercise the exception: "
          + "; ".join(f"{r['group']} {r['design']} (z {_f(r['z_mean'], 3, True)}, "
                      f"{r['rej']}/{r['n']})" for r in fails) + ".\n\n")
    hv = out.get("e_hivdb", {}).get("rows", [])
    if hv:
        w("HIVdb rows are read from the stored `hivdb_twins.json` (commit "
          f"`{out['e_hivdb'].get('git_commit')}`); there the effective share was not recorded. "
          "The same targets under shift-only widening (stored `shift_only` arm, k = 3): "
          + "; ".join(f"{r['dataset']} {r['mode']} z {_f(r['z_mean'], 3, True)} "
                      f"{r['rej']}/{r['n_sets']} twins {_f(r['found'])}"
                      for r in hv if r["k"] == 3 and r["arm"] == "shift_only") + ".\n\n")

    sv = out.get("survey", [])
    if sv:
        w("## 2. Which datasets can test the exception (survey, k = 3, pure defaults)\n\n")
        w(f"{m.get('survey_sets')} random target sets per design; HIVdb and GB1 excluded "
          "(another session). `L` = loci in the data (segments: both segments, without the "
          "padding); valid = share of loci with a valid column.\n\n")
        w(table(["design", "registry", "null", "L", "valid", "targets / set", "twins / 8",
                 "no twin", "at tol", "effective", "can test"],
                [[r["design"], r["registry"], r["null"] or "not a null (real data)",
                  r["L_data"], _pc(r["valid_share"]), r["n_targets"],
                  _f(r["arms"]["defaults"].get("found")), _pc(r["arms"]["defaults"].get("zero"), 1),
                  _pc(r["arms"]["defaults"].get("at_tol"), 1),
                  _pc(r["arms"]["defaults"].get("eff"), 1),
                  ("yes" if r["testable"] else "no")
                  + (" (survey only)" if r["testable"] and DESIGNS.get(r["design"], {})
                     .get("survey_only") else "")] for r in sv]))

    nl = out.get("null", [])
    if nl:
        w("## 3. Null calibration on the datasets that can test it\n\n")
        w(f"{m.get('n_sets')} target sets per design and order; the arms of one row use the same "
          "targets and seeds. k = 3: defaults (with the tolerance levels) against shift-only "
          "`widen=((2,1),(4,1),(8,1),(16,1))`. k = 2: defaults (shift only) against the opt-in "
          "tolerance tail `WIDEN_K2_TOLERANCE_TAIL`. Δz = mean z_rank of the loosened arm minus "
          "the other, with the SE of the loosened arm's mean. Rows marked 'not gated' are real "
          "data without a null construction.\n\n")
        w(table(ARM_HEAD, [_arm_row(r) for r in nl]))
        w("Arm 1 / arm 2: k = 3 defaults / shift-only; k = 2 defaults / tolerance tail.\n\n")
    cf = out.get("confirm", [])
    if cf:
        w("### Confirmation runs\n\n")
        w(f"Every gated design in which either arm failed at {m.get('n_sets')} sets was re-run "
          f"with {m.get('n_confirm')} further, disjoint sets (set indices from "
          f"{m.get('confirm_first_set')}); the rule was fixed before the runs. The verdict below "
          "uses these runs where they exist.\n\n")
        w(table(ARM_HEAD, [_arm_row(r) for r in cf]))
    if nl:
        v = verdict(out)
        w("## 4. Verdict\n\n")
        for k, what in ((3, "k = 3 tolerance levels (defaults) against shift-only"),
                        (2, "k = 2 tolerance tail against the k = 2 defaults")):
            x = v[k]
            w(f"- **{what}**: {x['designs']} gated designs where the loosening is used "
              f"(effective share ≥ {TESTABLE_MIN:.0%}). Loosened arm fails in "
              f"{len(x['loose_fail'])} ({', '.join(x['loose_fail']) or 'none'}); tight arm fails "
              f"in {len(x['tight_fail'])} ({', '.join(x['tight_fail']) or 'none'}). Loosened "
              f"fails while tight passes on the same targets: anti-conservative "
              f"{', '.join(x['anti']) or 'none'}; conservative {', '.join(x['cons']) or 'none'}. "
              "Δz (loosened − tight): "
              + ", ".join(f"{d} {_f(z, 2, True)}" for d, z, _ in x["dz"]) + ".\n")
        w("\n")
    w("## 5. Limits\n\n")
    w("- Real data are not guaranteed nulls. The gated rows use constructions under which target "
      "and twins are exchangeable (cross-chromosome tuples in one ancestry, phylogeny nulls with "
      "independent sites, within-site permutation); the cleaned alignments are reported without a "
      "gate, and only the difference between the arms on the same targets is read there. A "
      "difference there can also be power (more twins rank a real signal more precisely), not "
      "bias.\n"
      "- The 1000 Genomes and coalescent segments are short by construction (padding), to make "
      "targets run out of matched shifts as on short sequences; the data inside them are real "
      "(or simulated) haplotypes.\n"
      "- The phylogeny nulls (sites independent given the tree) and the HGDP permutation (no "
      "dependence at all) have no linkage between sites; the rows with real LD inside a block "
      "are the 1000 Genomes and coalescent segments.\n"
      + _limits_counts(out) +
      "- Each design is one set of data draws; the 95% binomial range admits one design in 20 "
      "outside by chance.\n")
    with open(path, "w") as f:
        f.write("".join(L))


if __name__ == "__main__":
    main()
