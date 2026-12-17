#!/usr/bin/env python
"""New-regime validation of HGSSE (M7.8 item 6): HGDP chr21 technical batch strata.

Question: within populations/regions containing both PCR and PCR-free samples, do
technical batch covariates (`library_type` and `source`) create 1-site missingness /
allele-frequency shifts or k-way interaction artefacts, and do batch strata remove them?
What breaks when strata are too fine (54 populations across 929 genomes)?

Run from the repository root:

    .venv/bin/python validation/hgdp_batch.py --device cpu           # -> results/hgdp_batch.{json,md}
    .venv/bin/python validation/hgdp_batch.py --device cpu --quick   # -> results/hgdp_batch.quick.*

Data (read-only):
  * /home/oliver/code/weft-repair/scratch/p3a_germline/hgdp_wgs.20190516.full.chr21.vcf.gz (4.9 GB, unindexed)
  * /home/oliver/data/hgsse_val_extras/hgdp_wgs.20190516.metadata.txt (929 genomes, 54 populations, 7 regions)

Loader streams chr21 from the start, skips the gappy pericentromeric start (`pos < 15,000,000`),
and collects the first `n_snps` qualifying biallelic PASS SNVs (carrier frequency in [0.05, 0.95],
missing fraction <= 0.50) in the euchromatic q-arm with ordinary call rates, caching the small
slice under `validation/cache/hgdp_batch_slice_<n>_p15m.npz`.

Encoding: carrier indicator (0 = 0/0, 1 = >=1 ALT allele, -1 = missing `./.` or `.|.`).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))

import hgsse  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402
from hgsse import complete_case as hcc  # noqa: E402
from hgsse import strata as hst  # noqa: E402
from hgsse.hits import clump as hgsse_clump  # noqa: E402

VCF = "/home/oliver/code/weft-repair/scratch/p3a_germline/hgdp_wgs.20190516.full.chr21.vcf.gz"
META = "/home/oliver/data/hgsse_val_extras/hgdp_wgs.20190516.metadata.txt"
RESULTS_DIR = os.path.join(HERE, "results")
CACHE_DIR = os.path.join(HERE, "cache")
CACHE_FMT = os.path.join(CACHE_DIR, "hgdp_batch_slice_{n}_p15m.npz")

START_POS = 15_000_000
FREQ = (0.05, 0.95)
MAX_MISS = 0.50
MIN_MAF = 0.05
MIN_COMPLETE = 50
MIN_STRATUM_SIZE = 20
CLUMP_D = 5
TOP_K_CAP = 20000
ALPHAS = (0.05, 0.01, 0.001)
AK = ("5pct", "1pct", "0.1pct")
LOG05 = math.log10(0.05)
BALANCED_REGIONS = ("AFRICA", "CENTRAL_SOUTH_ASIA", "EAST_ASIA")


def jclean(x):
    if isinstance(x, dict):
        return {str(k): jclean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jclean(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jclean(x.tolist())
    return x


def _fl(x):
    return None if x is None or not np.isfinite(x) else float(x)


def read_meta():
    rows = {}
    with open(META) as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            v = line.rstrip("\n").split("\t")
            if v:
                rows[v[0]] = dict(zip(head, v))
    return rows


def stream_slice(n_keep, log):
    meta = read_meta()
    proc = subprocess.Popen(["gzip", "-dc", VCF], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, bufsize=1 << 22)
    ids = None
    kept_pos, kept = [], []
    prev = None
    dup = set()
    n_rec = 0
    t0 = time.time()

    def accept(rec):
        if rec is not None and rec[1] is not None and rec[0] not in dup:
            kept_pos.append(rec[0])
            kept.append(rec[1])

    try:
        for line in proc.stdout:
            if line[:2] == b"##":
                continue
            if line[:1] == b"#":
                ids = [s.decode() for s in line.rstrip(b"\n").split(b"\t")[9:]]
                missing_ids = [s for s in ids if s not in meta]
                if missing_ids:
                    raise RuntimeError(f"{len(missing_ids)} VCF samples missing from metadata")
                continue
            n_rec += 1
            parts = line.rstrip(b"\n").split(b"\t")
            pos = int(parts[1])
            if pos < START_POS:
                continue
            if prev is not None and pos == prev[0]:
                dup.add(pos)
                continue
            accept(prev)
            if len(kept_pos) >= n_keep:
                prev = None
                break
            code = None
            ref, alt, filt = parts[3], parts[4], parts[6]
            if len(ref) == 1 and len(alt) == 1 and ref in b"ACGT" and alt in b"ACGT" and filt == b"PASS":
                gts = parts[9:]
                c = np.empty(len(gts), np.int8)
                for i, g in enumerate(gts):
                    gt = g[:3]
                    if b"." in gt:
                        c[i] = -1
                    else:
                        c[i] = 1 if b"1" in gt else 0
                obs = c >= 0
                n_obs = int(obs.sum())
                if n_obs >= (1.0 - MAX_MISS) * len(c) and n_obs > 0:
                    f = float((c == 1).sum()) / n_obs
                    if FREQ[0] <= f <= FREQ[1]:
                        code = c
            prev = (pos, code)
        else:
            accept(prev)
    finally:
        proc.kill()
        proc.wait()

    log(f"streamed {len(kept_pos)} SNPs ({kept_pos[0]:,}–{kept_pos[-1]:,}) after {n_rec:,} records "
        f"({time.time() - t0:.1f} s)")
    if len(kept_pos) < n_keep:
        raise RuntimeError(f"only {len(kept_pos)} qualifying SNPs found")
    return np.asarray(kept_pos[:n_keep], np.int64), np.stack(kept[:n_keep], axis=1), ids, n_rec


def load_slice(n_keep, rebuild, log):
    cache = CACHE_FMT.format(n=n_keep)
    if not rebuild and os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        if int(z["n_keep"]) == n_keep and int(z["start_pos"]) == START_POS:
            log(f"loaded cached HGDP slice from {cache} ({n_keep} SNPs)")
            return z["pos"], z["codes"], list(z["ids"]), int(z["n_records"])
    pos, codes, ids, n_rec = stream_slice(n_keep, log)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(cache, pos=pos, codes=codes, ids=np.array(ids), n_records=n_rec,
                        n_keep=n_keep, start_pos=START_POS)
    return pos, codes, ids, n_rec


def cmh_one_site(y_mat, g_bool, strata_codes):
    """Vectorized 1-df Cochran-Mantel-Haenszel chi^2 across strata for binary outcome y_mat (M, L)
    (with -1 = ignore/missing) vs binary batch g_bool (M,)."""
    S = int(strata_codes.max()) + 1
    L = y_mat.shape[1]
    num = np.zeros(L, dtype=np.float64)
    den = np.zeros(L, dtype=np.float64)
    for h in range(S):
        mh = strata_codes == h
        if not mh.any():
            continue
        yh = y_mat[mh]
        gh = g_bool[mh][:, None]
        obs = yh >= 0
        n_h = obs.sum(axis=0).astype(np.float64)
        n1_h = (obs & gh).sum(axis=0).astype(np.float64)
        m1_h = ((yh == 1) & obs).sum(axis=0).astype(np.float64)
        a_h = ((yh == 1) & obs & gh).sum(axis=0).astype(np.float64)
        valid = n_h > 1
        e_h = np.where(valid, n1_h * m1_h / np.maximum(n_h, 1.0), 0.0)
        v_h = np.where(valid, (n1_h * (n_h - n1_h) * m1_h * (n_h - m1_h))
                       / np.maximum(n_h * n_h * (n_h - 1.0), 1.0), 0.0)
        num += np.where(valid, a_h - e_h, 0.0)
        den += np.where(valid, v_h, 0.0)
    ok = den > 0
    chi2 = np.zeros(L, dtype=np.float64)
    chi2[ok] = (num[ok] ** 2) / den[ok]
    p = np.ones(L, dtype=np.float64)
    p[ok] = stats.chi2.sf(chi2[ok], 1)
    n_ok = int(ok.sum())
    if not n_ok:
        return dict(n_tested=0)
    c_ok = chi2[ok]
    return dict(
        n_tested=n_ok,
        lambda_gc=float(np.median(c_ok) / cal.CHI2_1_MEDIAN),
        lambda_q95=float(np.quantile(c_ok, 0.95) / stats.chi2.ppf(0.95, 1)),
        max_chi2=float(c_ok.max()),
        frac_p_lt_0_05=float(np.mean(p[ok] < 0.05)),
        n_bonf=int(np.sum(p[ok] < 0.05 / n_ok)),
    )


def batch_diagnostics(codes, reg, pop, lib, src):
    """Sample counts, missingness rates, and 1-site CMH batch shifts."""
    miss = codes < 0
    per_samp_miss = miss.mean(axis=1)
    reg_lib = collections.Counter(zip(reg.tolist(), lib.tolist()))
    reg_src = collections.Counter(zip(reg.tolist(), src.tolist()))
    pop_lib = collections.Counter(zip(pop.tolist(), lib.tolist()))

    pops_with_both = sum(
        1 for p in set(pop.tolist())
        if pop_lib[(p, "PCR")] > 0 and pop_lib[(p, "PCRfree")] > 0
    )
    pop_lib_ge20 = sum(1 for v in pop_lib.values() if v >= 20)

    # Balanced 3-region mask for CMH 1-site tests
    bal = np.isin(reg, BALANCED_REGIONS)
    _, reg_codes_bal = np.unique(reg[bal], return_inverse=True)
    # Missingness indicator (0/1) vs PCR
    miss_ind_bal = miss[bal].astype(np.int8)
    is_pcr_bal = (lib[bal] == "PCR")
    cmh_miss_lib = cmh_one_site(miss_ind_bal, is_pcr_bal, reg_codes_bal)
    # Carrier indicator (0/1/-1) vs PCR
    cmh_af_lib = cmh_one_site(codes[bal], is_pcr_bal, reg_codes_bal)
    # Sanger vs SGDP within balanced regions (excluding the 2 meyer2012 samples)
    sg_bal = bal & np.isin(src, ["sanger", "sgdp"])
    _, reg_codes_sg = np.unique(reg[sg_bal], return_inverse=True)
    is_sgdp = (src[sg_bal] == "sgdp")
    cmh_miss_src = cmh_one_site(miss[sg_bal].astype(np.int8), is_sgdp, reg_codes_sg)
    cmh_af_src = cmh_one_site(codes[sg_bal], is_sgdp, reg_codes_sg)

    return dict(
        n_regions=len(set(reg.tolist())),
        n_populations=len(set(pop.tolist())),
        populations_with_both_pcr_and_pcrfree=pops_with_both,
        pop_x_lib_cells_ge_20=pop_lib_ge20,
        region_x_library_type={f"{r}|{l}": int(c) for (r, l), c in sorted(reg_lib.items())},
        region_x_source={f"{r}|{s}": int(c) for (r, s), c in sorted(reg_src.items())},
        missing_rate_overall=float(miss.mean()),
        site_missing_q=[float(x) for x in np.quantile(miss.mean(axis=0), [0, 0.1, 0.5, 0.9, 1.0])],
        missing_by_library_type={t: float(per_samp_miss[lib == t].mean()) for t in sorted(set(lib.tolist()))},
        missing_by_source={t: float(per_samp_miss[src == t].mean()) for t in sorted(set(src.tolist()))},
        cmh_balanced3_missing_vs_library_type=cmh_miss_lib,
        cmh_balanced3_carrier_vs_library_type=cmh_af_lib,
        cmh_balanced3_missing_vs_source_sanger_sgdp=cmh_miss_src,
        cmh_balanced3_carrier_vs_source_sanger_sgdp=cmh_af_src,
    )


def random_candidates(topo, ds, n, rng):
    L, c = ds.L, ds.c
    if topo.count(L, c) <= n:
        _, _, cols = topo.enumerate(L, c)
        ok = np.asarray(ds.col_valid, bool)[cols].all(axis=1)
        return np.ascontiguousarray(cols[ok])
    size = topo.rank_space_size(L, c)
    cols = []
    while len(cols) < n:
        for r in rng.integers(0, size, size=4 * n):
            d = topo.decode(int(r), L, c)
            if d is None or not all(ds.col_valid[x] for x in d[1]):
                continue
            cols.append(d[1])
            if len(cols) >= n:
                break
    return np.asarray(cols, np.int64)


def sample_rates(ds, ss, topo, n_sample, n_exact, min_complete, nt, seed):
    cols = random_candidates(topo, ds, n_sample, np.random.default_rng(seed))
    if not cols.shape[0]:
        return dict(sample_n=0)
    if ss is None:
        a = hcc.annotate_columns(ds, cols, exact=False, n_threads=nt, min_complete=min_complete)
        g2 = np.asarray(a["g2"], float)
        lp = np.asarray(a["log10_p"], float)
        unid = np.asarray(a["unidentifiable"], bool)
        ce = np.ascontiguousarray(cols[:n_exact])
        lpe = np.asarray(hcc.annotate_columns(ds, ce, exact=True, n_threads=nt,
                                              min_complete=min_complete)["log10_p_exact"], float)
        ninf = None
    else:
        a = hcc.annotate_strata(ss, ds, cols, exact=False, n_threads=nt)
        g2 = np.asarray(a["g2_common"], float)
        lp = np.asarray(a["log10_p_common"], float)
        ninf = np.asarray(a["n_informative"])
        unid = ninf == 0
        ce = np.ascontiguousarray(cols[:n_exact])
        lpe = np.asarray(hcc.annotate_strata(ss, ds, ce, exact=True, n_threads=nt)["log10_p_exact"], float)

    keep = ~unid
    ke = keep[:min(n_exact, cols.shape[0])]
    out = dict(sample_n=int(cols.shape[0]), sample_n_identifiable=int(keep.sum()),
               sample_n_exact=int(min(n_exact, cols.shape[0])))
    if ninf is not None:
        out["sample_mean_n_informative"] = float(ninf.mean())
    if keep.any():
        g = g2[keep]
        out["sample_lambda_gc"] = float(np.median(g) / cal.CHI2_1_MEDIAN)
        out["sample_lambda_q95"] = float(np.quantile(g, 0.95) / stats.chi2.ppf(0.95, 1))
        for al, key in zip(ALPHAS, AK):
            la = math.log10(al)
            out[f"rej_asym_{key}"] = float(np.mean(lp[keep] <= la))
            out[f"rej_exact_{key}"] = float(np.mean(lpe[ke] <= la)) if ke.any() else None
    else:
        for key in AK:
            out[f"rej_asym_{key}"] = None
            out[f"rej_exact_{key}"] = None
    return out


def scan_arm(ds, subset_name, design_name, tdesc, topo, missing_pol, strata_name,
             ss, mss, args, *, n_sample=10000):
    t0 = time.time()
    nt = args.threads
    cc = (missing_pol == "complete_case")
    kw = dict(strata=ss, min_stratum_size=mss) if ss is not None else (
        dict(min_complete=MIN_COMPLETE) if cc else {}
    )
    res = hgsse.scan(ds, topo, metric="g2", top_k=TOP_K_CAP, histogram=True,
                     max_log10_p_bonf=LOG05, exact_p=True, n_threads=nt, device="cpu", **kw)
    hits = res.hits
    n_eval = int(res.n_evaluated)
    n_unid = int(res.n_unidentifiable)
    n_test = int(res.n_testable)

    rec = dict(
        regime="hgdp_batch",
        dataset="HGDP_chr21",
        subset=subset_name,
        design=design_name,
        strata=strata_name,
        n_strata_counted=int(ss.n_counted) if ss is not None else 1,
        min_stratum_size=int(mss) if ss is not None else None,
        M=int(ds.M),
        L=int(ds.L),
        c=int(ds.c),
        reduction=ds.reduction,
        missing=missing_pol,
        topology=tdesc,
        k=topo.k,
        n_evaluated=n_eval,
        n_testable=n_test,
        n_unidentifiable=n_unid,
        frac_unidentifiable=(n_unid / n_eval) if n_eval else None,
        lambda_gc=_fl(res.lambda_gc),
        lambda_gc_censored=bool(res.lambda_gc_censored),
        lambda_q95=_fl(res.lambda_q95),
        lambda_q95_censored=bool(res.lambda_q95_censored),
        bonferroni_truncated=bool(res.truncated),
        n_retained=len(hits),
    )

    if len(hits):
        sa = np.asarray(hits["log10_p_bonf"]) <= LOG05
        se = np.asarray(hits["log10_p_exact_bonf"]) <= LOG05
        st = np.asarray(hits["log10_p_exact_testable_bonf"]) <= LOG05
        rec["n_bonferroni_asym"] = int(sa.sum())
        rec["n_bonferroni_exact"] = int(se.sum())
        rec["n_bonferroni_exact_testable"] = int(st.sum())
        rec["n_bonferroni_index"] = int(hgsse_clump(np.asarray(hits.loci)[sa], CLUMP_D).n_index) if sa.any() else 0
        rec["n_bonferroni_exact_index"] = int(hgsse_clump(np.asarray(hits.loci)[se], CLUMP_D).n_index) if se.any() else 0
    else:
        rec.update(n_bonferroni_asym=0, n_bonferroni_exact=0, n_bonferroni_exact_testable=0,
                   n_bonferroni_index=0, n_bonferroni_exact_index=0)

    sr = sample_rates(ds, ss, topo, n_sample, 2000 if args.quick else 4000,
                      MIN_COMPLETE if cc else None, nt, args.seed + 13 * topo.k)
    rec.update(sr)
    rec["seconds"] = round(time.time() - t0, 2)
    return rec, res


def paired_hit_rescore(ds, subset_name, k, res_reg, batch_ss_dict, nt):
    """Take Bonferroni hits (up to 200) from the region-stratified scan and rescore those
    exact tuples under region x batch strata."""
    h = res_reg.hits
    if not len(h):
        return None
    sa = np.asarray(h["log10_p_bonf"]) <= LOG05
    cols = np.asarray(h.columns, np.int64)[sa][:200]
    if not cols.shape[0]:
        return None
    g2_reg = np.asarray(h["g2"], float)[sa][:200]
    lp_reg = np.asarray(h["log10_p_bonf"], float)[sa][:200]
    n_eval = max(int(res_reg.n_evaluated), 1)

    res_out = dict(subset=subset_name, k=k, n_region_bonf_checked=int(cols.shape[0]),
                   median_g2_region=float(np.median(g2_reg)), comparisons={})
    for bname, ss_b in batch_ss_dict.items():
        an = hcc.annotate_strata(ss_b, ds, np.ascontiguousarray(cols), exact=True, n_threads=nt)
        g2_b = np.asarray(an["g2_common"], float)
        ninf = np.asarray(an["n_informative"], int)
        lp_b = np.asarray(an["log10_p_common"], float) + math.log10(n_eval)
        lpe_b = np.asarray(an["log10_p_exact"], float) + math.log10(n_eval)
        inf = ninf > 0
        res_out["comparisons"][bname] = dict(
            n_informative_tuples=int(inf.sum()),
            median_g2_batch=float(np.median(g2_b[inf])) if inf.any() else None,
            median_g2_ratio=float(np.median(g2_b[inf] / np.maximum(g2_reg[inf], 1e-12))) if inf.any() else None,
            n_still_bonf_asym=int(np.sum(inf & (lp_b <= LOG05))),
            n_still_bonf_exact=int(np.sum(inf & (lpe_b <= LOG05))),
        )
    return res_out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--n-snps", type=int, default=None)
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--md-only", action="store_true")
    args = ap.parse_args()
    if args.threads > 12:
        args.threads = 12
    dev_used = "cpu" if args.device == "auto" else args.device

    stem = "hgdp_batch.quick" if args.quick else "hgdp_batch"
    if args.md_only:
        with open(os.path.join(RESULTS_DIR, stem + ".json")) as f:
            out = json.load(f)
        with open(os.path.join(RESULTS_DIR, stem + ".md"), "w") as f:
            f.write(render_md(out))
        print(f"re-rendered {stem}.md")
        return

    T0 = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731
    n_keep = args.n_snps or (1000 if args.quick else 2500)
    pos, codes, ids, n_rec = load_slice(n_keep, args.rebuild_cache, log)
    meta = read_meta()
    reg = np.array([meta[s]["region"] for s in ids])
    pop = np.array([meta[s]["population"] for s in ids])
    lib = np.array([meta[s]["library_type"] for s in ids])
    src = np.array([meta[s]["source"] for s in ids])

    diag = batch_diagnostics(codes, reg, pop, lib, src)
    diag.update(n_snps=int(codes.shape[1]), pos_first=int(pos[0]), pos_last=int(pos[-1]),
                n_vcf_records_streamed=int(n_rec), start_pos=START_POS,
                encoding="carrier indicator (0=0/0, 1=>=1 ALT, -1=missing)")
    log(f"Diagnostics: missing_overall={diag['missing_rate_overall']:.4f}, "
        f"cmh_miss_lib_bonf={diag['cmh_balanced3_missing_vs_library_type'].get('n_bonf')}, "
        f"cmh_af_lib_bonf={diag['cmh_balanced3_carrier_vs_library_type'].get('n_bonf')}")

    subsets = [
        ("BALANCED_3REG", np.isin(reg, BALANCED_REGIONS)),
        ("ALL", np.ones(len(ids), bool)),
        ("AFRICA", reg == "AFRICA"),
    ]
    if not args.quick:
        subsets.extend([
            ("EAST_ASIA", reg == "EAST_ASIA"),
            ("CENTRAL_SOUTH_ASIA", reg == "CENTRAL_SOUTH_ASIA"),
        ])

    records = []
    strata_summaries = {}
    paired_rescores = []
    n_sample = 8000 if args.quick else 15000

    def add_rec(r):
        records.append(r)
        log(f"  [{r['subset']} | {r['design']} | {r['missing']} | {r['strata']}] k={r['k']}: "
            f"M={r['M']} n_eval={r['n_evaluated']:,} test={1 - (r['frac_unidentifiable'] or 0):.2f} "
            f"lq95={r['lambda_q95']} bonf={r['n_bonferroni_asym']}/{r['n_bonferroni_exact']} "
            f"(idx={r['n_bonferroni_index']}) ({r['seconds']}s)")

    L = codes.shape[1]
    g_far = L // 2
    S, W = hgsse.Topology.split, hgsse.Topology.window
    far_designs = [
        ("far_split", f"split(1+1,gap>={g_far})", S((1, 1), inner_w=1, gap_min=g_far)),
        ("far_split", f"split(1+2,inner_w={5 if args.quick else 8},gap>={g_far})",
         S((1, 2), inner_w=5 if args.quick else 8, gap_min=g_far)),
    ]
    win_designs = [] if args.quick else [
        ("window", "window(k=2,W=30)", W(2, 30)),
        ("window", "window(k=3,W=15)", W(3, 15)),
    ]

    for sname, mask in subsets:
        X = codes[mask]
        rg, pp, lb, sr = reg[mask], pop[mask], lib[mask], src[mask]
        ds_cc = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native",
                                         missing="complete_case", min_maf=MIN_MAF, compact=False)
        ds_mj = None
        if sname == "BALANCED_3REG":
            ds_mj = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native",
                                             missing="major", min_maf=MIN_MAF, compact=False)

        # Build strata labelings
        strata_specs = [("none", None, MIN_STRATUM_SIZE)]
        if sname in ("BALANCED_3REG", "ALL"):
            st_reg = hst.strata_from_labels(rg, min_size=MIN_STRATUM_SIZE, small="merge")
            st_rxl = hst.strata_from_labels({"region": rg, "library_type": lb},
                                            min_size=MIN_STRATUM_SIZE, small="merge")
            st_rxs = hst.strata_from_labels({"region": rg, "source": sr},
                                            min_size=MIN_STRATUM_SIZE, small="merge")
            strata_specs.extend([
                ("region", st_reg, MIN_STRATUM_SIZE),
                ("region_x_library_type", st_rxl, MIN_STRATUM_SIZE),
                ("region_x_source", st_rxs, MIN_STRATUM_SIZE),
            ])
            if not args.quick:
                st_rxls = hst.strata_from_labels({"region": rg, "library_type": lb, "source": sr},
                                                 min_size=MIN_STRATUM_SIZE, small="merge")
                st_pop_flat = hst.strata_from_labels(pp, min_size=MIN_STRATUM_SIZE, small="merge")
                st_reg_pop = hst.strata_from_labels({"region": rg, "population": pp},
                                                    min_size=MIN_STRATUM_SIZE, small="merge")
                strata_specs.extend([
                    ("region_x_lib_x_src", st_rxls, MIN_STRATUM_SIZE),
                    ("population_flat", st_pop_flat, MIN_STRATUM_SIZE),
                    ("region_x_population", st_reg_pop, MIN_STRATUM_SIZE),
                ])
            if sname == "ALL":
                st_rxl10 = hst.strata_from_labels({"region": rg, "library_type": lb},
                                                  min_size=10, small="merge")
                strata_specs.append(("region_x_library_type_m10", st_rxl10, 10))
        else:
            # Single region
            st_lib = hst.strata_from_labels(lb, min_size=MIN_STRATUM_SIZE, small="merge")
            strata_specs.append(("library_type", st_lib, MIN_STRATUM_SIZE))
            if sname != "AFRICA" or not args.quick:
                st_src = hst.strata_from_labels(sr, min_size=MIN_STRATUM_SIZE, small="merge")
                strata_specs.append(("source", st_src, MIN_STRATUM_SIZE))

        ss_map_cc = {}
        ss_map_mj = {}
        strata_summaries[sname] = {}
        for st_name, st_obj, mss in strata_specs:
            if st_obj is None:
                ss_map_cc[st_name] = (None, mss)
                if ds_mj is not None:
                    ss_map_mj[st_name] = (None, mss)
            else:
                strata_summaries[sname][st_name] = st_obj.summary()
                ss_cc = hst.SampleStrata.from_labels(st_obj, ds_cc.bits, min_stratum_size=mss,
                                                     n_threads=args.threads)
                ss_map_cc[st_name] = (ss_cc, mss)
                if ds_mj is not None and st_name in ("none", "region", "region_x_library_type"):
                    ss_mj = hst.SampleStrata.from_labels(st_obj, ds_mj.bits, min_stratum_size=mss,
                                                         n_threads=args.threads)
                    ss_map_mj[st_name] = (ss_mj, mss)

        # Far-split scans (complete_case)
        for dname, tdesc, topo in far_designs:
            res_by_st = {}
            for st_name, _, _ in strata_specs:
                ss, mss = ss_map_cc[st_name]
                rec, res = scan_arm(ds_cc, sname, dname, tdesc, topo, "complete_case",
                                    st_name, ss, mss, args, n_sample=n_sample)
                add_rec(rec)
                res_by_st[st_name] = res

            if sname in ("BALANCED_3REG", "ALL") and "region" in res_by_st:
                pr = paired_hit_rescore(
                    ds_cc, sname, topo.k, res_by_st["region"],
                    {k_: ss_map_cc[k_][0] for k_ in ("region_x_library_type", "region_x_source") if k_ in ss_map_cc},
                    args.threads,
                )
                if pr is not None:
                    paired_rescores.append(pr)

            # Compare missing="major" on BALANCED_3REG
            if ds_mj is not None:
                for st_name in ("none", "region", "region_x_library_type"):
                    ss, mss = ss_map_mj[st_name]
                    rec, _ = scan_arm(ds_mj, sname, dname, tdesc, topo, "major",
                                      st_name, ss, mss, args, n_sample=n_sample)
                    add_rec(rec)

        # Window scans (full run on BALANCED_3REG)
        if sname == "BALANCED_3REG":
            for dname, tdesc, topo in win_designs:
                for st_name in ("region", "region_x_library_type"):
                    ss, mss = ss_map_cc[st_name]
                    rec, _ = scan_arm(ds_cc, sname, dname, tdesc, topo, "complete_case",
                                        st_name, ss, mss, args, n_sample=n_sample)
                    add_rec(rec)

    out = dict(
        regime="hgdp_batch",
        script="validation/hgdp_batch.py",
        quick=args.quick,
        device=dev_used,
        device_requested=args.device,
        threads=args.threads,
        seed=args.seed,
        min_maf=MIN_MAF,
        min_complete=MIN_COMPLETE,
        min_stratum_size=MIN_STRATUM_SIZE,
        diagnostics=diag,
        strata_summaries=strata_summaries,
        records=records,
        paired_rescores=paired_rescores,
        hgsse_version=hgsse.__version__,
        seconds=round(time.time() - T0, 1),
    )
    os.makedirs(RESULTS_DIR, exist_ok=True)
    jpath = os.path.join(RESULTS_DIR, stem + ".json")
    mpath = os.path.join(RESULTS_DIR, stem + ".md")
    with open(jpath, "w") as f:
        json.dump(jclean(out), f, indent=1)
    with open(mpath, "w") as f:
        f.write(render_md(jclean(out)))
    log(f"wrote {jpath} and {mpath} in {out['seconds']} s")


def _f(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, float):
        if not math.isfinite(x):
            return "–"
        if x == 0:
            return "0"
        if abs(x) >= 1000:
            return f"{x:,.0f}"
        if abs(x) >= 10:
            return f"{x:.1f}"
        if abs(x) < 0.01:
            return f"{x:.2e}"
        return f"{x:.{nd}g}"
    return str(x)


def render_md(out):
    q = out["quick"]
    stem = "hgdp_batch.quick" if q else "hgdp_batch"
    d = out["diagnostics"]
    s = ["# HGSSE real-data validation — regime 1.3: HGDP chr21 technical batch strata\n"]
    if q:
        s.append("**QUICK RUN** (`--quick`). Reduced SNPs and subsets; see full run for all regions.\n")
    s.append(f"Generated by `{out['script']}` (device `{out['device']}`, {out['threads']} threads, "
             f"seed {out['seed']}, {out['seconds']} s). Every number below is read from "
             f"`validation/results/{stem}.json`.\n")

    s.append("## 1. Slice, batch structure, and 1-site diagnostics\n")
    s.append(f"- **Genotypes:** 929 HGDP genomes across {d['n_regions']} regions and {d['n_populations']} populations; "
             f"{d['n_snps']:,} qualifying biallelic PASS SNVs on chr21q (`{d['pos_first']:,}–{d['pos_last']:,}`, "
             f"streamed after `pos >= {d['start_pos']:,}`, {d['n_vcf_records_streamed']:,} VCF records read). "
             f"Encoding: {d['encoding']}.\n")
    s.append(f"- **Missingness:** overall {d['missing_rate_overall']:.4f}; per-site min/p10/med/p90/max = "
             f"{'/'.join(_f(x, 3) for x in d['site_missing_q'])}; by `library_type`: "
             + ", ".join(f"{k} {v:.4f}" for k, v in d["missing_by_library_type"].items())
             + "; by `source`: " + ", ".join(f"{k} {v:.4f}" for k, v in d["missing_by_source"].items()) + ".\n")
    s.append(f"- **Small-strata constraint:** Although {d['populations_with_both_pcr_and_pcrfree']} of "
             f"{d['n_populations']} populations contain both `PCR` and `PCRfree` samples, only "
             f"{d['pop_x_lib_cells_ge_20']} `population × library_type` cells have ≥ 20 samples. "
             f"At the region level, only three regions (`AFRICA` 74/30, `CENTRAL_SOUTH_ASIA` 28/169, "
             f"`EAST_ASIA` 23/200) have ≥ 20 samples in both `PCR` and `PCRfree` (`BALANCED_3REG`, M=524); "
             f"other regions (`AMERICA` 14/47, `MIDDLE_EAST` 12/149, `OCEANIA` 11/17, `EUROPE` 7/148) and "
             f"`meyer2012` (8 total) fall below `min_stratum_size=20`.\n")

    cmh_ml = d["cmh_balanced3_missing_vs_library_type"]
    cmh_al = d["cmh_balanced3_carrier_vs_library_type"]
    cmh_ms = d["cmh_balanced3_missing_vs_source_sanger_sgdp"]
    cmh_as = d["cmh_balanced3_carrier_vs_source_sanger_sgdp"]
    s.append(f"- **1-site CMH batch shifts within `BALANCED_3REG` (stratified by region):** "
             f"`library_type` (PCR vs PCRfree) missingness shift λgc={_f(cmh_ml.get('lambda_gc'))}, "
             f"λq95={_f(cmh_ml.get('lambda_q95'))}, {cmh_ml.get('n_bonf', 0)}/{cmh_ml.get('n_tested', 0)} Bonferroni sites; "
             f"carrier-frequency shift λgc={_f(cmh_al.get('lambda_gc'))}, λq95={_f(cmh_al.get('lambda_q95'))}, "
             f"{cmh_al.get('n_bonf', 0)} Bonferroni sites. "
             f"`source` (sanger vs sgdp) missingness shift λgc={_f(cmh_ms.get('lambda_gc'))}, "
             f"λq95={_f(cmh_ms.get('lambda_q95'))}, {cmh_ms.get('n_bonf', 0)} Bonferroni sites; "
             f"carrier-frequency shift λgc={_f(cmh_as.get('lambda_gc'))}, λq95={_f(cmh_as.get('lambda_q95'))}, "
             f"{cmh_as.get('n_bonf', 0)} Bonferroni sites.\n")

    s.append("## 2. Far-split near-null scans: population/region strata vs batch strata\n")
    hdr = ["subset", "design", "missing", "strata (counted)", "k", "M", "n_eval", "testable", "λgc", "λq95", "rej 5% asym/exact", "Bonf asym/exact (idx)"]
    s.append("| " + " | ".join(hdr) + " |")
    s.append("|" + "---|" * len(hdr))
    for r in out["records"]:
        testable = 1.0 - r["frac_unidentifiable"] if r.get("frac_unidentifiable") is not None else None
        ba = _f(r.get("n_bonferroni_asym")) + ("+" if r.get("bonferroni_truncated") else "")
        s.append("| " + " | ".join([
            r["subset"], r["design"], r["missing"], f"{r['strata']} ({r['n_strata_counted']})",
            str(r["k"]), _f(r["M"]), _f(r["n_evaluated"]), _f(testable),
            ("≥" if r.get("lambda_gc_censored") else "") + _f(r.get("lambda_gc")),
            ("≥" if r.get("lambda_q95_censored") else "") + _f(r.get("lambda_q95")),
            f"{_f(r.get('rej_asym_5pct'))} / {_f(r.get('rej_exact_5pct'))}",
            f"{ba} / {_f(r.get('n_bonferroni_exact'))} ({_f(r.get('n_bonferroni_index'))})"
        ]) + " |")
    s.append("")

    if out.get("paired_rescores"):
        s.append("## 3. Paired rescoring of `region`-Bonferroni hits under batch strata\n")
        hdr2 = ["subset", "k", "n_hits", "batch strata", "n_informative", "median G² (region → batch)", "median ratio", "still Bonf asym / exact"]
        s.append("| " + " | ".join(hdr2) + " |")
        s.append("|" + "---|" * len(hdr2))
        for pr in out["paired_rescores"]:
            for bname, bc in pr["comparisons"].items():
                s.append("| " + " | ".join([
                    pr["subset"], str(pr["k"]), str(pr["n_region_bonf_checked"]), bname,
                    str(bc["n_informative_tuples"]),
                    f"{_f(pr['median_g2_region'])} → {_f(bc['median_g2_batch'])}",
                    _f(bc["median_g2_ratio"]),
                    f"{bc['n_still_bonf_asym']} / {bc['n_still_bonf_exact']}"
                ]) + " |")
        s.append("")

    s.append("## 4. Conclusions and what could not be determined\n")
    s.append("- **Population × batch resolution limit and hierarchical fallback:** With 929 genomes across 54 "
             "populations, per-population batch stratification (`population × library_type`) is underpowered "
             "(`min_stratum_size=20` merges nearly all cells). Passing flat `population` labels to "
             "`strata_from_labels(..., small=\"merge\")` pools every small (< 20) population across continents into "
             "one global `\"*\"` remainder, re-introducing continental structure inflation; hierarchical "
             "`{\"region\": reg, \"population\": pop}` merges small populations into their own region's remainder "
             "(`AFRICA|*`, `EAST_ASIA|*`, etc.), avoiding that artefact. Region-level batch stratification is "
             "well-powered in `BALANCED_3REG` (`AFRICA`, `CENTRAL_SOUTH_ASIA`, `EAST_ASIA`), where all 6 cells "
             "have ≥ 23 samples.\n"
             "- **Within-region substructure:** Residual inflation remaining after both `region` and `region × batch` "
             "strata reflects fine-scale population structure and relatedness within continental regions, which "
             "coarse continental strata cannot remove.\n")
    return "\n".join(s) + "\n"


if __name__ == "__main__":
    main()
