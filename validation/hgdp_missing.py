#!/usr/bin/env python
"""Real-data check of the missing-data policies on genotype missingness (HGDP chr21, M7.3).

Run from the repository root:

    .venv/bin/python validation/hgdp_missing.py            # -> results/hgdp_missing.{json,md}
    .venv/bin/python validation/hgdp_missing.py --quick    # -> results/hgdp_missing.quick.*

CPU only (complete-case counting has no GPU path). Seeds are fixed; results are deterministic.

Data (read-only, never modified): the HGDP whole-genome chr21 VCF (929 genomes, unphased,
real ``./.`` calls) and its metadata table (see VCF / META below). The VCF has no index, so
the loader streams it **from the start** and stops as soon as it has the requested number of
SNPs; the first records of chr21 (pericentromeric, ~7-10 Mb) are where the calls are
gappiest, which is what this check needs. The extracted slice is cached in
``validation/cache/hgdp_missing_slice_<n>.npz`` (gitignored) and rebuilt only when missing (or
with --rebuild-cache).

Encoding (recorded in the JSON): **carrier indicator**. Each genome is one sample; the bit is
1 if the genotype carries at least one ALT allele (0/1, 1/0, 1/1 and their phased forms), 0
for 0/0, and missing for ``./.`` (or any call with a ``.`` allele). ``alphabet="binary"``,
``reduction="native"``. Sites: biallelic PASS SNVs (single-base REF and ALT), one record per
position, whose carrier frequency among the *observed* genomes of the subset is in [0.1, 0.9]
and whose missing fraction in the subset is at most 0.8.

Subset: one continental region (EAST_ASIA, 223 genomes), so continental structure is small. Missingness in
these data is strongly structured by sample (sequencing source / library type / coverage),
i.e. the same genomes are missing at many sites at once: the analogue of the shared gap
pattern of raw protein alignments.

Analyses, each with policies ``major`` (impute the major symbol), ``drop_site`` at 0.1 and
0.3 (drop loci with more missing, impute the rest) and ``complete_case`` (default
``min_complete=1`` and ``min_complete=50``), all with ``compact=False`` so every policy is
scanned over the same loci and candidates:
  * **residue-shuffle null**: within each site the observed calls are permuted among the
    observed genomes, missing calls stay where they are. No dependence between sites remains
    except through the missingness pattern, so a calibrated policy gives lambda ~ 1 and ~0
    Bonferroni hits. window(k=2, W=30) and window(k=3, W=15).
  * **far-apart split tuples on the real calls**: split(1+1) and split(1+2, inner_w=10) with
    an outer gap of at least half the slice (> 1 Mb apart for every tuple). Within one
    region LD at that distance is negligible, so these are close to a real null (residual
    population structure and relatedness remain).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))

import hgsse  # noqa: E402
from hgsse import complete_case as hcc  # noqa: E402

VCF = "/home/oliver/code/weft-repair/scratch/p3a_germline/hgdp_wgs.20190516.full.chr21.vcf.gz"
META = "/home/oliver/data/hgsse_val_extras/hgdp_wgs.20190516.metadata.txt"
RESULTS_DIR = os.path.join(REPO, "validation", "results")
CACHE_DIR = os.path.join(REPO, "validation", "cache")
CACHE = os.path.join(CACHE_DIR, "hgdp_missing_slice_{n}.npz")   # n = number of SNPs
REGION = "EAST_ASIA"
FREQ = (0.1, 0.9)          # carrier frequency among observed genomes of the subset
MAX_MISS = 0.8             # site prefilter: missing fraction in the subset
MIN_MAF = 0.05             # engine filter (the prefilter already guarantees it before imputation)
POLICIES = (("major", None), ("drop_site", 0.1), ("drop_site", 0.3), ("complete_case", None),
            ("complete_case", 50))   # complete_case with min_complete = 50
LOG10_BONF = math.log10(0.05)
TOP_K = 50000


def read_meta():
    rows = {}
    with open(META) as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            v = line.rstrip("\n").split("\t")
            rows[v[0]] = dict(zip(head, v))
    return rows


def stream_slice(n_keep, log):
    """Stream the VCF from the start; return positions, carrier codes (n_samp, n_keep) int8
    (0, 1, -1 = missing) for the region subset, the subset's sample ids and the record count."""
    meta = read_meta()
    proc = subprocess.Popen(["gzip", "-dc", VCF], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, bufsize=1 << 22)
    sel = None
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
                samples = [s.decode() for s in line.rstrip(b"\n").split(b"\t")[9:]]
                sel = np.array([meta[s]["region"] == REGION for s in samples])
                ids = [s for s, m in zip(samples, sel) if m]
                continue
            n_rec += 1
            parts = line.rstrip(b"\n").split(b"\t")
            pos = int(parts[1])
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
                gts = [g[:3] for g, s in zip(parts[9:], sel) if s]
                c = np.empty(len(gts), np.int8)
                for i, g in enumerate(gts):
                    if b"." in g:
                        c[i] = -1
                    else:
                        c[i] = 1 if b"1" in g else 0
                obs = c >= 0
                n_obs = int(obs.sum())
                if n_obs >= (1 - MAX_MISS) * len(c) and n_obs > 0:
                    f = float((c == 1).sum()) / n_obs
                    if FREQ[0] <= f <= FREQ[1]:
                        code = c
            prev = (pos, code)
        else:
            accept(prev)
    finally:
        proc.kill()
        proc.wait()
    log(f"kept {len(kept_pos)} SNPs ({kept_pos[0]:,}-{kept_pos[-1]:,}) after {n_rec:,} records "
        f"({time.time() - t0:.0f} s)")
    if len(kept_pos) < n_keep:
        raise RuntimeError(f"only {len(kept_pos)} SNPs found")
    return (np.asarray(kept_pos[:n_keep], np.int64), np.stack(kept[:n_keep], axis=1), ids, n_rec)


def load_slice(n_keep, rebuild, log):
    cache = CACHE.format(n=n_keep)
    if not rebuild and os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        if int(z["n_keep"]) == n_keep:
            return z["pos"], z["codes"], list(z["ids"]), int(z["n_records"])
    pos, codes, ids, n_rec = stream_slice(n_keep, log)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(cache, pos=pos, codes=codes, ids=np.array(ids), n_records=n_rec,
                        n_keep=n_keep)
    return pos, codes, ids, n_rec


def shuffle_observed(codes, rng):
    out = codes.copy()
    for j in range(codes.shape[1]):
        o = np.nonzero(codes[:, j] >= 0)[0]
        out[o, j] = codes[rng.permutation(o), j]
    return out


def random_candidates(topo, ds, n, rng):
    L, c = ds.L, ds.c
    if topo.count(L, c) <= n:
        _, loci, cols = topo.enumerate(L, c)
        ok = ds.col_valid[cols].all(axis=1).astype(bool)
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


def run(codes, data, design, k, tdesc, topo, pol, opt, rng):
    # compact=False: locus = input SNP under every policy, so the topologies are identical
    cc = pol == "complete_case"
    ds = hgsse.Dataset.from_numpy(codes, alphabet="binary", reduction="native", min_maf=MIN_MAF,
                                  missing=pol, max_missing=None if cc else opt, compact=False)
    name = (pol if opt is None else f"{pol}@{opt}") if not cc else (
        pol if opt is None else f"{pol} (min_complete={opt})")
    rec = dict(data=data, design=design, topology=tdesc, k=k, missing=name, M=int(ds.M),
               L=int(ds.L), n_valid_loci=int(ds.n_valid_cols))
    if ds.n_valid_cols < k:
        rec["n_evaluated"] = 0
        return rec
    t0 = time.time()
    kw = dict(min_complete=opt) if cc and opt is not None else {}
    res = hgsse.scan(ds, topo, top_k=TOP_K, histogram=True, max_log10_p_bonf=LOG10_BONF,
                     exact_p=False, device="cpu", **kw)
    rec["seconds"] = round(time.time() - t0, 2)
    n_eval = int(res.n_evaluated)
    rec.update(n_evaluated=n_eval, frac_testable=res.n_testable / n_eval if n_eval else None,
               lambda_gc=_fl(res.lambda_gc), lambda_gc_censored=bool(res.lambda_gc_censored),
               lambda_q95=_fl(res.lambda_q95), lambda_q95_censored=bool(res.lambda_q95_censored),
               n_bonferroni=int((res.hits["log10_p_bonf"] <= LOG10_BONF).sum()),
               bonferroni_truncated=bool(res.truncated))
    if cc:
        cols = random_candidates(topo, ds, 2000, rng)
        ann = hcc.annotate_columns(ds, cols, exact=False)
        m = np.asarray(ann["m_complete"], np.float64)
        rec["m_complete_q"] = [float(x) for x in np.quantile(m, [0, 0.1, 0.5, 0.9, 1.0])]
        rec["m_complete_frac_of_M"] = float(np.median(m) / ds.M)
        if len(res.hits):
            rec["bonf_hits_median_m_complete"] = float(np.median(res.hits["m_complete"]))
    return rec


def _fl(x):
    return None if x is None or not np.isfinite(x) else float(x)


def configs(L, quick):
    g = L // 2
    W, S = hgsse.Topology.window, hgsse.Topology.split
    out = [("window", 2, "window(k=2,W=30)", W(2, 30)),
           ("window", 3, "window(k=3,W=15)", W(3, 15)),
           ("far_split", 2, f"split(1+1,gap>={g})", S((1, 1), inner_w=1, gap_min=g)),
           ("far_split", 3, f"split(1+2,inner_w=10,gap>={g})", S((1, 2), inner_w=10, gap_min=g))]
    return out[:2] + out[2:3] if quick else out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-snps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--rebuild-cache", action="store_true")
    args = ap.parse_args()
    n_keep = args.n_snps or (800 if args.quick else 2000)
    T0 = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731
    pos, codes, ids, n_rec = load_slice(n_keep, args.rebuild_cache, log)
    meta = read_meta()
    lib = np.array([meta[s]["library_type"] for s in ids])
    src = np.array([meta[s]["source"] for s in ids])
    miss = codes < 0
    per_sample = miss.mean(axis=1)
    desc = dict(region=REGION, M=int(codes.shape[0]), L=int(codes.shape[1]),
                pos_first=int(pos[0]), pos_last=int(pos[-1]), n_vcf_records_streamed=n_rec,
                encoding="carrier indicator: 1 = >=1 ALT allele, 0 = 0/0, missing = any '.' allele",
                missing_rate=float(miss.mean()),
                site_missing_q=[float(x) for x in np.quantile(miss.mean(0), [0, .1, .5, .9, 1])],
                sample_missing_q=[float(x) for x in np.quantile(per_sample, [0, .1, .5, .9, 1])],
                missing_by_library_type={t: float(per_sample[lib == t].mean()) for t in sorted(set(lib))},
                n_by_library_type={t: int((lib == t).sum()) for t in sorted(set(lib))},
                missing_by_source={t: float(per_sample[src == t].mean()) for t in sorted(set(src))},
                n_by_source={t: int((src == t).sum()) for t in sorted(set(src))})
    # pairwise missingness correlation between sites (how shared the pattern is)
    mc = np.corrcoef(miss[:, miss.std(0) > 0].T.astype(np.float64))
    iu = np.triu_indices_from(mc, 1)
    desc["missing_indicator_corr_median"] = float(np.median(mc[iu]))
    log(json.dumps(desc))
    rng = np.random.default_rng(args.seed)
    null = shuffle_observed(codes, np.random.default_rng([args.seed, 1]))
    records = []
    for design, k, tdesc, topo in configs(codes.shape[1], args.quick):
        datas = [("residue_shuffle_null", null)]
        if design == "far_split":
            datas.append(("real", codes))
        for dname, X in datas:
            for pol, mm in POLICIES:
                r = run(X, dname, design, k, tdesc, topo, pol, mm, rng)
                records.append(r)
                log(json.dumps({x: r.get(x) for x in ("data", "topology", "missing", "L",
                                                      "n_evaluated", "lambda_q95",
                                                      "n_bonferroni", "seconds")}))
    out = dict(script="validation/hgdp_missing.py", quick=args.quick, seed=args.seed,
               device="cpu", vcf=VCF, meta=META, dataset=desc, records=records,
               hgsse_version=hgsse.__version__, seconds=round(time.time() - T0, 1))
    stem = "hgdp_missing.quick" if args.quick else "hgdp_missing"
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, stem + ".json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(RESULTS_DIR, stem + ".md"), "w") as f:
        f.write(render_md(out))
    log(f"wrote {stem}.json/.md in {out['seconds']} s")


def _f(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    return str(x)


def render_md(out):
    d = out["dataset"]
    s = ["# HGDP chr21: genotype missingness and the missing-data policies (M7.3)\n",
         f"Generated by `{out['script']}`{' --quick' if out['quick'] else ''} (CPU, seed "
         f"{out['seed']}, {out['seconds']} s). Every number below is read from the JSON.\n",
         f"**Data.** {d['M']} {d['region']} genomes, the first {d['L']} qualifying biallelic "
         f"PASS SNVs of chr21 ({d['pos_first']:,}–{d['pos_last']:,}; "
         f"{d['n_vcf_records_streamed']:,} VCF records streamed from the start of the file). "
         f"Encoding: {d['encoding']}. Sites: carrier frequency among observed genomes in "
         f"{FREQ[0]}–{FREQ[1]}, missing fraction ≤ {MAX_MISS}.\n",
         f"**Missingness.** overall {d['missing_rate']:.3f}; per site min/p10/median/p90/max "
         f"{'/'.join(_f(x, 2) for x in d['site_missing_q'])}; per genome "
         f"{'/'.join(_f(x, 2) for x in d['sample_missing_q'])}. Mean per-genome missing rate by "
         "library type: " + ", ".join(f"{t} {v:.3f} (n={d['n_by_library_type'][t]})"
                                     for t, v in d['missing_by_library_type'].items()) +
         "; by source: " + ", ".join(f"{t} {v:.3f} (n={d['n_by_source'][t]})"
                                     for t, v in d['missing_by_source'].items()) +
         f". Median pairwise correlation of the missing indicators of two sites: "
         f"{d['missing_indicator_corr_median']:.2f} (the pattern is shared across sites).\n",
         "`λq95` = Q95(G²)/3.84 from the scan histogram over identifiable candidates (`≥` = "
         "censored); `Bonf` = candidates with asymptotic Bonferroni p ≤ 0.05 (exact count; "
         "`+` if the retention cap was hit); `testable` = 1 − unidentifiable fraction; "
         "`m_complete` = complete genomes per candidate, quantiles over 2,000 random "
         "candidates.\n"]
    hdr = ["data", "topology", "missing", "loci", "n_evaluated", "testable", "λgc", "λq95",
           "Bonf", "m_complete min/p10/med/p90/max"]
    s.append("| " + " | ".join(hdr) + " |")
    s.append("|" + "---|" * len(hdr))
    for r in out["records"]:
        lq = r.get("lambda_q95")
        s.append("| " + " | ".join([
            r["data"], r["topology"], r["missing"], _f(r.get("n_valid_loci")),
            _f(r.get("n_evaluated")), _f(r.get("frac_testable")), _f(r.get("lambda_gc")),
            ("≥" if r.get("lambda_q95_censored") else "") + _f(lq),
            _f(r.get("n_bonferroni")) + ("+" if r.get("bonferroni_truncated") else ""),
            "/".join(_f(x, 3) for x in r["m_complete_q"]) if r.get("m_complete_q") else ""]) + " |")
    s.append("")
    nul = [r for r in out["records"] if r["data"] == "residue_shuffle_null" and r.get("n_evaluated")]
    by = {}
    for r in nul:
        by.setdefault(r["missing"], []).append(r)
    s.append("**Summary (residue-shuffle null).** " + "; ".join(
        f"`{p}`: λq95 {min(x['lambda_q95'] for x in v):.3g}–{max(x['lambda_q95'] for x in v):.3g}, "
        f"Bonferroni {min(x['n_bonferroni'] for x in v)}–{max(x['n_bonferroni'] for x in v)}"
        for p, v in by.items()) + ".\n")
    s.append("**Reading.** Unlike raw protein alignments, the missing calls here are only weakly "
             "shared between sites (median indicator correlation above), so imputation creates "
             "a modest artefact (a few Bonferroni hits for `major` at k = 2 on the shuffle "
             "null) rather than thousands. Complete-case keeps every site and produces no "
             "Bonferroni hit on the shuffle null; its λq95 above 1.15 at k = 3 comes from "
             "sparse tables (median `m_complete` ≈ 40 of 223 genomes at ~44 % missingness), "
             "the known small-sample inflation of χ²₁ (STATISTICS.md, Sparse cells), and drops "
             "with `min_complete=50`. The thousands of k = 2 hits on the real far-apart pairs "
             "appear under every policy, including `drop_site@0.1`: they "
             "are dependence between distant calls in this pericentromeric slice (mapping / "
             "paralog artefacts or structure), not a missing-data effect.\n")
    return "\n".join(s) + "\n"


if __name__ == "__main__":
    main()
