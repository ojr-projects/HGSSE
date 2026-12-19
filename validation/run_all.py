#!/usr/bin/env python
"""M7.7: run the validation scripts and build the cross-regime summary.

Run from the repository root:

    .venv/bin/python validation/run_all.py --summary-only            # rebuild SUMMARY.md from JSON
    .venv/bin/python validation/run_all.py --summary-only --summary-quick
        # rebuild SUMMARY.quick.md from the quick JSON (`--summary-quick` alone does the
        # same: without --quick it implies --summary-only and runs nothing)
    .venv/bin/python validation/run_all.py --quick                   # every script, quick mode
    .venv/bin/python validation/run_all.py --quick --summary-quick   # quick runs, then SUMMARY.quick.md
    .venv/bin/python validation/run_all.py --only twins --device cpu # one script, full mode
    .venv/bin/python validation/run_all.py --quick --outdir /tmp/x --compare
        # smoke test: quick runs whose outputs are moved to /tmp/x (the committed
        # results/*.quick.* files are restored afterwards) and compared with the committed
        # quick JSON, ignoring timing / provenance / device keys
    .venv/bin/python validation/run_all.py --list                    # the registered regimes

Regimes (26; `--list`): human_ld, human_strata, coalescent, yeast, hgdp_missing, hgdp_batch,
msa, msa_phylo, hivdb, hivdb_twins, selex, selex_replicates, selex_contrast, epistasis, gb1,
gb1_contrast, twins, twins_k3_exception, twins_external, twins_external_pathogen, allocator,
strata_m11 (M11), tarone (M12), contrast_m15 (M15), higher_order_controls (M13),
head_to_head (M14). Notes on the last five: strata_m11, tarone and contrast_m15 have no
`--device` (CPU only; the run log says "script has no --device option"); tarone's T4 and
contrast_m15's C2 / C5 compare against an older build only when one is given
(`--base-python DIR` / `--base DIR`, passed through as extra arguments), otherwise those
comparisons are skipped or made against the same build. higher_order_controls reads the
published landscapes and head_to_head needs the comparator binaries under
validation/cache/tools (gitignored; `--build-tools` rebuilds them from the read-only
archives); for head_to_head `--device cpu` is passed as `--no-gpu` (DEVICE_FLAGS).

Every script is run as a subprocess with its own command line (`--quick`, `--device` when
the script accepts that device; otherwise the script's default device is used and the run
log says so). Arguments the runner does not know are passed to every script run. The run
log (exit code, wall time, result files, device passed) is written to
`<log dir>/run_all[.quick].json`.

`SUMMARY.md` is generated from the full-run JSON files in validation/results/ (never from
hand-typed numbers): one cross-regime table, one paragraph per regime, and a "what the engine
can and cannot claim" section. Each number is followed in the per-regime source list by the
JSON file and the record filter / key it was read from. The scripts' statistics are not
changed by this runner.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results")

# (name, regime label, data kind). Order = order of the summary table.
SCRIPTS = [
    ("human_ld", "Human LD + population structure", "1000 Genomes phased haplotypes, chr21 + chr22"),
    ("human_strata", "Human structure: sample strata", "1000 Genomes haplotypes with pedigree labels"),
    ("coalescent", "Neutral coalescent haplotypes", "msprime / stdpopsim simulation (zero epistasis)"),
    ("yeast", "Relatedness (tetrads)", "yeast BYxRM segregant genotypes"),
    ("hgdp_missing", "Genotype missingness", "HGDP chr21 carrier genotypes with ./. calls"),
    ("hgdp_batch", "Technical batch + structure", "HGDP chr21 carrier genotypes, 54 populations"),
    ("msa", "Gapped protein MSAs", "HHblits a3m alignments, 4 fold-switching families"),
    ("msa_phylo", "Phylogeny (alignments)", "cleaned MSAs + IQ-TREE AliSim phylogeny nulls"),
    ("hivdb", "Clinical co-selection (HIV)", "Stanford HIVdb PI / NRTI / NNRTI isolates"),
    ("hivdb_twins", "HIV short-sequence k-twins", "Stanford HIVdb PI / NRTI / NNRTI isolates"),
    ("selex", "Selected libraries (SELEX)", "HT-SELEX reads, selected and background"),
    ("selex_replicates", "SELEX replication", "HT-SELEX cycles and independent libraries"),
    ("selex_contrast", "SELEX group contrast", "HT-SELEX selected vs background libraries"),
    ("epistasis", "Combinatorial libraries", "CH65, eqFP611, Tetrahymena complete libraries"),
    ("gb1", "Deep mutational scan (GB1)", "GB1 4-site 20^4 library with counts and fitness"),
    ("gb1_contrast", "GB1 group contrast", "GB1 4-site selected vs input resampled counts"),
    ("twins", "Matched local background (k-twins)", "1000G / yeast / SELEX / MSA / HGDP"),
    ("twins_k3_exception", "k = 3 twins tolerance exception",
     "1000G / coalescent segments, MSA phylogeny nulls, HGDP permuted; stored HIVdb"),
    ("twins_external", "Twins loosening, external data (part 1)",
     "Pfam SH3 / PDZ / WW / zf-C2H2, avGFP library, Neisseria MLST, 1000G chrMT"),
    ("twins_external_pathogen", "Twins loosening, pathogen data (part 2)",
     "SARS-CoV-2 (Nextstrain, RBD DMS), MalariaGEN Pf7 csp / pfcrt, CRyPTIC M. tuberculosis"),
    ("allocator", "Budget allocator (M8 plans)", "1000 Genomes founders, single ancestry and pooled"),
    ("strata_m11", "Exact stratified p and conditional score (M11)",
     "synthetic stratified tables and nulls; 1000 Genomes founders slice"),
    ("tarone", "Full Tarone testability (M12)",
     "synthetic nulls; 1000 Genomes / coalescent haplotype segments"),
    ("contrast_m15", "Two-group contrast exact p (M15)",
     "synthetic two-group tables and contrast scans"),
    ("higher_order_controls", "Higher-order positive controls (M13)",
     "combinatorial landscapes with published k ≥ 3 terms (CH65, CR9114, Omicron ACE2, …)"),
    ("head_to_head", "Head-to-head with PLINK 1.9 and BitEpi (M14)",
     "GAMETES benchmark sets; yeast BY×RM segregants"),
]
NAMES = [s[0] for s in SCRIPTS]

# Per-script translation of the runner's --device for scripts whose device switch is not a
# `--device {..}` option (read from --help as usual for the others). head_to_head.py uses the
# GPU when it can and has only `--no-gpu`.
DEVICE_FLAGS = {"head_to_head": {"cpu": ["--no-gpu"]}}

# Keys ignored when comparing a fresh quick JSON with the committed one.
IGNORE_KEY = re.compile(
    r"(^|_)(seconds|secs|time|timing|elapsed|provenance|git_head|git_commit|git|engine_tree_dirty|"
    r"argv|threads|hgsse_version|numpy|device|device_requested|device_reason|"
    r"stream_seconds|load_seconds|total_seconds|scan_seconds|engine_seconds|"
    r"filter_seconds|section_seconds|sum_section_seconds|"
    r"total_seconds_this_invocation|"
    # timings and machine state of the M11-M15 scripts (strata_m11, tarone, contrast_m15,
    # head_to_head): wall clock in s / ms / us, rates per second, timing ratios, load average
    r"s|ms|us|per_s|date|load|loadavg|load1|load5|wall|walls|wall_median|engine_median|"
    r"default_ratio|full_ratio|tilted_faster|state_before|state_start|state_end|"
    r"s_by_M|s_at_max_M)$")


# =======================================================================================
# Running
# =======================================================================================
def python_exe():
    for p in (os.path.join(REPO, ".venv", "bin", "python"),):
        if os.path.exists(p):
            return p
    try:
        common = subprocess.run(["git", "-C", REPO, "rev-parse", "--path-format=absolute",
                                 "--git-common-dir"], capture_output=True, text=True,
                                check=True).stdout.strip()
        p = os.path.join(os.path.dirname(common), ".venv", "bin", "python")
        if os.path.exists(p):
            return p
    except Exception:
        pass
    return sys.executable


def device_choices(py, name):
    """The --device choices a script accepts, read from its --help (empty: no --device)."""
    out = subprocess.run([py, os.path.join(HERE, name + ".py"), "--help"], capture_output=True,
                         text=True, cwd=REPO).stdout
    m = re.search(r"--device\s+\{([^}]*)\}", out)
    return m.group(1).split(",") if m else []


def result_paths(name, quick):
    stem = os.path.join(RESULTS, name + (".quick" if quick else ""))
    return stem + ".json", stem + ".md"


def run_one(py, name, quick, device, outdir, log_dir, extra):
    choices = device_choices(py, name)
    cmd = [py, os.path.join(HERE, name + ".py")]
    if quick:
        cmd.append("--quick")
    dev_used = "script default"
    if device and name in DEVICE_FLAGS:
        flags = DEVICE_FLAGS[name].get(device)
        if flags:
            cmd += flags
            dev_used = f"{device} (via {' '.join(flags)})"
        else:
            dev_used = f"script default ({device} has no flag; accepts {', '.join(DEVICE_FLAGS[name])})"
    elif device and choices:
        if device in choices:
            cmd += ["--device", device]
            dev_used = device
        elif device == "auto":
            dev_used = f"script default (accepts {'/'.join(choices)}, not auto)"
        else:
            dev_used = f"script default ({device} not accepted)"
    elif device:
        dev_used = "script has no --device option"
    cmd += extra
    paths = result_paths(name, quick)
    backup = {}
    if outdir:
        for p in paths:
            if os.path.exists(p):
                b = p + ".run_all_backup"
                shutil.copy2(p, b)
                backup[p] = b
    log_path = os.path.join(log_dir, f"{name}{'.quick' if quick else ''}.log")
    t0 = time.time()
    with open(log_path, "w") as lf:
        proc = subprocess.run(cmd, cwd=REPO, stdout=lf, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    produced = []
    for p in paths:
        if os.path.exists(p) and os.path.getmtime(p) >= t0 - 1:
            if outdir:
                dst = os.path.join(outdir, os.path.basename(p))
                shutil.copy2(p, dst)
                produced.append(dst)
            else:
                produced.append(os.path.relpath(p, REPO))
    for p, b in backup.items():  # restore the committed files
        shutil.move(b, p)
    rec = dict(script=f"validation/{name}.py", command=" ".join(cmd[1:]), exit_code=proc.returncode,
               wall_seconds=round(wall, 1), device_passed=dev_used, device_choices=choices,
               result_files=produced, log=log_path)
    print(f"[run_all] {name:22s} exit {proc.returncode} {wall:8.1f} s  device: {dev_used}  "
          f"-> {', '.join(produced) or 'no result file'}", flush=True)
    return rec


def _num_close(a, b, rtol=1e-6, atol=1e-9):
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return True
        return abs(a - b) <= atol + rtol * max(abs(a), abs(b))
    return a == b


def json_diff(a, b, path="", out=None, limit=200):
    """Leaf differences between two JSON trees, ignoring timing / provenance / device keys."""
    if out is None:
        out = []
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if IGNORE_KEY.search(str(k)):
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: {'missing in new' if k not in b else 'new key'}")
                continue
            json_diff(a[k], b[k], f"{path}/{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: list length {len(a)} -> {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            json_diff(x, y, f"{path}[{i}]", out, limit)
    else:
        if not _num_close(a, b):
            sa, sb = json.dumps(a)[:60], json.dumps(b)[:60]
            out.append(f"{path}: {sa} -> {sb}")
    return out


def compare_with_committed(rec, name, quick):
    new = [p for p in rec["result_files"] if p.endswith(".json")]
    old = result_paths(name, quick)[0]
    if not new or not os.path.exists(old):
        rec["compare"] = "not compared (no new JSON or no committed JSON)"
        return
    new_p = new[0] if os.path.isabs(new[0]) else os.path.join(REPO, new[0])
    try:
        committed = json.loads(subprocess.run(
            ["git", "-C", REPO, "show", "HEAD:" + os.path.relpath(old, REPO)],
            capture_output=True, text=True, check=True).stdout)
    except Exception:
        with open(old) as f:
            committed = json.load(f)
    with open(new_p) as f:
        fresh = json.load(f)
    d = json_diff(committed, fresh)
    rec["compare"] = dict(n_differences=len(d), first=d[:25],
                          truncated=len(d) >= 200)


# =======================================================================================
# Summary: helpers
# =======================================================================================
def load(name, quick=False):
    p = result_paths(name, quick)[0]
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


class Src:
    """Collects '<file>: <selector> -> <keys>' lines for one regime."""

    def __init__(self, fname):
        self.fname = fname.replace(".json", ".quick.json") if QUICK else fname
        self.lines = []

    def add(self, what, selector, keys):
        self.lines.append(f"{what}: `{self.fname}` {selector} → `{keys}`")


def sel(recs, **flt):
    """Records matching every filter (callable or value)."""
    out = []
    for r in recs:
        ok = True
        for k, v in flt.items():
            rv = r.get(k)
            if callable(v):
                if not v(rv):
                    ok = False
                    break
            elif rv != v:
                ok = False
                break
        if ok:
            out.append(r)
    return out


def one(recs, **flt):
    m = sel(recs, **flt)
    if len(m) != 1:
        raise LookupError(f"{len(m)} records match {flt}")
    return m[0]


def fstr(flt):
    return "records[" + ", ".join(f"{k}={v!r}" for k, v in flt.items() if not callable(v)) + "]"


def g(x, nd=3):
    """Number with nd significant figures (ints with thousands separators)."""
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, float):
        if not math.isfinite(x):
            return "n/a"
        if x == 0:
            return "0"
        if abs(x) >= 10 ** nd:
            return f"{x:,.0f}"
        s = f"{x:.{nd}g}"
        if "e" in s:
            return f"{x:.2e}"
        return s
    return str(x)


def lam(r, key="lambda_q95"):
    v = r.get(key)
    cens = r.get(key + "_censored") or r.get(key + "_saturated")
    return ("≥" if cens else "") + g(v)


def hits(r, key="n_bonferroni_asym"):
    v = r.get(key)
    if v is None:
        return "n/a"
    trunc = (r.get("hits_censored") or r.get("bonferroni_truncated") or r.get("retained_saturated")
             or r.get("truncated"))
    return ("≥" if trunc else "") + g(int(v))


def pct(x, nd=1):
    return "n/a" if x is None else f"{100 * x:.{nd}f}%"


def rng(vals, nd=3):
    v = [x for x in vals if x is not None and isinstance(x, (int, float)) and math.isfinite(x)]
    if not v:
        return "n/a"
    lo, hi = min(v), max(v)
    return g(lo, nd) if g(lo, nd) == g(hi, nd) else f"{g(lo, nd)}–{g(hi, nd)}"


def slash(vals):
    return " / ".join(vals)


def verdict(ok):
    return {True: "PASS", False: "FAIL", None: "n/a"}[ok]


# Quick summary (--summary-quick). The quick JSON comes from smaller designs (fewer orders,
# datasets, replicates or draws), so some records an extractor reads in the full JSON do not
# exist there. The helpers below adapt the order lists to what the quick JSON holds and turn a
# row or paragraph whose records are absent into "not in quick run". In a full build (QUICK
# False) every helper is the identity: it returns the full-run values unchanged and lets any
# lookup error propagate, so SUMMARY.md is unaffected.
QUICK = False
NQ = "not in quick run"
_QUICK_GAPS = (LookupError, ValueError, TypeError, ZeroDivisionError)


def avail(ks, R, **flt):
    """The orders in ks that have a record matching flt (full build: ks unchanged)."""
    if not QUICK:
        return list(ks)
    return [k for k in ks if sel(R, k=k, **flt)]


def korders(ks):
    """'2–5' for [2, 3, 4, 5]; '3' for [3]."""
    return f"{ks[0]}–{ks[-1]}" if len(ks) > 1 else str(ks[0])


def qopt(fn):
    """fn(); in a quick build, None when its records are absent."""
    if not QUICK:
        return fn()
    try:
        return fn()
    except _QUICK_GAPS:
        return None


def qrow(build, design, gate, src=None):
    """build() -> row dict; in a quick build, a 'not in quick run' row when it fails."""
    if not QUICK:
        return build()
    try:
        return build()
    except _QUICK_GAPS as e:
        if src is not None:
            src.lines.append(f"{NQ}: row '{design}' ({type(e).__name__}: {e})")
        return dict(design=design, M=NQ, L=NQ, orders=NQ, before=NQ, treatment=NQ, after=NQ,
                    hits=NQ, testable=NQ, gate=gate, ok=None, nq=True)


def qpara(build):
    """build() -> paragraph; in a quick build, a 'not in quick run' note when it fails."""
    if not QUICK:
        return build()
    try:
        return build()
    except _QUICK_GAPS as e:
        return (f"*Paragraph {NQ}:* it reads records the quick JSON does not hold "
                f"({type(e).__name__}: {e}). The table rows show what the quick design covers.")


# =======================================================================================
# Summary: one extractor per regime. Each returns dict(rows=[...], paragraph=str,
# sources=[...], meta=...). A row: dict(design, M, L, orders, before, treatment, after,
# hits, testable, gate, ok).
# =======================================================================================
def ex_human_ld(d):
    R, s = d["records"], Src("human_ld.json")
    topo = {2: "split(1+1,gap>=5000)", 3: "split(1+2,inner_w=10,gap>=5000)",
            4: "split(2+2,inner_w=10,gap>=5000)", 5: "split(2+3,inner_w=5,gap>=5000)"}
    ks = [2, 3, 4, 5]
    if QUICK:  # quick design: k = 2–4, one shorter-gap split topology per order
        scan = sel(R, subset="EUR", design="cross_chr", lambda_q95=lambda v: v is not None)
        ks = sorted({r["k"] for r in scan})
        topo = {k: one(scan, k=k)["topology"] for k in ks}

    def arm(sub):
        return {k: one(R, subset=sub, design="cross_chr", topology=topo[k], k=k,
                       lambda_q95=lambda v: v is not None) for k in ks}
    eur, pool = arm("EUR"), arm("POOLED")
    s.add("cross-chr λ_q95, Bonferroni, unidentifiable", "records[subset='EUR'|'POOLED', "
          "design='cross_chr', topology=split(..., gap>=5000), k=2..5, scan records (with "
          "lambda_q95)]" if not QUICK else "records[subset='EUR'|'POOLED', design='cross_chr', "
          f"topology in {sorted(topo.values())}, k={korders(ks)}, scan records (with lambda_q95)]",
          "lambda_q95, n_bonferroni_asym, n_bonferroni_local, frac_unidentifiable, rej_local_05")
    k24 = [k for k in (2, 3, 4) if k in ks]
    ok_eur = all(eur[k]["lambda_q95"] <= 1.15 for k in k24) and \
        sum(eur[k]["n_bonferroni_asym"] for k in ks) == 0
    ok_loc = all(pool[k]["n_bonferroni_local"] <= 5 for k in ks)
    rows = [
        dict(design="cross-chr tuples, single ancestry (EUR)", M=g(eur[2]["M"]), L=g(eur[2]["L"]),
             orders=korders(ks), before=slash(lam(eur[k]) for k in ks), treatment="none needed",
             after="—", hits=slash(hits(eur[k]) for k in ks),
             testable=slash(pct(1 - eur[k]["frac_unidentifiable"], 1) for k in ks),
             gate=f"λ_q95 ≤ 1.15 at k = {korders(k24)} and 0 Bonferroni hits", ok=ok_eur),
        dict(design="cross-chr tuples, 5 continents pooled (POOLED)", M=g(pool[2]["M"]),
             L=g(pool[2]["L"]), orders=korders(ks), before=slash(lam(pool[k]) for k in ks),
             treatment="site-side local null",
             after="5 % rate " + slash(pct(pool[k]["rej_local_05"]) for k in ks),
             hits=slash(hits(pool[k]) for k in ks) + " → local " +
             slash(g(pool[k]["n_bonferroni_local"]) for k in ks),
             testable=slash(pct(1 - pool[k]["frac_unidentifiable"], 0) for k in ks),
             gate="local null leaves ≤ 5 Bonferroni hits per order (expected to fail)", ok=ok_loc),
    ]
    para = (f"Within one ancestry, cross-chromosome tuples (an exact null) read λ_q95 "
            f"{slash(lam(eur[k]) for k in ks)} at k = {korders(ks)} with "
            f"{sum(eur[k]['n_bonferroni_asym'] for k in ks)} Bonferroni hits: the tail is "
            f"calibrated at k = 2–4 and anti-conservative at k = 5, where almost every table is "
            f"sparse (testable {pct(1 - eur[ks[-1]]['frac_unidentifiable'], 2)}"
            f"{'' if ks[-1] == 5 else f' at k = {ks[-1]}'}). Pooling five "
            f"continents inflates every order (λ_q95 {slash(lam(pool[k]) for k in ks)}); the "
            f"site-side local null restores the bulk 5 % rate "
            f"({slash(pct(pool[k]['rej_local_05']) for k in ks)}) but not the Bonferroni tail "
            f"({slash(g(pool[k]['n_bonferroni_local']) for k in ks)} hits remain). The median "
            f"λ_gc misreads sparse tables as inflation (EUR λ_gc "
            f"{slash(lam(eur[k], 'lambda_gc') for k in ks)}); read λ_q95. Dense within-chromosome "
            "windows are not a null: real haplotype blocks carry genuine, replicable k-way "
            "log-linear terms (see the coalescent row). Write-up: `human_ld.md`, Answers 1–4.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_human_strata(d):
    R, s = d["records"], Src("human_strata.json")
    ks = avail([2, 3, 4, 5], R, subset="POOLED_MAGE", labeling="super", design="cross_chr")

    def arm(sub, lab):
        return {k: one(R, subset=sub, labeling=lab, design="cross_chr", k=k) for k in ks}
    p0, p1 = arm("POOLED_MAGE", "none"), arm("POOLED_MAGE", "super")
    a1, f1 = arm("ALL", "super"), arm("FOUNDERS", "super")
    s.add("cross-chr λ_q95 / Bonferroni / testable", "records[subset in POOLED_MAGE, ALL, "
          "FOUNDERS; labeling in none, super; design='cross_chr'; k=2..5]",
          "lambda_q95 (lambda_source), n_bonferroni_asym, truncated, testable_fraction")
    ok1 = all(p1[k]["lambda_q95"] <= 1.15 for k in (2, 3, 4)) and \
        all(p1[k]["n_bonferroni_asym"] <= 1 for k in ks)
    ok2 = all(a1[k]["lambda_q95"] <= 1.15 for k in (2, 3, 4))
    rows = [
        dict(design="cross-chr, pooled continents (POOLED_MAGE)", M=g(p0[2]["M"]), L=g(p0[2]["L"]),
             orders=korders(ks), before=slash(lam(p0[k]) for k in ks),
             treatment="sample strata (super-population, g2_common)",
             after=slash(lam(p1[k]) for k in ks),
             hits=slash(hits(p0[k]) for k in ks) + " → " + slash(hits(p1[k]) for k in ks),
             testable=slash(pct(p1[k]["testable_fraction"], 0) for k in ks),
             gate="strata: λ_q95 ≤ 1.15 at k = 2–4, ≤ 1 Bonferroni hit per order", ok=ok1),
        dict(design="cross-chr, all samples incl. 612 offspring (ALL) with super strata",
             M=g(a1[2]["M"]), L=g(a1[2]["L"]), orders=korders(ks),
             before=slash(lam(a1[k]) for k in ks), treatment="founders only (FOUNDERS, super strata)",
             after=slash(lam(f1[k]) for k in ks),
             hits=slash(hits(a1[k]) for k in ks) + " → " + slash(hits(f1[k]) for k in ks),
             testable=slash(pct(f1[k]["testable_fraction"], 0) for k in ks),
             gate="strata alone fix relatedness: λ_q95 ≤ 1.15 at k = 2–4 (expected to fail)",
             ok=ok2),
    ]
    para = (f"Super-population strata return pooled cross-chromosome tuples to the single-ancestry "
            f"level at every order: λ_q95 {slash(lam(p0[k]) for k in ks)} → "
            f"{slash(lam(p1[k]) for k in ks)} (k = {korders(ks)}) and Bonferroni hits "
            f"{slash(hits(p0[k]) for k in ks)} → {slash(hits(p1[k]) for k in ks)}. Strata do not "
            f"fix relatedness: with offspring included, λ_q95 stays at "
            f"{slash(lam(a1[k]) for k in ks)} against {slash(lam(f1[k]) for k in ks)} for "
            "founders only; the remedy is one sample per family. With 26-population strata the "
            "χ²₁ reference of g2_common is anti-conservative at k = 4; use the exact p there. "
            "Strata do not remove within-window haplotype terms (LD). Write-up: "
            "`human_strata.md`, Plain statements 1–4.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_coalescent(d):
    R, s = d["records"], Src("coalescent.json")
    ks = avail([2, 3, 4], R, subset="OOA_POOLED", design="cross_chr", arm="strata",
               strata="population labels")
    no = {k: one(R, subset="OOA_POOLED", design="cross_chr", arm="strata", strata="none", k=k)
          for k in ks}
    st = {k: one(R, subset="OOA_POOLED", design="cross_chr", arm="strata",
                 strata="population labels", k=k) for k in ks}
    wk = avail([3, 4], R, subset="OOA_POOLED", design="window", arm="strata",
               strata="population labels")
    w0 = {k: one(R, subset="OOA_POOLED", design="window", arm="strata", strata="none", k=k)
          for k in wk}
    w1 = {k: one(R, subset="OOA_POOLED", design="window", arm="strata",
                 strata="population labels", k=k) for k in wk}
    ek = avail([3, 4], R, subset="OOA_EUR", design="window", arm=None)
    eur = {k: one(R, subset="OOA_EUR", design="window", k=k, arm=None) for k in ek}
    s.add("strata arm", "records[subset='OOA_POOLED', arm='strata', design in cross_chr/window, "
          "strata in none/'population labels', k]", "lambda_q95, n_bonferroni_asym, hits_censored")
    s.add("single-ancestry windows", "records[subset='OOA_EUR', design='window', arm absent, k=3,4]",
          "lambda_q95, n_bonferroni_asym, n_bonferroni_index, rep_frac_bonf_same_sign")
    ok1 = all(st[k]["lambda_q95"] <= 1.15 and st[k]["n_bonferroni_asym"] == 0 for k in ks)
    ok2 = all(w1[k]["n_bonferroni_asym"] <= 5 for k in wk)
    rows = [
        dict(design="simulated cross-chr, 4 populations pooled (OOA_POOLED)", M=g(no[2]["M"]),
             L=g(no[2]["L"]), orders=korders(ks), before=slash(lam(no[k]) for k in ks),
             treatment="sample strata (true population labels)", after=slash(lam(st[k]) for k in ks),
             hits=slash(hits(no[k]) for k in ks) + " → " + slash(hits(st[k]) for k in ks),
             testable=slash(pct(1 - st[k]["frac_unidentifiable"], 0) for k in ks),
             gate=f"strata: λ_q95 ≤ 1.15 and 0 Bonferroni hits, k = {korders(ks)}", ok=ok1),
        dict(design="simulated dense windows (k = 3 W = 30, k = 4 W = 20), pooled",
             M=g(w0[3]["M"]), L=g(w0[3]["L"]), orders=korders(wk),
             before=slash(lam(w0[k]) for k in wk),
             treatment="sample strata (true labels)", after=slash(lam(w1[k]) for k in wk),
             hits=slash(hits(w0[k]) for k in wk) + " → " + slash(hits(w1[k]) for k in wk),
             testable=slash(pct(1 - w1[k]["frac_unidentifiable"], 0) for k in wk),
             gate="any treatment removes neutral window terms (expected to fail)", ok=ok2),
    ]
    para = (f"A neutral coalescent model with zero epistasis reproduces both real phenomena. "
            f"Dense single-ancestry windows (OOA_EUR) give λ_q95 {slash(lam(eur[k]) for k in ek)} "
            f"and {slash(hits(eur[k]) for k in ek)} Bonferroni hits at k = "
            f"{slash(str(k) for k in ek)}, and the hits "
            f"replicate across independent halves (same-sign Bonferroni replication "
            f"{slash(pct(eur[k].get('rep_frac_bonf_same_sign'), 0) for k in ek)}): replication "
            f"says nothing about interaction. Pooled populations inflate cross-chromosome tuples "
            f"at every order (λ_q95 {slash(lam(no[k]) for k in ks)}), and true-label strata "
            f"remove that completely ({slash(lam(st[k]) for k in ks)}, "
            f"{slash(hits(st[k]) for k in ks)} hits) but leave the window terms "
            f"({slash(hits(w1[k]) for k in wk)} hits at k = {slash(str(k) for k in wk)}). "
            "Write-up: `coalescent.md`, "
            "Answers (a)–(c).")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_yeast(d):
    R, s = d["records"], Src("yeast.json")
    ks = avail([2, 3, 4, 5], R, subset="one_per_tetrad", design="cross_chr")
    a = {k: one(R, subset="all", design="cross_chr", k=k) for k in ks}
    t = {k: one(R, subset="one_per_tetrad", design="cross_chr", k=k) for k in ks}
    s.add("cross-chr λ / Bonferroni", "records[design='cross_chr', subset in all/one_per_tetrad, "
          "k=2..5]", "lambda_gc, lambda_q95, n_bonferroni_asym")
    ok = all(0.95 <= t[k]["lambda_gc"] <= 1.05 and t[k]["lambda_q95"] <= 1.05 for k in ks)
    rows = [dict(design="cross-chr tuples, segregants incl. siblings (all)", M=g(a[2]["M"]),
                 L=g(a[2].get("n_markers_in_layout")) + " markers", orders=korders(ks),
                 before="λ_gc " + slash(lam(a[k], "lambda_gc") for k in ks) + "; λ_q95 "
                 + slash(lam(a[k]) for k in ks),
                 treatment=f"one segregant per true tetrad (M = {g(t[2]['M'])})",
                 after="λ_gc " + slash(lam(t[k], "lambda_gc") for k in ks) + "; λ_q95 "
                 + slash(lam(t[k]) for k in ks),
                 hits=slash(hits(a[k]) for k in ks) + " → " + slash(hits(t[k]) for k in ks),
                 testable=slash(pct(1 - t[k]["frac_unidentifiable"], 0) for k in ks),
                 gate=f"de-duplicated: λ_gc in 0.95–1.05 and λ_q95 ≤ 1.05 at k = {korders(ks)}",
                 ok=ok)]
    para = (f"Sibling spores (2:2 segregation within tetrads) inflate even orders and deflate odd "
            f"ones on a structure-free cross: λ_gc {slash(lam(a[k], 'lambda_gc') for k in ks)} at "
            f"k = {korders(ks)}. One segregant per true tetrad restores "
            f"{slash(lam(t[k], 'lambda_gc') for k in ks)}. Tetrads cannot be sample strata "
            "(at most 4 spores; with min_stratum_size 2 the stratified scan is worse than none), "
            "so relatedness needs de-duplication, not strata. The few remaining k = 2 Bonferroni "
            "pairs (chr6–chr10) replicate across tetrad-disjoint halves and are candidate "
            "segregation distortion, not engine error. Dense recombination LD leaves nearly every "
            "k ≥ 3 window table unidentifiable. Write-up: `yeast.md`, Answers.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_hgdp_missing(d):
    R, s = d["records"], Src("hgdp_missing.json")
    pol = ["major", "drop_site@0.3", "complete_case"]
    null = {p: sel(R, data="residue_shuffle_null", missing=p) for p in pol}
    far = (lambda t: t.startswith("split(1+1,")) if QUICK else "split(1+1,gap>=1000)"
    real_cc = one(R, data="real", missing="complete_case", topology=far)
    ntopo = len(null["complete_case"])
    s.add("shuffle-null λ_q95 / Bonferroni per policy", "records[data='residue_shuffle_null', "
          f"missing=policy] (all {ntopo} topologies)", "lambda_q95, n_bonferroni, frac_testable")
    s.add("real far pairs", "records[data='real', missing='complete_case', "
          f"topology={real_cc['topology']!r}]", "lambda_q95, n_bonferroni")
    bkey = "n_bonferroni" if "n_bonferroni" in R[0] else "n_bonferroni_asym"
    ok = sum(r.get(bkey) or 0 for r in null["complete_case"]) == 0
    M = d["dataset"].get("M") or d["dataset"].get("n_samples")
    rows = [dict(design=f"residue-shuffle null (real missingness kept), {ntopo} designs",
                 M=g(M), L=g(d["dataset"].get("n_sites") or d["dataset"].get("L")), orders="2–3",
                 before="major " + rng([r["lambda_q95"] for r in null["major"]]),
                 treatment="missing='complete_case'",
                 after=rng([r["lambda_q95"] for r in null["complete_case"]]),
                 hits=f"{sum(r.get(bkey) or 0 for r in null['major'])} → "
                 f"{sum(r.get(bkey) or 0 for r in null['complete_case'])}",
                 testable=rng([r.get("frac_testable") for r in null["complete_case"]], 2),
                 gate="complete-case: 0 Bonferroni hits on the shuffle null", ok=ok)]
    para = (f"On 223 East Asian HGDP genomes at ~44 % missing calls, imputation (`major`) gives "
            f"{sum(r.get(bkey) or 0 for r in null['major'])} Bonferroni hits on the residue-shuffle "
            f"null (missing calls are weakly shared between sites, so the artefact is small, unlike "
            f"alignment gaps); complete-case counting keeps every site and gives "
            f"{sum(r.get(bkey) or 0 for r in null['complete_case'])}, with λ_q95 "
            f"{rng([r['lambda_q95'] for r in null['complete_case']])} (the upper end is sparse "
            f"complete-case tables at k = 3, testable fraction down to "
            f"{g(min(r.get('frac_testable') for r in null['complete_case']), 2)}). Real far-apart "
            f"pairs keep {g(real_cc.get(bkey))} Bonferroni hits under every policy: that is "
            "population structure, not missingness. Write-up: `hgdp_missing.md`.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_hgdp_batch(d):
    R, s = d["records"], Src("hgdp_batch.json")
    ks = [2, 3]

    def r_(sub, st, k):
        return one(R, subset=sub, design="far_split", strata=st, k=k, missing="complete_case")
    n = {k: r_("BALANCED_3REG", "none", k) for k in ks}
    rg = {k: r_("BALANCED_3REG", "region", k) for k in ks}
    lb = {k: r_("BALANCED_3REG", "region_x_library_type", k) for k in ks}
    flat = qopt(lambda: {k: r_("BALANCED_3REG", "population_flat", k) for k in ks})
    hier = qopt(lambda: {k: r_("BALANCED_3REG", "region_x_population", k) for k in ks})
    s.add("far-split strata comparison", "records[subset='BALANCED_3REG', design='far_split', "
          "missing='complete_case', strata in none/region/region_x_library_type/population_flat/"
          "region_x_population, k=2,3]", "lambda_q95, n_bonferroni_asym, bonferroni_truncated")
    ok1 = all(rg[k]["lambda_q95"] <= 1.2 and rg[k]["n_bonferroni_asym"] == 0 for k in ks)
    rows = [
        dict(design="far-split pairs/triples, 3 regions (BALANCED_3REG), complete-case",
             M=g(n[2]["M"]), L=g(n[2]["L"]), orders="2–3", before=slash(lam(n[k]) for k in ks),
             treatment="region strata (region × library_type)",
             after=slash(lam(rg[k]) for k in ks) + " (" + slash(lam(lb[k]) for k in ks) + ")",
             hits=slash(hits(n[k]) for k in ks) + " → " + slash(hits(rg[k]) for k in ks),
             testable=slash(pct(rg[k]["n_testable"] / rg[k]["n_evaluated"], 0) for k in ks),
             gate="region strata: λ_q95 ≤ 1.2 and 0 Bonferroni hits", ok=ok1),
        qrow(lambda: dict(
            design="same, flat population labels with small='merge'", M=g(n[2]["M"]),
            L=g(n[2]["L"]), orders="2–3", before=slash(lam(n[k]) for k in ks),
            treatment="flat `population` labels (global remainder '*')",
            after=slash(lam(flat[k]) for k in ks) + " (hierarchical region→population "
            + slash(lam(hier[k]) for k in ks) + ")",
            hits=slash(hits(n[k]) for k in ks) + " → " + slash(hits(flat[k]) for k in ks),
            testable="—", gate="flat labels restore calibration (expected to fail)",
            ok=all(flat[k]["lambda_q95"] <= 1.2 for k in ks)),
            "same, flat population labels with small='merge'",
            "flat labels restore calibration (expected to fail)", s),
    ]
    flat_txt = f"{lam(flat[2])} ({hits(flat[2])} hits)" if flat is not None else NQ
    hier_txt = lam(hier[2]) if hier is not None else NQ  # None only in a quick build
    para = (f"Region strata remove continental structure on far-apart pairs (λ_q95 "
            f"{lam(n[2])} → {lam(rg[2])} at k = 2, {hits(n[2])} → {hits(rg[2])} Bonferroni hits); "
            f"adding technical batch (library type) changes little ({lam(lb[2])}), so batch is not "
            f"a material confounder at the tested resolution. Flat population labels with "
            f"`small='merge'` pool every small population of every continent into one global "
            f"remainder and λ_q95 returns to {flat_txt}; hierarchical "
            f"region → population labels give {hier_txt}. Since M7.2b `strata_from_labels` "
            "warns about that remainder. Per-population batch strata are underpowered "
            "(few population × batch cells reach 20 samples). Write-up: `hgdp_batch.md` §4.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_msa(d):
    R, s = d["records"], Src("msa.json")
    R = [r for r in R if r.get("lambda_q95_sample") is not None]  # L = 0 configurations
    imp = sel(R, subset="null_residue_shuffle", reduction="major_minor", k=3,
              missing=lambda m: m in ("major", "symbol", "drop_site@0.3", "drop_site@0.5"))
    cc_all = sel(R, subset="null_residue_shuffle", missing="complete_case")
    cc = [r for r in cc_all if r["reduction"] == "major_minor"]
    cc_oh = [r for r in cc_all if r["reduction"] == "onehot"]
    cc_real = sel(R, subset="all", missing="complete_case")
    cl_null = sel(R, subset="clean_null_residue_shuffle")
    cl_real = sel(R, subset="clean", reduction="major_minor", missing="major")
    s.add("raw residue-shuffle null, imputing policies, k=3", "records[subset="
          "'null_residue_shuffle', reduction='major_minor', k=3, missing in major/symbol/"
          "drop_site@0.3/0.5]", "lambda_q95_sample, n_bonferroni_asym, retained_saturated")
    s.add("raw residue-shuffle null, complete-case (the §16.5 gate uses major_minor)",
          "records[subset='null_residue_shuffle', missing='complete_case', reduction in "
          "major_minor / onehot] (k = 2–4, 4 MSAs)", "lambda_q95, n_bonferroni_asym, frac_testable")
    s.add("clean alignments", "records[subset='clean' / 'clean_null_residue_shuffle']",
          "lambda_q95_sample, n_bonferroni_asym")
    ok = all(0.9 <= r["lambda_q95"] <= 1.15 for r in cc) and \
        max(r.get("n_bonferroni_asym") or 0 for r in cc) <= 5
    Ms = [r["M"] for r in imp]
    rows = [dict(design=f"raw gappy MSAs, residue-shuffle null ({len(cc)} major_minor "
                 "configurations)",
                 M=rng(Ms), L=rng([r["L"] for r in cc]),
                 orders=korders(sorted({r["k"] for r in cc})),
                 before="imputing policies, k = 3: " + rng([r["lambda_q95_sample"] for r in imp]),
                 treatment="missing='complete_case'", after=rng([r["lambda_q95"] for r in cc]),
                 hits=rng([r.get("n_bonferroni_asym") for r in imp]) + " → ≤ "
                 + g(max(r.get("n_bonferroni_asym") or 0 for r in cc)) + " per configuration",
                 testable=rng([r.get("frac_testable") for r in cc], 2),
                 gate="§16.5: complete-case λ_q95 in 0.9–1.15 and ≤ 5 Bonferroni hits on every "
                 "configuration",
                 ok=ok),
            dict(design="cleaned alignments (fragment rows / gappy columns removed), real",
                 M=rng([r["M"] for r in cl_real]), L=rng([r["L"] for r in cl_real]), orders="2–4",
                 before="null " + rng([r["lambda_q95_sample"] for r in cl_null]) + "; real "
                 + rng([r["lambda_q95_sample"] for r in cl_real]),
                 treatment="(phylogeny: see msa_phylo)", after="—",
                 hits="real " + rng([r.get("n_bonferroni_asym") for r in cl_real]),
                 testable=rng([r.get("frac_testable") for r in cl_real], 2),
                 gate="clean residue-shuffle null λ_q95 ≤ 1.15",
                 ok=max(r["lambda_q95_sample"] for r in cl_null) <= 1.15)]
    oh_txt = (f"onehot {rng([r['lambda_q95'] for r in cc_oh])}, the top of that range being k = 4 "
              f"on the smallest alignment, testable fraction down to "
              f"{g(min(r['frac_testable'] for r in cc_oh), 2)}"
              if cc_oh or not QUICK else f"onehot complete-case {NQ}")
    para = (f"On raw alignments the shared gap pattern alone fabricates higher-order terms: with "
            f"residues shuffled and gaps kept, imputing policies (`major`, `symbol`, `drop_site`) "
            f"read λ_q95 {rng([r['lambda_q95_sample'] for r in imp])} at k = 3 with "
            f"{rng([r.get('n_bonferroni_asym') for r in imp])} Bonferroni hits. Per-candidate "
            f"complete-case counting removes the artefact without discarding rows or columns "
            f"(major_minor λ_q95 {rng([r['lambda_q95'] for r in cc])}, at most "
            f"{g(max(r.get('n_bonferroni_asym') or 0 for r in cc))} hit per configuration; "
            f"{oh_txt}). What "
            f"remains on the real data (complete-case λ_q95 "
            f"{rng([r['lambda_q95'] for r in cc_real])}; cleaned alignments "
            f"{rng([r['lambda_q95_sample'] for r in cl_real])}) is phylogeny plus co-evolution, "
            "which g2 cannot separate on its own. Write-up: `msa.md`, Findings 1–7 and §1b.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_msa_phylo(d):
    R, s = d["records"], Src("msa_phylo.json")
    cfg = "k3_W30"
    nulls = ("phylo_null_1", "phylo_null_2", "phylo_null_3")
    S = 32 if not QUICK else max(d["strata_S"])  # quick design: one replicate, S = 8 only
    pn = sel(R, config=cfg, treatment="plain", data=lambda x: x in nulls)
    tn = sel(R, config=cfg, treatment=f"filter0.8+clade_strata_S{S}", data=lambda x: x in nulls)
    s8 = sel(R, config=cfg, treatment=f"clade_strata_S{S}", data=lambda x: x in nulls)
    pr = sel(R, config=cfg, treatment="plain", data="real")
    tr = sel(R, config=cfg, treatment=f"filter0.8+clade_strata_S{S}", data="real")
    nrep = len({r["data"] for r in pn})
    s.add(f"phylogeny null (LG+C20, {nrep} replicate{'s' if nrep != 1 else ''}) and real, "
          "k=3 W=30",
          f"records[config='k3_W30', data in phylo_null_1..{nrep} / real, treatment in plain / "
          f"clade_strata_S{S} / filter0.8+clade_strata_S{S}]", "lambda_q95, n_bonferroni_asym")
    ok = max(r["lambda_q95"] for r in tn) <= 1.15 and max(r["n_bonferroni_asym"] for r in tn) <= 1
    rows = [dict(design="phylogeny null (AliSim LG+C20 down the inferred tree), k = 3 W = 30",
                 M=rng([r["M"] for r in pn]), L=rng([r["L"] for r in pn]), orders="2–4 (k = 3 shown)",
                 before=rng([r["lambda_q95"] for r in pn]),
                 treatment=f"0.8 identity filter + {S} clade strata",
                 after=rng([r["lambda_q95"] for r in tn]) + " (strata alone "
                 + rng([r["lambda_q95"] for r in s8]) + ")",
                 hits=rng([r["n_bonferroni_asym"] for r in pn]) + " → "
                 + rng([r["n_bonferroni_asym"] for r in tn]),
                 testable=rng([1 - r["frac_unidentifiable"] for r in tn], 2),
                 gate="treated phylogeny null: λ_q95 ≤ 1.15 and ≤ 1 Bonferroni hit", ok=ok)]
    def topl2(treat, key="topL2_precision"):
        v = [r["contacts"].get(key) for r in sel(R, config="k2_all", treatment=treat, data="real")
             if r.get("contacts") and r["contacts"].get(key) is not None]
        return sum(v) / len(v) if v else None
    p_plain, p_str = topl2("plain"), topl2(f"clade_strata_S{S}")
    base = topl2("plain", "topL2_base")
    s.add("contact precision (real, k = 2 all pairs)", f"records[config='k2_all', data='real', "
          f"treatment in plain / clade_strata_S{S}].contacts", "topL2_precision, topL2_base "
          "(mean over families)")
    para = (f"Independent-site alignments simulated down each family's own tree reproduce a large "
            f"share of the real excess (λ_q95 on the null {rng([r['lambda_q95'] for r in pn])} vs "
            f"real {rng([r['lambda_q95'] for r in pr])} at k = 3, W = 30). Clade strata remove only "
            f"part of it: with a 0.8 identity filter plus {S} clade strata the null still reads "
            f"{rng([r['lambda_q95'] for r in tn])} with {rng([r['n_bonferroni_asym'] for r in tn])} "
            f"Bonferroni hits (real {rng([r['lambda_q95'] for r in tr])}). No treatment tested is a "
            "full control for phylogeny. Pairwise contact enrichment survives and improves with "
            f"strata (top-L/2 precision, mean over families, {pct(p_plain, 0)} plain → "
            f"{pct(p_str, 0)} with {S} clade strata, against a {pct(base, 0)} base rate); k ≥ 3 "
            "co-evolution is not confirmed. Write-up: `msa_phylo.md`, Findings and Conclusions.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_hivdb(d):
    R, s = d["records"], Src("hivdb.json")
    sets = ["PI", "NRTI", "NNRTI"]
    p2 = {x: one(R, dataset=x, subset="mix_as_mutant", strata="none", k=2) for x in sets}
    c2 = {x: one(R, dataset=x, subset="mix_as_mutant", strata="clade_8", k=2) for x in sets}
    p3 = {x: one(R, dataset=x, subset="mix_as_mutant", strata="none", k=3) for x in sets}
    c3 = {x: one(R, dataset=x, subset="mix_as_mutant", strata="clade_8", k=3) for x in sets}
    s.add("inflation by order, plain vs clade_8", "records[dataset, subset='mix_as_mutant', "
          "strata in none/clade_8, k=2,3]", "lambda_q95, n_bonferroni_asym, frac_unidentifiable")
    tb = [t for r in sel(R, subset="mix_as_mutant", strata="none")
          for t in (r.get("textbook_hits") or [])]
    n_tb = len(tb)
    n_ok = sum(1 for t in tb if t.get("survives_bonf_exact"))
    s.add("textbook combinations", "records[subset='mix_as_mutant', strata='none'].textbook_hits[]",
          "survives_bonf_exact")
    pv = d.get("pairwise_vs_threeway", {})
    plain = [t for x in pv.values() for t in x.get("plain", [])]
    pure = [t for t in plain if t.get("pure_3way_bonf_exact")]
    n_pure = len(pure)
    n_neg = sum(1 for t in pure if (t.get("triple_z") or 0) < 0)
    s.add("pure 3-way among textbook triples", "pairwise_vs_threeway[dataset].plain[]",
          "pure_3way_bonf_exact, triple_z")
    rows = [dict(design="all k-tuples of each protein (Window(k, L−1)), native binary",
                 M=rng([p2[x]["M"] for x in sets]), L=rng([p2[x]["L"] for x in sets]),
                 orders="2–4", before="k = 2: " + slash(lam(p2[x]) for x in sets) + "; k = 3: "
                 + slash(lam(p3[x]) for x in sets),
                 treatment="clade strata (8 identity clusters)",
                 after="k = 2: " + slash(lam(c2[x]) for x in sets) + "; k = 3: "
                 + slash(lam(c3[x]) for x in sets),
                 hits="k = 3: " + slash(hits(p3[x]) for x in sets) + " → "
                 + slash(hits(c3[x]) for x in sets),
                 testable="k = 3: " + slash(pct(1 - c3[x]["frac_unidentifiable"], 0) for x in sets),
                 gate=f"positive control: textbook combinations Bonferroni-significant (exact), "
                 f"plain: {n_ok} of {n_tb}", ok=None)]
    para = (f"Therapy-selected HIV isolates are a positive control with no clean null: phylogeny "
            f"and treatment-driven co-selection both create dependence. Pairwise inflation is large "
            f"(k = 2 λ_q95 PI / NRTI / NNRTI {slash(lam(p2[x]) for x in sets)}) and clade strata "
            f"halve it ({slash(lam(c2[x]) for x in sets)}); k = 3 inflation is modest "
            f"({slash(lam(p3[x]) for x in sets)}). {n_ok} of {n_tb} textbook resistance "
            f"combinations reach exact Bonferroni significance in the plain scans. Of "
            f"{len(plain)} textbook triples, {n_pure} carry an exact Bonferroni-significant pure "
            f"three-way term beyond their pairwise margins, {n_neg} of them negative (z < 0): "
            "strongly co-selected mutations behave as redundant on the log-linear scale, which is "
            "not synergy. All terms are conditional on unmeasured covariates (drug regimen, subtype). "
            "Twins here used hand-set short-sequence overrides (written before M7.6b; see the "
            "hivdb_twins row for the re-run on the M7.6e defaults). Write-up: `hivdb.md` §2–4.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_hivdb_twins(d):
    s = Src("hivdb_twins.json")
    g3 = d["gates"]["gate3"]
    av = d["arm_verdicts"]
    nulls = d["null_calibration"]
    def_null = [nr for nr in nulls if nr["arm"] == "defaults"]
    def_k2 = [nr for nr in def_null if nr["k"] == 2]
    def_k3 = [nr for nr in def_null if nr["k"] == 3]
    prev = d.get("previous_run") or {}
    recs = d["records"]
    def_scan_k2 = [r for r in recs if r["k"] == 2 and r["strata"] == "unstratified"
                   and r["target_set"] == "scan_hits" and r.get("arm", r.get("mode")) == "defaults"]
    ms_def = [r for r in d.get("scan_hits_multiseed", []) if r["arm"] == "defaults"]
    ms_k2 = [r for r in ms_def if r["k"] == 2]
    ms_k3 = [r for r in ms_def if r["k"] == 3]

    s.add("restated Gate 3 verdict", "gates.gate3",
          "passed, defaults_errors, n_designs_inside, n_k2_inside, n_k3_inside")
    s.add("per-arm calibration verdicts", "arm_verdicts[defaults, nearest, shift_only, overrides]",
          "n_inside_total, all_18_calibrated, k2.n_inside, k2.mean_n_found_range, "
          "k3.n_inside, k3.mean_n_found_range")
    s.add("defaults null calibration", "null_calibration[arm='defaults', k=2,3]",
          "mean_n_found, z_rank_mean, rej_5pct_rank_onesided, binom95_count_range, outside_binom95")
    s.add("previous run defaults", "previous_run",
          "null_inside_total, null_inside_k2, null_inside_k3")
    s.add("informational scan hits", "scan_hits_multiseed[arm='defaults', k=2,3]",
          "mean_n_found.mean, z_rank.mean, pooled_lambda_q95.mean")

    arm_order = [a["key"] for a in d.get("arms", [])] or list(av.keys())
    cal_all = [k for k in arm_order if av[k]["all_18_calibrated"]]
    cal_k2 = [k for k in arm_order if av[k]["k2"]["calibrated"]]
    cal_k3 = [k for k in arm_order if av[k]["k3"]["calibrated"]]
    arm_txt = "; ".join(
        f"{k}: {av[k]['n_inside_total']}/18 (k=2 {av[k]['k2']['n_inside']}/9 twins "
        f"{rng(av[k]['k2']['mean_n_found_range'], 2)}/8, "
        f"k=3 {av[k]['k3']['n_inside']}/9 twins {rng(av[k]['k3']['mean_n_found_range'], 2)}/8)"
        for k in arm_order
    )

    prev_txt = (
        f"prev M7.6d: {prev['null_inside_total']}/18 inside binom95 "
        f"(k=2 {prev['null_inside_k2']}/9, k=3 {prev['null_inside_k3']}/9)"
        if prev.get("null_inside_total") is not None else "n/a"
    )
    rows = [
        dict(design="random pre-specified targets (18 short-sequence null designs, 250 sets; pure defaults)",
             M="1,867–2,272", L=rng([r["L"] for r in def_scan_k2]), orders="2–3",
             before=prev_txt,
             treatment="M7.6e pure defaults (search='staged', shift-only at k = 2)",
             after=f"{g3['n_designs_inside']}/18 inside binom95 (k=2 {g3['n_k2_inside']}/9, "
                   f"k=3 {g3['n_k3_inside']}/9)",
             hits=f"5% rej k=2 {rng([nr['rej_5pct_rank_onesided'] for nr in def_k2])}; "
                  f"k=3 {rng([nr['rej_5pct_rank_onesided'] for nr in def_k3])}",
             testable=f"found k=2 {rng([nr['mean_n_found'] for nr in def_k2])}/8; "
                      f"k=3 {rng([nr['mean_n_found'] for nr in def_k3])}/8",
             gate="restated Gate 3 (plan §21.5): pure defaults run without error and 5% rej in "
                  "binom95 across all 18 designs",
             ok=g3["passed"]),
    ]
    para = (f"Under M7.6e defaults (`search='staged'`, shift-only widening at k = 2), restated Gate 3 "
            f"{'PASSES' if g3['passed'] else 'FAILS'}: {g3['n_designs_inside']}/18 designs lie inside "
            f"their exact binomial 95% range (k = 2: {g3['n_k2_inside']}/9, z_rank mean "
            f"{rng([nr['z_rank_mean'] for nr in def_k2])}, found "
            f"{rng([nr['mean_n_found'] for nr in def_k2])}/8; k = 3: {g3['n_k3_inside']}/9, z_rank mean "
            f"{rng([nr['z_rank_mean'] for nr in def_k3])}, found "
            f"{rng([nr['mean_n_found'] for nr in def_k3])}/8; {g3['defaults_errors']} errors), vs "
            f"{prev.get('null_inside_total', 'n/a')}/18 under the superseded M7.6d k = 2 tolerance tail. "
            f"Calibrated arms: 18/18 = {', '.join(cal_all) if cal_all else 'none'}; "
            f"k = 2 (9/9) = {', '.join(cal_k2) if cal_k2 else 'none'}; "
            f"k = 3 (9/9) = {', '.join(cal_k3) if cal_k3 else 'none'} ({arm_txt}). "
            f"On unstratified scan hits (informational, no gate), pure defaults find "
            f"{slash(g(r['mean_n_found']['mean']) for r in ms_k2)}/8 twins at k = 2 (z_rank "
            f"{slash(g(r['z_rank']['mean']) for r in ms_k2)}, λ_q95 "
            f"{slash(g(r['pooled_lambda_q95']['mean']) for r in ms_k2)}) and "
            f"{slash(g(r['mean_n_found']['mean']) for r in ms_k3)}/8 at k = 3 (z_rank "
            f"{slash(g(r['z_rank']['mean']) for r in ms_k3)}, λ_q95 "
            f"{slash(g(r['pooled_lambda_q95']['mean']) for r in ms_k3)}). "
            "Write-up: `hivdb_twins.md` §1–5.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_twins_k3_exception(d):
    s = Src("twins_k3_exception.json")
    conf = {(r["design"], r["k"]): r for r in d.get("confirm", [])}
    fin = [conf.get((r["design"], r["k"]), r) for r in d.get("null", []) if r.get("gated")]
    tmin = d["meta"]["testable_min_effective_share"]
    k3 = [r for r in fin if r["k"] == 3 and r["arms"]["defaults"]["eff"] >= tmin]
    k2 = [r for r in fin if r["k"] == 2 and r["arms"]["k2_tail"]["eff"] >= tmin]
    surv = d.get("survey", [])
    can = [r["design"] for r in surv if r["testable"]]
    cannot = [r["design"] for r in surv if not r["testable"]]
    s.add("survey", "survey[]", "design, valid_share, arms.defaults.{found, at_tol, eff}, testable")
    s.add("null calibration (200 sets)", "null[gated]", "arms.{defaults, shift_only, k2_tail}."
          "{z_mean, rej, binom95, gate, eff, found}")
    s.add("confirmation (1,000 sets)", "confirm[]", "same keys; replaces the null[] record")
    s.add("evidence on record", "e_q1[], e_synth[], e_hivdb.rows[]", "at_tol, eff, z_mean, rej, gate")

    def fails(rs, arm):
        return [f"{r['design']} ({r['arms'][arm].get('status')})" for r in rs
                if not r["arms"][arm]["gate"]]
    dz3 = [r["arms"]["defaults"]["z_mean"] - r["arms"]["shift_only"]["z_mean"] for r in k3]
    dz2 = [r["arms"]["k2_tail"]["z_mean"] - r["arms"]["defaults"]["z_mean"] for r in k2]
    f3d, f3s = fails(k3, "defaults"), fails(k3, "shift_only")
    f2t = fails(k2, "k2_tail")
    anti = [r["design"] for r in k3 if r["arms"]["defaults"].get("status") == "high"
            and not r["arms"]["defaults"]["gate"]]
    rows = [dict(design="random pre-specified k = 3 targets, gated nulls where the tolerance "
                        "levels are used (200 sets; 1,000 where an arm failed)",
                 M=rng([r["M"] for r in k3]), L=rng([r["L_data"] for r in k3]), orders="3 (2 for contrast)",
                 before=f"shift-only: {len(k3) - len(f3s)}/{len(k3)} pass",
                 treatment="k = 3 defaults (tolerance ×2, ×4 last resort)",
                 after=f"{len(k3) - len(f3d)}/{len(k3)} pass",
                 hits=f"Δz_rank (defaults − shift-only) {rng(dz3, 2)}; anti-conservative "
                      f"failures {len(anti)}",
                 testable=f"twins {rng([r['arms']['defaults']['found'] for r in k3], 3)}/8 vs "
                          f"{rng([r['arms']['shift_only']['found'] for r in k3], 3)}/8",
                 gate="no anti-conservative k = 3 failure where shift-only passes",
                 ok=not anti)]
    para = (f"Plan §21.6. Of {len(surv)} registry designs surveyed (HIVdb, GB1 excluded), "
            f"{len(can)} can exercise the k = 3 tolerance exception (effective share ≥ "
            f"{tmin:.0%}): {', '.join(can)}; the others cannot ({', '.join(cannot)}). On the "
            f"{len(k3)} gated nulls where the tolerance levels are used, k = 3 defaults pass in "
            f"{len(k3) - len(f3d)} (failures: {', '.join(f3d) or 'none'}), shift-only in "
            f"{len(k3) - len(f3s)}; no failure is anti-conservative. The loosening shifts z_rank "
            f"by {rng(dz3, 2)} at k = 3 (on the protein phylogeny nulls "
            f"{rng([z for r, z in zip(k3, dz3) if r['design'].startswith('msa_null')], 2)}) "
            f"and the k = 2 "
            f"tail by {rng(dz2, 2)} (fails, conservatively, in {', '.join(f2t) or 'none'}). "
            "The anti-conservative k = 2 bias of HIVdb is not reproduced on these data, and the "
            "k = 3 exception is not neutral: it is calibrated or conservative here (on other "
            "data it has also moved z_rank up, inside the gate: `twins_external` row). "
            "Write-up: `twins_k3_exception.md`.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def _sig(x, se):
    return se is not None and x is not None and abs(x) > 2 * se


def ex_twins_external(d):
    s = Src("twins_external.json")
    meta = d["meta"]
    tmin = meta["testable_min_effective_share"]
    min_used = 5  # the script's MIN_USED reporting rule (degenerate designs)
    loose_of = {int(k): next(a[0] for a in v if a[2]) for k, v in meta["arms"].items()}
    tight_of = {int(k): next(a[0] for a in v if not a[2]) for k, v in meta["arms"].items()}
    conf = {(r["design"], r["k"]): r for r in d.get("confirm", [])}
    fin = [conf.get((r["design"], r["k"]), r) for r in d.get("null", []) if r.get("gated")]
    surv = d.get("survey", [])
    s.add("survey", "survey[]", "design, gated, k, testable, arms.<survey_arm>.eff")
    s.add("null calibration (200 sets)", "null[gated]", "arms.{defaults, k2_tail, shift_only}."
          "{z_mean, rej, binom95, gate, status, eff, found, used, signed_maf_diff_all}, "
          "dz_paired, dz_paired_se")
    s.add("confirmation (1,000 sets)", "confirm[]", "same keys; replaces the null[] record")
    s.add("arms / gate", "meta", "arms, testable_min_effective_share, n_sets, n_confirm")

    def split(k):
        deg, use = [], []
        for r in fin:
            if r["k"] != k:
                continue
            if any(a.get("used", 0) < min_used for a in r["arms"].values()):
                deg.append(r["design"])
            elif r["arms"][loose_of[k]].get("eff", 0) >= tmin:
                use.append(r)
        return use, deg

    def fam(r):
        return r["design"].split("_")[0]

    out = {}
    for k in (2, 3):
        use, deg = split(k)
        lo, ti = loose_of[k], tight_of[k]
        out[k] = dict(
            use=use, deg=deg,
            tfail=[r["design"] for r in use if not r["arms"][ti]["gate"]],
            lfail=[f"{r['design']} ({r['arms'][lo]['status']})" for r in use
                   if not r["arms"][lo]["gate"]],
            anti=[r["design"] for r in use if not r["arms"][lo]["gate"]
                  and r["arms"][ti]["gate"] and r["arms"][lo]["status"] == "high"],
            up=[f"{r['design']} {r['dz_paired']:+.3f} ± {r['dz_paired_se']:.3f}" for r in use
                if _sig(r["dz_paired"], r["dz_paired_se"]) and r["dz_paired"] > 0],
            down=[f"{r['design']} {r['dz_paired']:+.3f} ± {r['dz_paired_se']:.3f}" for r in use
                  if _sig(r["dz_paired"], r["dz_paired_se"]) and r["dz_paired"] < 0])

    def fam_txt(k):
        lo = loose_of[k]
        parts = []
        for f, name in (("pfam", "Pfam"), ("mlst", "MLST"), ("chrmt", "chrMT")):
            rs = [r for r in out[k]["use"] if fam(r) == f]
            if not rs:
                continue
            parts.append(f"{name} Δz {rng([r['dz_paired'] for r in rs], 2)}, signed MAF diff (all cols) "
                         f"{rng([r['arms'][lo]['signed_maf_diff_all'] for r in rs], 2)}")
        return "; ".join(parts)

    o2, o3 = out[2], out[3]
    rows = [
        dict(design="random pre-specified k = 2 targets, gated nulls where the tail is used "
                    "(200 sets; 1,000 where an arm failed)",
             M=rng([r["M"] for r in o2["use"]]), L=rng([r["L_data"] for r in o2["use"]]),
             orders="2", before="—", treatment="k = 2 defaults (shift range only)",
             after=f"{len(o2['use']) - len(o2['tfail'])}/{len(o2['use'])} pass",
             hits="—",
             testable=f"twins {rng([r['arms'][tight_of[2]]['found'] for r in o2['use']], 3)}/8",
             gate="k = 2 defaults calibrated on every testable gated null",
             ok=not o2["tfail"]),
        dict(design="same targets, opt-in tolerance tail",
             M="″", L="″", orders="2", before="defaults (row above)",
             treatment="`WIDEN_K2_TOLERANCE_TAIL` (opt-in)",
             after=f"{len(o2['use']) - len(o2['lfail'])}/{len(o2['use'])} pass; "
                   f"anti-conservative {len(o2['anti'])}",
             hits=f"Δz_rank (tail − defaults) {rng([r['dz_paired'] for r in o2['use']], 2)}",
             testable=f"twins {rng([r['arms'][loose_of[2]]['found'] for r in o2['use']], 3)}/8",
             gate="k = 2 tolerance tail calibrated on every testable gated null (expected to fail)",
             ok=not o2["lfail"]),
        dict(design="random pre-specified k = 3 targets, gated nulls where the tolerance levels "
                    "are used (degenerate designs left out)",
             M=rng([r["M"] for r in o3["use"]]), L=rng([r["L_data"] for r in o3["use"]]),
             orders="3", before=f"shift-only: {len(o3['use']) - len(o3['tfail'])}/"
                                f"{len(o3['use'])} pass",
             treatment="k = 3 defaults (tolerance ×2, ×4 last resort)",
             after=f"{len(o3['use']) - len(o3['lfail'])}/{len(o3['use'])} pass",
             hits=f"Δz_rank (defaults − shift-only) {rng([r['dz_paired'] for r in o3['use']], 2)}; "
                  f"beyond 2 SE up {len(o3['up'])}, down {len(o3['down'])}",
             testable=f"twins {rng([r['arms'][loose_of[3]]['found'] for r in o3['use']], 3)}/8 vs "
                      f"{rng([r['arms'][tight_of[3]]['found'] for r in o3['use']], 3)}/8",
             gate="no anti-conservative k = 3 failure where shift-only passes",
             ok=not o3["anti"]),
    ]
    cannot = sorted({r["design"] for r in surv if r.get("gated") and not r.get("testable")})
    para = (f"Plan §21.7 and §21.8. Pfam domain alignments (full and seed, AliSim phylogeny "
            f"nulls), Neisseria MLST loci (AliSim nulls), 1000 Genomes chrMT (permutation within "
            f"super-population and AliSim nulls) and the avGFP mutagenesis library; "
            f"{meta['n_targets']} random pre-specified targets per set, {meta['n_twins']} twins, "
            f"{meta['n_sets']} sets ({meta['n_confirm']:,} further sets where an arm failed). "
            f"Gated designs that cannot test the loosening: {', '.join(cannot) or 'none'} "
            f"(every column within `maf_tol` of every other). "
            f"**k = 2:** the defaults pass in {len(o2['use']) - len(o2['tfail'])} of "
            f"{len(o2['use'])} testable gated designs; with the opt-in tail "
            f"{len(o2['lfail'])} fail ({', '.join(o2['lfail']) or 'none'}), "
            f"{len(o2['anti'])} of them anti-conservatively while the defaults pass. "
            f"Beyond 2 SE the tail moves z_rank up in {len(o2['up'])} designs and down in "
            f"{len(o2['down'])}; by family: {fam_txt(2)}. **k = 3:** the defaults pass in "
            f"{len(o3['use']) - len(o3['lfail'])} of {len(o3['use'])} testable gated designs "
            f"(degenerate, fewer than {min_used} used targets per set in an arm, left out: "
            f"{', '.join(o3['deg']) or 'none'}); anti-conservative failures "
            f"{len(o3['anti'])}. The tolerance levels move z_rank beyond 2 SE up in "
            f"{'; '.join(o3['up']) or 'none'} and down in {'; '.join(o3['down']) or 'none'}; "
            f"by family: {fam_txt(3)}. So the k = 3 levels have moved z_rank up as well as down, "
            "inside the gate; the k = 2 tail goes up on most rare-variant nulls, where the "
            "loosened twins are rarer than their targets (MLST, chrMT), and both ways on the Pfam "
            "nulls, where they are commoner; on the nulls built on a FastTree tree the sign for a "
            "given design is not robust to the tree estimate (plan, reproducible phylogeny "
            "nulls). "
            "Write-up: `twins_external.md`.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_twins_external_pathogen(d):
    s = Src("twins_external_pathogen.json")
    cfg = d["config"]
    con = d["conclusions"]
    dec = [r for r in d["decisive"] if r.get("gated") and r.get("testable_at_k")]
    s.add("survey", "survey[]", "design, gated, k2/k3.{found, eff, testable, reason}")
    s.add("decisive calibration (250 sets; 1,000 where an arm failed)",
          "decisive[gated, testable_at_k]",
          "arms.{defaults, k2_tail, shift_only}.{z_mean, rej, binom95, status, found, used}, "
          "shift.{z_shift, z_shift_se}, direction.mean_signed_maf_diff_tol")
    s.add("verdicts", "conclusions.q6a_k3_defaults, q6b_k2_tail, q6c_direction, q6d_untestable",
          "n_tested, high, low, within; overall / k2 / k3 spearman_r, n_match")
    k2 = [r for r in dec if r["k"] == 2]
    k3 = [r for r in dec if r["k"] == 3]
    q6a, q6b = con["q6a_k3_defaults"], con["q6b_k2_tail"]
    bs = q6b["by_status"]

    def sh(r):
        return r["shift"]["z_shift"], r["shift"]["z_shift_se"]
    up2 = [r["design"] for r in k2 if _sig(*sh(r)) and sh(r)[0] > 0]
    dn2 = [r["design"] for r in k2 if _sig(*sh(r)) and sh(r)[0] < 0]
    sig3 = [r["design"] for r in k3 if _sig(*sh(r))]
    deg3 = [r["design"] for r in k3 if any(a.get("used", 0) < 5 for a in r["arms"].values())]
    smd = [r["direction"]["mean_signed_maf_diff_tol"] for r in dec
           if r["direction"].get("mean_signed_maf_diff_tol") is not None]
    rows = [
        dict(design="random pre-specified k = 2 targets, gated nulls where the tail is used "
                    "(SARS-CoV-2 RBD, Pf7 csp / pfcrt, M. tuberculosis rpoB)",
             M=rng([r["M"] for r in k2]), L=rng([r["L"] for r in k2]), orders="2",
             before=f"defaults: {sum(r['arms']['defaults']['gate'] for r in k2)}/{len(k2)} within",
             treatment="`WIDEN_K2_TOLERANCE_TAIL` (opt-in)",
             after=f"{len(bs['within'])}/{q6b['n_tested']} within (high {len(bs['high'])}, "
                   f"low {len(bs['low'])})",
             hits=f"Δz_rank (tail − defaults) {rng([sh(r)[0] for r in k2], 2)}; beyond 2 SE "
                  f"up {len(up2)}, down {len(dn2)}",
             testable=f"twins {rng([r['arms']['defaults']['found'] for r in k2], 3)} → "
                      f"{rng([r['arms']['k2_tail']['found'] for r in k2], 3)}/8",
             gate="k = 2 tail inside the binomial range on every tested gated null",
             ok=not bs["high"] and not bs["low"]),
        dict(design="random pre-specified k = 3 targets, gated nulls where the levels are used",
             M=rng([r["M"] for r in k3]), L=rng([r["L"] for r in k3]), orders="3",
             before=f"shift-only: {sum(r['arms']['shift_only']['gate'] for r in k3)}/{len(k3)} within",
             treatment="k = 3 defaults (tolerance ×2, ×4 last resort)",
             after=f"{len(q6a['within'])}/{q6a['n_tested']} within (high {len(q6a['high'])}, "
                   f"low {len(q6a['low'])})",
             hits=f"Δz_rank (defaults − shift-only) {rng([sh(r)[0] for r in k3], 2)}; beyond "
                  f"2 SE {len(sig3)}",
             testable=f"twins {rng([r['arms']['shift_only']['found'] for r in k3], 3)} → "
                      f"{rng([r['arms']['defaults']['found'] for r in k3], 3)}/8",
             gate="no anti-conservative k = 3 defaults on a tested gated null",
             ok=not q6a["any_high"]),
    ]
    neither = [f"{u['design']} ({u['k2_reason']})" for u in con["q6d_untestable"]["neither"]]
    k3only = [u["design"] for u in con["q6d_untestable"]["k3_only"]]
    ov, c2, c3 = (con["q6c_direction"][x] for x in ("overall", "k2", "k3"))
    para = (f"Plan §21.8. Nextstrain SARS-CoV-2 (RBD nt / aa, ORF8; permutation globally and "
            f"within clade, phylogeny simulation), the SARS-CoV-2 RBD DMS libraries, MalariaGEN "
            f"Pf7 csp / pfcrt (permutation globally and within population) and CRyPTIC M. "
            f"tuberculosis rpoB / katG (permutation globally, within lineage, within site); "
            f"{cfg['n_sets']} target sets per design ({cfg['n_confirm']:,} further sets where an "
            f"arm left the range). **k = 2 tail:** {len(bs['within'])} of {q6b['n_tested']} "
            f"tested gated designs inside the range (high {len(bs['high'])}, low "
            f"{len(bs['low'])}); beyond 2 SE up in {', '.join(up2) or 'none'}, down in "
            f"{', '.join(dn2) or 'none'}. **k = 3 defaults:** high in "
            f"{len(q6a['high'])} of {q6a['n_tested']}, low in "
            f"{', '.join(q6a['low']) or 'none'}; twins are scarce at k = 3 here "
            f"({rng([r['arms']['defaults']['found'] for r in k3], 2)} of 8 per target), and "
            f"{len(deg3)} of the {len(k3)} k = 3 comparisons have fewer than 5 used targets per "
            f"set in an arm (the `twins_external` degenerate rule, not applied by this script), "
            f"including both low ones. **Direction:** the loosened twins' signed MAF difference is "
            f"{rng(smd, 2)} (near zero) and the shifts are small; the sign of the shift agrees "
            f"with the sign of the difference in {ov['n_match']} of {ov['n']} rows (Spearman "
            f"{ov['spearman_r']:+.2f}, p {ov['spearman_p']:.2f}; k = 2 {c2['spearman_r']:+.2f}, "
            f"k = 3 {c3['spearman_r']:+.2f}). Cannot test at either order: "
            f"{'; '.join(neither) or 'none'}; at k = 3 only: {', '.join(k3only) or 'none'} "
            "(too few used targets). Write-up: `twins_external_pathogen.md`.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_selex(d):
    R, s = d["records"], Src("selex.json")
    bg = sel(R, subset=lambda x: x.startswith("bg") and x != "bg_motif_aligned",
             k=lambda k: k >= 3)
    bg2 = sel(R, subset="bg_full", k=2, reduction="onehot")
    fg = qopt(lambda: {k: one(R, dataset="ATF7_TGGGCG30NCGT_AI", reduction="R/Y", subset="fg",
                              k=k) for k in (3, 4)})
    fd = qopt(lambda: {k: one(R, dataset="ATF7_TGGGCG30NCGT_AI", reduction="R/Y",
                              subset="fg_dedup", k=k) for k in (3, 4)})
    s.add("background k ≥ 3", "records[subset startswith 'bg' (not bg_motif_aligned), k>=3]",
          "lambda_gc_sample, lambda_q95_sample, n_bonferroni_asym, rej_asym_5pct")
    s.add("background k = 2", "records[subset='bg_full', reduction='onehot', k=2]",
          "lambda_gc_sample, n_bonferroni_asym")
    s.add("duplicates", "records[dataset='ATF7_TGGGCG30NCGT_AI', reduction='R/Y', subset in "
          "fg/fg_dedup, k=3,4]", "lambda_gc_sample, n_bonferroni_asym")
    ok = max(r["lambda_gc_sample"] for r in bg) <= 1.1
    rows = [dict(design=f"background (unselected) reads, k ≥ 3 ({len(bg)} configurations)",
                 M=rng([r["M"] for r in bg]), L=rng([r["L"] for r in bg]),
                 orders=korders(sorted({r["k"] for r in bg + bg2})),
                 before="λ_gc " + rng([r["lambda_gc_sample"] for r in bg]) + "; λ_q95 "
                 + rng([r["lambda_q95_sample"] for r in bg]),
                 treatment="none (k = 2 is not null: library bias)",
                 after="k = 2 λ_gc " + rng([r["lambda_gc_sample"] for r in bg2]),
                 hits=f"{sum(r.get('n_bonferroni_asym') or 0 for r in bg)} in total (k ≥ 3)",
                 testable=rng([1 - r["frac_unidentifiable"] for r in bg], 2),
                 gate="background k ≥ 3: λ_gc ≤ 1.1", ok=ok),
            qrow(lambda: dict(
                design="selected reads, ATF7, R/Y, k = 3 / 4", M=g(fg[3]["M"]), L=g(fg[3]["L"]),
                orders="3–4", before="λ_gc " + slash(g(fg[k]["lambda_gc_sample"]) for k in (3, 4)),
                treatment=f"collapse PCR duplicates (M = {g(fd[3]['M'])})",
                after="λ_gc " + slash(g(fd[k]["lambda_gc_sample"]) for k in (3, 4)),
                hits=slash(hits(fg[k]) for k in (3, 4)) + " → " + slash(hits(fd[k]) for k in (3, 4)),
                testable="—", gate="(selected reads carry real signal: no null gate)", ok=None),
                "selected reads, ATF7, R/Y, k = 3 / 4",
                "(selected reads carry real signal: no null gate)", s)]
    atf7 = (f"{slash(g(fg[k]['lambda_gc_sample']) for k in (3, 4))} → "
            f"{slash(g(fd[k]['lambda_gc_sample']) for k in (3, 4))}"
            if fg is not None and fd is not None else NQ)  # None only in a quick build
    para = (f"Unselected background reads are a clean null at k ≥ 3 (λ_gc "
            f"{rng([r['lambda_gc_sample'] for r in bg])} over {len(bg)} configurations, "
            f"{sum(r.get('n_bonferroni_asym') or 0 for r in bg)} Bonferroni hits in total, small "
            f"real effects at large M) but not at k = 2: adjacent-position library bias grows with "
            f"M (full-library onehot λ_gc {rng([r['lambda_gc_sample'] for r in bg2])}). In selected "
            f"reads PCR duplicates dominate the higher-order signal: ATF7 R/Y λ_gc "
            f"{atf7} at k = 3 / 4 after "
            "de-duplication; a motif at variable offsets makes unaligned scans report dependence "
            "at every order. Write-up: `selex.md`, Findings 1–6.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_selex_replicates(d):
    C, s = d["comparisons"], Src("selex_replicates.json")
    raw3 = sel(C, frame="raw_read", reduction="onehot", k=3, subset="fg_raw")
    ded3 = sel(C, frame="raw_read", reduction="onehot", k=3, subset="fg_dedup")
    bg2 = sel(C, frame="raw_read", reduction="onehot", k=2, subset="bg")
    s.add("replication, raw-read frame", "comparisons[frame='raw_read', reduction='onehot', "
          "subset in fg_raw/fg_dedup/bg, k]", "n_bonf_A, n_bonf_B, frac_index_A_in_B_bonf")

    def mx(rs, *keys):
        return max((r.get(k) or 0) for r in rs for k in keys) if rs else None
    ok = mx(bg2, "n_bonf_A", "n_bonf_B") == 0
    R = d["records"]
    rows = [dict(design="raw-read frame, independent libraries / cycles (pairs of libraries)",
                 M=rng([r["M"] for r in R]), L=rng([r["L"] for r in R]), orders="2–3",
                 before=f"k = 3 fg raw: ≤ {g(mx(raw3, 'n_bonf_A', 'n_bonf_B'))} Bonferroni hits",
                 treatment="de-duplicated reads",
                 after=f"≤ {g(mx(ded3, 'n_bonf_A', 'n_bonf_B'))} hits",
                 hits="index replication A→B " + rng([r.get("frac_index_A_in_B_bonf")
                                                      for r in raw3], 2)
                 + " → " + rng([r.get("frac_index_A_in_B_bonf") for r in ded3], 2),
                 testable="—",
                 gate=f"unselected background has no replicating k = 2 hits (bg: up to "
                 f"{g(mx(bg2, 'n_bonf_A', 'n_bonf_B'))} Bonferroni pairs, index replication "
                 f"{rng([r.get('frac_index_A_in_B_bonf') for r in bg2], 2)})", ok=ok)]
    para = (f"Raw selected reads gave up to {g(mx(raw3, 'n_bonf_A', 'n_bonf_B'))} Bonferroni "
            f"three-way hits per library; after de-duplication at most "
            f"{g(mx(ded3, 'n_bonf_A', 'n_bonf_B'))} remain and index-hit replication across "
            f"libraries falls from {rng([r.get('frac_index_A_in_B_bonf') for r in raw3], 2)} to "
            f"{rng([r.get('frac_index_A_in_B_bonf') for r in ded3], 2)}: most raw three-way hits "
            f"were PCR jackpots. Unselected background libraries carry up to "
            f"{g(mx(bg2, 'n_bonf_A', 'n_bonf_B'))} Bonferroni pairs that partly replicate across "
            "libraries (library synthesis bias), so a selected-vs-reference contrast (plan §18, "
            "M9) is needed before pairwise SELEX hits can be read as selection. Write-up: "
            "`selex_replicates.md` §2–3.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_selex_contrast(d):
    s = Src("selex_contrast.json")
    g2r = d["gates"]["gate2_restated"]
    g2s = d["gates"]["gate2_superseded"]
    raw_r = one(g2r["summary"], dedup_mode="raw")
    ded_r = one(g2r["summary"], dedup_mode="dedup")
    raw_s = one(g2s["summary"], dedup_mode="raw")
    ded_s = one(g2s["summary"], dedup_mode="dedup")
    con2 = sel(d["records"], frame="raw_read", reduction="onehot", subset="contrast", k=2)
    rs_r2 = one(d["replication_summary"], frame="raw_read", dedup_mode="raw", k=2)
    rs_d2 = one(d["replication_summary"], frame="raw_read", dedup_mode="dedup", k=2)
    rs_d3 = one(d["replication_summary"], frame="raw_read", dedup_mode="dedup", k=3)
    dd_all = d["direction_disagreement"]["all_contrast_bonf_exact"]
    s.add("Restated Gate 2", "gates.gate2_restated.summary[dedup_mode in raw/dedup]",
          "n_contrast_bonf_exact, n_contrast_carried_by_bg, frac_contrast_carried_by_bg, "
          "n_bg_bonf_exact, n_bg_in_contrast_carried_by_bg, frac_bg_hits_contrast_carried_by_bg, passed")
    s.add("Superseded Gate 2", "gates.gate2_superseded.summary[dedup_mode in raw/dedup]",
          "frac_not_bg_carried, frac_removed_when_not_fg_stronger, passed")
    s.add("Replication summary", "replication_summary[frame='raw_read', k=2,3]",
          "mean_contrast_rho_z, mean_selected_rho_z, mean_contrast_idx_rep_asym, "
          "mean_contrast_fg_idx_rep_asym, mean_selected_idx_rep_asym")
    s.add("Direction disagreements", "direction_disagreement.all_contrast_bonf_exact",
          "n_disagree, n_hits, frac_disagree")

    rows = [dict(
        design="raw_read onehot k = 2 (8 libraries, raw & dedup)",
        M=rng([r["M"] for r in con2]), L="14–21", orders="2–3",
        before=f"bg-alone k = 2: {g(raw_r['n_bg_bonf_exact'])} / {g(ded_r['n_bg_bonf_exact'])} exact Bonf",
        treatment="contrast(reference='bg') + library carried_by",
        after=f"con carried_by=='bg': {pct(raw_r['frac_contrast_carried_by_bg'], 2)} / "
              f"{pct(ded_r['frac_contrast_carried_by_bg'], 2)}; bg→con bg: "
              f"{pct(raw_r['frac_bg_hits_contrast_carried_by_bg'], 2)} / "
              f"{pct(ded_r['frac_bg_hits_contrast_carried_by_bg'], 2)}",
        hits=f"contrast k = 2 exact: {g(raw_r['n_contrast_bonf_exact'])} (raw) / "
             f"{g(ded_r['n_contrast_bonf_exact'])} (dedup)",
        testable="raw_read 100%; motif_aligned k = 3 down to 9%",
        gate="restated Gate 2: contrast carried_by=='bg' ≤ 10% and bg-hits→bg ≤ 15%",
        ok=g2r["passed"],
    )]
    para = (f"Using library `carried_by`, restated Gate 2 passes on both raw and de-duplicated "
            f"reads (raw_read onehot k = 2, 8 libraries): only "
            f"{pct(raw_r['frac_contrast_carried_by_bg'], 2)} raw / "
            f"{pct(ded_r['frac_contrast_carried_by_bg'], 2)} dedup of exact-Bonferroni contrast hits "
            f"have `carried_by == 'bg'`, and only {g(raw_r['n_bg_in_contrast_carried_by_bg'])} of "
            f"{g(raw_r['n_bg_bonf_exact'])} ({pct(raw_r['frac_bg_hits_contrast_carried_by_bg'], 2)}) "
            f"raw / {g(ded_r['n_bg_in_contrast_carried_by_bg'])} of {g(ded_r['n_bg_bonf_exact'])} "
            f"({pct(ded_r['frac_bg_hits_contrast_carried_by_bg'], 2)}) dedup background-alone hits "
            f"reappear as `bg`-carried contrast hits. The superseded first-pass criterion fails "
            f"({pct(raw_s['frac_removed_when_not_fg_stronger'])} / "
            f"{pct(ded_s['frac_removed_when_not_fg_stronger'])} removed when g2_fg ≤ g2_bg) because "
            f"contrast tests difference, not removal, so reversed and amplified background terms remain "
            f"legitimate contrast hits ({dd_all['n_disagree']:,} / {dd_all['n_hits']:,} = "
            f"{pct(dd_all['frac_disagree'], 2)} disagreements between old direction logic and "
            f"`carried_by`, mostly `reversed` hits). Restricting to `carried_by == 'fg'` does not "
            f"bring cross-library index-hit replication up to selected-alone: in raw_read onehot k = 2 "
            f"it is {g(rs_r2['mean_contrast_fg_idx_rep_asym'])} raw / "
            f"{g(rs_d2['mean_contrast_fg_idx_rep_asym'])} dedup against "
            f"{g(rs_r2['mean_contrast_idx_rep_asym'])} / {g(rs_d2['mean_contrast_idx_rep_asym'])} "
            f"all-contrast and {g(rs_r2['mean_selected_idx_rep_asym'])} / "
            f"{g(rs_d2['mean_selected_idx_rep_asym'])} selected-alone (k = 3 dedup: "
            f"{g(rs_d3['mean_contrast_fg_idx_rep_asym'])} vs {g(rs_d3['mean_selected_idx_rep_asym'])}). "
            "Write-up: `selex_contrast.md` §1–6.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_epistasis(d):
    R, s = d["records"], Src("epistasis.json")
    fl = sel(R, subset="full_library")
    mm = sel(R, subset="library_minus_missing_phenotype")
    s.add("complete libraries", "records[subset='full_library']", "max_g2")
    s.add("library minus missing phenotypes", "records[subset='library_minus_missing_phenotype']",
          "max_g2, n_bonferroni_asym")
    ok = max(r["max_g2"] for r in fl) < 1e-6
    rows = [dict(design=f"complete combinatorial libraries ({len(fl)} scans)",
                 M=rng([r["M"] for r in fl]), L=rng([r["L"] for r in fl]), orders="2–4",
                 before="max G² " + g(max(r["max_g2"] for r in fl)),
                 treatment="(minus genotypes without phenotype)",
                 after="max G² " + rng([r["max_g2"] for r in mm]),
                 hits=f"{sum(r.get('n_bonferroni_asym') or 0 for r in fl)} → "
                 f"{sum(r.get('n_bonferroni_asym') or 0 for r in mm)}",
                 testable="—", gate="complete library: max G² = 0 (exact null)", ok=ok)]
    para = (f"A complete combinatorial library is balanced, so every k-way term is exactly zero and "
            f"the scan agrees (max G² {g(max(r['max_g2'] for r in fl))} over {len(fl)} scans). On "
            "selected subsets g2 measures interaction in the selection, which a purely additive "
            "phenotype produces at every order: agreement with published regression epistasis "
            "(CH65, eqFP611, Tetrahymena) is only meaningful as the excess over an additive "
            "control thresholded the same way, and strict thresholds leave sparse, unidentifiable "
            "tables. Write-up: `epistasis.md`, Findings 1–5.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_gb1(d):
    R, C, s = d["records"], d["comparisons"], Src("gb1.json")
    cn = sel(R, subset="complete_20_4_null")
    # quick design: no top10pct / additive_exp_weighted comparisons (cells -> NQ)
    thr = qopt(lambda: one(C, group="top10pct:obs_vs_additive_noiseless", k=2))
    fw = qopt(lambda: one(C, group="fitness_weighted_vs_additive_exp_weighted", k=2))
    fwg = qopt(lambda: one(C, group="fitness_weighted_vs_global_epistasis_weighted", k=2))

    def rep_(c, nd):
        return NQ if c is None else pct(c["frac_obs_bonf_reproduced"], nd)

    def nobs(c):
        return NQ if c is None else g(c["n_bonf_obs"])
    ci = sel(R, subset="resample_count_input", reduction="onehot")
    s.add("complete null", "records[subset='complete_20_4_null']", "max_g2")
    s.add("threshold vs weighting", "comparisons[group in 'top10pct:obs_vs_additive_noiseless', "
          "'fitness_weighted_vs_additive_exp_weighted', "
          "'fitness_weighted_vs_global_epistasis_weighted'; k=2]",
          "n_bonf_obs, n_bonf_ctrl, frac_obs_bonf_reproduced")
    s.add("input library", "records[subset='resample_count_input', reduction='onehot']",
          "lambda_q95, n_bonferroni_asym")
    ok = max(r["max_g2"] for r in cn) < 1e-6
    rows = [dict(design="complete 20⁴ library (null) and threshold vs weighting controls",
                 M=g(d["dataset"]["n_observed"]), L="4 sites × 20", orders="2–4",
                 before=("additive + top-10 % threshold reproduces "
                         + rep_(thr, 0) + " of k = 2 Bonferroni hits") if thr is not None else NQ,
                 treatment="fitness-weighted resampling instead of a threshold",
                 after=("additive reproduces " + rep_(fw, 1) if fw is not None else
                        f"additive {NQ}") + " (global epistasis " + rep_(fwg, 1) + ")",
                 hits=(f"{nobs(thr)} / {nobs(fw)} observed (k = 2)"
                       if thr is not None or fw is not None else NQ),
                 testable="—", gate="complete library: max G² = 0", ok=ok)]
    thr_txt = (f"Thresholding a continuous phenotype manufactures interactions: with top-10 % "
               f"selection an additive model plus the same threshold reproduces "
               f"{rep_(thr, 0)} of the {nobs(thr)} pairwise "
               f"Bonferroni hits, against {rep_(fw, 1)} "
               f"({rep_(fwg, 1)} for the global-epistasis control) when "
               f"rows are resampled in proportion to fitness."
               if thr is not None and fw is not None else  # quick build only
               f"Threshold vs fitness-weighted controls: {NQ} (global-epistasis control "
               f"{rep_(fwg, 1)}).")
    para = (f"The complete 20⁴ library is an exact null (max G² {g(max(r['max_g2'] for r in cn))}). "
            f"{thr_txt} The unselected input library is not a "
            f"uniform null: count-weighted resampling shows k = 2–4 structure from mutagenesis bias "
            f"(λ_q95 {slash(lam(r) for r in sorted(ci, key=lambda r: r['k']))} at k = 2–4). "
            "Write-up: `gb1.md` §2–4 and §6.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_gb1_contrast(d):
    s = Src("gb1_contrast.json")
    g1 = d["gates"]["gate1"]
    oh2 = one(g1["rows"], encoding="onehot", k=2)["exact"]
    oh3 = one(g1["rows"], encoding="onehot", k=3)["exact"]
    oh4 = one(g1["rows"], encoding="onehot", k=4)["exact"]
    avg = d["resample_averaging"]
    ac = avg["cells"]

    def _ac(m, k, r):
        return one(ac, m_draw_per_group=m, k=k, R=r)

    # draws per group of the scan and of the two averaging cells: 100k / 100k, 400k in the
    # full run; the quick run uses smaller ones (read from the JSON)
    m_scan, m_lo, m_hi = 100000, 100000, 400000
    if QUICK:
        ms = sorted({c["m_draw_per_group"] for c in ac})
        m_scan, m_lo, m_hi = d["m_draw_per_group"], ms[0], ms[-1]
    lo_t, hi_t = f"{m_lo // 1000}k", f"{m_hi // 1000}k"
    r1_k3 = _ac(m_hi, 3, 1)
    r10_k3 = _ac(m_hi, 3, 10)
    r1_k4 = _ac(m_hi, 4, 1)
    r10_k4 = _ac(m_hi, 4, 10)
    r10_100_k3 = _ac(m_lo, 3, 10)
    er_k3 = one(avg["effect_size_readings"], m_draw_per_group=m_hi, k=3)
    er_k4 = one(avg["effect_size_readings"], m_draw_per_group=m_hi, k=4)
    ctrl_fw2 = one(d["control_agreement"], reference_arm="resample_fitness_weighted", k=2)
    s.add("Gate 1 & survival", "gates.gate1.rows[encoding='onehot', k=2..4].exact",
          "n_input_bonf, n_contrast_input_carried, frac_input_carried, n_input_lib_cb_input, "
          "n_contrast_bonf, n_con_cb_selected, n_con_cb_input, n_con_cb_reversed, con_disagree_count, gate1_pass")
    s.add("Fitness control agreement", "control_agreement[reference_arm='resample_fitness_weighted', k=2]",
          "spearman_z, frac_contrast_in_ref_exact")
    s.add("Resample averaging", f"resample_averaging.cells[m_draw_per_group in {m_lo}/{m_hi}, k=3,4, R in 1,10]",
          "mean_z.jaccard_mean, median_exact_log10_p.jaccard_mean, top20_sd_z_median, est_R_total_seconds")
    s.add("Effect sizes", f"resample_averaging.effect_size_readings[m_draw_per_group={m_hi}, k=3,4]",
          "consistent_hits_theta_diff_summary.median_abs_theta_diff, borderline_hits_theta_diff_summary.median_abs_theta_diff")

    rows = [
        dict(design=f"onehot contrast (selected vs input, {m_scan // 1000}k/group)",
             M=f"{m_scan:,} / group",
             L="4 sites × 20", orders="2–4",
             before=f"input-alone exact Bonf: {g(oh2['n_input_bonf'])} / {g(oh3['n_input_bonf'])} / {g(oh4['n_input_bonf'])}",
             treatment="contrast(reference='input') + carried_by",
             after=f"old input-carried {pct(oh2['frac_input_carried'], 1)} / 0% / 0% "
                   f"(lib cb=='input' {pct(oh2['frac_input_lib_cb_input'], 1)} / 0% / 0%)",
             hits=f"contrast exact Bonf: {g(oh2['n_contrast_bonf'])} / {g(oh3['n_contrast_bonf'])} / {g(oh4['n_contrast_bonf'])}",
             testable="100% / 84% / 13%" if not QUICK else NQ,  # typed full-run values
             gate="Gate 1: old input-carried fraction ≤ 10% (0 when ≤ 5)", ok=g1["passed"]),
        dict(design=f"resample averaging across R in {{1..10}}, M = {hi_t}/group "
                    f"({avg['n_reps']} reps)",
             M=f"{m_hi:,} / group", L="4 sites × 20", orders="2–4 (k = 3, 4 shown)",
             before=f"R = 1 Jaccard (med_lpe / mean_z): k = 3 {g(r1_k3['median_exact_log10_p']['jaccard_mean'])} / "
                    f"{g(r1_k3['mean_z']['jaccard_mean'])}; k = 4 {g(r1_k4['median_exact_log10_p']['jaccard_mean'])} / "
                    f"{g(r1_k4['mean_z']['jaccard_mean'])}",
             treatment="average R = 10 resamples (mean_z & median exact log10 p)",
             after=f"R = 10 Jaccard: k = 3 {g(r10_k3['median_exact_log10_p']['jaccard_mean'])} / "
                   f"{g(r10_k3['mean_z']['jaccard_mean'])}; k = 4 {g(r10_k4['median_exact_log10_p']['jaccard_mean'])} / "
                   f"{g(r10_k4['mean_z']['jaccard_mean'])}",
             hits=f"k = 3: {g(r10_k3['median_exact_log10_p']['n_hits_mean'])} hits; k = 4: {g(r10_k4['median_exact_log10_p']['n_hits_mean'])} hits",
             testable="—",
             gate="resample averaging achieves Jaccard ≥ 0.85 at k = 3 and k = 4",
             ok=bool(r10_k3["median_exact_log10_p"]["stable"] and r10_k4["median_exact_log10_p"]["stable"])),
    ]
    para = (f"GB1 contrast passes Gate 1 on `onehot`: of {g(oh2['n_input_bonf'])} k = 2 input-alone "
            f"exact-Bonferroni hits, {g(oh2['n_contrast_input_carried'])} ({pct(oh2['frac_input_carried'], 1)}) "
            f"are old input-carried ({g(oh2['n_input_lib_cb_input'])} = {pct(oh2['frac_input_lib_cb_input'], 1)} "
            f"with library `carried_by == 'input'`), and 0 at k = 3–4. Across {g(oh2['n_contrast_bonf'])} "
            f"k = 2 contrast hits, `carried_by` is selected {g(oh2['n_con_cb_selected'])}, input "
            f"{g(oh2['n_con_cb_input'])}, reversed {g(oh2['n_con_cb_reversed'])} (old logic disagrees on "
            f"{g(oh2['con_disagree_count'])}/{g(oh2['n_contrast_bonf'])} at k = 2 and "
            f"{g(oh3['con_disagree_count'])}/{g(oh3['n_contrast_bonf'])} at k = 3 where |z_in| < 2); "
            f"contrast agrees with fitness-weighted resampling (k = 2 ρ(z) = {g(ctrl_fw2['spearman_z'])}, "
            f"{pct(ctrl_fw2['frac_contrast_in_ref_exact'], 1)} overlap). Averaging R = 10 resamples cuts "
            f"top-20 SD(z) roughly by 3× ({g(r1_k3['top20_sd_z_median'])} → {g(r10_k3['top20_sd_z_median'])} "
            f"at k = 3, {hi_t}), raising k = 3 Jaccard to {g(r10_k3['mean_z']['jaccard_mean'])} (`mean_z`) / "
            f"{g(r10_k3['median_exact_log10_p']['jaccard_mean'])} (`med_lpe`) at {hi_t} "
            f"({g(r10_100_k3['mean_z']['jaccard_mean'])} / {g(r10_100_k3['median_exact_log10_p']['jaccard_mean'])} "
            f"at {lo_t}), but leaves k = 4 at Jaccard {g(r10_k4['mean_z']['jaccard_mean'])} / "
            f"{g(r10_k4['median_exact_log10_p']['jaccard_mean'])} ({hi_t}, {g(r10_k4['est_R_total_seconds'])} s): "
            f"averaging cannot remove finite-M empty-cell untestability or reach full ~87M/45.5M read power, "
            f"though full read multiplicities would require |θ_diff| thresholds alongside significance "
            f"({hi_t} consistent median |θ_diff| {g(er_k3['consistent_hits_theta_diff_summary']['median_abs_theta_diff'])} "
            f"at k = 3, {g(er_k4['consistent_hits_theta_diff_summary']['median_abs_theta_diff'])} at k = 4 vs "
            f"borderline {g(er_k3['borderline_hits_theta_diff_summary']['median_abs_theta_diff'])} / "
            f"{g(er_k4['borderline_hits_theta_diff_summary']['median_abs_theta_diff'])}). "
            "Write-up: `gb1_contrast.md` §1–6.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def _twins_curve(R):
    """Mean z_rank / z_paired over replicates at n_twins 1 and 8, per (regime, D)."""
    agg = {}
    for r in R:
        agg.setdefault((r["regime"], r["D"]), []).append(r)
    out = []
    for (reg, D), rs in agg.items():
        def m(stat, n):
            v = [x["curve"][str(n)][stat] for x in rs if x["curve"][str(n)].get(stat) is not None]
            return sum(v) / len(v) if v else None
        zr1, zr8, zp1, zp8 = m("z_rank", 1), m("z_rank", 8), m("z_paired", 1), m("z_paired", 8)
        out.append(dict(regime=reg, D=D, zr1=zr1, zr8=zr8, zp1=zp1, zp8=zp8,
                        gr=zr8 / zr1 if D > 0 and zr1 and zr1 >= 1 else None,
                        gp=zp8 / zp1 if D > 0 and zp1 and zp1 >= 1 else None,
                        found=sum(x["library_n8"]["mean_twins_found"] for x in rs) / len(rs)))
    return out


def ex_twins(d):
    s = Src("twins.json")
    q1 = [r for r in d.get("q1", []) if r.get("gated")]
    by = {k: sum(1 for r in q1 if r[k].get("gate")) for k in ("z_paired", "z_perm", "z_rank")}
    s.add("Q1 calibration gates", "q1[gated=true]", "z_rank.gate, z_perm.gate, z_paired.gate, "
          "mean_twins_found")
    gains = [x for x in _twins_curve(d.get("q4a", [])) if x["D"] > 0 and x["gr"]]
    s.add("Q4a n_twins curve", "q4a[] grouped by (regime, D), mean over replicates",
          "curve['1'|'8'].z_rank, curve['1'|'8'].z_paired, library_n8.mean_twins_found")
    q2 = d.get("q2", [])
    pooled = [r for r in q2 if r["regime"].startswith("human_FOUNDERS") or "pooled" in r["regime"]]
    s.add("Q2 pooled founders", "q2[regime=pooled founders]", "n_index, twins.default."
          "n_survive_rescaled, strata rows")
    q3 = (d.get("q3") or {}).get("records", [])
    sim3 = [r for r in q3 if r["source"].startswith("sim") and r["k"] == 3]
    s.add("Q3 neutral windows", "q3.records[source startswith 'sim', k=3]",
          "n_index, default.n_survive_rescaled, default.mean_twins_found")
    pool = (d.get("q5") or {}).get("pool", [])
    s.add("Q5 replacement pool", "q5.pool[]", "config, mean_twins_found, frac_short")
    found = [r["mean_twins_found"] for r in q1]
    ok = by["z_rank"] >= len(q1) - 2 if q1 else None
    q3txt = ", ".join(f"{(r.get('default') or {}).get('n_survive_rescaled')}/{r.get('n_index')}"
                      for r in sim3)
    rows = [dict(design=f"random pre-specified targets on real nulls ({len(q1)} gated rows)",
                 M=rng([r["M"] for r in q1]), L="—", orders="2–4",
                 before="z_paired passes " + f"{by['z_paired']}/{len(q1)}",
                 treatment="z_rank (primary since M7.6b)",
                 after=f"z_rank passes {by['z_rank']}/{len(q1)}; z_perm {by['z_perm']}/{len(q1)}",
                 hits="neutral windows k = 3: " + (q3txt or "n/a") + " survive twins",
                 testable="twins found " + rng(found, 3),
                 gate="aggregate z calibrated (mean ±0.2, sd 0.85–1.15, rejections in binomial "
                 "range) in all but ≤ 2 gated rows", ok=ok)]
    bad = [r for r in q1 if not r["z_rank"].get("gate")]
    s.add("Q1 failing z_rank rows", "q1[gated=true, z_rank.gate=false]",
          "regime, k, variant, z_rank.mean, z_rank.rej05, z_rank.n, z_rank.binom95")
    btxt = "; ".join(f"{r['regime']} k = {r['k']} ({r.get('variant')}): mean {g(r['z_rank']['mean'])}, "
                     f"{r['z_rank']['rej05']} of {r['z_rank']['n']} rejected at 5 % (binomial range "
                     f"{r['z_rank']['binom95'][0]}–{r['z_rank']['binom95'][1]})" for r in bad) or "none"
    gtxt = ", ".join(f"{x['regime']} D={x['D']}: {g(x['gr'])}×" for x in gains) or "n/a"
    ptxt = "; ".join(f"{x['config']}: {g(x['mean_twins_found'])} found, {pct(x['frac_short'], 1)} "
                     "short" for x in pool) or "n/a"
    ld = load("twins_ld") or {}
    ldtxt = ""
    if ld.get("g1"):
        g1 = ld["g1"]["rows"]
        reps = ld.get("g1b") or []
        s.lines.append("M7.10 LD matching: `twins_ld.json` g1.rows[], g1b[].rows[] → "
                       "`config, n_survive_rescaled_all, n_index`")

        def surv(cfg):
            out = [f"{r['n_survive_rescaled_all']}/{r['n_index']}" for r in g1 if r["config"] == cfg]
            for rep in reps:
                out += [f"{r['n_survive_rescaled_all']}/{r['n_index']}" for r in rep["rows"]
                        if r["config"] == cfg]
            return ", ".join(out)
        cfgs = [g1[0]["config"]] + [c for c in ("r2 tol 0.05", "margins tol 0.2, max_shift 1000")
                                    if any(r["config"] == c for r in g1)]
        ldtxt = (" Matching twins on the LD inside the tuple (`ld_match`, M7.10, `twins_ld.md`) "
                 "does not make them a null inside LD: index hits surviving rescaling on four "
                 "neutral coalescent seeds (gate ≤ 5): "
                 + "; ".join(f"{c}: {surv(c)}" for c in cfgs) + ".")
    para = (f"For pre-specified targets the aggregate twins test is calibrated on real nulls with "
            f"`z_rank` ({by['z_rank']} of {len(q1)} gated rows pass all three gates; `z_perm` "
            f"{by['z_perm']}, `z_paired` {by['z_paired']}, which right-skewed g2 contrasts bias "
            f"low). Rows where z_rank fails: {btxt}. The M7.6b widening levels (MAF tolerance "
            "relaxed for twin-short targets) biased z_rank upward at k = 4 under LD (+0.25 on EUR); "
            "since M7.10 `widen='auto'` widens only the shift range at k ≥ 4 "
            "(twins.md, 'The k = 4 regression and its fix'), at the cost of more twin-short "
            "targets at k = 4. The 1 → 8 twins gain in z_rank on planted signals with real "
            f"backgrounds is {gtxt}. Replacement pool on k = 4 under LD (Q5): {ptxt}. Twins do not "
            f"give a local background inside LD: on neutral coalescent windows (k = 3) index hits "
            f"surviving twin rescaling: {q3txt or 'n/a'}.{ldtxt} They do not fix pooled ancestry; "
            "strata do. Write-up: `twins.md`, Q1–Q6 and the section on changes since M7.6b.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_allocator(d):
    """M8 gate 4: plans on the 1000 Genomes founders (validation/allocator.py)."""
    R, s = d["records"], Src("allocator.json")
    runs = [(r, b, rb) for r in R for b, rb in r["runs"].items() if "scans" in rb]

    def bud(b):
        b = float(b)
        return f"{b / 60:g} min" if b >= 60 else f"{b:g} s"

    def split_l(rr):
        return [x["lambda_q95"] for _, _, rb in rr for x in rb["scans"]
                if x["ran"] and x.get("family") == "split" and x.get("lambda_q95") is not None]

    def nsplit(rr, key="n_significant"):
        return sum(rb["hits"]["split"][key] for _, _, rb in rr)

    single = [x for x in runs if x[0]["arm"] in ("EUR_F", "AFR_F")]
    pooled = [x for x in runs if x[0]["arm"] == "FOUNDERS"]
    none = [x for x in runs if x[0]["arm"] == "FOUNDERS_NONE"]
    s.add("runs", "records[arm, device].runs[budget]",
          "scans[].lambda_q95 (family='split'), hits.split.n_significant, "
          "hits.window.n_significant, expected_null_bound, total_ratio, total_time_ok")
    s.add("plans", "records[arm, device].plans[budget].scans", "name, k, device, testable_est")
    def orders_of(rr):
        ks = sorted({x["k"] for _, _, rb in rr for x in rb["plan"]["scans"]})
        return ", ".join(map(str, ks)) or "n/a"

    tot_ok = [rb["total_time_ok"] for _, _, rb in runs]
    nscan = [x for _, _, rb in runs for x in rb["scans"] if x["ran"]]
    ratios = [rb["total_ratio"] for _, _, rb in runs]
    meta = d["meta"]
    budgets = "/".join(bud(b) for b in meta["run_budgets_seconds"])
    devs = "/".join(meta["devices"])

    def M(arm):
        return g(meta["arms"][arm]["M"]) if arm in meta["arms"] else "n/a"
    rows = []
    if single:
        win = [rb["hits"]["window"]["n_significant"] for _, _, rb in single]
        wtr = any(rb["hits"]["window"]["truncated"] for _, _, rb in single)
        bound = max(rb["expected_null_bound"] for _, _, rb in single)
        rows.append(dict(
            design=f"far split vs window, single-ancestry founders (EUR_F M = {M('EUR_F')}, "
                   f"AFR_F M = {M('AFR_F')}); plans at {budgets} on {devs}",
            M=f"{M('EUR_F')} / {M('AFR_F')}", L=g(meta["arms"]["EUR_F"]["L"]),
            orders=", ".join(sorted({str(x["k"]) for _, _, rb in single for x in rb["scans"]})),
            before="far-split λ_q95 " + rng(split_l(single)),
            treatment="hgsse.allocate plan: joint weighted Bonferroni, exact p",
            after=f"{nsplit(single, 'n_cross_chr')} cross-chromosome far-split hits in "
                  f"{len(single)} runs (expected ≤ {g(bound)} per run)",
            hits=f"far split cross-chr {nsplit(single, 'n_cross_chr')}, same-chr "
                 f"{nsplit(single, 'n_same_chr')} (long-range LD); window {min(win):,}–"
                 f"{max(win):,}{'+' if wtr else ''} per run (haplotype structure)",
            testable="—",
            gate="cross-chromosome far-split plan-significant hits consistent with alpha "
                 "(≤ 1 over all runs)",
            ok=nsplit(single, "n_cross_chr") <= 1))
    if pooled and none:
        chosen = sorted({n for _, _, rb in pooled for n in rb["plan"]["notes"]
                         if n.startswith("strata:")})
        lp = split_l(pooled)
        rows.append(dict(
            design=f"pooled founders (five continents), plans at {budgets}",
            M=M("FOUNDERS"), L=g(meta["arms"]["FOUNDERS"]["L"]), orders="2–6",
            before="far-split λ_q95 " + rng(split_l(none)) + " (no strata)",
            treatment="structure= report + strata dict {super, pop}"
                      + (f" ({chosen[0]})" if chosen else ""),
            after="far-split λ_q95 " + rng(lp),
            hits=f"far split cross-chr {nsplit(none, 'n_cross_chr'):,} → "
                 f"{nsplit(pooled, 'n_cross_chr')} (all far split {nsplit(none):,} → "
                 f"{nsplit(pooled)}; retention-capped without strata)",
            testable="—",
            gate="plan takes the recommended strata; far-split λ_q95 ≤ 1.15 and ≤ 1 "
                 "cross-chromosome hit",
            ok=bool(chosen) and bool(lp) and max(lp) <= 1.15
            and nsplit(pooled, "n_cross_chr") <= 1))
    rows.append(dict(
        design=f"estimated vs actual plan time, all arms ({len(runs)} runs, {len(nscan)} scans)",
        M="—", L="—", orders="—", before="—", treatment="cost model measured on the dataset",
        after=f"actual / estimate {min(ratios):.2f}–{max(ratios):.2f}",
        hits="—", testable="—",
        gate="plan totals within 2× (CPU) / 1.5× (GPU)",
        ok=all(tot_ok)))
    para = (f"The allocator planned and ran portfolios on the 1000 Genomes founders at {budgets} "
            f"on {devs}. On single-ancestry founders the far-split scans gave "
            f"{nsplit(single, 'n_cross_chr') if single else 'n/a'} plan-significant "
            "cross-chromosome hits (the exact null) and "
            f"{nsplit(single, 'n_same_chr') if single else 'n/a'} on one chromosome (long-range "
            f"LD beyond the measured decay length), with far-split λ_q95 "
            f"{rng(split_l(single)) if single else 'n/a'}; within-window scans give thousands "
            "of plan-significant hits, which are haplotype structure, not interactions. On "
            "pooled founders the plan takes super-population strata from the structure report "
            f"and far-split λ_q95 falls from {rng(split_l(none)) if none else 'n/a'} to "
            f"{rng(split_l(pooled)) if pooled else 'n/a'}. Plan totals ran within the time "
            f"tolerance in {sum(tot_ok)} of {len(tot_ok)} runs (actual / estimate "
            f"{min(ratios):.2f}–{max(ratios):.2f}). Orders in the plans: single ancestry "
            f"{orders_of(single)}, pooled with strata {orders_of(pooled)}; the orders left out "
            "are not powered at any reach (sparse tables), so extra budget buys reach, not "
            "orders, there. Write-up: `allocator.md` (plans, marginal-return tables, naive "
            "baseline).")
    return dict(rows=rows, paragraph=para, sources=s.lines)


# Requirements written into the M11 / M15 plans (docs/IMPLEMENTATION_PLAN.md, M11 and M15
# progress logs): agreement of the tilted exact p with the reference computation, and the
# per-table cost at M = 10^6 (single thread).
EXACT_AGREE_LOG10 = 1e-9
COST_TARGET_S = 0.05


def secs(x):
    """Wall time with a unit: ms below 1 s, minutes above 2 min."""
    if x is None:
        return "n/a"
    if x < 1:
        return f"{g(x * 1e3)} ms"
    if x < 120:
        return f"{g(x)} s"
    return f"{g(x / 60)} min"


def ex_strata_m11(d):
    """M11: tilted exact stratified p (P1) and the conditional score / sparse flag (P2)."""
    s = Src("strata_m11.json")
    a, b, c, dd = d["p1a"], d["p1b"], d["p1c"], d["p1d"]
    s.add("P1a tilted vs convolution", "p1a", "n, n_drawn, max_err, n_fallback, min_log10_p, "
          "max_bound_ln, by_k[].k, reference.{n, max_err}, large[].{M, err}")
    s.add("P1b below the switch", "p1b", "n, bit_identical, switch_pairs")
    s.add("P1c cost per table", "p1c.rows[M = largest M]", "after_s, before_s (measured) or "
          "before_model_s (convolution cost model), k, S")
    s.add("P1d thousands of strata", "p1d", "max_err, n_compared, n_fallback, rows[].{S, after_s}")
    s.add("P2 score calibration", "p2b.bins[], p2b.n_candidates, p2c[].rates.{lps, lpe}['1e-05']",
          "rej05_lpc, rej05_lps, rej05_lpe; ratio (rate / nominal)")
    s.add("P2d sparse_strata flag", "p2d.candidate[threshold=3, k_min=3], p2d.cell[threshold=3]",
          "false_alarm, miss, n_cells, n_bad")
    large = a.get("large") or []
    errs = [a["max_err"], dd["max_err"]] + [r["err"] for r in large]
    ks = sorted(r["k"] for r in a["by_k"])
    Ss = sorted({r["S"] for r in dd["rows"]})
    ok1 = max(errs) <= EXACT_AGREE_LOG10 and b["bit_identical"] == b["n"]
    mx = max(r["M"] for r in c["rows"])
    top = [r for r in c["rows"] if r["M"] == mx]
    before = [r["before_s"] if r.get("before_s") is not None else r["before_model_s"] for r in top]
    after = [r["after_s"] for r in top]
    bins = d["p2b"]["bins"]
    p2c = d["p2c"]
    tail = [r["rates"]["lps"]["1e-05"]["ratio"] for r in p2c]
    tail_e = [r["rates"]["lpe"]["1e-05"]["ratio"] for r in p2c]
    fc = one(d["p2d"]["candidate"], threshold=3.0, k_min=3)
    fl = one(d["p2d"]["cell"], threshold=3.0)
    rows = [
        dict(design=f"P1a–P1d: tilted exact stratified p vs the convolution ({g(a['n'])} random "
                    f"tables, S = {rng(Ss)} strata in P1d, large-M checks to M = "
                    f"{g(max((r['M'] for r in large), default=None))})",
             M="—", L="—", orders=korders(ks), before="convolution (reference)",
             treatment=f"`method='auto'` (tilted above {g(b['switch_pairs'])} pair terms)",
             after=f"max |Δlog10 p| {g(a['max_err'])} (P1a), {g(dd['max_err'])} (P1d), "
                   f"{g(max((r['err'] for r in large), default=None))} (large M)",
             hits=f"fallbacks {a['n_fallback']} of {g(a['n'])} (P1a), {dd['n_fallback']} (P1d)",
             testable=f"bit-identical below the switch {g(b['bit_identical'])}/{g(b['n'])}",
             gate=f"|Δlog10 p| ≤ {EXACT_AGREE_LOG10:.0e} and bit-identical below the switch",
             ok=ok1),
        dict(design=f"P1c: cost per hit table at M = {g(mx)} ({len(top)} tables, k = "
                    f"{korders(sorted({r['k'] for r in top}))}, S = "
                    f"{slash(str(x) for x in sorted({r['S'] for r in top}))}, single thread)",
             M=g(mx), L="—", orders=korders(sorted({r["k"] for r in top})),
             before=f"convolution {secs(min(before))}–{secs(max(before))}",
             treatment="tilted computation (automatic)",
             after=f"{secs(min(after))}–{secs(max(after))}",
             hits="—", testable="—",
             gate=f"≤ {COST_TARGET_S * 1e3:g} ms per table at M = {g(mx)}",
             ok=max(after) <= COST_TARGET_S),
        dict(design=f"P2: conditional score `log10_p_score` on null grids ({g(d['p2b']['n_candidates'])} "
                    f"candidates in {len(bins)} (k, mfc) bins) and at small p ({len(p2c)} designs)",
             M="—", L="—", orders=korders(sorted({r["k"] for r in bins})),
             before=f"g2_common 5 % rate {pct(min(r['rej05_lpc'] for r in bins))}–"
                    f"{pct(max(r['rej05_lpc'] for r in bins))}",
             treatment="conditional score (NaN below 3 informative strata)",
             after=f"score {pct(min(r['rej05_lps'] for r in bins))}–"
                   f"{pct(max(r['rej05_lps'] for r in bins))}; exact "
                   f"{pct(min(r['rej05_lpe'] for r in bins))}–{pct(max(r['rej05_lpe'] for r in bins))}",
             hits=f"rate / nominal at 10⁻⁵: score {rng(tail)}×, exact {rng(tail_e)}×",
             testable=f"`sparse_strata` flag: false alarms {pct(fc['false_alarm'], 0)}, misses "
                      f"{pct(fc['miss'], 0)} (bins); {pct(fl['false_alarm'], 0)} / "
                      f"{pct(fl['miss'], 0)} over {fl['n_cells']} cells",
             gate="(diagnostic column: no pass/fail gate)", ok=None),
    ]
    para = (f"The tilted computation of the exact stratified p agrees with the convolution to "
            f"{g(a['max_err'])} in log10 p over {g(a['n'])} random tables (k = {korders(ks)}, "
            f"{a['n_fallback']} fallbacks to the convolution, p down to 10^{g(a['min_log10_p'])}), "
            f"to {g(a['reference']['max_err'])} against the Python reference and to "
            f"{g(dd['max_err'])} with {rng(Ss)} strata; below the switch it is the "
            f"convolution ({g(b['bit_identical'])} of {g(b['n'])} tables bit-identical). At M = "
            f"{g(mx)} a table costs {secs(min(after))}–{secs(max(after))} against "
            f"{secs(min(before))}–{secs(max(before))} for the convolution (measured or from its "
            f"cost model). The conditional score `log10_p_score` fixes the 5 % level where "
            f"`g2_common` is anti-conservative (5 % rate per bin {pct(min(r['rej05_lps'] for r in bins))}–"
            f"{pct(max(r['rej05_lps'] for r in bins))} against up to "
            f"{pct(max(r['rej05_lpc'] for r in bins))}), but not the far tail with sparse strata: "
            f"at 10⁻⁵ its rate is {rng(tail)}× nominal over the small-p designs, while the exact p "
            f"stays at {rng(tail_e)}×. It is a diagnostic, not a p to correct for multiple testing; "
            f"the exact p remains the reported p. The `sparse_strata` flag (k ≥ 3, mfc < 3) misses "
            f"{pct(fc['miss'], 0)} of the anti-conservative bins. Write-up: `strata_m11.md`; plan, "
            "M11 progress log.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_tarone(d):
    """M12: opt-in full Tarone testability (T1 correctness ... T5 determinism)."""
    s = Src("tarone.json")
    t1, t2, t3, t4, t5 = d["t1"], d["t2"], d["t3"], d["t4"], d["t5"]
    s.add("T1 scan vs brute force", "t1", "rows[].{k, kind, strata, M, equal_binned, ge_exact, "
          "shift_scan}, all_equal, all_ge, all_dominate, max_gap_decades")
    s.add("T2 FWER", "t2[]", "params.{k, M}, n_rep, shift_median, rates[alpha].{full, minimal}."
          "{fwer, fwer_hi95, within}")
    s.add("T3 power", "t3[]", "curve[z_mult=1.0].{power_minimal, power_full}, gain_max")
    s.add("T4 cost", "t4.rows[]", "full_ratio, default_ratio, hits_identical")
    s.add("T5 determinism", "t5", "rows[].identical, all_identical")
    R1 = t1["rows"]
    ks1 = sorted({r["k"] for r in R1})
    kinds = sorted({r["kind"] for r in R1})
    strata = sorted({r["strata"] for r in R1 if r["strata"]})
    alphas = sorted(t2[0]["rates"], key=float)

    def fw(a, arm="full", key="fwer"):
        return [r["rates"][a][arm][key] for r in t2]
    within = all(r["rates"][a]["full"]["within"] for r in t2 for a in r["rates"])
    k2 = sorted({r["params"]["k"] for r in t2})
    M2 = [r["params"].get("M") for r in t2]

    dr = [r["default_ratio"] for r in t4["rows"] if r.get("default_ratio") is not None]

    def at_zn(r, key):
        return one(r["curve"], z_mult=1.0)[key]
    rows = [
        dict(design=f"T1 / T5: `n_testable_tarone` vs brute force, every candidate of a window "
                    f"topology ({len(R1)} designs: {', '.join(kinds)} spectra × "
                    f"{' / '.join(['no strata'] + [f'{x} strata' for x in strata])})",
             M=rng([r["M"] for r in R1]), L="—", orders=korders(ks1),
             before="brute-force solve on the same bins", treatment="`scan(tarone='full')`",
             after=f"equal {sum(r['equal_binned'] for r in R1)}/{len(R1)}; ≥ exact denominator "
                   f"{sum(r['ge_exact'] for r in R1)}/{len(R1)} (largest gap "
                   f"{g(t1['max_gap_decades'])} decades)",
             hits="—",
             testable=f"T5 identical over threads / paths in "
                      f"{sum(r['identical'] for r in t5['rows'])}/{len(t5['rows'])} designs",
             gate="T1: equals the brute-force solve, ≥ the exact denominator, cumulative histogram "
                  "dominates; T5: deterministic",
             ok=bool(t1["all_equal"] and t1["all_ge"] and t1["all_dominate"]
                     and t5["all_identical"])),
        dict(design=f"T2: family-wise error on null data ({len(t2)} designs, "
                    f"{rng([r['n_rep'] for r in t2])} replicates; synthetic, 1000 Genomes and "
                    "coalescent haplotype segments)",
             M=rng(M2) + " (synthetic)", L="—", orders=korders(k2),
             before=f"minimal denominator: FWER {rng(fw('0.05', 'minimal'))} at α = 0.05",
             treatment="full Tarone denominator",
             after=f"FWER {rng(fw('0.05'))} at α = 0.05 (upper 95 % ≤ "
                   f"{g(max(fw('0.05', key='fwer_hi95')))}); "
                   + "; ".join(f"{rng(fw(a))} at {a}" for a in alphas if a != "0.05"),
             hits=f"denominator shift {rng([r['shift_median'] for r in t2], 2)} decades (median)",
             testable="—",
             gate=f"FWER ≤ α (or its 95 % lower bound ≤ α) at α = {' / '.join(alphas)} in every "
                  "design",
             ok=within),
        dict(design=f"T3 power on planted shifts ({len(t3)} designs) and T4 cost "
                    f"({len(t4['rows'])} top-K window scans, CPU, {t4['threads']} threads)",
             M=rng([r["M"] for r in t3]), L="—", orders=korders(sorted({r["k"] for r in t3})),
             before=f"power at z_N, minimal: {rng([at_zn(r, 'power_minimal') for r in t3], 2)}",
             treatment="full denominator (`tarone='full'`)",
             after=f"power {rng([at_zn(r, 'power_full') for r in t3], 2)}; largest gain "
                   f"{rng([r['gain_max'] for r in t3], 2)}",
             hits=f"scan time full / default {rng([r['full_ratio'] for r in t4['rows']])}×",
             testable=(f"default / base build {rng(dr)}×; " if dr else "no base build; ")
                      + f"hits identical {sum(r['hits_identical'] for r in t4['rows'])}/"
                      f"{len(t4['rows'])}",
             gate="(power and cost: measured, no pass/fail gate)", ok=None),
    ]
    para = (f"With `tarone='full'` the scan's denominator equals a brute-force solve on the same "
            f"bins in {sum(r['equal_binned'] for r in R1)} of {len(R1)} designs (k = {korders(ks1)}) "
            f"and is never below the exact full-Tarone denominator (largest gap "
            f"{g(t1['max_gap_decades'])} decades); counts are identical across threads and paths. "
            f"On {len(t2)} null designs the family-wise error at α = 0.05 is "
            f"{rng(fw('0.05'))} (minimal denominator {rng(fw('0.05', 'minimal'))}), "
            f"{'inside α at every level tested' if within else 'NOT inside α at every level'}; "
            f"the FWER claim is proven only for candidates with valid p "
            f"conditional on all margins, and for overlapping candidates in LD it rests on these "
            f"simulations. Power at the minimal-count threshold rises from "
            f"{rng([at_zn(r, 'power_minimal') for r in t3], 2)} to "
            f"{rng([at_zn(r, 'power_full') for r in t3], 2)}; the price is a "
            f"{rng([r['full_ratio'] for r in t4['rows']])}× slower top-K CPU scan (opt-in; no GPU "
            "path, not with `contrast=`). Write-up: `tarone.md`; plan, M12 progress log.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_contrast_m15(d):
    """M15: two-group contrast exact p without the work cap (C1-C5)."""
    s = Src("contrast_m15.json")
    c1, c2, c3, c4, c5 = d["c1"], d["c2"], d["c3"], d["c4"], d["c5"]
    s.add("C1 tilted vs enumeration", "c1", "n, n_drawn, max_err, n_fallback, min_log10_p, "
          "max_bound_ln, counts.k, reference.max_err")
    s.add("C2 below the switch", "c2", "n, bit_identical_enumeration, bit_identical_pre_m15, "
          "n_above_switch")
    s.add("C3 the cap and the cost", "c3", "n, n_capped_before, n_capped_after, "
          "max_err_independent, rows[].{M_per_group, capped_before, after_s, method}")
    s.add("C4 null calibration", "c4.sparse[], c4.dense[]", "rej_0.05, rej_0.01, rej_0.001, "
          "ks_uniform_p")
    s.add("C5 no regression", "c5", "against, rows[].{n_hits, differing_columns, "
          "n_capped_before, changes_only_where_capped}")
    ks = sorted(int(k) for k in c1["counts"]["k"])
    pre = c2.get("bit_identical_pre_m15")
    ok1 = (c1["max_err"] <= EXACT_AGREE_LOG10 and c2["bit_identical_enumeration"] == c2["n"]
           and (pre is None or pre == c2["n"])
           and all(r["changes_only_where_capped"] for r in c5["rows"]))
    R3 = c3["rows"]
    Ms = sorted({r["M_per_group"] for r in R3})
    cap = [r for r in R3 if r["capped_before"]]
    top = [r for r in R3 if r["M_per_group"] == Ms[-1]]
    cap_top = [r for r in top if r["capped_before"]]
    worst_top = max(r["after_s"] for r in top)
    worst_cap = max((r["after_s"] for r in cap), default=None)
    nom = (("0.05", 0.05), ("0.01", 0.01), ("0.001", 0.001))
    sp, de = c4["sparse"], c4["dense"]

    def above(rs):
        return [r for r in rs if any(r[f"rej_{a}"] > x for a, x in nom)]
    sp_up, de_up = above(sp), above(de)
    n_changed = sum(1 for r in c5["rows"] if r["differing_columns"])
    rows = [
        dict(design=f"C1 / C2 / C5: tilted (forced) vs the M9c enumeration on {g(c1['n'])} random "
                    f"two-group tables; automatic choice below the switch; "
                    f"{len(c5['rows'])} contrast scans",
             M="—", L="—", orders=korders(ks), before="M9c enumeration (reference)",
             treatment="`method='auto'` (tilted above the enumeration's work cap)",
             after=f"max |Δlog10 p| {g(c1['max_err'])}, {c1['n_fallback']} fallbacks",
             hits=f"C5 vs {c5['against']}: {n_changed} of {len(c5['rows'])} scans differ, only "
                  f"where capped before",
             testable=f"bit-identical below the switch {g(c2['bit_identical_enumeration'])}/"
                      f"{g(c2['n'])}" + (f" (pre-M15 build {g(pre)}/{g(c2['n'])})"
                                         if pre is not None else ""),
             gate=f"|Δlog10 p| ≤ {EXACT_AGREE_LOG10:.0e}; bit-identical below the switch; scans "
                  "change only where capped",
             ok=ok1),
        dict(design=f"C3: dense tables ({c3['n']}: k × M per group {g(Ms[0])}–{g(Ms[-1])} × "
                    "strata × alleles × effect)",
             M=f"{g(Ms[0])}–{g(Ms[-1])} / group", L="—",
             orders=korders(sorted({r["k"] for r in R3})),
             before=f"capped {c3['n_capped_before']} of {c3['n']}",
             treatment="tilted pair of group windows (automatic)",
             after=f"capped {c3['n_capped_after']}; vs lgamma-free computation ≤ "
                   f"{g(c3['max_err_independent'])}",
             hits="—", testable="—", gate="no table capped (exact p for every dense table)",
             ok=c3["n_capped_after"] == 0),
        dict(design=f"C3 cost per table at M = {g(Ms[-1])} per group ({len(top)} tables, single "
                    "thread)",
             M=f"{g(Ms[-1])} / group", L="—", orders=korders(sorted({r["k"] for r in top})),
             before=f"formerly capped: {len(cap_top)} tables", treatment="automatic choice",
             after=f"formerly capped ≤ {secs(max((r['after_s'] for r in cap_top), default=None))}; "
                   f"every table ≤ {secs(worst_top)}",
             hits="—", testable="—",
             gate=f"≤ {COST_TARGET_S * 1e3:g} ms per table at M = {g(Ms[-1])} per group (every table)",
             ok=worst_top <= COST_TARGET_S),
        dict(design=f"C4: null calibration, {len(sp)} sparse designs (tilted forced) and "
                    f"{len(de)} dense formerly capped designs",
             M="—", L="—", orders=korders(sorted({r["k"] for r in sp + de})),
             before="—", treatment="exact p",
             after="sparse " + " / ".join(f"{pct(max(r[f'rej_{a}'] for r in sp), 2)}"
                                          for a, _ in nom)
                   + "; dense " + " / ".join(f"{pct(min(r[f'rej_{a}'] for r in de), 2)}–"
                                             f"{pct(max(r[f'rej_{a}'] for r in de), 2)}"
                                             for a, _ in nom)
                   + " at 5 / 1 / 0.1 % (sparse: maximum)",
             hits=f"designs above nominal at some level: sparse {len(sp_up)}/{len(sp)}, dense "
                  f"{len(de_up)}/{len(de)}",
             testable=f"dense KS p {rng([r['ks_uniform_p'] for r in de], 2)}",
             gate="rejection rate ≤ nominal at 5 / 1 / 0.1 % on every null design",
             ok=not sp_up and not de_up),
    ]
    para = (f"For two groups the exact contrast p is now computed from tilted windows of the two "
            f"groups with a certified bound: on {g(c1['n'])} random tables it agrees with the M9c "
            f"enumeration to {g(c1['max_err'])} in log10 p ({c1['n_fallback']} fallbacks, p down to "
            f"10^{g(c1['min_log10_p'])}); below the switch the automatic choice is the enumeration "
            f"bit for bit, and contrast scans change only on hits that were capped. On "
            f"{c3['n']} dense tables {c3['n_capped_before']} were capped before and "
            f"{c3['n_capped_after']} are now. The cost target ({COST_TARGET_S * 1e3:g} ms per table "
            f"at {g(Ms[-1])} per group) is "
            f"{'met' if worst_cap is not None and worst_cap <= COST_TARGET_S else 'not met'} by "
            f"every formerly capped table (at most {secs(worst_cap)} over all sizes); over all "
            f"tables at that size it is {'met' if worst_top <= COST_TARGET_S else 'not met'}: "
            f"tables below the switch stay on the enumeration and keep its cost, up to "
            f"{secs(worst_top)}. On null "
            f"data {len(sp_up)} of {len(sp)} sparse and {len(de_up)} of {len(de)} dense designs "
            f"reject above the nominal level at some level (sparse maxima "
            + " / ".join(pct(max(r[f'rej_{a}'] for r in sp), 2) for a, _ in nom)
            + f" at 5 / 1 / 0.1 %; dense 5 % {pct(min(r['rej_0.05'] for r in de), 2)}–"
            f"{pct(max(r['rej_0.05'] for r in de), 2)}): a dense table's exact p is nearly "
            f"continuous, so its rate is the nominal one up to binomial error, not below it. "
            "Three or more groups keep the M9c enumeration and its cap. Write-up: "
            "`contrast_m15.md`; plan, M15 progress log.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_higher_order_controls(d):
    """M13: recovery of published k >= 3 terms; pre-registered gates G1-G5 (stored JSON)."""
    s = Src("higher_order_controls.json")
    G = d["gates"]
    ds = {x["name"]: x for x in d["datasets"]}
    s.add("pre-registered gates", "gates.M13_G1..M13_G5", "criterion, required, n_landscapes, "
          "mode_pass_counts, passed")
    s.add("per-landscape gate metrics", "gates.M13_G1..G3.detail[mode][landscape]",
          "rho, recall, precision, sign_tp, tp / n_sig")
    s.add("specificity", "gates.M13_G4", "n_gated_cells, by_mode[mode].{n_tuples_total, "
          "ctrl_ord1_fp, ctrl_ord12_fp, ctrl_ord1_fp_frac}")
    s.add("entry-mode equivalence", "gates.M13_G5.rows[]", "max_abs_z_diff, max_abs_lpe_diff")
    s.add("datasets", "datasets[]", "name, M, L")

    def order_row(key, dd):
        def build():
            gt = G[key]
            if not gt.get("n_landscapes"):
                raise LookupError(f"{key}: no landscape at d = {dd} in this run")
            det = gt["detail"]
            modes = list(gt["mode_pass_counts"])
            names = list(det[modes[0]])

            def per(metric, nd=2):
                return "; ".join(f"{m} {rng([det[m][n].get(metric) for n in names], nd)}"
                                 for m in modes)
            return dict(
                design=f"d = {dd}: {gt['n_landscapes']} published-truth landscapes "
                       f"({', '.join(names)})",
                M=rng([ds[n]["M"] for n in names if n in ds]),
                L=rng([ds[n]["L"] for n in names if n in ds]), orders=str(dd),
                before="ρ(|z|, |coef|): " + per("rho"),
                treatment="entry modes " + " / ".join(f"`{m}`" for m in modes)
                          + " vs lower-order controls",
                after="landscapes passing: " + "; ".join(
                    f"{m} {gt['mode_pass_counts'][m]}/{gt['n_landscapes']}" for m in modes),
                hits="recall " + per("recall") + "; precision " + per("precision"),
                testable=("sign agreement of TPs " + per("sign_tp"))
                if any("sign_tp" in det[m][n] for m in modes for n in names) else "—",
                gate=f"{key.replace('_', '-')} (pre-registered): {gt['criterion']}",
                ok=gt["passed"])
        return qrow(build, f"d = {dd}: published-truth landscapes",
                    f"{key.replace('_', '-')} (pre-registered)", s)

    g4, g5 = G["M13_G4"], G["M13_G5"]
    bm = g4["by_mode"]
    modes4 = list(bm)
    ntup = bm[modes4[0]]["n_tuples_total"]

    def per4(key):
        return " / ".join(g(bm[m][key]) for m in modes4)
    r5 = g5.get("rows") or []
    rows = [order_row("M13_G1", 3), order_row("M13_G2", 4), order_row("M13_G3", 5),
            dict(design=f"specificity: lower-order controls ({g4['n_gated_cells']} gated "
                        f"(landscape, order) cells, {g(ntup)} tuples)",
                 M="—", L="—", orders="3–5", before="—",
                 treatment="modes " + " / ".join(f"`{m}`" for m in modes4),
                 after="ctrl_ord1 exact-Bonferroni FPs " + per4("ctrl_ord1_fp"),
                 hits="ctrl_ord12 FPs " + per4("ctrl_ord12_fp"),
                 testable="ctrl_ord1 FP fraction " + " / ".join(
                     pct(bm[m]["ctrl_ord1_fp_frac"], 2) for m in modes4),
                 gate="M13-G4 (pre-registered): " + g4["criterion"], ok=g4["passed"]),
            dict(design=f"phenotype column (`phenocol_q25`) vs contrast (`contrast_q25`), "
                        f"{len(r5)} checks",
                 M="—", L="—", orders=korders(sorted({r["order"] for r in r5})) if r5 else "—",
                 before="—", treatment="same tuples, two entry modes",
                 after=f"max |Δz| {g(max((r['max_abs_z_diff'] for r in r5), default=None))}; "
                       f"max |Δlog10 p_exact| "
                       f"{g(max((r['max_abs_lpe_diff'] for r in r5), default=None))}",
                 hits="—", testable="—",
                 gate="M13-G5 (pre-registered): " + g5["criterion"], ok=g5["passed"])]

    def gtxt(key):
        gt = G[key]
        if gt.get("passed") is None:
            return f"{key.replace('_', '-')} {NQ}"
        pc = gt.get("mode_pass_counts")
        if pc is None:
            return f"{key.replace('_', '-')} {verdict(gt['passed'])}"
        return (f"{key.replace('_', '-')} {verdict(gt['passed'])} ("
                + ", ".join(f"{m} {pc[m]}/{gt['n_landscapes']}" for m in pc) + ")")

    def rho(key, m):
        det = G[key].get("detail", {}).get(m, {})
        return rng([v.get("rho") for v in det.values()], 2)
    rec_g = [G[k].get("passed") for k in ("M13_G1", "M13_G2", "M13_G3")]
    rec_txt = ("failed at every order" if all(x is False for x in rec_g if x is not None)
               else "passed at some order")
    para = (f"Pre-registered recovery of published k ≥ 3 terms {rec_txt}: "
            f"{gtxt('M13_G1')}, {gtxt('M13_G2')}, {gtxt('M13_G3')} (landscapes passing per entry "
            f"mode; each landscape must pass every criterion of its order). The gates were not "
            f"loosened after the run. At d = 3 the thresholded contrast `contrast_q50` ranks best "
            f"(ρ {rho('M13_G1', 'contrast_q50')}) but its sign agreement on true positives is "
            f"{rng([v.get('sign_tp') for v in G['M13_G1']['detail']['contrast_q50'].values()], 2)} "
            f"and it gives {bm['contrast_q50']['ctrl_ord12_fp']} false positives on the pairwise "
            f"control (`ctrl_ord12`), the thresholding trap; `weighted_exp` avoids it "
            f"({bm['weighted_exp']['ctrl_ord12_fp']} such false positives, sign agreement "
            f"{rng([v.get('sign_tp') for v in G['M13_G1']['detail']['weighted_exp'].values()], 2)}) "
            f"but its ρ ({rho('M13_G1', 'weighted_exp')}) and recall "
            f"({rng([v.get('recall') for v in G['M13_G1']['detail']['weighted_exp'].values()], 2)}) "
            f"miss the d = 3 thresholds. At d = 5, ρ is {rho('M13_G3', 'weighted_exp')} for "
            f"`weighted_exp`. Specificity on the additive "
            f"control passes ({gtxt('M13_G4')}: {per4('ctrl_ord1_fp')} false positives of "
            f"{g(ntup)} tuples for {' / '.join(modes4)}), and the phenotype-column and contrast "
            f"entry modes give the same statistic ({gtxt('M13_G5')}). Results come from the "
            "stored JSON; the script was not re-run for this summary. Write-up: "
            "`higher_order_controls.md`; plan, M13 progress log.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


def ex_head_to_head(d):
    """M14: HGSSE against PLINK 1.9 and BitEpi, the two comparators that could be built."""
    s = Src("head_to_head.json")
    tools = d["tools"]
    built = [t for t, v in tools.items() if v.get("available")]
    unbuilt = [t for t, v in tools.items() if not v.get("available")]
    nb = {1: "one", 2: "two", 3: "three"}.get(len(built), str(len(built)))
    cmp_gate = (f"({nb}-tool comparison, {' and '.join(f'`{t}`' for t in built)}: "
                "no pass/fail gate)")
    s.add("tools", "tools[tool]", "available, version, status")
    s.add("GAMETES planted sets", "gametes[].orders[k = planted order].{hgsse_contrast, "
          "plink.{fe, boost, logistic}, bitepi}.planted[]",
          "rank, significant / passes_perm_max_rule, log10_p_exact_bonf / log10_p_bonf")
    s.add("yeast published pairs", "yeast.summary[tool], yeast.{markers, marker_rule, traits}",
          "n_published, n_significant, top10_clumped, n_sig_clumps_unpublished")
    s.add("shared null", "yeast_null.rows[test]", "cross_chr.lambda_median, "
          "within_chr.lambda_median, n_bonferroni, n_untestable")
    s.add("speed", "speed.rows[].runs[threads = 6]", "tool, wall_median, skipped")
    # GAMETES: every planted set at its own order
    rec = {}  # tool -> list of (rank, significant)
    bonf = {}
    for gm in d["gametes"]:
        for P in gm["planted"]:
            o = gm["orders"].get(str(len(P)))
            if o is None:
                continue
            arms = [("HGSSE contrast", o.get("hgsse_contrast"), "significant")]
            arms += [(f"PLINK {t}", (o.get("plink") or {}).get(t), "significant")
                     for t in ("fe", "boost", "logistic")]
            arms += [("BitEpi (permutation rule)", o.get("bitepi"), "passes_perm_max_rule")]
            for tool, arm, key in arms:
                if not arm:
                    continue
                for p in arm.get("planted") or []:
                    if p.get("snps") == P and p.get("rank") is not None:
                        rec.setdefault(tool, []).append((p["rank"], bool(p.get(key))))
                        lb = p.get("log10_p_exact_bonf", p.get("log10_p_bonf"))
                        if lb is not None and len(P) == 2:
                            bonf.setdefault(tool, []).append(lb)
    order = list(rec)
    det = "; ".join(f"{t} {sum(x[1] for x in rec[t])}/{len(rec[t])}" for t in order)
    maxrank = max(x[0] for t in order for x in rec[t])
    y, ys = d["yeast"], d["yeast"]["summary"]
    ytools = list(ys)
    npub = ys[ytools[0]]["n_published"]
    nl = d["yeast_null"]
    nr = nl["rows"]

    hg = next(t for t in ytools if t.startswith("HGSSE"))
    ahead = [t for t in ytools if t != hg
             and (ys[t]["top10_clumped"] or 0) > (ys[hg]["top10_clumped"] or 0)]

    def ysum(key):
        return "; ".join(f"{t} {'n/a' if ys[t][key] is None else ys[t][key]}" for t in ytools)
    # speed: 6-thread (the script's thread count) runs of every configuration
    nthr = d["threads"]
    slower, gpu_best, n_cfg = [], 0, 0
    for r in d["speed"]["rows"]:
        runs = [x for x in r["runs"] if x.get("threads") == nthr and x.get("wall_median")]
        cpu = [x for x in runs if x["tool"].startswith("HGSSE") and x.get("device") == "cpu"]
        gpu = [x for x in runs if x["tool"].startswith("HGSSE") and x.get("device") == "cuda"]
        oth = [x for x in runs if not x["tool"].startswith("HGSSE")]
        if not cpu or not oth:
            continue
        n_cfg += 1
        best = min(oth, key=lambda x: x["wall_median"])
        if cpu[0]["wall_median"] > best["wall_median"]:
            slower.append(f"{r['data']} k = {r['k']}, {r['n_markers']:,} markers: HGSSE CPU "
                          f"{g(cpu[0]['wall_median'])} s vs {best['tool']} "
                          f"{g(best['wall_median'])} s")
        if gpu and gpu[0]["wall_median"] < best["wall_median"]:
            gpu_best += 1
    rows = [
        dict(design=f"GAMETES benchmark sets ({len(d['gametes'])}), every planted pair / triple "
                    "at its own order",
             M=rng([gm["n_samples"] for gm in d["gametes"]]),
             L=rng([gm["n_snps"] for gm in d["gametes"]]), orders="2–3",
             before="—", treatment="HGSSE `contrast=` (case / control), exact p",
             after="planted sets significant: " + det + " (PLINK: pairs only)",
             hits=f"planted set ranked ≤ {maxrank} by every tool",
             testable="Bonferroni log10 p of planted pairs: " + "; ".join(
                 f"{t} {rng(v, 3)}" for t, v in bonf.items()),
             gate=cmp_gate, ok=None),
        dict(design=f"yeast BY×RM, {g(y['markers'])} markers ({y['marker_rule']}), "
                    f"{len(y['traits'])} binarised traits, {npub} published QTL–QTL pairs",
             M=rng([t["n_samples"] for t in y["traits"].values()]), L=g(y["markers"]),
             orders="2", before="—", treatment="each tool's own significance rule",
             after="published pairs significant: " + ysum("n_significant"),
             hits="published pairs in top 10 clumps: " + ysum("top10_clumped"),
             testable="significant clumps not published: " + ysum("n_sig_clumps_unpublished"),
             gate=cmp_gate, ok=None),
        dict(design=f"shared null: {nl['n_perm']} permutation(s) of {nl['trait_permuted']}, "
                    f"{g(nl['markers'])} markers, every pair",
             M="—", L=g(nl["markers"]), orders="2",
             before="λ cross-chr " + "; ".join(f"{t} {g(v['cross_chr']['lambda_median'])}"
                                               for t, v in nr.items()),
             treatment="—",
             after="λ within-chr " + "; ".join(f"{t} {g(v['within_chr']['lambda_median'])}"
                                               for t, v in nr.items()),
             hits="Bonferroni hits " + "; ".join(f"{t} {v['n_bonferroni']}" for t, v in nr.items()),
             testable="untestable pairs " + "; ".join(f"{t} {v['n_untestable']}"
                                                      for t, v in nr.items()),
             gate=cmp_gate, ok=None),
        dict(design=f"speed, {nthr} threads ({n_cfg} configurations with HGSSE CPU and another "
                    "tool; medians)",
             M="—", L="—", orders=korders(sorted({r["k"] for r in d["speed"]["rows"]})),
             before="—", treatment="HGSSE CPU and GPU",
             after=f"HGSSE CPU slower than the fastest other tool in {len(slower)} of {n_cfg}",
             hits=f"HGSSE GPU faster than every other tool in {gpu_best} of {n_cfg}",
             testable="—",
             gate=cmp_gate, ok=None),
    ]
    para = (f"A {nb}-tool comparison, not a broad benchmark: of the "
            f"{len(tools)} comparators planned only {' and '.join(f'`{t}`' for t in built)} could "
            f"be built offline ({', '.join(f'`{t}`' for t in unbuilt)} could not), so there are no GAMETES replicates and power "
            f"cannot be estimated from {len(d['gametes'])} sets. On those sets every tool ranks "
            f"every planted set at or near the top (rank ≤ {maxrank}) and the significance rules "
            f"agree ({det}); they do not separate the tools. On the yeast cross "
            f"({len(y['traits'])} traits binarised at the median, {npub} published pairs from a "
            f"larger panel and a continuous model) every tool is weak: published pairs significant "
            f"{ysum('n_significant')}; in the top 10 clumps {ysum('top10_clumped')}: "
            f"{len(ahead)} of the {len(ytools) - 1} other tests place more published pairs there "
            f"than HGSSE{' (' + ', '.join(ahead) + ')' if ahead else ''}. On the shared permutation null all p-valued tests are "
            f"calibrated alike (λ cross-chr "
            + ", ".join(g(v["cross_chr"]["lambda_median"]) for v in nr.values())
            + f"; Bonferroni hits {', '.join(str(v['n_bonferroni']) for v in nr.values())}). "
            f"Speed at {nthr} threads: HGSSE on the CPU is slower than the fastest other tool in "
            f"{len(slower)} of {n_cfg} configurations ({'; '.join(slower) or 'none'}); the GPU "
            f"path is fastest in {gpu_best} of {n_cfg}. Results come from the stored JSON; the "
            "script and the tool binaries were not re-run for this summary. Write-up: "
            "`head_to_head.md`; plan, M14 progress log.")
    return dict(rows=rows, paragraph=para, sources=s.lines)


EXTRACTORS = dict(human_ld=ex_human_ld, human_strata=ex_human_strata, coalescent=ex_coalescent,
                  yeast=ex_yeast, hgdp_missing=ex_hgdp_missing, hgdp_batch=ex_hgdp_batch,
                  msa=ex_msa, msa_phylo=ex_msa_phylo, hivdb=ex_hivdb, hivdb_twins=ex_hivdb_twins,
                  selex=ex_selex, selex_replicates=ex_selex_replicates,
                  selex_contrast=ex_selex_contrast, epistasis=ex_epistasis, gb1=ex_gb1,
                  gb1_contrast=ex_gb1_contrast, twins=ex_twins,
                  twins_k3_exception=ex_twins_k3_exception, twins_external=ex_twins_external,
                  twins_external_pathogen=ex_twins_external_pathogen, allocator=ex_allocator,
                  strata_m11=ex_strata_m11, tarone=ex_tarone, contrast_m15=ex_contrast_m15,
                  higher_order_controls=ex_higher_order_controls, head_to_head=ex_head_to_head)


# =======================================================================================
# Summary: document
# =======================================================================================
CLAIMS = """
## What the engine can and cannot claim

**Can claim (supported by the rows above).**
- On an exact null with real marginals and real LD inside blocks (single-ancestry
  cross-chromosome tuples, shuffled alignments, background reads at k ≥ 3, complete
  libraries) `g2` is calibrated in the tail at k = 2–4: λ_q95 ≈ 1 and no or very few
  Bonferroni hits. At k = 5 and in sparse tables the χ²₁ reference is anti-conservative; the
  exact conditional p-value controls it (conservatively).
- Sample strata (`strata=`) with correct group labels remove ancestry-driven inflation on
  unlinked tuples at every order (human, simulated and HGDP rows), on CPU and GPU with
  identical hits.
- Per-candidate complete-case counting (`missing="complete_case"`) removes the missing-data
  artefact of shared gap patterns without discarding rows or columns.
- De-duplication (one sample per family, `collapse_duplicates`) removes the relatedness and
  PCR-duplicate inflation that no other treatment touches.
- For pre-specified targets, the k-twins aggregate test (`z_rank`) is calibrated on real
  nulls in most regimes and gains power with more twins (Q4a gains in the twins row). Exceptions are listed in the twins row: at k = 2 on EUR the test is
  conservative, and at k = 4 under LD more targets are short of twins since the M7.10 fix of
  the k = 4 bias.
- Under the default twin search the frequency match is loosened automatically only at
  k = 3, as a last resort; no gated null design has made the k = 3 defaults
  anti-conservative (`twins_k3_exception`, `twins_external`, `twins_external_pathogen`,
  HIVdb). The support is empirical (plan §21.6, §21.8): the loosening has moved z_rank
  down (protein phylogeny nulls) and, inside the gate, up (Pfam PDZ seed, chrMT), and its
  direction depends on the data.

**Cannot claim.**
- A significant k-way term is a property of the joint distribution of the sampled rows, on
  the log-linear scale. It is not evidence of biological interaction (epistasis, synergy)
  unless the design excludes the alternatives listed here; the engine cannot exclude them.
- Within-window hits on haplotype data are haplotype structure: a neutral coalescent model
  with zero epistasis produces them in the same numbers, and they replicate across halves.
  Neither strata nor twins provide a null for them.
- Phylogeny in alignments is only partly controlled (clade strata, identity filtering); no
  tested treatment returns a phylogeny null to λ_q95 ≈ 1.
- Hits in selected libraries measure the selection: thresholding a continuous phenotype
  manufactures interactions (GB1 row), library synthesis bias and PCR duplicates produce
  replicable terms (SELEX rows). Group contrast (`contrast=`, M9) tests whether a k-way term
  differs between groups rather than removing reference structure, so contrast hits must be
  read with `carried_by` and per-group terms (`selex_contrast` and `gb1_contrast` rows).
- k-way terms are conditional on whatever was not measured (treatment history, subtype,
  batch): the HIVdb triples are terms of the sampled isolates, not of a mechanism. Negative
  higher-order terms among strongly co-selected sites read as redundancy on the log-linear
  scale, not synergy.
- Relatedness cannot be expressed as strata (families are far below `min_stratum_size`);
  the engine's `structure_report` flags it from labels or IBS, but only de-duplication
  fixes it.
- The opt-in k = 2 tolerance tail (`WIDEN_K2_TOLERANCE_TAIL`) does not give a valid
  aggregate p: it was anti-conservative on HIVdb, Neisseria MLST and mitochondrial
  genomes (rare-variant spectra, loosened twins rarer than their targets) and on the Pfam
  SH3_1 full phylogeny null, conservative on the Pfam WW seed and protein phylogeny nulls,
  and inside the range on the pathogen designs.
  With it, use the twins only for lambda-style rescaling.
- `auto_tune` (since M7.11) and the allocator (since M8) estimate the testable
  (identifiable) fraction before a scan (one implementation, public as
  `hgsse.tuner.testable_fraction`; plan M7.11 progress log), but no
  validation script records that estimate except the allocator's plans (`testable_est`).
  The testable fractions in the table are measured by the scans themselves; at k ≥ 4 on
  dense LD most candidates are not tests at all, and they still count in `n_evaluated`.
- Each real-data configuration is one realisation; Bonferroni counts are single draws, not
  FWER estimates.
"""


# Engine milestones whose changes alter stored numbers (commit that introduced them).
ENGINE_MARKS = [("ac05f9c", "M7.1 histogram (582 bins): histogram λ and local-null values of "
                 "older runs can be saturated at 37.5 / 316.5"),
                ("22e5d99", "M7.4 onehot complement de-duplication (default since then): "
                 "older onehot runs evaluate both channels of a two-symbol locus; matters only "
                 "for onehot records with such loci")]


def _git(*a):
    r = subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def file_commit(path):
    """(commit, dirty): last commit that changed the file, and whether the working tree
    differs from it."""
    rel = os.path.relpath(path, REPO)
    c = _git("log", "-1", "--format=%h", "--", rel)
    dirty = bool(_git("status", "--porcelain", "--", rel))
    return c, dirty


def predates(commit, mark):
    if not commit:
        return None
    r = subprocess.run(["git", "-C", REPO, "merge-base", "--is-ancestor", mark, commit],
                       capture_output=True)
    return r.returncode != 0


def provenance_section(meta, quick):
    s = ["\n## Provenance and engine version of each result file\n\n",
         "`results commit` = last commit that changed the JSON (`re-run here` = regenerated in "
         "the working tree of this summary). A mark means the file was produced before that "
         "engine change: ",
         "; ".join(f"**{i + 1}** = {txt} ({c})" for i, (c, txt) in enumerate(ENGINE_MARKS)),
         ". Plain-scan λ from unsaturated quantiles and asymptotic Bonferroni counts are not "
         "affected by either change; the quick re-runs (next section) confirm this.\n\n",
         "| script | device | git head recorded in the JSON | results commit | produced before |\n"
         "|---|---|---|---|---|\n"]
    for name, dev, q, gh in meta:
        c, dirty = file_commit(result_paths(name, quick)[0])
        if dirty:
            marks = "—"
            ctxt = "re-run here"
        else:
            marks = ", ".join(str(i + 1) for i, (mk, _) in enumerate(ENGINE_MARKS)
                              if predates(c, mk)) or "—"
            ctxt = c or "untracked"
        s.append(f"| `{name}` | {dev} | {gh[:9] if gh else 'not recorded'} | {ctxt} | {marks} |\n")
    return "".join(s)


def smoke_section():
    p = os.path.join(RESULTS, "run_all.quick.json")
    if not os.path.exists(p):
        return ""
    with open(p) as f:
        log = json.load(f)
    s = ["\n## Reproducibility: quick re-runs against the committed quick JSON\n\n",
         f"From `validation/results/run_all.quick.json` ({log.get('finished', '')}): every "
         "script re-run in `--quick` mode on the current engine, outputs kept out of the "
         "results directory, and compared leaf by leaf with the committed quick JSON, ignoring "
         "timing, provenance and device keys (relative tolerance 1e-6). "
         + (log.get("note") or "") + "\n\n",
         "| script | device passed | exit | wall s | differing leaves | cause |\n"
         "|---|---|---|---|---|---|\n"]
    for r in log.get("runs", []):
        c = r.get("compare")
        nd = c.get("n_differences") if isinstance(c, dict) else None
        nd_txt = "n/a" if nd is None else (f"≥{nd}" if c.get("truncated") else str(nd))
        s.append(f"| `{os.path.basename(r['script'])}` | {r.get('device_passed')} | "
                 f"{r.get('exit_code')} | {r.get('wall_seconds')} | {nd_txt} | "
                 f"{r.get('cause', '')} |\n")
    return "".join(s)


def build_summary(quick=False):
    global QUICK
    QUICK = quick
    try:
        return _build_summary(quick)
    finally:
        QUICK = False


QUICK_NOTE = (
    "\n**Quick build.** Read from the `*.quick.json` files: smaller designs (fewer orders, "
    "datasets, replicates or draws per group) than the full run. Orders, topologies and draw "
    "sizes are taken from what each quick JSON holds; a cell, row or paragraph whose records "
    f"the quick design does not produce reads *{NQ}*. The prose of each paragraph is written "
    "for the full run and is not re-judged against the quick numbers, and the gates are "
    "smoke checks, not the full-run verdicts (see `SUMMARY.md`).\n")


def _build_summary(quick):
    out = ["# HGSSE validation summary (M7.7)\n",
           "Generated by `validation/run_all.py --summary-only` from the "
           f"{'quick' if quick else 'full'}-run JSON files in `validation/results/`. No number "
           "below is typed by hand: each one is read from the JSON file and record named in the "
           "regime's source list. Written for reviewers and other LLMs checking this work; the "
           "per-regime write-ups (`validation/results/<regime>.md`) hold the full tables.\n",
           "\n**Conventions.** λ_q95 = Q95(G²)/3.84 over identifiable candidates (the tail "
           "summary to read; λ_gc = median/0.455 is biased up by sparse tables at k ≥ 3). "
           "`≥` = lower bound (histogram overflow or the 20,000-hit retention cap). Bonferroni "
           "hits are asymptotic at 0.05 over `n_evaluated` unless stated. Values separated by "
           "`/` are per order in the order listed. *Testable* = share of candidates whose table "
           "is identifiable (measured by the scan, not the M7.11 pre-flight estimate). "
           "*Gate*: the check that decides whether the treatment is adequate in that regime; "
           "`FAIL (expected)` rows document a limitation the regime was designed to expose.\n"]
    if quick:
        out.append(QUICK_NOTE)
    meta, missing, errors, regs = [], [], [], []
    for name, label, kind in SCRIPTS:
        d = load(name, quick)
        if d is None:
            missing.append(name)
            continue
        try:
            res = EXTRACTORS[name](d)
        except Exception as e:  # keep the rest of the summary
            errors.append(f"{name}: {e!r}")
            continue
        m = d["meta"] if isinstance(d.get("meta"), dict) else d
        prov = m.get("provenance") if isinstance(m.get("provenance"), dict) else {}
        gh = prov.get("git_head") or prov.get("git_commit") or m.get("git_commit")
        if not gh:  # free-text provenance (tarone: `git`; contrast_m15: `provenance` string)
            txt = m.get("git") or (m.get("provenance") if isinstance(m.get("provenance"), str)
                                   else None)
            h = re.search(r"\b[0-9a-f]{7,40}\b", txt or "")
            if h:
                gh = h.group(0)[:7] + ("+" if re.search(r"dirty|working tree|\+", txt) else "")
        meta.append((name, m.get("device"), m.get("quick"), gh))
        regs.append((name, label, kind, res))
    # table
    out.append("\n## Cross-regime table\n\n")
    head = ["regime", "data", "design (arm)", "M", "L", "k", "λ_q95 before", "treatment",
            "after", "Bonferroni hits before → after", "testable", "gate", "result"]
    out.append("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n")
    for name, label, kind, res in regs:
        for i, r in enumerate(res["rows"]):
            ok = r["ok"]
            exp = "expected to fail" in r["gate"]
            vtxt = verdict(ok) + (" (expected)" if exp and ok is False else "")
            if exp and ok:
                vtxt = "PASS (unexpected)"
            if r.get("nq"):
                vtxt = NQ
            out.append("| " + " | ".join([
                f"**{label}** (`{name}`)" if i == 0 else "″", kind if i == 0 else "″",
                r["design"], r["M"], r["L"], r["orders"], r["before"], r["treatment"],
                r["after"], r["hits"], r["testable"], r["gate"].replace(" (expected to fail)", ""),
                vtxt]) + " |\n")
    # paragraphs
    out.append("\n## Regimes\n")
    for name, label, kind, res in regs:
        out.append(f"\n### {label} (`{name}`)\n\n{res['paragraph']}\n\n*Sources:*\n")
        for line in res["sources"]:
            out.append(f"- {line}\n")
    out.append(CLAIMS)
    out.append(provenance_section(meta, quick))
    out.append(smoke_section())
    if missing:
        out.append(f"\nMissing result files: {', '.join(missing)}.\n")
    if errors:
        out.append("\nExtraction errors (rows omitted):\n" + "".join(f"- {e}\n" for e in errors))
    path = os.path.join(RESULTS, "SUMMARY.quick.md" if quick else "SUMMARY.md")
    with open(path, "w") as f:
        f.write("".join(out))
    nrows = sum(len(res["rows"]) for *_, res in regs)
    nnq = sum(bool(r.get("nq")) for *_, res in regs for r in res["rows"])
    print(f"[run_all] wrote {os.path.relpath(path, REPO)} ({len(regs)} regimes, {nrows} rows"
          f"{f', {nnq} {NQ}' if quick else ''}"
          f"{', errors: ' + '; '.join(errors) if errors else ''})")
    return path, errors


# =======================================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="run the scripts in --quick mode")
    ap.add_argument("--device", choices=("cpu", "cuda", "auto"), default=None,
                    help="passed to scripts that accept it (default: each script's default)")
    ap.add_argument("--only", default=None, help="comma list of scripts (default: all)")
    ap.add_argument("--skip", default="", help="comma list of scripts to skip")
    ap.add_argument("--summary-only", action="store_true",
                    help="rebuild SUMMARY.md from the existing JSON; run nothing")
    ap.add_argument("--summary-quick", action="store_true",
                    help="build SUMMARY.quick.md from the quick JSON instead; without --quick "
                         "it implies --summary-only (runs nothing)")
    ap.add_argument("--no-summary", action="store_true", help="do not rebuild the summary")
    ap.add_argument("--outdir", default=None,
                    help="copy each run's result files here and restore the committed ones")
    ap.add_argument("--compare", action="store_true",
                    help="diff each fresh JSON against the committed (HEAD) JSON, ignoring "
                         "timing / provenance / device keys")
    ap.add_argument("--log-dir", default=None, help="run log directory (default: --outdir or "
                                                     "validation/results)")
    ap.add_argument("--list", action="store_true", help="list the scripts and exit")
    args, extra = ap.parse_known_args(argv)
    if args.list:
        for n, label, kind in SCRIPTS:
            print(f"{n:22s} {label} — {kind}")
        return 0
    if args.summary_quick and not args.quick and not args.summary_only:
        # `--summary-quick` alone used to start the full suite (and then build the full
        # SUMMARY.md). Without --quick the only coherent reading is "rebuild the quick
        # summary", so it implies --summary-only; combined with options that only make sense
        # for a run it is ambiguous and refused.
        run_opts = [o for o, v in (("--only", args.only), ("--skip", args.skip),
                                   ("--device", args.device), ("--outdir", args.outdir),
                                   ("--compare", args.compare), ("--log-dir", args.log_dir),
                                   ("--no-summary", args.no_summary)) if v]
        if run_opts or extra:
            ap.error("--summary-quick without --quick builds SUMMARY.quick.md only and runs "
                     f"nothing; it cannot be combined with {', '.join(run_opts + extra)}. Use "
                     "--quick --summary-quick to run the quick suite and then build "
                     "SUMMARY.quick.md.")
        print("[run_all] --summary-quick without --quick: building SUMMARY.quick.md from the "
              "stored quick JSON (implies --summary-only; nothing is run)", flush=True)
        args.summary_only = True
    if args.summary_only:
        _, err = build_summary(args.summary_quick)
        return 1 if err else 0
    names = NAMES if not args.only else [n for n in args.only.split(",") if n]
    bad = [n for n in names if n not in NAMES]
    if bad:
        ap.error(f"unknown scripts: {bad}")
    names = [n for n in names if n not in args.skip.split(",")]
    if args.outdir:
        os.makedirs(args.outdir, exist_ok=True)
    log_dir = args.log_dir or args.outdir or RESULTS
    os.makedirs(log_dir, exist_ok=True)
    py = python_exe()
    recs = []
    for n in names:
        rec = run_one(py, n, args.quick, args.device, args.outdir, log_dir, extra)
        if args.compare:
            compare_with_committed(rec, n, args.quick)
            c = rec["compare"]
            print(f"[run_all]   compare: {c if isinstance(c, str) else str(c['n_differences']) + ' differences'}")
        recs.append(rec)
    log = dict(runner="validation/run_all.py", argv=sys.argv[1:] if argv is None else argv,
               quick=args.quick, device=args.device, python=py,
               finished=time.strftime("%Y-%m-%d %H:%M:%S"), runs=recs)
    lp = os.path.join(log_dir, f"run_all{'.quick' if args.quick else ''}.json")
    with open(lp, "w") as f:
        json.dump(log, f, indent=1)
    print(f"[run_all] run log: {lp}")
    if not args.no_summary and not args.outdir:
        build_summary(args.quick and args.summary_quick)
    return 0 if all(r["exit_code"] == 0 for r in recs) else 1


if __name__ == "__main__":
    sys.exit(main())
