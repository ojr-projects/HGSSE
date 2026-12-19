#!/usr/bin/env python
"""M14: head-to-head with exhaustive epistasis-search tools (BitEpi, MPI3SNP, Fiuncho,
PLINK --fast-epistasis / --epistasis; SNPInt-GPU if it builds).

Run from the repository root:

    .venv/bin/python validation/head_to_head.py                 # full  -> results/head_to_head.{json,md}
    .venv/bin/python validation/head_to_head.py --quick         # quick -> results/head_to_head.quick.*
    .venv/bin/python validation/head_to_head.py --build-tools   # (re)build the comparators, then exit

Comparator software is untrusted. ``--build-tools`` extracts each archive from the read-only
publication directory into its own new, empty scratch directory
``validation/cache/tools/<tool>/src`` (gitignored), builds there with the exact commands
recorded in ``validation/cache/tools/build_record.json``, and never runs anything inside the
data directory. No network access, no package installs: a tool whose build needs a missing
system library (MPI, Boost, TBB) is recorded as "could not build offline" with the exact
error. A normal run uses the binaries if present and skips a tool cleanly (with a message,
recorded in the JSON) when they are absent.

Data (read-only):
  * GAMETES benchmarks (PUB/gametes_benchmarks): 6 sets, 1,600 samples x 20 or 1,000 SNPs,
    genotypes 0/1/2, balanced case/control ``target``. The planted SNPs are the columns named
    P1, P2[, P3] (pure strict 2- or 3-way models) or M0P0/M0P1 and M1P0/M1P1 (two 2-way
    models, heterogeneity). GAMETES itself is not run: its source does not compile (see the
    build record), so no extra replicates are generated and power is not estimated.
  * Yeast BY x RM (registry 2.1, the 2,110-segregant dev split; 28,220 markers, haploid
    0/1) with the 20 end-point traits of dev_pheno.tsv (identical to
    PUB/yeast_byxrm_bloom2015/dev_pheno.tsv) and the published Bloom et al. 2015 QTL-QTL
    list ``bloom2015_int.txt`` (from PUB/yeast_byxrm_bloom2015/yeast-epistasis-paper-master.tar.gz;
    1-based marker indices into the same 28,220 markers). That list was found on the full
    4,390-segregant panel with a continuous-trait model; here 2,110 segregants and a
    binarised trait are used, so recovery is expected to be partial for every tool.

Mapping to HGSSE (binary columns):
  * Genotype encoding. GAMETES 0/1/2 -> ``reduction="onehot"`` over the alphabet {0,1,2}:
    one binary channel per genotype class (G=0, i.e. the complement of "carries a minor
    allele" = dominant coding; G=1 heterozygote; G=2 recessive). Every channel combination
    of a SNP tuple is a separate 1-df test, so HGSSE runs 3^k tests per SNP k-tuple and pays
    for them in its Bonferroni count. ``min_maf`` = 0.01 per channel keeps the recessive
    channels of SNPs with MAF >= ~0.1. Yeast is haploid: native binary (bit 1 = RM allele).
  * Phenotype. Primary: ``contrast=`` case/control. For a SNP k-tuple the contrast statistic
    is the LRT that the k-way log-linear term differs between cases and controls with every
    lower-order term free per group, which is exactly the (k+1)-way term of the SNP x
    phenotype table, i.e. a k-SNP association with disease. Secondary ("column" mode): the
    phenotype as one more binary column and an unrestricted scan at order k+1; the statistic
    of a (SNPs, phenotype) tuple is identical (checked below), but the family also contains
    every SNP-only (k+1)-tuple, so the Bonferroni count is larger. SNP order k (k = 2, 3, 4)
    is compared with each tool's k-SNP search.
  * Significance. HGSSE: exact conditional p, Bonferroni over n_evaluated (all channel
    tests), alpha = 0.05 ("exact-Bonferroni"). PLINK has no multiple-testing rule (it
    reports pairs below --epi1); we apply Bonferroni over its reported number of valid
    tests, alpha = 0.05. BitEpi reports no p-values; its separate Pvalue.py fits a
    distribution to per-combination phenotype permutations (time-seeded, unadjusted) and is
    not run. For GAMETES we add a phenotype-permutation max-alpha rule (ours, fixed seed).

Rank of a planted / published set = 1 + number of distinct SNP tuples the tool scores
strictly better (ties reported separately). HGSSE ranks a SNP tuple by its best channel
combination. Yeast ranks are after greedy clumping of each tool's sorted output (a pair is
an echo of a stronger pair when both ends lie within CLUMP_BP on the same chromosomes), and a
published pair is matched by an output pair whose ends lie within MATCH_BP of the published
markers (either orientation).

Speed: wall time of the whole tool process (input parsing included) for comparators; for
HGSSE wall time of Dataset.from_numpy + scan (+ annotation of the top 100), in process, from
arrays already in memory (no file parsing), and engine seconds. Medians of --repeats runs,
with the load average and GPU utilisation recorded before each configuration (the RTX 4070
is shared with other agents). Nothing is extrapolated.

Seeds are fixed (--seed); everything except timings is deterministic.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import warnings

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))

import hgsse  # noqa: E402

RESULTS_DIR = os.path.join(HERE, "results")
CACHE = os.path.join(HERE, "cache")
TOOLS = os.path.join(CACHE, "tools")
WORK = os.path.join(CACHE, "head_to_head")
BUILD_RECORD = os.path.join(TOOLS, "build_record.json")

PUB = "/home/oliver/data/hgsse_pub_data"
GAMETES_DIR = os.path.join(PUB, "gametes_benchmarks")
YEAST_PUB = os.path.join(PUB, "yeast_byxrm_bloom2015")
YEAST_DIR = "/home/oliver/code/Multicollis-maximalis/scratch/09_scalefree_me/dev"
YEAST_GENO = os.path.join(YEAST_DIR, "dev_geno.bin")
YEAST_MARKERS = os.path.join(YEAST_DIR, "dev_markers.tsv")
YEAST_PHENO = os.path.join(YEAST_DIR, "dev_pheno.tsv")
YEAST_SHAPE = (2110, 28220)
BLOOM_TAR = os.path.join(YEAST_PUB, "yeast-epistasis-paper-master.tar.gz")
BLOOM_MEMBER = "yeast-epistasis-paper-master/data/bloom2015_int.txt"
BLOOM_CACHE = os.path.join(CACHE, "yeast_pub", "bloom2015_int.txt")

PLINK_BIN = os.path.join(TOOLS, "plink", "src", "plink-ng-master", "1.9", "plink")
BITEPI_BIN = os.path.join(TOOLS, "bitepi", "bin", "BitEpi")

GAMETES_SETS = [
    "GAMETES_Epistasis_2_Way_20atts_0.1H_EDM_1_1",
    "GAMETES_Epistasis_2_Way_20atts_0.4H_EDM_1_1",
    "GAMETES_Epistasis_3_Way_20atts_0.2H_EDM_1_1",
    "GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_50_EDM_2_001",
    "GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_75_EDM_2_001",
    "GAMETES_Epistasis_2_Way_1000atts_0.4H_EDM_1_EDM_1_1",
]
GAMETES_MIN_MAF = 0.01
YEAST_MIN_MAF = 0.05
ALPHA = 0.05
LOG_ALPHA = float(np.log10(ALPHA))
CLUMP_BP = 50_000
MATCH_BP = 50_000
YEAST_DETECT_STEP = 4            # every 4th marker (7,055 markers) for the detection scans
HGSSE_YEAST_TOPK = 5000
BITEPI_YEAST_TOP = 2000          # per thread
PLINK_YEAST_CAP = 20000          # strongest reported pairs kept for ranking / clumping
TIMEOUT = 3600
LONG_RUN = 600                   # a timed configuration slower than this is run once

ARCHIVES = {
    "plink": os.path.join(PUB, "tool_plink", "plink-ng.tar.gz"),
    "bitepi": os.path.join(PUB, "tool_bitepi", "BitEpi.tar.gz"),
    "mpi3snp": os.path.join(PUB, "tool_mpi3snp", "mpi3snp.tar.gz"),
    "fiuncho": os.path.join(PUB, "tool_fiuncho", "fiuncho.tar.gz"),
    "snpint_gpu": os.path.join(PUB, "tool_snpint_gpu", "snpint-gpu.tar.gz"),
    "gametes": os.path.join(PUB, "tool_gametes", "GAMETES_UrbsLab.tar.gz"),
}

WHAT_EACH_TESTS = [
    dict(tool="HGSSE contrast (k SNPs)",
         statistic="G2 LRT of one k-way log-linear term shared by cases and controls vs one per "
                   "group (lower-order terms free per group) = the (k+1)-way SNP x phenotype term",
         df="1", null="no difference of the k-way term between cases and controls",
         multiple_testing="exact conditional p, Bonferroni over every channel test (3^k per SNP "
                          "tuple on 0/1/2 data), alpha 0.05",
         encoding="GAMETES: one-hot genotype classes (dominant / heterozygote / recessive "
                  "indicators); yeast: haploid allele",
         orders="2-6 (any)"),
    dict(tool="HGSSE column mode (k SNPs + phenotype column)",
         statistic="G2 of the (k+1)-way term of the SNP x phenotype table (identical to the "
                   "contrast for a tuple containing the phenotype)",
         df="1", null="no (k+1)-way interaction",
         multiple_testing="as contrast, but the family is every (k+1)-tuple of SNPs and "
                          "phenotype, including SNP-only tuples",
         encoding="as contrast; phenotype one binary column", orders="k+1 <= 6"),
    dict(tool="PLINK 1.9 --fast-epistasis (default)",
         statistic="PLINK 1.07 allele-based test: difference of the allelic log odds ratio "
                   "(SNP-SNP association) between cases and controls, from 3x3 genotype "
                   "tables, with Ueki-Cordell variance and empty-cell corrections",
         df="1 (chi-square)", null="equal allelic SNP-SNP association in cases and controls",
         multiple_testing="none built in (reports p < --epi1, default 1e-4); Bonferroni over "
                          "valid tests applied by us",
         encoding="allele counts (additive); haploid yeast coded as homozygous diploid",
         orders="2"),
    dict(tool="PLINK 1.9 --fast-epistasis boost",
         statistic="BOOST (Wan et al. 2010): LRT of the saturated 3x3x2 log-linear model vs "
                   "the no-interaction (main effects) model, approximate fit",
         df="4 (fewer when genotype classes are absent)",
         null="no SNP x SNP interaction on the logit scale (genotypic)",
         multiple_testing="none built in (reports p < 5e-6); Bonferroni applied by us",
         encoding="genotypic (3 classes); haploid yeast: 2 classes (df 1)", orders="2"),
    dict(tool="PLINK 1.9 --epistasis (logistic)",
         statistic="Wald test of the product term in logit(P) = b0 + b1 A + b2 B + b3 A*B",
         df="1", null="b3 = 0 (allelic dosage product)",
         multiple_testing="none built in (reports p < 1e-4); Bonferroni applied by us",
         encoding="additive dosage", orders="2"),
    dict(tool="BitEpi alpha (k SNPs)",
         statistic="alpha = gain in weighted Gini purity of the 3^k x 2 genotype-by-phenotype "
                   "table over the best (k-1)-SNP subset",
         df="n/a", null="none (effect-size ranking)",
         multiple_testing="none (top-N or alpha threshold); Pvalue.py fits a distribution to "
                          "per-tuple phenotype permutations (unadjusted, not run here)",
         encoding="genotypic (3 classes)", orders="1-4"),
    dict(tool="MPI3SNP", statistic="mutual information of the 27x2 table (3 SNPs)", df="n/a",
         null="none (top-N)", multiple_testing="none", encoding="genotypic",
         orders="3 only; not built (needs MPI)"),
    dict(tool="Fiuncho", statistic="mutual information of the 3^k x 2 table", df="n/a",
         null="none (top-N)", multiple_testing="none", encoding="genotypic",
         orders="2+; not built (needs MPI; app fetches tclap from GitHub)"),
]


# --------------------------------------------------------------------------- utilities

def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _archive_commit(path):
    try:
        with tarfile.open(path) as t:
            return t.pax_headers.get("comment")
    except Exception:
        return None


def gpu_state():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], stderr=subprocess.DEVNULL, timeout=20).decode()
        name, util, used, total = [s.strip() for s in out.strip().splitlines()[0].split(",")]
        return dict(name=name, util_pct=float(util), mem_used_mib=float(used),
                    mem_total_mib=float(total))
    except Exception:
        return None


def load_state():
    la = os.getloadavg()
    return dict(load1=round(la[0], 2), load5=round(la[1], 2), gpu=gpu_state())


def environment():
    cpu = None
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    return dict(cpu=cpu, n_cpus=os.cpu_count(), platform=platform.platform(),
                python=sys.version.split()[0], hgsse=hgsse.__version__,
                hgsse_cuda=bool(hgsse.has_cuda()), gpu=gpu_state(), git_commit=_git_commit())


def run_timed(cmd, cwd, log_path, timeout=TIMEOUT):
    t0 = time.perf_counter()
    try:
        with open(log_path, "w") as log:
            p = subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                               timeout=timeout)
        rc, timed_out = p.returncode, False
    except subprocess.TimeoutExpired:
        rc, timed_out = None, True
    wall = time.perf_counter() - t0
    with open(log_path, errors="replace") as f:
        text = f.read()
    return dict(wall=wall, returncode=rc, timed_out=timed_out, log=text)


def rank_of(values, truth_value):
    """1 + #strictly better, #ties (others equal), over an array of per-tuple values."""
    v = np.asarray(values, dtype=float)
    return int(1 + np.sum(v > truth_value)), int(np.sum(v == truth_value) - 1)


@contextlib.contextmanager
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def nlog10p(p):
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore"):
        return -np.log10(np.clip(p, 1e-320, 1.0))


# --------------------------------------------------------------------------- tool builds

def _tail(text, n=6):
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return lines[-n:]


def build_tools(threads):
    """Extract each archive into an empty scratch dir and build there. Records everything."""
    os.makedirs(TOOLS, exist_ok=True)
    rec = dict(date=time.strftime("%Y-%m-%d %H:%M:%S"), tools={})

    def extract(tool):
        d = os.path.join(TOOLS, tool)
        src = os.path.join(d, "src")
        if os.path.isdir(src):
            shutil.rmtree(src)
        os.makedirs(src)
        with tarfile.open(ARCHIVES[tool]) as t:
            t.extractall(src, filter="data")
        return d, src

    def step(cmd, cwd, name, env=None):
        log = os.path.join(TOOLS, f"{name}.log")
        t0 = time.perf_counter()
        with open(log, "w") as f:
            p = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=env)
        with open(log, errors="replace") as f:
            text = f.read()
        return dict(cmd=" ".join(cmd), cwd=os.path.relpath(cwd, REPO), returncode=p.returncode,
                    seconds=round(time.perf_counter() - t0, 1), tail=_tail(text, 8))

    # PLINK 1.9: no LAPACK on this machine (NO_LAPACK + the NOLAPACK define, which is the
    # documented switch), system zlib instead of the bundled zlib-1.3.2 (not in the archive).
    d, src = extract("plink")
    p19 = os.path.join(src, "plink-ng-master", "1.9")
    hdr = os.path.join(p19, "plink_common.h")
    with open(hdr) as f:
        s = f.read()
    with open(hdr, "w") as f:
        f.write(s.replace("// #define NOLAPACK", "#define NOLAPACK", 1))
    flags = "-Wall -O2 -I../2.0/simde"
    rec["tools"]["plink"] = dict(
        archive=os.path.basename(ARCHIVES["plink"]),
        source_edit="plink_common.h: uncomment '#define NOLAPACK' (documented NO_LAPACK switch)",
        build=step(["make", f"-j{threads}", "NO_LAPACK=1", "ZLIB=-lz", f"CFLAGS={flags}",
                    f"CXXFLAGS={flags}"], p19, "plink_build"),
        build_flags=f"make NO_LAPACK=1 ZLIB=-lz CFLAGS='{flags}' (generic x86-64, -O2)")

    # BitEpi: the g++ line of its compile.sh, output into bin/.
    d, src = extract("bitepi")
    os.makedirs(os.path.join(d, "bin"), exist_ok=True)
    bsrc = os.path.join(src, "BitEpi-master")
    rec["tools"]["bitepi"] = dict(
        archive=os.path.basename(ARCHIVES["bitepi"]),
        build=step(["g++", "-o", os.path.join(d, "bin", "BitEpi"), "-O3",
                    os.path.join(bsrc, "BitEpi.cpp"), os.path.join(bsrc, "csvparser.c"),
                    "-pthread"], d, "bitepi_build"),
        build_flags="g++ -O3 BitEpi.cpp csvparser.c -pthread (as compile.sh)")

    # MPI3SNP and Fiuncho: CMake configure; both need MPI, which is not installed.
    for tool, sub, extra in (("mpi3snp", "mpi3snp-master", ["-DTARGET_ARCH=CPU"]),
                             ("fiuncho", "fiuncho-main", [])):
        d, src = extract(tool)
        b = os.path.join(d, "build")
        shutil.rmtree(b, ignore_errors=True)
        os.makedirs(b)
        rec["tools"][tool] = dict(
            archive=os.path.basename(ARCHIVES[tool]),
            build=step(["cmake", os.path.join(src, sub), "-DCMAKE_BUILD_TYPE=Release"] + extra,
                       b, f"{tool}_configure"))

    # SNPInt-GPU: CMake configure (policy floor raised for CMake 4; NVML from the CUDA
    # toolkit stubs). Boost and TBB are not installed.
    d, src = extract("snpint_gpu")
    b = os.path.join(d, "build")
    shutil.rmtree(b, ignore_errors=True)
    os.makedirs(b)
    cuda = "/usr/local/cuda-12.9/targets/x86_64-linux"
    rec["tools"]["snpint_gpu"] = dict(
        archive=os.path.basename(ARCHIVES["snpint_gpu"]),
        build=step(["cmake", os.path.join(src, "snpint-gpu-master"), "-DCMAKE_BUILD_TYPE=Release",
                    "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
                    f"-DNVML_INCLUDE_DIR={cuda}/include",
                    f"-DNVML_LIBRARY={cuda}/lib/stubs/libnvidia-ml.so"], b,
                   "snpint_gpu_configure"))

    # GAMETES: no javac / ant launcher; the JDK's compiler module is installed and is javac.
    d, src = extract("gametes")
    cls = os.path.join(d, "classes")
    shutil.rmtree(cls, ignore_errors=True)
    os.makedirs(cls)
    javas = []
    for root, _, files in os.walk(os.path.join(src, "GAMETES-master", "src")):
        javas += [os.path.join(root, f) for f in files if f.endswith(".java")]
    rec["tools"]["gametes"] = dict(
        archive=os.path.basename(ARCHIVES["gametes"]),
        build=step(["java", "-m", "jdk.compiler/com.sun.tools.javac.Main", "-nowarn", "-d", cls]
                   + sorted(javas), d, "gametes_compile"))
    for tool, r in rec["tools"].items():
        r["archive_commit"] = _archive_commit(ARCHIVES[tool])
        r["archive_sha256"] = _sha256(ARCHIVES[tool])
        r["built"] = r["build"]["returncode"] == 0 and tool in ("plink", "bitepi")
    with open(BUILD_RECORD, "w") as f:
        json.dump(rec, f, indent=1)
    return rec


def tool_status():
    rec = None
    if os.path.exists(BUILD_RECORD):
        with open(BUILD_RECORD) as f:
            rec = json.load(f)
    st = {}
    for tool, binary in (("plink", PLINK_BIN), ("bitepi", BITEPI_BIN)):
        ok = os.path.exists(binary) and os.access(binary, os.X_OK)
        st[tool] = dict(available=ok, binary=os.path.relpath(binary, REPO))
        if not ok:
            print(f"[skip] {tool}: binary {os.path.relpath(binary, REPO)} absent "
                  f"(run with --build-tools)", flush=True)
    if st["plink"]["available"]:
        out = subprocess.run([PLINK_BIN, "--version"], capture_output=True, text=True).stdout
        st["plink"]["version"] = out.strip()
    if st["bitepi"]["available"]:
        st["bitepi"]["version"] = "no version string; identified by archive commit"
    for tool in ("mpi3snp", "fiuncho", "snpint_gpu", "gametes"):
        st[tool] = dict(available=False)
    for tool in ARCHIVES:
        st[tool]["archive"] = os.path.relpath(ARCHIVES[tool], PUB)
        st[tool]["archive_commit"] = _archive_commit(ARCHIVES[tool])
        if rec and tool in rec["tools"]:
            r = rec["tools"][tool]
            st[tool]["build"] = r["build"]
            st[tool]["build_flags"] = r.get("build_flags")
            st[tool]["source_edit"] = r.get("source_edit")
            st[tool]["archive_sha256"] = r.get("archive_sha256")
    reasons = {
        "mpi3snp": "could not build offline: CMake 'Could NOT find MPI (missing: MPI_C_FOUND "
                   "MPI_CXX_FOUND)'; MPI is not installed (no install, no download)",
        "fiuncho": "could not build offline: CMake 'Missing MPI library' (src/CMakeLists.txt:10); "
                   "its app/ and tests/ also FetchContent tclap / googletest from GitHub",
        "snpint_gpu": "could not build offline: CMake 'Could NOT find Boost (missing: "
                      "Boost_INCLUDE_DIR filesystem program_options)' after NVML was pointed at "
                      "the CUDA stubs; TBB is also absent; host compiler pinned to "
                      "/usr/bin/gcc-10 (absent)",
        "gametes": "source does not compile: 2 syntax errors in simulator/PenetranceTable.java "
                   "(lines 117 and 707, 'illegal start of expression': unbalanced braces) with "
                   "the JDK 21 compiler module (no javac / ant launcher installed); no "
                   "replicates generated",
    }
    for tool, r in reasons.items():
        st[tool]["status"] = r
    return st


# --------------------------------------------------------------------------- data

def load_gametes(name):
    path = os.path.join(GAMETES_DIR, name + ".tsv.gz")
    with gzip.open(path, "rt") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        X = np.loadtxt(f, dtype=np.int64)
    names = hdr[:-1]
    G = X[:, :-1]
    y = X[:, -1].astype(np.int64)
    planted = []
    pcols = [j for j, n in enumerate(names) if re.fullmatch(r"P\d+", n)]
    if pcols:
        planted.append(tuple(pcols))
    models = {}
    for j, n in enumerate(names):
        m = re.fullmatch(r"M(\d+)P(\d+)", n)
        if m:
            models.setdefault(int(m.group(1)), []).append(j)
    for key in sorted(models):
        planted.append(tuple(models[key]))
    maf = G.mean(axis=0) / 2
    maf = np.minimum(maf, 1 - maf)
    return dict(name=name, G=G, y=y, names=names, planted=planted, maf=maf,
                sha256=_sha256(path))


def load_yeast():
    X = (np.fromfile(YEAST_GENO, dtype=np.int8).reshape(YEAST_SHAPE) == 1).astype(np.uint8)
    rows = [ln.rstrip("\n").split("\t") for ln in open(YEAST_MARKERS)]
    mk = rows[1:]
    chrom = np.array([int(r[2]) for r in mk])
    pos = np.array([int(r[3]) for r in mk])
    if [int(r[0]) for r in mk] != list(range(len(mk))):
        raise RuntimeError("unexpected marker order")
    prow = [ln.rstrip("\n").split("\t") for ln in open(YEAST_PHENO)]
    hdr = prow[0]
    traits = {}
    for j, h in enumerate(hdr):
        m = re.fullmatch(r"1_(.+)_1", h)
        if m:
            traits[m.group(1)] = np.array(
                [float(r[j]) if r[j] not in ("", "NA", "nan") else np.nan for r in prow[1:]])
    # published list
    if not os.path.exists(BLOOM_CACHE):
        os.makedirs(os.path.dirname(BLOOM_CACHE), exist_ok=True)
        with tarfile.open(BLOOM_TAR) as t:
            m = t.getmember(BLOOM_MEMBER)
            data = t.extractfile(m).read()
        with open(BLOOM_CACHE, "wb") as f:
            f.write(data)
    roman = {r: i + 1 for i, r in enumerate(
        "I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI".split())}
    pub = {}
    lines = [ln.rstrip("\n").split("\t") for ln in open(BLOOM_CACHE)][1:]
    for r in lines:
        q1, q2 = int(r[1]) - 1, int(r[2]) - 1
        c1, c2 = roman[r[3].replace("chr", "")], roman[r[5].replace("chr", "")]
        if chrom[q1] != c1 or pos[q1] != int(r[4]) or chrom[q2] != c2 or pos[q2] != int(r[6]):
            raise RuntimeError(f"published marker index mismatch: {r[:7]}")
        pub.setdefault(r[0], []).append(dict(q1=q1, q2=q2, chr1=c1, pos1=int(r[4]), chr2=c2,
                                             pos2=int(r[6]), lod=float(r[7])))
    return dict(X=X, chrom=chrom, pos=pos, traits=traits, published=pub,
                published_sha256=_sha256(BLOOM_CACHE))


def binarise(t):
    """High / low split at the trait median; missing values dropped; ties at the median low."""
    keep = ~np.isnan(t)
    med = float(np.median(t[keep]))
    y = (t[keep] > med).astype(np.int64)
    return keep, y, med


def thin(n_total, n):
    return np.unique(np.round(np.linspace(0, n_total - 1, n)).astype(np.int64))


# --------------------------------------------------------------------------- writers

def write_bed(prefix, G, y, chrom, pos, names):
    """G: (N, L) allele counts 0/1/2 of allele C (A2). Writes .bed/.bim/.fam directly."""
    N, L = G.shape
    with open(prefix + ".bim", "w") as f:
        for j in range(L):
            f.write(f"{int(chrom[j])}\t{names[j]}\t0\t{int(pos[j])}\tA\tC\n")
    with open(prefix + ".fam", "w") as f:
        for i in range(N):
            f.write(f"S{i} S{i} 0 0 0 {2 if y[i] else 1}\n")
    lut = np.array([0, 2, 3], dtype=np.uint8)          # 0 -> 00, 1 -> 10 (het), 2 -> 11
    codes = lut[np.asarray(G, dtype=np.int64).T]       # (L, N)
    pad = (-N) % 4
    if pad:
        codes = np.concatenate([codes, np.zeros((L, pad), np.uint8)], axis=1)
    codes = codes.reshape(L, -1, 4)
    b = (codes[:, :, 0] | (codes[:, :, 1] << 2) | (codes[:, :, 2] << 4)
         | (codes[:, :, 3] << 6)).astype(np.uint8)
    with open(prefix + ".bed", "wb") as f:
        f.write(bytes([0x6C, 0x1B, 0x01]))
        f.write(b.tobytes())


def write_bitepi_csv(path, G, y, names):
    G = np.asarray(G, dtype=np.int64)
    with open(path, "w") as f:
        f.write("VarSam," + ",".join(str(int(v)) for v in y) + "\n")
        for j in range(G.shape[1]):
            f.write(names[j] + "," + ",".join(map(str, G[:, j].tolist())) + "\n")


# --------------------------------------------------------------------------- comparators

PLINK_TESTS = {"fe": ["--fast-epistasis"], "boost": ["--fast-epistasis", "boost"],
               "logistic": ["--epistasis"]}


def plink_cmd(bfile, test, threads, out, epi1=None):
    cmd = [PLINK_BIN, "--bfile", bfile, "--allow-no-sex", "--threads", str(threads),
           "--out", out] + PLINK_TESTS[test]
    if epi1 is not None:
        cmd += ["--epi1", repr(float(epi1))]
    return cmd


def run_plink(bfile, test, threads, out, epi1=None, parse=True):
    r = run_timed(plink_cmd(bfile, test, threads, out, epi1), os.path.dirname(out),
                  out + ".runlog")
    m = re.search(r"(\d+) valid tests performed", r["log"])
    r["n_tests"] = int(m.group(1)) if m else None
    r["error"] = None if r["returncode"] == 0 else _tail(r["log"], 3)
    if parse and r["returncode"] == 0:
        r["pairs"] = parse_plink(out + ".epi.cc", test)
    r.pop("log")
    return r


def parse_plink(path, test):
    """-> (snp1 names, snp2 names, stat, p) arrays; NaN rows dropped (counted)."""
    s1, s2, st, pv = [], [], [], []
    with open(path) as f:
        f.readline()
        for line in f:
            t = line.split()
            if not t:
                continue
            p = float(t[-1])
            stat = float(t[4]) if test in ("fe", "boost") else float(t[5])
            s1.append(t[1])
            s2.append(t[3])
            st.append(stat)
            pv.append(p)
    p = np.array(pv, dtype=float)
    ok = ~np.isnan(p)
    return dict(snp1=np.array(s1)[ok], snp2=np.array(s2)[ok], stat=np.array(st)[ok], p=p[ok],
                n_nan=int((~ok).sum()))


def run_bitepi(csv, k, threads, out, top=0, parse=True):
    """top = 0: report every tuple; top >= 1: top per thread (sorted)."""
    t_req = threads
    while True:
        cmd = [BITEPI_BIN, "-i", csv, "-o", out, "-t", str(threads), f"-a{k}"]
        if top is not None:
            cmd.append(str(top))
        cmd.append("-sort")
        r = run_timed(cmd, os.path.dirname(out), out + f".a{k}.runlog")
        m = re.search(r"Reduce the number of thread to (\d+)", r["log"])
        if "So Many Threads" in r["log"] and threads > 1:
            threads = max(1, min(threads - 1, int(m.group(1)) if m else threads - 1))
            continue
        break
    r["threads_requested"] = t_req
    r["threads_used"] = threads
    ok = r["returncode"] == 0 and "ERROR" not in r["log"]
    r["error"] = None if ok else _tail(r["log"], 3)
    r.pop("log")
    if parse and ok:
        r["tuples"] = parse_bitepi(out + f".Alpha.{k}.csv", k)
    return r


def parse_bitepi(path, k):
    al, tup = [], []
    with open(path) as f:
        f.readline()
        for line in f:
            t = line.strip().split(",")
            if len(t) < k + 1:
                continue
            al.append(float(t[0]))
            tup.append(frozenset(t[1:k + 1]))
    # dedupe (multi-thread top lists can overlap only if a tuple is reported twice; keep max)
    best = {}
    for a, s in zip(al, tup):
        if s not in best or a > best[s]:
            best[s] = a
    keys = sorted(best, key=lambda s: -best[s])
    return dict(sets=keys, alpha=np.array([best[s] for s in keys]))


# --------------------------------------------------------------------------- HGSSE

def gametes_dataset(G, min_maf=GAMETES_MIN_MAF):
    with quiet():
        return hgsse.Dataset.from_numpy(np.asarray(G, dtype=np.int64), alphabet=["0", "1", "2"],
                                        reduction="onehot", min_maf=min_maf, compact=False)


def binary_dataset(X, min_maf=YEAST_MIN_MAF):
    with quiet():
        return hgsse.Dataset.from_numpy(np.asarray(X, dtype=np.uint8), min_maf=min_maf,
                                        compact=False)


def topo_all(k, L):
    return hgsse.Topology.window(k, L - 1, max_rows=10**9)


def hscan(ds, k, y=None, *, device="cpu", threads=6, top_k=100, min_score=None,
          annotate=True, topo=None):
    kw = dict(top_k=int(top_k), device=device, n_threads=threads, annotate=annotate)
    if min_score is not None:
        kw["min_score"] = float(min_score)
    if y is not None:
        kw["contrast"] = np.asarray(y)
    with quiet():
        return hgsse.scan(ds, topo if topo is not None else topo_all(k, ds.L), **kw)


def collapse_tuples(loci, score):
    """Hits sorted by (score desc, rank asc) -> distinct locus tuples with their best score."""
    loci = np.sort(np.asarray(loci), axis=1)
    if len(loci) == 0:
        return loci, np.asarray(score)
    _, first = np.unique(loci, axis=0, return_index=True)
    first = np.sort(first)
    return loci[first], np.asarray(score)[first]


def hgsse_tuple_eval(ds_full_builder, G, y, tup, n_eval_full, k):
    """Best channel score and exact-Bonferroni p of one SNP tuple (contrast)."""
    ds = ds_full_builder(G[:, list(tup)])
    r = hscan(ds, k, y, top_k=ds.c ** k, annotate=True, threads=1)
    h = r.hits
    if len(h) == 0:
        return dict(best_score=0.0, min_log10_p_exact=0.0, log10_p_exact_bonf=0.0,
                    n_channel_tests=int(r.n_evaluated))
    lp = float(np.nanmin(h.log10_p_exact))
    return dict(best_score=float(h.score[0]), min_log10_p_exact=lp,
                log10_p_exact_bonf=float(min(0.0, lp + np.log10(n_eval_full))),
                n_channel_tests=int(r.n_evaluated))


def hgsse_rank_of_score(ds, k, y, score, *, device, threads, cap=5_000_000):
    """Rank of a SNP tuple with best channel score `score` among all SNP tuples."""
    r = hscan(ds, k, y, device=device, threads=threads, top_k=cap, min_score=score,
              annotate=False)
    loci, sc = collapse_tuples(r.hits.loci, r.hits.score)
    better = int(np.sum(sc > score * (1 + 1e-12)))
    ties = int(np.sum(np.abs(sc - score) <= score * 1e-12)) - 1
    return dict(rank=better + 1, ties=max(ties, 0), truncated=bool(r.truncated))


# --------------------------------------------------------------------------- GAMETES

def gametes_analysis(args, st, log):
    out = []
    for name in GAMETES_SETS:
        d = load_gametes(name)
        L = d["G"].shape[1]
        big = L > 100
        orders = [2, 3] if big else [2, 3, 4]
        if args.quick and big:
            orders = [2]
        wd = os.path.join(WORK, "gametes", name)
        os.makedirs(wd, exist_ok=True)
        bfile = os.path.join(wd, "g")
        csv = os.path.join(wd, "g.epi.csv")
        write_bed(bfile, d["G"], d["y"], np.ones(L, int), np.arange(1, L + 1), d["names"])
        write_bitepi_csv(csv, d["G"], d["y"], d["names"])
        rec = dict(dataset=name, n_samples=int(len(d["y"])), n_snps=int(L),
                   n_cases=int(d["y"].sum()),
                   planted=[[d["names"][j] for j in t] for t in d["planted"]],
                   planted_maf=[[round(float(d["maf"][j]), 4) for j in t] for t in d["planted"]],
                   sha256=d["sha256"], orders={})
        ds = gametes_dataset(d["G"])
        rec["hgsse_valid_channels"] = int(ds.n_valid_cols)
        for k in orders:
            log(f"GAMETES {name} k={k}")
            o = dict(k=k)
            # ---------------- HGSSE contrast
            if k <= 3 or not big:
                o["hgsse_contrast"] = gametes_hgsse(ds, d, k, args, big)
            # ---------------- HGSSE column mode (phenotype as a column, order k + 1)
            if (not big and k + 1 <= 5) or (big and k == 2 and not args.quick):
                o["hgsse_column"] = gametes_column(d, k, args, big)
            # ---------------- PLINK (k = 2 only)
            if k == 2 and st["plink"]["available"]:
                o["plink"] = {}
                for test in ("fe", "boost", "logistic"):
                    r = run_plink(bfile, test, args.threads, os.path.join(wd, f"plink_{test}"),
                                  epi1=1.0)
                    o["plink"][test] = summarize_plink_gametes(r, d)
            # ---------------- BitEpi
            if st["bitepi"]["available"] and not (big and k > 3):
                r = run_bitepi(csv, k, args.threads, os.path.join(wd, f"bitepi{k}"),
                               top=0 if not big or k == 2 else 2000)
                o["bitepi"] = summarize_bitepi_gametes(r, d, k)
                n_perm = 5 if args.quick else 20
                if not (big and k > 2):
                    o["bitepi"]["perm_rule"] = bitepi_perm_rule(d, k, wd, n_perm, args,
                                                                o["bitepi"])
            rec["orders"][str(k)] = o
        out.append(rec)
    return out


def gametes_hgsse(ds, d, k, args, big):
    G, y, names = d["G"], d["y"], d["names"]
    dev = "cuda" if (args.gpu and big) else "cpu"
    n_all = topo_all(k, ds.L).count(ds.L, ds.c)
    t0 = time.perf_counter()
    if not big:
        r = hscan(ds, k, y, device=dev, threads=args.threads, top_k=n_all, annotate=False)
        loci, sc = collapse_tuples(r.hits.loci, r.hits.score)
    else:
        r = hscan(ds, k, y, device=dev, threads=args.threads, top_k=1000, annotate=False)
        loci, sc = collapse_tuples(r.hits.loci, r.hits.score)
    n_eval = int(r.n_evaluated)
    # significance: annotated top 200 (exact p)
    ra = hscan(ds, k, y, device=dev, threads=args.threads, top_k=200, annotate=True)
    h = ra.hits
    sig = np.asarray(h.log10_p_exact_bonf) <= LOG_ALPHA
    sig_tuples = {tuple(sorted(int(v) for v in row)) for row in np.asarray(h.loci)[sig]}
    res = dict(device=dev, n_evaluated=n_eval, n_snp_tuples=int(_ncomb(ds.L, k)),
               seconds=round(time.perf_counter() - t0, 3),
               top=[dict(snps=[names[j] for j in loci[i]], g2=round(float(sc[i]), 3))
                    for i in range(min(5, len(sc)))],
               n_sig_channel_tests=int(sig.sum()), n_sig_snp_tuples=len(sig_tuples),
               sig_truncated=bool(ra.truncated and sig.all()))
    planted = []
    for tup in d["planted"]:
        pt = dict(snps=[names[j] for j in tup])
        if len(tup) == k:
            ev = hgsse_tuple_eval(gametes_dataset, G, y, tup, n_eval, k)
            pt.update(ev)
            if not big:
                pt["rank"], pt["ties"] = rank_of(sc, ev["best_score"])
            else:
                rr = hgsse_rank_of_score(ds, k, y, ev["best_score"], device=dev,
                                         threads=args.threads)
                pt["rank"], pt["ties"] = rr["rank"], rr["ties"]
                pt["rank_is_lower_bound"] = rr["truncated"]
            pt["significant"] = bool(ev["log10_p_exact_bonf"] <= LOG_ALPHA)
        else:
            pt.update(_containment(sig_tuples, tup, k))
        planted.append(pt)
    res["planted"] = planted
    res["sig_tuples_with_planted_snp"] = int(sum(
        1 for t in sig_tuples if any(set(t) & set(p) for p in d["planted"])))
    return res


def _containment(sig_tuples, tup, k):
    s = set(tup)
    if len(tup) < k:
        n = sum(1 for t in sig_tuples if s <= set(t))
        return dict(note=f"planted set has {len(tup)} SNPs; scan order {k}",
                    n_sig_supersets=int(n))
    n = sum(1 for t in sig_tuples if set(t) <= s)
    return dict(note=f"planted set has {len(tup)} SNPs; scan order {k}", n_sig_subsets=int(n))


def _ncomb(n, k):
    from math import comb
    return comb(int(n), int(k))


def gametes_column(d, k, args, big):
    G, y, names = d["G"], d["y"], d["names"]
    Gc = np.concatenate([G, y[:, None]], axis=1)
    ds = gametes_dataset(Gc)
    kk = k + 1
    dev = "cuda" if (args.gpu and big) else "cpu"
    ph = ds.L - 1
    n_all = topo_all(kk, ds.L).count(ds.L, ds.c)
    r = hscan(ds, kk, None, device=dev, threads=args.threads,
              top_k=n_all if not big else 1000, annotate=False)
    loci, sc = collapse_tuples(r.hits.loci, r.hits.score)
    n_eval = int(r.n_evaluated)
    res = dict(device=dev, order=kk, n_evaluated=n_eval,
               top=[dict(snps=[names[j] if j < ph else "PHENO" for j in loci[i]],
                         g2=round(float(sc[i]), 3)) for i in range(min(5, len(sc)))])
    planted = []
    for tup in d["planted"]:
        pt = dict(snps=[names[j] for j in tup])
        if len(tup) == k:
            full = tuple(tup) + (ph,)
            dsub = gametes_dataset(Gc[:, list(full)])
            rs = hscan(dsub, kk, None, top_k=3 ** kk, annotate=True, threads=1)
            hs = rs.hits
            best = float(hs.score[0]) if len(hs) else 0.0
            lp = float(np.nanmin(hs.log10_p_exact)) if len(hs) else 0.0
            pt.update(best_score=best,
                      log10_p_exact_bonf=float(min(0.0, lp + np.log10(n_eval))))
            if not big:
                pt["rank"], pt["ties"] = rank_of(sc, best)
            else:
                rr = hgsse_rank_of_score(ds, kk, None, best, device=dev, threads=args.threads)
                pt["rank"], pt["ties"] = rr["rank"], rr["ties"]
                pt["rank_is_lower_bound"] = rr["truncated"]
            pt["significant"] = bool(pt["log10_p_exact_bonf"] <= LOG_ALPHA)
            # identity with the contrast statistic
            ev = hgsse_tuple_eval(gametes_dataset, G, y, tup, 1, k)
            pt["contrast_best_score"] = ev["best_score"]
            pt["abs_diff_vs_contrast"] = abs(ev["best_score"] - best)
        else:
            pt["note"] = f"planted set has {len(tup)} SNPs; scan order {k} (+ phenotype)"
        planted.append(pt)
    res["planted"] = planted
    return res


def summarize_plink_gametes(r, d):
    names = d["names"]
    res = dict(wall=round(r["wall"], 3), n_tests=r["n_tests"], error=r["error"])
    if r.get("pairs") is None:
        return res
    P = r["pairs"]
    keys = [frozenset((a, b)) for a, b in zip(P["snp1"], P["snp2"])]
    val = nlog10p(P["p"]) + 1e-9 * np.nan_to_num(P["stat"])   # p first, stat breaks ties
    nt = r["n_tests"] or len(keys)
    bonf = P["p"] * nt <= ALPHA
    res["n_nan"] = P["n_nan"]
    res["n_bonferroni"] = int(bonf.sum())
    res["lambda_median"] = _lambda_from_p(P["p"])
    order = np.argsort(-val, kind="stable")
    res["top"] = [dict(snps=sorted(keys[i]), p=float(P["p"][i])) for i in order[:3]]
    pl = []
    for tup in d["planted"]:
        pt = dict(snps=[names[j] for j in tup])
        if len(tup) == 2:
            s = frozenset(names[j] for j in tup)
            idx = [i for i, kk in enumerate(keys) if kk == s]
            if idx:
                i = idx[0]
                pt["p"] = float(P["p"][i])
                pt["log10_p_bonf"] = float(min(0.0, np.log10(max(P["p"][i], 1e-320)) + np.log10(nt)))
                pt["rank"], pt["ties"] = rank_of(val, val[i])
                pt["significant"] = bool(bonf[i])
            else:
                pt["rank"] = None
                pt["note"] = "not reported (NaN or absent)"
        else:
            pt["note"] = "2-SNP tool; planted set has 3 SNPs"
            sub = [i for i, kk in enumerate(keys) if kk <= frozenset(names[j] for j in tup)]
            pt["n_bonferroni_subpairs"] = int(sum(bool(bonf[i]) for i in sub))
            pt["best_subpair_rank"] = int(min(rank_of(val, val[i])[0] for i in sub)) if sub else None
        pl.append(pt)
    res["planted"] = pl
    res["bonferroni_pairs_with_planted_snp"] = int(sum(
        1 for i in np.where(bonf)[0] if any(keys[i] & {names[j] for j in t} for t in d["planted"])))
    return res


def _lambda_from_p(p):
    p = np.asarray(p, dtype=float)
    p = p[~np.isnan(p)]
    if len(p) == 0:
        return None
    return round(float(stats.chi2.isf(np.median(p), 1) / stats.chi2.isf(0.5, 1)), 4)


def summarize_bitepi_gametes(r, d, k):
    names = d["names"]
    res = dict(wall=round(r["wall"], 3), threads_used=r["threads_used"], error=r["error"])
    if r.get("tuples") is None:
        return res
    T = r["tuples"]
    res["n_reported"] = len(T["sets"])
    res["top"] = [dict(snps=sorted(T["sets"][i]), alpha=float(T["alpha"][i]))
                  for i in range(min(3, len(T["sets"])))]
    pl = []
    for tup in d["planted"]:
        pt = dict(snps=[names[j] for j in tup])
        s = frozenset(names[j] for j in tup)
        if len(tup) == k:
            if s in T["sets"]:
                i = T["sets"].index(s)
                pt["alpha"] = float(T["alpha"][i])
                pt["rank"], pt["ties"] = rank_of(T["alpha"], T["alpha"][i])
            else:
                pt["rank"] = None
                pt["note"] = f"not in the reported top {len(T['sets'])}"
        elif len(tup) < k:
            sup = [i for i, t in enumerate(T["sets"]) if s <= t]
            pt["best_superset_rank"] = (int(rank_of(T["alpha"], T["alpha"][sup[0]])[0])
                                        if sup else None)
        else:
            sub = [i for i, t in enumerate(T["sets"]) if t <= s]
            pt["best_subset_rank"] = (int(rank_of(T["alpha"], T["alpha"][sub[0]])[0])
                                      if sub else None)
        pl.append(pt)
    res["planted"] = pl
    return res


def bitepi_perm_rule(d, k, wd, n_perm, args, summ):
    """Our addition: max alpha over phenotype permutations (fixed seed); a tuple passes at
    family-wise level ~1/(n_perm+1) when its alpha exceeds every permutation maximum."""
    rng = np.random.default_rng(args.seed + 1000 * k)
    pd_ = os.path.join(wd, "perm")
    os.makedirs(pd_, exist_ok=True)
    maxes = []
    for i in range(n_perm):
        yp = rng.permutation(d["y"])
        csv = os.path.join(pd_, f"p{i}.csv")
        write_bitepi_csv(csv, d["G"], yp, d["names"])
        r = run_bitepi(csv, k, args.threads, os.path.join(pd_, f"p{i}_{k}"), top=1)
        if r.get("tuples") is None or len(r["tuples"]["alpha"]) == 0:
            return dict(error=r.get("error"))
        maxes.append(float(r["tuples"]["alpha"].max()))
        for ext in (".csv",):
            os.remove(csv)
    thr = max(maxes)
    out = dict(n_perm=n_perm, seed=args.seed + 1000 * k, max_alpha_threshold=thr,
               fwer_level=round(1 / (n_perm + 1), 4))
    for pt in summ.get("planted", []):
        if "alpha" in pt:
            pt["passes_perm_max_rule"] = bool(pt["alpha"] > thr)
    return out


# --------------------------------------------------------------------------- yeast

def yeast_inputs(Y, idx, keep, y, wd, tag, write_csv=True):
    os.makedirs(wd, exist_ok=True)
    X = Y["X"][keep][:, idx]
    names = [f"m{j}" for j in idx]
    bfile = os.path.join(wd, tag)
    write_bed(bfile, 2 * X, y, Y["chrom"][idx], Y["pos"][idx], names)
    csv = None
    if write_csv:
        csv = os.path.join(wd, tag + ".epi.csv")
        write_bitepi_csv(csv, 2 * X, y, names)
    return X, names, bfile, csv


def clump_pairs(a, b, chrom, pos, window):
    """a, b: marker indices (int arrays) in descending strength. Returns index-pair mask and
    the clump id of every pair."""
    n = len(a)
    is_index = np.zeros(n, bool)
    clump = np.full(n, -1, np.int64)
    IAc = np.empty(n, np.int64)
    IAp = np.empty(n, np.int64)
    IBc = np.empty(n, np.int64)
    IBp = np.empty(n, np.int64)
    m = 0
    for i in range(n):
        ca, pa, cb, pb = chrom[a[i]], pos[a[i]], chrom[b[i]], pos[b[i]]
        if m:
            m1 = ((IAc[:m] == ca) & (IBc[:m] == cb) & (np.abs(IAp[:m] - pa) <= window)
                  & (np.abs(IBp[:m] - pb) <= window))
            m2 = ((IAc[:m] == cb) & (IBc[:m] == ca) & (np.abs(IAp[:m] - pb) <= window)
                  & (np.abs(IBp[:m] - pa) <= window))
            hit = np.flatnonzero(m1 | m2)
            if len(hit):
                clump[i] = int(hit[0])
                continue
        is_index[i] = True
        clump[i] = m
        IAc[m], IAp[m], IBc[m], IBp[m] = ca, pa, cb, pb
        m += 1
    return is_index, clump


def match_published(a, b, chrom, pos, pubs, window):
    """For each published pair, positions (in the sorted list) of matching output pairs."""
    out = []
    ca, pa, cb, pb = chrom[a], pos[a], chrom[b], pos[b]
    for q in pubs:
        m1 = (ca == q["chr1"]) & (np.abs(pa - q["pos1"]) <= window) & \
             (cb == q["chr2"]) & (np.abs(pb - q["pos2"]) <= window)
        m2 = (ca == q["chr2"]) & (np.abs(pa - q["pos2"]) <= window) & \
             (cb == q["chr1"]) & (np.abs(pb - q["pos1"]) <= window)
        out.append(np.where(m1 | m2)[0])
    return out


def evaluate_list(a, b, sig, Y, pubs, list_len_note):
    """a, b sorted by tool strength; sig bool (or None). Ranks after clumping."""
    chrom, pos = Y["chrom"], Y["pos"]
    a = np.asarray(a, np.int64)
    b = np.asarray(b, np.int64)
    is_index, clump = clump_pairs(a, b, chrom, pos, CLUMP_BP)
    idx_pos = np.cumsum(is_index)               # clumped rank of index pairs (1-based)
    matches = match_published(a, b, chrom, pos, pubs, MATCH_BP)
    per = []
    for q, mm in zip(pubs, matches):
        e = dict(q1=int(q["q1"]), q2=int(q["q2"]), lod=q["lod"],
                 cross_chr=bool(q["chr1"] != q["chr2"]))
        if len(mm):
            e["raw_rank"] = int(mm[0] + 1)
            mi = [i for i in mm if is_index[i]]
            e["clumped_rank"] = int(idx_pos[mi[0]]) if mi else int(idx_pos[mm[0]])
            e["significant"] = bool(sig[mm].any()) if sig is not None else None
        else:
            e["raw_rank"] = None
            e["clumped_rank"] = None
            e["significant"] = False if sig is not None else None
        per.append(e)
    res = dict(list_length=int(len(a)), n_index=int(is_index.sum()), list_note=list_len_note,
               published=per)
    if sig is not None:
        sig = np.asarray(sig, bool)
        any_match = np.zeros(len(a), bool)
        for mm in matches:
            any_match[mm] = True
        si = sig & is_index
        res["n_sig_pairs"] = int(sig.sum())
        res["n_sig_clumps"] = int(si.sum())
        # significant clumps with no published pair nearby
        un = si & ~any_match
        res["n_sig_clumps_unpublished"] = int(un.sum())
        res["n_sig_clumps_unpublished_cross_chr"] = int(np.sum(un & (chrom[a] != chrom[b])))
    return res


def yeast_detection(args, st, Y, log):
    step = YEAST_DETECT_STEP
    idx = np.arange(0, YEAST_SHAPE[1], step)
    traits = sorted(Y["published"])
    if args.quick:
        traits = ["CopperSulfate", "ManganeseSulfate"]
        idx = thin(YEAST_SHAPE[1], 2000)
    out = dict(markers=int(len(idx)), marker_rule=(f"every {step}th marker" if not args.quick
                                                    else "2,000 evenly spaced markers"),
               binarisation="high = trait value above the median of non-missing segregants; "
                            "missing values dropped",
               match_bp=MATCH_BP, clump_bp=CLUMP_BP, traits={})
    for tr in traits:
        log(f"yeast detection {tr}")
        t = Y["traits"][tr]
        keep, y, med = binarise(t)
        pubs = Y["published"][tr]
        wd = os.path.join(WORK, "yeast", tr)
        X, names, bfile, csv = yeast_inputs(Y, idx, keep, y, wd, "d")
        rec = dict(n_samples=int(keep.sum()), n_high=int(y.sum()), median=med,
                   n_published=len(pubs), n_published_cross_chr=int(sum(q["chr1"] != q["chr2"]
                                                                       for q in pubs)))
        # published markers may be off the thinned grid: matching is by position windows
        # ---------- HGSSE contrast, k = 2
        ds = binary_dataset(X)
        dev = "cuda" if args.gpu else "cpu"
        r = hscan(ds, 2, y, device=dev, threads=args.threads, top_k=HGSSE_YEAST_TOPK,
                  annotate=True)
        h = r.hits
        loc = np.asarray(h.loci)
        a, b = idx[loc[:, 0]], idx[loc[:, 1]]
        sig = np.asarray(h.log10_p_exact_bonf) <= LOG_ALPHA
        e = evaluate_list(a, b, sig, Y, pubs, f"top {HGSSE_YEAST_TOPK} by g2_contrast")
        e.update(n_tests=int(r.n_evaluated), device=r.device, truncated=bool(r.truncated),
                 last_listed_significant=bool(sig[-1]) if len(sig) else False)
        rec["hgsse"] = e
        # ---------- PLINK
        if st["plink"]["available"]:
            rec["plink"] = {}
            tests = ("fe", "boost") if args.quick else ("fe", "boost", "logistic")
            for test in tests:
                rp = run_plink(bfile, test, args.threads, os.path.join(wd, f"plink_{test}"))
                if rp.get("pairs") is None:
                    rec["plink"][test] = dict(error=rp["error"])
                    continue
                P = rp["pairs"]
                nm = {n: j for n, j in zip(names, idx)}
                pa = np.array([nm[s] for s in P["snp1"]], np.int64)
                pb = np.array([nm[s] for s in P["snp2"]], np.int64)
                val = nlog10p(P["p"]) + 1e-9 * np.nan_to_num(P["stat"])
                o = np.argsort(-val, kind="stable")
                sigp = (P["p"] * rp["n_tests"] <= ALPHA)[o]
                n_rep = len(o)
                o, sigp = o[:PLINK_YEAST_CAP], sigp[:PLINK_YEAST_CAP]
                e = evaluate_list(pa[o], pb[o], sigp, Y, pubs,
                                  f"pairs with p below the default --epi1, strongest "
                                  f"{PLINK_YEAST_CAP} kept")
                e.update(n_tests=rp["n_tests"], wall=round(rp["wall"], 2), n_reported=n_rep,
                         n_bonferroni_all_reported=int((P["p"] * rp["n_tests"] <= ALPHA).sum()))
                rec["plink"][test] = e
        # ---------- BitEpi (alpha 2)
        if st["bitepi"]["available"]:
            rb = run_bitepi(csv, 2, args.threads, os.path.join(wd, "bitepi2"),
                            top=BITEPI_YEAST_TOP)
            if rb.get("tuples") is None:
                rec["bitepi"] = dict(error=rb["error"])
            else:
                T = rb["tuples"]
                nm = {n: j for n, j in zip(names, idx)}
                pairs = [sorted(s, key=lambda z: nm[z]) for s in T["sets"]]
                pa = np.array([nm[p[0]] for p in pairs], np.int64)
                pb = np.array([nm[p[1]] for p in pairs], np.int64)
                e = evaluate_list(pa, pb, None, Y, pubs,
                                  f"top {BITEPI_YEAST_TOP} per thread by alpha")
                e.update(wall=round(rb["wall"], 2), threads_used=rb["threads_used"])
                rec["bitepi"] = e
        for f in (bfile + ".bed", csv):
            if f and os.path.exists(f):
                os.remove(f)
        out["traits"][tr] = rec
    out["summary"] = yeast_summary(out)
    return out


def yeast_summary(out):
    tools = {}

    def add(name, e):
        s = tools.setdefault(name, dict(n_published=0, n_matched_in_list=0, n_significant=0,
                                        top10_clumped=0, clumped_ranks=[], n_sig_clumps=0,
                                        n_sig_clumps_unpublished=0,
                                        n_sig_clumps_unpublished_cross_chr=0))
        for q in e.get("published", []):
            s["n_published"] += 1
            if q["clumped_rank"] is not None:
                s["n_matched_in_list"] += 1
                s["clumped_ranks"].append(q["clumped_rank"])
                if q["clumped_rank"] <= 10:
                    s["top10_clumped"] += 1
            if q.get("significant"):
                s["n_significant"] += 1
        for kk in ("n_sig_clumps", "n_sig_clumps_unpublished",
                   "n_sig_clumps_unpublished_cross_chr"):
            if e.get(kk) is not None:
                s[kk] += e[kk]
            else:
                s[kk] = None

    for tr, rec in out["traits"].items():
        if "hgsse" in rec:
            add("HGSSE contrast", rec["hgsse"])
        for test, e in rec.get("plink", {}).items():
            if "published" in e:
                add(f"PLINK {test}", e)
        if "published" in rec.get("bitepi", {}):
            add("BitEpi alpha2", rec["bitepi"])
    for s in tools.values():
        r = s.pop("clumped_ranks")
        s["median_clumped_rank_when_listed"] = float(np.median(r)) if r else None
    return tools


def yeast_calibration(args, st, Y, log):
    """Shared null: permuted binarised phenotype, 1,000 evenly spaced markers, all pairs."""
    n_perm = 1 if args.quick else 5
    idx = thin(YEAST_SHAPE[1], 1000)
    keep, y0, _ = binarise(Y["traits"]["CopperSulfate"])
    rng = np.random.default_rng(args.seed + 7)
    chrom = Y["chrom"][idx]
    rows = {}
    for i in range(n_perm):
        log(f"yeast null permutation {i}")
        y = rng.permutation(y0)
        wd = os.path.join(WORK, "yeast_null", f"perm{i}")
        X, names, bfile, _ = yeast_inputs(Y, idx, keep, y, wd, "n", write_csv=False)
        ds = binary_dataset(X)
        n_all = topo_all(2, ds.L).count(ds.L, 1)
        r = hscan(ds, 2, y, device="cpu", threads=args.threads, top_k=n_all, annotate=False)
        loc = np.asarray(r.hits.loci)
        p = stats.chi2.sf(np.asarray(r.hits.score), 1)
        cross = chrom[loc[:, 0]] != chrom[loc[:, 1]]
        n_eval = int(r.n_evaluated)
        # exact p for the strongest pairs (Bonferroni count over all tests)
        ra = hscan(ds, 2, y, device="cpu", threads=args.threads, top_k=20, annotate=True)
        n_exact_bonf = int(np.sum(np.asarray(ra.hits.log10_p_exact_bonf) <= LOG_ALPHA))
        _acc(rows, "HGSSE contrast (chi2_1)", p, cross, n_eval, n_untestable=n_eval - len(p))
        rows["HGSSE contrast (chi2_1)"].setdefault("n_exact_bonferroni", 0)
        rows["HGSSE contrast (chi2_1)"]["n_exact_bonferroni"] += n_exact_bonf
        if st["plink"]["available"]:
            for test in ("fe", "boost", "logistic"):
                rp = run_plink(bfile, test, args.threads, os.path.join(wd, f"plink_{test}"),
                               epi1=1.0)
                if rp.get("pairs") is None:
                    continue
                P = rp["pairs"]
                nm = {n: j for j, n in enumerate(names)}
                ia = np.array([nm[s] for s in P["snp1"]])
                ib = np.array([nm[s] for s in P["snp2"]])
                _acc(rows, f"PLINK {test}", P["p"], chrom[ia] != chrom[ib], rp["n_tests"],
                     n_untestable=P["n_nan"])
                os.remove(os.path.join(wd, f"plink_{test}.epi.cc"))
        os.remove(bfile + ".bed")
    for r in rows.values():
        for part in ("cross_chr", "within_chr"):
            pp = np.concatenate(r[part].pop("p")) if r[part]["p"] else np.array([])
            r[part]["n_pairs"] = int(len(pp))
            r[part]["lambda_median"] = _lambda_from_p(pp)
            r[part]["frac_p_lt_1e-3"] = float(np.mean(pp < 1e-3)) if len(pp) else None
            r[part]["frac_p_lt_1e-5"] = float(np.mean(pp < 1e-5)) if len(pp) else None
            r[part]["min_log10_p"] = float(np.log10(max(pp.min(), 1e-320))) if len(pp) else None
    return dict(n_perm=n_perm, markers=int(len(idx)), trait_permuted="CopperSulfate (binarised)",
                seed=args.seed + 7, rows=rows,
                note="HGSSE rows use the asymptotic chi2_1 p of g2_contrast for every pair; "
                     "n_exact_bonferroni counts exact-Bonferroni hits among the top 20. "
                     "Expected under the null: frac(p<1e-3)=1e-3, lambda=1, ~0.05 Bonferroni "
                     "hits per permutation.")


def _acc(rows, name, p, cross, n_tests, n_untestable=0):
    r = rows.setdefault(name, dict(cross_chr=dict(p=[]), within_chr=dict(p=[]),
                                   n_bonferroni=0, n_untestable=0))
    p = np.asarray(p, float)
    cross = np.asarray(cross, bool)
    r["cross_chr"]["p"].append(p[cross])
    r["within_chr"]["p"].append(p[~cross])
    r["n_bonferroni"] += int(np.sum(p * n_tests <= ALPHA))
    r["n_untestable"] += int(n_untestable)


# --------------------------------------------------------------------------- speed

def speed_suite(args, st, Y, G1000, log):
    keep, y, _ = binarise(Y["traits"]["CopperSulfate"])
    reps = 1 if args.quick else args.repeats
    if args.quick:
        plan = [("yeast", 2, [2000]), ("yeast", 3, [500])]
    else:
        plan = [("yeast", 2, [5000, 10000, 28220]), ("yeast", 3, [1000, 2000, 5000]),
                ("yeast", 4, [200, 300, 400]), ("gametes1000", 2, [1000]),
                ("gametes1000", 3, [1000])]
    rows = []
    # GPU warm-up (CUDA context) outside every timing
    if args.gpu:
        with quiet():
            hscan(binary_dataset(Y["X"][keep][:, :200]), 2, y, device="cuda", top_k=10)
    for data, k, sizes in plan:
        for n in sizes:
            if data == "yeast":
                idx = np.arange(YEAST_SHAPE[1]) if n == YEAST_SHAPE[1] else thin(YEAST_SHAPE[1], n)
                wd = os.path.join(WORK, "speed", f"yeast_{n}")
                X, names, bfile, csv = yeast_inputs(Y, idx, keep, y, wd, "s")
                yy = y
                build = lambda X=X: binary_dataset(X)
                c = 1
            else:
                wd = os.path.join(WORK, "speed", "gametes1000")
                os.makedirs(wd, exist_ok=True)
                X, yy = G1000["G"], G1000["y"]
                bfile, csv = os.path.join(wd, "s"), os.path.join(wd, "s.epi.csv")
                write_bed(bfile, X, yy, np.ones(X.shape[1], int), np.arange(1, X.shape[1] + 1),
                          G1000["names"])
                write_bitepi_csv(csv, X, yy, G1000["names"])
                build = lambda X=X: gametes_dataset(X)
                c = 3
            n_tuples = _ncomb(n, k)
            n_tests = n_tuples * c ** k
            log(f"speed {data} k={k} n={n}")
            cfg = dict(data=data, k=k, n_markers=int(n), n_snp_tuples=int(n_tuples),
                       n_samples=int(len(yy)), runs=[])
            # ---- HGSSE (single-thread CPU only up to 1e9 channel tests: time)
            hconf = [("cuda", args.threads)] if args.gpu else []
            hconf.append(("cpu", args.threads))
            if n_tests <= 1e9:
                hconf.append(("cpu", 1))
            else:
                cfg["runs"].append(dict(tool="HGSSE contrast (cpu)", threads=1,
                                        skipped="1 thread not run above 1e9 tests (time)"))
            for dev, th in hconf:
                cfg["runs"].append(time_hgsse(build, k, yy, dev, th, reps, n_tuples))
            # ---- PLINK (pairs only)
            if k == 2 and st["plink"]["available"]:
                for test in ("fe", "boost", "logistic"):
                    if test == "logistic" and n > 10000:
                        cfg["runs"].append(dict(tool="PLINK logistic", threads=args.threads,
                                                skipped="not run above 10,000 markers (time)"))
                        continue
                    for th in (args.threads, 1):
                        if test == "logistic" and th == 1 and n > 5000:
                            cfg["runs"].append(dict(tool="PLINK logistic", threads=1,
                                                    skipped="1 thread not run above 5,000 "
                                                            "markers (time)"))
                            continue
                        cfg["runs"].append(time_cmd(
                            f"PLINK {test}", plink_cmd(bfile, test, th,
                                                       os.path.join(wd, f"t_{test}_{th}")),
                            wd, th, reps, n_tuples))
            # ---- BitEpi. Its alpha-2 search refuses more than one thread below ~54,000 SNPs
            # (MIN_COMB_IN_JOB on the 1-SNP pass), so the 6-thread request runs on 1 thread
            # and no separate 1-thread run is made at k = 2.
            if st["bitepi"]["available"]:
                for th in (args.threads, 1):
                    if th == 1 and k == 2:
                        continue
                    if th == 1 and n_tuples > 2e8:
                        cfg["runs"].append(dict(tool=f"BitEpi alpha{k}", threads=1,
                                                skipped="1 thread not run above 2e8 SNP "
                                                        "tuples (time)"))
                        continue
                    cfg["runs"].append(time_bitepi(csv, k, th, wd, reps, n_tuples))
            rows.append(cfg)
            for f in (bfile + ".bed", csv):
                if f and os.path.exists(f) and data == "yeast":
                    os.remove(f)
    return dict(repeats=reps, rows=rows)


def time_hgsse(build, k, y, dev, th, reps, n_tuples):
    walls, eng, n_eval = [], [], None
    ls = load_state()
    for _ in range(reps):
        t0 = time.perf_counter()
        ds = build()
        r = hscan(ds, k, y, device=dev, threads=th, top_k=100, annotate=True)
        walls.append(time.perf_counter() - t0)
        eng.append(r.seconds)
        n_eval = int(r.n_evaluated)
        if walls[-1] > LONG_RUN:
            break
    reps = len(walls)
    w = float(np.median(walls))
    return dict(tool=f"HGSSE contrast ({dev})", device=dev, threads=th, repeats=reps,
                wall_median=round(w, 3), walls=[round(v, 3) for v in walls],
                engine_median=round(float(np.median(eng)), 3), n_tests=n_eval,
                snp_tuples_per_s=float(n_tuples / w), tests_per_s=float(n_eval / w),
                state_before=ls)


def time_cmd(tool, cmd, wd, th, reps, n_tuples):
    walls = []
    ls = load_state()
    err = None
    for _ in range(reps):
        r = run_timed(cmd, wd, os.path.join(wd, "timing.runlog"))
        if r["returncode"] != 0:
            err = _tail(r["log"], 3) if not r["timed_out"] else "timeout"
            break
        walls.append(r["wall"])
        if r["wall"] > LONG_RUN:
            break
    reps = len(walls)
    if err:
        return dict(tool=tool, threads=th, error=err, state_before=ls)
    w = float(np.median(walls))
    return dict(tool=tool, threads=th, repeats=reps, wall_median=round(w, 3),
                walls=[round(v, 3) for v in walls], snp_tuples_per_s=float(n_tuples / w),
                state_before=ls)


def time_bitepi(csv, k, th, wd, reps, n_tuples):
    walls = []
    ls = load_state()
    used = None
    for _ in range(reps):
        r = run_bitepi(csv, k, th, os.path.join(wd, f"t_bitepi{k}_{th}"), top=100, parse=False)
        if r["error"]:
            return dict(tool=f"BitEpi alpha{k}", threads=th, error=r["error"], state_before=ls)
        used = r["threads_used"]
        walls.append(r["wall"])
        if r["wall"] > LONG_RUN:
            break
    reps = len(walls)
    w = float(np.median(walls))
    return dict(tool=f"BitEpi alpha{k}", threads=th, threads_used=used, repeats=reps,
                wall_median=round(w, 3), walls=[round(v, 3) for v in walls],
                snp_tuples_per_s=float(n_tuples / w), state_before=ls,
                note=("wall of the last attempt only (earlier attempts refused the thread "
                      "count)") if used != th else None)


# --------------------------------------------------------------------------- main

def jclean(o):
    if isinstance(o, dict):
        return {str(k): jclean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jclean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jclean(o.tolist())
    if isinstance(o, frozenset):
        return sorted(o)
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--build-tools", action="store_true")
    ap.add_argument("--parts", default="gametes,yeast,null,speed")
    args = ap.parse_args()
    args.threads = min(args.threads, 6)
    if args.build_tools:
        rec = build_tools(args.threads)
        for t, r in rec["tools"].items():
            print(t, "rc", r["build"]["returncode"], r["build"]["tail"][-2:])
        return
    from hgsse import scan_cuda
    args.gpu = (not args.no_gpu) and hgsse.has_cuda() and scan_cuda.cuda_usable()
    stem = "head_to_head" + (".quick" if args.quick else "")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    t_start = time.perf_counter()

    def log(msg):
        print(f"[{time.perf_counter() - t_start:7.1f}s] {msg}", flush=True)

    st = tool_status()
    parts = set(args.parts.split(","))
    out = dict(script="validation/head_to_head.py", quick=args.quick, seed=args.seed,
               threads=args.threads, gpu=args.gpu, git_commit=_git_commit(),
               environment=environment(), tools=st, what_each_tests=WHAT_EACH_TESTS,
               settings=dict(gametes_min_maf=GAMETES_MIN_MAF, yeast_min_maf=YEAST_MIN_MAF,
                             alpha=ALPHA, match_bp=MATCH_BP, clump_bp=CLUMP_BP,
                             yeast_detect_step=YEAST_DETECT_STEP,
                             hgsse_yeast_top_k=HGSSE_YEAST_TOPK,
                             bitepi_yeast_top_per_thread=BITEPI_YEAST_TOP),
               state_start=load_state())
    if "gametes" in parts:
        out["gametes"] = gametes_analysis(args, st, log)
    Y = None
    if parts & {"yeast", "null", "speed"}:
        Y = load_yeast()
        out["yeast_published_sha256"] = Y["published_sha256"]
    if "yeast" in parts:
        out["yeast"] = yeast_detection(args, st, Y, log)
    if "null" in parts:
        out["yeast_null"] = yeast_calibration(args, st, Y, log)
    if "speed" in parts:
        G1000 = load_gametes(GAMETES_SETS[-1])
        out["speed"] = speed_suite(args, st, Y, G1000, log)
    out["state_end"] = load_state()
    out["total_seconds"] = round(time.perf_counter() - t_start, 1)
    jpath = os.path.join(RESULTS_DIR, stem + ".json")
    with open(jpath, "w") as f:
        json.dump(jclean(out), f, indent=1)
    with open(os.path.join(RESULTS_DIR, stem + ".md"), "w") as f:
        f.write(render_md(jclean(out)))
    log(f"wrote {os.path.relpath(jpath, REPO)}")


# --------------------------------------------------------------------------- markdown

def _f(v, nd=3):
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.2e}"
        return f"{v:.{nd}g}" if abs(v) < 1 else f"{v:.{nd}f}".rstrip("0").rstrip(".")
    return str(v)


def _rk(pt):
    if pt is None:
        return "–"
    if pt.get("rank") is None:
        if "best_superset_rank" in pt:
            return f"(superset {_f(pt['best_superset_rank'])})"
        if "best_subset_rank" in pt:
            return f"(subset {_f(pt['best_subset_rank'])})"
        if "best_subpair_rank" in pt:
            return f"(best sub-pair {_f(pt['best_subpair_rank'])})"
        if "n_sig_supersets" in pt:
            return f"({pt['n_sig_supersets']} sig. supersets)"
        if "n_sig_subsets" in pt:
            return f"({pt['n_sig_subsets']} sig. subsets)"
        if "note" in pt and "not" not in pt["note"]:
            return "–"
        return "not listed"
    s = str(pt["rank"])
    if pt.get("rank_is_lower_bound"):
        s = ">=" + s
    if pt.get("ties"):
        s += f" (+{pt['ties']} tied)"
    return s


def render_md(o):
    L = []
    q = " (quick)" if o["quick"] else ""
    L.append(f"# M14 head-to-head with exhaustive epistasis tools{q}\n")
    L.append(f"Generated by `validation/head_to_head.py`{' --quick' if o['quick'] else ''} at "
             f"commit {o['git_commit']}; {o['threads']} CPU threads; GPU "
             f"{'used' if o['gpu'] else 'not used'}; total {o['total_seconds']} s. "
             "Every number below is in the JSON next to this file.\n")
    L.append("## Tools\n")
    L.append("| tool | status | archive commit |")
    L.append("|---|---|---|")
    for t, s in o["tools"].items():
        stt = s.get("version") if s.get("available") else s.get("status", "binary absent")
        if s.get("available") and s.get("build_flags"):
            stt = f"{stt}; built: `{s['build_flags']}`"
        L.append(f"| {t} | {stt} | `{(s.get('archive_commit') or '')[:12]}` |")
    L.append("")
    L.append("## What each tool tests\n")
    L.append("| tool | statistic | df | multiple testing | encoding | orders |")
    L.append("|---|---|---|---|---|---|")
    for w in o["what_each_tests"]:
        L.append(f"| {w['tool']} | {w['statistic']} | {w['df']} | {w['multiple_testing']} | "
                 f"{w['encoding']} | {w['orders']} |")
    L.append("")
    if "gametes" in o:
        L.append("## GAMETES: rank of the planted set (significant under the tool's rule?)\n")
        L.append("Rank = 1 + SNP tuples scored strictly better. HGSSE: exact-Bonferroni over "
                 "all channel tests; PLINK: Bonferroni over its valid tests (applied by us); "
                 "BitEpi: no rule of its own, `perm` = our phenotype-permutation max-alpha rule. "
                 "Parentheses: planted set of a different size than the scan order.\n")
        L.append("| dataset | k | planted | HGSSE contrast | HGSSE column | PLINK fe | PLINK boost | "
                 "PLINK logistic | BitEpi alpha |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for rec in o["gametes"]:
            short = rec["dataset"].replace("GAMETES_", "")
            for k, ok in rec["orders"].items():
                for i, pl in enumerate(rec["planted"]):
                    def cell(x, key=None):
                        if x is None:
                            return "–"
                        pts = x.get("planted")
                        if not pts:
                            return "err" if x.get("error") else "–"
                        pt = pts[i]
                        s = _rk(pt)
                        if pt.get("significant") is not None and pt.get("rank") is not None:
                            s += " sig" if pt["significant"] else " ns"
                        if pt.get("passes_perm_max_rule") is not None:
                            s += " perm✓" if pt["passes_perm_max_rule"] else " perm✗"
                        return s
                    pk = ok.get("plink", {})
                    L.append(f"| {short} | {k} | {'×'.join(pl)} | {cell(ok.get('hgsse_contrast'))} | "
                             f"{cell(ok.get('hgsse_column'))} | {cell(pk.get('fe'))} | "
                             f"{cell(pk.get('boost'))} | {cell(pk.get('logistic'))} | "
                             f"{cell(ok.get('bitepi'))} |")
        L.append("")
        L.append("Bonferroni-adjusted log10 p of the planted set (HGSSE: exact p x all channel "
                 "tests; PLINK: p x valid tests; 0 = capped at 1). Number of tests in brackets.\n")
        L.append("| dataset | k | planted | HGSSE contrast | HGSSE column | PLINK fe | PLINK boost | "
                 "PLINK logistic |")
        L.append("|---|---|---|---|---|---|---|---|")
        for rec in o["gametes"]:
            short = rec["dataset"].replace("GAMETES_", "")
            for k, ok in rec["orders"].items():
                for i, pl in enumerate(rec["planted"]):
                    if len(pl) != int(k):
                        continue
                    def pb(x, ntest_key):
                        if not x or not x.get("planted"):
                            return "–"
                        v = x["planted"][i].get("log10_p_exact_bonf",
                                                x["planted"][i].get("log10_p_bonf"))
                        return f"{_f(v)} [{_f(float(x.get(ntest_key) or 0))}]"
                    pk = ok.get("plink", {})
                    L.append(f"| {short} | {k} | {'×'.join(pl)} | "
                             f"{pb(ok.get('hgsse_contrast'), 'n_evaluated')} | "
                             f"{pb(ok.get('hgsse_column'), 'n_evaluated')} | "
                             f"{pb(pk.get('fe'), 'n_tests')} | {pb(pk.get('boost'), 'n_tests')} | "
                             f"{pb(pk.get('logistic'), 'n_tests')} |")
        L.append("")
        L.append("Significant tuples per scan (false positives where nothing is planted at "
                 "that order):\n")
        L.append("| dataset | k | HGSSE sig. SNP tuples (with a planted SNP) | PLINK fe / boost / "
                 "logistic Bonferroni pairs | PLINK λ (fe / boost / logistic) |")
        L.append("|---|---|---|---|---|")
        for rec in o["gametes"]:
            short = rec["dataset"].replace("GAMETES_", "")
            for k, ok in rec["orders"].items():
                hc = ok.get("hgsse_contrast") or {}
                pk = ok.get("plink", {})
                pls = " / ".join(_f(pk.get(t, {}).get("n_bonferroni")) for t in
                                 ("fe", "boost", "logistic")) if pk else "–"
                lam = " / ".join(_f(pk.get(t, {}).get("lambda_median")) for t in
                                 ("fe", "boost", "logistic")) if pk else "–"
                L.append(f"| {short} | {k} | {_f(hc.get('n_sig_snp_tuples'))} "
                         f"({_f(hc.get('sig_tuples_with_planted_snp'))}) | {pls} | {lam} |")
        L.append("")
    if "yeast" in o:
        y = o["yeast"]
        L.append("## Yeast BY×RM: published Bloom 2015 QTL–QTL pairs\n")
        L.append(f"{y['markers']} markers ({y['marker_rule']}); {y['binarisation']}. A published "
                 f"pair is matched when both ends lie within {y['match_bp'] // 1000} kb; ranks "
                 f"are after clumping at {y['clump_bp'] // 1000} kb. Published pairs come from "
                 "4,390 segregants and a continuous model; here 2,110 segregants and a binary "
                 "trait.\n")
        L.append("| tool | published pairs | listed | in top 10 clumps | significant | median "
                 "clumped rank (listed) | sig. clumps | sig. clumps not published (cross-chr) |")
        L.append("|---|---|---|---|---|---|---|---|")
        for t, s in y["summary"].items():
            L.append(f"| {t} | {s['n_published']} | {s['n_matched_in_list']} | "
                     f"{s['top10_clumped']} | {_f(s['n_significant']) if 'BitEpi' not in t else 'n/a'} | "
                     f"{_f(s['median_clumped_rank_when_listed'])} | {_f(s['n_sig_clumps'])} | "
                     f"{_f(s['n_sig_clumps_unpublished'])} "
                     f"({_f(s['n_sig_clumps_unpublished_cross_chr'])}) |")
        L.append("")
    if "yeast_null" in o:
        n = o["yeast_null"]
        L.append("## Shared null: permuted phenotype, yeast\n")
        L.append(f"{n['n_perm']} permutation(s) of {n['trait_permuted']}, {n['markers']} evenly "
                 f"spaced markers, every pair. {n['note']}\n")
        L.append("| test | λ cross-chr | λ within-chr | frac p<1e-3 cross | frac p<1e-3 within | "
                 "Bonferroni hits (all perms) | untestable |")
        L.append("|---|---|---|---|---|---|---|")
        for t, r in n["rows"].items():
            extra = (f" (exact: {r['n_exact_bonferroni']})" if "n_exact_bonferroni" in r else "")
            L.append(f"| {t} | {_f(r['cross_chr']['lambda_median'])} | "
                     f"{_f(r['within_chr']['lambda_median'])} | "
                     f"{_f(r['cross_chr']['frac_p_lt_1e-3'])} | "
                     f"{_f(r['within_chr']['frac_p_lt_1e-3'])} | {r['n_bonferroni']}{extra} | "
                     f"{r['n_untestable']} |")
        L.append("")
    if "speed" in o:
        sp = o["speed"]
        L.append(f"## Speed (median of {sp['repeats']} run(s); wall seconds)\n")
        L.append("HGSSE: in-process Dataset + scan + annotation of the top 100 from arrays in "
                 "memory; tools: whole process including input parsing. SNP tuples/s counts "
                 "biological SNP tuples (HGSSE on GAMETES runs 3^k channel tests per tuple). "
                 "Load = 1-min load average before the configuration; GPU util = nvidia-smi "
                 "before.\n")
        L.append("| data | k | markers | SNP tuples | tool | threads | wall (s) | SNP tuples/s | "
                 "load | GPU util % |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for c in sp["rows"]:
            for r in c["runs"]:
                if r.get("skipped"):
                    L.append(f"| {c['data']} | {c['k']} | {c['n_markers']} | "
                             f"{_f(float(c['n_snp_tuples']))} | {r['tool']} | – | skipped: "
                             f"{r['skipped']} | – | – | – |")
                    continue
                stt = r.get("state_before") or {}
                g = (stt.get("gpu") or {}).get("util_pct")
                th = r.get("threads")
                if r.get("threads_used") is not None and r.get("threads_used") != th:
                    th = f"{th} (ran {r['threads_used']})"
                if r.get("error"):
                    L.append(f"| {c['data']} | {c['k']} | {c['n_markers']} | "
                             f"{_f(float(c['n_snp_tuples']))} | {r['tool']} | {th} | error | – | "
                             f"{_f(stt.get('load1'))} | {_f(g)} |")
                    continue
                L.append(f"| {c['data']} | {c['k']} | {c['n_markers']} | "
                         f"{_f(float(c['n_snp_tuples']))} | {r['tool']} | {th} | "
                         f"{_f(r['wall_median'])} | {_f(r['snp_tuples_per_s'])} | "
                         f"{_f(stt.get('load1'))} | {_f(g)} |")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
