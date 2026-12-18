#!/usr/bin/env python
"""External pathogen and DMS validation of twin_background MAF-tolerance widening.

Create/update only:
  validation/twins_external_pathogen.py
  validation/results/twins_external_pathogen.{json,md}
  validation/results/twins_external_pathogen.quick.{json,md}

Run from repository root:
  .venv/bin/python validation/twins_external_pathogen.py            # full
  .venv/bin/python validation/twins_external_pathogen.py --quick    # < 60 s smoke + deterministic
  .venv/bin/python validation/twins_external_pathogen.py --md-only  # re-render .md from .json

Datasets (strictly READ-ONLY under /home/oliver/data/hgsse_twins_data/):
  1. nextstrain_sarscov2_open    (Spike RBD nt 669, RBD aa 223, ORF8 nt 366; tree; clades)
  2. sarscov2_rbd_dms_starr2020  (201 aa; unselected lib1 & lib2; SortSeq_bin4)
  3. malariagen_pf7_pfcrt_csp    (csp aa 121 / nt 366, pfcrt aa 424 / nt 1275; populations)
  4. cryptic_mtb_release2022     (rpoB 1172 aa, katG 740 aa; lineages, collection sites)

Public API only (no underscore imports from hgsse).
All caches and AliSim outputs live under validation/cache/twins_external_pathogen/.
"""

from __future__ import annotations

import os

# Keep threaded BLAS/OpenMP quiet before importing numpy/hgsse so Pool workers do not contend.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import gzip
import json
import lzma
import math
import platform
import re
import socket
import subprocess
import sys
import time
import warnings
import zlib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "python"))

import hgsse  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402
from hgsse.strata import SampleStrata  # noqa: E402

DATA_DIR = Path("/home/oliver/data/hgsse_twins_data")
CACHE_DIR = HERE / "cache" / "twins_external_pathogen"
RESULTS_DIR = HERE / "results"
IQTREE = Path("/home/oliver/micromamba/envs/phylo/bin/iqtree3")

SEED = 20261219
MAF_TOL = 0.10
TESTABLE_MIN = 0.05
CONFIRM_S0 = 100_000
SHIFT_ONLY = ((2.0, 1.0), (4.0, 1.0), (8.0, 1.0), (16.0, 1.0))
TAIL_K2 = cal.WIDEN_K2_TOLERANCE_TAIL

# Index 0 is ALWAYS shift-only baseline; index 1 is ALWAYS loosened arm.
ARMS = {
    2: (("defaults", None), ("k2_tail", TAIL_K2)),
    3: (("shift_only", SHIFT_ONLY), ("defaults", None)),
}
ARM_LABELS = {
    (2, "defaults"): "k=2 default (shift-only)",
    (2, "k2_tail"): "k=2 WIDEN_K2_TOLERANCE_TAIL",
    (3, "shift_only"): "k=3 shift-only",
    (3, "defaults"): "k=3 default (widen='auto')",
}

CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

AA_SUB_RX = re.compile(r"^[A-Z*](\d+)[A-Z*]$")
NUC_POS_RX = re.compile(r"(\d+)")

# Shared raw arrays and label index groups (populated in parent before fork; read-only in workers)
RAW: dict[str, dict] = {}
# Worker-local static Dataset cache (created lazily post-fork)
_W_DS: dict[str, hgsse.Dataset] = {}


def log(msg: str) -> None:
    print(msg, flush=True)


def rng_for(*parts) -> np.random.Generator:
    return np.random.default_rng([SEED] + [zlib.crc32(str(p).encode()) for p in parts])


def _jclean(obj):
    if isinstance(obj, dict):
        return {str(k): _jclean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jclean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jclean(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    return obj


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True
        ).strip()
    except Exception:
        return "unknown"


# =======================================================================================
# Array helpers & caching
# =======================================================================================
def _char_matrix(seqs: list[str]) -> np.ndarray:
    if not seqs:
        raise ValueError("empty sequence list")
    L = len(seqs[0])
    if any(len(s) != L for s in seqs):
        raise ValueError("inconsistent sequence lengths")
    return np.frombuffer("".join(seqs).upper().encode("ascii", errors="replace"), dtype="S1").reshape(
        len(seqs), L
    )


def _group_indices(labels: np.ndarray) -> list[np.ndarray]:
    groups: dict[str, list[int]] = {}
    for i, lab in enumerate(labels.tolist()):
        groups.setdefault(str(lab), []).append(i)
    return [np.asarray(idx, dtype=np.int64) for k, idx in sorted(groups.items()) if len(idx) > 1]


def _translate_nt_slice(nt_rows: np.ndarray) -> np.ndarray:
    M, L = nt_rows.shape
    n_aa = L // 3
    out = np.full((M, n_aa), b"-", dtype="S1")
    for i in range(M):
        s = nt_rows[i, : n_aa * 3].tobytes().decode("ascii", errors="replace")
        aa = []
        for j in range(0, n_aa * 3, 3):
            c = s[j : j + 3]
            a = CODON_TABLE.get(c, "-")
            aa.append("-" if a == "*" else a)
        out[i] = np.frombuffer("".join(aa).encode("ascii"), dtype="S1")
    return out


def _read_fasta_ordered(path: Path, expected_names: list[str] | None = None) -> tuple[list[str], np.ndarray]:
    names, seqs = [], []
    cur_name, cur_seq = None, []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_name is not None:
                    names.append(cur_name)
                    seqs.append("".join(cur_seq))
                cur_name = line[1:].split()[0]
                cur_seq = []
            else:
                cur_seq.append(line)
        if cur_name is not None:
            names.append(cur_name)
            seqs.append("".join(cur_seq))
    if expected_names is not None:
        m = {n: s for n, s in zip(names, seqs)}
        seqs = [m[n] for n in expected_names]
        names = list(expected_names)
    return names, _char_matrix(seqs)


def _node_to_newick(node: dict, parent_div: float, rate_scale: float, tip_map: dict[str, str]) -> str:
    cur_div = float(node.get("node_attrs", {}).get("div", parent_div) or parent_div)
    d_nuc = max(cur_div - parent_div, 0.0)
    bl = max((d_nuc / 29903.0) * rate_scale, 1e-6)
    ch = node.get("children")
    if not ch:
        orig = str(node.get("name", ""))
        safe = tip_map[orig]
        return f"{safe}:{bl:.8f}"
    inner = ",".join(_node_to_newick(c, cur_div, rate_scale, tip_map) for c in ch)
    return f"({inner}):{bl:.8f}"


def _build_nextstrain_alisim(
    tree_json_path: Path,
    real_rbd_nt: np.ndarray,
    real_rbd_aa: np.ndarray,
    cache_dir: Path,
    refresh: bool = False,
) -> dict:
    meta_file = cache_dir / "nextstrain_phylo_meta.json"
    nt_files = [cache_dir / f"sarscov2_rbd_nt_phylo_{i}.npy" for i in range(3)]
    aa_files = [cache_dir / f"sarscov2_rbd_aa_phylo_{i}.npy" for i in range(3)]
    if (
        not refresh
        and meta_file.exists()
        and all(p.exists() for p in nt_files)
        and all(p.exists() for p in aa_files)
    ):
        return json.loads(meta_file.read_text())

    meta: dict = {"available": False, "iqtree": str(IQTREE)}
    if not IQTREE.exists():
        meta["error"] = f"iqtree3 not found at {IQTREE}"
        meta_file.write_text(json.dumps(meta, indent=2))
        return meta

    doc = json.loads(tree_json_path.read_text())
    root = doc["tree"]

    tot_nuc = 0
    rbd_nuc = 0
    n_tips = 0
    tip_names: list[str] = []

    def walk(node: dict) -> None:
        nonlocal tot_nuc, rbd_nuc, n_tips
        muts = node.get("branch_attrs", {}).get("mutations", {}).get("nuc", [])
        for m in muts:
            mm = NUC_POS_RX.search(m)
            if mm:
                pos = int(mm.group(1))
                tot_nuc += 1
                if 22517 <= pos <= 23185:
                    rbd_nuc += 1
        ch = node.get("children")
        if not ch:
            n_tips += 1
            tip_names.append(str(node.get("name", "")))
        else:
            for c in ch:
                walk(c)

    walk(root)
    rbd_rate_ratio = (rbd_nuc / tot_nuc) * (29903.0 / 669.0) if tot_nuc else 1.0
    # Calibrated to match empirical RBD valid-column density at min_maf=0.01
    # (real RBD nt: 60/669, aa: 44/223; tree mutations alone undercount recurrent/convergent sites).
    nt_rate_scale = 6.0
    aa_rate_scale = 12.0
    tip_map = {n: f"t{i}" for i, n in enumerate(tip_names)}
    expected = [f"t{i}" for i in range(n_tips)]

    nwk_nt = cache_dir / "nextstrain_rbd.nwk"
    nwk_aa = cache_dir / "nextstrain_rbd_aa.nwk"
    nwk_nt.write_text(_node_to_newick(root, float(root.get("node_attrs", {}).get("div", 0.0) or 0.0), nt_rate_scale, tip_map) + ";\n")
    nwk_aa.write_text(_node_to_newick(root, float(root.get("node_attrs", {}).get("div", 0.0) or 0.0), aa_rate_scale, tip_map) + ";\n")

    t0 = time.time()
    nt_prefix = cache_dir / "alisim_rbd_nt"
    nt_model = "GTR+G4{1.0}"
    cmd_nt = [
        str(IQTREE), "--alisim", str(nt_prefix), "-t", str(nwk_nt),
        "-m", nt_model, "--length", "669", "--num-alignments", "3",
        "--seed", "20261219", "-af", "fasta", "--redo", "-quiet",
    ]
    subprocess.run(cmd_nt, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd=cache_dir)

    aa_prefix = cache_dir / "alisim_rbd_aa"
    aa_model = "LG+G4{1.0}"
    cmd_aa = [
        str(IQTREE), "--alisim", str(aa_prefix), "-t", str(nwk_aa),
        "-m", aa_model, "--length", "223", "--num-alignments", "3",
        "--seed", "20261220", "-af", "fasta", "--redo", "-quiet",
    ]
    subprocess.run(cmd_aa, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd=cache_dir)

    rng_mask = rng_for("nextstrain_gap_mask")
    row_idx = rng_mask.choice(real_rbd_nt.shape[0], size=n_tips, replace=False)
    nt_valid_chars = np.isin(real_rbd_nt[row_idx], [b"A", b"C", b"G", b"T"])
    nt_gap_mask = ~nt_valid_chars
    aa_gap_mask = real_rbd_aa[row_idx] == b"-"

    for i in range(3):
        _, sim_nt = _read_fasta_ordered(cache_dir / f"alisim_rbd_nt_{i + 1}.fa", expected)
        sim_nt = sim_nt.copy()
        sim_nt[nt_gap_mask] = b"N"
        np.save(nt_files[i], sim_nt)

        _, sim_aa = _read_fasta_ordered(cache_dir / f"alisim_rbd_aa_{i + 1}.fa", expected)
        sim_aa = sim_aa.copy()
        sim_aa[aa_gap_mask] = b"-"
        np.save(aa_files[i], sim_aa)

    meta = {
        "available": True,
        "iqtree": str(IQTREE),
        "n_tips": n_tips,
        "tot_nuc_mutations": tot_nuc,
        "rbd_nuc_mutations": rbd_nuc,
        "rbd_rate_ratio": float(rbd_rate_ratio),
        "nt_model": nt_model,
        "nt_rate_scale": float(nt_rate_scale),
        "aa_model": aa_model,
        "aa_rate_scale": float(aa_rate_scale),
        "nt_gap_fraction": float(nt_gap_mask.mean()),
        "aa_gap_fraction": float(aa_gap_mask.mean()),
        "alisim_seconds": round(time.time() - t0, 2),
    }
    meta_file.write_text(json.dumps(meta, indent=2))
    return meta


def load_nextstrain(refresh: bool = False) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = CACHE_DIR / "nextstrain_sarscov2.npz"
    if not refresh and npz_path.exists():
        z = np.load(npz_path, allow_pickle=False)
        rbd_nt = z["rbd_nt"]
        rbd_aa = z["rbd_aa"]
        orf8_nt = z["orf8_nt"]
        clades = z["clades"]
        lineages = z["lineages"]
    else:
        log("caching nextstrain_sarscov2_open from read-only DATA_DIR ...")
        d = DATA_DIR / "nextstrain_sarscov2_open"
        meta_map: dict[str, tuple[str, str]] = {}
        with lzma.open(d / "metadata.tsv.xz", "rt") as f:
            r = csv.DictReader(f, delimiter="\t")
            for row in r:
                meta_map[row["strain"]] = (
                    row.get("Nextstrain_clade") or "UNKNOWN",
                    row.get("pango_lineage") or "UNKNOWN",
                )
        headers, rbd_list, orf8_list = [], [], []
        cur_h, cur_s = None, []
        with lzma.open(d / "aligned.fasta.xz", "rt") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if cur_h is not None:
                        seq = "".join(cur_s)
                        headers.append(cur_h)
                        rbd_list.append(seq[22516:23185])
                        orf8_list.append(seq[27893:28259])
                    cur_h = line[1:].split()[0]
                    cur_s = []
                else:
                    cur_s.append(line)
            if cur_h is not None:
                seq = "".join(cur_s)
                headers.append(cur_h)
                rbd_list.append(seq[22516:23185])
                orf8_list.append(seq[27893:28259])
        rbd_nt = _char_matrix(rbd_list)
        orf8_nt = _char_matrix(orf8_list)
        rbd_aa = _translate_nt_slice(rbd_nt)
        clades = np.array([meta_map.get(h, ("UNKNOWN", "UNKNOWN"))[0] for h in headers])
        lineages = np.array([meta_map.get(h, ("UNKNOWN", "UNKNOWN"))[1] for h in headers])
        np.savez_compressed(
            npz_path, rbd_nt=rbd_nt, rbd_aa=rbd_aa, orf8_nt=orf8_nt, clades=clades, lineages=lineages
        )

    phylo_meta: dict
    try:
        phylo_meta = _build_nextstrain_alisim(
            DATA_DIR / "nextstrain_sarscov2_open" / "ncov_open_global_all-time.json",
            rbd_nt, rbd_aa, CACHE_DIR, refresh=refresh,
        )
    except Exception as e:
        phylo_meta = {"available": False, "error": repr(e)}
        (CACHE_DIR / "nextstrain_phylo_meta.json").write_text(json.dumps(phylo_meta, indent=2))

    nt_reps, aa_reps = [], []
    if phylo_meta.get("available"):
        nt_reps = [np.load(CACHE_DIR / f"sarscov2_rbd_nt_phylo_{i}.npy") for i in range(3)]
        aa_reps = [np.load(CACHE_DIR / f"sarscov2_rbd_aa_phylo_{i}.npy") for i in range(3)]

    return {
        "rbd_nt": rbd_nt,
        "rbd_aa": rbd_aa,
        "orf8_nt": orf8_nt,
        "clades": clades,
        "clade_groups": _group_indices(clades),
        "n_clades": int(len(np.unique(clades))),
        "n_lineages": int(len(np.unique(lineages))),
        "phylo_meta": phylo_meta,
        "nt_phylo_reps": nt_reps,
        "aa_phylo_reps": aa_reps,
    }


def _parse_starr_aa_matrix(rows_subs: list[str], L: int = 201) -> np.ndarray:
    X = np.zeros((len(rows_subs), L), dtype=np.uint8)
    for i, s in enumerate(rows_subs):
        if not s:
            continue
        for tok in s.split():
            m = AA_SUB_RX.match(tok)
            if m:
                pos = int(m.group(1)) - 1
                if 0 <= pos < L:
                    X[i, pos] = 1
    return X


def load_starr(refresh: bool = False) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = CACHE_DIR / "starr_rbd_dms.npz"
    meta_path = CACHE_DIR / "starr_rbd_dms_meta.json"
    if not refresh and npz_path.exists() and meta_path.exists():
        z = np.load(npz_path, allow_pickle=False)
        meta = json.loads(meta_path.read_text())
        return {
            "lib1": z["lib1"],
            "lib2": z["lib2"],
            "bin4": z["bin4"],
            "meta": meta,
        }

    log("caching sarscov2_rbd_dms_starr2020 from read-only DATA_DIR ...")
    d = DATA_DIR / "sarscov2_rbd_dms_starr2020"
    lib1_subs, lib2_subs = [], []
    with open(d / "codon_variant_table.csv", "r") as f:
        r = csv.DictReader(f)
        for row in r:
            if row.get("target") != "SARS-CoV-2":
                continue
            if row.get("library") == "lib1":
                lib1_subs.append(row.get("aa_substitutions", ""))
            elif row.get("library") == "lib2":
                lib2_subs.append(row.get("aa_substitutions", ""))
    lib1 = _parse_starr_aa_matrix(lib1_subs)
    lib2 = _parse_starr_aa_matrix(lib2_subs)

    bin4_subs = []
    with open(d / "variant_counts.csv", "r") as f:
        r = csv.DictReader(f)
        for row in r:
            if (
                row.get("target") == "SARS-CoV-2"
                and row.get("library") == "lib1"
                and row.get("sample") == "SortSeq_bin4"
                and int(row.get("count", 0)) > 0
            ):
                bin4_subs.append(row.get("aa_substitutions", ""))
    bin4 = _parse_starr_aa_matrix(bin4_subs)

    def _disp(X: np.ndarray) -> dict:
        c = X.sum(axis=1).astype(np.float64)
        mu = float(c.mean())
        va = float(c.var(ddof=1)) if len(c) > 1 else 0.0
        return {"mean_muts": mu, "var_muts": va, "dispersion": (va / mu if mu > 0 else None), "frac_zero": float((c == 0).mean())}

    meta = {"lib1": _disp(lib1), "lib2": _disp(lib2), "bin4": _disp(bin4)}
    np.savez_compressed(npz_path, lib1=lib1, lib2=lib2, bin4=bin4)
    meta_path.write_text(json.dumps(meta, indent=2))
    return {"lib1": lib1, "lib2": lib2, "bin4": bin4, "meta": meta}


def _load_pf7_haplotype_file(path: Path, seq_col: str, sample_pop: dict[str, str]) -> tuple[np.ndarray, np.ndarray, int]:
    raw_rows: list[tuple[str, str]] = []
    lens = Counter()
    with open(path, "r") as f:
        r = csv.DictReader(f, delimiter="\t")
        id_col = r.fieldnames[0] if r.fieldnames else ""
        for row in r:
            s = (row.get(seq_col) or "").strip()
            if not s or s == "-" or "," in s:
                continue
            lens[len(s)] += 1
            raw_rows.append((row.get(id_col, "").strip(), s))
    if not lens:
        raise ValueError(f"no single-haplotype rows for {seq_col} in {path}")
    modal_len = lens.most_common(1)[0][0]
    seqs = [s for _, s in raw_rows if len(s) == modal_len]
    pops = np.array([sample_pop.get(sid, "UNKNOWN") for sid, s in raw_rows if len(s) == modal_len])
    return _char_matrix(seqs), pops, modal_len


def load_pf7(refresh: bool = False) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = CACHE_DIR / "malariagen_pf7.npz"
    if not refresh and npz_path.exists():
        z = np.load(npz_path, allow_pickle=False)
        out = {}
        for k in ("csp_aa", "csp_nt", "pfcrt_aa", "pfcrt_nt"):
            out[k] = z[k]
            out[f"{k}_pops"] = z[f"{k}_pops"]
            out[f"{k}_pop_groups"] = _group_indices(z[f"{k}_pops"])
            out[f"{k}_n_pops"] = int(len(np.unique(z[f"{k}_pops"])))
        return out

    log("caching malariagen_pf7_pfcrt_csp from read-only DATA_DIR ...")
    d = DATA_DIR / "malariagen_pf7_pfcrt_csp"
    sample_pop: dict[str, str] = {}
    with open(d / "Pf7_samples.txt", "r") as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            sample_pop[row["Sample"]] = row.get("Population") or "UNKNOWN"

    csp_aa, csp_aa_p, _ = _load_pf7_haplotype_file(
        d / "Pf7_csp_c_terminal_haplotypes.txt", "csp_277-397_aa_haplotype", sample_pop
    )
    csp_nt, csp_nt_p, _ = _load_pf7_haplotype_file(
        d / "Pf7_csp_c_terminal_haplotypes.txt", "csp_277-397_nucleotide_haplotype", sample_pop
    )
    crt_aa, crt_aa_p, _ = _load_pf7_haplotype_file(
        d / "Pf7_crt_haplotypes.txt", "crt_aa_haplotype", sample_pop
    )
    crt_nt, crt_nt_p, _ = _load_pf7_haplotype_file(
        d / "Pf7_crt_haplotypes.txt", "crt_nucleotide_haplotype", sample_pop
    )
    np.savez_compressed(
        npz_path,
        csp_aa=csp_aa, csp_aa_pops=csp_aa_p,
        csp_nt=csp_nt, csp_nt_pops=csp_nt_p,
        pfcrt_aa=crt_aa, pfcrt_aa_pops=crt_aa_p,
        pfcrt_nt=crt_nt, pfcrt_nt_pops=crt_nt_p,
    )
    return {
        "csp_aa": csp_aa, "csp_aa_pops": csp_aa_p, "csp_aa_pop_groups": _group_indices(csp_aa_p), "csp_aa_n_pops": int(len(np.unique(csp_aa_p))),
        "csp_nt": csp_nt, "csp_nt_pops": csp_nt_p, "csp_nt_pop_groups": _group_indices(csp_nt_p), "csp_nt_n_pops": int(len(np.unique(csp_nt_p))),
        "pfcrt_aa": crt_aa, "pfcrt_aa_pops": crt_aa_p, "pfcrt_aa_pop_groups": _group_indices(crt_aa_p), "pfcrt_aa_n_pops": int(len(np.unique(crt_aa_p))),
        "pfcrt_nt": crt_nt, "pfcrt_nt_pops": crt_nt_p, "pfcrt_nt_pop_groups": _group_indices(crt_nt_p), "pfcrt_nt_n_pops": int(len(np.unique(crt_nt_p))),
    }


def load_mtb(refresh: bool = False) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = CACHE_DIR / "cryptic_mtb.npz"
    if not refresh and npz_path.exists():
        z = np.load(npz_path, allow_pickle=False)
        lineages = z["lineages"]
        sites = z["sites"]
        return {
            "rpoB": z["rpoB"],
            "katG": z["katG"],
            "lineages": lineages,
            "sites": sites,
            "lineage_groups": _group_indices(lineages),
            "site_groups": _group_indices(sites),
            "n_lineages": int(len(np.unique(lineages))),
            "n_sites": int(len(np.unique(sites))),
        }

    log("caching cryptic_mtb_release2022 from read-only DATA_DIR ...")
    d = DATA_DIR / "cryptic_mtb_release2022"
    ids: list[str] = []
    sites_list: list[str] = []
    with gzip.open(d / "GENOMES.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            if row.get("BELONGS_GPI") == "True":
                ids.append(row["UNIQUEID"])
                sites_list.append(row.get("SITEID") or "UNKNOWN")
    idx_map = {uid: i for i, uid in enumerate(ids)}
    lin_map: dict[str, str] = {}
    with gzip.open(d / "MYKROBE_LINEAGE.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            uid = row.get("UNIQUEID", "")
            if uid in idx_map:
                lin_map[uid] = row.get("MYKROBE_LINEAGE_NAME_1") or "UNKNOWN"

    M = len(ids)
    rpoB = np.zeros((M, 1172), dtype=np.uint8)
    katG = np.zeros((M, 740), dtype=np.uint8)
    with gzip.open(d / "MUTATIONS_GPI.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            g = row.get("GENE")
            if g not in ("rpoB", "katG"):
                continue
            uid = row.get("UNIQUEID")
            i = idx_map.get(uid)
            if i is None:
                continue
            if (
                row.get("IN_CDS") != "True"
                or row.get("IS_NULL") != "False"
                or row.get("IS_FILTER_PASS") != "True"
                or row.get("IS_HET") != "False"
            ):
                continue
            pos_s = row.get("AMINO_ACID_NUMBER") or row.get("POSITION") or ""
            try:
                pos = int(float(pos_s))
            except ValueError:
                continue
            if g == "rpoB" and 1 <= pos <= 1172:
                rpoB[i, pos - 1] = 1
            elif g == "katG" and 1 <= pos <= 740:
                katG[i, pos - 1] = 1

    lineages = np.array([lin_map.get(uid, "UNKNOWN") for uid in ids])
    sites = np.array(sites_list)
    np.savez_compressed(npz_path, rpoB=rpoB, katG=katG, lineages=lineages, sites=sites)
    return {
        "rpoB": rpoB,
        "katG": katG,
        "lineages": lineages,
        "sites": sites,
        "lineage_groups": _group_indices(lineages),
        "site_groups": _group_indices(sites),
        "n_lineages": int(len(np.unique(lineages))),
        "n_sites": int(len(np.unique(sites))),
    }


# =======================================================================================
# Dataset specs & registry
# =======================================================================================
BASE_DATASETS: dict[str, dict] = {
    "sarscov2_rbd_nt": dict(
        raw=("nextstrain", "rbd_nt"), alphabet="DNA", reduction="major_minor",
        missing="major", min_maf=0.01, encoding="DNA major/minor, missing->major, 0-based 22516:23185",
    ),
    "sarscov2_rbd_aa": dict(
        raw=("nextstrain", "rbd_aa"), alphabet="protein", reduction="major_minor",
        missing="major", min_maf=0.01, encoding="protein (translated RBD) major/minor, missing->major",
    ),
    "sarscov2_orf8_nt": dict(
        raw=("nextstrain", "orf8_nt"), alphabet="DNA", reduction="major_minor",
        missing="major", min_maf=0.01, encoding="DNA major/minor, missing->major, 0-based 27893:28259",
    ),
    "sarscov2_rbd_nt_phylo": dict(
        raw=("nextstrain", "nt_phylo_reps"), alphabet="DNA", reduction="major_minor",
        missing="major", min_maf=0.01, encoding="AliSim GTR+G4{1.0} (scale 6.0x) on Nextstrain tree + real N mask",
    ),
    "sarscov2_rbd_aa_phylo": dict(
        raw=("nextstrain", "aa_phylo_reps"), alphabet="protein", reduction="major_minor",
        missing="major", min_maf=0.01, encoding="AliSim LG+G4{1.0} (scale 12.0x) on Nextstrain tree + real gap mask",
    ),
    "starr_rbd_lib1": dict(
        raw=("starr", "lib1"), alphabet="binary", reduction="native",
        missing=None, min_maf=0.005, encoding="binary mutant indicator per AA pos (Starr 2020 lib1, SARS-CoV-2)",
    ),
    "starr_rbd_lib2": dict(
        raw=("starr", "lib2"), alphabet="binary", reduction="native",
        missing=None, min_maf=0.005, encoding="binary mutant indicator per AA pos (Starr 2020 lib2, SARS-CoV-2)",
    ),
    "starr_rbd_bin4": dict(
        raw=("starr", "bin4"), alphabet="binary", reduction="native",
        missing=None, min_maf=0.005, encoding="binary mutant indicator per AA pos (lib1 SortSeq_bin4, count>0)",
    ),
    "pf7_csp_aa": dict(
        raw=("pf7", "csp_aa"), alphabet="protein", reduction="major_minor",
        missing="major", min_maf=0.01, encoding="protein major/minor, single-haplotype modal length, missing->major",
    ),
    "pf7_csp_nt": dict(
        raw=("pf7", "csp_nt"), alphabet="DNA", reduction="major_minor",
        missing="major", min_maf=0.01, encoding="DNA major/minor, single-haplotype modal length, missing->major",
    ),
    "pf7_pfcrt_aa": dict(
        raw=("pf7", "pfcrt_aa"), alphabet="protein", reduction="major_minor",
        missing="major", min_maf=0.01, encoding="protein major/minor, single-haplotype modal length, missing->major",
    ),
    "pf7_pfcrt_nt": dict(
        raw=("pf7", "pfcrt_nt"), alphabet="DNA", reduction="major_minor",
        missing="major", min_maf=0.01, encoding="DNA major/minor, single-haplotype modal length, missing->major",
    ),
    "mtb_rpoB": dict(
        raw=("mtb", "rpoB"), alphabet="binary", reduction="native",
        missing=None, min_maf=0.001, encoding="binary codon mutant indicator (CDS, filter-pass, non-null, non-het)",
    ),
    "mtb_katG": dict(
        raw=("mtb", "katG"), alphabet="binary", reduction="native",
        missing=None, min_maf=0.001, encoding="binary codon mutant indicator (CDS, filter-pass, non-null, non-het)",
    ),
}

DESIGNS: dict[str, dict] = {}


def _reg(key: str, **kw) -> None:
    kw.setdefault("n_targets", 100)
    DESIGNS[key] = kw


# Nextstrain SARS-CoV-2
_reg("sarscov2_rbd_nt_perm_global", dataset="sarscov2_rbd_nt", data_type="viral_nt",
     label="SARS-CoV-2 RBD nt, global perm", null_type="global_perm",
     null_limits="destroys phylogeny and epistasis; preserves per-site marginal counts",
     mode="perm_global", strata=None, gated=True)
_reg("sarscov2_rbd_nt_perm_clade", dataset="sarscov2_rbd_nt", data_type="viral_nt",
     label="SARS-CoV-2 RBD nt, within-clade perm", null_type="within_group_perm",
     null_limits="preserves clade structure (stratified test); residual intra-clade tree correlation removed",
     mode="perm_group", group_ref=("nextstrain", "clade_groups"), strata=("nextstrain", "clades"), gated=True)
_reg("sarscov2_rbd_nt_phylo", dataset="sarscov2_rbd_nt_phylo", data_type="viral_nt_phylo",
     label="SARS-CoV-2 RBD nt, AliSim phylo", null_type="phylo_sim",
     null_limits="sites independent given Nextstrain tree & GTR+G4{1.0} (scale 6.0x matched to real valid cols); lacks recombination & branch-heterotachy",
     mode="phylo", strata=None, gated=True)
_reg("sarscov2_rbd_nt_real", dataset="sarscov2_rbd_nt", data_type="viral_nt",
     label="SARS-CoV-2 RBD nt, real (ungated)", null_type="real",
     null_limits="real data: phylogeny and epistasis present (not gated)",
     mode="real", strata=None, gated=False)

_reg("sarscov2_rbd_aa_perm_global", dataset="sarscov2_rbd_aa", data_type="viral_aa",
     label="SARS-CoV-2 RBD aa, global perm", null_type="global_perm",
     null_limits="destroys phylogeny and epistasis; preserves per-site marginal counts",
     mode="perm_global", strata=None, gated=True)
_reg("sarscov2_rbd_aa_perm_clade", dataset="sarscov2_rbd_aa", data_type="viral_aa",
     label="SARS-CoV-2 RBD aa, within-clade perm", null_type="within_group_perm",
     null_limits="preserves clade structure (stratified test); residual intra-clade tree correlation removed",
     mode="perm_group", group_ref=("nextstrain", "clade_groups"), strata=("nextstrain", "clades"), gated=True)
_reg("sarscov2_rbd_aa_phylo", dataset="sarscov2_rbd_aa_phylo", data_type="viral_aa_phylo",
     label="SARS-CoV-2 RBD aa, AliSim phylo", null_type="phylo_sim",
     null_limits="sites independent given Nextstrain tree & LG+G4{1.0} (scale 12.0x matched to real valid cols)",
     mode="phylo", strata=None, gated=True)
_reg("sarscov2_rbd_aa_real", dataset="sarscov2_rbd_aa", data_type="viral_aa",
     label="SARS-CoV-2 RBD aa, real (ungated)", null_type="real",
     null_limits="real data: phylogeny and epistasis present (not gated)",
     mode="real", strata=None, gated=False)

_reg("sarscov2_orf8_nt_perm_global", dataset="sarscov2_orf8_nt", data_type="viral_nt",
     label="SARS-CoV-2 ORF8 nt, global perm", null_type="global_perm",
     null_limits="destroys phylogeny and epistasis; preserves per-site marginal counts",
     mode="perm_global", strata=None, gated=True)
_reg("sarscov2_orf8_nt_real", dataset="sarscov2_orf8_nt", data_type="viral_nt",
     label="SARS-CoV-2 ORF8 nt, real (ungated)", null_type="real",
     null_limits="real data: not gated",
     mode="real", strata=None, gated=False)

# Starr 2020 RBD DMS
_reg("starr_rbd_lib1", dataset="starr_rbd_lib1", data_type="dms_unselected",
     label="Starr 2020 RBD DMS lib1 (unselected)", null_type="unselected_lib",
     null_limits="near-null: slight mutation-count overdispersion and PCR/library synthesis bias possible",
     mode="real", strata=None, gated=True)
_reg("starr_rbd_lib2", dataset="starr_rbd_lib2", data_type="dms_unselected",
     label="Starr 2020 RBD DMS lib2 (unselected)", null_type="unselected_lib",
     null_limits="independent replicate near-null: slight mutation-count overdispersion possible",
     mode="real", strata=None, gated=True)
_reg("starr_rbd_lib1_perm", dataset="starr_rbd_lib1", data_type="dms_unselected",
     label="Starr 2020 RBD DMS lib1, global perm", null_type="global_perm",
     null_limits="exact site-independence null keeping lib1 marginal MAFs",
     mode="perm_global", strata=None, gated=True)
_reg("starr_rbd_bin4_real", dataset="starr_rbd_bin4", data_type="dms_selected",
     label="Starr 2020 RBD DMS lib1 SortSeq_bin4 (ungated)", null_type="real",
     null_limits="selected bin: real epistatic/additive selection present (not gated)",
     mode="real", strata=None, gated=False)

# MalariaGEN Pf7
for _g, _dt in (("csp_aa", "pathogen_aa"), ("csp_nt", "pathogen_nt"), ("pfcrt_aa", "pathogen_aa")):
    _reg(f"pf7_{_g}_perm_global", dataset=f"pf7_{_g}", data_type=_dt,
         label=f"Pf7 {_g}, global perm", null_type="global_perm",
         null_limits="removes LD and population structure; preserves marginal allele counts",
         mode="perm_global", strata=None, gated=True)
    _reg(f"pf7_{_g}_perm_pop", dataset=f"pf7_{_g}", data_type=_dt,
         label=f"Pf7 {_g}, within-pop perm", null_type="within_group_perm",
         null_limits="preserves Population allele frequencies (stratified test); removes within-pop LD",
         mode="perm_group", group_ref=("pf7", f"{_g}_pop_groups"), strata=("pf7", f"{_g}_pops"), gated=True)
    _reg(f"pf7_{_g}_real", dataset=f"pf7_{_g}", data_type=_dt,
         label=f"Pf7 {_g}, real (ungated)", null_type="real",
         null_limits="real data: population structure, LD, and selection present (not gated)",
         mode="real", strata=None, gated=False)

_reg("pf7_pfcrt_nt_perm_global", dataset="pf7_pfcrt_nt", data_type="pathogen_nt",
     label="Pf7 pfcrt_nt, global perm", null_type="global_perm",
     null_limits="removes LD and population structure; preserves marginal allele counts",
     mode="perm_global", strata=None, gated=True)
_reg("pf7_pfcrt_nt_real", dataset="pf7_pfcrt_nt", data_type="pathogen_nt",
     label="Pf7 pfcrt_nt, real (ungated)", null_type="real",
     null_limits="real data: not gated",
     mode="real", strata=None, gated=False)

# CRyPTIC M. tuberculosis
_reg("mtb_rpoB_perm_global", dataset="mtb_rpoB", data_type="bacteria_bin",
     label="CRyPTIC rpoB, global perm", null_type="global_perm",
     null_limits="removes clonal lineage structure and co-selection; preserves marginal counts",
     mode="perm_global", strata=None, gated=True)
_reg("mtb_rpoB_perm_lineage", dataset="mtb_rpoB", data_type="bacteria_bin",
     label="CRyPTIC rpoB, within-lineage perm", null_type="within_group_perm",
     null_limits="preserves Mykrobe lineage structure (stratified test); removes sub-lineage clonality",
     mode="perm_group", group_ref=("mtb", "lineage_groups"), strata=("mtb", "lineages"), gated=True)
_reg("mtb_rpoB_perm_site", dataset="mtb_rpoB", data_type="bacteria_bin",
     label="CRyPTIC rpoB, within-site perm", null_type="within_group_perm",
     null_limits="preserves collection SITEID structure (stratified test); removes within-site clonality",
     mode="perm_group", group_ref=("mtb", "site_groups"), strata=("mtb", "sites"), gated=True)
_reg("mtb_rpoB_real", dataset="mtb_rpoB", data_type="bacteria_bin",
     label="CRyPTIC rpoB, real (ungated)", null_type="real",
     null_limits="real data: clonal structure and compensatory epistasis present (not gated)",
     mode="real", strata=None, gated=False)

_reg("mtb_katG_perm_global", dataset="mtb_katG", data_type="bacteria_bin",
     label="CRyPTIC katG, global perm", null_type="global_perm",
     null_limits="removes clonal lineage structure; preserves marginal counts",
     mode="perm_global", strata=None, gated=True)
_reg("mtb_katG_perm_lineage", dataset="mtb_katG", data_type="bacteria_bin",
     label="CRyPTIC katG, within-lineage perm", null_type="within_group_perm",
     null_limits="preserves Mykrobe lineage structure (stratified test); removes sub-lineage clonality",
     mode="perm_group", group_ref=("mtb", "lineage_groups"), strata=("mtb", "lineages"), gated=True)
_reg("mtb_katG_real", dataset="mtb_katG", data_type="bacteria_bin",
     label="CRyPTIC katG, real (ungated)", null_type="real",
     null_limits="real data: clonal structure and selection present (not gated)",
     mode="real", strata=None, gated=False)


# =======================================================================================
# Dataset construction, permutations, and measurement
# =======================================================================================
def _make_ds(ds_key: str, X: np.ndarray, min_maf_override: float | None = None) -> hgsse.Dataset:
    spec = BASE_DATASETS[ds_key]
    kw: dict = dict(
        alphabet=spec["alphabet"],
        reduction=spec["reduction"],
        min_maf=spec["min_maf"] if min_maf_override is None else min_maf_override,
        compact=False,
    )
    if spec["missing"] is not None:
        kw["missing"] = spec["missing"]
    return hgsse.Dataset.from_numpy(np.ascontiguousarray(X), **kw)


def _permute_global(A: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = A.copy()
    v_in = A.view(np.uint8) if A.dtype.kind == "S" else A
    v_out = out.view(np.uint8) if out.dtype.kind == "S" else out
    M, L = v_in.shape
    for j in range(L):
        col = v_in[:, j]
        if col.min() == col.max():
            continue
        v_out[:, j] = col[rng.permutation(M)]
    return out


def _permute_groups(A: np.ndarray, groups: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    out = A.copy()
    v_out = out.view(np.uint8) if out.dtype.kind == "S" else out
    L = v_out.shape[1]
    for j in range(L):
        col = v_out[:, j]
        if col.min() == col.max():
            continue
        for g in groups:
            cg = col[g]
            if cg.min() == cg.max():
                continue
            col[g] = cg[rng.permutation(g.size)]
    return out


def _get_static_ds(ds_key: str, rep: int | None = None) -> hgsse.Dataset:
    ck = f"{ds_key}:{rep}" if rep is not None else ds_key
    if ck not in _W_DS:
        src, attr = BASE_DATASETS[ds_key]["raw"]
        obj = RAW[src][attr]
        if rep is not None:
            obj = obj[rep]
        _W_DS[ck] = _make_ds(ds_key, obj)
    return _W_DS[ck]


def _make_strata(strata_ref: tuple[str, str] | None) -> SampleStrata | None:
    """Always build a fresh SampleStrata per dataset/arm call because twin_background
    caches the dataset's native BitMatrix on the SampleStrata instance."""
    if strata_ref is None:
        return None
    labels = RAW[strata_ref[0]][strata_ref[1]]
    return SampleStrata.from_labels(labels, min_stratum_size=20, n_threads=1)


def _draw_targets(ds: hgsse.Dataset, rng: np.random.Generator, n: int, k: int) -> np.ndarray:
    v = np.flatnonzero(np.asarray(ds.col_valid) != 0)
    if v.size < k:
        return np.zeros((0, k), dtype=np.int64)
    # Sample unique k-tuples when feasible, otherwise with replacement of tuples
    T = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        T[i] = np.sort(rng.choice(v, size=k, replace=False))
    return T


def _measure_one(tr, ds: hgsse.Dataset) -> dict:
    a = tr.aggregate
    nf = np.asarray(tr.n_found, dtype=np.int64)
    n = int(len(nf))
    used = np.asarray(tr.used, dtype=bool)
    f = np.asarray(ds.col_freq, dtype=np.float64)
    maf = np.minimum(f, 1.0 - f)
    tc = np.asarray(tr.target_columns, dtype=np.int64)
    tw = np.asarray(tr.twin_columns, dtype=np.int64)
    ok = tw >= 0
    twin_ok = ok.all(axis=2)
    signed_d = maf[np.where(ok, tw, 0)] - maf[tc][:, None, :]
    abs_d = np.abs(signed_d)
    twin_out = (abs_d > MAF_TOL + 1e-9).any(axis=2) & twin_ok
    eff = float(twin_out[used].any(axis=1).mean()) if used.any() else 0.0
    n_tw_ok = int(twin_ok.sum())
    eff_twins = float(twin_out.sum() / n_tw_ok) if n_tw_ok else 0.0
    at_tol = float(tr.params.get("n_widen_tol", 0) / max(n, 1))

    # Direction diagnostic accumulators:
    # (1) twins belonging to used targets at any tolerance widen_level (tol_factor > 1)
    widen_spec = tr.params.get("widen") or []
    tol_levels = [i + 1 for i, pair in enumerate(widen_spec) if float(pair[1]) > 1.0 + 1e-9]
    wl = np.asarray(tr.widen_level, dtype=np.int64)
    at_tol_mask = np.isin(wl, tol_levels) & used if tol_levels else np.zeros(n, dtype=bool)
    tol_tw_mask = at_tol_mask[:, None] & twin_ok
    k = int(tc.shape[1]) if tc.ndim == 2 else 0
    if tol_tw_mask.any():
        sd_tol = signed_d[tol_tw_mask]
        tmaf_tol = np.broadcast_to(maf[tc][:, None, :], signed_d.shape)[tol_tw_mask]
        wmaf_tol = maf[np.where(ok, tw, 0)][tol_tw_mask]
        tol_diff_sum = float(sd_tol.sum())
        tol_tmaf_sum = float(tmaf_tol.sum())
        tol_wmaf_sum = float(wmaf_tol.sum())
        tol_diff_cnt = int(sd_tol.size)
    else:
        tol_diff_sum = tol_tmaf_sum = tol_wmaf_sum = 0.0
        tol_diff_cnt = 0

    # (2) effectively loosened twins (at least one column outside maf_tol) among used targets
    eff_tw_mask = twin_out & used[:, None]
    if eff_tw_mask.any():
        sd_eff = signed_d[eff_tw_mask]
        eff_diff_sum = float(sd_eff.sum())
        eff_diff_cnt = int(sd_eff.size)
    else:
        eff_diff_sum = 0.0
        eff_diff_cnt = 0

    return dict(
        z=float(a.get("z_rank", float("nan"))),
        p=float(a.get("p_rank", float("nan"))),
        found=float(nf.mean()) if n else 0.0,
        b0=float((nf == 0).mean()) if n else 0.0,
        b1_3=float(((nf >= 1) & (nf <= 3)).mean()) if n else 0.0,
        b4_7=float(((nf >= 4) & (nf <= 7)).mean()) if n else 0.0,
        b8=float((nf >= 8).mean()) if n else 0.0,
        used=int(used.sum()),
        n=n,
        k=k,
        at_tol=at_tol,
        eff=eff,
        eff_twins=eff_twins,
        tol_diff_sum=tol_diff_sum,
        tol_tmaf_sum=tol_tmaf_sum,
        tol_wmaf_sum=tol_wmaf_sum,
        tol_diff_cnt=tol_diff_cnt,
        eff_diff_sum=eff_diff_sum,
        eff_diff_cnt=eff_diff_cnt,
    )


def _run_set(job: tuple[str, int, int, tuple]) -> dict:
    key, k, s, arms = job
    warnings.simplefilter("ignore")
    try:
        spec = DESIGNS[key]
        ds_key = spec["dataset"]
        mode = spec["mode"]
        rng_data = rng_for(key, k, s, "data")
        rng_tgt = rng_for(key, k, s, "targets")

        if mode == "real":
            ds = _get_static_ds(ds_key)
        elif mode == "phylo":
            src, attr = BASE_DATASETS[ds_key]["raw"]
            reps = RAW[src][attr]
            if not reps:
                err = RAW[src]["phylo_meta"].get("error", "AliSim phylogeny replicates unavailable")
                return dict(error=f"phylo_unavailable: {err}")
            ds = _get_static_ds(ds_key, rep=s % len(reps))
        elif mode == "perm_global":
            src, attr = BASE_DATASETS[ds_key]["raw"]
            Xp = _permute_global(RAW[src][attr], rng_data)
            ds = _make_ds(ds_key, Xp)
        elif mode == "perm_group":
            src, attr = BASE_DATASETS[ds_key]["raw"]
            gsrc, gattr = spec["group_ref"]
            Xp = _permute_groups(RAW[src][attr], RAW[gsrc][gattr], rng_data)
            ds = _make_ds(ds_key, Xp)
        else:
            raise ValueError(f"unknown mode: {mode}")

        n_t = spec["n_targets"]
        T = _draw_targets(ds, rng_tgt, n_t, k)
        strata_ref = spec.get("strata")
        valid_share = float((np.asarray(ds.col_valid) != 0).mean())
        info = dict(M=int(ds.M), L=int(ds.L), valid_share=valid_share, n_targets=int(T.shape[0]))
        if T.shape[0] == 0:
            return dict(info=info, empty=True)

        out = dict(info=info)
        for arm_name, widen in arms:
            kw = dict(seed=1000 * k + s, selected=False, n_threads=1, exclude_unidentifiable=True)
            if widen is not None:
                kw["widen"] = widen
            if strata_ref is not None:
                kw["strata"] = _make_strata(strata_ref)
            try:
                tr = cal.twin_background(ds, T, **kw)
                out[arm_name] = _measure_one(tr, ds)
            except Exception as e:  # noqa: BLE001
                out[arm_name] = dict(error=repr(e))
        return out
    except Exception as e:  # noqa: BLE001
        return dict(error=repr(e))


def _summarise_arm(rows: list[dict], arm: str) -> dict:
    arm_errs = [r[arm]["error"] for r in rows if arm in r and "error" in r[arm]]
    ok_rows = [r[arm] for r in rows if arm in r and "error" not in r[arm]]
    if not ok_rows:
        return dict(n_sets=0, n_sets_with_z=0, gate=False, errors=arm_errs[:3], n_errors=len(arm_errs))

    z = np.array([r["z"] for r in ok_rows], dtype=np.float64)
    p = np.array([r["p"] for r in ok_rows], dtype=np.float64)
    fin = np.isfinite(z) & np.isfinite(p)
    n = int(fin.sum())

    tol_cnt = int(sum(r["tol_diff_cnt"] for r in ok_rows))
    eff_cnt = int(sum(r["eff_diff_cnt"] for r in ok_rows))

    rec = dict(
        n_sets=len(ok_rows),
        n_sets_with_z=n,
        n_errors=len(arm_errs),
        errors=arm_errs[:3],
        found=float(np.mean([r["found"] for r in ok_rows])),
        b0=float(np.mean([r["b0"] for r in ok_rows])),
        b1_3=float(np.mean([r["b1_3"] for r in ok_rows])),
        b4_7=float(np.mean([r["b4_7"] for r in ok_rows])),
        b8=float(np.mean([r["b8"] for r in ok_rows])),
        used=float(np.mean([r["used"] for r in ok_rows])),
        at_tol=float(np.mean([r["at_tol"] for r in ok_rows])),
        eff=float(np.mean([r["eff"] for r in ok_rows])),
        eff_twins=float(np.mean([r["eff_twins"] for r in ok_rows])),
        n_tol_twin_cols=tol_cnt,
        mean_signed_maf_diff_tol=(float(sum(r["tol_diff_sum"] for r in ok_rows) / tol_cnt) if tol_cnt else None),
        mean_target_maf_tol=(float(sum(r["tol_tmaf_sum"] for r in ok_rows) / tol_cnt) if tol_cnt else None),
        mean_twin_maf_tol=(float(sum(r["tol_wmaf_sum"] for r in ok_rows) / tol_cnt) if tol_cnt else None),
        n_eff_twin_cols=eff_cnt,
        mean_signed_maf_diff_eff=(float(sum(r["eff_diff_sum"] for r in ok_rows) / eff_cnt) if eff_cnt else None),
    )

    if n >= 2:
        rej = int((p[fin] < 0.05).sum())
        lo, hi = stats.binom.interval(0.95, n, 0.05)
        z_mean = float(z[fin].mean())
        z_sd = float(z[fin].std(ddof=1))
        gate_mean = bool(abs(z_mean) <= 0.15)
        gate_rej = bool(lo <= rej <= hi)
        gate = bool(gate_mean and gate_rej)
        status = "within" if gate else ("high" if (rej > hi or z_mean > 0.15) else "low")
        rec.update(
            z_mean=z_mean,
            z_sd=z_sd,
            z_se=float(z_sd / math.sqrt(n)),
            rej=rej,
            rej_frac=float(rej / n),
            binom95=[int(lo), int(hi)],
            gate_mean=gate_mean,
            gate_rej=gate_rej,
            gate=gate,
            status=status,
        )
    else:
        rec.update(z_mean=None, z_sd=None, z_se=None, rej=None, rej_frac=None,
                   binom95=None, gate_mean=False, gate_rej=False, gate=False, status="insufficient_z")
    return rec


def _paired_shift(rows: list[dict], base_arm: str, loose_arm: str, a0: dict, a1: dict) -> dict:
    diffs = []
    for r in rows:
        if base_arm in r and loose_arm in r and "error" not in r[base_arm] and "error" not in r[loose_arm]:
            z0 = r[base_arm]["z"]
            z1 = r[loose_arm]["z"]
            if np.isfinite(z0) and np.isfinite(z1):
                diffs.append(z1 - z0)
    z0_m, z1_m = a0.get("z_mean"), a1.get("z_mean")
    se0, se1 = a0.get("z_se"), a1.get("z_se")
    n0, n1 = int(a0.get("n_sets_with_z", 0) or 0), int(a1.get("n_sets_with_z", 0) or 0)
    z_shift = (float(z1_m - z0_m) if (z0_m is not None and z1_m is not None) else None)
    unpaired_se = (float(math.hypot(se0, se1)) if (se0 is not None and se1 is not None) else None)
    if diffs:
        d = np.asarray(diffs, dtype=np.float64)
        paired_z_shift = float(d.mean())
        paired_z_shift_se = (float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) >= 2 else None)
        n_paired = int(len(d))
    else:
        paired_z_shift = paired_z_shift_se = None
        n_paired = 0
    max_n = max(n0, n1)
    use_paired = (paired_z_shift_se is not None and max_n > 0 and n_paired >= 0.9 * max_n)
    z_shift_se = paired_z_shift_se if use_paired else unpaired_se
    return dict(
        z_shift=z_shift,
        z_shift_se=z_shift_se,
        z_shift_se_kind=("paired" if use_paired else ("unpaired" if unpaired_se is not None else None)),
        paired_z_shift=paired_z_shift,
        paired_z_shift_se=paired_z_shift_se,
        unpaired_se=unpaired_se,
        n_paired=n_paired,
    )


def _run_design(pool: Pool, key: str, k: int, n_sets: int, s0: int = 0, arms_override=None) -> dict:
    t0 = time.time()
    arms = arms_override if arms_override is not None else ARMS[k]
    jobs = [(key, k, s, arms) for s in range(s0, s0 + n_sets)]
    rows = pool.map(_run_set, jobs, chunksize=1)
    errs = [r["error"] for r in rows if "error" in r]
    good = [r for r in rows if "error" not in r]
    info = good[0]["info"] if good else {}
    arm_summaries = {nm: _summarise_arm(good, nm) for nm, _ in arms}
    spec = DESIGNS[key]
    rec = dict(
        design=key,
        label=spec["label"],
        dataset=spec["dataset"],
        data_type=spec["data_type"],
        null_type=spec["null_type"],
        null_limits=spec["null_limits"],
        gated=bool(spec["gated"]),
        k=k,
        first_set=s0,
        n_sets_requested=n_sets,
        n_targets=spec["n_targets"],
        M=info.get("M"),
        L=info.get("L"),
        valid_share=(float(np.mean([r["info"]["valid_share"] for r in good])) if good else None),
        n_errors=len(errs),
        errors=errs[:3],
        arms=arm_summaries,
        seconds=round(time.time() - t0, 2),
    )
    if len(arms) == 2:
        rec["shift"] = _paired_shift(
            good, arms[0][0], arms[1][0], arm_summaries[arms[0][0]], arm_summaries[arms[1][0]]
        )
        # Store direction summary directly from the loosened arm (index 1)
        la = arm_summaries[arms[1][0]]
        rec["direction"] = dict(
            base_arm=arms[0][0],
            loose_arm=arms[1][0],
            eff=la.get("eff"),
            at_tol=la.get("at_tol"),
            n_tol_twin_cols=la.get("n_tol_twin_cols"),
            mean_signed_maf_diff_tol=la.get("mean_signed_maf_diff_tol"),
            mean_target_maf_tol=la.get("mean_target_maf_tol"),
            mean_twin_maf_tol=la.get("mean_twin_maf_tol"),
            mean_signed_maf_diff_eff=la.get("mean_signed_maf_diff_eff"),
            z_shift=rec["shift"]["z_shift"],
            z_shift_se=rec["shift"]["z_shift_se"],
        )
    return rec


# =======================================================================================
# Section 1: Dataset summaries
# =======================================================================================
def _summarise_one_dataset(name: str, ds_key: str, X: np.ndarray, min_maf: float | None = None, notes: dict | None = None) -> dict:
    try:
        ds = _make_ds(ds_key, X, min_maf_override=min_maf)
        valid = np.asarray(ds.col_valid) != 0
        f = np.asarray(ds.col_freq, dtype=np.float64)
        maf = np.minimum(f, 1.0 - f)
        vmaf = maf[valid]
        qs = (
            {
                "min": float(vmaf.min()),
                "q10": float(np.quantile(vmaf, 0.10)),
                "q25": float(np.quantile(vmaf, 0.25)),
                "q50": float(np.quantile(vmaf, 0.50)),
                "q75": float(np.quantile(vmaf, 0.75)),
                "q90": float(np.quantile(vmaf, 0.90)),
                "max": float(vmaf.max()),
            }
            if vmaf.size
            else None
        )
        dr = ds.duplicate_report()
        return dict(
            name=name,
            M=int(ds.M),
            L=int(ds.L),
            encoding=BASE_DATASETS[ds_key]["encoding"],
            min_maf=float(BASE_DATASETS[ds_key]["min_maf"] if min_maf is None else min_maf),
            n_valid=int(valid.sum()),
            valid_share=float(valid.mean()),
            maf_quantiles=qs,
            duplicate_report=dict(
                duplicate_fraction=float(dr.duplicate_fraction),
                n_unique=int(dr.n_unique),
                n_samples=int(dr.n_samples),
                max_copies=int(dr.max_copies),
                level=str(dr.level),
            ),
            notes=notes or {},
        )
    except Exception as e:  # noqa: BLE001
        return dict(name=name, error=repr(e), notes=notes or {})


def build_dataset_summaries() -> list[dict]:
    out = []
    ns = RAW["nextstrain"]
    out.append(_summarise_one_dataset("sarscov2_rbd_nt", "sarscov2_rbd_nt", ns["rbd_nt"],
                                      notes={"n_clades": ns["n_clades"], "n_lineages": ns["n_lineages"]}))
    out.append(_summarise_one_dataset("sarscov2_rbd_aa", "sarscov2_rbd_aa", ns["rbd_aa"],
                                      notes={"n_clades": ns["n_clades"], "n_lineages": ns["n_lineages"]}))
    out.append(_summarise_one_dataset("sarscov2_orf8_nt", "sarscov2_orf8_nt", ns["orf8_nt"],
                                      notes={"n_clades": ns["n_clades"], "n_lineages": ns["n_lineages"]}))
    if ns["nt_phylo_reps"]:
        out.append(_summarise_one_dataset("sarscov2_rbd_nt_phylo_rep1", "sarscov2_rbd_nt_phylo", ns["nt_phylo_reps"][0],
                                          notes=ns["phylo_meta"]))
    if ns["aa_phylo_reps"]:
        out.append(_summarise_one_dataset("sarscov2_rbd_aa_phylo_rep1", "sarscov2_rbd_aa_phylo", ns["aa_phylo_reps"][0],
                                          notes=ns["phylo_meta"]))

    st = RAW["starr"]
    for nm in ("lib1", "lib2", "bin4"):
        out.append(_summarise_one_dataset(f"starr_rbd_{nm}", f"starr_rbd_{nm}", st[nm],
                                          notes=st["meta"].get(nm, {})))

    pf = RAW["pf7"]
    for nm in ("csp_aa", "csp_nt", "pfcrt_aa", "pfcrt_nt"):
        out.append(_summarise_one_dataset(f"pf7_{nm}", f"pf7_{nm}", pf[nm],
                                          notes={"n_populations": pf[f"{nm}_n_pops"]}))

    mt = RAW["mtb"]
    out.append(_summarise_one_dataset("mtb_rpoB", "mtb_rpoB", mt["rpoB"],
                                      notes={"n_lineages": mt["n_lineages"], "n_sites": mt["n_sites"]}))
    out.append(_summarise_one_dataset("mtb_katG", "mtb_katG", mt["katG"],
                                      notes={"n_lineages": mt["n_lineages"], "n_sites": mt["n_sites"]}))
    out.append(_summarise_one_dataset("mtb_katG_maf0.005", "mtb_katG", mt["katG"], min_maf=0.005,
                                      notes={"n_lineages": mt["n_lineages"], "n_sites": mt["n_sites"],
                                             "purpose": "sensitivity summary at higher min_maf"}))
    return out


# =======================================================================================
# Section 3, 4, 5, 6: Survey, Null calibration, Confirmation, Direction, Conclusions
# =======================================================================================
def _cannot_test_reason(ds_summary: dict | None, k: int, eff: float, used: float, found: float, n_err: int) -> str:
    if n_err:
        return "design errored during survey"
    if ds_summary and ds_summary.get("maf_quantiles"):
        mq = ds_summary["maf_quantiles"]
        if (mq["max"] - mq["min"]) <= MAF_TOL:
            return f"narrow MAF span ({mq['min']:.3f}..{mq['max']:.3f}, range {mq['max'] - mq['min']:.3f} <= {MAF_TOL:.2f})"
    if ds_summary and ds_summary.get("n_valid", 0) < max(2 * k, 10):
        return f"too few valid columns ({ds_summary.get('n_valid', 0)})"
    if used < 1.0 or found <= 0:
        return f"too few used targets at k={k} (mean found={found:.2f}, used={used:.2f} < 1.0)"
    return f"effective tolerance share {eff:.3f} < {TESTABLE_MIN:.2f}"


def run_survey(pool: Pool, args, ds_map: dict[str, dict]) -> list[dict]:
    n = 4 if args.quick else args.survey_sets
    out = []
    for key in DESIGNS:
        r2 = _run_design(pool, key, 2, n, arms_override=(("k2_tail", TAIL_K2),))
        r3 = _run_design(pool, key, 3, n, arms_override=(("defaults", None),))
        a2 = r2["arms"]["k2_tail"]
        a3 = r3["arms"]["defaults"]
        ds_sum = ds_map.get(DESIGNS[key]["dataset"])
        if ds_sum is None and DESIGNS[key]["dataset"].endswith("_phylo"):
            ds_sum = ds_map.get(DESIGNS[key]["dataset"] + "_rep1")
        t2 = bool(a2.get("eff", 0.0) >= TESTABLE_MIN and a2.get("used", 0.0) >= 1.0 and r2["n_errors"] == 0)
        t3 = bool(a3.get("eff", 0.0) >= TESTABLE_MIN and a3.get("used", 0.0) >= 1.0 and r3["n_errors"] == 0)
        reason_k2 = None if t2 else _cannot_test_reason(ds_sum, 2, a2.get("eff", 0.0), a2.get("used", 0.0), a2.get("found", 0.0), r2["n_errors"])
        reason_k3 = None if t3 else _cannot_test_reason(ds_sum, 3, a3.get("eff", 0.0), a3.get("used", 0.0), a3.get("found", 0.0), r3["n_errors"])
        rec = dict(
            design=key,
            label=DESIGNS[key]["label"],
            dataset=DESIGNS[key]["dataset"],
            data_type=DESIGNS[key]["data_type"],
            gated=DESIGNS[key]["gated"],
            M=r2.get("M") or r3.get("M"),
            L=r2.get("L") or r3.get("L"),
            valid_share=r2.get("valid_share"),
            k2=dict(found=a2.get("found", 0.0), at_tol=a2.get("at_tol", 0.0), eff=a2.get("eff", 0.0), used=a2.get("used", 0.0), testable=t2, reason=reason_k2),
            k3=dict(found=a3.get("found", 0.0), at_tol=a3.get("at_tol", 0.0), eff=a3.get("eff", 0.0), used=a3.get("used", 0.0), testable=t3, reason=reason_k3),
            testable_k2=t2,
            testable_k3=t3,
            testable_any=bool(t2 or t3),
            n_errors=r2["n_errors"] + r3["n_errors"],
            errors=(r2["errors"] + r3["errors"])[:3],
            seconds=round(r2["seconds"] + r3["seconds"], 2),
        )
        out.append(rec)
        log(
            f"[survey] {key:28s} k2: fnd {rec['k2']['found']:.2f} eff {rec['k2']['eff']:.3f} ({'OK' if t2 else 'NO'}) "
            f"| k3: fnd {rec['k3']['found']:.2f} eff {rec['k3']['eff']:.3f} ({'OK' if t3 else 'NO'}) ({rec['seconds']} s)"
        )
    return out


def run_nulls(pool: Pool, args, surv: list[dict]) -> list[dict]:
    n = args.quick_sets if args.quick else args.n_sets
    out = []
    for srec in surv:
        if not srec["testable_any"]:
            continue
        key = srec["design"]
        for k in (2, 3):
            rec = _run_design(pool, key, k, n, s0=0)
            rec["testable_at_k"] = bool(srec[f"testable_k{k}"])
            out.append(rec)
            a0, a1 = (rec["arms"][nm] for nm, _ in ARMS[k])
            zs = rec.get("shift", {}).get("z_shift")
            zs_s = f"{zs:+.3f}" if zs is not None else "n/a"
            log(
                f"[null]   {key:28s} k={k} {ARMS[k][0][0]} z {a0.get('z_mean') if a0.get('z_mean') is not None else float('nan'):+.3f} "
                f"rej {a0.get('rej')}/{a0.get('n_sets_with_z')} {a0.get('status')} "
                f"| {ARMS[k][1][0]} z {a1.get('z_mean') if a1.get('z_mean') is not None else float('nan'):+.3f} "
                f"rej {a1.get('rej')}/{a1.get('n_sets_with_z')} {a1.get('status')} dz={zs_s} ({rec['seconds']} s)"
            )
    return out


def run_confirmations(pool: Pool, args, nulls: list[dict]) -> list[dict]:
    n = args.quick_confirm if args.quick else args.n_confirm
    out = []
    for r in nulls:
        if not r["gated"] or not r["testable_at_k"]:
            continue
        if all(a.get("gate", False) for a in r["arms"].values()):
            continue
        k = r["k"]
        rec = _run_design(pool, r["design"], k, n, s0=CONFIRM_S0)
        rec["testable_at_k"] = True
        rec["replaces_initial"] = True
        out.append(rec)
        a0, a1 = (rec["arms"][nm] for nm, _ in ARMS[k])
        zs = rec.get("shift", {}).get("z_shift")
        zs_s = f"{zs:+.3f}" if zs is not None else "n/a"
        log(
            f"[conf]   {r['design']:28s} k={k} {ARMS[k][0][0]} z {a0.get('z_mean') if a0.get('z_mean') is not None else float('nan'):+.3f} "
            f"rej {a0.get('rej')}/{a0.get('n_sets_with_z')} {a0.get('status')} "
            f"| {ARMS[k][1][0]} z {a1.get('z_mean') if a1.get('z_mean') is not None else float('nan'):+.3f} "
            f"rej {a1.get('rej')}/{a1.get('n_sets_with_z')} {a1.get('status')} dz={zs_s} ({rec['seconds']} s)"
        )
    return out


def build_decisive(nulls: list[dict], confirms: list[dict]) -> list[dict]:
    cmap = {(r["design"], r["k"]): r for r in confirms}
    out = []
    for r in nulls:
        key = (r["design"], r["k"])
        if key in cmap:
            d = dict(cmap[key])
            d["source"] = "confirm"
        else:
            d = dict(r)
            d["source"] = "initial"
        out.append(d)
    return out


def build_direction(decisive: list[dict]) -> dict:
    rows = []
    for r in decisive:
        if not r["gated"] or not r["testable_at_k"]:
            continue
        dr = r.get("direction") or {}
        d_tol = dr.get("mean_signed_maf_diff_tol")
        zs = dr.get("z_shift")
        zse = dr.get("z_shift_se")
        sign_match = None
        if d_tol is not None and zs is not None and d_tol != 0 and zs != 0:
            sign_match = bool((d_tol > 0) == (zs > 0))
        sig_shift = bool(zs is not None and zse is not None and zse > 0 and abs(zs) > 2.0 * zse)
        rows.append(dict(
            design=r["design"],
            label=r["label"],
            data_type=r["data_type"],
            null_type=r["null_type"],
            source=r["source"],
            k=r["k"],
            eff=dr.get("eff"),
            n_tol_twin_cols=dr.get("n_tol_twin_cols"),
            mean_target_maf_tol=dr.get("mean_target_maf_tol"),
            mean_twin_maf_tol=dr.get("mean_twin_maf_tol"),
            mean_signed_maf_diff_tol=d_tol,
            mean_signed_maf_diff_eff=dr.get("mean_signed_maf_diff_eff"),
            z_shift=zs,
            z_shift_se=zse,
            sig_shift=sig_shift,
            sign_match=sign_match,
        ))

    def _stats_sub(sub: list[dict]) -> dict:
        valid = [x for x in sub if x["sign_match"] is not None]
        n_match = sum(1 for x in valid if x["sign_match"])
        out = dict(n=len(valid), n_match=n_match)
        if len(valid) >= 3:
            xs = np.array([x["mean_signed_maf_diff_tol"] for x in valid], float)
            ys = np.array([x["z_shift"] for x in valid], float)
            if np.std(xs) > 0 and np.std(ys) > 0:
                pr, pp = stats.pearsonr(xs, ys)
                sr, sp = stats.spearmanr(xs, ys)
                out.update(pearson_r=float(pr), pearson_p=float(pp), spearman_r=float(sr), spearman_p=float(sp))
        return out

    return dict(
        rows=rows,
        overall=_stats_sub(rows),
        k2=_stats_sub([x for x in rows if x["k"] == 2]),
        k3=_stats_sub([x for x in rows if x["k"] == 3]),
        sig_only=_stats_sub([x for x in rows if x["sig_shift"]]),
    )


def build_conclusions(surv: list[dict], decisive: list[dict], direction: dict) -> dict:
    # 6a: k=3 defaults on testable gated nulls
    k3_gated = [r for r in decisive if r["k"] == 3 and r["gated"] and r["testable_at_k"]]
    k3_high = [r["design"] for r in k3_gated if r["arms"]["defaults"].get("status") == "high"]
    k3_low = [r["design"] for r in k3_gated if r["arms"]["defaults"].get("status") == "low"]
    k3_within = [r["design"] for r in k3_gated if r["arms"]["defaults"].get("status") == "within"]

    # 6b: k=2 tail on testable gated nulls
    k2_gated = [r for r in decisive if r["k"] == 2 and r["gated"] and r["testable_at_k"]]
    k2_by_status = {"high": [], "low": [], "within": [], "other": []}
    k2_by_type: dict[str, dict[str, int]] = {}
    for r in k2_gated:
        st = r["arms"]["k2_tail"].get("status", "other")
        k2_by_status.setdefault(st, []).append(r["design"])
        dt = r["data_type"]
        bucket = k2_by_type.setdefault(dt, {"high": 0, "low": 0, "within": 0, "pos_shift": 0, "neg_shift": 0})
        if st in bucket:
            bucket[st] += 1
        zs = (r.get("shift") or {}).get("z_shift")
        if zs is not None:
            if zs > 0:
                bucket["pos_shift"] += 1
            elif zs < 0:
                bucket["neg_shift"] += 1

    # 6c: direction summary
    dir_rows = direction["rows"]
    shift_by_k = {}
    for kv in (2, 3):
        vals = [x["z_shift"] for x in dir_rows if x["k"] == kv and x["z_shift"] is not None]
        shift_by_k[str(kv)] = dict(n=len(vals), n_pos=sum(v > 0 for v in vals), n_neg=sum(v < 0 for v in vals),
                                   mean_shift=(float(np.mean(vals)) if vals else None))
    shift_by_type = {}
    for dt in sorted({x["data_type"] for x in dir_rows}):
        vals = [x["z_shift"] for x in dir_rows if x["data_type"] == dt and x["z_shift"] is not None]
        shift_by_type[dt] = dict(n=len(vals), n_pos=sum(v > 0 for v in vals), n_neg=sum(v < 0 for v in vals),
                                 mean_shift=(float(np.mean(vals)) if vals else None))

    # 6d: untestable designs
    untest_both = [
        dict(design=s["design"], k2_reason=s["k2"]["reason"], k3_reason=s["k3"]["reason"])
        for s in surv if not s["testable_any"]
    ]
    untest_k3_only = [
        dict(design=s["design"], k3_reason=s["k3"]["reason"])
        for s in surv if s["testable_k2"] and not s["testable_k3"]
    ]
    untest_k2_only = [
        dict(design=s["design"], k2_reason=s["k2"]["reason"])
        for s in surv if s["testable_k3"] and not s["testable_k2"]
    ]

    return dict(
        q6a_k3_defaults=dict(n_tested=len(k3_gated), high=k3_high, low=k3_low, within=k3_within,
                             any_high=bool(k3_high)),
        q6b_k2_tail=dict(n_tested=len(k2_gated), by_status=k2_by_status, by_data_type=k2_by_type),
        q6c_direction=dict(overall=direction["overall"], k2=direction["k2"], k3=direction["k3"],
                           sig_only=direction["sig_only"], shift_by_k=shift_by_k, shift_by_type=shift_by_type),
        q6d_untestable=dict(neither=untest_both, k3_only=untest_k3_only, k2_only=untest_k2_only),
    )


# =======================================================================================
# Markdown renderer (reads ONLY from JSON dict)
# =======================================================================================
def _fmt(v, digits=3) -> str:
    if v is None:
        return "n/a"
    return f"{v:.{digits}f}"


def _fmts(v, digits=3) -> str:
    if v is None:
        return "n/a"
    return f"{v:+.{digits}f}"


def render_md(data: dict) -> str:
    prov = data["provenance"]
    cfg = data["config"]
    lines = [
        f"# External pathogen & DMS validation of twin MAF-tolerance widening ({'quick' if cfg['quick'] else 'full'})",
        "",
        f"- Commit: `{prov['git_commit']}`",
        f"- Seed: `{cfg['seed']}`, `maf_tol = {cfg['maf_tol']}`, testable threshold `eff >= {cfg['testable_min']}`",
        f"- Survey sets: `{cfg['survey_sets']}`, initial calibration sets: `{cfg['n_sets']}`, confirmation sets: `{cfg['n_confirm']}` (from set index `{cfg['confirm_s0']}`)",
        f"- Total wall time: `{data.get('total_seconds')} s`",
        "",
        "## 1. Datasets, encodings, MAF spectrum, and duplicates",
        "",
        "| Dataset | M | L | min_maf | Valid cols (share) | MAF min / q25 / med / q75 / max | Dup share (unique) | Notes |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ]
    for ds in data["dataset_summaries"]:
        if "error" in ds:
            lines.append(f"| `{ds['name']}` | ERR | | | | | | `{ds['error']}` |")
            continue
        mq = ds.get("maf_quantiles")
        mqs = (f"{mq['min']:.3f} / {mq['q25']:.3f} / {mq['q50']:.3f} / {mq['q75']:.3f} / {mq['max']:.3f}"
               if mq else "none")
        dr = ds["duplicate_report"]
        nt = ds.get("notes", {})
        note_parts = []
        for nk in ("n_clades", "n_lineages", "n_populations", "n_sites", "dispersion", "rbd_rate_ratio", "n_tips"):
            if nk in nt and nt[nk] is not None:
                val = f"{nt[nk]:.3f}" if isinstance(nt[nk], float) else str(nt[nk])
                note_parts.append(f"{nk}={val}")
        lines.append(
            f"| `{ds['name']}` | {ds['M']} | {ds['L']} | {ds['min_maf']:.3f} | "
            f"{ds['n_valid']} ({ds['valid_share']:.3f}) | {mqs} | "
            f"{dr['duplicate_fraction']:.3f} ({dr['n_unique']}) | {', '.join(note_parts)} |"
        )

    lines += [
        "",
        "## 2. Null constructions and limits",
        "",
        "| Design | Data type | Null type | Gated | Limits |",
        "|---|---|---|---|---|",
    ]
    for d in data["designs_meta"]:
        lines.append(f"| `{d['key']}` | {d['data_type']} | {d['null_type']} | {'yes' if d['gated'] else 'no'} | {d['null_limits']} |")

    lines += [
        "",
        "## 3. Survey (effective tolerance share >= 0.05 required to test)",
        "",
        "| Design | M | L | k=2 found | k=2 used | k=2 eff | k=2 | k=3 found | k=3 used | k=3 eff | k=3 | Note |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---|",
    ]
    for s in data["survey"]:
        note = ""
        if s["n_errors"]:
            note = f"ERR: {s['errors'][0]}"
        elif not s["testable_any"]:
            note = s["k2"]["reason"]
        elif not s["testable_k3"]:
            note = f"k=3: {s['k3']['reason']}"
        elif not s["testable_k2"]:
            note = f"k=2: {s['k2']['reason']}"
        lines.append(
            f"| `{s['design']}` | {s['M']} | {s['L']} | "
            f"{s['k2']['found']:.2f} | {s['k2']['used']:.1f} | {s['k2']['eff']:.3f} | {'TEST' if s['testable_k2'] else 'cannot test'} | "
            f"{s['k3']['found']:.2f} | {s['k3']['used']:.1f} | {s['k3']['eff']:.3f} | {'TEST' if s['testable_k3'] else 'cannot test'} | {note} |"
        )

    lines += [
        "",
        "## 4. Null calibration (decisive runs; gate: |z_mean| <= 0.15 AND rej inside exact binom 95%)",
        "",
        "| Design | k | Src | Testable@k | Arm | n | Found (0 / 1-3 / 4-7 / 8) | Eff | z_mean | z_sd | Rej [lo,hi] | Status | Shift (loose-base) |",
        "|---|---:|---|---|---|---|---|---:|---:|---:|---|---|---:|",
    ]
    for r in data["decisive"]:
        k = r["k"]
        arm_order = ("defaults", "k2_tail") if k == 2 else ("shift_only", "defaults")
        sh = r.get("shift") or {}
        dz_str = f"{_fmts(sh.get('z_shift'))} ± {_fmt(sh.get('z_shift_se'))}" if sh.get("z_shift") is not None else "n/a"
        for idx, anm in enumerate(arm_order):
            a = r["arms"].get(anm, {})
            if a.get("n_sets", 0) == 0:
                lines.append(f"| `{r['design']}` | {k} | {r['source']} | {'yes' if r['testable_at_k'] else 'no'} | `{anm}` | 0 | ERR | | | | | ERR | {dz_str if idx == 1 else ''} |")
                continue
            bstr = f"{a['found']:.2f} ({a['b0']:.2f}/{a['b1_3']:.2f}/{a['b4_7']:.2f}/{a['b8']:.2f})"
            b95 = f"[{a['binom95'][0]},{a['binom95'][1]}]" if a.get("binom95") else "n/a"
            rej_s = f"{a['rej']}/{a['n_sets_with_z']} {b95}" if a.get("rej") is not None else "n/a"
            lines.append(
                f"| `{r['design']}` | {k} | {r['source']} | {'yes' if r['testable_at_k'] else 'no'} | `{anm}` | "
                f"{a['n_sets_with_z']} | {bstr} | {a['eff']:.3f} | {_fmts(a.get('z_mean'))} | {_fmt(a.get('z_sd'))} | "
                f"{rej_s} | **{a.get('status')}** | {dz_str if idx == 1 else ''} |"
            )

    if data["confirms"]:
        conf_keys = {(r["design"], r["k"]) for r in data["confirms"]}
        init_rows = [r for r in data["nulls"] if (r["design"], r["k"]) in conf_keys]
        lines += [
            "",
            f"### Initial `{cfg['n_sets']}`-set results that triggered `{cfg['n_confirm']}`-set confirmation ({len(data['confirms'])} gated testable pairs)",
            "",
            "| Design | k | Base arm | z_mean | Rej [lo,hi] | Status | Loose arm | z_mean | Rej [lo,hi] | Status | Shift (loose-base) |",
            "|---|---:|---|---:|---|---|---|---:|---|---|---:|",
        ]
        for r in init_rows:
            k = r["k"]
            b_nm, l_nm = ("defaults", "k2_tail") if k == 2 else ("shift_only", "defaults")
            a0, a1 = r["arms"].get(b_nm, {}), r["arms"].get(l_nm, {})
            sh = r.get("shift") or {}
            b95_0 = f"[{a0['binom95'][0]},{a0['binom95'][1]}]" if a0.get("binom95") else "n/a"
            b95_1 = f"[{a1['binom95'][0]},{a1['binom95'][1]}]" if a1.get("binom95") else "n/a"
            r0 = f"{a0['rej']}/{a0['n_sets_with_z']} {b95_0}" if a0.get("rej") is not None else "n/a"
            r1 = f"{a1['rej']}/{a1['n_sets_with_z']} {b95_1}" if a1.get("rej") is not None else "n/a"
            dz_s = f"{_fmts(sh.get('z_shift'))} ± {_fmt(sh.get('z_shift_se'))}" if sh.get("z_shift") is not None else "n/a"
            lines.append(
                f"| `{r['design']}` | {k} | `{b_nm}` | {_fmts(a0.get('z_mean'))} | {r0} | {a0.get('status')} | "
                f"`{l_nm}` | {_fmts(a1.get('z_mean'))} | {r1} | {a1.get('status')} | {dz_s} |"
            )

    lines += [
        "",
        "## 5. Direction diagnostic (twins at tolerance level: twin MAF minus target MAF)",
        "",
        "| Design | Data type | k | Eff | Tol twin-cols | Target MAF | Twin MAF | Signed MAF diff | z_shift (loose-base) | SE | Sign match |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for x in data["direction"]["rows"]:
        sm = "yes" if x["sign_match"] is True else ("no" if x["sign_match"] is False else "n/a")
        lines.append(
            f"| `{x['design']}` | {x['data_type']} | {x['k']} | {_fmt(x['eff'])} | {x['n_tol_twin_cols']} | "
            f"{_fmt(x['mean_target_maf_tol'])} | {_fmt(x['mean_twin_maf_tol'])} | "
            f"{_fmts(x['mean_signed_maf_diff_tol'], 4)} | {_fmts(x['z_shift'])} | {_fmt(x['z_shift_se'])} | {sm} |"
        )
    ds_o = data["direction"]["overall"]
    ds_k2 = data["direction"]["k2"]
    ds_k3 = data["direction"]["k3"]
    ds_sig = data["direction"]["sig_only"]
    lines += [
        "",
        f"- Sign concordance overall: `{ds_o['n_match']}/{ds_o['n']}`"
        + (f", Pearson r=`{ds_o['pearson_r']:.3f}` (p=`{ds_o['pearson_p']:.3g}`), Spearman rho=`{ds_o['spearman_r']:.3f}` (p=`{ds_o['spearman_p']:.3g}`)" if "pearson_r" in ds_o else ""),
        f"- k=2: `{ds_k2['n_match']}/{ds_k2['n']}`; k=3: `{ds_k3['n_match']}/{ds_k3['n']}`; |z_shift| > 2*SE only: `{ds_sig['n_match']}/{ds_sig['n']}`",
    ]

    c = data["conclusions"]
    qa = c["q6a_k3_defaults"]
    qb = c["q6b_k2_tail"]
    qc = c["q6c_direction"]
    qd = c["q6d_untestable"]
    lines += [
        "",
        "## 6. Conclusions",
        "",
        f"**a. k = 3 under defaults — any null design anti-conservative (`high`)?** "
        f"{'YES' if qa['any_high'] else 'NO'} ({len(qa['high'])} high, {len(qa['low'])} low, {len(qa['within'])} within out of {qa['n_tested']} tested gated null designs)."
        + (f" High: {', '.join(f'`{x}`' for x in qa['high'])}." if qa["high"] else "")
        + (f" Low: {', '.join(f'`{x}`' for x in qa['low'])}." if qa["low"] else ""),
        "",
        f"**b. k = 2 opt-in tail — reproduces HIVdb upward bias?** "
        f"Across {qb['n_tested']} tested gated null designs: high={len(qb['by_status']['high'])}, "
        f"low={len(qb['by_status']['low'])}, within={len(qb['by_status']['within'])}."
        + (f" High: {', '.join(f'`{x}`' for x in qb['by_status']['high'])}." if qb["by_status"]["high"] else "")
        + (f" Low: {', '.join(f'`{x}`' for x in qb['by_status']['low'])}." if qb["by_status"]["low"] else ""),
        "",
        "| Data type | high | low | within | +shift | -shift |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dt, b in sorted(qb["by_data_type"].items()):
        lines.append(
            f"| `{dt}` | {b['high']} | {b['low']} | {b['within']} | {b['pos_shift']} | {b['neg_shift']} |"
        )
    lines += [
        "",
        f"**c. Does direction track data type, k, or signed MAF difference?** "
        f"Signed MAF diff concordance: `{qc['overall']['n_match']}/{qc['overall']['n']}` overall "
        f"(`{qc['sig_only']['n_match']}/{qc['sig_only']['n']}` for |z_shift| > 2*SE).",
        "",
        "| Grouping | n | +shift | -shift | mean z_shift |",
        "|---|---:|---:|---:|---:|",
    ]
    for kv in ("2", "3"):
        sk = qc["shift_by_k"][kv]
        lines.append(f"| `k={kv}` | {sk['n']} | {sk['n_pos']} | {sk['n_neg']} | {_fmts(sk['mean_shift'])} |")
    for dt, st in sorted(qc["shift_by_type"].items()):
        lines.append(f"| `{dt}` | {st['n']} | {st['n_pos']} | {st['n_neg']} | {_fmts(st['mean_shift'])} |")
    lines += [
        "",
        "**d. Designs that could not test the question and why:**",
    ]
    if qd["neither"]:
        for u in qd["neither"]:
            lines.append(f"- `{u['design']}` (both k=2 and k=3): {u['k2_reason']}; k=3: {u['k3_reason']}")
    if qd["k3_only"]:
        for u in qd["k3_only"]:
            lines.append(f"- `{u['design']}` (k=3 only): {u['k3_reason']}")
    if qd["k2_only"]:
        for u in qd["k2_only"]:
            lines.append(f"- `{u['design']}` (k=2 only): {u['k2_reason']}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--md-only", action="store_true")
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 4, 8))
    ap.add_argument("--survey-sets", type=int, default=20)
    ap.add_argument("--n-sets", type=int, default=250)
    ap.add_argument("--n-confirm", type=int, default=1000)
    ap.add_argument("--quick-sets", type=int, default=10)
    ap.add_argument("--quick-confirm", type=int, default=16)
    args = ap.parse_args()

    stem = "twins_external_pathogen.quick" if args.quick else "twins_external_pathogen"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / f"{stem}.json"
    md_path = RESULTS_DIR / f"{stem}.md"

    if args.md_only:
        data = json.loads(json_path.read_text())
        md_path.write_text(render_md(data))
        log(f"rendered {md_path}")
        return 0

    t0 = time.time()
    log(f"loading data ({'quick' if args.quick else 'full'}, workers={args.workers}) ...")
    RAW["nextstrain"] = load_nextstrain(refresh=args.refresh_cache)
    RAW["starr"] = load_starr(refresh=args.refresh_cache)
    RAW["pf7"] = load_pf7(refresh=args.refresh_cache)
    RAW["mtb"] = load_mtb(refresh=args.refresh_cache)
    load_s = round(time.time() - t0, 2)
    log(f"data loaded in {load_s} s; phylo available={RAW['nextstrain']['phylo_meta'].get('available')}")

    dataset_summaries = build_dataset_summaries()
    ds_map = {r["name"]: r for r in dataset_summaries}

    with Pool(processes=max(1, args.workers)) as pool:
        surv = run_survey(pool, args, ds_map)
        nulls = run_nulls(pool, args, surv)
        confirms = run_confirmations(pool, args, nulls)

    decisive = build_decisive(nulls, confirms)
    direction = build_direction(decisive)
    conclusions = build_conclusions(surv, decisive, direction)

    payload = _jclean(dict(
        provenance=dict(
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            git_commit=_git_commit(),
            cmd=" ".join(sys.argv),
            host=socket.gethostname(),
            python=platform.python_version(),
        ),
        config=dict(
            quick=bool(args.quick),
            seed=SEED,
            maf_tol=MAF_TOL,
            testable_min=TESTABLE_MIN,
            confirm_s0=CONFIRM_S0,
            survey_sets=(4 if args.quick else args.survey_sets),
            n_sets=(args.quick_sets if args.quick else args.n_sets),
            n_confirm=(args.quick_confirm if args.quick else args.n_confirm),
            workers=int(args.workers),
            shift_only=list(SHIFT_ONLY),
            tail_k2=list(TAIL_K2),
        ),
        load_seconds=load_s,
        total_seconds=round(time.time() - t0, 2),
        dataset_summaries=dataset_summaries,
        designs_meta=[
            dict(key=k, label=v["label"], dataset=v["dataset"], data_type=v["data_type"],
                 null_type=v["null_type"], null_limits=v["null_limits"], gated=v["gated"])
            for k, v in DESIGNS.items()
        ],
        survey=surv,
        nulls=nulls,
        confirms=confirms,
        decisive=decisive,
        direction=direction,
        conclusions=conclusions,
    ))

    json_path.write_text(json.dumps(payload, indent=2))
    # Re-read from JSON to guarantee every number in .md comes from .json
    md_path.write_text(render_md(json.loads(json_path.read_text())))
    log(f"wrote {json_path} and {md_path} in {payload['total_seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
