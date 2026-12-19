#!/usr/bin/env python
"""Plan §21.7: twins MAF-tolerance loosening on externally gathered datasets (part 1).

Run from the repository root (CPU; the virtualenv is the main checkout's .venv):

    .venv/bin/python validation/twins_external.py                 # -> results/twins_external.{json,md}
    .venv/bin/python validation/twins_external.py --quick         # -> results/twins_external.quick.*
    .venv/bin/python validation/twins_external.py --only mlst     # one dataset (prefix of the design keys)
    .venv/bin/python validation/twins_external.py --md-only       # re-render the .md from the .json

Question. Under `search="staged"`, `widen="auto"` loosens the frequency (MAF) match only at
k = 3 (`(16, 2), (16, 4)` after the shift levels); at k = 2 the same loosening is opt-in
(`WIDEN_K2_TOLERANCE_TAIL`). Loosening biased the k = 2 aggregate test upward on HIVdb (plan
§20.4), was calibrated at k = 3 on HIVdb, and shifted both orders downward on simulated protein
phylogeny nulls (plan §21.6). Does the direction follow the data type or k? This script tests it
on seven public datasets gathered for the purpose (/home/oliver/data/hgsse_twins_data,
MANIFEST.md there; registry docs/VALIDATION_DATA.md §7):

  pfam_sh3_1, pfam_pdz, pfam_ww, pfam_zf_c2h2   Pfam 39.0 full alignments (protein; a
      deterministic subsample of unique match-state rows) and seed alignments with the
      Pfam seed trees (pfam_seed_trees supplied the trees)
  avgfp_sarkisyan2016                           avGFP unselected random-mutagenesis library
  pubmlst_neisseria_mlst                        Neisseria 7-locus MLST allele sets (DNA)
  1000g_phase3_chrmt                            1000 Genomes phase 3 mitochondrial genomes

Sections (each step's rule as in validation/twins_k3_exception.py, whose helpers are imported):
  data    load every dataset with a stated encoding, build its null(s), record rows, L, the
          valid-column share and the MAF spectrum.
  survey  random pre-specified targets (`selected=False`), pure defaults, `survey_sets` sets:
          the "effective" share of used targets with at least one twin outside `maf_tol` in
          some column, at k = 3 (defaults) and at k = 2 (with the opt-in tolerance tail). A
          (design, k) can test the question only if that share is >= TESTABLE_MIN.
  null    for every testable (design, k): n_sets target sets, two arms on the same targets
          and seeds. k = 2: defaults (shift only) vs `WIDEN_K2_TOLERANCE_TAIL`; k = 3:
          shift-only `((2,1),(4,1),(8,1),(16,1))` vs defaults. Per arm: twins found,
          effective share, z_rank mean / SD, 5 % rejections with the exact binomial 95 %
          range; per row the signed shift (loosened minus shift-only) and, for twins taken at a
          tolerance level, the mean signed MAF difference twin minus target.
  confirm every gated (design, k) in which either arm failed at n_sets is re-run on
          n_confirm further, disjoint sets (indices from CONFIRM_S0); rule fixed in advance.

External data are read-only; tool inputs and outputs (FastTree, IQ-TREE/AliSim) and parsed
slices go under validation/cache/twins_external/ (gitignored; --cache-dir). Fixed seeds; every
number of the write-up is read from the JSON. The phylogeny nulls are reproducible from an empty
cache: single-threaded FastTree with an explicit seed, IQ-TREE fits and AliSim on one thread with
explicit seeds (FastTreeMP with several threads gives a different tree from run to run); datasets
are built in parallel instead (--phylo-jobs). The JSON records the tool settings (meta.phylo) and
the SHA-256 of every tree and null alignment (data.<name>.info.phylo_files), so a rebuild that
drifts shows up in the comparison.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import subprocess
import sys
import time
import warnings
import zlib
from collections import Counter
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, HERE)

import hgsse  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402
import twins_k3_exception as kx  # noqa: E402  (helpers: summarise, tol_use, _draw, tables)
import msa_phylo as mp  # noqa: E402  (FastTree / AliSim runners, FASTA I/O, aa codes)

EXT = "/home/oliver/data/hgsse_twins_data"
RESULTS = os.path.join(HERE, "results")
CACHE = os.path.join(HERE, "cache", "twins_external")
SEED = 20261219
MAF_TOL = kx.MAF_TOL               # 0.1, twin_background default (maf_match="abs")
TESTABLE_MIN = kx.TESTABLE_MIN     # 0.05
CONFIRM_S0 = kx.CONFIRM_S0         # 100000
SHIFT_ONLY = kx.SHIFT_ONLY         # ((2,1),(4,1),(8,1),(16,1))
TAIL_K2 = cal.WIDEN_K2_TOLERANCE_TAIL
# widen="auto" levels at k = 3 under search="staged" (calibrate._AUTO_WIDEN_K3): needed only to
# tell which kept draws came from a tolerance level (widen_level indexes these, 1-based)
AUTO_K3 = SHIFT_ONLY + ((16.0, 2.0), (16.0, 4.0))
# arms per k: (name, widen, levels for widen_level, loosened?)
ARMS = {2: (("defaults", None, ((2.0, 1.0), (4.0, 1.0)), False),
            ("k2_tail", TAIL_K2, tuple(TAIL_K2), True)),
        3: (("shift_only", SHIFT_ONLY, SHIFT_ONLY, False),
            ("defaults", None, AUTO_K3, True))}
SURVEY_ARM = {2: "k2_tail", 3: "defaults"}
N_TARGETS = 40
N_TWINS = 8
PFAM = {"sh3_1": "PF00018", "pdz": "PF00595", "ww": "PF00397", "zf_c2h2": "PF00096"}
PFAM_ROWS = 4000                   # deterministic subsample of unique match-state rows
PFAM_CORE_GAP = 0.3                # match columns with gap fraction <= this
PFAM_ROW_GAP = 0.1                 # rows with gap fraction <= this over the core columns
MLST_LOCI = ("abcZ", "adk", "aroE", "fumC", "gdh", "pdhC", "pgm")
AVGFP_MIN_MAF = 0.01               # every avGFP position has a mutation frequency <= 0.04
N_REP = 3                          # AliSim replicates per null; set s uses replicate s % 3
PHYLO_JOBS = 6                     # trees / fits built in parallel across datasets, 1 thread each

D = {}                             # loaded data, shared with the workers by fork
_DS = {}                           # per-worker Dataset cache (fixed matrices only)


def log(msg):
    print(msg, flush=True)


def rng_for(*parts):
    return np.random.default_rng([SEED] + [zlib.crc32(str(p).encode()) for p in parts])


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                          **kw)


# =======================================================================================
# MAF spectrum of a character matrix (numpy only; no native threads before the fork)
# =======================================================================================
def spectrum(A, symbols=None):
    """Per-column minor-allele frequency as the major_minor reduction sees it: 1 - major
    symbol frequency among non-missing values, folded to <= 0.5. `symbols`: the valid
    characters of an S1 matrix (anything else is missing); integer matrices: < 0 missing."""
    A = np.asarray(A)
    if A.dtype.kind == "S":
        codes = A.view(np.uint8).astype(np.int16)
        lut = np.zeros(256, bool)
        for ch in symbols:
            lut[ord(ch)] = True
        miss = ~lut[codes]
    else:
        codes = A.astype(np.int16)
        miss = codes < 0
    L = A.shape[1]
    maf = np.zeros(L)
    mfrac = miss.mean(axis=0)
    for j in range(L):
        v = codes[~miss[:, j], j]
        if v.size == 0:
            continue
        top = np.bincount(v - v.min()).max() / v.size
        maf[j] = min(1.0 - top, top)
    var = maf > 0
    q = np.quantile(maf[var], [0.1, 0.5, 0.9]).tolist() if var.any() else [None] * 3
    return dict(L=int(L), share_constant=float(1 - var.mean()),
                share_maf_lt_001=float((maf < 0.01).mean()),
                share_maf_ge_005=float((maf >= 0.05).mean()),
                maf_variable_q10_q50_q90=q, missing_share=float(mfrac.mean()))


# =======================================================================================
# Phylogeny tools (FastTree, IQ-TREE 3 / AliSim; paths as validation/msa_phylo.py)
# =======================================================================================
def tool_ok():
    return os.access(mp.FASTTREE, os.X_OK) and os.access(mp.IQTREE, os.X_OK)


def fasttree(fa, work, args):
    """Single-threaded FastTree with an explicit seed (validation/msa_phylo.run_fasttree; the
    tree is the same run to run, unlike FastTreeMP with several threads). args e.g.
    ["-lg", "-gamma"] or ["-nt", "-gtr", "-gamma"]. Returns (tree, gamma alpha or None)."""
    return mp.run_fasttree(fa, work, log, tuple(args))


def alisim_fixed(tree, work, L, model, seed, name):
    """AliSim with a fixed model string down a given tree (as msa_phylo.py)."""
    outs, _ = mp.run_alisim(tree, work, L, model, N_REP, seed, log, name)
    return outs


def alisim_mimic(fa, tree, work, model, seed, name):
    """AliSim mimicking an alignment: IQ-TREE fits `model` on the fixed tree topology (-te)
    and simulates N_REP alignments of the same length with the fitted parameters."""
    prefix = os.path.join(work, name)
    outs = [f"{prefix}_{i + 1}.fa" for i in range(N_REP)]
    if not all(os.path.exists(o) for o in outs):
        t0 = time.time()
        run([mp.IQTREE, "-s", fa, "-te", tree, "-m", model, "--alisim", prefix,
             "--num-alignments", str(N_REP), "--seed", str(seed), "-af", "fasta",
             "-nt", str(mp.IQ_THREADS), "--redo", "-quiet", "--prefix", prefix + "_fit"],
            cwd=work)
        log(f"    AliSim (mimic {model}): {time.time() - t0:.1f} s")
    missing = [o for o in outs if not os.path.exists(o)]
    if missing:
        raise RuntimeError(f"AliSim outputs missing: {missing}")
    fitted = None
    rep = prefix + "_fit.iqtree"
    if os.path.exists(rep):
        fitted = [ln.strip() for ln in open(rep)
                  if ln.startswith(("Model of substitution", "Proportion of invariable",
                                    "Gamma shape alpha", "Total tree length"))]
    return outs, fitted


def read_sim(path, n, mask):
    B = mp.read_fasta(path, n).copy()
    B[mask] = b"-"
    return B


# =======================================================================================
# Loaders
# =======================================================================================
def _sto_rows(path):
    """(name, match-state string) per sequence of a single-block Stockholm file; match states
    are upper-case residues and '-' (insert states are lower case and '.')."""
    drop = str.maketrans("", "", "abcdefghijklmnopqrstuvwxyz.")
    with gzip.open(path, "rt") as f:
        for line in f:
            if not line or line[0] in "#/\n":
                continue
            parts = line.split()
            if len(parts) == 2:
                yield parts[0], parts[1].translate(drop)


def load_pfam_full(fam):
    acc = PFAM[fam]
    work = os.path.join(CACHE, f"pfam_{fam}_full")
    os.makedirs(work, exist_ok=True)
    npz = os.path.join(work, "clean.npz")
    if os.path.exists(npz):
        z = np.load(npz, allow_pickle=False)
        C, info = z["C"], json.loads(str(z["info"]))
    else:
        t0 = time.time()
        uniq, n_rows, n_match = {}, 0, None
        for _, s in _sto_rows(os.path.join(EXT, f"pfam_{fam}", f"{acc}.full.sto.gz")):
            n_rows += 1
            if n_match is None:
                n_match = len(s)
            elif len(s) != n_match:
                raise ValueError(f"{acc}: rows with {len(s)} != {n_match} match states")
            uniq.setdefault(s, None)
        U = list(uniq)
        A = np.frombuffer("".join(U).encode(), dtype="S1").reshape(len(U), n_match)
        gap = mp.aa_codes(A) < 0
        core = np.flatnonzero(gap.mean(axis=0) <= PFAM_CORE_GAP)
        rows = np.flatnonzero(gap[:, core].mean(axis=1) <= PFAM_ROW_GAP)
        pick = np.sort(rng_for("pfam_rows", acc).choice(rows.size, min(PFAM_ROWS, rows.size),
                                                        replace=False))
        C = np.ascontiguousarray(A[np.ix_(rows[pick], core)])
        info = dict(source=f"{acc}.full.sto.gz (Pfam 39.0)", rows_total=n_rows,
                    rows_unique_match_states=len(U), match_columns=int(n_match),
                    core_columns=int(core.size), rows_passing_gap_filter=int(rows.size),
                    rows_used=int(C.shape[0]), parse_seconds=round(time.time() - t0, 1))
        np.savez_compressed(npz, C=C, info=json.dumps(info))
    fa = os.path.join(work, "clean.fa")
    if not os.path.exists(fa):
        mp.write_fasta(fa, C)
    tree, alpha = fasttree(fa, work, ["-lg", "-gamma"])
    alpha = alpha or 1.0
    model = mp.c20_model(alpha)   # gamma before the mixture: AliSim ignores it after
    outs = alisim_fixed(tree, work, C.shape[1], model, SEED + zlib.crc32(acc.encode()) % 1000,
                        "alisim_c20")
    gap = mp.aa_codes(C) < 0
    nulls = [read_sim(o, C.shape[0], gap) for o in outs]
    info.update(tree="FastTree -lg -gamma (single-threaded, seed 314159) on the used rows",
                alpha=alpha, null_model=model, alisim_construction=mp.C20_CONSTRUCTION,
                residual_gap_share=float(gap.mean()),
                phylo_files=mp.phylo_files(tree, outs,
                                           dict(alisim_c20=SEED + zlib.crc32(acc.encode()) % 1000)))
    return dict(real=C, nulls=nulls, info=info, alpha=alpha)


def _rename_newick(nwk, names):
    """Replace leaf names by s{i} (i = row of the seed alignment)."""
    idx = {n: i for i, n in enumerate(names)}
    seen = set()

    def sub(m):
        nm = m.group(2)
        if nm not in idx:
            raise ValueError(f"tree leaf {nm!r} not in the seed alignment")
        seen.add(nm)
        return f"{m.group(1)}s{idx[nm]}"
    out = re.sub(r"([(,])([^(),:;]+)(?=:)", sub, nwk.strip())
    if len(seen) != len(names):
        raise ValueError(f"{len(names) - len(seen)} seed rows not in the tree")
    return out


def load_pfam_seed(fam, alpha):
    acc = PFAM[fam]
    work = os.path.join(CACHE, f"pfam_{fam}_seed")
    os.makedirs(work, exist_ok=True)
    # seed alignments carry no case distinction: all columns are kept except those whose
    # '#=GC seq_cons' is '.' (gap-dominated columns); '.' in a row is a gap
    rows, cons = [], None
    with gzip.open(os.path.join(EXT, f"pfam_{fam}", f"{acc}.seed.sto.gz"), "rt") as f:
        for line in f:
            if line.startswith("#=GC seq_cons"):
                cons = line.split()[-1]
            elif line.strip() and line[0] not in "#/":
                parts = line.split()
                rows.append((parts[0], parts[1].replace(".", "-")))
    names = [n for n, _ in rows]
    A = np.frombuffer("".join(s for _, s in rows).encode(), dtype="S1").reshape(len(rows), -1)
    keep = np.array([c != "." for c in cons]) if cons and len(cons) == A.shape[1] else \
        np.ones(A.shape[1], bool)
    C = np.ascontiguousarray(A[:, keep])
    tree = os.path.join(work, "seed_tree_renamed.nwk")
    if not os.path.exists(tree):
        with open(os.path.join(EXT, f"pfam_{fam}", f"{acc}.tree")) as f:
            nwk = _rename_newick(f.read(), names)
        with open(tree, "w") as g:
            g.write(nwk if nwk.endswith(";") else nwk + ";")
    model = mp.c20_model(alpha)   # gamma before the mixture: AliSim ignores it after
    outs = alisim_fixed(tree, work, C.shape[1], model, SEED + 7 + zlib.crc32(acc.encode()) % 1000,
                        "alisim_c20")
    gap = mp.aa_codes(C) < 0
    nulls = [read_sim(o, C.shape[0], gap) for o in outs]
    info = dict(source=f"{acc}.seed.sto.gz + {acc}.tree (Pfam 39.0 seed tree, branch lengths "
                       "as published)", rows_used=int(C.shape[0]), alignment_columns=int(A.shape[1]),
                columns_used=int(C.shape[1]),
                null_model=model + " (alpha from the family's full-alignment FastTree fit)",
                alisim_construction=mp.C20_CONSTRUCTION,
                residual_gap_share=float(gap.mean()),
                phylo_files=mp.phylo_files(tree, outs, dict(
                    alisim_c20=SEED + 7 + zlib.crc32(acc.encode()) % 1000)))
    return dict(real=C, nulls=nulls, info=info)


def load_avgfp():
    work = os.path.join(CACHE, "avgfp")
    os.makedirs(work, exist_ok=True)
    npz = os.path.join(work, "library.npz")
    if os.path.exists(npz):
        z = np.load(npz, allow_pickle=False)
        return dict(X=z["X"], info=json.loads(str(z["info"])))
    t0 = time.time()
    ref = "".join(ln.strip() for ln in open(os.path.join(EXT, "avgfp_sarkisyan2016",
                                                          "avGFP_reference_sequence.fa"))
                  if not ln.startswith(">"))
    L = len(ref) // 3
    pat = re.compile(r"^S([A-Z*])(\d+)([A-Z*])$")
    rows, geno = [], Counter()
    with open(os.path.join(EXT, "avgfp_sarkisyan2016", "genotypes.tsv")) as f:
        head = f.readline().rstrip("\n").split("\t")
        ia = head.index("aaMutations")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            muts = parts[ia] if ia < len(parts) else ""
            pos = []
            for m in filter(None, muts.split(":")):
                g = pat.match(m)
                if not g:
                    raise ValueError(f"unparsed mutation {m!r}")
                pos.append(int(g.group(2)))
            rows.append(pos)
            geno[muts] += 1
    X = np.zeros((len(rows), L), np.uint8)
    for i, pos in enumerate(rows):
        for p in pos:
            if p >= L:
                raise ValueError(f"position {p} >= {L}")
            X[i, p] = 1
    nm = X.sum(axis=1)
    info = dict(source="genotypes.tsv (unselected library, PacBio barcodes)",
                rows_used=int(X.shape[0]), L=int(L), unique_aa_genotypes=len(geno),
                wt_rows=int((nm == 0).sum()),
                barcodes_sharing_a_mutant_genotype=int(sum(c for g, c in geno.items()
                                                           if g and c > 1)),
                aa_mutations_per_row_mean=float(nm.mean()), aa_mutations_per_row_var=float(nm.var()),
                parse_seconds=round(time.time() - t0, 1))
    np.savez_compressed(npz, X=X, info=json.dumps(info))
    return dict(X=X, info=info)


def _read_fasta_dict(path):
    out, name, buf = {}, None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    out[name] = "".join(buf)
                name, buf = line[1:].split()[0], []
            elif line:
                buf.append(line.upper())
    if name is not None:
        out[name] = "".join(buf)
    return out


def load_mlst(locus):
    work = os.path.join(CACHE, f"mlst_{locus}")
    os.makedirs(work, exist_ok=True)
    seqs = _read_fasta_dict(os.path.join(EXT, "pubmlst_neisseria_mlst", f"{locus}.fas"))
    lens = Counter(len(s) for s in seqs.values())
    modal = lens.most_common(1)[0][0]
    keep = [s for s in seqs.values() if len(s) == modal and set(s) <= set("ACGT")]
    C = np.frombuffer("".join(keep).encode(), dtype="S1").reshape(len(keep), modal)
    fa = os.path.join(work, "clean.fa")
    if not os.path.exists(fa):
        mp.write_fasta(fa, C)
    tree, alpha = fasttree(fa, work, ["-nt", "-gtr", "-gamma"])
    outs, fitted = alisim_mimic(fa, tree, work, "GTR+F+I+G4", SEED + 11 + MLST_LOCI.index(locus),
                                "alisim_gtr")
    nulls = [read_sim(o, C.shape[0], np.zeros(C.shape, bool)) for o in outs]
    info = dict(source=f"{locus}.fas (PubMLST unique alleles)", alleles_total=len(seqs),
                modal_length=int(modal), rows_used=int(C.shape[0]),
                rows_dropped_other_length_or_ambiguous=len(seqs) - int(C.shape[0]),
                tree="FastTree -nt -gtr -gamma (single-threaded, seed 314159) on the used alleles",
                null_model="GTR+F+I+G4 fitted by IQ-TREE on the fixed FastTree topology "
                           "(AliSim mimic, one thread)", fitted=fitted,
                phylo_files=dict(mp.phylo_files(tree, outs, dict(
                    alisim_gtr=SEED + 11 + MLST_LOCI.index(locus))),
                    fitted_tree_sha256=mp.file_sha256(
                        os.path.join(work, "alisim_gtr_fit.treefile"))))
    return dict(real=C, nulls=nulls, info=info)


def load_mt():
    work = os.path.join(CACHE, "chrmt")
    os.makedirs(work, exist_ok=True)
    npz = os.path.join(work, "chrmt.npz")
    d = os.path.join(EXT, "1000g_phase3_chrmt")
    if os.path.exists(npz):
        z = np.load(npz, allow_pickle=False)
        A, pos, sp, info = z["A"], z["pos"], z["sp"], json.loads(str(z["info"]))
    else:
        panel = {}
        with open(os.path.join(d, "integrated_call_samples_v3.20130502.ALL.panel")) as f:
            f.readline()
            for line in f:
                p = line.split()
                panel[p[0]] = p[2]
        cols, pos, n_rec, n_indel = [], [], 0, 0
        with gzip.open(os.path.join(d, "ALL.chrMT.phase3_callmom-v0_4.20130502.genotypes.vcf.gz"),
                       "rt") as f:
            for line in f:
                if line.startswith("##"):
                    continue
                if line.startswith("#"):
                    samples = line.rstrip("\n").split("\t")[9:]
                    keep = np.array([s in panel for s in samples])
                    continue
                p = line.rstrip("\n").split("\t")
                n_rec += 1
                ref, alts = p[3], p[4].split(",")
                if len(ref) != 1:
                    n_indel += 1
                    continue
                alle = [ref] + [a if len(a) == 1 and a in "ACGT" else "N" for a in alts]
                gt = np.array([g.split(":")[0].strip() for g in p[9:]], dtype=object)[keep]
                col = np.array([alle[int(g)] if g.isdigit() and int(g) < len(alle) else "N"
                                for g in gt], dtype="S1")
                cols.append(col)
                pos.append(int(p[1]))
        sp = np.array([panel[s] for s, k in zip(samples, keep) if k])
        V = np.stack(cols, axis=1)
        pos = np.array(pos)
        # one column per SNV record; positions are 1-based rCRS coordinates. Duplicate
        # positions (none expected) keep the first record.
        _, first = np.unique(pos, return_index=True)
        V, pos = V[:, np.sort(first)], pos[np.sort(first)]
        # keep columns polymorphic among the panel samples (the ascertainment-corrected
        # model of the phylogeny null needs every column variable)
        poly = np.array([np.unique(c[c != b"N"]).size >= 2 for c in V.T])
        n_mono = int((~poly).sum())
        A, pos = np.ascontiguousarray(V[:, poly]), pos[poly]
        info = dict(source="ALL.chrMT.phase3_callmom-v0_4 VCF + phase 3 panel",
                    vcf_records=n_rec, records_dropped_ref_not_snv=n_indel,
                    rows_used=int(A.shape[0]), snv_positions=int(A.shape[1]),
                    snv_records_monomorphic_in_panel_dropped=n_mono,
                    genome_length=16569,
                    superpop_counts={k: int(v) for k, v in Counter(sp.tolist()).items()})
        np.savez_compressed(npz, A=A, pos=pos, sp=sp, info=json.dumps(info))
    # phylogeny null on the SNV columns: FastTree tree, IQ-TREE fits GTR+F+G4+ASC (variable
    # sites only, ascertainment-corrected) on that topology and AliSim simulates variable sites
    fa = os.path.join(work, "snv.fa")
    if not os.path.exists(fa):
        mp.write_fasta(fa, np.where(A == b"N", b"-", A))
    tree, _ = fasttree(fa, work, ["-nt", "-gtr", "-gamma"])
    # AliSim with +ASC aborts on these data (AliSimulator::estimateLengthRatio, IQ-TREE 3.1.4),
    # so the conditioning on variable sites is done by rejection: (1) IQ-TREE fits
    # GTR+F+G4+ASC on the fixed topology; (2) AliSim simulates 2 x 16,569 sites with the fitted
    # parameters (no ASC) down the fitted tree; (3) the first n_snv simulated columns that are
    # variable are kept, in order, and placed at the real SNV positions.
    prefix = os.path.join(work, "fit_asc")
    if not os.path.exists(prefix + ".iqtree"):
        t0 = time.time()
        run([mp.IQTREE, "-s", fa, "-te", tree, "-m", "GTR+F+G4+ASC", "-nt", str(mp.IQ_THREADS),
             "--seed", str(SEED + 20), "--redo", "-quiet", "--prefix", prefix], cwd=work)
        log(f"    IQ-TREE fit GTR+F+G4+ASC: {time.time() - t0:.1f} s")
    rep = open(prefix + ".iqtree").read()
    rates = [float(re.search(rf"{x}: ([0-9.eE+-]+)", rep).group(1))
             for x in ("A-C", "A-G", "A-T", "C-G", "C-T")]
    pis = [float(re.search(rf"pi\({x}\) = ([0-9.eE+-]+)", rep).group(1)) for x in "ACGT"]
    alpha = float(re.search(r"Gamma shape alpha: ([0-9.eE+-]+)", rep).group(1))
    model = (f"GTR{{{','.join(f'{r:.4f}' for r in rates)}}}+F{{{'/'.join(f'{p:.4f}' for p in pis)}}}"
             f"+G4{{{alpha:.4f}}}")
    Lsim = 2 * 16569
    outs = alisim_fixed(prefix + ".treefile", work, Lsim, model, SEED + 21, "alisim_fitted")
    miss = A == b"N"
    nulls, var_frac = [], []
    for o in outs:
        B = mp.read_fasta(o, A.shape[0])
        var = np.array([np.unique(c).size >= 2 for c in B.T])
        var_frac.append(float(var.mean()))
        if var.sum() < A.shape[1]:
            raise RuntimeError(f"{o}: {var.sum()} variable simulated columns < {A.shape[1]}")
        V = B[:, np.flatnonzero(var)[:A.shape[1]]]
        nulls.append(np.where(miss, b"N", V))
    info.update(tree="FastTree -nt -gtr -gamma (single-threaded, seed 314159) on the SNV columns",
                phylo_files=dict(mp.phylo_files(tree, outs, dict(fit_asc=SEED + 20,
                                                                 alisim_fitted=SEED + 21)),
                                 fitted_tree_sha256=mp.file_sha256(prefix + ".treefile")),
                null_model="GTR+F+G4+ASC fitted by IQ-TREE on the fixed FastTree topology; "
                           f"AliSim {model} down the fitted tree, {Lsim} sites, first n_snv "
                           "variable columns kept (conditioning by rejection; AliSim's own +ASC "
                           "aborts on these data)",
                simulated_variable_fraction=var_frac,
                real_variable_fraction=float(A.shape[1] / 16569),
                fitted=[ln.strip() for ln in rep.splitlines()
                        if ln.startswith(("Model of substitution", "Gamma shape alpha",
                                          "Input data", "Total tree length"))])
    return dict(A=A, pos=pos, sp=sp, nulls=nulls, info=info)


# =======================================================================================
# Designs
# =======================================================================================
DESIGNS = {}


def _add(key, **kw):
    DESIGNS[key] = kw


for _f in PFAM:
    _add(f"pfam_{_f}_full_null", data=f"pfam_{_f}_full", src="null", dataset=f"pfam_{_f}",
         dtype="protein (Pfam full, deep)",
         null="AliSim LG+C20+Gamma(alpha) (spelled LG+G4{alpha}+C20) down the FastTree tree of the used rows, real gap pattern")
    _add(f"pfam_{_f}_full_real", data=f"pfam_{_f}_full", src="real", dataset=f"pfam_{_f}",
         dtype="protein (Pfam full, deep)", null=None)
    _add(f"pfam_{_f}_seed_null", data=f"pfam_{_f}_seed", src="null", dataset=f"pfam_{_f}",
         dtype="protein (Pfam seed, shallow)",
         null="AliSim LG+C20+Gamma(alpha) (spelled LG+G4{alpha}+C20) down the published Pfam seed tree, real gap pattern")
_add("avgfp_library", data="avgfp", src="real", dataset="avgfp_sarkisyan2016",
     dtype="mutagenesis library (binary mutated / WT)",
     null="unselected library as a near-null (residual: per-clone mutation-count dispersion, "
          "shared barcode genotypes)")
_add("avgfp_permuted", data="avgfp", src="perm", dataset="avgfp_sarkisyan2016",
     dtype="mutagenesis library (binary mutated / WT)",
     null="library with values permuted within each site")
for _l in MLST_LOCI:
    _add(f"mlst_{_l}_null", data=f"mlst_{_l}", src="null", dataset="pubmlst_neisseria_mlst",
         dtype="bacterial DNA (MLST alleles)",
         null="AliSim GTR+F+I+G4 (IQ-TREE fit) down the FastTree tree of the alleles")
    _add(f"mlst_{_l}_real", data=f"mlst_{_l}", src="real", dataset="pubmlst_neisseria_mlst",
         dtype="bacterial DNA (MLST alleles)", null=None)
for _mm, _cp, _sfx in ((0.05, False, ""), (0.01, False, "_maf01"), (0.05, True, "_compact")):
    _add(f"chrmt_perm_superpop{_sfx}", data="chrmt", src="perm_group", min_maf=_mm, compact=_cp,
         dataset="1000g_phase3_chrmt", dtype="human mtDNA (non-recombining)",
         null="values permuted within each site inside each super-population")
    _add(f"chrmt_phylo_null{_sfx}", data="chrmt", src="null", min_maf=_mm, compact=_cp,
         dataset="1000g_phase3_chrmt", dtype="human mtDNA (non-recombining)",
         null="AliSim (IQ-TREE GTR+F+G4+ASC fit) down the FastTree tree, variable sites "
              "only, real missing pattern")
    _add(f"chrmt_real{_sfx}", data="chrmt", src="real", min_maf=_mm, compact=_cp,
         dataset="1000g_phase3_chrmt", dtype="human mtDNA (non-recombining)", null=None)


def load_data(name):
    if name in D:
        return D[name]
    t0 = time.time()
    if name.startswith("pfam_") and name.endswith("_full"):
        D[name] = load_pfam_full(name[5:-5])
    elif name.startswith("pfam_") and name.endswith("_seed"):
        fam = name[5:-5]
        D[name] = load_pfam_seed(fam, load_data(f"pfam_{fam}_full")["alpha"])
    elif name == "avgfp":
        D[name] = load_avgfp()
    elif name.startswith("mlst_"):
        D[name] = load_mlst(name[5:])
    elif name == "chrmt":
        D[name] = load_mt()
    else:
        raise KeyError(name)
    d = D[name]
    base = d.get("real", d.get("X", d.get("A")))
    sym = mp.AA if name.startswith("pfam") else "ACGT"
    if "nulls" in d:
        d["spectrum"] = dict(real=spectrum(base, sym), null_rep1=spectrum(d["nulls"][0], sym))
    else:
        d["spectrum"] = dict(real=spectrum(base))
    d["load_seconds"] = round(time.time() - t0, 1)
    log(f"[data] {name}: {base.shape[0]} rows x {base.shape[1]} cols, "
        f"{json.dumps(d['spectrum']['real'])} ({d['load_seconds']} s)")
    return d


def load_parallel(names, jobs):
    """load_data for every name, datasets in parallel threads (each builds its phylogeny null
    with single-threaded tools, so at most `jobs` tool threads run at once). A Pfam seed waits
    for its family's full alignment (it reuses that alpha), so both go in one task."""
    groups = {}
    for nm in names:
        g = f"pfam_{nm[5:-5]}" if nm.startswith("pfam_") else nm
        groups.setdefault(g, []).append(nm)
    for g in groups.values():
        g.sort(key=lambda n: n.endswith("_seed"))
    if jobs <= 1 or len(groups) <= 1:
        for nm in names:
            load_data(nm)
        return
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(min(jobs, len(groups))) as ex:
        for f in [ex.submit(lambda g=g: [load_data(n) for n in g]) for g in groups.values()]:
            f.result()


def _permute_within(X, rng, groups=None):
    out = X.copy()
    idx_sets = [np.arange(X.shape[0])] if groups is None else [np.flatnonzero(groups == g)
                                                             for g in np.unique(groups)]
    for idx in idx_sets:
        keys = rng.random((idx.size, X.shape[1]), dtype=np.float32)
        order = np.argsort(keys, axis=0)
        out[idx] = np.take_along_axis(X[idx], order, axis=0)
    return out


def matrix(key, s, rng):
    """(matrix, from_numpy kwargs, cache key or None)."""
    p = DESIGNS[key]
    d = D[p["data"]]
    if p["data"] == "avgfp":
        kw = dict(alphabet="binary", reduction="native", min_maf=AVGFP_MIN_MAF)
        if p["src"] == "perm":
            return _permute_within(d["X"], rng), kw, None
        return d["X"], kw, (key,)
    if p["data"] == "chrmt":
        kw = dict(alphabet="DNA", reduction="major_minor", missing="major",
                  min_maf=p.get("min_maf", 0.05), compact=p.get("compact", False))
        if p["src"] == "perm_group":
            return _permute_within(d["A"], rng, d["sp"]), kw, None
        if p["src"] == "null":
            return d["nulls"][s % N_REP], kw, (key, s % N_REP)
        return d["A"], kw, (key,)
    alpha = "protein" if p["data"].startswith("pfam") else "DNA"
    kw = dict(alphabet=alpha, reduction="major_minor", missing="major", min_maf=0.05)
    if p["src"] == "null":
        return d["nulls"][s % N_REP], kw, (key, s % N_REP)
    return d["real"], kw, (key,)


def build(key, k, s):
    rng = rng_for(key, k, s)
    X, kw, ck = matrix(key, s, rng)
    ds = _DS.get(ck) if ck else None
    if ds is None:
        kw.setdefault("compact", False)
        ds = hgsse.Dataset.from_numpy(X, **kw)
        if ck:
            if _DS and next(iter(_DS))[0] != ck[0]:
                _DS.clear()
            _DS[ck] = ds
    T = kx._draw(ds, lambda r, m: kx._random_valid(ds, r, m, k), N_TARGETS, rng)
    valid = np.asarray(ds.col_valid) != 0
    info = dict(L_data=int(ds.L), M=int(ds.M), valid_share=float(valid.mean()),
                n_valid=int(valid.sum()))
    return ds, T, info


# =======================================================================================
# Measurement
# =======================================================================================
def measure(tr, ds, levels):
    rec = kx.one(tr, ds)
    f = np.asarray(ds.col_freq, np.float64)
    maf = np.minimum(f, 1.0 - f)
    tol_lv = {i + 1 for i, (_, t) in enumerate(levels or ()) if t > 1.0}
    wl = np.asarray(tr.widen_level)
    sel = tr.used & np.isin(wl, list(tol_lv)) if tol_lv else np.zeros(len(wl), bool)
    tc, tw = tr.target_columns, tr.twin_columns
    ok = (tw >= 0).all(axis=2) & sel[:, None]
    d = maf[np.where(tw >= 0, tw, 0)] - maf[tc][:, None, :]
    dsel = d[ok]                                       # (n_twins_at_tol, k)
    out = np.abs(dsel) > MAF_TOL + 1e-9
    rec.update(tol_targets=int(sel.sum()), tol_twins=int(ok.sum()),
               sd_all_sum=float(dsel.sum()), sd_all_n=int(dsel.size),
               sd_out_sum=float(dsel[out].sum()), sd_out_n=int(out.sum()),
               sd_out_pos=int((dsel[out] > 0).sum()),
               tmaf_sum=float(maf[tc[sel]].sum()), tmaf_n=int(tc[sel].size))
    return rec


def summarise(rows, arm):
    rec = kx.summarise(rows, arm)
    rr = [r[arm] for r in rows if r and arm in r]
    if not rr:
        return rec
    tot = {x: sum(r[x] for r in rr) for x in ("tol_targets", "tol_twins", "sd_all_sum",
                                               "sd_all_n", "sd_out_sum", "sd_out_n",
                                               "sd_out_pos", "tmaf_sum", "tmaf_n")}
    rec.update(tol_targets=tot["tol_targets"], tol_twins=tot["tol_twins"],
               tol_target_share=tot["tol_targets"] / max(1, sum(r["used"] for r in rr)),
               signed_maf_diff_all=(tot["sd_all_sum"] / tot["sd_all_n"]) if tot["sd_all_n"]
               else None,
               signed_maf_diff_out=(tot["sd_out_sum"] / tot["sd_out_n"]) if tot["sd_out_n"]
               else None,
               out_cols_twin_higher=(tot["sd_out_pos"] / tot["sd_out_n"]) if tot["sd_out_n"]
               else None,
               n_out_cols=tot["sd_out_n"],
               tol_target_mean_maf=(tot["tmaf_sum"] / tot["tmaf_n"]) if tot["tmaf_n"] else None)
    return rec


def run_set(job):
    key, k, s, arms = job
    warnings.simplefilter("ignore")
    try:
        ds, T, info = build(key, k, s)
    except Exception as e:  # noqa: BLE001
        return dict(error=repr(e))
    out = dict(info=info, n_targets=int(T.shape[0]))
    if T.shape[0] == 0:
        return out
    for arm, widen, levels, _ in arms:
        kk = {} if widen is None else dict(widen=widen)
        tr = kx.twins(ds, T, N_TWINS, seed=1000 * k + s, **kk)
        out[arm] = measure(tr, ds, levels)
    return out


def run_design(pool, key, k, n_sets, arms, s0=0):
    t0 = time.time()
    rows = pool.map(run_set, [(key, k, s, arms) for s in range(s0, s0 + n_sets)], chunksize=1)
    errs = [r["error"] for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    info = rows[0]["info"] if rows else {}
    p = DESIGNS[key]
    paired = {}
    if len(arms) == 2:
        # signed shift loosened minus tight, paired per set (same targets and seeds)
        lo = next(a[0] for a in arms if a[3])
        ti = next(a[0] for a in arms if not a[3])
        dd = np.array([r[lo]["z"] - r[ti]["z"] for r in rows if lo in r and ti in r], float)
        dd = dd[np.isfinite(dd)]
        if dd.size >= 2:
            paired = dict(dz_paired=float(dd.mean()),
                          dz_paired_se=float(dd.std(ddof=1) / np.sqrt(dd.size)),
                          dz_paired_n=int(dd.size))
    return dict(design=key, dataset=p["dataset"], dtype=p["dtype"], null=p["null"], **paired,
                gated=p["null"] is not None, k=k, n_targets=N_TARGETS,
                L_data=info.get("L_data"), M=info.get("M"),
                valid_share=float(np.mean([r["info"]["valid_share"] for r in rows])) if rows
                else None,
                n_valid=float(np.mean([r["info"]["n_valid"] for r in rows])) if rows else None,
                targets_per_set=float(np.mean([r["n_targets"] for r in rows])) if rows else None,
                errors=errs[:3], n_errors=len(errs),
                arms={a[0]: summarise(rows, a[0]) for a in arms}, first_set=s0,
                seconds=round(time.time() - t0, 1))


def _arm(k, name):
    return next(a for a in ARMS[k] if a[0] == name)


def survey(pool, args, keys):
    out = []
    n = args.quick_survey if args.quick else args.survey_sets
    for key in keys:
        for k in (2, 3):
            rec = run_design(pool, key, k, n, (_arm(k, SURVEY_ARM[k]),))
            a = rec["arms"][SURVEY_ARM[k]]
            rec["survey_arm"] = SURVEY_ARM[k]
            rec["testable"] = bool(a.get("eff", 0.0) >= TESTABLE_MIN)
            out.append(rec)
            log(f"[survey] {key:24s} k={k} L {rec['L_data']} valid {rec['valid_share'] or 0:.3f} "
                f"targets {rec['targets_per_set'] or 0:.1f} found {a.get('found', float('nan')):.2f} "
                f"at-tol {a.get('at_tol', 0):.3f} eff {a.get('eff', 0):.3f} -> "
                f"{'TESTABLE' if rec['testable'] else 'cannot test'} ({rec['seconds']} s)"
                f"{' ERR ' + str(rec['errors']) if rec['n_errors'] else ''}")
    return out


def _log_pair(tag, rec):
    k = rec["k"]
    a, b = (rec["arms"][x[0]] for x in ARMS[k])
    log(f"[{tag}] {rec['design']:24s} k={k} {ARMS[k][0][0]} z {a.get('z_mean', float('nan')):+.3f} "
        f"rej {a.get('rej')}/{a.get('n_sets_with_z')} found {a.get('found', 0):.2f} "
        f"{a.get('status')} | {ARMS[k][1][0]} z {b.get('z_mean', float('nan')):+.3f} rej "
        f"{b.get('rej')}/{b.get('n_sets_with_z')} found {b.get('found', 0):.2f} eff "
        f"{b.get('eff', 0):.2f} sdiff {b.get('signed_maf_diff_out')} {b.get('status')} "
        f"({rec['seconds']} s)")


def nulls(pool, args, surv):
    out = []
    n = args.quick_sets if args.quick else args.n_sets
    for r in surv:
        if not r["testable"]:
            continue
        rec = run_design(pool, r["design"], r["k"], n, ARMS[r["k"]])
        out.append(rec)
        _log_pair("null", rec)
    return out


def confirm(pool, args, nl):
    out = []
    n = args.quick_sets if args.quick else args.n_confirm
    for r in nl:
        if not r["gated"] or all(a.get("gate") for a in r["arms"].values()):
            continue
        rec = run_design(pool, r["design"], r["k"], n, ARMS[r["k"]], s0=CONFIRM_S0)
        out.append(rec)
        _log_pair("confirm", rec)
    return out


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

    def ver(cmd):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=30,
                               stdin=subprocess.DEVNULL)
            return ((p.stdout or "") + (p.stderr or "")).strip().splitlines()[0]
        except Exception:  # pragma: no cover
            return None
    return dict(git_head=git("rev-parse", "HEAD"),
                engine_tree_dirty=bool(git("status", "--porcelain", "--", "python", "src")),
                hgsse_version=hgsse.__version__, numpy=np.__version__,
                fasttree=ver([mp.FASTTREE]), iqtree=ver([mp.IQTREE, "--version"]))


def main(argv=None):
    global PHYLO_JOBS, CACHE
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default=None,
                    help="comma list of design-key prefixes (e.g. pfam_ww,mlst,chrmt,avgfp)")
    ap.add_argument("--sections", default="data,survey,null,confirm")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n-sets", type=int, default=200)
    ap.add_argument("--n-confirm", type=int, default=1000)
    ap.add_argument("--survey-sets", type=int, default=20)
    ap.add_argument("--quick-sets", type=int, default=20)
    ap.add_argument("--quick-survey", type=int, default=4)
    ap.add_argument("--md-only", action="store_true")
    ap.add_argument("--phylo-jobs", type=int, default=PHYLO_JOBS,
                    help="phylogeny nulls built in parallel across datasets on a cache miss, one "
                         "thread each (single-threaded FastTree / IQ-TREE / AliSim are "
                         "reproducible; the files do not depend on this; default %(default)s)")
    ap.add_argument("--cache-dir", default=CACHE,
                    help="tool inputs / outputs and parsed slices (default %(default)s)")
    args = ap.parse_args(argv)
    PHYLO_JOBS = args.phylo_jobs
    CACHE = os.path.abspath(args.cache_dir)
    stem = os.path.join(RESULTS, "twins_external" + (".quick" if args.quick else ""))
    if args.md_only:
        with open(stem + ".json") as f:
            write_md(json.load(f), stem + ".md")
        return
    if not tool_ok():
        raise SystemExit(f"FastTree / IQ-TREE not found at {mp.PHYLO_BIN}")
    keys = list(DESIGNS)
    if args.only:
        pre = args.only.split(",")
        keys = [k for k in keys if any(k.startswith(p) or DESIGNS[k]["dataset"] == p for p in pre)]
    secs = args.sections.split(",")
    out = {}
    if os.path.exists(stem + ".json") and args.only:
        with open(stem + ".json") as f:
            out = json.load(f)
    timing = dict(out.get("meta", {}).get("section_seconds", {}))
    T0 = time.time()
    os.makedirs(CACHE, exist_ok=True)
    # data first (subprocesses only), then fork the workers
    t0 = time.time()
    load_parallel(list(dict.fromkeys(DESIGNS[k]["data"] for k in keys)), PHYLO_JOBS)
    data = out.get("data", {})
    for nm in dict.fromkeys(DESIGNS[k]["data"] for k in keys):
        d = D[nm]
        data[nm] = dict(info=d["info"], spectrum=d["spectrum"], load_seconds=d["load_seconds"])
    out["data"] = data
    timing["data" + ("" if not args.only else f"[{args.only}]")] = round(time.time() - t0, 1)

    def merge(name, new, idkey):
        if args.only and out.get(name):
            old = {idkey(r): r for r in out[name]}
            for r in new:
                old[idkey(r)] = r
            keep = [r for r in old.values() if r["design"] in DESIGNS]
            order = {k: i for i, k in enumerate(DESIGNS)}
            new = sorted(keep, key=lambda r: (order[r["design"]], r["k"]))
        out[name] = new

    idk = lambda r: (r["design"], r["k"])  # noqa: E731
    with Pool(args.workers) as pool:
        if "survey" in secs:
            t0 = time.time()
            merge("survey", survey(pool, args, keys), idk)
            timing["survey" + ("" if not args.only else f"[{args.only}]")] = round(time.time() - t0, 1)
            _write(out, stem, args, timing, T0)
        if "null" in secs:
            t0 = time.time()
            sv = [r for r in out.get("survey", []) if r["design"] in keys]
            merge("null", nulls(pool, args, sv), idk)
            timing["null" + ("" if not args.only else f"[{args.only}]")] = round(time.time() - t0, 1)
            _write(out, stem, args, timing, T0)
        if "confirm" in secs:
            t0 = time.time()
            nl = [r for r in out.get("null", []) if r["design"] in keys]
            merge("confirm", confirm(pool, args, nl), idk)
            timing["confirm" + ("" if not args.only else f"[{args.only}]")] = round(time.time() - t0, 1)
    _write(out, stem, args, timing, T0)
    log(f"wrote {stem}.json and {stem}.md in {time.time() - T0:.1f} s")


def _write(out, stem, args, timing, T0):
    out["meta"] = dict(regime="twins_external", script="validation/twins_external.py",
                       argv=sys.argv[1:], quick=args.quick, seed=SEED, maf_tol=MAF_TOL,
                       n_targets=N_TARGETS, n_twins=N_TWINS,
                       n_sets=args.quick_sets if args.quick else args.n_sets,
                       n_confirm=args.quick_sets if args.quick else args.n_confirm,
                       confirm_first_set=CONFIRM_S0,
                       survey_sets=args.quick_survey if args.quick else args.survey_sets,
                       testable_min_effective_share=TESTABLE_MIN,
                       arms={str(k): [[a, None if w is None else [list(x) for x in w], loose]
                                      for a, w, _, loose in v] for k, v in ARMS.items()},
                       criterion="z_rank mean within +-0.15 and #(p_rank < 0.05) inside the "
                                 "exact binomial 95% range",
                       encodings=ENCODINGS, phylo=mp.phylo_settings(), phylo_jobs=PHYLO_JOBS,
                       section_seconds=timing,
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


ENCODINGS = {
    "pfam full": "Stockholm match states (upper case + '-'; insert states dropped); exact "
                 "duplicate match-state rows removed; core columns = match columns with gap "
                 f"fraction <= {PFAM_CORE_GAP}; rows with <= {PFAM_ROW_GAP:.0%} gaps over the core "
                 f"columns; a seeded random subsample of {PFAM_ROWS} of those rows; alphabet "
                 "protein, reduction major_minor, residual gaps and non-standard letters "
                 "imputed to the major residue (missing='major'), min_maf 0.05",
    "pfam seed": "all seed rows (they are the tree's leaves); the seed has no case "
                 "distinction, so all columns are kept except those whose '#=GC seq_cons' is "
                 "'.'; same reduction as the full alignments",
    "avgfp": "genotypes.tsv, one row per PacBio barcode; one binary locus per amino-acid "
             "position of the reference (1 = any non-synonymous change incl. stop, 0 = WT); "
             f"reduction native, min_maf {AVGFP_MIN_MAF} (every position has mutation frequency "
             "<= 0.04, so the default 0.05 leaves no valid column)",
    "mlst": "unique alleles of one locus at its modal length with only ACGT (alleles of that "
            "length are colinear; the rest dropped); alphabet DNA, major_minor, min_maf 0.05",
    "chrmt": "the 2,503 VCF samples in the phase 3 panel; one locus per SNV record "
             "polymorphic among them, in rCRS position order (constant positions and records "
             "with a multi-base REF left out, as the SNP matrices of the 1000 Genomes "
             "designs); allele symbols, non-SNV ALT alleles and missing calls -> missing "
             "(imputed to the major); alphabet DNA, major_minor, min_maf 0.05 (designs "
             "suffixed _maf01: 0.01; designs suffixed _compact: loci without a valid column "
             "dropped and renumbered, compact=True, as a user filtering SNPs first would do)",
    "targets": f"{N_TARGETS} random pre-specified k-tuples of valid columns per set (distinct "
               "loci, identifiable), selected=False, n_twins 8, everything else default",
}


# =======================================================================================
# Write-up (every number read from the JSON)
# =======================================================================================
_f, _pc, _rej, _ok, table = kx._f, kx._pc, kx._rej, kx._ok, kx.table


def loose_tight(r):
    k = r["k"]
    names = {a[0]: a[3] for a in ARMS[k]}
    lo = next(n for n, x in names.items() if x)
    ti = next(n for n, x in names.items() if not x)
    return r["arms"][lo], r["arms"][ti]


def final_rows(out):
    conf = {(r["design"], r["k"]): r for r in out.get("confirm", [])}
    return [conf.get((r["design"], r["k"]), r) for r in out.get("null", [])]


MIN_USED = 5   # reporting rule (added after the first full run): see degenerate()


def degenerate(r):
    """A (design, k) whose arms use fewer than MIN_USED targets per set on average: with a
    handful of targets holding one or two twins each, p_rank cannot fall below 0.05 in most
    sets, so the rejection count reads 'low' in both arms whatever the bias. Such rows are
    shown but left out of the verdict."""
    return any(a.get("used", 0) < MIN_USED for a in r["arms"].values())


def calib_row(r):
    lo, ti = loose_tight(r)
    return [r["design"], r["k"], "yes" if r["gated"] else "not gated",
            f"{_f(ti.get('found'))} / {_f(lo.get('found'))}",
            f"{_pc(ti.get('eff'))} / {_pc(lo.get('eff'))}",
            f"{_f(ti.get('z_mean'), 3, True)} / {_f(lo.get('z_mean'), 3, True)}",
            f"{_f(ti.get('z_sd'))} / {_f(lo.get('z_sd'))}",
            f"{_rej(ti)} / {_rej(lo)}",
            (f"degenerate (used {_f(ti.get('used'), 1)} / {_f(lo.get('used'), 1)} per set)"
             if degenerate(r) else f"{_ok(ti)} / {_ok(lo)}"),
            f"{_f(r.get('dz_paired'), 3, True)} ± {_f(r.get('dz_paired_se'), 3)}",
            _f(lo.get("signed_maf_diff_out"), 3, True),
            _pc(lo.get("out_cols_twin_higher")), _f(lo.get("signed_maf_diff_all"), 3, True)]


CALIB_HEAD = ["design", "k", "gated", "twins: tight / loosened", "effective share",
              "z_rank mean", "z_rank sd", "5% rej [range]", "gate",
              "Δz loosened − tight ± SE (paired)", "signed MAF diff (out-of-tol cols)",
              "out-of-tol cols with twin MAF higher", "signed MAF diff (all cols, tol-level twins)"]


def verdict(out):
    res = {}
    for k in (2, 3):
        v = dict(designs=[], loose_fail=[], tight_fail=[], anti=[], cons=[], dz=[], degenerate=[])
        for r in final_rows(out):
            if r["k"] != k or not r["gated"]:
                continue
            if degenerate(r):
                v["degenerate"].append(r["design"])
                continue
            lo, ti = loose_tight(r)
            if lo.get("eff", 0) < TESTABLE_MIN:
                continue
            v["designs"].append(r["design"])
            dz = r.get("dz_paired", np.nan)
            se = r.get("dz_paired_se")
            v["dz"].append(dict(design=r["design"], dtype=r["dtype"], dz=dz, se=se,
                                sdiff=lo.get("signed_maf_diff_out"),
                                sdiff_all=lo.get("signed_maf_diff_all"),
                                higher=lo.get("out_cols_twin_higher"),
                                sig=bool(se and abs(dz) > 2 * se)))
            if not lo.get("gate"):
                v["loose_fail"].append(f"{r['design']} ({lo.get('status')})")
                if ti.get("gate"):
                    (v["anti"] if lo.get("status") == "high" else v["cons"]).append(r["design"])
            if not ti.get("gate"):
                v["tight_fail"].append(f"{r['design']} ({ti.get('status')})")
        res[k] = v
    return res


def by_type(v):
    """Direction of the loosening shift per data type and k, and its rank correlation with
    the signed MAF difference across the gated designs."""
    from scipy import stats
    rows, corr = [], []
    for k in (2, 3):
        x = v[k]["dz"]
        for t in dict.fromkeys(d["dtype"] for d in x):
            g = [d for d in x if d["dtype"] == t]
            dz = np.array([d["dz"] for d in g], float)
            sa = [d["sdiff_all"] for d in g if d["sdiff_all"] is not None]
            hi = [d["higher"] for d in g if d["higher"] is not None]
            rows.append([k, t, len(g), _f(float(np.mean(dz)), 3, True),
                         f"{int((dz > 0).sum())} / {int((dz < 0).sum())}",
                         f"{sum(d['sig'] and d['dz'] > 0 for d in g)} / "
                         f"{sum(d['sig'] and d['dz'] < 0 for d in g)}",
                         _f(float(np.mean(sa)), 3, True) if sa else "–",
                         _pc(float(np.mean(hi))) if hi else "–"])
        for lab, key in (("signed MAF diff, all columns", "sdiff_all"),
                         ("share of out-of-tol columns with twin MAF higher", "higher")):
            pr = [(d["dz"], d[key]) for d in x if d[key] is not None and np.isfinite(d["dz"])]
            if len(pr) >= 4:
                rho, pv = stats.spearmanr([a for a, _ in pr], [b for _, b in pr])
                corr.append(f"k = {k}, Δz vs {lab}: Spearman ρ {rho:+.2f} (p {pv:.3f}, "
                            f"{len(pr)} designs)")
    txt = "### Direction by data type\n\n"
    txt += table(["k", "data type", "designs", "mean Δz", "Δz > 0 / < 0",
                  "beyond 2 SE up / down", "mean signed MAF diff (all cols)",
                  "out-of-tol cols twin higher"], rows)
    if corr:
        txt += "Rank correlation across the gated designs: " + "; ".join(corr) + ".\n\n"
    return txt


def write_md(out, path):
    m = out.get("meta", {})
    L = []
    w = L.append
    w("# Twins MAF-tolerance loosening on externally gathered datasets (part 1)\n\n")
    w(f"Generated by `validation/twins_external.py` (quick {m.get('quick')}, seed {m.get('seed')}, "
      f"commit `{((m.get('provenance') or {}).get('git_head') or '')[:9]}`). Every number below "
      "is read from the JSON. Plan §21.7. Data: `/home/oliver/data/hgsse_twins_data` "
      "(registry `docs/VALIDATION_DATA.md` §7).\n\n")
    w("Definitions as `twins_k3_exception.md`: **effective share** = share of the used targets "
      f"with at least one twin whose MAF differs from the target's by more than `maf_tol` = "
      f"{m.get('maf_tol')} in some column. A (design, k) can test the question when the "
      f"effective share of the loosened arm is at least {TESTABLE_MIN:.0%}. Gate per arm: "
      "z_rank mean within ±0.15 and the number of sets with p_rank < 0.05 inside the exact "
      "binomial 95% range. **Signed MAF diff** = mean of (twin MAF − target MAF) over the "
      "twins of used targets whose kept draw came from a tolerance level: over the columns "
      "outside `maf_tol` only, and over all columns of those twins.\n\n")
    w("## 1. Data, encodings and nulls\n\n")
    for k_, v in (m.get("encodings") or {}).items():
        w(f"- **{k_}**: {v}\n")
    w("\n")
    rows = []
    for nm, d in out.get("data", {}).items():
        sp = d["spectrum"]["real"]
        spn = d["spectrum"].get("null_rep1")
        q = sp["maf_variable_q10_q50_q90"]
        rows.append([nm, d["info"].get("rows_used"), sp["L"], _pc(sp["share_constant"]),
                     _pc(sp["share_maf_lt_001"]), _pc(sp["share_maf_ge_005"]),
                     " / ".join(_f(x, 3) for x in q), _pc(sp["missing_share"], 1),
                     (f"{_pc(spn['share_constant'])} / {_pc(spn['share_maf_ge_005'])} / "
                      f"{_f(spn['maf_variable_q10_q50_q90'][1], 3)}") if spn else "–",
                     d.get("load_seconds")])
    w(table(["data", "rows", "columns", "constant", "MAF < 0.01", "MAF ≥ 0.05",
             "MAF q10 / q50 / q90 (variable cols)", "missing", "null rep 1: constant / ≥ 0.05 / "
             "median", "load s"], rows))
    for nm, d in out.get("data", {}).items():
        info = {k_: v for k_, v in d["info"].items() if k_ not in ("fitted", "phylo_files")}
        w(f"- `{nm}`: " + "; ".join(f"{k_} {v}" for k_, v in info.items()) + "\n")
        if d["info"].get("fitted"):
            w(f"  - fitted: {'; '.join(d['info']['fitted'])}\n")
    w("\n")
    ph = m.get("phylo")
    if ph:
        w(f"**Phylogeny nulls** (reproducible from an empty cache): {ph.get('fasttree')} "
          f"(`{ph.get('fasttree_binary')}`, {ph.get('fasttree_threads')} thread, `-seed "
          f"{ph.get('fasttree_seed')}`); {ph.get('iqtree')} (fits and AliSim, "
          f"{ph.get('iqtree_threads')} thread, explicit `--seed`). SHA-256 (first 12 hex digits) "
          "of the tree and of the null alignments, full values in the JSON "
          "(`data.<name>.info.phylo_files`):\n\n")
        for nm, d in out.get("data", {}).items():
            pf = d["info"].get("phylo_files")
            if pf:
                w(f"- `{nm}`: tree {pf['tree_sha256'][:12]}"
                  + (f", fitted tree {pf['fitted_tree_sha256'][:12]}"
                     if pf.get("fitted_tree_sha256") else "")
                  + "; nulls " + ", ".join(v[:12] for v in pf["null_sha256"].values()) + "\n")
        w("\n")
    sv = out.get("survey", [])
    if sv:
        w("## 2. Survey: does loosening get used (pure defaults, random targets)\n\n")
        w(f"{m.get('survey_sets')} sets per (design, k); k = 2 with the opt-in tolerance tail, "
          "k = 3 with the defaults. valid = share of loci with a valid column.\n\n")
        w(table(["design", "k", "null", "L", "valid (n)", "targets / set", "used / set", "twins / 8",
                 "no twin", "at tol", "effective", "can test"],
                [[r["design"], r["k"], r["null"] or "not a null (real data)", r["L_data"],
                  f"{_pc(r['valid_share'], 1)} ({_f(r['n_valid'], 0)})", _f(r["targets_per_set"], 1),
                  _f(r["arms"][r["survey_arm"]].get("used"), 1),
                  _f(r["arms"][r["survey_arm"]].get("found")),
                  _pc(r["arms"][r["survey_arm"]].get("zero"), 1),
                  _pc(r["arms"][r["survey_arm"]].get("at_tol"), 1),
                  _pc(r["arms"][r["survey_arm"]].get("eff"), 1),
                  "yes" if r["testable"] else "**cannot test**"] for r in sv]))
    nl = out.get("null", [])
    if nl:
        w("## 3. Null calibration where it can be tested\n\n")
        w(f"{m.get('n_sets')} target sets per (design, k); both arms on the same targets and "
          "seeds. k = 2: defaults (shift only) / opt-in tolerance tail `WIDEN_K2_TOLERANCE_TAIL`; "
          "k = 3: shift-only `((2,1),(4,1),(8,1),(16,1))` / defaults (with the tolerance "
          "levels). Δz = mean over sets of (z_rank loosened − z_rank tight) on the same targets, "
          "± its SE. 'not gated' = real data without a null construction.\n\n")
        w(table(CALIB_HEAD, [calib_row(r) for r in nl]))
    cf = out.get("confirm", [])
    if cf:
        w("### Confirmation runs\n\n")
        w(f"Every gated (design, k) in which either arm failed at {m.get('n_sets')} sets, re-run "
          f"on {m.get('n_confirm')} further, disjoint sets (indices from "
          f"{m.get('confirm_first_set')}); rule fixed before the runs. The verdict uses these "
          "where they exist.\n\n")
        w(table(CALIB_HEAD, [calib_row(r) for r in cf]))
    if nl:
        v = verdict(out)
        w("## 4. Verdict (gated rows where the loosening is used)\n\n")
        for k, what in ((3, "k = 3 defaults (tolerance levels) against shift-only"),
                        (2, "k = 2 tolerance tail against the k = 2 defaults")):
            x = v[k]
            w(f"- **{what}**: {len(x['designs'])} designs (left out as degenerate, fewer than "
              f"{MIN_USED} used targets per set in an arm: {', '.join(x['degenerate']) or 'none'}). "
              f"Loosened arm fails in "
              f"{len(x['loose_fail'])} ({', '.join(x['loose_fail']) or 'none'}); tight arm fails "
              f"in {len(x['tight_fail'])} ({', '.join(x['tight_fail']) or 'none'}). Loosened fails "
              f"while tight passes: anti-conservative {', '.join(x['anti']) or 'none'}; "
              f"conservative {', '.join(x['cons']) or 'none'}. Δz (loosened − tight; * = beyond "
              "2 SE) and signed MAF diff: "
              + ", ".join(f"{d['design']} {_f(d['dz'], 2, True)}{'*' if d['sig'] else ''} "
                          f"(MAF {_f(d['sdiff'], 3, True)})" for d in x["dz"]) + ".\n")
        w("\n")
        w(by_type(v))
        w("The conclusion drawn from these tables is in `docs/IMPLEMENTATION_PLAN.md` §21.7.\n\n")
    w("## 5. Limits\n\n")
    w("- The phylogeny nulls (Pfam, MLST, chrMT) make sites independent given the tree; real "
      "alignments also carry contacts / co-evolution, and the simulated frequency spectrum "
      "follows the fitted model, not the real one (see the spectrum columns of §1). The Pfam "
      "full trees are FastTree trees of a 4,000-row subsample of a very deep family; the seed "
      "nulls use the published seed trees with the full-alignment Gamma shape.\n"
      "- chrMT phylogeny null: only variable sites are simulated (model fitted with an "
      "ascertainment correction, simulation conditioned on variability by rejection), and "
      "their simulated MAF spectrum is less skewed than the real one (§1). The "
      "within-super-population "
      "permutation removes all dependence inside each super-population and keeps frequency "
      "differences between them (structure), so target and twins are exchangeable only up to "
      "MAF matching.\n"
      "- avGFP: the unselected library is a near-null, not an exact one (per-clone mutation "
      "count dispersion couples all positions weakly; barcodes sharing a genotype are clones "
      "of one PCR product). The within-site permutation is an exact null.\n"
      "- MLST alleles are unique allele types, not isolates (no frequency weighting).\n"
      "- Each design is one set of data draws; the 95% binomial range admits one design in 20 "
      "outside by chance.\n")
    with open(path, "w") as f:
        f.write("".join(L))


if __name__ == "__main__":
    main()
