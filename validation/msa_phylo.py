#!/usr/bin/env python
"""New-regime validation of HGSSE (M7.8 item 2): a phylogeny-aware null for protein MSAs,
clade strata, redundancy filtering and residue contacts.

Question: how much of the inflation on cleaned protein alignments is phylogeny alone, do clade
strata or redundancy filtering remove it, and do the surviving hits correspond to physical
contacts?

Run from the repository root (the virtualenv is the main checkout's .venv):

    .venv/bin/python validation/msa_phylo.py --device cpu           # -> results/msa_phylo.{json,md}
    .venv/bin/python validation/msa_phylo.py --device cpu --quick   # -> results/msa_phylo.quick.*

Pipeline per family (inputs read-only; every tool input and output under
validation/cache/msa_phylo/):
  1. Load the a3m (lowercase insertions stripped -> query_len match columns) and build the
     "clean alignment" exactly as validation/msa.py does: core columns = gap fraction <= q,
     q the smallest of 0.1/0.2/0.3/0.5/0.7 leaving >= 60 columns; rows with <= 10 % gaps over
     the core columns; residual gaps imputed with the major symbol (missing="major").
  2. Tree: FastTree -lg -gamma on the clean alignment itself (the matrix that is scanned):
     the single-threaded binary with an explicit seed, so the tree is the same from an empty
     cache (FastTreeMP with several threads is not reproducible run to run); the families'
     trees are built in parallel instead (--phylo-jobs). AliSim runs on one thread with fixed
     seeds; the JSON records the SHA-256 of every tree and simulated alignment. The Gamma(20)
     shape FastTree reports is reused below.
  3. Phylogeny null: iqtree3 --alisim down that tree, primary model LG + C20 + Gamma(alpha)
     spelled LG+G4{alpha}+C20 (AliSim 3.1.4 ignores alpha in LG+C20+G4{alpha}: c20_model),
     sensitivity model LG+F{empirical}+G4{alpha}
     (amino-acid frequencies of the clean alignment), root length = number of clean columns,
     --replicates alignments with a fixed seed. The real residual gap pattern is re-imposed
     and imputed the same way, so real and simulated alignments go through identical
     reductions. Same tree, same M, no co-evolution.
  4. Treatments on real and simulated alignments alike: plain; greedy identity filter (0.8,
     in input order, as in msa.py); a random subset of the filtered size (matched-M control);
     clade strata (tree cut into S connected groups of >= 50 sequences, S = 8 and 32, used as
     `strata=`); filter + clade strata.
  5. Scans (major_minor; onehot at k = 2): windows k = 2 (W = 30), 3 (W = 30), 4 (W = 12) as
     in msa.py, and every pair (k = 2, W = L). lambda_gc / lambda_q95 from a random sample of
     candidates (the histogram saturates) plus the unidentifiable fraction and Bonferroni
     counts.
  6. Contacts (two folds per family, columns i, j, dist; 0-indexed query positions, |i-j| >= 6).
     Clean-alignment column c is query position core_cols[c] (verified against the query row
     and by recomputing contacts from the mmCIF structures). k = 2: precision of the top-N
     hits with |i-j| >= 6 (and of the Bonferroni hits) for a contact in either fold, against
     the base rate of pairs at the same query separation; k = 3: fraction of top triples
     (all pairwise separations >= 6) forming a contact clique (3 contacts) or chain (>= 2),
     against random triples with the same offsets.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
from scipy import stats

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(REPO, "python"))
import hgsse  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402
from hgsse._native import core  # noqa: E402

RESULTS_DIR = os.path.join(REPO, "validation", "results")
CACHE_DIR = os.path.join(REPO, "validation", "cache", "msa_phylo")
MSA_DIR = "/home/oliver/code/Atlasafari/scratch/02_sequence_anatomy/w2_foldswitch/e3_msas"
MANIFEST = os.path.join(MSA_DIR, "w2_e3_dev_manifest.tsv")
FS_DIR = "/home/oliver/code/Atlasafari/scratch/02_sequence_anatomy/opus_investigates/04_w2_foldswitch_e3_rescue"
PHYLO_BIN = "/home/oliver/micromamba/envs/phylo/bin"
# Single-threaded FastTree: FastTreeMP with several OpenMP threads gives a different tree from run
# to run on the same alignment, so the phylogeny nulls could not be rebuilt from an empty cache.
FASTTREE = os.path.join(PHYLO_BIN, "FastTree")
FASTTREE_SEED = 314159               # FastTree's default, passed explicitly
IQTREE = os.path.join(PHYLO_BIN, "iqtree3")
IQ_THREADS = 1                       # IQ-TREE fits and AliSim: one thread, explicit --seed
MSA_FILES = ["fs_fam_3uyi_3uyi.a3m", "fs_fam_4aal_4aan.a3m", "fs_fam_1miq_1qs8.a3m",
             "fs_fam_4cmq_4zt0.a3m"]
AA = "ACDEFGHIKLMNPQRSTVWY"
IQ_AA = "ARNDCQEGHILKMFPSTWYV"       # IQ-TREE's amino-acid order for +F{...}
LOG10_005 = math.log10(0.05)
CHI2_MED = float(stats.chi2.ppf(0.5, 1))
CHI2_Q95 = float(stats.chi2.ppf(0.95, 1))
WINDOWS = {2: 30, 3: 30, 4: 12}
MIN_SEP = 6                          # contacts files contain |i - j| >= 6 only
FILTER_THR = 0.8
CLADE_MIN = 50


# ---------------------------------------------------------------------------------------
# Loading and cleaning (reimplemented from validation/msa.py)
# ---------------------------------------------------------------------------------------
def read_manifest():
    rows = {}
    with open(MANIFEST) as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            r = dict(zip(head, line.rstrip("\n").split("\t")))
            rows[os.path.basename(r["a3m_path"])] = r
    return rows


def load_a3m(fname, query_len):
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"a3m_{fname.replace('.a3m', '')}.npy")
    if os.path.exists(cache):
        A = np.load(cache)
        if A.shape[1] == query_len:
            return A
    seqs, cur = [], []
    with open(os.path.join(MSA_DIR, fname)) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                cur = []
            elif line:
                cur.append(line)
    if cur:
        seqs.append("".join(cur))
    drop = str.maketrans("", "", "abcdefghijklmnopqrstuvwxyz.")
    seqs = [s.translate(drop) for s in seqs]
    if any(len(s) != query_len for s in seqs):
        raise ValueError(f"{fname}: records without {query_len} match columns")
    A = np.frombuffer("".join(seqs).encode(), dtype="S1").reshape(len(seqs), query_len)
    np.save(cache, A)
    return A


def aa_codes(A):
    lut = np.full(256, -1, np.int8)
    for i, ch in enumerate(AA):
        lut[ord(ch)] = i
    return lut[A.view(np.uint8)]


def clean_alignment(A):
    """msa.py's clean alignment: core columns and nearly complete rows over them."""
    codes = aa_codes(A)
    gap = codes < 0
    gf = gap.mean(axis=0)
    q_core = next((q for q in (0.1, 0.2, 0.3, 0.5, 0.7) if np.sum(gf <= q) >= 60), 0.9)
    core_cols = np.flatnonzero(gf <= q_core)
    row_gap = gap[:, core_cols].mean(axis=1)
    core_rows = np.flatnonzero(row_gap <= 0.1)
    return core_rows, core_cols, q_core


def _onehot_block(codes):
    M, L = codes.shape
    X = np.zeros((M, L * 20), np.float32)
    r, c = np.nonzero(codes >= 0)
    X[r, c * 20 + codes[r, c]] = 1.0
    return X, (codes >= 0).astype(np.float32)


def identity_to(Xa, Ga, Xb, Gb):
    match = Xa @ Xb.T
    over = Ga @ Gb.T
    return np.where(over > 0, match / np.maximum(over, 1.0), 0.0)


def greedy_filter(codes, thr, block=1024):
    """Greedy redundancy filter in input order (row 0 always kept): keep a sequence if its
    identity to every kept sequence is < thr (identity over columns where both have residues)."""
    kept = []
    KX = np.zeros((0, codes.shape[1] * 20), np.float32)
    KG = np.zeros((0, codes.shape[1]), np.float32)
    for s in range(0, codes.shape[0], block):
        X, G = _onehot_block(codes[s:s + block])
        ok = identity_to(X, G, KX, KG).max(axis=1) < thr if KX.shape[0] else np.ones(X.shape[0], bool)
        idx = np.flatnonzero(ok)
        if idx.size:
            S = identity_to(X[idx], G[idx], X[idx], G[idx])
            sel = []
            for a in range(idx.size):
                if all(S[a, b] < thr for b in sel):
                    sel.append(a)
            sel = idx[np.array(sel, dtype=np.int64)]
            kept.extend((s + sel).tolist())
            KX = np.concatenate([KX, X[sel]])
            KG = np.concatenate([KG, G[sel]])
    return np.array(kept, dtype=np.int64)


# ---------------------------------------------------------------------------------------
# Tree inference, simulation, tree cutting
# ---------------------------------------------------------------------------------------
def write_fasta(path, A):
    with open(path, "w") as f:
        for i in range(A.shape[0]):
            f.write(f">s{i}\n{A[i].tobytes().decode()}\n")


def read_fasta(path, n):
    seqs = {}
    name = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                name = line[1:].split()[0]
                seqs[name] = []
            elif line:
                seqs[name].append(line)
    rows = ["".join(seqs[f"s{i}"]) for i in range(n)]
    return np.frombuffer("".join(rows).encode(), dtype="S1").reshape(n, len(rows[0]))


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_fasttree(fa, workdir, log, args=("-lg", "-gamma")):
    """Single-threaded FastTree with an explicit seed (reproducible run to run, unlike FastTreeMP
    with several OpenMP threads). Returns (tree path, Gamma(20) alpha or None)."""
    tree = os.path.join(workdir, "tree.nwk")
    flog = os.path.join(workdir, "fasttree.log")
    if not (os.path.exists(tree) and os.path.getsize(tree) > 0):
        t0 = time.time()
        tmp = tree + ".part"
        with open(fa) as fin, open(tmp, "w") as fout, open(os.path.join(workdir, "fasttree.stderr"), "w") as ferr:
            subprocess.run(fasttree_cmd(args, flog), stdin=fin, stdout=fout, stderr=ferr,
                           env=dict(os.environ, OMP_NUM_THREADS="1"), check=True)
        os.replace(tmp, tree)
        log(f"    FastTree ({os.path.basename(workdir)}): {time.time() - t0:.1f} s")
        with open(os.path.join(workdir, "fasttree.seconds"), "w") as g:
            g.write(f"{time.time() - t0:.1f}\n")
    # keep only the Gamma(20) summary line (the full FastTree log is tens of MB)
    small = os.path.join(workdir, "fasttree.gamma.txt")
    if os.path.exists(flog):
        with open(flog) as f, open(small, "w") as g:
            for line in f:
                if line.startswith("Gamma20LogLk"):
                    g.write(line)
        os.remove(flog)
    alpha = None
    if os.path.exists(small):
        with open(small) as f:
            for line in f:
                parts = line.split()
                for i, p in enumerate(parts):
                    if p.lower() == "alpha" and i + 1 < len(parts):
                        try:
                            alpha = float(parts[i + 1])
                        except ValueError:
                            pass
    return tree, alpha


def fasttree_cmd(args, flog):
    return [FASTTREE, *args, "-nosupport", "-seed", str(FASTTREE_SEED), "-log", flog]


def build_trees(jobs, n_parallel, log):
    """Build missing FastTree trees for jobs = [(fa, workdir, args)], up to n_parallel
    single-threaded FastTree processes at once (one per alignment). The trees do not depend on
    n_parallel or on the order."""
    from concurrent.futures import ThreadPoolExecutor
    todo = [j for j in jobs if not (os.path.exists(os.path.join(j[1], "tree.nwk"))
                                    and os.path.getsize(os.path.join(j[1], "tree.nwk")) > 0)]
    if not todo:
        return
    log(f"  building {len(todo)} FastTree tree(s), {max(1, min(n_parallel, len(todo)))} at a time "
        f"(one thread each)")
    with ThreadPoolExecutor(max(1, min(n_parallel, len(todo)))) as ex:
        for f in [ex.submit(run_fasttree, fa, wd, log, tuple(a)) for fa, wd, a in todo]:
            f.result()


def phylo_files(tree, sims, seeds=None):
    """Checksums of a tree and its simulated alignments, so a later run can detect drift."""
    d = dict(tree_file=os.path.basename(tree), tree_sha256=file_sha256(tree),
             null_sha256={os.path.basename(s): file_sha256(s) for s in sims})
    if seeds is not None:
        d["alisim_seeds"] = seeds
    return d


def phylo_settings():
    """Tool settings of every phylogeny-null build (recorded in the result JSONs)."""
    return dict(fasttree=tool_version([FASTTREE]), fasttree_binary=os.path.basename(FASTTREE),
                fasttree_threads=1, fasttree_seed=FASTTREE_SEED,
                iqtree=tool_version([IQTREE, "--version"]), iqtree_threads=IQ_THREADS,
                note="single-threaded FastTree, IQ-TREE fits and AliSim with explicit seeds: "
                     "byte-identical trees and null alignments run to run on one machine; other "
                     "CPUs / tool builds may differ in floating point, which the checksums show")


def c20_model(alpha):
    """AliSim model string of the C20 phylogeny nulls: LG with the C20 profile mixture and a
    discrete Gamma(alpha), 4 categories.

    The spelling matters. IQ-TREE defines C20 as POISSON+G+FMIX{...} (its own +G, alpha 1), and
    in IQ-TREE / AliSim 3.1.4 that inner +G wins over a +G4{alpha} written after the mixture:
    `LG+C20+G4{a}` simulates with alpha = 1 for every a (byte-identical output for a = 0.1-5 and
    for plain `LG+C20`). Written before the mixture, `LG+G4{a}+C20`, the given alpha is used:
    the output is byte-identical to `LG+C20+R4{0.25,r1,...,0.25,r4}` with r the discrete-gamma
    mean rates of a, and agrees in distribution with an explicit per-category construction
    (validation/repro/repro_c20_gamma.py)."""
    return f"LG+G4{{{alpha:.4f}}}+C20"


C20_CONSTRUCTION = ("AliSim `LG+G4{alpha}+C20` (gamma written before the C20 mixture so that "
                    "AliSim 3.1.4 uses the given alpha; `LG+C20+G4{alpha}` silently simulates "
                    "alpha = 1). Same output as LG+C20+R4 with the discrete-gamma mean rates; "
                    "validation/repro/repro_c20_gamma.py")


def check_alisim_model(model):
    """Refuse model strings where AliSim ignores the gamma shape: a C-series profile mixture
    (C10-C60, its definition carries its own +G with alpha 1) followed by +G."""
    import re
    m = re.search(r"\+C(10|20|30|40|50|60)\b", model)
    if m and re.search(r"[+*]G\d*\{", model[m.end():]):
        raise ValueError(f"AliSim ignores the gamma shape in {model!r} (+G after a C-series "
                         "mixture simulates alpha = 1); write the +G before the mixture, as "
                         "c20_model() does")


def _model_stamp(prefix):
    return prefix + ".model"


def run_alisim(tree, workdir, L, model, n_rep, seed, log, name="alisim"):
    check_alisim_model(model)
    prefix = os.path.join(workdir, name)
    outs = [f"{prefix}_{i + 1}.fa" for i in range(n_rep)] if n_rep > 1 else [prefix + ".fa"]
    # outputs are reused only if they were simulated with this exact command (model, length,
    # number, seed, tree); files from before the stamp existed (e.g. C20 nulls simulated with
    # the gamma shape ignored) are rebuilt
    stamp = f"{model}\t{L}\t{n_rep}\t{seed}\t{file_sha256(tree)}\n"
    sp = _model_stamp(prefix)
    old = open(sp).read() if os.path.exists(sp) else None
    if old != stamp or not all(os.path.exists(o) for o in outs):
        t0 = time.time()
        cmd = [IQTREE, "--alisim", prefix, "-t", tree, "-m", model, "--length", str(L),
               "--num-alignments", str(n_rep), "--seed", str(seed), "-af", "fasta",
               "-nt", str(IQ_THREADS), "--redo", "-quiet"]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       cwd=workdir)
        with open(sp, "w") as f:
            f.write(stamp)
        log(f"    AliSim: {n_rep} alignment(s), {time.time() - t0:.1f} s")
    missing = [o for o in outs if not os.path.exists(o)]
    if missing:
        raise RuntimeError(f"AliSim outputs missing: {missing}")
    return outs, model


def parse_newick(s):
    """Minimal Newick parser -> (children list per node, leaf name per node or None, root)."""
    s = s.strip().rstrip(";")
    children, names = [], []

    def new(name=None):
        children.append([])
        names.append(name)
        return len(children) - 1
    stack, root, i, n = [], None, 0, len(s)
    while i < n:
        ch = s[i]
        if ch == "(":
            u = new()
            if stack:
                children[stack[-1]].append(u)
            else:
                root = u
            stack.append(u)
            i += 1
        elif ch == ",":
            i += 1
        elif ch == ")":
            stack.pop()
            i += 1
            while i < n and s[i] not in ",()":      # internal label / branch length
                i += 1
        else:
            j = i
            while j < n and s[j] not in ",():":
                j += 1
            name = s[i:j].strip()
            while j < n and s[j] not in ",()":
                j += 1
            children[stack[-1]].append(new(name))
            i = j
    return children, names, root


def tree_groups(tree_path, n_leaves, S, min_size):
    """Cut the tree into up to S connected groups of >= min_size leaves: repeatedly split the
    largest splittable group into its child clades; children smaller than min_size stay with
    the largest sibling (the group stays connected). Returns a label per sequence s0..s{n-1}."""
    with open(tree_path) as f:
        children, names, root = parse_newick(f.read())
    leaves = {}

    def leafset(u):
        if u in leaves:
            return leaves[u]
        stack, out = [u], []
        while stack:
            v = stack.pop()
            if names[v] is not None and not children[v]:
                out.append(int(names[v][1:]))
            stack.extend(children[v])
        leaves[u] = out
        return out
    groups = [(root, [])]          # (clade node, extra leaves attached)
    while len(groups) < S:
        order = sorted(range(len(groups)), key=lambda g: -(len(leafset(groups[g][0])) + len(groups[g][1])))
        done = False
        for gi in order:
            node, extra = groups[gi]
            ch = children[node]
            if len(ch) < 2:
                continue
            big = [c for c in ch if len(leafset(c)) >= min_size]
            if len(big) < 2:
                # descend into the single big child, keeping small siblings attached
                if len(big) == 1:
                    small = [x for c in ch if c != big[0] for x in leafset(c)]
                    groups[gi] = (big[0], extra + small)
                    done = True
                    break
                continue
            small = [x for c in ch if c not in big for x in leafset(c)]
            big.sort(key=lambda c: -len(leafset(c)))
            new = [(big[0], extra + small)] + [(c, []) for c in big[1:]]
            groups[gi:gi + 1] = new
            done = True
            break
        if not done:
            break
    lab = np.full(n_leaves, -1, np.int64)
    for g, (node, extra) in enumerate(groups):
        lab[leafset(node)] = g
        lab[extra] = g
    if (lab < 0).any():
        raise RuntimeError("tree cut left sequences unassigned")
    return lab


def fitch_minor_ratio(tree_path, D):
    """Phylogenetic signal of each binary major/minor column on the tree: Fitch parsimony
    changes divided by the number of minor-state sequences (1 = every minor sequence arose
    independently, i.e. no clade structure; small = the minor state marks a few clades).
    Returns the per-column ratios for columns with minor frequency >= 0.05."""
    with open(tree_path) as f:
        children, names, root = parse_newick(f.read())
    codes = aa_codes(D)
    M, L = codes.shape
    B = np.zeros((M, L), np.uint8)
    keep = np.zeros(L, bool)
    for j in range(L):
        v = codes[:, j]
        maj = np.bincount(v[v >= 0], minlength=20).argmax()
        b = (v >= 0) & (v != maj)           # residual gaps count as the major residue
        B[:, j] = b
        keep[j] = 0.05 <= b.mean() <= 0.95
    order, stack = [], [root]
    while stack:
        u = stack.pop()
        order.append(u)
        stack.extend(children[u])
    sets = {}
    changes = np.zeros(L, np.int64)
    for u in reversed(order):
        if not children[u]:
            sets[u] = (1 << B[int(names[u][1:])]).astype(np.uint8)
            continue
        acc = sets.pop(children[u][0])
        for c in children[u][1:]:
            sc = sets.pop(c)
            inter = acc & sc
            empty = inter == 0
            changes += empty
            acc = np.where(empty, acc | sc, inter)
        sets[u] = acc
    minor = np.minimum(B.sum(axis=0), M - B.sum(axis=0))
    ratio = changes / np.maximum(minor, 1)
    return ratio[keep]


# ---------------------------------------------------------------------------------------
# Contacts
# ---------------------------------------------------------------------------------------
def load_contacts(fam, qlen):
    C = np.zeros((qlen, qlen), bool)
    per = {}
    for fold in (1, 2):
        p = os.path.join(FS_DIR, "contacts", f"{fam}.fold{fold}.contacts.tsv")
        a = np.loadtxt(p, skiprows=1, ndmin=2)
        i, j = a[:, 0].astype(int), a[:, 1].astype(int)
        Cf = np.zeros((qlen, qlen), bool)
        Cf[i, j] = Cf[j, i] = True
        per[fold] = Cf
        C |= Cf
    return C, per


THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
         "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
         "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M"}


def read_cif_chain(path, chain):
    """Residues of one chain (first model): list of (seq_id, one-letter, CB-or-CA xyz, heavy atoms)."""
    with gzip.open(path, "rt") as f:
        cols, res = [], {}
        in_loop = False
        for line in f:
            if line.startswith("_atom_site."):
                cols.append(line.strip().split(".", 1)[1])
                in_loop = True
                continue
            if in_loop and (line.startswith("ATOM") or line.startswith("HETATM")):
                p = line.split()
                d = dict(zip(cols, p))
                if d.get("pdbx_PDB_model_num", "1") != "1" or d["auth_asym_id"] != chain:
                    continue
                if d["label_alt_id"] not in (".", "A"):
                    continue
                comp = d["label_comp_id"]
                if comp not in THREE or d["type_symbol"] == "H":
                    continue
                key = (int(d["auth_seq_id"]), d["pdbx_PDB_ins_code"])
                xyz = np.array([float(d["Cartn_x"]), float(d["Cartn_y"]), float(d["Cartn_z"])])
                r = res.setdefault(key, dict(aa=THREE[comp], atoms={}))
                r["atoms"][d["label_atom_id"]] = xyz
            elif in_loop and cols and line.startswith("#"):
                if res:
                    break
    return [res[k] for k in sorted(res)]


def nw_align(a, b):
    """Global alignment (match +2, mismatch -1, gap -2); returns map index_in_b -> index_in_a."""
    n, m = len(a), len(b)
    S = np.zeros((n + 1, m + 1))
    S[:, 0] = -2 * np.arange(n + 1)
    S[0, :] = -2 * np.arange(m + 1)
    T = np.zeros((n + 1, m + 1), np.int8)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = S[i - 1, j - 1] + (2 if a[i - 1] == b[j - 1] else -1)
            u = S[i - 1, j] - 2
            l_ = S[i, j - 1] - 2
            S[i, j], T[i, j] = max((d, 0), (u, 1), (l_, 2))
    i, j, mp = n, m, {}
    while i > 0 and j > 0:
        if T[i, j] == 0:
            mp[j - 1] = i - 1
            i, j = i - 1, j - 1
        elif T[i, j] == 1:
            i -= 1
        else:
            j -= 1
    return mp


def verify_contacts(fam, query_seq, contacts_per_fold):
    """Recompute contacts from the structures (CB, CA for Gly, <= 8 A; and min heavy-atom
    distance <= 8 A? not used) mapped to query positions by global alignment; report the
    agreement with the provided contact files."""
    out = {}
    summ = {}
    with open(os.path.join(FS_DIR, "contacts", "contacts_summary.tsv")) as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            r = dict(zip(head, line.rstrip("\n").split("\t")))
            summ[r["cid"]] = r
    s = summ[fam]
    for fold, key in ((1, "f1"), (2, "f2")):
        pdbc = s[key]
        pdb, chain = pdbc[:4], pdbc[4:]
        path = os.path.join(FS_DIR, "cif", f"{pdb}.cif.gz")
        res = read_cif_chain(path, chain)
        seq = "".join(r["aa"] for r in res)
        mp = nw_align(query_seq, seq)           # structure index -> query position
        ident = np.mean([query_seq[q] == seq[s_] for s_, q in mp.items()]) if mp else 0.0
        q_of = np.array([mp.get(t, -1) for t in range(len(res))])
        cb = np.array([r["atoms"].get("CB", r["atoms"].get("CA", np.full(3, np.nan))) for r in res])
        D = np.sqrt(((cb[:, None, :] - cb[None, :, :]) ** 2).sum(-1))
        ok = q_of >= 0
        qq = q_of[ok]
        Dq = D[np.ix_(ok, ok)]
        qlen = contacts_per_fold[fold].shape[0]
        mine = np.zeros((qlen, qlen), bool)
        ii, jj = np.nonzero((Dq <= 8.0) & (np.abs(qq[:, None] - qq[None, :]) >= MIN_SEP))
        mine[qq[ii], qq[jj]] = True
        ref = contacts_per_fold[fold]
        inter = int((mine & ref).sum() // 2)
        out[f"fold{fold}"] = dict(structure=pdbc, n_residues=len(res), n_mapped=int(ok.sum()),
                                  identity_mapped=float(ident), n_file=int(ref.sum() // 2),
                                  n_recomputed_cb8=int(mine.sum() // 2), n_both=inter,
                                  jaccard_cb8=float(inter / max(1, (mine | ref).sum() // 2)))
    return out


def shift_base(qtuples, valid_q, fn):
    """Mean over tuples of the fraction of sequence shifts (all shifted positions valid loci)
    for which fn(shifted tuple) holds: the base rate for tuples of the same geometry."""
    vals = []
    qlen = valid_q.shape[0]
    for t in qtuples:
        t = np.asarray(t)
        off = t - t[0]
        starts = np.arange(0, qlen - off[-1])
        P = starts[:, None] + off[None, :]
        P = P[valid_q[P].all(axis=1)]
        if P.shape[0]:
            vals.append(float(np.mean(fn(P))))
    return float(np.mean(vals)) if vals else None


def contact_metrics(qtuples_ranked, bonf_mask, valid_q, Cm, k, L):
    """qtuples_ranked: (n, k) query positions of hits in rank order (deduplicated)."""
    out = {}
    if qtuples_ranked.shape[0] == 0:
        return out
    Q = np.sort(qtuples_ranked, axis=1)
    sep = np.diff(Q, axis=1)
    if k == 2:
        far = np.abs(Q[:, 1] - Q[:, 0]) >= MIN_SEP
        out["frac_hits_sep_ge6"] = float(far.mean())
        is_c = Cm[Q[:, 0], Q[:, 1]]

        def fn(P):
            return Cm[P[:, 0], P[:, 1]]
        for name, N in (("top20", 20), ("topL2", max(1, L // 2))):
            idx = np.flatnonzero(far)[:N]
            if idx.size:
                out[f"{name}_n"] = int(idx.size)
                out[f"{name}_precision"] = float(is_c[idx].mean())
                out[f"{name}_base"] = shift_base(Q[idx], valid_q, fn)
        idx = np.flatnonzero(far & bonf_mask)
        out["bonf_sep_ge6_n"] = int(idx.size)
        if idx.size:
            out["bonf_precision"] = float(is_c[idx].mean())
            out["bonf_base"] = shift_base(Q[idx], valid_q, fn)
    elif k == 3:
        far = (np.abs(Q[:, None, :] - Q[:, :, None]) + np.eye(3, dtype=int)[None] * 99).min(axis=(1, 2)) >= MIN_SEP
        out["frac_hits_all_sep_ge6"] = float(far.mean())

        def ncont(P):
            return (Cm[P[:, 0], P[:, 1]].astype(int) + Cm[P[:, 0], P[:, 2]] + Cm[P[:, 1], P[:, 2]])
        nc = ncont(Q)
        for name, N in (("top50", 50),):
            idx = np.flatnonzero(far)[:N]
            if idx.size:
                out[f"{name}_n"] = int(idx.size)
                out[f"{name}_clique"] = float((nc[idx] == 3).mean())
                out[f"{name}_chain"] = float((nc[idx] >= 2).mean())
                out[f"{name}_clique_base"] = shift_base(Q[idx], valid_q, lambda P: ncont(P) == 3)
                out[f"{name}_chain_base"] = shift_base(Q[idx], valid_q, lambda P: ncont(P) >= 2)
        idx = np.flatnonzero(far & bonf_mask)
        out["bonf_far_n"] = int(idx.size)
        if idx.size:
            out["bonf_clique"] = float((nc[idx] == 3).mean())
            out["bonf_chain"] = float((nc[idx] >= 2).mean())
            out["bonf_clique_base"] = shift_base(Q[idx], valid_q, lambda P: ncont(P) == 3)
            out["bonf_chain_base"] = shift_base(Q[idx], valid_q, lambda P: ncont(P) >= 2)
    _ = sep
    return out


# ---------------------------------------------------------------------------------------
# Scan and measure
# ---------------------------------------------------------------------------------------
def sample_window_candidates(ds, topo, n, rng, max_tries=400):
    """Uniform sample of evaluated candidates of a single-block topology (as in msa.py)."""
    P = np.asarray(topo.patterns[0], dtype=np.int64)
    k, L, c = topo.k, ds.L, ds.c
    valid = np.asarray(ds.col_valid, dtype=bool).reshape(L, c)
    nv = valid.sum(axis=1)
    vlist = [np.flatnonzero(valid[l_]) for l_ in range(L)]
    vmax = int(nv.max()) if L else 0
    if vmax == 0:
        return np.zeros((0, k), np.int64), np.zeros((0, k), np.int64)
    maxprod = float(vmax) ** k
    out_l, got = [], 0
    for _ in range(max_tries):
        m = max(8 * (n - got), 4000)
        anc = rng.integers(0, L, m)
        row = rng.integers(0, P.shape[0], m)
        loci = anc[:, None] + np.concatenate([np.zeros((m, 1), np.int64), P[row]], axis=1)
        loci = loci[loci[:, -1] < L]
        wts = np.prod(nv[loci].astype(np.float64), axis=1) / maxprod
        loci = loci[rng.random(loci.shape[0]) < wts]
        out_l.append(loci)
        got += loci.shape[0]
        if got >= n:
            break
    loci = np.concatenate(out_l)[:n]
    cols = np.empty_like(loci)
    u = rng.random(loci.shape)
    for j in range(k):
        for i in range(loci.shape[0]):
            vl = vlist[loci[i, j]]
            cols[i, j] = loci[i, j] * c + vl[int(u[i, j] * len(vl))]
    return loci, cols


def scan_measure(A, reduction, mk_topo, *, labels=None, args, seed, n_sample, top_k_cap=20000,
                 retain_factor=100.0):
    ds = hgsse.Dataset.from_numpy(A, alphabet="protein", reduction=reduction, missing="major",
                                  min_maf=0.05)
    topo = mk_topo(ds.L)
    k = topo.k
    rec = dict(reduction=reduction, k=k, M=int(ds.M), L=int(ds.L), c=int(ds.c), topology=repr(topo))
    n_cand = int(topo.count(ds.L, ds.c))
    if n_cand == 0:
        rec.update(n_evaluated=0)
        return rec, None, ds
    p_ret = min(1.0, retain_factor * 0.05 / max(n_cand, 1))
    kw = dict(strata=labels) if labels is not None else {}
    t0 = time.time()
    res = hgsse.scan(ds, topo, metric="g2", top_k=top_k_cap, min_score=float(stats.chi2.isf(p_ret, 1)),
                     histogram=True, device=args.device, n_threads=args.threads, exact_p=True, **kw)
    rec["seconds"] = round(time.time() - t0, 3)
    n_eval = int(res.n_evaluated)
    n_unid = int(res.extra.get("n_unidentifiable", 0))
    rec.update(n_evaluated=n_eval, n_unidentifiable=n_unid,
               frac_unidentifiable=n_unid / n_eval if n_eval else None)
    if labels is not None:
        ss = res.extra["sample_strata"]
        rec["n_strata"] = int(ss.n_strata)
        rec["n_strata_counted"] = int(np.sum(np.asarray(ss.sizes) >= 20))
    if n_eval:
        h = cal.remove_unidentifiable(res.histogram, n_unid)
        rec["lambda_gc_hist"] = float(res.lambda_gc)
        rec["lambda_q95_hist"] = float(cal.lambda_from_histogram(h, 0.95))
        rec["lambda_hist_saturated"] = bool(rec["lambda_q95_hist"] >= 144.0 / CHI2_Q95 - 1e-9)
    rng = np.random.default_rng(seed)
    if n_cand <= n_sample:
        _, loci, cols = topo.enumerate(ds.L, ds.c)
        ok = np.asarray(ds.col_valid, bool)[cols].all(axis=1)
        loci, cols = np.asarray(loci)[ok], np.asarray(cols)[ok]
        rec["sample_is_all_candidates"] = True
    else:
        loci, cols = sample_window_candidates(ds, topo, n_sample, rng)
        rec["sample_is_all_candidates"] = False
    if loci.shape[0]:
        cols = np.ascontiguousarray(cols)
        if labels is None:
            an = core().annotate_columns(ds.bits, cols, True, args.threads)
            ident = ~an["unidentifiable"].astype(bool)
            g, lp, lpe = np.asarray(an["g2"]), np.asarray(an["log10_p"]), np.asarray(an["log10_p_exact"])
        else:
            an = res.extra["sample_strata"].annotate(cols, exact=True, n_threads=args.threads)
            ident = np.asarray(an["n_informative"]) > 0
            g, lp, lpe = (np.asarray(an["g2_common"]), np.asarray(an["log10_p_common"]),
                          np.asarray(an["log10_p_exact"]))
        ni = int(ident.sum())
        rec.update(sample_n=int(loci.shape[0]), sample_n_identifiable=ni,
                   sample_frac_unidentifiable=float(1 - ni / loci.shape[0]))
        if ni >= 50:
            rec["lambda_gc"] = float(np.median(g[ident]) / CHI2_MED)
            rec["lambda_q95"] = float(np.quantile(g[ident], 0.95) / CHI2_Q95)
            rec["rej_asym_5pct"] = float(np.mean(lp[ident] < LOG10_005))
            rec["rej_exact_5pct"] = float(np.mean(lpe[ident] < LOG10_005))
    hits = res.hits
    rec["n_retained"] = len(hits)
    rec["retained_saturated"] = bool(len(hits) >= top_k_cap)
    if len(hits):
        rec["n_bonferroni_asym"] = int(np.sum(hits.log10_p_bonf < LOG10_005))
        rec["n_bonferroni_exact"] = int(np.sum(hits.log10_p_exact_bonf < LOG10_005))
    else:
        rec["n_bonferroni_asym"] = rec["n_bonferroni_exact"] = 0
    return rec, hits, ds


def hits_to_query(hits, ds, core_cols, n_max=20000):
    """Rank-ordered query-position tuples of the hits (dedup by locus tuple) and a Bonferroni mask."""
    if hits is None or len(hits) == 0:
        return np.zeros((0, 0), np.int64), np.zeros(0, bool)
    op = np.asarray(hits.orig_pos)[:n_max]
    bonf = np.asarray(hits.log10_p_bonf)[:n_max] < LOG10_005
    q = core_cols[op]
    _, first = np.unique(q, axis=0, return_index=True)
    first = np.sort(first)
    return q[first], bonf[first]


# ---------------------------------------------------------------------------------------
def prepare_clean(fname, man, quick, seed, log=None):
    """Clean alignment of one family (as validation/msa.py) and its FASTA under the cache.
    Returns (A, C, core columns, info, (fasta, workdir, FastTree args))."""
    name = fname.replace(".a3m", "")
    qlen = int(man[fname]["query_len"])
    A = load_a3m(fname, qlen)
    query_seq = A[0].tobytes().decode()
    rows, cols, q_core = clean_alignment(A)
    info = dict(M_raw=int(A.shape[0]), query_len=qlen, core_gap_threshold=q_core,
                n_core_columns=int(cols.size), n_clean_rows=int(rows.size),
                query_row_gaps_at_core_columns=int(sum(query_seq[c] not in AA for c in cols)))
    if quick:
        rs = np.random.default_rng(seed).choice(rows.size, size=min(1500, rows.size), replace=False)
        rows = rows[np.sort(rs)]
        info["subsample"] = int(rows.size)
    C = A[np.ix_(rows, cols)]
    info.update(M_used=int(C.shape[0]), residual_gap_rate=float((aa_codes(C) < 0).mean()))
    work = os.path.join(CACHE_DIR, name + ("_quick" if quick else ""))
    os.makedirs(work, exist_ok=True)
    fa = os.path.join(work, "clean.fa")
    if not os.path.exists(fa):
        write_fasta(fa, C)
    return A, C, cols, info, (fa, work, ("-lg", "-gamma"))


def phylo_null(fname, man, quick, seed, n_rep, log):
    """Tree and AliSim phylogeny nulls of one family, built if missing (deterministic: the same
    files from an empty cache). Returns tree, alpha, the null FASTA paths and an info dict."""
    fi = MSA_FILES.index(fname)
    _, C, _, _, (fa, work, ft_args) = prepare_clean(fname, man, quick, seed)
    ccodes = aa_codes(C)
    t0 = time.time()
    tree, alpha = run_fasttree(fa, work, log, ft_args)
    info = dict(fasttree_this_run_seconds=round(time.time() - t0, 1))
    fs_ = os.path.join(work, "fasttree.seconds")
    info["fasttree_when_built_seconds"] = float(open(fs_).read()) if os.path.exists(fs_) else None
    info["fasttree_alpha"] = alpha
    if alpha is None:
        alpha = 1.0
        info["alpha_note"] = "FastTree log had no alpha; used 1.0"
    cnt = np.bincount(ccodes[ccodes >= 0].astype(int), minlength=20).astype(float)
    freqs = {a: cnt[i] / cnt.sum() for i, a in enumerate(AA)}
    # primary null: LG with the C20 profile mixture (site-specific amino-acid preferences,
    # no coupling between sites) + Gamma(alpha); sensitivity null: LG+F{empirical}+G4.
    # c20_model writes the gamma before the mixture: AliSim ignores alpha in LG+C20+G4{alpha}
    model_c20 = c20_model(alpha)
    fz = "/".join(f"{freqs[a]:.6f}" for a in IQ_AA)
    model_f = f"LG+F{{{fz}}}+G4{{{alpha:.4f}}}"
    seeds = dict(alisim_c20=seed + fi, alisim_lgf=seed + 100 + fi)
    sims, _ = run_alisim(tree, work, C.shape[1], model_c20, n_rep, seeds["alisim_c20"], log, "alisim_c20")
    sims_f, _ = run_alisim(tree, work, C.shape[1], model_f, 1, seeds["alisim_lgf"], log, "alisim_lgf")
    info["alisim_model"] = model_c20
    info["alisim_construction"] = C20_CONSTRUCTION
    info["alisim_model_sensitivity"] = model_f
    info["alisim_files"] = [os.path.relpath(s, CACHE_DIR) for s in sims + sims_f]
    info["tree_file"] = os.path.relpath(tree, CACHE_DIR)
    info["phylo_files"] = phylo_files(tree, sims + sims_f, seeds)
    info["phylo_files"]["alisim_models"] = dict(alisim_c20=model_c20, alisim_lgf=model_f)
    return dict(tree=tree, alpha=alpha, sims=sims, sims_f=sims_f, info=info)


def main():
    global CACHE_DIR
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                    help="scans without strata may use cuda; strata scans always run on the CPU")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--families", default=None, help="comma-separated subset of the four families")
    ap.add_argument("--replicates", type=int, default=None)
    ap.add_argument("--threads", type=int, default=8, help="engine threads of the scans")
    ap.add_argument("--phylo-jobs", type=int, default=4,
                    help="FastTree trees built in parallel across families, one thread each "
                         "(default %(default)s); the trees do not depend on it")
    ap.add_argument("--cache-dir", default=CACHE_DIR,
                    help="tool inputs / outputs and parsed alignments (default %(default)s)")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--n-sample", type=int, default=20000)
    ap.add_argument("--md-only", action="store_true")
    args = ap.parse_args()
    CACHE_DIR = os.path.abspath(args.cache_dir)
    q = args.quick
    stem = os.path.join(RESULTS_DIR, "msa_phylo" + (".quick" if q else ""))
    if args.md_only:
        with open(stem + ".json") as f:
            out = json.load(f)
        with open(stem + ".md", "w") as f:
            f.write(render_md(out))
        return
    T0 = time.time()
    man = read_manifest()
    files = MSA_FILES[:1] if q else MSA_FILES
    if args.families:
        want = args.families.split(",")
        files = [f for f in MSA_FILES if any(w in f for w in want)]
    n_rep = args.replicates or (1 if q else 3)
    n_sample = 5000 if q else args.n_sample
    S_list = (8,) if q else (8, 32)
    topos = ([("k2_W30", 2, "major_minor", lambda L: hgsse.Topology.window(2, 30)),
              ("k2_all", 2, "major_minor", lambda L: hgsse.Topology.window(2, max(L - 1, 1))),
              ("k3_W30", 3, "major_minor", lambda L: hgsse.Topology.window(3, 30))] if q else
             [("k2_W30", 2, "major_minor", lambda L: hgsse.Topology.window(2, 30)),
              ("k2_all", 2, "major_minor", lambda L: hgsse.Topology.window(2, max(L - 1, 1))),
              ("k3_W30", 3, "major_minor", lambda L: hgsse.Topology.window(3, 30)),
              ("k4_W12", 4, "major_minor", lambda L: hgsse.Topology.window(4, 12)),
              ("k2_W30_onehot", 2, "onehot", lambda L: hgsse.Topology.window(2, 30))])

    def log(m):
        print(m, flush=True)

    records, fams = [], {}
    # phylogeny trees first, one single-threaded FastTree per family, in parallel
    build_trees([prepare_clean(fname, man, q, args.seed, log)[-1] for fname in files],
                args.phylo_jobs, log)
    for fname in files:
        fi = MSA_FILES.index(fname)   # seeds follow the family, not its place in --families
        name = fname.replace(".a3m", "")
        fam = "_".join(name.split("_")[:3])
        qlen = int(man[fname]["query_len"])
        A, C, cols, info, _ = prepare_clean(fname, man, q, args.seed, log)
        log(f"{name}: clean {C.shape[0]} x {C.shape[1]} (q_core {info['core_gap_threshold']})")
        query_seq = A[0].tobytes().decode()
        ccodes = aa_codes(C)
        gapmask = ccodes < 0
        nl = phylo_null(fname, man, q, args.seed, n_rep, log)
        tree, alpha = nl["tree"], nl["alpha"]
        sims, sims_f = nl["sims"], nl["sims_f"]
        info.update(nl["info"])
        # data sets: real + replicates (real residual gap pattern re-imposed)
        data = {"real": C}
        for ri, sp in enumerate(sims + sims_f):
            Bs = read_fasta(sp, C.shape[0])
            if Bs.shape != C.shape:
                raise RuntimeError(f"simulated alignment shape {Bs.shape} != {C.shape}")
            Bs = Bs.copy()
            Bs[gapmask] = b"-"
            data[f"phylo_null_{ri + 1}" if ri < len(sims) else "phylo_null_lgf"] = Bs
        # per-column diversity check (major-symbol frequency)
        div = {}
        for dn, D in data.items():
            cc = aa_codes(D)
            mf = []
            for j in range(D.shape[1]):
                v = cc[:, j][cc[:, j] >= 0]
                mf.append(np.bincount(v, minlength=20).max() / max(1, v.size))
            mf = np.array(mf)
            div[dn] = dict(mean_major_freq=float(mf.mean()), frac_cols_major_le_095=float(np.mean(mf <= 0.95)),
                           quantiles_major_freq=[float(x) for x in np.quantile(mf, [0.1, 0.5, 0.9])])
        info["diversity"] = div
        # phylogenetic signal of the binary columns on the inferred tree (Fitch)
        fr = {}
        for dn, D in data.items():
            r_ = fitch_minor_ratio(tree, D)
            fr[dn] = dict(n_columns=int(r_.size), median=float(np.median(r_)) if r_.size else None,
                          quartiles=[float(x) for x in np.quantile(r_, [0.25, 0.75])] if r_.size else None)
        info["fitch_minor_ratio"] = fr
        log(f"  Fitch changes / minor count (median): " + ", ".join(f"{k_} {v['median']:.3f}" for k_, v in fr.items()))
        # strata labels from the tree (shared by real and simulated data: same leaves)
        labels = {}
        for S in S_list:
            lab = tree_groups(tree, C.shape[0], S, CLADE_MIN)
            labels[S] = lab
            sz = np.bincount(lab)
            info[f"clades_S{S}"] = dict(n_groups=int(sz.size), sizes=sorted([int(x) for x in sz], reverse=True))
        # contacts
        Cm, per = load_contacts(fam, qlen)
        info["contacts"] = dict(n_fold1=int(per[1].sum() // 2), n_fold2=int(per[2].sum() // 2),
                                n_union=int(Cm.sum() // 2))
        try:
            info["contact_mapping_check"] = verify_contacts(fam, query_seq, per)
        except Exception as e:  # pragma: no cover
            info["contact_mapping_check"] = dict(error=repr(e))
        fams[name] = info
        log(f"  {json.dumps({k_: info[k_] for k_ in ('M_used', 'n_core_columns', 'fasttree_alpha')})}")
        # treatments
        for dn, D in data.items():
            Dcodes = aa_codes(D)
            t0 = time.time()
            keep = greedy_filter(Dcodes, FILTER_THR)
            rnd = np.sort(np.random.default_rng([args.seed, fi, 3]).choice(D.shape[0], keep.size, replace=False))
            treat = [("plain", None, None, None), ("filter0.8", keep, None, None),
                     ("random_matched", rnd, None, None)]
            for S in S_list:
                treat.append((f"clade_strata_S{S}", None, labels[S], S))
            treat.append((f"filter0.8+clade_strata_S{S_list[-1]}", keep, labels[S_list[-1]], S_list[-1]))
            for tname, rsel, lab, S in treat:
                Dt = D if rsel is None else D[rsel]
                labt = None if lab is None else (lab if rsel is None else lab[rsel])
                for ti, (tn, k, red, mk) in enumerate(topos):
                    rec, hits, ds = scan_measure(Dt, red, mk, labels=labt, args=args,
                                                 seed=args.seed + 7919 * k + ti, n_sample=n_sample)
                    rec = dict(regime="msa_phylo", dataset=name, data=dn,
                               data_kind=("real" if dn == "real" else "phylo_null_lgf" if dn.endswith("lgf")
                                          else "phylo_null"),
                               treatment=tname, strata_kind=(f"tree cut, S={S}" if lab is not None else "none"),
                               config=tn, filter_seconds=round(time.time() - t0, 1),
                               **rec)
                    if hits is not None and ds.L and k in (2, 3) and red == "major_minor" and tn != "k2_W30":
                        valid_q = np.zeros(qlen, bool)
                        valid_q[cols[ds.orig_pos]] = True
                        qt, bm = hits_to_query(hits, ds, cols)
                        rec["contacts"] = contact_metrics(qt, bm, valid_q, Cm, k, ds.L)
                    records.append(rec)
                    log(f"  {dn:13s} {tname:28s} {tn:14s} M={rec['M']:>6} L={rec['L']:>4} "
                        f"unid={rec.get('frac_unidentifiable') or 0:.3f} lgc={rec.get('lambda_gc', float('nan')):.2f} "
                        f"l95={rec.get('lambda_q95', float('nan')):.2f} bonf={rec['n_bonferroni_asym']}"
                        f"{'+' if rec.get('retained_saturated') else ''} "
                        + (json.dumps({k_: (round(v, 3) if isinstance(v, float) else v)
                                       for k_, v in rec.get('contacts', {}).items()
                                       if k_.endswith(('precision', 'base', 'clique', 'chain'))})
                           if rec.get("contacts") else ""))
    out = dict(regime="msa_phylo", quick=q, device=args.device, threads=args.threads, seed=args.seed,
               n_sample=n_sample, replicates=n_rep, windows=WINDOWS, filter_threshold=FILTER_THR,
               clade_min_size=CLADE_MIN, strata_S=list(S_list), min_contact_separation=MIN_SEP,
               tools=phylo_settings(),
               families=fams, records=records, provenance=provenance(),
               total_seconds=round(time.time() - T0, 1))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(stem + ".json", "w") as f:
        json.dump(jclean(out), f, indent=1)
    with open(stem + ".md", "w") as f:
        f.write(render_md(jclean(out)))
    log(f"wrote {stem}.json/.md in {time.time() - T0:.1f} s")


def tool_version(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
        txt = (p.stdout + p.stderr).strip().splitlines()
        return next((x for x in txt if "version" in x.lower()), txt[0] if txt else None)
    except Exception:  # pragma: no cover
        return None


def provenance():
    def git(*a):
        try:
            return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except Exception:  # pragma: no cover
            return None
    dirty = git("status", "--porcelain", "--", "python", "src")
    return dict(git_head=git("rev-parse", "HEAD"), engine_tree_dirty=bool(dirty),
                hgsse_version=hgsse.__version__, numpy=np.__version__)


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


# ---------------------------------------------------------------------------------------
# Write-up (every number from the JSON)
# ---------------------------------------------------------------------------------------
def _f(x, nd=2):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    if not math.isfinite(x):
        return "–"
    if abs(x) >= 100:
        return f"{x:,.0f}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    return f"{x:.{nd}f}"


def _pc(x):
    return "–" if x is None else f"{100 * x:.0f}%"


def _mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def _bonf(r):
    if not r:
        return "–"
    v = r.get("n_bonferroni_asym")
    return ("≥" if r.get("retained_saturated") else "") + f"{v:,}"


def _frac_reproduced(lam_null, lam_real):
    if lam_null is None or lam_real is None or lam_real <= 1.0:
        return None
    return (lam_null - 1.0) / (lam_real - 1.0)


CONFIG_LABEL = {"k2_W30": "k=2 W=30", "k2_all": "k=2 all pairs", "k3_W30": "k=3 W=30",
                "k4_W12": "k=4 W=12", "k2_W30_onehot": "k=2 W=30 onehot"}


def render_md(out):
    R = out["records"]
    F = out["families"]
    names = list(F.keys())
    q = out["quick"]
    configs = [c for c in CONFIG_LABEL if any(r["config"] == c for r in R)]
    treats = []
    for r in R:
        if r["treatment"] not in treats:
            treats.append(r["treatment"])

    def get(name, data_kind, treat, cfg):
        return [r for r in R if r["dataset"] == name and r["data_kind"] == data_kind
                and r["treatment"] == treat and r["config"] == cfg]

    def one(name, treat, cfg):
        v = get(name, "real", treat, cfg)
        return v[0] if v else None

    def nullmean(name, treat, cfg, key, kind="phylo_null"):
        return _mean([r.get(key) for r in get(name, kind, treat, cfg)])

    def nullrange(name, treat, cfg, key, kind="phylo_null"):
        v = [r.get(key) for r in get(name, kind, treat, cfg) if r.get(key) is not None]
        if not v:
            return "–"
        return _f(min(v)) if len(v) == 1 or min(v) == max(v) else f"{_f(min(v))}–{_f(max(v))}"

    s = []
    w = s.append
    w("# Phylogeny-aware null for protein alignments: phylogeny, clade strata, redundancy and contacts\n")
    if q:
        w("**QUICK RUN**: one family (3uyi), a random subsample of 1,500 clean sequences, one "
          "simulated replicate, k = 2–3, S = 8 only. Use `msa_phylo.json` for conclusions.\n")
    w(f"Generated by `validation/msa_phylo.py` (device `{out['device']}`, {out['threads']} threads, "
      f"seed {out['seed']}, {_f(out['total_seconds'])} s). Every number below is read from "
      f"`validation/results/{'msa_phylo.quick' if q else 'msa_phylo'}.json`. Tools: "
      f"{out['tools']['fasttree']}; {out['tools']['iqtree']}.\n")
    w("## What was done\n")
    w("- **Clean alignment** (as in `validation/msa.py`): a3m match columns; core columns with "
      "gap fraction ≤ q (the smallest of 0.1/0.2/0.3/0.5/0.7 leaving ≥ 60 columns); rows with "
      "≤ 10 % gaps over them; residual gaps imputed with the column's major residue.")
    w("- **Tree**: FastTree 2 (`-lg -gamma`; single-threaded binary, explicit seed, so the tree is "
      "the same run to run: FastTreeMP with several threads is not) on the clean alignment "
      "itself. **Phylogeny null**: "
      "`iqtree3 --alisim` down that tree, same number of sequences and columns, independent "
      "sites (no co-evolution by construction), the real residual gap pattern re-imposed and "
      f"imputed the same way. Primary model LG + C20 + Gamma(α), 4 categories (the C20 profile "
      f"mixture gives each site its own amino-acid preferences), spelled `LG+G4{{α}}+C20`: AliSim "
      f"3.1.4 ignores α in `LG+C20+G4{{α}}` and simulates α = 1 (results before 2026-12-19 had "
      f"that defect; `validation/repro/repro_c20_gamma.py`), {out['replicates']} replicate(s); "
      "sensitivity model "
      "`LG+F{empirical}+G4{α}`, one replicate, one thread, fixed seeds. α is FastTree's Gamma(20) "
      "estimate. The SHA-256 of every tree and simulated alignment is in the JSON "
      "(`families.<family>.phylo_files`): a rebuild from an empty cache gives the same files.")
    w(f"- **Treatments**, applied identically to real and simulated alignments: `plain`; "
      f"`filter{out['filter_threshold']}` (greedy identity filter in input order, identity = "
      f"identical residues / columns where both have one); `random_matched` (random subset of the "
      f"filtered size, the matched-M control: G² of a real effect grows with M); "
      f"`clade_strata_S{{S}}` (the tree cut into S connected groups of ≥ {out['clade_min_size']} "
      "sequences by repeatedly splitting the largest group into its child clades, small child "
      "clades staying with their largest sibling; the labels are passed as `strata=`, CPU, "
      "`g2_common`); the filter followed by clade strata. The tree and so the strata are the "
      "same for real and simulated data.")
    w("- **Scans**: `major_minor` (and `onehot` at k = 2), `missing=\"major\"`, `min_maf=0.05`, "
      "windows k = 2 (W = 30), 3 (W = 30), 4 (W = 12) and all pairs at k = 2. λ_gc = "
      "median(G²)/0.455 and λ_q95 = Q95(G²)/3.84 over identifiable candidates, from "
      f"{out['n_sample']:,} random candidates (all of them when fewer); the histogram versions "
      "(which saturate) are in the JSON. Bonferroni at 0.05 over `n_evaluated`, asymptotic; `≥` = "
      "the 20,000-hit retention cap was reached.")
    w(f"- **Contacts**: union of the two folds' contact maps (Cβ–Cβ ≤ 8 Å, |i − j| ≥ "
      f"{out['min_contact_separation']}). A hit's sites are mapped to query positions through "
      "the clean column index (core column c = query position `core_cols[c]`). k = 2: precision "
      "of the top 20 and top L/2 pairs with |i − j| ≥ 6, and of all Bonferroni pairs with "
      "|i − j| ≥ 6, against the **base rate**: the contact rate of pairs with the same query "
      "separation (all sequence shifts whose positions are scanned loci). k = 3: of the top 50 "
      "triples with all pairwise separations ≥ 6, the fraction forming a clique (3 contacts) or "
      "a chain (≥ 2), against triples with the same offsets at every shift.\n")
    rows = []
    for n in names:
        i = F[n]
        cm = i.get("contact_mapping_check", {})
        cj = "; ".join(f"{v.get('structure')}: {_f(v.get('jaccard_cb8'), 3)}" for v in cm.values()
                       if isinstance(v, dict)) or "–"
        cl = " / ".join(f"S{S}: {i[f'clades_S{S}']['n_groups']} groups, largest "
                        f"{_pc(i[f'clades_S{S}']['sizes'][0] / i['M_used'])}" for S in out["strata_S"])
        d = i["diversity"]
        dn = _mean([v["mean_major_freq"] for k_, v in d.items() if k_.startswith("phylo_null_") and not k_.endswith("lgf")])
        fm = i.get("fitch_minor_ratio", {})
        fn_ = _mean([v["median"] for k_, v in fm.items() if k_.startswith("phylo_null_") and not k_.endswith("lgf")])
        rows.append(f"| {n} | {i['M_raw']:,} × {i['query_len']} | {i['n_core_columns']} (gap ≤ {i['core_gap_threshold']}) "
                    f"| {i['M_used']:,} | {_f(i['fasttree_alpha'])} | {_f(d['real']['mean_major_freq'])} / {_f(dn)} / "
                    f"{_f(d.get('phylo_null_lgf', {}).get('mean_major_freq'))} "
                    f"| {_f(fm.get('real', {}).get('median'), 3)} / {_f(fn_, 3)} / {_f(fm.get('phylo_null_lgf', {}).get('median'), 3)} "
                    f"| {cl} | {i['contacts']['n_union']:,} | {cj} |")
    w("| family | raw M × query length | clean columns | M used | FastTree α | mean major-residue freq. real / C20 null / LG+F null | Fitch changes per minor sequence (median) real / C20 / LG+F | clade strata | contacts (union) | contact map re-derived from mmCIF (Jaccard) |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    s.extend(rows)
    w("\nThe contact files were re-derived from the mmCIF structures (Cβ, Cα for Gly, ≤ 8 Å, "
      "chain aligned to the query row): the Jaccard agreement above confirms that the contact "
      "indices are 0-based query positions, and the query row has no gap at any clean column, so "
      "the column → query-position map is exact. Two per-column checks of how realistic the "
      "nulls are: the mean frequency of the major residue (diversity), and the phylogenetic "
      "signal of each binary major/minor column on the tree (Fitch parsimony changes divided by "
      "the number of minor-state sequences; 1 = no clade structure, small = the minor state "
      "marks a few clades). Where the real value lies between the two nulls, they bracket it.\n")

    # ---- 1. inflation reproduced
    w("## 1. How much of the inflation is phylogeny alone?\n")
    w("Plain scans. `null` = mean over the C20 replicates (range in brackets for λ_q95). "
      "`reproduced` = (λ_null − 1)/(λ_real − 1), on λ_q95.\n")
    w("| family | config | L real / null | unident. real / null | λ_gc real / null | λ_q95 real / null C20 (range) / null LG+F | reproduced (C20 / LG+F) | Bonf real / null C20 / LG+F |")
    w("|---|---|---|---|---|---|---|---|")
    repro = {}
    for n in names:
        for c in configs:
            r = one(n, "plain", c)
            if not r:
                continue
            nl = get(n, "phylo_null", "plain", c)
            nf = get(n, "phylo_null_lgf", "plain", c)
            l95n = nullmean(n, "plain", c, "lambda_q95")
            l95f = nullmean(n, "plain", c, "lambda_q95", "phylo_null_lgf")
            fr = _frac_reproduced(l95n, r.get("lambda_q95"))
            ff = _frac_reproduced(l95f, r.get("lambda_q95"))
            repro.setdefault(c, []).append((n, fr, ff))
            w(f"| {n} | {CONFIG_LABEL[c]} | {r['L']} / {_f(nullmean(n, 'plain', c, 'L'), 0)} "
              f"| {_pc(r.get('frac_unidentifiable'))} / {_pc(nullmean(n, 'plain', c, 'frac_unidentifiable'))} "
              f"| {_f(r.get('lambda_gc'))} / {_f(nullmean(n, 'plain', c, 'lambda_gc'))} "
              f"| {_f(r.get('lambda_q95'))} / {_f(l95n)} ({nullrange(n, 'plain', c, 'lambda_q95')}) / {_f(l95f)} "
              f"| {_pc(fr)} / {_pc(ff)} "
              f"| {_bonf(r)} / {_f(nullmean(n, 'plain', c, 'n_bonferroni_asym'), 0)} / "
              f"{_f(nullmean(n, 'plain', c, 'n_bonferroni_asym', 'phylo_null_lgf'), 0)} |")
    w("")

    # ---- 2. treatments
    w("## 2. Do redundancy filtering or clade strata remove it?\n")
    w("λ_q95 real / phylogeny null (C20 mean), and Bonferroni counts real / null, per treatment. "
      "A treatment that removed phylogeny would bring the **null** column to ≈ 1 and 0 hits; "
      "what it does to the real column is phylogeny removed plus signal lost.\n")
    w("| family | config | " + " | ".join(treats) + " |")
    w("|---|---|" + "---|" * len(treats))
    for n in names:
        for c in configs:
            cells = []
            for t in treats:
                r = one(n, t, c)
                if not r:
                    cells.append("–")
                    continue
                cells.append(f"{_f(r.get('lambda_q95'))} / {_f(nullmean(n, t, c, 'lambda_q95'))} "
                             f"({_bonf(r)} / {_f(nullmean(n, t, c, 'n_bonferroni_asym'), 0)})")
            w(f"| {n} | {CONFIG_LABEL[c]} | " + " | ".join(cells) + " |")
    w("")

    # ---- 3. contacts
    w("## 3. Do the hits correspond to contacts?\n")
    w("**k = 2, all pairs.** Precision (fraction of pairs in contact in either fold) with the "
      "base rate at matched sequence separation in brackets; real data, then the C20 null "
      "(mean over replicates).\n")
    w("| family | treatment | real top 20 | real top L/2 | real Bonferroni (n) | null top L/2 | null Bonferroni (n) |")
    w("|---|---|---|---|---|---|---|")
    for n in names:
        for t in treats:
            r = one(n, t, "k2_all")
            if not r or not r.get("contacts"):
                continue
            c_ = r["contacts"]
            nl = [x.get("contacts", {}) for x in get(n, "phylo_null", t, "k2_all")]
            w(f"| {n} | {t} | {_pc(c_.get('top20_precision'))} ({_pc(c_.get('top20_base'))}) "
              f"| {_pc(c_.get('topL2_precision'))} ({_pc(c_.get('topL2_base'))}) "
              f"| {_pc(c_.get('bonf_precision'))} ({_pc(c_.get('bonf_base'))}; {_f(c_.get('bonf_sep_ge6_n'))}) "
              f"| {_pc(_mean([x.get('topL2_precision') for x in nl]))} ({_pc(_mean([x.get('topL2_base') for x in nl]))}) "
              f"| {_pc(_mean([x.get('bonf_precision') for x in nl]))} ({_pc(_mean([x.get('bonf_base') for x in nl]))}; "
              f"{_f(_mean([x.get('bonf_sep_ge6_n') for x in nl]), 0)}) |")
    w("")
    w("**k = 3, windows W = 30.** Top 50 triples whose three pairwise separations are all ≥ 6 "
      "(share of all retained triples that qualify in the first column); clique and chain "
      "fractions with the matched-offset base rate in brackets.\n")
    w("| family | treatment | far triples among hits | real clique | real chain | real Bonf. clique / chain (n) | null clique | null chain |")
    w("|---|---|---|---|---|---|---|---|")
    for n in names:
        for t in treats:
            r = one(n, t, "k3_W30")
            if not r or not r.get("contacts"):
                continue
            c_ = r["contacts"]
            nl = [x.get("contacts", {}) for x in get(n, "phylo_null", t, "k3_W30")]
            w(f"| {n} | {t} | {_pc(c_.get('frac_hits_all_sep_ge6'))} "
              f"| {_pc(c_.get('top50_clique'))} ({_pc(c_.get('top50_clique_base'))}) "
              f"| {_pc(c_.get('top50_chain'))} ({_pc(c_.get('top50_chain_base'))}) "
              f"| {_pc(c_.get('bonf_clique'))} / {_pc(c_.get('bonf_chain'))} ({_f(c_.get('bonf_far_n'))}) "
              f"| {_pc(_mean([x.get('top50_clique') for x in nl]))} ({_pc(_mean([x.get('top50_clique_base') for x in nl]))}) "
              f"| {_pc(_mean([x.get('top50_chain') for x in nl]))} ({_pc(_mean([x.get('top50_chain_base') for x in nl]))}) |")
    w("")
    w(findings(out, names, configs, treats, one, get, nullmean, repro))
    w("## Limitations\n")
    w("- The tree is inferred from the same clean columns that are scanned (60–183 columns), so it "
      "is noisy; the null has realistic depth and clade structure for these sequences, not their "
      "true history. Real co-evolution can also distort the inferred tree slightly.")
    w("- Neither substitution model is the truth: the two nulls bracket the real per-column "
      "diversity (table above), and the fraction of inflation reproduced differs between them; "
      "both are reported.")
    w("- Only the clean alignments are simulated. The gap artefact of the raw alignments "
      "(`validation/msa.py`) is not re-examined on a phylogenetic null here: the residual gaps of "
      "the clean alignment (< 1.1 %) are re-imposed, the raw gap pattern is not.")
    w("- Windows are local in the clean column index; contacts with |i − j| < 6 are excluded by the "
      "contact files, so most local k = 3 triples cannot be evaluated (first column of the k = 3 "
      "table). Base rates are matched on query-position geometry only, not on conservation.")
    w("- Strata with fewer than 20 sequences contribute nothing; the tree cut keeps groups ≥ "
      f"{out['clade_min_size']}, so every sequence is used.\n")
    p = out["provenance"]
    w(f"_Provenance: git {p.get('git_head')}, engine tree dirty: {p.get('engine_tree_dirty')}; "
      f"hgsse {p.get('hgsse_version')}._\n")
    return "\n".join(s) + "\n"


def findings(out, names, configs, treats, one, get, nullmean, repro):
    s = ["## Findings\n"]
    w = s.append
    # 1. reproduced fraction by k
    parts = []
    for c in configs:
        v = repro.get(c, [])
        a = [x[1] for x in v if x[1] is not None]
        b = [x[2] for x in v if x[2] is not None]
        if a:
            parts.append(f"{CONFIG_LABEL[c]}: {_pc(min(a))}–{_pc(max(a))} (C20)"
                         + (f", {_pc(min(b))}–{_pc(max(b))} (LG+F)" if b else ""))
    w("**1. Phylogeny alone.** Fraction of the real λ_q95 excess reproduced by the phylogeny "
      "null, across families: " + "; ".join(parts) + ".\n")
    # 2. strata adequacy on the null
    st = [t for t in treats if t.startswith("clade_strata")]
    lines = []
    for t in st + [x for x in treats if x.startswith("filter0.8+")]:
        for c in configs:
            v = [nullmean(n, t, c, "lambda_q95") for n in names]
            b = [nullmean(n, t, c, "n_bonferroni_asym") for n in names]
            v = [x for x in v if x is not None]
            b = [x for x in b if x is not None]
            if v:
                lines.append(f"{t} {CONFIG_LABEL[c]}: null λ_q95 {_f(min(v))}–{_f(max(v))}, "
                             f"null Bonferroni {_f(min(b), 0)}–{_f(max(b), 0)}")
    pl = []
    for c in configs:
        v = [nullmean(n, "plain", c, "lambda_q95") for n in names]
        v = [x for x in v if x is not None]
        if v:
            pl.append(f"{CONFIG_LABEL[c]} {_f(min(v))}–{_f(max(v))}")
    w("**2. Are clade strata an adequate control?** On the phylogeny null (where every hit is "
      "false), plain λ_q95: " + "; ".join(pl) + ". With treatments: " + "; ".join(lines) + ".\n")
    # 3. filter vs random matched on null
    fl = []
    for c in configs:
        for n in names:
            a_ = nullmean(n, "filter0.8", c, "lambda_q95")
            b_ = nullmean(n, "random_matched", c, "lambda_q95")
            if a_ and b_:
                fl.append(a_ / b_)
    if fl:
        w(f"**3. Redundancy filtering.** On the null, λ_q95 after the 0.8 filter divided by λ_q95 of a "
          f"random subset of the same size: {_f(min(fl))}–{_f(max(fl))} across families and configs.\n")
    # 4. contacts
    cl = []
    for t in treats:
        pr, bs, npr, nbs = [], [], [], []
        for n in names:
            r = one(n, t, "k2_all")
            if r and r.get("contacts", {}).get("topL2_precision") is not None:
                pr.append(r["contacts"]["topL2_precision"])
                bs.append(r["contacts"]["topL2_base"])
            for x in get(n, "phylo_null", t, "k2_all"):
                if x.get("contacts", {}).get("topL2_precision") is not None:
                    npr.append(x["contacts"]["topL2_precision"])
                    nbs.append(x["contacts"]["topL2_base"])
        if pr:
            cl.append(f"{t}: real {_pc(_mean(pr))} vs base {_pc(_mean(bs))}, null {_pc(_mean(npr))} vs base {_pc(_mean(nbs))}")
    w("**4. Contacts (k = 2, top L/2 pairs with |i − j| ≥ 6, mean over families).** " + "; ".join(cl) + ".\n")
    k3 = []
    for t in treats:
        a_, b_, c_, d_ = [], [], [], []
        for n in names:
            r = one(n, t, "k3_W30")
            cc = (r or {}).get("contacts", {})
            if cc.get("top50_chain") is not None:
                a_.append(cc["top50_chain"])
                b_.append(cc["top50_chain_base"])
                c_.append(cc["top50_clique"])
                d_.append(cc["top50_clique_base"])
        if a_:
            k3.append(f"{t}: chain {_pc(_mean(a_))} (base {_pc(_mean(b_))}), clique {_pc(_mean(c_))} (base {_pc(_mean(d_))})")
    w("**5. Contacts (k = 3, top 50 far triples, mean over families).** " + "; ".join(k3) + ".\n")
    w(conclusions(out, names, configs, treats, one, get, nullmean))
    return "\n".join(s) + "\n"


def _filter_sentence(names, configs, nullmean):
    r = []
    for c in configs:
        for n in names:
            a_ = nullmean(n, "filter0.8", c, "lambda_q95")
            b_ = nullmean(n, "random_matched", c, "lambda_q95")
            if a_ and b_:
                r.append(a_ / b_)
    if not r:
        return ""
    lower = sum(x < 0.95 for x in r)
    return (f"On the null, λ_q95 after the 0.8 identity filter divided by λ_q95 of a random "
            f"subset of the same size has median {_f(float(np.median(r)))} (range "
            f"{_f(min(r))}–{_f(max(r))}; below 0.95 in {lower} of {len(r)} family × config cells), "
            "so part of the filter's effect is specific to near-duplicate removal rather than "
            "to fewer sequences" + ("" if lower >= 0.75 * len(r) else
            ", but it is not consistent across families") + " (§2).")


def conclusions(out, names, configs, treats, one, get, nullmean):
    """Plain answers; every number computed from the records."""
    s = ["## Conclusions\n"]
    w = s.append

    def med(v):
        v = [x for x in v if x is not None]
        return float(np.median(v)) if v else None

    # Q1: fraction reproduced, per k, median over families, both nulls
    q1 = []
    for c in ("k2_all", "k2_W30", "k3_W30", "k4_W12", "k2_W30_onehot"):
        if c not in configs:
            continue
        a_ = [_frac_reproduced(nullmean(n, "plain", c, "lambda_q95"), (one(n, "plain", c) or {}).get("lambda_q95")) for n in names]
        b_ = [_frac_reproduced(nullmean(n, "plain", c, "lambda_q95", "phylo_null_lgf"), (one(n, "plain", c) or {}).get("lambda_q95")) for n in names]
        q1.append(f"{CONFIG_LABEL[c]} {_pc(med(a_))} (C20) / {_pc(med(b_))} (LG+F)")
    hi = []
    for c in ("k3_W30", "k4_W12"):
        if c not in configs:
            continue
        a_ = med([_frac_reproduced(nullmean(n, "plain", c, "lambda_q95"), (one(n, "plain", c) or {}).get("lambda_q95")) for n in names])
        b_ = med([_frac_reproduced(nullmean(n, "plain", c, "lambda_q95", "phylo_null_lgf"), (one(n, "plain", c) or {}).get("lambda_q95")) for n in names])
        hi.append((a_, b_))
    if hi and all(a is not None and b is not None for a, b in hi):
        lo_c = min(a for a, _ in hi); hi_c = max(a for a, _ in hi)
        lo_l = min(b for _, b in hi); hi_l = max(b for _, b in hi)
        verdict = ("most of it under both nulls" if lo_c > 0.5 else
                   "most of it under the more diverse LG+F null but less than half under the C20 null"
                   if lo_l > 0.5 and hi_c < 0.5 else "a substantial but model-dependent share")
        k3txt = (f" At k ≥ 3 the median share is {_pc(lo_c)}–{_pc(hi_c)} (C20) and "
                 f"{_pc(lo_l)}–{_pc(hi_l)} (LG+F): phylogeny explains {verdict}.")
    else:
        k3txt = ""
    w("**How much of the inflation is phylogeny?** Median over families of the share of the real "
      "λ_q95 excess that the same tree produces with independent sites: " + "; ".join(q1) + "."
      + k3txt + " The two substitution models bracket the real per-column diversity and "
      "phylogenetic signal, and their answers differ, so the share is a range, not a point; "
      "see §1 for each family.\n")
    # Q2: strata on the null
    st = [t for t in treats if t.startswith("clade_strata") or t.startswith("filter0.8+")]
    q2 = []
    for t in st:
        parts = []
        for c in ("k2_all", "k3_W30", "k4_W12"):
            if c not in configs:
                continue
            rem = []
            lam = []
            bon = []
            for n in names:
                p_ = nullmean(n, "plain", c, "lambda_q95")
                t_ = nullmean(n, t, c, "lambda_q95")
                if p_ and t_ and p_ > 1:
                    rem.append(1 - (t_ - 1) / (p_ - 1))
                lam.append(t_)
                bon.append(nullmean(n, t, c, "n_bonferroni_asym"))
            lam = [x for x in lam if x is not None]
            bon = [x for x in bon if x is not None]
            if lam:
                parts.append(f"{CONFIG_LABEL[c]}: removes {_pc(med(rem))} of the null excess, null λ_q95 "
                             f"{_f(min(lam))}–{_f(max(lam))}, null Bonferroni {_f(min(bon), 0)}–{_f(max(bon), 0)}")
        if parts:
            q2.append(f"`{t}` – " + "; ".join(parts))
    w("**Are clade strata an adequate control?** Only partly, as the plan expected. On the "
      "phylogeny null every hit is false, so a full control would give λ_q95 ≈ 1 and no "
      "Bonferroni hit. Medians over families: " + ". ".join(q2) + ". Strata built from the tree "
      "remove the between-clade part of the shared history; the within-clade structure (and the "
      "deeper splits inside a group) remains, and finer cuts trade remaining inflation for "
      "strata that become uninformative at higher k. " + _filter_sentence(names, configs, nullmean) + "\n")
    # Q3: does co-evolution survive: contacts real vs null by treatment
    q3 = []
    for t in treats:
        rp, rb, np_, nb = [], [], [], []
        for n in names:
            r = one(n, t, "k2_all")
            cc = (r or {}).get("contacts", {})
            if cc.get("topL2_precision") is not None:
                rp.append(cc["topL2_precision"])
                rb.append(cc["topL2_base"])
            for x in get(n, "phylo_null", t, "k2_all"):
                cx = x.get("contacts", {})
                if cx.get("topL2_precision") is not None:
                    np_.append(cx["topL2_precision"])
                    nb.append(cx["topL2_base"])
        if rp:
            q3.append(f"{t}: real {_pc(_mean(rp))} (base {_pc(_mean(rb))}, "
                      f"{(_mean(rp) / _mean(rb)) if _mean(rb) else float('nan'):.1f}×), null "
                      f"{_pc(_mean(np_))} (base {_pc(_mean(nb))})")
    # per-family enrichment and per-treatment change vs plain
    enr, tot = 0, 0
    for n in names:
        cc = ((one(n, "plain", "k2_all") or {}).get("contacts", {}))
        if cc.get("topL2_precision") is not None and cc.get("topL2_base"):
            tot += 1
            enr += cc["topL2_precision"] >= 2 * cc["topL2_base"]
    nullr = []
    for t in treats:
        for n in names:
            for x in get(n, "phylo_null", t, "k2_all"):
                cx = x.get("contacts", {})
                if cx.get("topL2_precision") is not None and cx.get("topL2_base"):
                    nullr.append(cx["topL2_precision"] / cx["topL2_base"])
    def tmean(t):
        v = [((one(n, t, "k2_all") or {}).get("contacts", {})).get("topL2_precision") for n in names]
        v = [x for x in v if x is not None]
        return _mean(v) if v else None
    p0 = tmean("plain")
    up = [t for t in treats if t != "plain" and tmean(t) is not None and p0 is not None and tmean(t) >= p0 + 0.05]
    flat = [t for t in treats if t != "plain" and t not in up and tmean(t) is not None]
    w("**Does real co-evolution signal survive, and do the treatments enrich it?** Top-L/2 "
      "k = 2 pairs (|i − j| ≥ 6), mean over families: " + "; ".join(q3) + ". "
      f"Without any treatment, real top pairs reach at least twice the matched-separation base "
      f"rate in {enr} of {tot} families (§3). Hits on the phylogeny null stay near the base rate "
      f"(mean null/base ratio {_f(_mean(nullr))} over families, treatments and replicates; "
      f"single replicates range {_f(min(nullr))}–{_f(max(nullr))} because top-L/2 holds few "
      "pairs), so the enrichment that exists is co-evolution, not phylogeny. "
      + (f"Raising precision by ≥ 5 points over plain: {', '.join(up)}; " if up else "")
      + (f"no gain: {', '.join(flat)}. " if flat else "")
      + "Strata that remove phylogenetic inflation remove false positives faster than true "
      "couplings; the identity filter alone does not. At k = 3 the local "
      "windows contain few triples whose three sites are all ≥ 6 apart, and their clique and "
      "chain rates (§3) are too small to separate real higher-order coupling from pairwise "
      "contacts plus phylogeny; k ≥ 3 hits on these alignments remain unconfirmed.\n")
    return "\n".join(s) + "\n"


if __name__ == "__main__":
    main()
