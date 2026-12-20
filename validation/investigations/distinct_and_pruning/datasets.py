"""Dataset builders for the investigation (read-only inputs; derived caches go under this
worktree's validation/cache/distinct_and_pruning/).

Each builder returns a dict: name, ds (hgsse.Dataset), note, and optional strata labels.
"""
from __future__ import annotations

import gzip
import os
import subprocess

import numpy as np

from common import MAIN_CACHE, REPO, hgsse

CACHE = os.path.join(REPO, "validation", "cache", "distinct_and_pruning")
SELEX_DIR = "/home/oliver/data/selex"
VCF21 = ("/home/oliver/code/Multicollis-maximalis/scratch/cld823_comp_susie_panel/data/mage/"
         "chr21.phased.vcf.gz")


def yeast(n_markers=3000, start=0, pruned=False):
    z = np.load(os.path.join(MAIN_CACHE, "yeast_slice.npz"))
    X = np.unpackbits(z["X_packed"], axis=1, count=int(z["n_markers"]))
    if pruned:
        sel = np.sort(z["pruned"])
        X = X[:, sel]
        name = f"yeast_pruned{X.shape[1]}"
    else:
        X = X[:, start:start + n_markers]
        name = f"yeast_raw{n_markers}"
    ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=0.05)
    return dict(name=name, ds=ds, note=f"BYxRM segregants M={X.shape[0]}, markers in genome "
                f"order{' (validation pruned set)' if pruned else f' {start}..{start + n_markers}'}")


def g1k_common(n_snps=1500, subset="EUR", strata=False):
    z = np.load(os.path.join(MAIN_CACHE, "human_ld_slice.npz"), allow_pickle=False)
    H = np.unpackbits(z["haps_packed"], axis=1, count=int(z["n_snps"]))
    chrom = z["chrom"].astype(str)
    sel = np.flatnonzero(chrom == "chr21")[:n_snps]
    sup = z["hap_super"].astype(str)
    rows = (sup == subset) if subset != "ALL" else (sup != "NA")
    Hs = H[np.ix_(rows, sel)]
    ds = hgsse.Dataset.from_numpy(Hs, alphabet="binary", reduction="native", min_maf=0.05)
    out = dict(name=f"1kG_common_{subset}{n_snps}", ds=ds,
               note=f"1000 Genomes chr21 haplotypes ({subset}, M={Hs.shape[0]}), first {n_snps} "
               "SNPs of the human_ld cache (MAF >= 0.05 in every super-population)")
    if strata:
        out["strata"] = sup[rows]
    return out


def _g1k_rare_cache(n_keep=3000, min_mac=2):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"g1k_rare_chr21_EUR_{n_keep}.npz")
    if os.path.exists(path):
        return path
    z = np.load(os.path.join(MAIN_CACHE, "human_ld_slice.npz"), allow_pickle=False)
    eur = z["hap_super"].astype(str) == "EUR"
    proc = subprocess.Popen(["gzip", "-dc", VCF21], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, bufsize=1 << 22)
    kept, pos = [], []
    n_samp = None
    try:
        for line in proc.stdout:
            if line[:1] == b"#":
                if line.startswith(b"#CHROM"):
                    n_samp = len(line.rstrip(b"\n").split(b"\t")) - 9
                    assert 2 * n_samp == eur.shape[0]
                continue
            parts = line.split(b"\t", 9)
            p = int(parts[1])
            if p < 15_000_000:
                continue
            ref, alt, filt, fmt = parts[3], parts[4], parts[6], parts[8]
            if not (len(ref) == 1 and len(alt) == 1 and filt == b"PASS" and fmt == b"GT"):
                continue
            if pos and p == pos[-1]:
                kept.pop(); pos.pop()          # multi-record site: drop
                continue
            g = np.frombuffer(parts[9], dtype=np.uint8)[:4 * n_samp - 1]
            a, sep, b = g[0::4], g[1::4], g[2::4]
            if not (np.all(sep == ord("|")) and np.all((a == 48) | (a == 49))
                    and np.all((b == 48) | (b == 49))):
                continue
            h = np.empty(2 * n_samp, np.uint8)
            h[0::2] = a - 48
            h[1::2] = b - 48
            he = h[eur]
            mac = min(int(he.sum()), int(he.shape[0] - he.sum()))
            if mac < min_mac:
                continue
            kept.append(he)
            pos.append(p)
            if len(kept) >= n_keep:
                break
    finally:
        proc.kill()
        proc.wait()
    H = np.stack(kept, axis=1)
    np.savez_compressed(path, haps_packed=np.packbits(H, axis=1), n=H.shape[1],
                        pos=np.asarray(pos))
    return path


def g1k_rare(n_keep=3000, min_maf=0.002):
    z = np.load(_g1k_rare_cache(n_keep))
    H = np.unpackbits(z["haps_packed"], axis=1, count=int(z["n"]))
    ds = hgsse.Dataset.from_numpy(H, alphabet="binary", reduction="native", min_maf=min_maf)
    return dict(name=f"1kG_rare_EUR_maf{min_maf}", ds=ds,
                note=f"1000 Genomes chr21 EUR haplotypes (M={H.shape[0]}), {n_keep} consecutive "
                f"biallelic SNPs from 15 Mb with EUR minor count >= 2, engine min_maf={min_maf}")


def _read_fasta(path):
    seqs, cur = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                cur = []
            elif line:
                cur.append(line)
    if cur:
        seqs.append("".join(cur))
    return seqs


def selex(tf="ALX3_TGCAAG20NGA_AE", reduction="onehot"):
    fg = _read_fasta(os.path.join(SELEX_DIR, tf, "fg.fa"))
    dd = hgsse.samples.collapse_duplicates(fg)
    seqs = dd.unique
    ds = hgsse.Dataset.from_numpy(seqs, alphabet="DNA", reduction=reduction, missing="major",
                                  min_maf=0.05)
    return dict(name=f"SELEX_{tf.split('_')[0]}_{reduction}", ds=ds,
                note=f"HT-SELEX {tf} foreground after duplicate collapsing (M={len(seqs)} of "
                f"{len(fg)} reads), {reduction}, min_maf 0.05")


def msa(fam="fs_fam_3uyi_3uyi", reduction="onehot", missing="major", min_maf=0.05):
    A = np.load(os.path.join(MAIN_CACHE, f"msa_{fam}.npy"))
    ds = hgsse.Dataset.from_numpy(A, alphabet="protein", reduction=reduction, missing=missing,
                                  min_maf=min_maf)
    tag = "" if min_maf == 0.05 else f"_maf{min_maf}"
    return dict(name=f"MSA_{fam.split('_')[2]}_{reduction}{tag}", ds=ds,
                note=f"Pfam-style MSA {fam} (M={A.shape[0]}, L={A.shape[1]}), {reduction}, "
                f"missing={missing}, min_maf {min_maf}"
                + (" (as validation/msa.py)" if min_maf == 0.05 else ""))


def synth_rare(M=2000, L=400, seed=20261220, min_maf=0.002):
    """Sparse rare-variant haplotypes: a coalescent-free mosaic. 20 founder haplotypes with
    log-uniform derived frequencies in [1/M, 0.05]; each sample copies founders in blocks
    (switch prob 0.05 per site), then derived alleles are dropped at random to reach the
    target frequency. Gives LD blocks among rare variants."""
    rng = np.random.default_rng(seed)
    f = np.exp(rng.uniform(np.log(1.0 / M), np.log(0.05), L))
    X = (rng.random((M, L)) < f[None, :]).astype(np.uint8)
    # LD: copy a random earlier site's column (with noise) for 30 % of sites
    for j in range(1, L):
        if rng.random() < 0.3:
            src = rng.integers(max(0, j - 5), j)
            keep = rng.random(M) < 0.9
            X[:, j] = np.where(keep, X[:, src], X[:, j])
    ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=min_maf)
    return dict(name="synth_rare", ds=ds,
                note=f"synthetic rare variants M={M}, L={L}, derived freq log-uniform in "
                f"[1/M, 0.05], 30 % of sites noisy copies of a site <= 5 back; min_maf={min_maf}")
