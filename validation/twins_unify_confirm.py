#!/usr/bin/env python
"""Twins variant S: confirmatory run (pre-specified; plan, "Twins variant S: confirmatory run").

Run from the repository root (CPU; at most --workers processes, one native thread each):

    .venv/bin/python validation/twins_unify_confirm.py            # full -> results/twins_unify_confirm.{json,md}
    .venv/bin/python validation/twins_unify_confirm.py --quick    # results/twins_unify_confirm.quick.* (< 2 min)
    .venv/bin/python validation/twins_unify_confirm.py --md-only  # re-render the .md from the .json

Nothing in the library changes. Every quantity is computed here from the public
`twin_background` result (`twin_columns`, `aggregate`) and the native cell tables.

Why
---
validation/twins_unify.py found, post hoc, an engine it called S: twins chosen with the
library's shift-only widening levels at every order k (no MAF-tolerance level anywhere, so no
k = 3 exception, and no k = 2 short-sequence scope), and the target ranked among its twins on
a seeded randomised exact conditional p-value instead of raw g2. On the 38 gated design x k
rows of that script S passed the calibration gate in 35 against 27 for the current defaults
and failed none that the defaults pass, but lost k = 3 twin supply in 11 designs. S was not
pre-specified and was scored on the rows that suggested it. This script is the confirmatory
test: fresh seeds and new designs, gates fixed below before the runs.

Engines (frozen; imported from validation/twins_unify.py, nothing retuned)
--------------------------------------------------------------------------
A  current defaults: `twin_background(..., widen` unset, `search="staged")`, ranked on g2;
   z_rank = the library's `aggregate["z_rank"]` (checked equal to the script's g2 rank).
R  the same twins as A, ranked on the randomised exact conditional p (isolates the
   statistic change; keeps the k = 3 tolerance exception and the per-k ladders).
S  twins from `twin_background(..., widen=SHIFT_ONLY)` at k = 2 and k = 3 and from the
   defaults at k >= 4, ranked on the randomised exact conditional p.
Reading of S that twins_unify.py actually ran (where its text is ambiguous): "shift-only at
every k" is the script's "tight" arm, `LOOSE_OF = {2: "shift", 3: "shift", 4: "defaults"}`:
explicit `widen=((2,1),(4,1),(8,1),(16,1))` at k = 2 and 3 (scope "all": every target short
of twins, any sequence length), `widen` unset at k = 4 (the library's k >= 4 "auto" levels,
the same four shift-only levels). `search="staged"`, its default `max_shift`, its
short-sequence `min_shift` fallback and `maf_tol=0.1` are kept. The pivot is
`twins_unify.pivots` / `tuple_stats` (exact conditional null of the k-way term given all
(k-1)-way margins, summed within 14 conditional sds of the mode), statistic
`rand = -log(p_less + V p_eq)`, V ~ U(0, 1) drawn from a numpy Generator seeded per
(design, k, set); targets are drawn first, then each engine's twins; the rank is
`twins_unify.z_rank` (ties 1/2; targets without twins left out; variance n(n+2)/12).
Secondary (reported, not gated): "Sg" = S's twins ranked on g2 (the twin rule change alone);
"R16" / "S16" = the rank averaged over 16 internal draws of V (G5).
Checks run on every set: the library's z_rank equals the script's g2 rank for A; at k = 4,
on the first 3 sets of each row, the default twins equal those of an explicit
`widen=SHIFT_ONLY`; the log-domain re-draw used for G5 reproduces `twins_unify.pivots`'s
randomised p for the same V.

Data (fresh evidence only)
--------------------------
Set indices start at S0 = 300,000 for every design (twins_unify used 0-499; the other twins
scripts' confirmations use 100,000+), so every random draw (targets, synthetic data,
permutations, library seeds, V) is new. Designs (n sets; k):
 (old = design used in twins_unify, fresh seeds)
  syn_long_rho0.5, syn_short_L200_rho0.2, syn_span60_L200 (repro_twins_nearest) k 2-4;
  syn_k4cross k 4; syn_rare_iid_L200 k 2-4; g1k_EUR_cross k 2-4 (500 sets at k 4, as
  twins_unify); g1k_AFR_cross k 4; g1k_EUR_seg100, coal_EUR_seg100 k 2-4;
  hgdp_shuffled_drop0.3 k 2-3; msa_null_3uyi, msa_null_4cmq k 2-4; chrmt_perm_compact
  k 2-4; mlst_adk_null, mlst_fumC_null k 2-3.  (38 rows)
 (old design, new k)  g1k_AFR_cross k 2-3.  (2 rows)
 (new designs)  syn_long_rho0.9 (slow LD), syn_short_L300_runs_rho0.6,
  syn_rare_iid_L400_M2000 k 2-4; g1k_AFR_seg100, g1k_EUR_seg300, g1k_AFR_seg300,
  coal_EUR_seg300 (other segments / populations; twins_k3_exception builders) k 2-4;
  yeast_cross k 2-4; msa_null_4aal, msa_null_1miq (other phylogeny nulls) k 2-4;
  hgdp_shuffled_drop0.1 k 2-3; mlst_{abcZ, aroE, gdh, pdhC, pgm}_null k 2-3;
  pfam_{sh3_1, pdz, ww, zf_c2h2}_{full, seed}_null k 2-3; chrmt_perm_superpop_maf01
  k 2-4; avgfp_permuted k 2-4.  (64 rows)
 200 sets per row unless stated. 104 rows in all, 64 (62 %) from designs not in
 twins_unify. Not used (as instructed): HIVdb, GB1, SELEX, SARS-CoV-2, Pf7, CRyPTIC.
Gated rows: every row above (all are nulls) except where A is degenerate: fewer than 5 used
targets per set on average or fewer than min(50, half the row's sets) sets with a finite
z_rank (twins_unify counted such rows; here they are listed and left out of G1 / G2). A row where A is not degenerate
but R or S is counts as a non-pass for that engine in G1 (not as "high" in G2).

Per-row null gate (as twins_unify / twins_k3_exception / twins_external)
-------------------------------------------------------------------------
pass iff |mean z_rank| <= 0.15 and the number of sets with z_rank > 1.6449 (p_rank < 0.05)
lies inside the exact binomial 95 % range for that row's number of sets with a finite z
(200 sets: 4-16; 500: 16-35; 1000: 37-64). "high" = rejections above the range or mean
> +0.15; "low" otherwise. Secondary, reported: the validation/twins.py gate (|mean| <= 0.2,
sd in 0.85-1.15, rejections in range).
Per-row false-fail probability of a perfectly calibrated row (z i.i.d. N(0, 1), Monte Carlo
200,000 reps): 200 sets p0 = 0.062 (of which "high" 0.037); 500 sets 0.040 (0.020);
100 sets 0.143. The script recomputes p0 for each row's n by the same Monte Carlo (seeded).

Gates (fixed before any run beyond a smoke test)
------------------------------------------------
G1 calibration. Over the gated rows of the primary (200-set) runs: (i) S fails no more rows
   than A; (ii) the number of rows where S fails and A passes is at most the 95th
   percentile of the Poisson-binomial count with per-row probability p0_i (1 - p0_i)
   (independent false fails of A and S; generous to S since A and S share targets). For
   90-104 gated rows at 200 sets this is 9-10 (computed by the script from the rows
   actually gated). G1 passes iff (i) and (ii).
G2 anti-conservative safety. No gated row where S fails "high" and A does not fail
   "high". Literal reading on the primary runs is reported, but noise alone gives such a
   row with probability ~0.035 per row (about 3-4 expected over 100 independent rows), so
   every such row (and every row where S or R fails while A passes) is re-run on 1,000
   further disjoint sets (indices from 400,000; all engines) and the G2 verdict uses the
   confirmation runs: G2 passes iff no confirmed row has S "high" while A is not "high".
G3 power. Planted-XOR designs of twins_unify / repro_twins_nearest gate 4 (k = 2: eps 0.03,
   60 targets; k = 3: 0.015, 250; k = 4: 0.03, 15; binary_ld M 1000, MAF 0.2-0.5, rho 0.3,
   spacing 40), 1,000 sets per k (twins_unify: 400), new seeds. Power = share of sets with
   z_rank > 1.6449. G3 passes iff |power_S - power_A| <= 0.03 at every k (the literal
   "within"); the one-sided reading (power_S >= power_A - 0.03) is reported too.
G4 supply (reported, not pass/fail). Per row: mean twins per valid identifiable target and
   share of those targets with none, A (= R) and S. Flag every row where S has fewer than
   half A's twins or more than 10 percentage points more targets with none. Power on the
   flagged rows: the same design (fresh sets, indices from 500,000) with an XOR planted into
   every target (`plant_xor`, eps_mode "added", parity "auto", on_infeasible "clip") in the
   binary matrix (`Dataset.unpack()`, invalid columns zeroed, rebuilt with min_maf just
   below the smallest valid MAF so validity is unchanged except where planting moves a
   target column), eps in {0.01, 0.03} at every k, 100 sets per eps; power of A, R, S.
G5 seed stability (reported). For every set, the V draws are redone with 20 seeds; per row:
   mean over sets of the sd of z_rank across seeds; P(two seeds disagree on the 5 %
   decision) = mean over sets of 2 q (1 - q) 20/19 (q = share of seeds rejecting); share of
   sets whose decision is not unanimous. Headline sets: the null g1k_EUR_cross k = 4 row
   and the planted G3 sets (k = 2, 3, 4). The same for the rank averaged over 16 draws
   (20 replicates of 16). Reading fixed in advance: the instability is "material" if
   P(disagree) > 0.01 on a headline set; averaging over 16 "removes it" if P(disagree)
   <= 0.005 on every headline set AND S16 / R16 pass the per-row gate on at least as many
   gated rows as S / R (averaging shrinks the rank variance, so it can be conservative).
   Cost: the measured wall-clock of the 16 draws relative to the single draw.
G6 cost (reported). Single-threaded wall-clock, after the pool has finished (the machine
   was shared with another agent's benchmarks): native g2 scoring per tuple, the pivot
   per tuple, one `twin_background` call (40 targets, 8 twins, L 400) and the pivot for
   its 360 tuples, for k = 2..6, M in {1,000, 20,000, 300,000}, MAF spectrum "typical"
   (U(0.05, 0.5)) and "worst" (all 0.5: largest minimum cell, longest exact support).
   Exact support length (smallest +cell + smallest -cell + 1) and the summed window are
   reported. A fallback is "needed" if at any (k, M) the pivot for the call's tuples costs
   more than the whole current `twin_background` call (i.e. would more than double it).
Overall: S is "confirmed" iff G1, G2 and G3 pass, where a G3 failure only on the upside
(power_S > power_A + 0.03 at some k, never below power_A - 0.03) is reported as such and
does not by itself block confirmation (a power gate guards against loss); G4-G6 are reported
with it. R is scored by the same gates and reported alongside S everywhere.
--quick: three rows (syn_rare_iid_L200 k 3, msa_null_3uyi k 2, syn_k4cross k 4) x 20 sets,
40 power sets per k, the G4 planted check on syn_rare_iid_L200 k 3 (4 sets per eps), G6 at
M 1,000 and k 2, 4 only; a smoke test, no verdict is read from it.

Deviation rule: any change after the first commit of this file is listed in the plan entry.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")   # native calls with n_threads=0 use one thread

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
from scipy import special, stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "repro"))

import hgsse  # noqa: E402
from hgsse import calibrate as cal  # noqa: E402
from hgsse import synth  # noqa: E402

import twins_unify as tu  # noqa: E402  (frozen engine S: pivots, tuple_stats, z_rank, lib_twins)

RESULTS = os.path.join(HERE, "results")
SEED = 20261221
S0 = 300_000                 # first set index of the primary runs
S0_CONFIRM = 400_000         # confirmation runs (G2)
S0_PLANT = 500_000           # planted versions of the G4-flagged rows
N_SEEDS = 20                 # G5 re-draws
N_AVG = 16                   # G5 internal draws averaged
Z05 = float(stats.norm.isf(0.05))
SHIFT_ONLY = tu.SHIFT_ONLY
N_TWINS = tu.N_TWINS
PLANT_EPS = (0.01, 0.03)

D = {}                       # data shared with the workers by fork


def log(msg):
    print(msg, flush=True)


def crc(x):
    return zlib.crc32(str(x).encode())


# =======================================================================================
# Designs
# =======================================================================================
DESIGNS = {}


def _add(name, **kw):
    kw.setdefault("sets", 200)
    DESIGNS[name] = kw


# --- designs of twins_unify (fresh seeds)
_add("syn_long_rho0.5", src="repro", fn="d_long", kw=dict(rho=0.5), ks=(2, 3, 4), old=True,
     family="synthetic", label="LD chain L 3,000, rho 0.5 (d_long)")
_add("syn_short_L200_rho0.2", src="repro", fn="d_short", kw=dict(L=200, pattern="random", rho=0.2),
     ks=(2, 3, 4), old=True, family="synthetic", label="short chain L 200, half invalid (d_short)")
_add("syn_span60_L200", src="repro", fn="d_span", kw=dict(L=200), ks=(2, 3, 4), old=True,
     family="synthetic", label="tuples spanning >= 60 % of L 200 (d_span)")
_add("syn_k4cross", src="repro", fn="d_k4cross", kw={}, ks=(4,), old=True, family="synthetic",
     label="k = 4 cross 2 + 2 (test_twins_k4_calibration)")
_add("syn_rare_iid_L200", src="rare", kw={}, ks=(2, 3, 4), old=True, family="synthetic",
     label="i.i.d. MAF log-uniform 0.01-0.5, L 200, half invalid")
_add("g1k_EUR_cross", src="q1", sub="EUR_F", seed0=11, ks=(2, 3, 4), old=True,
     family="1000G / coalescent / HGDP / yeast", label="1000G EUR founders chr21 x chr22 (twins.py Q1)",
     sets_k={4: 500})
_add("g1k_AFR_cross", src="q1", sub="AFR_F", seed0=11, ks=(2, 3, 4), old=True, old_ks=(4,),
     family="1000G / coalescent / HGDP / yeast", label="1000G AFR founders chr21 x chr22 (twins.py Q1)")
for _n, _key in (("g1k_EUR_seg100", "g1k_EUR_F_seg100"), ("coal_EUR_seg100", "coal_EUR_seg100")):
    _add(_n, src="k3x", key=_key, ks=(2, 3, 4), old=True, family="1000G / coalescent / HGDP / yeast",
         label=f"{_key} (twins_k3_exception)")
_add("hgdp_shuffled_drop0.3", src="k3x", key="hgdp_shuffled_drop0.3", ks=(2, 3), old=True,
     family="1000G / coalescent / HGDP / yeast", label="HGDP chr21 permuted within sites, drop 0.3")
for _f in ("3uyi_3uyi", "4cmq_4zt0"):
    _add(f"msa_null_{_f[:4]}", src="k3x", key=f"msa_null_{_f}", ks=(2, 3, 4), old=True,
         family="phylogeny nulls (protein MSA)", label=f"{_f[:4]} AliSim phylogeny null")
_add("chrmt_perm_compact", src="ext", key="chrmt_perm_superpop_compact", ks=(2, 3, 4), old=True,
     family="chrMT permuted in super-pop.", label="1000G chrMT compact, permuted within super-pop.")
for _l in ("adk", "fumC"):
    _add(f"mlst_{_l}_null", src="ext", key=f"mlst_{_l}_null", ks=(2, 3), old=True,
         family="MLST phylogeny nulls", label=f"Neisseria MLST {_l} AliSim null", tools=True)
# --- new designs
_add("syn_long_rho0.9", src="repro", fn="d_long", kw=dict(rho=0.9), ks=(2, 3, 4), old=False,
     family="synthetic", label="slow-LD chain L 3,000, rho 0.9 (d_long)")
_add("syn_short_L300_runs_rho0.6", src="repro", fn="d_short",
     kw=dict(L=300, pattern="runs", rho=0.6), ks=(2, 3, 4), old=False, family="synthetic",
     label="short chain L 300, invalid runs, rho 0.6 (d_short)")
_add("syn_rare_iid_L400_M2000", src="rare", kw=dict(L=400, M=2000), ks=(2, 3, 4), old=False,
     family="synthetic", label="i.i.d. MAF log-uniform 0.01-0.5, L 400, M 2,000, half invalid")
for _key in ("g1k_AFR_F_seg100", "g1k_EUR_F_seg300", "g1k_AFR_F_seg300", "coal_EUR_seg300"):
    _add(_key.replace("_F_", "_"), src="k3x", key=_key, ks=(2, 3, 4), old=False,
         family="1000G / coalescent / HGDP / yeast", label=f"{_key} (twins_k3_exception)")
_add("yeast_cross", src="k3x", key="yeast_cross", ks=(2, 3, 4), old=False,
     family="1000G / coalescent / HGDP / yeast", label="yeast BYxRM, k chromosomes")
for _f in ("4aal_4aan", "1miq_1qs8"):
    _add(f"msa_null_{_f[:4]}", src="k3x", key=f"msa_null_{_f}", ks=(2, 3, 4), old=False,
         family="phylogeny nulls (protein MSA)", label=f"{_f[:4]} AliSim phylogeny null")
_add("hgdp_shuffled_drop0.1", src="k3x", key="hgdp_shuffled_drop0.1", ks=(2, 3), old=False,
     family="1000G / coalescent / HGDP / yeast", label="HGDP chr21 permuted within sites, drop 0.1")
for _l in ("abcZ", "aroE", "gdh", "pdhC", "pgm"):
    _add(f"mlst_{_l}_null", src="ext", key=f"mlst_{_l}_null", ks=(2, 3), old=False,
         family="MLST phylogeny nulls", label=f"Neisseria MLST {_l} AliSim null", tools=True)
for _f in ("sh3_1", "pdz", "ww", "zf_c2h2"):
    for _a in ("full", "seed"):
        _add(f"pfam_{_f}_{_a}_null", src="ext", key=f"pfam_{_f}_{_a}_null", ks=(2, 3), old=False,
             family="phylogeny nulls (Pfam)", label=f"Pfam {_f} {_a} AliSim null", tools=True)
_add("chrmt_perm_maf01", src="ext", key="chrmt_perm_superpop_maf01", ks=(2, 3, 4), old=False,
     family="chrMT permuted in super-pop.", label="1000G chrMT min_maf 0.01, permuted within super-pop.")
_add("avgfp_permuted", src="ext", key="avgfp_permuted", ks=(2, 3, 4), old=False,
     family="mutagenesis library (permuted)", label="avGFP library permuted within sites (M 302,998)")


def is_old(name, k):
    p = DESIGNS[name]
    return bool(p["old"]) and k in p.get("old_ks", p["ks"])


def n_sets(name, k):
    p = DESIGNS[name]
    return p.get("sets_k", {}).get(k, p["sets"])


def build(name, k, s):
    """(ds, targets as columns, twin kwargs, library seed) for set index s."""
    p = DESIGNS[name]
    src = p["src"]
    if src == "repro":
        import repro_twins_nearest as rn
        fn = rn.FNS[p["fn"]]
        ds, T, tk = fn(s, **p["kw"]) if p["fn"] == "d_k4cross" else fn(s, k=k, **p["kw"])
        return ds, np.asarray(T, np.int64), dict(tk), s
    if src == "rare":
        ds, T, tk = tu.rare_design(s, k, **p["kw"])
        return ds, T, dict(tk), s
    if src == "k3x":
        import twins_k3_exception as kx
        ds, T, tk, _ = kx.build(p["key"], k, s)
        return ds, np.asarray(T, np.int64), dict(tk), 1000 * k + s
    if src == "ext":
        import twins_external as te
        ds, T, _ = te.build(p["key"], k, s)
        return ds, np.asarray(T, np.int64), {}, 1000 * k + s
    if src == "q1":
        import twins as tw
        hd = D["hd"]
        ds = D["q1ds"][p["sub"]]
        rng = np.random.default_rng([SEED, crc(name), k, s])
        T = np.asarray(tw.draw_identifiable(ds, tw.gen_cross(hd["n1"], hd["n2"], k), 200, rng),
                       np.int64)
        return ds, T, dict(blocks=tw.CROSS_BLOCKS[k], block_shift="independent"), \
            (p["seed0"] + k) * 1000 + s
    raise KeyError(name)


def load(names, quick):
    t0 = time.time()
    srcs = {DESIGNS[n]["src"] for n in names}
    if "k3x" in srcs:
        import twins_k3_exception as kx
        kx.load_for([DESIGNS[n]["key"] for n in names if DESIGNS[n]["src"] == "k3x"], quick)
    if "ext" in srcs:
        import twins_external as te
        te.PHYLO_THREADS = 6
        for n in names:
            p = DESIGNS[n]
            if p["src"] != "ext":
                continue
            data = te.DESIGNS[p["key"]]["data"]
            if data == "chrmt":
                tu.load_chrmt_matrix(te)
            else:
                te.load_data(data)
    if "q1" in srcs:
        import twins as tw
        hd = tw.human_data(5000)
        D["hd"] = hd
        D["q1ds"] = {}
        for n in names:
            p = DESIGNS[n]
            if p["src"] == "q1" and p["sub"] not in D["q1ds"]:
                X = hd["H"][tw.human_mask(hd, p["sub"])]
                D["q1ds"][p["sub"]] = tw.dset(tw.pad_chr(X, hd["n1"]))
    log(f"data loaded ({', '.join(sorted(srcs))}) in {time.time() - t0:.1f} s")


def tools_ok():
    return tu.tools_ok()


# =======================================================================================
# Log-domain pieces of the exact conditional p (for re-drawing V; checked against tu.pivots)
# =======================================================================================
def pivot_parts(tables, delta, width_sd=14.0, chunk_elems=3_000_000):
    """Per table: a = log P(u less probable than observed), b = log P(u as probable), both
    relative to the window total, exactly as twins_unify.pivots computes them (same window,
    tolerance and u = 0 handling), so that log_rand = logaddexp(a, b + log V)."""
    C = np.ascontiguousarray(tables, np.int64)
    n, nc = C.shape
    a_out, b_out = np.full(n, np.nan), np.full(n, np.nan)
    if n == 0:
        return a_out, b_out
    k = int(round(math.log2(nc)))
    s = tu.sign_vector(k)
    hi = C[:, s > 0].min(axis=1)
    lo = -C[:, s < 0].min(axis=1)
    d = np.asarray(delta, np.float64)
    m = C - d[:, None] * s[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        V = (1.0 / np.where(m > 0, m, np.nan)).sum(axis=1)
    sd0 = np.where(np.isfinite(V) & (V > 0), 1.0 / np.sqrt(V), 1.0)
    half = np.ceil(width_sd * sd0 + 6.0).astype(np.int64)
    wlo = np.maximum(lo, np.floor(d).astype(np.int64) - half)
    whi = np.minimum(hi, np.ceil(d).astype(np.int64) + half)
    wlo = np.minimum(wlo, whi)
    width = whi - wlo + 1
    logp0 = -special.gammaln(C + 1.0).sum(axis=1)
    order = np.argsort(width, kind="stable")
    ws = width[order]
    i = 0
    while i < n:
        step = max(1, chunk_elems // max(1, int(ws[i]) * nc))
        while step > 1 and step * int(ws[min(n - 1, i + step - 1)]) * nc > chunk_elems:
            step = max(1, chunk_elems // max(1, int(ws[min(n - 1, i + step - 1)]) * nc))
        idx = order[i:i + step]
        wmax = int(width[idx].max())
        u = wlo[idx, None] + np.arange(wmax)[None, :]
        ok = u <= whi[idx, None]
        cells = C[idx, None, :] - u[:, :, None] * s[None, None, :]
        cells = np.where(ok[:, :, None], cells, 0)
        lp = -special.gammaln(cells + 1.0).sum(axis=2)
        lp = np.where(ok, lp, -np.inf)
        lz = special.logsumexp(lp, axis=1)
        l0 = logp0[idx]
        eps = 1e-9 * np.maximum(1.0, np.abs(l0))
        less = lp < (l0 - eps)[:, None]
        eq = np.abs(lp - l0[:, None]) <= eps[:, None]
        inwin = (wlo[idx] <= 0) & (0 <= whi[idx])
        l_less = special.logsumexp(np.where(less, lp, -np.inf), axis=1)
        l_eq = special.logsumexp(np.where(eq, lp, -np.inf), axis=1)
        l_eq = np.where(inwin, l_eq, np.logaddexp(l_eq, l0))
        a_out[idx] = l_less - lz
        b_out[idx] = l_eq - lz
        i += idx.size
    return a_out, b_out


def rand_from_parts(a, b, v):
    """-log randomised p from the parts (as tu.pivots: v floored at 1e-300, log p <= 0)."""
    with np.errstate(invalid="ignore"):
        lr = np.minimum(np.logaddexp(a, b + np.log(np.maximum(v, 1e-300))), 0.0)
    return -lr


def stats_for(ds, cols, rng):
    """tu.tuple_stats plus the log-domain parts and the V that tu.pivots drew (for the
    reproduction check)."""
    cols = np.ascontiguousarray(cols, np.int64)
    r2 = copy.deepcopy(rng)
    st = tu.tuple_stats(ds, cols, rng)
    sc = tu.score(ds, cols)
    ok = ~st["unid"]
    a = np.zeros(len(ok))
    b = np.zeros(len(ok))          # unidentifiable: tuple_stats sets p_eq 1 (log 0), rand 0
    if ok.any():
        aa, bb = pivot_parts(sc["table"][ok], sc["delta"][ok])
        a[ok], b[ok] = aa, bb
        v = r2.random(int(ok.sum()))
        st["check_rand"] = float(np.max(np.abs(rand_from_parts(aa, bb, v) - st["rand"][ok])))
    else:
        a[:] = -np.inf
        st["check_rand"] = 0.0
    st["pa"], st["pb"] = a, b
    return st


# =======================================================================================
# Ranks
# =======================================================================================
def ranks(t, W):
    """Per target rank sum among its twins (ties 1/2) and twin count; NaN twins absent."""
    with np.errstate(invalid="ignore"):
        r = (W < t[:, None]).sum(axis=1) + 0.5 * (W == t[:, None]).sum(axis=1)
    return r.astype(np.float64), np.isfinite(W).sum(axis=1).astype(np.float64)


def z_from_ranks(r, nf):
    use = nf > 0
    if not use.any():
        return float("nan")
    vr = float((nf[use] * (nf[use] + 2.0) / 12.0).sum())
    return float((r[use].sum() - nf[use].sum() / 2.0) / math.sqrt(vr)) if vr > 0 else float("nan")


def redraws(ta, tb, Wa, Wb, has, key):
    """G5: z_rank on the randomised p with N_SEEDS fresh V draws, and N_SEEDS replicates of
    the rank averaged over N_AVG draws. ta, tb (n,), Wa, Wb (n, m) parts; has (n, m)."""
    n, m = Wa.shape
    z1, z16 = [], []
    t_single = t_avg = 0.0
    for j in range(N_SEEDS):
        rng = np.random.default_rng([SEED, 55, key, j])
        t0 = time.perf_counter()
        vt, vw = rng.random(n), rng.random((n, m))
        r, nf = ranks(rand_from_parts(ta, tb, vt), np.where(has, rand_from_parts(Wa, Wb, vw), np.nan))
        z1.append(z_from_ranks(r, nf))
        t_single += time.perf_counter() - t0
        rng = np.random.default_rng([SEED, 56, key, j])
        t0 = time.perf_counter()
        acc = np.zeros(n)
        for _ in range(N_AVG):
            vt, vw = rng.random(n), rng.random((n, m))
            r, nf = ranks(rand_from_parts(ta, tb, vt),
                          np.where(has, rand_from_parts(Wa, Wb, vw), np.nan))
            acc += r
        z16.append(z_from_ranks(acc / N_AVG, nf))
        t_avg += time.perf_counter() - t0
    return z1, z16, t_single, t_avg


# =======================================================================================
# One set: engines A, R, S (and Sg, R16, S16) on the same targets
# =======================================================================================
def engines(ds, T, tk, lseed, key, k, check_k4=False):
    rng = np.random.default_rng([SEED, key, 1])
    valid = np.asarray(ds.col_valid) != 0
    t0 = time.perf_counter()
    ts = stats_for(ds, T, rng)
    t_used = valid[T].all(axis=1) & ~ts["unid"]
    trA = tu.lib_twins(ds, T, lseed, tk, None)
    trS = tu.lib_twins(ds, T, lseed, tk, SHIFT_ONLY) if k in (2, 3) else trA
    t_lib = time.perf_counter() - t0
    out = dict(n_targets=int(T.shape[0]), L=int(ds.L), M=int(ds.M))
    if check_k4 and k >= 4:
        trX = tu.lib_twins(ds, T, lseed, tk, SHIFT_ONLY)
        out["k4_default_equals_shift_only"] = bool(np.array_equal(trX.twin_columns,
                                                                  trA.twin_columns))
    arms = {"AR": trA.twin_columns} if trS is trA else {"AR": trA.twin_columns,
                                                       "S": trS.twin_columns}
    st = {}
    checks = [ts["check_rand"]]
    t0 = time.perf_counter()
    for arm, cols in arms.items():
        cc = cols.reshape(-1, k)
        okc = (cc >= 0).all(axis=1)
        s_ = stats_for(ds, cc[okc], rng)
        checks.append(s_["check_rand"])
        rec = {}
        for x in ("g2", "rand", "pa", "pb"):
            v = np.full(okc.shape[0], np.nan)
            v[okc] = s_[x]
            rec[x] = v.reshape(T.shape[0], N_TWINS)
        rec["has"] = (cols >= 0).all(axis=2)
        st[arm] = rec
    if "S" not in st:
        st["S"] = st["AR"]
    t_piv = time.perf_counter() - t0
    out["check_rand_max"] = float(max(checks))
    for arm in ("AR", "S"):
        a = st[arm]
        nf = a["has"].sum(axis=1)
        nfu = nf[t_used] if t_used.any() else np.zeros(1)
        out[f"sup_{arm}"] = dict(found=float(nfu.mean()), zero=float((nfu == 0).mean()),
                                 used=int((t_used & (nf > 0)).sum()))
    z = {}
    for eng, arm, pv in (("A", "AR", "g2"), ("R", "AR", "rand"), ("S", "S", "rand"),
                         ("Sg", "S", "g2")):
        a = st[arm]
        used = t_used & (a["has"].sum(axis=1) > 0)
        W = np.where(a["has"], a[pv], np.nan)[used]
        z[eng] = tu.z_rank(ts[pv][used], W)
    out["z"] = z
    out["z_lib"] = float(trA.aggregate.get("z_rank", float("nan")))
    out["lib_check"] = abs(out["z_lib"] - z["A"]) if np.isfinite(z["A"]) else 0.0
    # G5 re-draws
    g5 = {}
    for eng, arm in (("R", "AR"), ("S", "S")):
        a = st[arm]
        used = t_used & (a["has"].sum(axis=1) > 0)
        has = a["has"][used]
        z1, z16, t1, t16 = redraws(ts["pa"][used], ts["pb"][used],
                                   np.where(has, a["pa"][used], 0.0),
                                   np.where(has, a["pb"][used], 0.0), has,
                                   (key * 7 + (1 if eng == "S" else 0)) % (2 ** 63))
        g5[eng] = dict(z1=z1, z16=z16, t1=t1, t16=t16)
    out["g5"] = g5
    out["sec_lib"] = t_lib
    out["sec_pivot"] = t_piv
    return out


def run_set(job):
    name, k, s, plant_eps = job
    warnings.simplefilter("ignore")
    t0 = time.time()
    try:
        ds, T, tk, lseed = build(name, k, s)
        if T.shape[0] == 0:
            return dict(error="no targets")
        info = {}
        if plant_eps is not None:
            ds, T, info = plant(ds, T, plant_eps, np.random.default_rng([SEED, 77, crc(name), k, s]))
        key = (crc(name) * 1_000_003 + k * 10_007 + s) % (2 ** 62)
        out = engines(ds, T, tk, lseed, key, k, check_k4=(s - S0) < 3)
        out.update(info)
    except Exception as e:  # noqa: BLE001
        import traceback
        return dict(error=repr(e), tb=traceback.format_exc()[-600:])
    out["seconds"] = round(time.time() - t0, 2)
    return out


def plant(ds, T, eps, rng):
    """XOR planted into every target in the binary matrix (G4 power on flagged rows)."""
    if int(ds.c) != 1:
        raise ValueError("planting needs c = 1")
    X = np.ascontiguousarray(ds.unpack(), np.uint8)
    valid = np.asarray(ds.col_valid) != 0
    X[:, ~valid] = 0
    f = X[:, valid].mean(axis=0)
    mmin = float(np.minimum(f, 1 - f).min())
    for t in T:
        synth.plant_xor(X, tuple(int(x) for x in t), eps, rng, eps_mode="added", parity="auto",
                        inplace=True, on_infeasible="clip")
    ds2 = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native",
                                   min_maf=max(mmin * (1 - 1e-6) - 1e-12, 0.0), compact=False)
    v2 = np.asarray(ds2.col_valid) != 0
    tcols = np.unique(T.ravel())
    other = np.ones(valid.size, bool)
    other[tcols] = False
    return ds2, T, dict(valid_unchanged_nontarget=bool(np.array_equal(v2[other], valid[other])),
                        targets_still_valid=float(v2[T].all(axis=1).mean()))


# =======================================================================================
# Power (G3): the planted-XOR designs of twins_unify.power_set, new seeds
# =======================================================================================
def power_set(job):
    k, s = job
    warnings.simplefilter("ignore")
    import repro_twins_nearest as rn
    eps, n_t = tu.POWER[k]
    spacing = 40
    L = n_t * spacing + 200
    X, _ = synth.binary_ld(M=1000, L=L, maf=(0.2, 0.5), rho=0.3, seed=40_000 + 100 * k + s)
    rng = np.random.default_rng(s)
    starts = np.arange(100, 100 + n_t * spacing, spacing)
    T = starts[:, None] + np.array(rn.POWER_OFFS[k])[None, :]
    for t in T:
        synth.plant_xor(X, tuple(int(x) for x in t), eps, rng, eps_mode="added",
                        parity="auto", inplace=True, on_infeasible="clip")
    ds = hgsse.Dataset.from_numpy(X, min_maf=0.05, compact=False)
    T = np.asarray(T, np.int64)
    key = (crc("power") * 1_000_003 + k * 10_007 + s) % (2 ** 62)
    t0 = time.time()
    out = engines(ds, T, {}, s, key, k)
    out["seconds"] = round(time.time() - t0, 2)
    return out


# =======================================================================================
# Summaries
# =======================================================================================
_P0 = {}


def p0_of(n):
    """Per-row false-fail probability (and its 'high' part) of a calibrated row with n sets."""
    if n not in _P0:
        rng = np.random.default_rng([SEED, 9, n])
        lo, hi = stats.binom.interval(0.95, n, 0.05)
        fail = high = 0
        reps = 0
        for _ in range(20):
            z = rng.standard_normal((10_000, n))
            m = z.mean(axis=1)
            rej = (z > Z05).sum(axis=1)
            f = (np.abs(m) > 0.15) | (rej < lo) | (rej > hi)
            h = (rej > hi) | (m > 0.15)
            fail += int(f.sum())
            high += int(h.sum())
            reps += 10_000
        _P0[n] = (fail / reps, high / reps)
    return _P0[n]


def gate(z):
    g = tu.gate_of(z)
    zz = np.asarray(z, float)
    zz = zz[np.isfinite(zz)]
    if zz.size >= 2:
        s = float(zz.std(ddof=1))
        g["gate_twins_py"] = bool(abs(g["z_mean"]) <= 0.2 and 0.85 <= s <= 1.15
                                  and g["binom95"][0] <= g["rej"] <= g["binom95"][1])
    return g


def paired(a, b):
    return tu.paired(a, b)


def g5_summary(rows, eng):
    sd1, dis1, nu1, sd16, dis16, nu16, t1, t16 = [], [], [], [], [], [], [], []
    for r in rows:
        g = r["g5"][eng]
        for z, sd, dis, nu in ((g["z1"], sd1, dis1, nu1), (g["z16"], sd16, dis16, nu16)):
            z = np.asarray(z, float)
            z = z[np.isfinite(z)]
            if z.size < 2:
                continue
            q = float((z > Z05).mean())
            sd.append(float(z.std(ddof=1)))
            dis.append(2 * q * (1 - q) * z.size / (z.size - 1))
            nu.append(0.0 < q < 1.0)
        t1.append(g["t1"])
        t16.append(g["t16"])
    f = (lambda v: float(np.mean(v)) if v else float("nan"))
    return dict(sd_z=f(sd1), p_disagree=f(dis1), not_unanimous=f(nu1), sd_z16=f(sd16),
                p_disagree16=f(dis16), not_unanimous16=f(nu16),
                sec_single=f(t1) / N_SEEDS if t1 else float("nan"),
                sec_avg16=f(t16) / N_SEEDS if t16 else float("nan"))


def summarise(name, k, rows, kind="null"):
    rec = dict(design=name, k=k, kind=kind, n_sets=len(rows),
               old=is_old(name, k) if name in DESIGNS else False,
               family=DESIGNS[name]["family"] if name in DESIGNS else "power",
               label=DESIGNS[name]["label"] if name in DESIGNS else "planted XOR",
               L=rows[0]["L"], M=rows[0]["M"], n_targets=rows[0]["n_targets"])
    for eng in ("A", "R", "S", "Sg"):
        rec[eng] = gate([r["z"][eng] for r in rows])
    for eng in ("R", "S"):
        rec[eng + "16"] = gate([r["g5"][eng]["z16"][0] for r in rows])
        rec["g5_" + eng] = g5_summary(rows, eng)
    for arm in ("AR", "S"):
        rec["sup_" + arm] = dict(
            found=float(np.mean([r[f"sup_{arm}"]["found"] for r in rows])),
            zero=float(np.mean([r[f"sup_{arm}"]["zero"] for r in rows])),
            used=float(np.mean([r[f"sup_{arm}"]["used"] for r in rows])))
    rec["dz_S_A"] = paired([r["z"]["S"] for r in rows], [r["z"]["A"] for r in rows])
    rec["dz_R_A"] = paired([r["z"]["R"] for r in rows], [r["z"]["A"] for r in rows])
    rec["dz_S_R"] = paired([r["z"]["S"] for r in rows], [r["z"]["R"] for r in rows])
    rec["lib_check_max"] = float(max(r["lib_check"] for r in rows))
    rec["check_rand_max"] = float(max(r["check_rand_max"] for r in rows))
    k4 = [r["k4_default_equals_shift_only"] for r in rows if "k4_default_equals_shift_only" in r]
    if k4:
        rec["k4_default_equals_shift_only"] = bool(all(k4))
    rec["sec_lib"] = float(np.sum([r["sec_lib"] for r in rows]))
    rec["sec_pivot"] = float(np.sum([r["sec_pivot"] for r in rows]))
    rec["seconds"] = float(np.sum([r["seconds"] for r in rows]))
    # degenerate (per engine): < 5 used targets per set or < 50 sets with a finite z
    for eng, arm in (("A", "AR"), ("R", "AR"), ("S", "S"), ("Sg", "S"), ("R16", "AR"),
                     ("S16", "S")):
        rec[eng]["degenerate"] = bool(rec["sup_" + arm]["used"] < 5
                                      or rec[eng]["n_sets"] < min(50, len(rows) / 2))
    if kind == "planted":
        for eng in ("A", "R", "S", "Sg"):
            z = np.array([r["z"][eng] for r in rows], float)
            rec[eng]["power"] = float(np.mean(np.nan_to_num(z, nan=-np.inf) > Z05))
        rec["targets_still_valid"] = float(np.mean([r.get("targets_still_valid", 1) for r in rows]))
        rec["valid_unchanged_nontarget"] = bool(all(r.get("valid_unchanged_nontarget", True)
                                                    for r in rows))
    return rec


def run_rows(pool, jobs_by_row, kind):
    recs = []
    for (name, k, extra), jobs in jobs_by_row:
        t1 = time.time()
        rows = pool.map(run_set, jobs, chunksize=1)
        errs = [r for r in rows if "error" in r]
        rows = [r for r in rows if "error" not in r]
        if not rows:
            log(f"[{name} k={k} {kind}] no rows: {errs[:1]}")
            recs.append(dict(design=name, k=k, kind=kind, error=errs[0]["error"] if errs else "?",
                             n_errors=len(errs)))
            continue
        rec = summarise(name, k, rows, kind)
        rec["n_errors"] = len(errs)
        rec["errors"] = [e["error"] for e in errs[:2]]
        if extra is not None:
            rec["eps"] = extra
        recs.append(rec)
        log_row(rec, time.time() - t1)
    return recs


def log_row(r, sec):
    def g(e):
        a = r[e]
        if "z_mean" not in a:
            return f"{e} n/a"
        return f"{e} {a['z_mean']:+.3f}/{a['rej']}{'' if a['gate'] else '!' + a['status'][0]}"
    pw = ""
    if r["kind"] == "planted":
        pw = " power A/R/S " + "/".join(f"{r[e]['power']:.2f}" for e in ("A", "R", "S"))
    log(f"[{r['design']} k={r['k']} {r['kind']}{' eps ' + str(r.get('eps')) if 'eps' in r else ''}]"
        f" n={r['n_sets']} {g('A')} {g('R')} {g('S')} {g('Sg')} | twins A {r['sup_AR']['found']:.2f}"
        f" S {r['sup_S']['found']:.2f} none A {100 * r['sup_AR']['zero']:.0f}% S "
        f"{100 * r['sup_S']['zero']:.0f}%{pw} | g5 S sd {r['g5_S']['sd_z']:.3f} "
        f"dis {r['g5_S']['p_disagree']:.3f} ({sec:.0f}s)")


# =======================================================================================
# G6 timing (single thread, main process)
# =======================================================================================
def timing(quick):
    out = []
    Ms = (1000,) if quick else (1000, 20_000, 300_000)
    ks = (2, 4) if quick else (2, 3, 4, 5, 6)
    for spec in ("typical", "worst"):
        for M in Ms:
            for k in ks:
                rng = np.random.default_rng([SEED, 66, M, k, spec == "worst"])
                L = 400
                f = np.full(L, 0.5) if spec == "worst" else rng.uniform(0.05, 0.5, L)
                X = np.empty((M, L), np.uint8)
                for j0 in range(0, L, 20):
                    X[:, j0:j0 + 20] = rng.random((M, min(20, L - j0))) < f[None, j0:j0 + 20]
                ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native",
                                              min_maf=0.01, compact=False)
                n = 400 if M <= 20_000 else 100
                T = np.array([np.sort(rng.choice(np.arange(5, L - 5), k, replace=False))
                              for _ in range(n)], np.int64)
                t0 = time.perf_counter()
                sc = tu.score(ds, T)
                t_score = (time.perf_counter() - t0) / n
                ok = ~sc["unidentifiable"]
                t0 = time.perf_counter()
                pv = tu.pivots(sc["table"][ok], sc["delta"][ok], rng)
                t_piv = (time.perf_counter() - t0) / max(int(ok.sum()), 1)
                C = sc["table"][ok]
                s_ = tu.sign_vector(k)
                support = C[:, s_ > 0].min(axis=1) + C[:, s_ < 0].min(axis=1) + 1
                # one current twins call: 40 window targets, 8 twins, then the pivot for its tuples
                T40 = np.array([np.sort(rng.choice(np.arange(150, 250), k, replace=False))
                                for _ in range(40)], np.int64)
                t0 = time.perf_counter()
                tr = tu.lib_twins(ds, T40, 1, {}, None)
                t_call = time.perf_counter() - t0
                cc = np.concatenate([T40, tr.twin_columns.reshape(-1, k)])
                cc = cc[(cc >= 0).all(axis=1)]
                sc2 = tu.score(ds, cc)
                ok2 = ~sc2["unidentifiable"]
                t0 = time.perf_counter()
                tu.pivots(sc2["table"][ok2], sc2["delta"][ok2], rng)
                t_call_piv = time.perf_counter() - t0
                t0 = time.perf_counter()
                for _ in range(N_AVG):
                    rng.random(cc.shape[0])
                t_draws = time.perf_counter() - t0
                rec = dict(spec=spec, M=M, k=k, n_tuples=n, sec_score_per_tuple=t_score,
                           sec_pivot_per_tuple=t_piv, pivot_over_score=t_piv / t_score,
                           support_median=float(np.median(support)), support_max=int(support.max()),
                           sd_u_median=float(np.nanmedian(pv["sd_u"])),
                           call_seconds=t_call, call_pivot_seconds=t_call_piv,
                           call_tuples=int(cc.shape[0]), pivot_over_call=t_call_piv / t_call,
                           fallback_needed=bool(t_call_piv > t_call), sec_16_draws=t_draws)
                out.append(rec)
                log(f"[G6] {spec} M={M} k={k}: score {1e6 * t_score:.1f} us/tuple, pivot "
                    f"{1e6 * t_piv:.1f} us/tuple (x{t_piv / t_score:.1f}), support median "
                    f"{rec['support_median']:.0f} max {rec['support_max']}; call {t_call:.3f} s, "
                    f"pivot for its {cc.shape[0]} tuples {t_call_piv:.3f} s "
                    f"({100 * t_call_piv / t_call:.0f} %)")
    return out


# =======================================================================================
# Gates
# =======================================================================================
def verdicts(out):
    recs = [r for r in out.get("designs", []) if "error" not in r]
    conf = {(r["design"], r["k"]): r for r in out.get("confirm", []) if "error" not in r}
    v = {}
    gated = [r for r in recs if not r["A"]["degenerate"]]
    v["rows_total"] = len(recs)
    v["rows_gated"] = len(gated)
    v["rows_new_design"] = int(sum(not r["old"] for r in gated))
    v["degenerate_A"] = [f"{r['design']} k={r['k']}" for r in recs if r["A"]["degenerate"]]

    def passes(r, e):
        return bool(r[e]["gate"]) and not r[e]["degenerate"]

    def high(r, e):
        return (not r[e]["degenerate"]) and r[e].get("status") == "high"
    p0s = [p0_of(r["A"]["n_sets"]) for r in gated]
    pf = np.array([p[0] * (1 - p[0]) for p in p0s])
    # Poisson-binomial 95th percentile
    dist = np.array([1.0])
    for p in pf:
        dist = np.convolve(dist, [1 - p, p])
    thr = int(np.searchsorted(np.cumsum(dist), 0.95))
    for e in ("S", "R"):
        fails_e = [r for r in gated if not passes(r, e)]
        fails_a = [r for r in gated if not passes(r, "A")]
        e_not_a = [f"{r['design']} k={r['k']}" for r in gated if not passes(r, e) and passes(r, "A")]
        a_not_e = [f"{r['design']} k={r['k']}" for r in gated if passes(r, e) and not passes(r, "A")]
        g1 = dict(fails=len(fails_e), fails_A=len(fails_a), fail_where_A_passes=e_not_a,
                  pass_where_A_fails=a_not_e, threshold=thr,
                  expected_by_noise=float(pf.sum()),
                  i=len(fails_e) <= len(fails_a), ii=len(e_not_a) <= thr)
        g1["pass"] = bool(g1["i"] and g1["ii"])
        lit = [f"{r['design']} k={r['k']}" for r in gated if high(r, e) and not high(r, "A")]
        confirmed = []
        for r in gated:
            if not (high(r, e) and not high(r, "A")):
                continue
            c = conf.get((r["design"], r["k"]))
            if c is None:
                confirmed.append(f"{r['design']} k={r['k']} (no confirmation run)")
            elif high(c, e) and not high(c, "A"):
                confirmed.append(f"{r['design']} k={r['k']}")
        g2 = dict(literal_primary=lit, confirmed=confirmed,
                  expected_by_noise_primary=float(sum(p[1] * (1 - p[1]) for p in p0s)),
                  **{"pass": not confirmed})
        v[f"G1_{e}"] = g1
        v[f"G2_{e}"] = g2
    # confirmation-run outcomes for all confirmed rows
    v["confirm_rows"] = [dict(design=c["design"], k=c["k"], n=c["A"]["n_sets"],
                              **{e: (c[e].get("z_mean"), c[e].get("rej"), c[e].get("status"))
                                 for e in ("A", "R", "S")}) for c in conf.values()]
    # G3
    pw = out.get("power", [])
    g3 = {}
    for e in ("S", "R"):
        rows = []
        for p in pw:
            d = p[e]["power"] - p["A"]["power"]
            rows.append(dict(k=p["k"], A=p["A"]["power"], E=p[e]["power"], diff=d,
                             within=abs(d) <= 0.03 + 1e-12, not_lower=d >= -0.03 - 1e-12))
        g3[e] = dict(rows=rows, **{"pass": bool(rows and all(x["within"] for x in rows)),
                                   "pass_one_sided": bool(rows and all(x["not_lower"] for x in rows))})
    v["G3"] = g3
    # G4
    flagged = []
    for r in recs:
        a, s_ = r["sup_AR"], r["sup_S"]
        if s_["found"] < 0.5 * a["found"] or s_["zero"] > a["zero"] + 0.10:
            flagged.append(f"{r['design']} k={r['k']}")
    v["G4_flagged"] = flagged
    v["G4_planted"] = [dict(design=r["design"], k=r["k"], eps=r.get("eps"),
                            power={e: r[e]["power"] for e in ("A", "R", "S", "Sg")},
                            twins_A=r["sup_AR"]["found"], twins_S=r["sup_S"]["found"],
                            targets_still_valid=r["targets_still_valid"])
                       for r in out.get("planted", []) if "error" not in r]
    # G5
    head = [r for r in recs if r["design"] == "g1k_EUR_cross" and r["k"] == 4] + list(pw)
    g5 = {}
    for e in ("S", "R"):
        hs = [dict(row=f"{h['design']} k={h['k']}", **h["g5_" + e]) for h in head]
        material = any(h["p_disagree"] > 0.01 for h in hs)
        removes16 = all(h["p_disagree16"] <= 0.005 for h in hs)
        n16 = sum(passes(r, e + "16") for r in gated)
        g5[e] = dict(headline=hs, material=material, avg16_below_0005=removes16,
                     avg16_row_passes=n16, single_row_passes=sum(passes(r, e) for r in gated),
                     avg16_removes=bool(removes16 and n16 >= sum(passes(r, e) for r in gated)))
    v["G5"] = g5
    # G6
    tm = out.get("timing", [])
    if tm:
        v["G6"] = dict(fallback_needed=any(t["fallback_needed"] for t in tm),
                       worst_pivot_over_call=max(t["pivot_over_call"] for t in tm),
                       worst_pivot_us_per_tuple=1e6 * max(t["sec_pivot_per_tuple"] for t in tm))
    for e in ("S", "R"):
        g3[e]["fails_only_upside"] = bool(not g3[e]["pass"] and g3[e]["pass_one_sided"])
        v[f"overall_{e}_confirmed"] = bool(v[f"G1_{e}"]["pass"] and v[f"G2_{e}"]["pass"]
                                           and g3[e]["pass_one_sided"])
    return v


# =======================================================================================
# Driver
# =======================================================================================
QUICK = (("syn_rare_iid_L200", 3), ("msa_null_3uyi", 2), ("syn_k4cross", 4))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--md-only", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--quick-sets", type=int, default=20)
    ap.add_argument("--power-sets", type=int, default=1000)
    ap.add_argument("--confirm-sets", type=int, default=1000)
    ap.add_argument("--plant-sets", type=int, default=100)
    ap.add_argument("--only", default=None, help="comma list of design names")
    ap.add_argument("--parts", default="designs,confirm,power,planted,timing")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.workers > 6:
        raise SystemExit("at most 6 workers (machine shared with timing benchmarks)")
    stem = args.out or os.path.join(RESULTS, "twins_unify_confirm" + (".quick" if args.quick else ""))
    if args.md_only:
        with open(stem + ".json") as f:
            write_md(json.load(f), stem + ".md")
        return
    T0 = time.time()
    parts = args.parts.split(",")
    have_tools = tools_ok()
    if args.quick:
        rows = [(n, k) for n, k in QUICK]
    else:
        rows = [(n, k) for n in DESIGNS for k in DESIGNS[n]["ks"]
                if args.only is None or n in args.only.split(",")]
    rows = [(n, k) for n, k in rows if not DESIGNS[n].get("tools") or have_tools]
    names = sorted({n for n, _ in rows})
    out = dict(meta=dict(script="validation/twins_unify_confirm.py",
                         argv=sys.argv[1:] if argv is None else argv, quick=args.quick,
                         workers=args.workers, seed=SEED, s0=S0, hgsse_version=hgsse.__version__,
                         tools_available=have_tools, n_twins=N_TWINS,
                         frozen_from="validation/twins_unify.py"))
    out["self_test_tu"] = tu.self_test()
    log(f"[self-test] {out['self_test_tu']}")
    load(names, args.quick)
    t_parts = {}
    nset = (lambda n, k: args.quick_sets) if args.quick else n_sets
    with Pool(args.workers) as pool:
        if "designs" in parts:
            t0 = time.time()
            jobs = [((n, k, None), [(n, k, S0 + i, None) for i in range(nset(n, k))]) for n, k in rows]
            out["designs"] = run_rows(pool, jobs, "null")
            t_parts["designs"] = round(time.time() - t0, 1)
        if "confirm" in parts and not args.quick:
            t0 = time.time()
            todo = []
            for r in out.get("designs", []):
                if "error" in r or r["A"]["degenerate"]:
                    continue
                need = False
                for e in ("S", "R"):
                    fe = (not r[e]["gate"]) or r[e]["degenerate"]
                    he = r[e].get("status") == "high" and not r[e]["degenerate"]
                    if (fe and r["A"]["gate"]) or (he and r["A"].get("status") != "high"):
                        need = True
                if need:
                    todo.append((r["design"], r["k"]))
            log(f"[confirm] {len(todo)} rows: {todo}")
            jobs = [((n, k, None), [(n, k, S0_CONFIRM + i, None) for i in range(args.confirm_sets)])
                    for n, k in todo]
            out["confirm"] = run_rows(pool, jobs, "null")
            t_parts["confirm"] = round(time.time() - t0, 1)
        if "power" in parts:
            t0 = time.time()
            ps = args.quick_sets * 2 if args.quick else args.power_sets
            pw = []
            for k in (2, 3, 4):
                rows_ = pool.map(power_set, [(k, S0 + i) for i in range(ps)], chunksize=1)
                rec = summarise("power", k, rows_, "planted")
                rec["design"] = "power"
                rec["eps"], rec["n_planted"] = tu.POWER[k]
                pw.append(rec)
                log_row(rec, 0)
            out["power"] = pw
            t_parts["power"] = round(time.time() - t0, 1)
        if "planted" in parts:
            t0 = time.time()
            flagged = []
            for r in out.get("designs", []):
                if "error" in r:
                    continue
                a, s_ = r["sup_AR"], r["sup_S"]
                if s_["found"] < 0.5 * a["found"] or s_["zero"] > a["zero"] + 0.10:
                    flagged.append((r["design"], r["k"]))
            if args.quick and not flagged:
                flagged = [("syn_rare_iid_L200", 3)]
            log(f"[G4 planted] flagged rows: {flagged}")
            nps = 4 if args.quick else args.plant_sets
            jobs = [((n, k, eps), [(n, k, S0_PLANT + i, eps) for i in range(nps)])
                    for n, k in flagged for eps in PLANT_EPS]
            out["planted"] = run_rows(pool, jobs, "planted")
            t_parts["planted"] = round(time.time() - t0, 1)
    if "timing" in parts:
        t0 = time.time()
        out["timing"] = timing(args.quick)
        t_parts["timing"] = round(time.time() - t0, 1)
    out["meta"]["seconds"] = dict(total=round(time.time() - T0, 1), **t_parts)
    out["verdicts"] = verdicts(out)
    os.makedirs(RESULTS, exist_ok=True)
    with open(stem + ".json", "w") as f:
        json.dump(cal._clean_json(out), f, indent=1)
    write_md(out, stem + ".md")
    log(f"wrote {stem}.json / .md in {out['meta']['seconds']['total']} s")


# =======================================================================================
# Markdown
# =======================================================================================
def _g(a):
    if not a or "z_mean" not in a:
        return "n/a"
    s = f"{a['z_mean']:+.3f}, {a['rej']}/{a['n_sets']}"
    if a.get("degenerate"):
        return f"*{s} degenerate*"
    return s if a["gate"] else f"**{s} {a['status']}**"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _f(x, nd=3, sign=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def write_md(out, path):
    L = []
    m = out["meta"]
    v = out.get("verdicts", {})
    L.append("# Twins variant S: confirmatory run\n")
    L.append(f"Script `validation/twins_unify_confirm.py`{' --quick' if m.get('quick') else ''}; "
             f"{m.get('workers')} workers; {m.get('seconds', {}).get('total')} s; hgsse "
             f"{m.get('hgsse_version')}; set indices from {m.get('s0')}. Gates and engines: the "
             "script's docstring (committed before the runs). Every number is read from the JSON. "
             "A = defaults ranked on g2; R = default twins ranked on the randomised exact "
             "conditional p; S = shift-only levels at every k ranked on the randomised p; Sg = S's "
             "twins on g2; R16 / S16 = rank averaged over 16 draws. Cells: z_rank mean, sets "
             "with p < 0.05 / sets (bold = fails the gate; italic = degenerate).\n")
    if v:
        L.append("## Verdicts\n")
        for e in ("S", "R"):
            g1, g2 = v[f"G1_{e}"], v[f"G2_{e}"]
            g3 = v["G3"][e]
            L.append(f"- **{e}**: G1 {'pass' if g1['pass'] else 'FAIL'} (fails {g1['fails']} vs A "
                     f"{g1['fails_A']}; fails where A passes {len(g1['fail_where_A_passes'])} "
                     f"[threshold {g1['threshold']}, expected by noise "
                     f"{g1['expected_by_noise']:.1f}]: {', '.join(g1['fail_where_A_passes']) or '–'}; "
                     f"passes where A fails {len(g1['pass_where_A_fails'])}: "
                     f"{', '.join(g1['pass_where_A_fails']) or '–'}). G2 "
                     f"{'pass' if g2['pass'] else 'FAIL'} (literal primary: "
                     f"{', '.join(g2['literal_primary']) or 'none'}; confirmed: "
                     f"{', '.join(g2['confirmed']) or 'none'}). G3 "
                     f"{'pass' if g3['pass'] else 'FAIL'} (one-sided "
                     f"{'pass' if g3['pass_one_sided'] else 'FAIL'}: " +
                     ", ".join(f"k={x['k']} A {x['A']:.3f} {e} {x['E']:.3f} ({x['diff']:+.3f})"
                               for x in g3["rows"]) + ").")
        L.append(f"- Overall: S confirmed = {v['overall_S_confirmed']}; R confirmed = "
                 f"{v['overall_R_confirmed']}. Rows {v['rows_total']}, gated {v['rows_gated']} "
                 f"({v['rows_new_design']} from new designs); A degenerate (not gated): "
                 f"{', '.join(v['degenerate_A']) or 'none'}.\n")
    recs = [r for r in out.get("designs", []) if "error" not in r]
    if recs:
        L.append("## Per row (primary runs)\n")
        rows = []
        for r in recs:
            rows.append([r["design"], r["k"], "old" if r["old"] else "new", r["n_targets"],
                         _g(r["A"]), _g(r["R"]), _g(r["S"]), _g(r["Sg"]), _g(r["R16"]), _g(r["S16"]),
                         f"{_f(r['dz_S_A']['d'], 3, True)} ± {_f(r['dz_S_A']['se'])}",
                         f"{r['sup_AR']['found']:.2f} / {r['sup_S']['found']:.2f}",
                         f"{100 * r['sup_AR']['zero']:.1f} / {100 * r['sup_S']['zero']:.1f}"])
        L.append(table(["design", "k", "design new?", "targets", "A", "R", "S", "Sg", "R16", "S16",
                        "Δz S − A", "twins A / S", "% none A / S"], rows) + "\n")
        # family table
        fam = {}
        for r in recs:
            if r["A"]["degenerate"]:
                continue
            f = fam.setdefault((r["family"], r["k"]), dict(n=0, A=0, R=0, S=0, Sg=0))
            f["n"] += 1
            for e in ("A", "R", "S", "Sg"):
                f[e] += int(r[e]["gate"] and not r[e].get("degenerate", False))
        rows = [[fk[0], fk[1], f["n"], f["A"], f["R"], f["S"], f["Sg"]]
                for fk, f in sorted(fam.items())]
        rows.append(["all gated", "", sum(f["n"] for f in fam.values())] +
                    [sum(f[e] for f in fam.values()) for e in ("A", "R", "S", "Sg")])
        L.append("Passes per data family and k (gated rows):\n")
        L.append(table(["family", "k", "rows", "A", "R", "S", "Sg"], rows) + "\n")
        rows = [[r["design"], r["k"], _f(r["sup_AR"]["found"], 2), _f(r["sup_S"]["found"], 2),
                 f"{100 * r['sup_AR']['zero']:.1f}", f"{100 * r['sup_S']['zero']:.1f}"]
                for r in recs if f"{r['design']} k={r['k']}" in v.get("G4_flagged", [])]
        L.append("## G4 supply: flagged rows (S < half A's twins or > 10 points more with none)\n")
        L.append(table(["design", "k", "twins A", "twins S", "% none A", "% none S"], rows) + "\n")
    pl = [r for r in out.get("planted", []) if "error" not in r]
    if pl:
        L.append("Power on the flagged rows with an XOR planted into every target (share of "
                 "sets with z_rank > 1.645):\n")
        rows = [[r["design"], r["k"], r["eps"], r["n_sets"], _f(r["A"]["power"]), _f(r["R"]["power"]),
                 _f(r["S"]["power"]), _f(r["Sg"]["power"]),
                 f"{r['sup_AR']['found']:.2f} / {r['sup_S']['found']:.2f}",
                 f"{100 * r['targets_still_valid']:.0f} %"] for r in pl]
        L.append(table(["design", "k", "eps", "sets", "A", "R", "S", "Sg", "twins A / S",
                        "targets still valid"], rows) + "\n")
    cf = [r for r in out.get("confirm", []) if "error" not in r]
    if cf:
        L.append("## Confirmation runs (1,000 further sets; rows where S or R failed while A "
                 "passed, or S / R high while A not)\n")
        rows = [[r["design"], r["k"], _g(r["A"]), _g(r["R"]), _g(r["S"]), _g(r["Sg"]),
                 f"{_f(r['dz_S_A']['d'], 3, True)} ± {_f(r['dz_S_A']['se'])}"] for r in cf]
        L.append(table(["design", "k", "A", "R", "S", "Sg", "Δz S − A"], rows) + "\n")
    pw = out.get("power", [])
    if pw:
        L.append("## G3 power (planted XOR, gate-4 designs)\n")
        rows = [[p["k"], p["eps"], p["n_planted"], p["n_sets"], _f(p["A"]["power"]),
                 _f(p["R"]["power"]), _f(p["S"]["power"]), _f(p["Sg"]["power"]),
                 f"{p['sup_AR']['found']:.2f} / {p['sup_S']['found']:.2f}"] for p in pw]
        L.append(table(["k", "eps", "targets", "sets", "A", "R", "S", "Sg", "twins A / S"], rows) + "\n")
    if v.get("G5"):
        L.append("## G5 seed stability\n")
        L.append("Per set, 20 independent draws of V; sd of z_rank across draws (mean over sets), "
                 "P(two draws disagree on the 5 % decision), share of sets not unanimous; the same "
                 "for the rank averaged over 16 draws; seconds per set for one draw / 16 draws "
                 "(ranking only; the exact null is computed once).\n")
        rows = []
        for e in ("S", "R"):
            for h in v["G5"][e]["headline"]:
                rows.append([e, h["row"], _f(h["sd_z"]), _f(h["p_disagree"], 4),
                             _f(h["not_unanimous"]), _f(h["sd_z16"]), _f(h["p_disagree16"], 4),
                             _f(h["not_unanimous16"]), f"{1e3 * h['sec_single']:.2f} / "
                             f"{1e3 * h['sec_avg16']:.2f} ms"])
        L.append(table(["engine", "set", "sd z", "P(disagree)", "not unanimous", "sd z (16)",
                        "P(disagree) (16)", "not unanimous (16)", "time 1 / 16 draws"], rows) + "\n")
        for e in ("S", "R"):
            g = v["G5"][e]
            L.append(f"- {e}: instability material = {g['material']}; averaging 16 below 0.005 on "
                     f"every headline set = {g['avg16_below_0005']}; gated rows passing: single "
                     f"draw {g['single_row_passes']}, 16-draw average {g['avg16_row_passes']}; "
                     f"averaging removes it (both) = {g['avg16_removes']}.")
        rows = [[r["design"], r["k"], _f(r["g5_S"]["sd_z"]), _f(r["g5_S"]["p_disagree"], 4),
                 _f(r["g5_S"]["p_disagree16"], 4), _f(r["g5_R"]["sd_z"]),
                 _f(r["g5_R"]["p_disagree"], 4)] for r in recs]
        L.append("\nAll rows:\n")
        L.append(table(["design", "k", "S sd z", "S P(disagree)", "S16 P(disagree)", "R sd z",
                        "R P(disagree)"], rows) + "\n")
    tm = out.get("timing", [])
    if tm:
        L.append("## G6 cost (single thread; machine shared with another agent's benchmarks)\n")
        rows = [[t["spec"], t["M"], t["k"], f"{1e6 * t['sec_score_per_tuple']:.1f}",
                 f"{1e6 * t['sec_pivot_per_tuple']:.1f}", f"{t['pivot_over_score']:.1f}",
                 f"{t['support_median']:.0f} / {t['support_max']}", _f(t["sd_u_median"], 1),
                 f"{t['call_seconds']:.3f}", f"{t['call_pivot_seconds']:.3f}",
                 f"{100 * t['pivot_over_call']:.0f} %", "yes" if t["fallback_needed"] else "no"]
                for t in tm]
        L.append(table(["MAF", "M", "k", "g2 score µs/tuple", "pivot µs/tuple", "ratio",
                        "exact support median / max", "sd u median", "twins call s",
                        "pivot for its tuples s", "pivot / call", "fallback needed"], rows) + "\n")
    if v:
        L.append("## Verdict numbers\n")
        L.append("```\n" + json.dumps(v, indent=1, default=str)[:12000] + "\n```\n")
    with open(path, "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
