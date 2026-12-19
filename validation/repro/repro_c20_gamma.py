#!/usr/bin/env python
"""Does AliSim honour the gamma shape with the C20 profile mixture? And is the corrected
spelling of the phylogeny nulls (validation/msa_phylo.c20_model) right?

Run from the repository root (about 1 min, one thread):

    .venv/bin/python validation/repro/repro_c20_gamma.py [--tree T] [--length 2000]
        -> validation/results/repro_c20_gamma.{json,md}

Everything is simulated down one fixed tree (default: the 4cmq FastTree tree of
validation/msa_phylo.py's cache, 1,585 leaves) with one thread and fixed seeds. Per-site rate
variation is summarised per column by the number of distinct residues and the multi-state Fitch
parsimony changes on the tree (mean, coefficient of variation, quantiles).

1. Defect: `LG+C20+G4{a}` for a = 0.3, 1, 3 and plain `LG+C20`, against `LG+G4{a}`. IQ-TREE
   defines C20 as POISSON+G+FMIX{...}; the mixture's own +G (alpha 1) wins over a +G4{a}
   written after it.
2. Other spellings: `LG+G4{a}+C20` (gamma first), `LG+C20+R4{0.25,r1,...}` with r the
   discrete-gamma mean rates of a (computed here), `LG+C20+F+G4{a}`, `LG+C20+G{a}`, +I with C20.
3. Validation of the adopted spelling `LG+G4{a}+C20`:
   (a) on LG without a mixture, `LG+R4{gamma rates of a}` is byte-identical to native
       `LG+G4{a}` (the rate computation matches IQ-TREE's);
   (b) `LG+G4{a}+C20` is byte-identical to `LG+C20+R4{gamma rates of a}` for every a, and at
       a = 1 to native `LG+C20+G4` (where the native output is right);
   (c) an explicit construction that does not use AliSim's rate heterogeneity at all: 4
       equiprobable categories, each simulated with equal rates (`+R4{0.25,1,...}`) and the
       tree's branch lengths scaled by the category's mean rate (`--branch-scale`), columns
       assigned to categories by a seeded draw and interleaved; compared in distribution
       (two-sample KS on the per-column Fitch changes and distinct-residue counts, 4,000
       columns each) with the native spelling, on LG and on C20.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
from scipy import special, stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "validation"))
import msa_phylo as mp  # noqa: E402

RESULTS = os.path.join(REPO, "validation", "results")
DEFAULT_TREE = os.path.join(REPO, "validation", "cache", "msa_phylo", "fs_fam_4cmq_4zt0", "tree.nwk")
ALPHAS = (0.3, 0.94, 1.0, 1.65, 2.6, 3.0)
FLAT = "R4{0.25,1,0.25,1,0.25,1,0.25,1}"


def gamma_rates(a, n=4):
    """Discrete-gamma rates (mean of each of n equiprobable slices of Gamma(a, 1/a))."""
    cuts = stats.gamma.ppf(np.arange(1, n) / n, a, scale=1 / a)
    P = special.gammainc(a + 1, np.concatenate([[0], cuts]) * a)
    P = np.concatenate([P, [1.0]])
    r = n * np.diff(P)
    return r / r.mean()


def r4(a):
    return "R4{" + ",".join(f"0.25,{x:.10f}" for x in gamma_rates(a)) + "}"


def load_tree(path):
    with open(path) as f:
        children, names, root = mp.parse_newick(f.read())
    order, stack = [], [root]
    while stack:
        u = stack.pop()
        order.append(u)
        stack.extend(children[u])
    return children, names, order


def read_fa(path):
    seqs, name = {}, None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                name = line[1:].split()[0]
                seqs[name] = []
            elif line:
                seqs[name].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


def column_stats(tree, seqs):
    children, names, order = tree
    L = len(next(iter(seqs.values())))
    lut = np.zeros(256, np.uint32)
    for i, a in enumerate(mp.AA):
        lut[ord(a)] = 1 << i
    lut[ord("-")] = lut[ord("X")] = (1 << 20) - 1
    sets, ch = {}, np.zeros(L, np.int64)
    for u in reversed(order):
        if not children[u]:
            sets[u] = lut[np.frombuffer(seqs[names[u]].encode(), np.uint8)]
            continue
        acc = sets.pop(children[u][0])
        for c in children[u][1:]:
            sc = sets.pop(c)
            inter = acc & sc
            empty = inter == 0
            ch += empty
            acc = np.where(empty, acc | sc, inter)
        sets[u] = acc
    M = np.frombuffer("".join(seqs.values()).encode(), "S1").reshape(len(seqs), -1)
    nd = np.array([np.unique(M[:, j]).size for j in range(L)])
    return nd, ch


def summary(nd, fc):
    return dict(columns=int(fc.size), distinct_mean=round(float(nd.mean()), 3),
                invariant_share=round(float((nd == 1).mean()), 4),
                fitch_mean=round(float(fc.mean()), 2),
                fitch_cv=round(float(fc.std() / max(fc.mean(), 1e-9)), 4),
                fitch_q10_q50_q90=[float(x) for x in np.quantile(fc, [0.1, 0.5, 0.9])])


class Sim:
    def __init__(self, tree_path, work, length):
        self.tree_path, self.work, self.L = tree_path, work, length
        self.tree = load_tree(tree_path)
        os.makedirs(work, exist_ok=True)

    def run(self, lab, model, seed=12345, length=None, extra=()):
        pre = os.path.join(self.work, lab)
        cmd = [mp.IQTREE, "--alisim", pre, "-t", self.tree_path, "-m", model,
               "--length", str(length or self.L), "--seed", str(seed), "-af", "fasta",
               "-nt", "1", "--redo", *extra]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode:
            return dict(model=model, error=(p.stdout + p.stderr).strip().splitlines()[-1])
        out = p.stdout.splitlines()
        alpha = [ln.split(":")[1].strip() for ln in out if ln.startswith("Gamma shape alpha")]
        rates = [ln.split()[1] for ln in out
                 if len(ln.split()) == 3 and ln.strip()[:1].isdigit() and "." in ln]
        fa = pre + ".fa"
        seqs = read_fa(fa)
        with open(fa, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        return dict(model=model, extra=list(extra), sha256=sha, alisim_reports_alpha=alpha[:1],
                    alisim_category_rates=rates, seqs=seqs)

    def stats(self, r):
        nd, fc = column_stats(self.tree, r.pop("seqs"))
        r.update(summary(nd, fc))
        return nd, fc

    def explicit(self, lab, base, a, seed):
        """Discrete-gamma mixture built by hand: per category equal rates, branch lengths scaled
        by the category's mean rate; columns assigned at random (seeded) and interleaved."""
        rates = gamma_rates(a)
        cat = np.random.default_rng(seed).integers(0, 4, self.L)
        idx = {c: np.flatnonzero(cat == c) for c in range(4)}
        parts = {c: self.run(f"{lab}_cat{c}", base, seed=seed + 1 + c, length=max(1, idx[c].size),
                             extra=("--branch-scale", f"{rates[c]:.10f}"))["seqs"] for c in range(4)}
        seqs = {}
        for nm in parts[0]:
            row = np.empty(self.L, "U1")
            for c in range(4):
                row[idx[c]] = list(parts[c][nm][:idx[c].size])
            seqs[nm] = "".join(row)
        return dict(model=f"explicit 4-category gamma({a}) over {base}", seqs=seqs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tree", default=DEFAULT_TREE)
    ap.add_argument("--length", type=int, default=2000)
    ap.add_argument("--work", default=os.path.join(REPO, "validation", "cache", "repro_c20_gamma"))
    ap.add_argument("--out", default=os.path.join(RESULTS, "repro_c20_gamma"))
    args = ap.parse_args()
    S = Sim(args.tree, args.work, args.length)
    res = dict(meta=dict(script="validation/repro/repro_c20_gamma.py", tree=os.path.relpath(args.tree, REPO),
                         tree_sha256=mp.file_sha256(args.tree), length=args.length,
                         iqtree=mp.tool_version([mp.IQTREE, "--version"]), threads=1),
               defect={}, spellings={}, validation={})

    def go(section, lab, model, **kw):
        r = S.run(lab, model, **kw)
        if "error" not in r:
            S.stats(r)
        res[section][lab] = r
        print(f"{lab:34s} {model[:60]:60s} " + (r.get("error") or
              f"alpha {r['alisim_reports_alpha']} rates {r['alisim_category_rates']} "
              f"distinct {r['distinct_mean']} fitch cv {r['fitch_cv']} sha {r['sha256'][:12]}"),
              flush=True)
        return r

    # 1. the defect
    for a in (0.3, 1.0, 3.0):
        go("defect", f"LG+C20+G4{{{a}}}", f"LG+C20+G4{{{a}}}")
        go("defect", f"LG+G4{{{a}}}", f"LG+G4{{{a}}}")
    go("defect", "LG+C20", "LG+C20")
    c20 = [res["defect"][f"LG+C20+G4{{{a}}}"]["sha256"] for a in (0.3, 1.0, 3.0)] + \
        [res["defect"]["LG+C20"]["sha256"]]
    lg = [res["defect"][f"LG+G4{{{a}}}"]["sha256"] for a in (0.3, 1.0, 3.0)]
    res["defect_verdict"] = dict(
        c20_outputs_identical_for_all_alphas_and_without_G=len(set(c20)) == 1,
        lg_outputs_differ_by_alpha=len(set(lg)) == 3,
        c20_fitch_cv=[res["defect"][f"LG+C20+G4{{{a}}}"]["fitch_cv"] for a in (0.3, 1.0, 3.0)],
        lg_fitch_cv=[res["defect"][f"LG+G4{{{a}}}"]["fitch_cv"] for a in (0.3, 1.0, 3.0)])
    # 2. other spellings (alpha 0.3)
    for lab, model in [("LG+G4{0.3}+C20", "LG+G4{0.3}+C20"), ("LG+C20+R4{gamma(0.3)}", "LG+C20+" + r4(0.3)),
                       ("LG+C20+F+G4{0.3}", "LG+C20+F+G4{0.3}"), ("LG+C20+G{0.3}", "LG+C20+G{0.3}"),
                       ("LG+C20+G8{0.3}", "LG+C20+G8{0.3}"), ("C20+G4{0.3}", "C20+G4{0.3}"),
                       ("LG+C20+I{0.5}", "LG+C20+I{0.5}"), ("LG+I{0.5}", "LG+I{0.5}"),
                       ("LG+C20+I{0.5}+G4{0.3}", "LG+C20+I{0.5}+G4{0.3}"),
                       ("LG+I{0.5}+G4{0.3}+C20", "LG+I{0.5}+G4{0.3}+C20")]:
        go("spellings", lab, model)
    # 3. validation
    v = res["validation"]
    ident = {}
    for a in ALPHAS:
        g = go("validation", f"LG+G4{{{a}}}", f"LG+G4{{{a}}}")
        r = go("validation", f"LG+R4{{gamma({a})}}", "LG+" + r4(a))
        n = go("validation", f"LG+G4{{{a}}}+C20", mp.c20_model(a))
        c = go("validation", f"LG+C20+R4{{gamma({a})}}", "LG+C20+" + r4(a))
        ident[str(a)] = dict(lg_r4_equals_lg_g4=g["sha256"] == r["sha256"],
                             c20_gamma_first_equals_c20_r4=n["sha256"] == c["sha256"],
                             alisim_reports_alpha=n["alisim_reports_alpha"])
    ident["1.0"]["c20_gamma_first_equals_native_c20_alpha1"] = \
        v["LG+G4{1.0}+C20"]["sha256"] == res["defect"]["LG+C20+G4{1.0}"]["sha256"]
    res["byte_identity"] = ident
    ks = {}
    for a in (0.3, 1.0, 2.6):
        for base, lab in [("LG+" + FLAT, "LG"), ("LG+C20+" + FLAT, "C20")]:
            S.L = 4000
            e = S.explicit(f"explicit_{lab}_{a}", base, a, 777)
            nd_e, fc_e = S.stats(e)
            nat = S.run(f"native_{lab}_{a}_4000", ("LG+" + r4(a)) if lab == "LG" else mp.c20_model(a),
                        seed=4242)
            nd_n, fc_n = S.stats(nat)
            S.L = args.length
            k1, k2 = stats.ks_2samp(fc_e, fc_n), stats.ks_2samp(nd_e, nd_n)
            ks[f"{lab} alpha {a}"] = dict(
                explicit={k_: e[k_] for k_ in ("distinct_mean", "fitch_mean", "fitch_cv")},
                native=dict(model=nat["model"], **{k_: nat[k_] for k_ in ("distinct_mean", "fitch_mean", "fitch_cv")}),
                ks_fitch_D=round(float(k1.statistic), 4), ks_fitch_p=round(float(k1.pvalue), 4),
                ks_distinct_D=round(float(k2.statistic), 4), ks_distinct_p=round(float(k2.pvalue), 4))
            print(f"explicit vs native {lab} a={a}: {ks[f'{lab} alpha {a}']}", flush=True)
    res["explicit_vs_native"] = ks
    ok = (res["defect_verdict"]["c20_outputs_identical_for_all_alphas_and_without_G"]
          and all(x["lg_r4_equals_lg_g4"] and x["c20_gamma_first_equals_c20_r4"] for x in ident.values())
          and ident["1.0"]["c20_gamma_first_equals_native_c20_alpha1"]
          and all(x["ks_fitch_p"] > 0.01 and x["ks_distinct_p"] > 0.01 for x in ks.values()))
    res["verdict"] = "PASS" if ok else "FAIL"
    with open(args.out + ".json", "w") as f:
        json.dump(res, f, indent=1)
    with open(args.out + ".md", "w") as f:
        f.write(render_md(res))
    print("verdict", res["verdict"])


def render_md(res):
    L = ["# AliSim gamma shape with the C20 mixture (repro)\n",
         f"Generated by `validation/repro/repro_c20_gamma.py`; tree `{res['meta']['tree']}`, "
         f"{res['meta']['length']} columns per simulation (4,000 for the explicit construction), one "
         f"thread, fixed seeds. {res['meta']['iqtree']}. Verdict: **{res['verdict']}**.\n",
         "Per-column summaries: distinct residues (mean), multi-state Fitch changes on the tree "
         "(mean, CV = sd / mean; a smaller α gives a larger CV).\n",
         "## 1. The defect\n", "| model | AliSim reports α | category rates | distinct | Fitch mean | Fitch CV | SHA-256 |",
         "|---|---|---|---|---|---|---|"]
    for sec in ("defect", "spellings"):
        if sec == "spellings":
            L += ["", "## 2. Other spellings\n", "| model | AliSim reports α | category rates | distinct | invariant share | Fitch CV | SHA-256 |",
                  "|---|---|---|---|---|---|---|"]
        for lab, r in res[sec].items():
            if "error" in r:
                L.append(f"| `{lab}` | error: {r['error']} | | | | | |")
                continue
            mid = (f"{r['fitch_mean']}" if sec == "defect" else f"{r['invariant_share']}")
            L.append(f"| `{lab}` | {', '.join(r['alisim_reports_alpha']) or '–'} | {' '.join(r['alisim_category_rates'])} | "
                     f"{r['distinct_mean']} | {mid} | {r['fitch_cv']} | {r['sha256'][:12]} |")
    dv = res["defect_verdict"]
    L += ["", f"`LG+C20+G4{{α}}` output identical for α 0.3 / 1 / 3 and to plain `LG+C20`: "
          f"**{dv['c20_outputs_identical_for_all_alphas_and_without_G']}** (Fitch CV {dv['c20_fitch_cv']}); "
          f"`LG+G4{{α}}` responds: **{dv['lg_outputs_differ_by_alpha']}** (Fitch CV {dv['lg_fitch_cv']}).\n",
          "## 3. Validation of `LG+G4{α}+C20`\n",
          "| α | LG+R4{gamma rates} = LG+G4{α} (bytes) | LG+G4{α}+C20 = LG+C20+R4{gamma rates} (bytes) | AliSim reports α |",
          "|---|---|---|---|"]
    for a, x in res["byte_identity"].items():
        L.append(f"| {a} | {x['lg_r4_equals_lg_g4']} | {x['c20_gamma_first_equals_c20_r4']} | {', '.join(x['alisim_reports_alpha'])} |")
    L += ["", f"At α = 1, `LG+G4{{1}}+C20` = native `LG+C20+G4` (bytes): "
          f"**{res['byte_identity']['1.0'].get('c20_gamma_first_equals_native_c20_alpha1')}**.\n",
          "Explicit 4-category construction (equal rates per category, `--branch-scale` = category "
          "mean rate, columns assigned by a seeded draw) against the native spelling, 4,000 columns "
          "each, two-sample KS:\n",
          "| model, α | explicit distinct / Fitch mean / CV | native distinct / Fitch mean / CV | KS Fitch D (p) | KS distinct D (p) |",
          "|---|---|---|---|---|"]
    for lab, x in res["explicit_vs_native"].items():
        e, n = x["explicit"], x["native"]
        L.append(f"| {lab} | {e['distinct_mean']} / {e['fitch_mean']} / {e['fitch_cv']} | "
                 f"{n['distinct_mean']} / {n['fitch_mean']} / {n['fitch_cv']} | {x['ks_fitch_D']} ({x['ks_fitch_p']}) | "
                 f"{x['ks_distinct_D']} ({x['ks_distinct_p']}) |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
