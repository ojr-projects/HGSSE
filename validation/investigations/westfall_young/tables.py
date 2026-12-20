"""Markdown tables for docs/investigations/westfall_young.md from the results/*.json files."""
from __future__ import annotations

import glob
import json
import math
import os

from scipy import stats

import wy_common as wc

R = wc.RESULTS


def z_of(log10_p):
    return float(stats.norm.isf(10 ** log10_p / 2))


def f(x, nd=2):
    if isinstance(x, str):
        x = float(x)
    if x is None or x != x:
        return "–"
    return "–" if x is None else (f"{x:.{nd}f}" if abs(x) < 1000 else f"{x:,.0f}")


def fold_cell(s):
    return f"{f(s['fold_vs_bonf'])} [{f(s['fold_vs_bonf_lo'])}, {f(s['fold_vs_bonf_hi'])}]"


def main():
    L = []
    L.append("### Loosening on real data\n")
    L.append("| data | k | tests (n_testable) | J | WY / Bonferroni, asymptotic p [95 % MC] | "
             "WY / Bonferroni, exact p [95 % MC] | Bonferroni z | WY z (exact) | device | s / perm |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in json.load(open(os.path.join(R, "real_yeast.json"))):
        e = r["exact"]
        L.append(f"| yeast {r['trait']}, {r['markers']} markers | {r['k']} | {r['n_testable']:,} | {r['J']} | "
                 f"{fold_cell(r['asymptotic'])} | {fold_cell(e)} | {z_of(e['log10_t_bonf']):.2f} | "
                 f"{z_of(e['log10_t_wy']):.2f} | CPU 6 thr | {r['secs_per_perm_median']:.3f} |")
    for p in sorted(glob.glob(os.path.join(R, "gpu_yeast_*_cuda.json"))):
        r = json.load(open(p))
        if "exact" not in r:
            continue
        e = r["exact"]
        L.append(f"| yeast {r['trait']}, {r['markers']} markers | {r['k']} | {r['obs']['n_testable']:,} | "
                 f"{len(r['mins_a'])} | {fold_cell(r['asymptotic'])} | {fold_cell(e)} | "
                 f"{z_of(e['log10_t_bonf']):.2f} | {z_of(e['log10_t_wy']):.2f} | GPU | "
                 f"{r['secs_per_perm_median']:.3f} |")
    for r in json.load(open(os.path.join(R, "real_selex.json"))):
        e = r["exact"]
        L.append(f"| SELEX {r['lib'].split('_')[0]} ({r['L']} nt, fg {r['M_fg']:,} / bg {r['M_bg']:,}) | "
                 f"{r['k']} | {r['n_testable']:,} | {r['J']} | {fold_cell(r['asymptotic'])} | "
                 f"{fold_cell(e)} | {z_of(e['log10_t_bonf']):.2f} | {z_of(e['log10_t_wy']):.2f} | "
                 f"CPU 6 thr | {r['secs_per_perm_median']:.3f} |")
    p = os.path.join(R, "real_selex_big.json")
    if os.path.exists(p):
        for r in json.load(open(p)):
            e = r["exact"]
            L.append(f"| SELEX {r['lib'].split('_')[0]} (repeat, more permutations) | {r['k']} | "
                     f"{r['n_testable']:,} | {r['J']} | {fold_cell(r['asymptotic'])} | {fold_cell(e)} | "
                     f"{z_of(e['log10_t_bonf']):.2f} | {z_of(e['log10_t_wy']):.2f} | CPU 6 thr | "
                     f"{r['secs_per_perm_median']:.3f} |")
    L.append("")
    L.append("### 1000 Genomes EUR (no phenotype)\n")
    L.append("| k | window | scheme | n_evaluated | n_testable | full-Tarone j | J | WY / Bonferroni (exact) [95 % MC] | "
             "WY / full Tarone (exact) | WY / Bonferroni (asymptotic) | M_eff / n_testable | median testable-Tarone j in replicates |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in json.load(open(os.path.join(R, "real_human.json"))):
        e, a = r["exact"], r["asymptotic"]
        L.append(f"| {r['k']} | {r['W']} | {r['scheme']} | {r['n_evaluated']:,} | {r['n_testable']:,} | "
                 f"{r['n_testable_tarone']:,} | {r['J']} | {fold_cell(e)} | {f(e.get('fold_vs_tarone'))} | "
                 f"{f(a['fold_vs_bonf'])} | {f(float(e['m_eff']) / r['n_testable'], 3)} | "
                 f"{r['n_testable_tarone_resampled_median']:,.0f} |")
    L.append("")
    p = os.path.join(R, "yeast_worth.json")
    if os.path.exists(p):
        w = json.load(open(p))
        L.append("### Yeast M14 detection scan, all 19 traits\n")
        L.append("| trait | M | WY / Bonferroni [95 % MC] | observed min log10 p | pairs Bonf / WY | "
                 "clumps Bonf / WY | published pairs found Bonf / WY (of n) |")
        L.append("|---|---|---|---|---|---|---|")
        tot = [0] * 6
        for tr, r in sorted(w.items()):
            L.append(f"| {tr} | {r['M']} | {f(r['fold'], 1)} [{f(r['fold_lo'], 1)}, {f(r['fold_hi'], 1)}] | "
                     f"{r['obs_min_log10_p_exact']:.2f} | {r['sig_pairs_bonf']} / {r['sig_pairs_wy']} | "
                     f"{r['clumps_bonf']} / {r['clumps_wy']} | {r['published_found_bonf']} / "
                     f"{r['published_found_wy']} ({r['n_published']}) |")
            for i, k in enumerate(("sig_pairs_bonf", "sig_pairs_wy", "clumps_bonf", "clumps_wy",
                                   "published_found_bonf", "published_found_wy")):
                tot[i] += r[k]
        L.append(f"| **total** | | | | {tot[0]} / {tot[1]} | {tot[2]} / {tot[3]} | {tot[4]} / {tot[5]} |")
        L.append("")
    for name in ("sim_fwer_main.json", "sim_fwer_strata.json"):
        p = os.path.join(R, name)
        if not os.path.exists(p):
            continue
        s = json.load(open(p))["summary"]
        L.append(f"### Synthetic ({name})\n")
        L.append("| design | datasets | J | tests | FWER WY asym | FWER WY exact | FWER Bonf asym | FWER Bonf exact | "
                 "FWER full Tarone | median WY/Bonf asym | median WY/Bonf exact | median WY/Tarone exact |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for d, v in s.items():
            def c(key):
                if key not in v:
                    return "–"
                lo, hi = v[key + "_ci"]
                return f"{v[key]:.3f} [{lo:.3f}, {hi:.3f}]"
            L.append(f"| {d} | {v['n']} | {v['J']} | {v['n_testable']:,} | {c('rej_wy_a')} | {c('rej_wy_e')} | "
                     f"{c('rej_bonf_a')} | {c('rej_bonf_e')} | {c('rej_tarone')} | "
                     f"{v['median_fold_wy_vs_bonf_a']:.2f} | {v['median_fold_wy_vs_bonf_e']:.2f} | "
                     f"{f(v.get('median_fold_wy_vs_tarone_e'))} |")
        L.append("")
    p = os.path.join(R, "timing.json")
    if os.path.exists(p):
        L.append("### Time per permutation\n")
        L.append("| case | device | mode | tests | wall s (median) | engine s | bound-skipped |")
        L.append("|---|---|---|---|---|---|---|")
        for r in json.load(open(p)):
            if "skipped" in r:
                L.append(f"| {r['case']} | {r['device']} | {r['mode']} | | skipped ({r['skipped']}) | | |")
                continue
            L.append(f"| {r['case']} | {r['device']} | {r['mode']} | {r['n_evaluated']:,} | "
                     f"{r['wall_median']:.3f} | {r['engine_median']:.3f} | "
                     f"{r['n_bound_skipped_median']:,.0f} |")
    print("\n".join(L))


if __name__ == "__main__":
    main()
