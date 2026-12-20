"""Render the Markdown tables of docs/investigations/onehot_collapse.md from results/*.json.
Prints to stdout (and writes results/tables.md)."""

from __future__ import annotations

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")


def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, nd=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    if isinstance(x, int):
        return f"{x:,}"
    if x == 0:
        return "0"
    if abs(x) < 1e-3 or abs(x) >= 1e5:
        return f"{x:.2e}"
    return f"{x:.{nd}g}"


def pm(rate, se):
    return f"{f(rate)} ± {f(se, 2)}"


def main():
    out = []
    ex = load("exact.json")
    if ex:
        out.append("### Closed-form chain example (3 letters, 3 sites)\n")
        out.append("| J (= pairwise log OR of the coupled letters) | θ closed form | θ by enumeration | ncp per sample | M for 50 % power at p < 5e-8 |")
        out.append("|---|---|---|---|---|")
        for c in ex["closed_form"]:
            out.append(f"| {c['J']} | {f(c['theta_closed_form'])} | {f(c['theta_enumerated'])} | "
                       f"{f(c['ncp_per_sample'])} | {f(c['m_for_50pct_power_at_5e8'])} |")
        out.append("\n### Structural checks (max |θ| over channel tuples, exact)\n")
        out.append("| case | max abs value |")
        out.append("|---|---|")
        for s in ex["structural"]:
            out.append(f"| {s['case']} | {f(s['value'])} |")
        out.append("\n### Exact induced term over random Potts models (onehot, major_minor, R/Y)\n")
        out.append("Predicted rejection rate at α = 0.001 (mean over valid channel tuples) at M = 1e3 / 1e4 / 1e5 / 1e6.\n")
        out.append("| r | k | couplings | strength (σ_J) | reduction | models | channel tuples | median abs θ | q90 abs θ | median ncp₁ | q90 ncp₁ | rate@0.1% M=1e3 / 1e4 / 1e5 / 1e6 | full-table ncp₁ (max) |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for g in ex["grid"]:
            rates = " / ".join(f(g[f"pred_rate_M{M}_a0.001"]) for M in (1000, 10000, 100000, 1000000))
            out.append(f"| {g['r']} | {g['k']} | {g['topology']} | {g['coupling']} ({g['sigma_j']}) | {g['reduction']} | "
                       f"{g['n_models']} | {f(g['n_tuples'])} | {f(g['abs_theta_median'])} | {f(g['abs_theta_q90'])} | "
                       f"{f(g['ncp1_median'])} | {f(g['ncp1_q90'])} | {rates} | {f(g['full_table_ncp1_max'])} |")
    sim = load("simulate.json")
    if sim:
        out.append("\n### Engine scans of pairwise-only data (measured)\n")
        out.append("Rates are over every identifiable channel tuple of every block (block-cluster SE). "
                   "`asym` = χ²₁ p from the engine; exact conditional p where M ≤ 1e4 in the next table. "
                   "Bonf = calls at exact (M ≤ 1e4) or asymptotic p < 0.05 / (testable channel tuples of the block); "
                   "blocks w/ call = share of blocks with at least one. Pred = exact prediction from the model's ncp.\n")
        out.append("| r | k | couplings | M | blocks | tests | onehot rej 5 % | onehot rej 0.1 % | pred 0.1 % | rej p<5e-8 | λ_gc | λ_q95 | Bonf calls (blocks w/ call) | major_minor rej 0.1 % (λ_q95) | R/Y rej 0.1 % (λ_q95) | full-table rej 0.1 % |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for s in sim["summary"]:
            oh = s.get("onehot")
            if not oh:
                continue
            mm = s.get("major_minor", {})
            ry = s.get("R/Y", {})
            ft = s.get("full_table", {})
            cp = "none" if s["coupling"] == "none" else f"{s['topology']} {s['coupling']}"
            out.append(
                f"| {s['r']} | {s['k']} | {cp} | {f(s['M'])} | {s['n_blocks']} | {f(oh['n_tests'])} | "
                f"{pm(oh['rej_asym_0.05'], oh['rej_asym_0.05_se'])} | {pm(oh['rej_asym_0.001'], oh['rej_asym_0.001_se'])} | "
                f"{f(s.get('pred_onehot', {}).get('0.001'))} | {f(oh['rej_asym_5e-08'])} | {f(oh['lambda_gc'])} | {f(oh['lambda_q95'])} | "
                f"{oh['bonf_block_calls']} ({f(oh['bonf_block_frac_blocks'], 2)}) | "
                f"{f(mm.get('rej_asym_0.001'))} ({f(mm.get('lambda_q95'))}) | "
                f"{f(ry.get('rej_asym_0.001')) if ry else '–'}{' (' + f(ry.get('lambda_q95')) + ')' if ry else ''} | "
                f"{f(ft.get('rej_0p001'))} |")
        out.append("\n### Exact conditional p (M ≤ 1e4), onehot\n")
        out.append("| r | k | couplings | M | rej 5 % exact | rej 0.1 % exact | binomial SE at 0.1 % |")
        out.append("|---|---|---|---|---|---|---|")
        for s in sim["summary"]:
            oh = s.get("onehot")
            if not oh or "rej_exact_0.05" not in oh:
                continue
            cp = "none" if s["coupling"] == "none" else f"{s['topology']} {s['coupling']}"
            out.append(f"| {s['r']} | {s['k']} | {cp} | {f(s['M'])} | {pm(oh['rej_exact_0.05'], oh['rej_exact_0.05_se'])} | "
                       f"{pm(oh['rej_exact_0.001'], oh['rej_exact_0.001_se'])} | {f(oh['rej_exact_0.001_binom_se'], 2)} |")
        out.append("\n### hits.verify on onehot hits (p < 1e-4) of strong-coupling data, M = 1e5\n")
        out.append("| r | k | couplings | hits verified | dominant-pair confirmed | dominant-pair exact p < 0.05 | omnibus bootstrap p < 0.05 |")
        out.append("|---|---|---|---|---|---|---|")
        for s in sim["summary"]:
            v = s.get("onehot", {}).get("verify")
            if v:
                out.append(f"| {s['r']} | {s['k']} | {s['topology']} {s['coupling']} | {v['n_hits']} | {v['dp_confirmed']} | "
                           f"{f(v['dp_rate_p_lt_0p05'])} | {f(v['omni_rate_p_lt_0p05'])} |")
    for name in ("real_pairwise_selex.json", "real_pairwise_msa.json", "real_pairwise_msa4.json"):
        rp = load(name)
        if not rp:
            continue
        out.append(f"\n### Artefact implied by real pairwise structure ({name})\n")
        out.append("| dataset | k | W | reduction | data | M | channel tuples sized | max ncp₁ | max M·ncp₁ | pred rate 0.1 % | pred λ_q95 | expected excess Bonferroni calls |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for s in rp["records"]:
            out.append(f"| {s['dataset']} | {s['k']} | {s.get('W', 'all')} | {s['reduction']} | {s['data']} | {f(s['M'])} | "
                       f"{f(s['n_channel_tuples'])} | {f(s['ncp1_max'])} | {f(s['M_ncp_max'])} | {f(s['pred_rate_0.001'])} | "
                       f"{f(s['pred_lambda_q95'])} | {f(s['pred_bonf_calls_scaled'])} |")
    rc = load("real_checks.json")
    if rc:
        out.append("\n### Pairwise |log OR| between valid one-hot channels\n")
        out.append("| source | pairs×channels | median | q90 | q99 | max |")
        out.append("|---|---|---|---|---|---|")
        for k_, v in rc["couplings"].items():
            out.append(f"| {k_} | {f(v['n'])} | {f(v['q50'])} | {f(v['q90'])} | {f(v['q99'])} | {f(v['max'])} |")
        out.append("\n### SELEX background onehot k = 3 Bonferroni hits, re-tested on the full 4×4×4 table\n")
        out.append("| library | hit (pos:letter) | G² (1 df) | full-table no-3-way log10 p (27 df) | G² predicted from pairwise structure alone | verify: dominant pair confirmed | omnibus log10 p (boot, floor −2.3) |")
        out.append("|---|---|---|---|---|---|---|")
        for lib in rc["selex_hits"]:
            for h in lib["hits"]:
                out.append(f"| {lib['tf'].split('_')[0]} (M = {f(lib['M'])}) | {' '.join(h['label'])} | {f(h['g2'])} | "
                           f"{f(h['full_log10_p'])} | {f(h['pred_g2_from_pairwise'])} | {h['dp_confirmed']} | {f(h['omni_log10_p_boot'])} |")
    text = "\n".join(out)
    with open(os.path.join(R, "tables.md"), "w") as fh:
        fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
