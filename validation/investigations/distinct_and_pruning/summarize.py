"""Render the measurement tables (Markdown) from results/*.json -> results/tables.md"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")


def f(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return f"{x:,}"


def ratio(a, b):
    return "–" if not b or a is None else f"{a / b:.3f}"


def main():
    m = json.load(open(os.path.join(R, "measure.json")))
    out = []
    out.append("### Q1: distinct tests\n")
    out.append("| dataset | k | W | n_evaluated | n_testable | column classes / valid cols | "
               "distinct partitions / n_testable | distinct partitions / n_evaluated | "
               "distinct count tables (canon.) / n_testable | n_testable_tarone / n_testable |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in m:
        if r["n_evaluated"] == 0:
            continue
        out.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["dataset"], r["k"], r["W"], f(r["n_evaluated"]), f(r["n_testable"]),
            f"{r['n_column_classes']}/{r['n_valid_cols']} = {r['n_column_classes'] / r['n_valid_cols']:.3f}",
            ratio(r["distinct_partitions_testable"], r["n_testable"]),
            ratio(r["distinct_partitions_evaluated"], r["n_evaluated"]),
            ratio(r.get("distinct_count_tables_canon"), r["n_testable"]),
            ratio(r.get("n_testable_tarone"), r["n_testable"])))
    out.append("\n### Q2: pruning\n")
    out.append("| dataset | k | W | n_evaluated | unidentifiable | prefix-empty (skippable, exact) | "
               "any (k-1)-margin empty | prefix rule + Tarone bound at final j* | "
               "popcount work skipped (prefix rule) | bound checks / violations |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in m:
        if r["n_evaluated"] == 0:
            continue
        out.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {}/{} |".format(
            r["dataset"], r["k"], r["W"], f(r["n_evaluated"]), f(r["frac_unidentifiable"]),
            f(r["frac_prefix_empty"]), f(r["frac_any_margin_empty"]),
            f(r.get("frac_tarone_prefix_prunable_at_final_j")),
            f(r["work_frac_skipped_prefix_rule"]), r.get("bound_checked"),
            r.get("bound_violations")))
    p = os.path.join(R, "proto_bench.json")
    if os.path.exists(p):
        b = json.load(open(p))
        out.append(f"\n### Q2: prototype wall-clock (1 thread, best of 5; load average "
                   f"{b['loadavg_start'][0]:.1f} at start, {b['loadavg_end'][0]:.1f} at end)\n")
        out.append("| dataset | k | W | n_evaluated | unidentifiable | skipped by prefix rule | "
                   "+ skipped by pair rule | base s | prefix s | prefix+pairs s | speed-up prefix | "
                   "speed-up prefix+pairs | outputs identical |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in b["records"]:
            out.append(f"| {r['dataset']} | {r['K']} | {r['W']} | {r['n_eval']:,} | "
                       f"{r['n_unid'] / max(1, r['n_eval']):.3f} | {r['frac_skip_prefix']:.3f} | "
                       f"{r['frac_skip_pair']:.3f} | {r['t_base']:.4f} | {r['t_prefix']:.4f} | "
                       f"{r['t_pairs']:.4f} | {r['speedup_prefix']:.2f}x | "
                       f"{r['speedup_pairs']:.2f}x | {r['identical']} |")
    p = os.path.join(R, "measure_strata.json")
    if os.path.exists(p):
        out.append("\n### Q2: with five strata (1000 Genomes, all super-populations)\n")
        out.append("| k | W | n_evaluated | untestable (strata) | prefix-empty in every stratum | "
                   "unidentifiable pooled | prefix-empty pooled |")
        out.append("|---|---|---|---|---|---|---|")
        for r in json.load(open(p)):
            out.append(f"| {r['k']} | {r['W']} | {r['n_evaluated']:,} | "
                       f"{r['frac_untestable_strata']:.3f} | {r['frac_prefix_empty_all_strata']:.3f} | "
                       f"{r['frac_unidentifiable_pooled']:.3f} | {r['frac_prefix_empty_pooled']:.3f} |")
    p = os.path.join(R, "sim_fwer.json")
    if os.path.exists(p):
        out.append("\n### Q1d: FWER on null data with duplicated columns\n")
        out.append("| design | k | W | reps | mean n_testable | mean D_partition | mean D_counts | "
                   "alpha | minimal | partition | counts | tarone | tarone over partitions |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for s in json.load(open(p)):
            for a in (0.05, 0.2):
                cells = " | ".join(f"{s[f'fwer_{r}_{a}']:.3f} (≤{s[f'fwer_{r}_{a}_cp95']:.3f})"
                                   for r in ("minimal", "partition", "counts", "tarone",
                                             "tarone_part"))
                out.append(f"| {s['design']} | {s['k']} | {s['W']} | {s['reps']} | "
                           f"{s['mean_n_testable']:.0f} | {s['mean_D_part']:.0f} | "
                           f"{s['mean_D_counts']:.0f} | {a} | {cells} |")
    p = os.path.join(R, "tarone_distinct.json")
    if os.path.exists(p):
        out.append("\n### Q1: distinct partitions on top of full Tarone (alpha = 0.05, exact unbinned p_min)\n")
        out.append("| dataset | k | W | n_testable | D_partition | j* Tarone | j* Tarone over partitions | "
                   "engine j* (binned) | gain partition vs testable (decades) | gain Tarone vs testable | "
                   "extra gain partition on top of Tarone |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in json.load(open(p)):
            out.append(f"| {r['dataset']} | {r['k']} | {r['W']} | {r['n_testable']:,} | "
                       f"{r['D_partition']:,} | {r['j_tarone']:,} | {r['j_tarone_partition']:,} | "
                       f"{r['engine_n_testable_tarone']:,} | {r['decades_partition_vs_testable']:.2f} | "
                       f"{r['decades_tarone_vs_testable']:.2f} | {r['decades_tarone_partition_vs_tarone']:.2f} |")
    open(os.path.join(R, "tables.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
