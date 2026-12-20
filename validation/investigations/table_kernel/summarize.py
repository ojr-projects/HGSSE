"""Render results/*.jsonl as Markdown tables (printed; pasted into docs/investigations/table_kernel.md)."""
import json
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")


def load(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def speed(name="speed.jsonl"):
    rows = load(name)
    print("| data | k | markers | tool / mode | statistic | tuples/s (6 thr) | load |")
    print("|---|---|---|---|---|---|---|")
    for d in rows:
        if d["tool"] == "prototype":
            name = f"prototype {d['mode']}"
            st = d["stat"] + (f" (cut {d['cut']:.1f})" if d["stat"] in ("chanb", "chans", "omnib", "chanpb", "omnipb") else "")
        else:
            name = "HGSSE engine CPU (measured)"
            st = "1-df plain g2, top_k=100" if "plain" in d["tool"] else "1-df contrast, top_k=100"
        print(f"| {d['data']} | {d['k']} | {d['L']} | {name} | {st} | {d['tuples_per_s']:.3g} | {d['load']:.1f} |")


def power():
    rows = load("power.jsonl")
    rows.sort(key=lambda d: (d["k"], d["M"], d["shape"], tuple(d["maf"]), d["beta"]))
    print("| k | M | shape | MAF | beta | one-hot exact (engine) | one-hot asympt. | omnibus | assoc (MI) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for d in rows:
        print(f"| {d['k']} | {d['M']} | {d['shape']} | {'/'.join(str(x) for x in d['maf'])} | {d['beta']:.3g} | "
              f"{d['power_onehot']:.2f} | {d['power_onehot_asy']:.2f} | {d['power_omni']:.2f} | {d['power_assoc']:.2f} |")


def speed_headline():
    speed("speed_headline.jsonl")


def power_summary():
    rows = load("power.jsonl")
    g = defaultdict(list)
    for d in rows:
        g[(d["k"], d["M"], d["shape"], tuple(d["maf"]))].append(d)
    print("| k | M | shape | MAF | mean power one-hot (exact) | mean power omnibus | mean power assoc | winner |")
    print("|---|---|---|---|---|---|---|---|")
    for key in sorted(g):
        v = g[key]
        a = sum(d["power_onehot"] for d in v) / len(v)
        b = sum(d["power_omni"] for d in v) / len(v)
        c = sum(d["power_assoc"] for d in v) / len(v)
        w = "omnibus" if b > a + 0.05 else "one-hot" if a > b + 0.05 else "tie"
        print(f"| {key[0]} | {key[1]} | {key[2]} | {'/'.join(str(x) for x in key[3])} | {a:.2f} | {b:.2f} | {c:.2f} | {w} |")


def _b50(pts, key):
    """beta at 50% power by linear interpolation on (beta, power); None if not bracketed."""
    pts = sorted(pts, key=lambda d: d["beta"])
    for a, b in zip(pts, pts[1:]):
        pa, pb = a[key], b[key]
        if pa < 0.5 <= pb:
            return a["beta"] + (0.5 - pa) * (b["beta"] - a["beta"]) / (pb - pa)
    return None


def power_b50():
    rows = load("power.jsonl")
    g = defaultdict(list)
    for d in rows:
        g[(d["k"], d["M"], d["shape"], tuple(d["maf"]))].append(d)
    print("| k | M | shape | MAF | beta50 one-hot (engine, exact) | beta50 omnibus | ratio one-hot/omnibus | equivalent sample-size ratio (ratio^2) |")
    print("|---|---|---|---|---|---|---|---|")
    for key in sorted(g):
        a = _b50(g[key], "power_onehot")
        b = _b50(g[key], "power_omni")
        if a is None or b is None:
            print(f"| {key[0]} | {key[1]} | {key[2]} | {'/'.join(str(x) for x in key[3])} | {a if a is None else f'{a:.3g}'} | {b if b is None else f'{b:.3g}'} | – | – |")
            continue
        r = a / b
        print(f"| {key[0]} | {key[1]} | {key[2]} | {'/'.join(str(x) for x in key[3])} | {a:.3g} | {b:.3g} | {r:.2f} | {r*r:.2f} |")


def null():
    rows = load("null.jsonl")
    rows.sort(key=lambda d: (d["k"], d["scenario"], d["M"], tuple(d["maf"])))
    print("| k | scenario | M | MAF | reps | omnibus mean G2 (df) | omni rate 0.05 | 0.01 | 1e-3 | 1e-4 | one-hot exact 0.05 | 0.01 | 1e-3 | one-hot asympt. 0.05 | 0.01 | 1e-3 | assoc rate 0.05 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d in rows:
        print(f"| {d['k']} | {d['scenario']} | {d['M']} | {'/'.join(str(x) for x in d['maf'])} | {d['reps']} | "
              f"{d['omni_mean_g2']:.2f} ({d['df']}) | {d['omni_rate_0.05']:.4f} | {d['omni_rate_0.01']:.4f} | "
              f"{d['omni_rate_0.001']:.5f} | {d['omni_rate_0.0001']:.5f} | {d['onehot_exact_rate_0.05']:.4f} | "
              f"{d['onehot_exact_rate_0.01']:.4f} | {d['onehot_exact_rate_0.001']:.5f} | {d['onehot_asy_rate_0.05']:.4f} | "
              f"{d['onehot_asy_rate_0.01']:.4f} | {d['onehot_asy_rate_0.001']:.5f} | {d['assoc_rate_0.05']:.3f} |")


if __name__ == "__main__":
    import sys
    for w in (sys.argv[1:] or ["speed", "power_summary", "power", "null"]):
        print(f"\n### {w}\n")
        globals()[w]()
