"""Headline re-measurement, all rows back to back at one load level: the real engine (CPU,
contrast, top_k=100) and the prototype's main options on GAMETES 1000 SNPs (c = 3).
Output: results/speed_headline.jsonl."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import speed  # noqa: E402

speed.OUT = os.path.join(HERE, "results", "speed_headline.jsonl")
open(speed.OUT, "w").close()
g = speed.hh.load_gametes(speed.hh.GAMETES_SETS[-1])
for k, L in ((2, 1000), (3, 1000), (4, 100)):
    cu = speed.cuts(L, k, 3)
    G = g["G"][:, :L]
    speed.engine("gametes1000", k, L, lambda G=G: speed.hh.gametes_dataset(G), g["y"])
    f = os.path.join(speed.DATA, "gametes1000.bin")
    for mode, stat in (("engine", "none"), ("mono1", "none"), ("engine", "chanb"),
                       ("mono1", "chanb"), ("mono1", "chans"), ("mono1", "omnib"),
                       ("mono1", "mi")):
        cut = cu["chan"] if stat.startswith("chan") else cu["omni"] if stat == "omnib" else 0
        speed.proto("gametes1000", f, k, mode, stat, cut, L)
