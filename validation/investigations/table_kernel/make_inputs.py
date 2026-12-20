"""Write the M14 speed inputs in the prototype's binary format (validation/cache/table_kernel/).

Same data as validation/head_to_head.py speed_suite: GAMETES Epistasis_2_Way_1000atts (0/1/2,
c = 3, case/control groups) and the yeast BYxRM cross (haploid, c = 2; CopperSulfate binarised
at the median, missing dropped), thinned with head_to_head.thin to 28,220 / 5,000 / 1,000 /
400 markers. Format: int32 M, L, c, G; uint8 group[M]; uint8 geno[L][M].
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import head_to_head as hh  # noqa: E402

OUT = os.path.join(HERE, "..", "..", "cache", "table_kernel")


def write(path, G, y, c, n_groups=2):
    G = np.asarray(G)
    M, L = G.shape
    with open(path, "wb") as f:
        np.array([M, L, c, n_groups], dtype=np.int32).tofile(f)
        np.asarray(y, dtype=np.uint8).tofile(f)
        np.ascontiguousarray(G.T.astype(np.uint8)).tofile(f)
    print(path, M, L, c)


def main():
    os.makedirs(OUT, exist_ok=True)
    g = hh.load_gametes(hh.GAMETES_SETS[-1])
    write(os.path.join(OUT, "gametes1000.bin"), g["G"], g["y"], 3)
    # one group (no phenotype): for checking the counting harness against plain g2 scans
    write(os.path.join(OUT, "gametes1000_g1.bin"), g["G"], np.zeros_like(g["y"]), 3, 1)
    Y = hh.load_yeast()
    keep, y, _ = hh.binarise(Y["traits"]["CopperSulfate"])
    for n in (28220, 5000, 2000, 1000, 400):
        idx = np.arange(hh.YEAST_SHAPE[1]) if n == hh.YEAST_SHAPE[1] else hh.thin(hh.YEAST_SHAPE[1], n)
        write(os.path.join(OUT, f"yeast_{n}.bin"), Y["X"][keep][:, idx], y, 2)


if __name__ == "__main__":
    main()
