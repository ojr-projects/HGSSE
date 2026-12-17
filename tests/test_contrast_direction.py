"""M9b: direction of a contrast hit (``carried_by``, ``Hits.is_carried_by``; plan §20.2).

Synthetic designs (hgsse.synth.binary_groups_blocks): a k-way term in group A only, in B
only, in both with equal strength (no contrast hit), in both with opposite signs
("reversed"); the rule on hand-made per-group statistics; G > 2; Parquet / Arrow round trip
with non-identifier group names.
"""

import math

import numpy as np
import pytest

import hgsse
from hgsse import synth as S
from hgsse.hits import CARRIED_BY_Z, carried_by, read_parquet
from hgsse.topology import Topology

pytestmark = pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")

# blocks: 0 = A only, 1 = B only, 2 = both equal, 3 = both opposite, 4.. = none
_THETA = np.array([[2.5, 0.0, 2.0, 2.0, 0, 0, 0, 0],
                   [0.0, 2.5, 2.0, -2.0, 0, 0, 0, 0]])


def _scan(k, names, seed=11, sizes=(1500, 1500)):
    th = np.zeros((2, 8))
    th[:, :4] = _THETA[:, :4]
    X, groups, tr = S.binary_groups_blocks(list(sizes), 8, k, theta=th, maf=(0.3, 0.5),
                                           seed=seed)
    ds = hgsse.Dataset.from_numpy(X)
    lab = np.asarray(names, dtype=object)[groups]
    res = hgsse.scan(ds, Topology.window(k, k), contrast=lab, reference=names[0],
                     top_k=10_000, device="cpu")
    h = res.hits
    row = {tuple(l): i for i, l in enumerate(np.asarray(h.loci).tolist())}
    return h, [row[tuple(b)] for b in tr["block_loci"][:4].tolist()]


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("names", [("input", "selected"), ("ref lib", "sel-1"), (0, 1)])
def test_direction_of_planted_designs(k, names):
    h, (ra, rb, req, rop) = _scan(k, list(names))
    a, b = str(names[0]), str(names[1])
    cb = np.asarray(h.carried_by)
    bonf = math.log10(0.05)
    # A only / B only: contrast hits carried by that group
    assert h.log10_p_bonf[ra] < bonf and cb[ra] == a
    assert h.log10_p_bonf[rb] < bonf and cb[rb] == b
    # both, equal strength: no contrast hit (the term does not differ)
    assert h.log10_p[req] > -3
    # both, opposite signs: a contrast hit, "reversed"
    assert h.log10_p_bonf[rop] < bonf and cb[rop] == "reversed"
    # mask helper
    assert h.is_carried_by(names[0])[ra] and not h.is_carried_by(names[0])[rb]
    assert h.is_carried_by(b)[rb]                       # string form of the label
    assert h.is_carried_by("reversed")[rop]
    m = h.is_carried_by("neither")
    assert m.dtype == bool and m.shape == (len(h),)
    np.testing.assert_array_equal(
        h.is_carried_by(a) | h.is_carried_by(b) | h.is_carried_by("reversed") | m,
        np.ones(len(h), bool))
    with pytest.raises(ValueError, match="not a contrast group"):
        h.is_carried_by("other")
    counts = h.meta["contrast"]["carried_by_counts"]
    assert sum(counts.values()) == len(h) and counts["reversed"] >= 1
    assert "carried_by_rule" in h.meta["contrast"]


def test_parquet_and_arrow_round_trip(tmp_path):
    h, rows = _scan(2, ["ref lib", "sel-1"])
    tbl = h.to_arrow()
    assert tbl.column("carried_by").to_pylist() == np.asarray(h.carried_by).tolist()
    p = tmp_path / "h.parquet"
    h.to_parquet(p)
    t2, meta = read_parquet(p)
    got = t2.column("carried_by").to_pylist()
    assert got[rows[0]] == "ref lib" and got[rows[1]] == "sel-1" and got[rows[3]] == "reversed"
    assert meta["contrast"]["carried_by_counts"] == h.meta["contrast"]["carried_by_counts"]
    try:
        import pandas  # noqa: F401
    except ImportError:
        return
    assert list(h.to_pandas()["carried_by"]) == got


def test_rule_on_hand_made_statistics():
    z = CARRIED_BY_Z
    names = ["A", "B"]
    th = np.array([[1.0, 0.1], [0.2, -1.0], [1.0, 1.0], [1.0, -1.0], [1.0, -1.0], [0.5, -0.5],
                   [np.inf, 1.0], [np.nan, np.nan], [1.0, 1.0]])
    g2 = np.array([[9.0, 0.5], [0.0, 16.0], [25.0, 4.5], [9.0, 4.0], [9.0, 3.0], [3.9, 3.9],
                   [30.0, 1.0], [np.nan, np.nan], [4.0, 9.0]])
    out = carried_by(th, g2, names)
    assert out.tolist() == ["A", "B", "A", "reversed", "A", "neither", "A", "neither", "B"]
    assert (z * z) == 4.0                     # |z| >= 2  <=>  g2 >= 4
    # reserved names never collide with the labels
    assert carried_by(th[:2], g2[:2], ["reversed", "x"]).tolist() == ["group:reversed", "x"]
    # G > 2: the largest within-group g2, never "reversed"
    th3 = np.array([[1.0, -1.0, 0.0], [0.1, 0.1, 0.1]])
    g23 = np.array([[9.0, 16.0, 0.0], [1.0, 2.0, 3.0]])
    assert carried_by(th3, g23, ["a", "b", "c"]).tolist() == ["b", "neither"]
    assert carried_by(np.zeros((0, 2)), np.zeros((0, 2)), names).shape == (0,)


def test_three_groups_descriptive():
    th = np.zeros((3, 6))
    th[2, 1] = 2.5
    X, groups, tr = S.binary_groups_blocks([1200, 1200, 1200], 6, 2, theta=th, maf=(0.3, 0.5),
                                           seed=4)
    ds = hgsse.Dataset.from_numpy(X)
    lab = np.array(["x", "y", "z"])[groups]
    h = hgsse.scan(ds, Topology.window(2, 2), contrast=lab, top_k=3, device="cpu").hits
    assert tuple(h.loci[0]) == tuple(tr["block_loci"][1])
    assert h.carried_by[0] == "z" and h.is_carried_by("z")[0]
    assert "reversed" not in set(np.asarray(h.carried_by).tolist())


def test_is_carried_by_needs_contrast_hits():
    X, _ = S.binary_ld(M=200, L=30, seed=1)
    h = hgsse.scan(hgsse.Dataset.from_numpy(X), Topology.window(2, 3), top_k=3,
                   device="cpu").hits
    with pytest.raises(ValueError, match="contrast scan"):
        h.is_carried_by("a")
