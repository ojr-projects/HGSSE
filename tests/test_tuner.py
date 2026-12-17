"""M4 tuner gates (spec §7): alphabet rule, LD decay, power, portfolio counts and JSON,
the blueprint's end-to-end API sketch."""

import json
import time
import warnings

import numpy as np
import pytest

import hgsse
from hgsse import hits as H
from hgsse import synth as S
from hgsse import tuner as T
from hgsse.dataset import Dataset

pytestmark = pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")


# ---------------------------------------------------------------------------
# reduction="auto"
# ---------------------------------------------------------------------------
def dna_third(M, L=40, seed=0, rate=0.05):
    codes, _ = S.dna_background(M, L, maf=(0.3, 0.5), third_allele_rate=rate, seed=seed)
    return codes


def test_auto_switches_dna_to_major_minor_at_M1000_k5():
    codes = dna_third(1000)
    ds = Dataset.from_numpy(codes, alphabet="DNA", reduction="auto", auto_k=5)
    assert ds.reduction == "major_minor"
    # same rule through the hook signature
    counts = np.stack([(codes == s).sum(axis=0) for s in range(4)], axis=1)
    assert T.choose_reduction(alphabet=ds.alphabet, counts=counts,
                              n_missing=np.zeros(codes.shape[1]), M=1000, k=5) == "major_minor"


def test_auto_keeps_onehot_when_M_is_ample():
    codes = dna_third(20000, L=20, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.PowerWarning)
        ds = Dataset.from_numpy(codes, alphabet="DNA", reduction="auto", auto_k=2)
    assert ds.reduction == "onehot"
    # ... but not at a higher order with the same M
    assert Dataset.from_numpy(codes, alphabet="DNA", reduction="auto",
                              auto_k=5).reduction == "major_minor"


def test_auto_other_branches():
    rng = np.random.default_rng(3)
    biallelic = np.where(rng.random((5000, 30)) < 0.3, 2, 0)      # A/G only, ample M
    assert Dataset.from_numpy(biallelic, "DNA", "auto", auto_k=2).reduction == "major_minor"
    multi = rng.integers(0, 4, (200, 30))                           # genuinely 4-allelic
    with pytest.warns(T.PowerWarning):
        assert Dataset.from_numpy(multi, "DNA", "auto", auto_k=5).reduction == "onehot"
    multi_big = rng.integers(0, 4, (5000, 10))
    with warnings.catch_warnings():
        warnings.simplefilter("error", T.PowerWarning)
        assert Dataset.from_numpy(multi_big, "DNA", "auto", auto_k=2).reduction == "onehot"
    assert Dataset.from_numpy(rng.integers(0, 2, (50, 5)), "binary", "auto").reduction == "native"
    with pytest.warns(T.PowerWarning):
        Dataset.from_numpy((rng.random((60, 8)) < 0.1).astype(int), "binary", "auto", auto_k=6)


# ---------------------------------------------------------------------------
# LD decay and power
# ---------------------------------------------------------------------------
def test_ld_decay_detects_markov_decay():
    X, _ = S.binary_ld(2000, 3000, maf=(0.3, 0.5), rho=0.6, seed=0)
    ld = T.ld_decay(Dataset.from_numpy(X))
    # r^2 at lag h ~ 0.36^h; background 1/2000 => decay around lag 6-8
    assert ld["reached"] and 4 <= ld["decay_length"] <= 15, ld["decay_length"]
    assert ld["r2"][0] > 0.25
    assert ld["lags"][-1] == 2000
    Xi, _ = S.binary_iid(2000, 1000, maf=(0.3, 0.5), seed=1)
    ldi = T.ld_decay(Dataset.from_numpy(Xi))
    assert ldi["decay_length"] <= 2


def test_power_numbers():
    p = T.power(1000, np.full(10, 0.3), k=4, n_tests=10**6)
    from scipy import stats
    assert abs(p["z_threshold"] - stats.norm.isf(0.05 / 2e6)) < 1e-9
    assert abs(p["eps_detectable"] - p["z_threshold"] / np.sqrt(1000)) < 1e-12
    assert abs(p["min_cell_median"] - 1000 * 0.3 ** 4) < 1e-9
    assert not p["underpowered"]
    assert T.power(1000, np.full(10, 0.2), k=5, n_tests=10)["underpowered"]


# ---------------------------------------------------------------------------
# Portfolio
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def small_portfolio():
    X, _ = S.binary_ld(400, 160, maf=(0.2, 0.5), rho=0.4, seed=5)
    ds = Dataset.from_numpy(X)
    pf = T.auto_tune(ds, budget_minutes=0.002, ks=(2, 3, 4), require_power=False)
    return ds, pf


def test_portfolio_counts_equal_engine(small_portfolio):
    ds, pf = small_portfolio
    assert len(pf) >= 3
    fams = {p.family for p in pf}
    assert {"window", "split"} <= fams
    for p in pf:
        topo = p.topology()
        assert p.candidates == topo.count(ds.L, ds.c)
        assert p.rank_space >= p.candidates
        res = hgsse.scan(ds, profile=p, top_k=1)
        assert res.n_evaluated + res.n_skipped_invalid == p.candidates, p.name
        assert res.k == p.k and res.lambda_gc is not None  # profiles request a histogram
        assert p.est_seconds <= pf.budget_seconds


def test_portfolio_counts_with_invalid_columns():
    codes, _ = S.dna_background(300, 60, maf=(0.1, 0.5), rho=0.2, third_allele_rate=0.15, seed=2)
    ds = Dataset.from_numpy(codes, alphabet="DNA", reduction="onehot", min_maf=0.08,
                            compact=False)
    pf = T.auto_tune(ds, budget_minutes=0.002, ks=(2, 3), require_power=False,
                     families=("window", "split"))
    assert len(pf) > 0
    skipped = 0
    for p in pf:
        res = hgsse.scan(ds, profile=p, top_k=1)
        assert res.n_evaluated + res.n_skipped_invalid == p.candidates
        skipped += res.n_skipped_invalid
    assert skipped > 0


def test_portfolio_json_round_trip_and_runnable(small_portfolio, capsys):
    ds, pf = small_portfolio
    s = pf.to_json()
    d = json.loads(s)
    assert {"dataset_summary", "ld", "recommended_profiles"} <= set(d)
    pf2 = T.Portfolio.from_json(s)
    assert pf2.names == pf.names
    assert pf2.to_json() == s
    name = pf.names[0]
    assert pf2[name] == pf[name] or pf2[name].to_dict() == pf[name].to_dict()
    r1 = hgsse.scan(ds, profile=pf[name], top_k=5)
    r2 = hgsse.scan(ds, profile=d["recommended_profiles"][0], top_k=5)      # plain dict
    r3 = hgsse.scan(ds, profile=json.dumps(pf[name].to_dict()), top_k=5)    # JSON string
    for r in (r2, r3):
        np.testing.assert_array_equal(r.hits.rank, r1.hits.rank)
        np.testing.assert_array_equal(r.hits.score, r1.hits.score)
    assert r1.hits.meta["scan_args"]["profile"] == name
    with pytest.raises(KeyError):
        pf["nope"]
    pf.print_summary()
    out = capsys.readouterr().out
    assert "LD decay length" in out and name in out


def test_portfolio_power_filter_and_pareto():
    X, _ = S.binary_ld(300, 200, maf=(0.05, 0.3), rho=0.3, seed=8)
    ds = Dataset.from_numpy(X)
    pf = T.auto_tune(ds, budget_minutes=0.01, ks=(2, 3, 4, 5, 6))
    assert all(not p.underpowered for p in pf)
    assert max(p.k for p in pf) < 5           # k >= 5 fail the minimum-cell check here
    assert any("underpowered" in n for n in pf.notes)
    for grp in {(p.family, tuple(p.params.get("blocks", ()))) for p in pf}:
        # per (family, block shape) Pareto (M8): no profile dominated within its group
        ps = [p for p in pf if (p.family, tuple(p.params.get("blocks", ()))) == grp]
        for a in ps:
            for b in ps:
                if a is b:
                    continue
                assert not (b.k >= a.k and b.span_reach >= a.span_reach
                            and b.eps_detectable <= a.eps_detectable
                            and (b.k > a.k or b.span_reach > a.span_reach
                                 or b.eps_detectable < a.eps_detectable))


def test_throughput_cached():
    r1 = T.throughput(3, M=256)
    t0 = time.perf_counter()
    r2 = T.throughput(3, M=256)
    assert r1 == r2 and time.perf_counter() - t0 < 0.01 and r1 > 0


def test_auto_tune_is_fast_on_M2000_L10000():
    X, _ = S.binary_ld(2000, 10_000, rho=0.5, seed=1)
    ds = Dataset.from_numpy(X)
    t0 = time.perf_counter()
    pf = hgsse.auto_tune(ds, budget_minutes=15)
    dt = time.perf_counter() - t0
    assert dt < 30, dt
    assert len(pf) > 0 and pf.dataset_summary["M"] == 2000
    assert pf.dataset_summary["linkage_decay_length"] == pf.ld["decay_length"]


# ---------------------------------------------------------------------------
# Blueprint §8 API sketch (names adapted: metric alias, null_permutations on a split)
# ---------------------------------------------------------------------------
def test_blueprint_api_sketch_end_to_end(tmp_path):
    seq_matrix, _ = S.dna_background(1000, 300, maf=(0.1, 0.5), rho=0.3,
                                     third_allele_rate=0.05, seed=4, output="chars")
    # 1. Load & bit-pack dataset
    ds = hgsse.Dataset.from_numpy(seq_matrix, alphabet="DNA", reduction="auto", min_maf=0.05,
                                  auto_k=4)
    assert ds.reduction == "major_minor"
    # 2. Pre-flight auto-tuner
    portfolio = hgsse.auto_tune(ds, gpu_budget_minutes=0.02, ks=(2, 3, 4))
    portfolio.print_summary()
    split_names = [n for n in portfolio.names if n.startswith("split")]
    assert split_names
    # 3. Execute a recommended profile
    hits = hgsse.scan(ds, profile=portfolio[split_names[0]], metric="interaction_info",
                      null_permutations=2, top_k=5_000)
    assert hits.metric == "coinfo" and len(hits.hits) > 0
    assert "efdr" in hits.hits.data
    g2_hits = hgsse.scan(ds, profile=portfolio[split_names[0]], top_k=5_000, local_null=True)
    # 4. Export
    path = tmp_path / "hard_gap_atlas.parquet"
    hits.to_parquet(path)
    g2_hits.to_parquet(tmp_path / "g2.parquet")
    tbl, meta = H.read_parquet(path)
    assert tbl.num_rows == len(hits.hits)
    assert meta["scan_args"]["profile"] == split_names[0]
    assert meta["permutation_null"]["n_permutations"] == 2
    _, meta2 = H.read_parquet(tmp_path / "g2.parquet")
    assert meta2["lambda_gc"] is not None and "local_null" in meta2


@pytest.mark.gpu
def test_gpu_throughput_estimate_is_representative():
    # The calibrated GPU rate must be close to the end-to-end rate of a much larger scan
    # (measured on the RTX 4070: real/estimate 0.8-1.1 for k = 3, 4, 5 at M = 1024 and 2000,
    # with and without histogram, against 0.7-24 s scans of 2e9-5e9 candidates). Here the
    # reference scans are ~1e9 candidates; the tolerance is a generous factor 2.5.
    from hgsse.scan import scan_bits
    M = 1024
    t0 = time.perf_counter()
    est = {k: T.throughput(k, M=M, device="cuda", histogram=False) for k in (3, 4, 5)}
    assert time.perf_counter() - t0 < 30
    bits = T._random_bits(M, 250_000, seed=7)
    for k in (3, 4, 5):
        W = T._GPU_W[k]
        r = scan_bits(bits, 1, None, hgsse.Topology.window(k, W), top_k=100, device="cuda")
        real = r.n_evaluated / r.seconds
        assert real / 2.5 <= est[k] <= real * 2.5, (k, est[k], real)
    assert T.throughput(4, M=M, device="cuda", histogram=False) == est[4]  # cached


def test_auto_tune_split_shapes():
    X, _ = S.binary_ld(500, 400, maf=(0.25, 0.5), rho=0.4, seed=3)
    ds = Dataset.from_numpy(X)
    pf = hgsse.auto_tune(ds, budget_minutes=1, ks=(4,), families=("split",),
                         benchmark=False)
    assert len(pf) > 0
    pf22 = hgsse.auto_tune(ds, budget_minutes=1, ks=(4,), families=("split",),
                           benchmark=False, split_shapes=[(2, 2)])
    assert len(pf22) > 0 and all(p.params["blocks"] == [2, 2] for p in pf22)
    for p in pf22:
        assert p.candidates == p.topology().count(ds.L, ds.c)
    with pytest.raises(ValueError):
        hgsse.auto_tune(ds, ks=(4,), families=("split",), benchmark=False,
                        split_shapes=[(4,)])
