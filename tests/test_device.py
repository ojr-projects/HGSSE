"""M7.9: ``device="auto"`` (spec §16.13).

Gates: every row of the capability table (``hgsse.scan.device_capabilities()``) has a test
that ``auto`` picks the expected device and reason, with CUDA available (GPU-marked tests;
the size rule is forced so that the GPU "would be faster") and with it monkeypatched
unavailable (runs everywhere); results under ``auto`` equal those of the device it reports;
the device fields round-trip through Parquet; ``auto_tune(device="auto")`` stores the device
per profile and ``scan(profile=...)`` honours it.
"""

import importlib
import warnings

import numpy as np
import pytest

import hgsse
from hgsse import synth as S
from hgsse.topology import Topology

SCAN = importlib.import_module("hgsse.scan")       # the module (hgsse.scan is the function)
DeviceFallbackWarning = SCAN.DeviceFallbackWarning


def _cuda_ok() -> bool:
    try:
        from hgsse._native import has_cuda
        if not has_cuda():
            return False
    except ImportError:
        return False
    from hgsse.scan_cuda import cuda_usable
    return cuda_usable()


gpu = pytest.mark.gpu


@pytest.fixture(autouse=True)
def _fresh_throughput_cache(monkeypatch):
    """Each test sees an empty tuner throughput cache: a cached measurement from an earlier
    test (e.g. tests/test_tuner.py) would override the size rule these tests exercise."""
    from hgsse import tuner
    monkeypatch.setattr(tuner, "_THROUGHPUT_CACHE", {})


@pytest.fixture
def no_cuda(monkeypatch):
    import hgsse.scan_cuda as sc
    monkeypatch.setattr(sc, "cuda_usable", lambda: False)


@pytest.fixture
def force_gpu_rule(monkeypatch):
    """The size rule says "GPU faster" for every scan (thresholds 0)."""
    t = SCAN.AUTO_GPU_MIN_CANDIDATES
    monkeypatch.setitem(t, "topk", {2: 0.0, "k>=3": 0.0})
    for key in ("histogram", "strata_topk_S4", "strata_histogram"):
        monkeypatch.setitem(t, key, 0.0)


def _ds(seed=0, M=400, L=60):
    rng = np.random.default_rng(seed)
    X = (rng.random((M, L)) < 0.35).astype(np.uint8)
    X[:, 5] ^= X[:, 6] & X[:, 7]               # a planted 3-way term
    return hgsse.Dataset.from_numpy(X, min_maf=0.0)


def _cc_ds(seed=3):
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 4, size=(300, 40))
    codes[rng.random(codes.shape) < 0.1] = -1
    return hgsse.Dataset.from_numpy(codes, "DNA", "major_minor", missing="complete_case")


def _same(a, b, hist=True):
    np.testing.assert_array_equal(a.hits.rank, b.hits.rank)
    np.testing.assert_array_equal(a.hits.score, b.hits.score)
    assert a.n_evaluated == b.n_evaluated and a.n_skipped_invalid == b.n_skipped_invalid
    assert a.n_unidentifiable == b.n_unidentifiable
    if hist and a.histogram is not None:
        np.testing.assert_array_equal(a.histogram, b.histogram)


def _scan_quiet(*args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeviceFallbackWarning)
        return hgsse.scan(*args, **kw)


# Every capability-table row: (row, scan kwargs, dataset factory, expected device with
# CUDA and a forced "GPU faster" rule, reason substring).
LABELS100 = np.arange(400) % 100
ROWS = [
    ("metric=g2", dict(metric="g2"), _ds, "cuda", "large scan"),
    ("metric=coinfo", dict(metric="coinfo"), _ds, "cuda", "large scan"),
    ("metric=parity", dict(metric="parity"), _ds, "cuda", "large scan"),
    ("histogram", dict(histogram=True), _ds, "cuda", "large scan"),
    ("local_null", dict(local_null=dict(region_size=10, span_edges=[2])), _ds, "cuda",
     "large scan"),
    ("local_null", dict(local_null=dict(region_size=10,
                                        span_edges=list(range(1, 33)))), _ds, "cpu",
     "local_null with 32 span edges is CPU-only"),
    ("sample_strata", dict(strata=np.arange(400) % 4, min_stratum_size=5), _ds, "cuda",
     "large scan"),
    ("strata_score", dict(strata=np.arange(400) % 4, min_stratum_size=5,
                          strata_score="sum"), _ds, "cuda", "large scan"),
    ("sample_strata+histogram", dict(strata=np.arange(400) % 4, min_stratum_size=5,
                                     histogram=True), _ds, "cuda", "large scan"),
    ("sample_strata+histogram", dict(strata=LABELS100, min_stratum_size=4,
                                     histogram=True), _ds, "cpu",
     "histogram with 100 counted sample strata is CPU-only"),
    ("complete_case", dict(), _cc_ds, "cpu", "complete_case is CPU-only"),
    ("null=block_permute", dict(null="block_permute", n_permutations=2), _ds, "cuda",
     "large scan"),
    ("path='simple'", dict(path="simple"), _ds, "cpu", "path='simple' is CPU-only"),
    # M9 group contrast
    ("contrast", dict(contrast=np.arange(400) % 2), _ds, "cuda", "large scan"),
    ("contrast+histogram", dict(contrast=np.arange(400) % 2, histogram=True), _ds, "cpu",
     "contrast with a histogram is CPU-only"),
    ("contrast+complete_case", dict(contrast=np.arange(300) % 2), _cc_ds, "cpu",
     "complete_case is CPU-only"),
    # M12 full Tarone count
    ("tarone='full'", dict(tarone="full"), _ds, "cpu", "tarone='full' is CPU-only"),
]
ROW_IDS = [f"{r[0]}-{r[3]}" for r in ROWS]


def _topo(kw):
    if kw.get("null"):
        return Topology.split((2, 1), inner_w=3, gap_min=5)
    return Topology.window(3, 6)


def test_capability_table_rows_are_covered():
    caps = SCAN.device_capabilities()
    covered = {r[0] for r in ROWS} | {"g2_bound_skip=False"}   # scan_bits row below
    assert set(caps) == covered
    for name, row in caps.items():
        assert row["cpu"] in (True, "limited"), name
        assert row["cuda"] in (True, False, "limited") and row["note"]
    # rows the GPU cannot run at all; "limited" rows have a size limit tested below
    assert {n for n, r in caps.items() if r["cuda"] is False} == {
        "complete_case", "null=block_permute", "path='simple'", "g2_bound_skip=False",
        "contrast+histogram", "contrast+complete_case", "tarone='full'"}
    # contrast+histogram: CPU for two groups only (G > 2 has no signed z / fixed df)
    assert {n for n, r in caps.items() if r["cpu"] is not True} == {"contrast+histogram"}
    assert {n for n, r in caps.items() if r["cuda"] == "limited"} == {
        "local_null", "sample_strata+histogram"}


@pytest.mark.parametrize("row", ROWS, ids=ROW_IDS)
def test_auto_without_cuda_picks_cpu(row, no_cuda, force_gpu_rule):
    """Monkeypatched "no CUDA": every row runs on the CPU, reason "cuda unavailable", no
    warning, results equal to an explicit device="cpu" scan."""
    _, kw, make, _, _ = row
    ds = make()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeviceFallbackWarning)
        a = hgsse.scan(ds, _topo(kw), top_k=15, **kw)
    assert (a.device, a.device_requested, a.device_reason) == ("cpu", "auto",
                                                               "cuda unavailable")
    b = hgsse.scan(ds, _topo(kw), top_k=15, device="cpu", **kw)
    assert b.device_reason == "requested" and b.device_requested == "cpu"
    _same(a, b)


@gpu
@pytest.mark.parametrize("row", ROWS, ids=ROW_IDS)
def test_auto_with_cuda_picks_expected_device(row, force_gpu_rule):
    if not _cuda_ok():
        pytest.skip("no CUDA device")
    name, kw, make, dev, reason = row
    ds = make()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        a = hgsse.scan(ds, _topo(kw), top_k=15, **kw)
    fb = [x for x in w if issubclass(x.category, DeviceFallbackWarning)]
    assert a.device == dev, (name, a.device_reason)
    assert reason in a.device_reason and a.device_requested == "auto"
    if dev == "cpu":   # the GPU "would have been faster": one fallback line
        assert len(fb) == 1 and reason in str(fb[0].message)
        assert fb[0].filename == __file__
    else:
        assert not fb
    # results under auto equal those of the reported device
    b = _scan_quiet(ds, _topo(kw), top_k=15, device=dev, **kw)
    _same(a, b)
    if a.local_null is not None:
        np.testing.assert_array_equal(a.extra["strat_histogram"], b.extra["strat_histogram"])


@gpu
def test_unsupported_rows_explicit_cuda_still_raises_or_is_ignored():
    if not _cuda_ok():
        pytest.skip("no CUDA device")
    with pytest.raises(NotImplementedError):
        hgsse.scan(_cc_ds(), Topology.window(3, 6), device="cuda")
    with pytest.raises(NotImplementedError):
        SCAN.scan_bits(_cc_ds().bits, 1, None, Topology.window(3, 6), device="cuda",
                       presence=_cc_ds().presence)
    ds = _ds()
    # explicit cuda + >64 counted strata with a histogram: internal CPU fallback, reported
    with pytest.warns(UserWarning, match="at most 64"):
        r = hgsse.scan(ds, Topology.window(3, 6), strata=LABELS100, min_stratum_size=4,
                       histogram=True, device="cuda")
    assert r.device == "cpu" and r.device_requested == "cuda"
    assert "more than 64 counted strata" in r.device_reason
    # block_permute: the observed scan on the GPU, the replicates on the CPU
    import hgsse.scan_cuda as sc
    calls = []
    orig = sc.scan_bits_cuda

    def spy(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    try:
        sc.scan_bits_cuda = spy
        r = hgsse.scan(ds, Topology.split((2, 1), inner_w=3, gap_min=5), top_k=10,
                       null="block_permute", n_permutations=3, device="cuda")
    finally:
        sc.scan_bits_cuda = orig
    assert len(calls) == 1 and r.device == "cuda" and r.permutation_null is not None


@gpu
def test_scan_bits_rows_and_small_scan_rule():
    if not _cuda_ok():
        pytest.skip("no CUDA device")
    ds = _ds()
    topo = Topology.window(3, 6)
    # real rule: this scan is far below the crossover
    r = SCAN.scan_bits(ds.bits, 1, ds.col_valid, topo, top_k=5)
    assert r.device == "cpu" and r.device_reason.startswith("scan too small for GPU")
    # g2_bound_skip=False is CPU-only; no warning when the GPU would not have won anyway
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeviceFallbackWarning)
        r = SCAN.scan_bits(ds.bits, 1, ds.col_valid, topo, top_k=5, g2_bound_skip=False)
    assert r.device == "cpu" and r.device_reason == "g2_bound_skip=False is CPU-only"


@gpu
def test_scan_bits_rows_forced(force_gpu_rule):
    if not _cuda_ok():
        pytest.skip("no CUDA device")
    ds = _ds()
    topo = Topology.window(3, 6)
    with pytest.warns(DeviceFallbackWarning, match="g2_bound_skip=False is CPU-only"):
        r = SCAN.scan_bits(ds.bits, 1, ds.col_valid, topo, top_k=5, g2_bound_skip=False)
    assert r.device == "cpu"
    r = SCAN.scan_bits(ds.bits, 1, ds.col_valid, topo, top_k=5)
    assert r.device == "cuda" and r.device_requested == "auto"
    _same(r, SCAN.scan_bits(ds.bits, 1, ds.col_valid, topo, top_k=5, device="cuda"))


def test_select_device_rules(monkeypatch, no_cuda):
    assert SCAN.select_device("cpu") == ("cpu", "requested")
    assert SCAN.select_device("cuda") == ("cuda", "requested")
    assert SCAN.select_device("auto", n_candidates=10 ** 12) == ("cpu", "cuda unavailable")
    with pytest.raises(ValueError, match="unknown device"):
        SCAN.select_device("gpu")
    with pytest.raises(ValueError, match="unknown device"):
        hgsse.scan(_ds(), Topology.window(2, 3), device="tpu")
    # the size rule (documented thresholds)
    f = SCAN.gpu_expected_faster
    assert f(10 ** 8, 3, M=1000)[0] and not f(10 ** 5, 3, M=1000)[0]
    assert not f(5 * 10 ** 6, 2, M=1000)[0] and f(5 * 10 ** 6, 3, M=1000)[0]
    assert f(2 * 10 ** 6, 3, M=1000, histogram=True)[0]
    assert f(3 * 10 ** 5, 3, M=1000, sample_strata_counted=32)[0]
    assert not f(3 * 10 ** 5, 3, M=1000, sample_strata_counted=4)[0]
    assert "too small" in f(10, 4, M=10)[1]


def test_cached_throughput_rule(monkeypatch):
    from hgsse import tuner
    cache = tuner._THROUGHPUT_CACHE                  # fresh per test (autouse fixture)
    key = (3, "g2", 500, None, False)
    cache[("cpu",) + key] = 1e8
    cache[("cuda",) + key] = 1e10
    ok, why = SCAN.gpu_expected_faster(10 ** 8, 3, M=500)
    assert ok and why.startswith("cached throughput")
    ok, why = SCAN.gpu_expected_faster(10 ** 5, 3, M=500)       # fixed GPU cost dominates
    assert not ok and why.startswith("cached throughput")
    cache[("cuda",) + key] = 1e7                                 # GPU measured slower
    assert not SCAN.gpu_expected_faster(10 ** 10, 3, M=500)[0]


def test_parquet_metadata_round_trip(tmp_path, no_cuda):
    ds = _ds()
    r = hgsse.scan(ds, Topology.window(3, 6), top_k=5)
    p = tmp_path / "h.parquet"
    r.to_parquet(p)
    _, meta = hgsse.hits.read_parquet(p)
    assert (meta["device"], meta["device_requested"], meta["device_reason"]) == (
        "cpu", "auto", "cuda unavailable")
    assert meta["scan_args"]["device"] == "auto"
    r = hgsse.scan(ds, Topology.window(3, 6), top_k=5, device="cpu")
    r.to_parquet(p)
    _, meta = hgsse.hits.read_parquet(p)
    assert (meta["device"], meta["device_requested"], meta["device_reason"]) == (
        "cpu", "cpu", "requested")


@gpu
def test_parquet_metadata_round_trip_cuda(tmp_path, force_gpu_rule):
    if not _cuda_ok():
        pytest.skip("no CUDA device")
    r = hgsse.scan(_ds(), Topology.window(3, 6), top_k=5)
    p = tmp_path / "h.parquet"
    r.to_parquet(p)
    _, meta = hgsse.hits.read_parquet(p)
    assert meta["device"] == "cuda" and meta["device_requested"] == "auto"
    assert meta["device_reason"].startswith("large scan")
    r = _scan_quiet(_cc_ds(), Topology.window(3, 6), top_k=5)
    r.to_parquet(p)
    _, meta = hgsse.hits.read_parquet(p)
    assert (meta["device"], meta["device_reason"]) == ("cpu", "complete_case is CPU-only")


# ---------------------------------------------------------------------------
# auto_tune(device="auto") and profiles
# ---------------------------------------------------------------------------
def test_auto_tune_without_cuda_stores_cpu(no_cuda):
    X = S.binary_null(300, 200, seed=1)[0] if hasattr(S, "binary_null") else \
        (np.random.default_rng(1).random((300, 200)) < 0.3).astype(np.uint8)
    ds = hgsse.Dataset.from_numpy(X)
    pf = hgsse.auto_tune(ds, budget_minutes=0.01, ks=(2, 3), benchmark=False,
                         require_power=False)
    assert pf.device == "auto" and len(pf) > 0
    assert all(p.device == "cpu" and p.device_reason == "cuda unavailable" for p in pf)
    assert any("cuda unavailable" in n for n in pf.notes)
    p = pf[pf.names[0]]
    r = hgsse.scan(ds, profile=p, top_k=3)
    assert r.device == "cpu" and r.device_reason == "cuda unavailable"
    # JSON round trip keeps the device
    pf2 = hgsse.tuner.Portfolio.from_json(pf.to_json())
    assert [q.device for q in pf2] == [q.device for q in pf]
    assert hgsse.auto_tune(ds, budget_minutes=0.01, ks=(2,), device="cpu",
                           benchmark=False).profiles[0].device == "cpu"
    with pytest.raises(ValueError, match="unknown device"):
        hgsse.auto_tune(ds, device="gpu")


@gpu
def test_auto_tune_profile_device_is_honoured(force_gpu_rule):
    if not _cuda_ok():
        pytest.skip("no CUDA device")
    ds = _ds(L=200)
    pf = hgsse.auto_tune(ds, budget_minutes=0.01, ks=(2, 3), benchmark=False,
                         require_power=False, families=("window",))
    assert all(p.device == "cuda" for p in pf), [(p.device, p.device_reason) for p in pf]
    p = pf[pf.names[0]]
    r = hgsse.scan(ds, profile=p, top_k=3)
    assert r.device == "cuda" and r.device_reason == "profile device (cuda)"
    # an explicit device overrides the profile; a CPU profile stays on the CPU even when the
    # size rule says GPU
    assert hgsse.scan(ds, profile=p, top_k=3, device="cpu").device == "cpu"
    p.device = "cpu"
    r = hgsse.scan(ds, profile=p, top_k=3)
    assert r.device == "cpu" and r.device_reason == "profile device (cpu)"
    # a CPU-only combination still falls back (with the warning, as the profile said cuda)
    p.device = "cuda"
    with pytest.warns(DeviceFallbackWarning):
        r = hgsse.scan(ds, profile=p, top_k=3, path="simple")
    assert r.device == "cpu"


@gpu
def test_auto_tune_benchmarks_both_devices():
    """With a benchmark, each profile takes the device with the smaller estimate (GPU
    estimate includes the fixed per-scan cost) and est_seconds is that estimate."""
    if not _cuda_ok():
        pytest.skip("no CUDA device")
    rng = np.random.default_rng(2)
    ds = hgsse.Dataset.from_numpy((rng.random((256, 4000)) < 0.3).astype(np.uint8))
    pf = hgsse.auto_tune(ds, budget_minutes=0.5, ks=(3,), families=("window",),
                         require_power=False)
    rates = pf.throughput_by_device
    assert set(rates) == {"cpu", "cuda"} and 3 in rates["cuda"]
    for p in pf:
        t_cpu = p.candidates / rates["cpu"][3]
        t_gpu = p.candidates / rates["cuda"][3] + SCAN.AUTO_GPU_OVERHEAD_SECONDS
        assert p.device == ("cuda" if t_gpu < t_cpu else "cpu")
        assert p.est_seconds == pytest.approx(min(t_cpu, t_gpu))
        assert p.device_reason.startswith("tuned:")
    assert "device" in pf.summary()
