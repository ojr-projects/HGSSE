# HGSSE Implementation Plan

This is the working spec. Where it differs from
`hard_gap_sparse_substring_engine_architecture_implementation_plan.md` (the "blueprint"),
this document wins. Section 1 records why.

## 1. Deviations from the blueprint

| # | Blueprint | This plan | Why |
|---|-----------|-----------|-----|
| D1 | Primary score = co-information Σ(−1)^(|T|−1) H(T) | Primary score = log-linear k-way interaction LRT `g2` (§4.2). Co-information kept as descriptive metric `coinfo`. | Co-information is non-zero under plain LD (a 3-site Markov chain scores 0.28 bits; a 50%-strength XOR scores 0.16). G² is χ²₁ under "no k-way interaction" whatever the lower-order structure. |
| D2 | Block-permutation null + eFDR | Analytic χ²₁ p-value for screening, exact conditional p-value for hits, Bonferroni/BH against the exact candidate count, score histogram as empirical null. Permutation null only for multi-block (split) topologies. | No permutation preserves pairwise structure while breaking higher-order structure. |
| D3 | GPU/CPU bit-for-bit identical scores | GPU screens in float32 with a safety margin; survivors are recounted and rescored on CPU in double. Gate: identical integer tables, identical final hit set and scores. | Float log on GPU ≠ libm. |
| D4 | `prefix & ~v` cell construction | Count AND-monomials n_T = popcount(AND of columns in T), recover cells by Möbius inversion. | No complements, so zero padding bits are harmless; lower-order n_T are reusable. |
| D5 | Power floor M/|Σ|^k ≥ 5 | Expected minimum cell from actual allele frequencies, plus detectable effect size at the Bonferroni threshold. | Balanced-cell assumption fails at low MAF. |
| D6 | Missing data not addressed | Explicit ingestion policy. | Alignments contain gaps and ambiguity codes. |
| D7 | Separate window / split / dilated algorithms | One kernel driven by per-block offset-pattern tables (§5). | Simpler; exact candidate counts. |
| D8 | Python bindings last | Bindings in M0; all tests in pytest against a pure-Python oracle. | |
| D9 | `lossless_bitplane` (4^k tables) | Out of scope for v1. | Different kernel and statistic (3^k df). |
| D10 | Parquet via C++ Arrow | Parquet written from Python with pyarrow. | Avoid linking Arrow C++. |

## 2. Repository layout

```
CMakeLists.txt            C++20 core, optional CUDA (HGSSE_CUDA=AUTO|ON|OFF)
pyproject.toml            scikit-build-core + nanobind
scripts/build.sh          one-command dev build into build/, installs _core*.so into python/hgsse/
scripts/test.sh           build + pytest
src/core/                 CPU library (no Python dependency)
  bitmatrix.hpp           packed column store
  topology.{hpp,cpp}      pattern tables, candidate enumeration, exact counts
  counts.hpp              AND-monomial counting, Möbius inversion to cell table
  stats.{hpp,cpp}         g2, coinfo, parity, exact conditional p
  scan_cpu.{hpp,cpp}      OpenMP scan, top-K, histogram
src/cuda/                 GPU scan (same ScanSpec/ScanResult as CPU)
src/bindings/module.cpp   nanobind module hgsse._core
python/hgsse/
  dataset.py              ingestion, alphabet reduction, packing
  reference.py            pure numpy/scipy brute-force oracle (no _core)
  synth.py                synthetic generators
  topology.py             user-facing Topology builders
  scan.py                 scan() front end, Hits
  calibrate.py            p-values, multiple testing, empirical null
  tuner.py                auto_tune()
tests/                    pytest
bench/                    throughput benchmarks
```

Dev environment: `.venv/` (Python 3.12; numpy, scipy, pytest, cmake, ninja, nanobind,
scikit-build-core, pyarrow already installed). CUDA 12.9 at `/usr/local/cuda-12.9`. GPU: RTX 4070.
CPU: Ryzen 7900X (AVX-512 VPOPCNTDQ). Build with `-O3 -march=native`, OpenMP.

## 3. Data model

### 3.1 Loci, channels, columns
- A **locus** is one site of the input alignment that survived filtering. Loci are indexed
  `0..L-1` in input order; `orig_pos[l]` keeps the original column index.
- Each locus has exactly `c` **channels** (uniform): `c = 1` for binary collapses,
  `c = |Σ|` for `onehot`.
- **Column** index = `locus * c + channel`. `col_valid[col]` (uint8) is 0 for channels failing
  the frequency filter; any candidate touching an invalid column is skipped.
- Geometry (W, g_max, inner widths) is always in locus-index units.
- Site filtering: `compact=True` (default) drops loci with no valid channel and renumbers;
  `compact=False` keeps every locus so distances equal original coordinates.

### 3.2 BitMatrix
- `uint64` words, shape `(n_cols, W64)`, column-major by column (each column contiguous),
  64-byte aligned, `W64 = ceil(M/64)` rounded up to a multiple of 8.
- Bit `m % 64` of word `m / 64` is sample `m`. **All padding bits are zero** (invariant; tested).

### 3.3 Ingestion (`hgsse.Dataset`)
- `Dataset.from_numpy(seq, alphabet, reduction, min_maf=0.05, missing="error", compact=True)`.
  `seq` is `(M, N)`: uint8/int codes, or bytes/str characters.
- `alphabet`: `"binary"`, `"DNA"` (ACGT, U≡T), `"protein"` (20 aa), or an explicit symbol list.
- `reduction`: `"native"` (binary input only), `"major_minor"`, `"R/Y"`, `"S/W"`, `"M/K"`,
  `"physicochemical"` (needs `classes=` mapping), `"onehot"`, `"auto"` (resolved by tuner rule §7).
- `missing` (any symbol outside the alphabet, incl. `-`, `N`, `X`): `"error"`, `"major"`
  (impute to the site's major symbol), `"symbol"` (treated as an extra symbol; for binary
  collapses it joins class 1 under `major_minor` and is an error otherwise; for `onehot` it
  is an extra channel), `"drop_site"` (drop loci with missing fraction > `max_missing`, impute rest).
- Frequency filter: a channel is valid iff `min_maf <= freq <= 1 - min_maf`.
- Exposes: `M`, `L`, `c`, `n_cols`, `orig_pos`, `col_valid`, `col_freq`, `channel_labels`,
  `bits` (the packed matrix, zero-copy to `_core`), `unpack()` for tests.

## 4. Counting and statistics

### 4.1 Tables
For a candidate with columns `(v_0..v_{k-1})` ordered by locus:
- `n_T = popcount(AND_{j in T} v_j)` for every `T ⊆ {0..k-1}`, `n_∅ = M`. Index `T` as a bitmask.
- Cell table `c_x`, `x ∈ {0,1}^k` as a bitmask (bit j = value at site j):
  `c_x = Σ_{T ⊇ x} (−1)^{|T|−|x|} n_T` (superset Möbius inversion, in-place, k·2^(k−1) subtractions).
- Counts are exact integers (uint32/int32).

### 4.2 `g2` — log-linear k-way interaction LRT (primary)
- Sign vector `s_x = (−1)^(k − popcount(x))` (the all-ones cell is +1).
- Every table with the same (k−1)-way margins as `c` has the form `m(δ) = c − δ·s`.
  Feasible open interval: `δ ∈ (−min_{s_x=−1} c_x, min_{s_x=+1} c_x)`.
- The no-k-way-interaction MLE is the unique root of
  `f(δ) = Σ_x s_x · ln(c_x − δ s_x) = 0` (f is strictly decreasing on the interval).
- `G² = 2 Σ_{c_x>0} c_x ln(c_x / m_x(δ*))`. Under H0, G² ~ χ²₁.
- Degenerate: if both a +cell and a −cell are zero the interval is empty → `δ* = 0, G² = 0`,
  flag `unidentifiable`.
- Reported: `g2`, `delta` (= δ*, in samples; positive = excess in the all-ones parity class),
  signed score `z = sign(δ*)·sqrt(g2)`.
- CPU reference solver: bracketed Newton with bisection fallback, double, converge δ to 1e-12
  relative to interval width. GPU: float32, fixed small iteration count, used for screening only.
- **Scan score** for metric `g2` is `g2` (two-sided).

### 4.3 `coinfo` — co-information (descriptive)
`I = Σ_{∅≠T⊆S} (−1)^{|T|−1} H(T)` in bits, plug-in entropies, `0·log 0 = 0` exactly (no epsilon).
Scan score is `|I|`. Documented as confounded by lower-order structure.

### 4.4 `parity` — raw Walsh coefficient (fast screen)
`w = (1/M) Σ_x (−1)^{popcount(x)} c_x`; computable as `1 − 2·popcount(XOR of columns)/M`
with one popcount per word. Scan score `|w|`. Documented as confounded by marginal bias.

### 4.5 Exact conditional p-value (hits only)
Support: integer `u` with `c − u·s ≥ 0`. `P(u) ∝ Π_x 1/(c_x − u s_x)!`. Two-sided p = sum of
`P(u)` over `P(u) ≤ P(0)·(1+1e-7)`, computed in log space with `lgamma`; return `log10 p`.

### 4.6 Asymptotic p-value
`log10 p` from χ²₁ survival of `g2`, computed stably for very large `g2`.

## 5. Topology

A **Topology** is an ordered list of blocks. Block `b` has `k_b` sites and a **pattern table**:
an array `(P_b, k_b − 1)` of strictly increasing positive locus offsets from the block anchor.
Consecutive blocks have an outer-gap constraint `gap_min ≤ anchor_{b+1} − last_site_b ≤ gap_max`
(`gap_min ≥ 1`, `gap_max` may be unbounded). Total order `k = Σ k_b ∈ [2, 6]`, at most 3 blocks.

- A candidate is `(anchors a_1<…<a_B, pattern indices p_1..p_B, channel combo q ∈ [0, c^k))`.
  Site loci are `a_b + offsets`; columns are `locus·c + digit_j(q)`.
- Canonical order: lexicographic in `(a_1, p_1, a_2, p_2, …, q)`. Each candidate has a unique
  64-bit rank in this order; ties in score are broken by ascending rank. CPU and GPU must
  agree on this order.
- Because sites are distinct loci by construction, same-locus channel pairs never occur.
- Builders (Python `hgsse.Topology`, pattern generation in C++):
  - `window(k, W, g_max=None)`: one block; all offset sets with last offset ≤ W and each
    adjacent gap ≤ g_max. (Span convention: `i_k − i_1 ≤ W`.)
  - `split(blocks=(2,2), inner_w=20, inner_g_max=None, gap_min=1, gap_max=None)`.
  - `dilated(k, W_local, stride, W_far)`: one block; offsets from the set
    `{1..W_local} ∪ {multiples of stride up to W_far}`.
  - `from_patterns([...], gaps=[...])`: explicit tables.
- `topology.count(L, c)` returns the exact number of in-bounds candidates (before validity
  skipping). Pattern tables above a size limit (default 5·10⁶ rows per block) raise.

## 6. Scan engine

```
ScanSpec:   topology, metric ∈ {g2, coinfo, parity}, top_k, min_score (optional),
            histogram (bool), device ∈ {cpu, cuda}, n_threads
ScanResult: hits (rank, loci[k], columns[k], score), n_evaluated, n_skipped_invalid,
            histogram (signed z for g2; score otherwise), timing, device info
```

- Exact top-K: the `top_k` highest scores with `score ≥ min_score`, ties by ascending rank.
  Output sorted by (score desc, rank asc). Deterministic regardless of thread count or device.
- CPU: OpenMP over outer anchors, per-thread heaps merged at the end. Reuse prefix ANDs where
  it helps. Must be correct first; a simple unoptimised path is kept for cross-checking.
- GPU: tiles of the candidate rank space. Threshold τ is fixed within a tile batch and raised
  between batches to the current K-th best. Kernel appends candidates with
  `score_f32 ≥ τ·(1 − margin)` to a bounded buffer with an overflow flag; on overflow the
  batch is re-run with a higher τ or smaller tiles. Host recounts and rescores survivors with
  the CPU double code, then applies the exact top-K rule. Works for all k ∈ [2,6] and all topologies.
- Histogram: signed z, fixed bins over [−12, 12] plus overflow bins. May be subsampled on GPU
  (deterministic subsample by rank) — the sampling fraction is reported.
- Final hits are annotated in Python (`Hits`): full 2^k table, `g2`, `delta`, `coinfo`,
  `parity`, asymptotic and exact `log10 p`, Bonferroni and BH-adjusted values, loci,
  `orig_pos`, channel labels. `Hits.to_parquet()`, `.to_arrow()`, `.to_pandas()` if available.

## 7. Auto-tuner (`hgsse.auto_tune`)

- Dataset summary: M, L, c, valid columns, MAF distribution, missing rate.
- LD decay: mean r² by lag (sampled anchors, lags up to min(2000, L−1)); decay length = first
  lag where the smoothed curve is within 2 standard errors of the 1/M background.
- Power for a profile: exact candidate count C; Bonferroni z threshold; detectable parity
  strength ε ≈ z_C/√M for balanced cells; expected minimum cell `M·Π min(f, 1−f)` at the
  median and 10th-percentile MAF, flagged if < 5 (configurable).
- Alphabet rule for `reduction="auto"`: native/onehot kept only if the expected minimum cell
  test passes at the requested k; otherwise `major_minor` if sites are effectively biallelic
  (second-allele share of non-major ≥ 0.9 at most sites) else `onehot` with a power warning.
- Throughput: micro-benchmark on the actual device per k (sample-tuples/s), cached.
- Portfolio: enumerate (topology family, k, W, g_max / blocks, inner_w) on a grid, keep
  profiles within the time budget that pass the power check, return the Pareto front over
  (order k, span reach, detectable ε), named. JSON-serialisable; `portfolio["name"]`
  is accepted by `scan(profile=...)`.

## 8. Calibration (`hgsse.calibrate`)

- Per-hit p-values (§4.5, §4.6); Bonferroni and BH using the exact evaluated count from the scan.
- Empirical null from the scan histogram: inflation factor `lambda_gc = median(g2)/0.4549`,
  reported always; optional genomic-control style adjustment of asymptotic p-values.
- Permutation null (`null="block_permute"`): only accepted for multi-block topologies; samples
  are permuted independently per locus segment so that different blocks of any candidate fall
  in independently permuted segments where possible; documented as testing "blocks independent".
- **Local empirical null ("k-twins", site-side):** histograms stratified by region (anchor-locus
  bins), MAF bin (of the candidate's minimum-MAF column) and, where cheap, pattern/geometry
  class, alongside the global histogram. A hit is placed against its own stratum (pooled to
  hundreds–thousands of matched candidates; widen the stratum when too few). This absorbs
  regional inflation and sparse-cell miscalibration of χ²₁ at high k. It calibrates the spread
  of regional inflation, not the bias of one specific tuple.
- **Mixture-inflation test:** using the K-population mixture generator, measure `lambda_gc`
  for k = 2..6 (expectation, untested: inflation worst at k = 2–3, milder at k = 5–6 where
  sparsity dominates) and check the stratified null restores calibration.
- Validation on synthetic nulls: LD-only datasets must yield Bonferroni hits in ≤ 5% of
  datasets (within binomial error) and a flat p-value QQ plot for random candidates.

## 9. Synthetic data (`hgsse.synth`)

- Backgrounds: iid Bernoulli with per-site MAF; LD via a first-order Markov / haplotype-copying
  chain with tunable decay; optional K-population mixture (for inflation tests); DNA variants.
- Plants: pure k-XOR at given loci with strength ε (parity holds with probability (1+ε)/2,
  margins and all lower-order tables preserved); optional non-XOR log-linear interaction with
  given λ.
- Decoys: tight LD cliques (near-duplicate sites) that have large |coinfo| and no k-way interaction.
- Every generator takes a seed and returns ground truth.

## 10. Milestones and gates

**M0 — Scaffold & ingestion.** Build system, BitMatrix, bindings skeleton, Dataset with all
reductions and missing policies. Gate: `scripts/test.sh` green; pack/unpack round-trips;
padding-zero invariant; reductions match a naive numpy implementation.

**M1 — Reference, synthetic data, CPU engine.** `reference.py`, `synth.py`, topology,
counting, stats, CPU scan, bindings.
Gates:
- C++ tables equal oracle tables exactly; `g2`, `delta`, `coinfo`, `parity`, exact p agree
  with the oracle to 1e-9 (relative) on random and degenerate tables, k = 2..6.
- Topology enumeration equals brute-force itertools enumeration (sets and counts) for
  window/g_max/split/dilated on small L, with c = 1 and c = 4.
- CPU scan top-K equals brute-force top-K exactly.
- Planted 3-, 4-, 5-way XORs are the rank-1 hit under `g2` on iid and LD backgrounds.
- Decoy test: on an LD background with decoy cliques and one planted XOR, `g2` ranks the
  plant first and no decoy in the top 10; `coinfo` is shown (and asserted) to rank decoys above it.

**M2 — GPU scan, single-block topologies.** Gates: GPU hit set and scores identical to CPU
for k = 2..6 across metrics on randomized datasets incl. onehot and invalid columns;
overflow path exercised; throughput benchmark recorded in `bench/RESULTS.md`
(sample-tuples/s and evaluations/s at M = 1024 and 4096, k = 3,4,5; CPU and GPU).

**M3 — Multi-block topologies on GPU.** Gates: same identity gate for `2+2`, `3+1`, `1+3`,
`2+2+1`; plant a `2+2` XOR with L = 10 000, M = 1024, inner_w = 15, outer gap 6 000 and
recover it at rank 1 in under 2 minutes on the RTX 4070.

**M4 — Calibration, tuner, export.** Gates: synthetic-null calibration (§8); tuner switches
DNA → `major_minor` at M = 1000, k = 5; candidate counts in portfolios equal engine counts;
Parquet round-trip; end-to-end API sketch from the blueprint runs.

**Pause for real data** — calibration under real LD / population structure, real alignments
with gaps. Do not fetch data; ask the owner. Also ask the owner which reading of their
"k-twins" method matches earlier work: site-side matched control tuples (built in M4 as the
local empirical null) or sample-side matched samples (stratified G²: fit the no-k-way model
within each sample stratum by ANDing a stratum mask into each count, then combine; cost scales
with strata and splits cells, and split topologies have no single local background). Do not
build the sample-side version before that answer. Anchored scans are not a feature: no
"anchor column" topology.

**M5 — Docs & polish.** README, API docs, examples, statistical notes (what `g2` does and
does not mean; population-structure caveat; hit clumping left to downstream tools).

## 11. Working rules for implementation agents

- Do not commit or push; the orchestrator does that after review.
- Stay inside the files assigned to you. If an interface in this document must change, say
  so in your final report rather than silently diverging.
- Never fetch external datasets. Synthetic data only.
- Tests must be deterministic (seeded) and the default suite must run in under ~2 minutes;
  mark longer ones `@pytest.mark.slow` and GPU ones `@pytest.mark.gpu` (auto-skipped without CUDA).
- Report failures and shortcuts honestly, with the failing output.

## 12. Conventions fixed during M0 (binding on later milestones)

The pure-Python oracle `python/hgsse/reference.py` is the executable definition of these; its
docstrings are authoritative where this section is terse.

- **Pattern order:** rows of a block's pattern table are in lexicographic order of offset tuples.
  A window's `g_max` also bounds the gap from the anchor to the first offset.
- **Rank:** full mixed-radix product space with holes. Digits, most significant first:
  `a_1 ∈ [0,L)`, `p_1 ∈ [0,P_1)`, then per block b ≥ 2: gap index `g_b ∈ [0,G_b)` and
  `p_b ∈ [0,P_b)`, then `q ∈ [0,c^k)`. `a_b = last_site_{b−1} + gap_min_b + g_b`,
  `G_b = min(gap_max ?? L−1, L−1) − gap_min_b + 1`. A rank is a hole iff its last site ≥ L.
  Rank spaces ≥ 2^63 are rejected.
- **Channel digits:** `digit_j(q) = (q // c^(k−1−j)) % c` (site 0 most significant).
- **G² form:** `2·Σ[c·ln(c/m) − c + m]` (termwise non-negative; zero cells contribute `m`).
- **Sign classes:** `g2` uses `s_x = (−1)^(k − popcount x)` (all-ones cell is +1); `parity` uses
  `(−1)^(popcount x)`. These differ for odd k.
- **Histogram:** 482 bins; `i = floor((v + 12.0) * 20.0)`; `i < 0` → bin 0, `i ≥ 480` → bin 481,
  else bin `i + 1`. Value is signed z for `g2`, the score for other metrics (coarse for those;
  known limitation).
- **`reduction="auto"` hook:** `hgsse.tuner.choose_reduction(*, alphabet, counts, n_missing, M, k) -> str`.
- **Planted XORs** modify one target site; LD neighbours of that site can carry a weaker echo of
  the signal, so "rank 1" gates must not also demand a clean null elsewhere.

## 13. Findings and decisions from M4

- **Sparse cells:** the χ²₁ p-value is anti-conservative when cells are sparse (k=4, M=500,
  MAF .05–.5: 7.1% rejections at nominal 5%; k=5: 12.1%). The exact conditional p-value
  controls it (conservatively); the local null with 95th-percentile lambda lands near nominal.
- **Local-null default** rescales g2 by the stratum's 95th-percentile lambda, not the median:
  sparse tables inflate the median more than the tail, so median rescaling over-corrects.
  `lambda_gc` itself remains the median.
- **Unidentifiable tables** (g2 = 0 by convention) are excluded from `lambda_gc` and the local null.
- **Population structure:** under a 2-population mixture inflation is overwhelmingly a k=2
  effect (lambda 16 at Fst 0.2), mild at k=3–4 (1.1–1.3) and mixed with sparsity at k=5–6.
  The site-side local null restores the bulk rate but **not** the Bonferroni tail (false
  positives in 87–100% of structured datasets at k=2–3, high Fst). Only sample-side
  stratification can address that; it is parked at the real-data pause.
- **BH on the retained tail** is exact only for g2 scans with asymptotic p; otherwise it is an
  upper bound and flagged `bh_exact = False`.
- **`reduction="auto"`:** strictly biallelic data always gets `major_minor` (lossless there).
- **Tuner** takes the Pareto front within each topology family.

## 14. Status (end of M5)

**Done.**
- M0–M1: scaffold, ingestion (all reductions and missing policies), pure-Python oracle,
  synthetic generators, topology, counting, statistics, OpenMP CPU scan; all gates met.
- M2–M3: CUDA scan for k = 2..6, every metric, single- and multi-block topologies, with
  the CPU-identity gate; 2+2 recovery gate at L = 10 000 in ~3 s (bench/RESULTS.md).
- M4: calibration (asymptotic / exact p, Bonferroni, BH on the retained tail, lambda_gc,
  stratified local null, block-permutation null), tuner, annotated hits, Parquet; findings in §13.
- M5: README.md, docs/STATISTICS.md, docs/API.md, examples/ (quickstart, split_long_range),
  tests/test_examples.py. Loose ends closed:
  - The GPU reports `n_unidentifiable` exactly (equal to the CPU's, overflowed launches
    excluded), so `lambda_gc` from a GPU g2 histogram excludes unidentifiable tables as on the CPU.
  - The tuner's GPU throughput calibration warms up the device and times a ~0.5 s scan;
    estimates are within 0.8–1.1x of 2–24 s scans for k = 3, 4, 5 at M = 1024 and 2000
    (the old one gave 5.8e8 at k = 4, M = 2000 with histogram where 9.9e8 is real).
  - `local_null=True` works on `device="cuda"`: the stratified histogram is computed in
    separate kernel instantiations (stratum indices exact, bins approximate like the global
    g2 histogram). Kernels without it are instruction-identical to before (SASS compared);
    k = 4, M = 1024 g2 top-K 3.7e9 evals/s before and after; with the stratified histogram
    9.6e8 vs 1.04e9 for the plain histogram.
  - `auto_tune(..., split_shapes=...)`: the per-family Pareto front is shape-blind, so 2+2
    profiles are always dominated by 1+3 / 3+1 of equal reach; this option restricts shapes.

**Open.**
- coinfo on the GPU is FP64-bound (~1e9 evals/s at k = 4); a float pre-screen with a
  proven error bound was not implemented.
- k >= 5 kernels are limited by register pressure; k = 6 spills.
- g2 with histogram (needed for lambda_gc and the local null) is 3.6x / 5.3x slower than
  g2 top-K at k = 4 / 5 on the GPU (full float solve per candidate).
- Bit-plane 4^k (lossless multi-allelic) mode: out of scope for v1 (D9).
- Sample-side stratification (the second reading of "k-twins"): pending the owner's answer
  at the real-data pause; not built. The site-side local null does not control the
  Bonferroni tail under population structure (§13).
- `null="block_permute"` replicates always run on the CPU.
- The tuner's GPU rate is measured on a wide window; narrow windows (few patterns per
  anchor) run slower than estimated on the GPU.
- Real-data validation (LD, structure, alignments with gaps): pending; not started.

## 15. M6 — Sample-side deconfounder (owner decision, supersedes the "parked" status)

Opt-in `scan(..., strata=<int label per sample>)`. Site-side twins remain; the two are
complementary (twins: regional site effects; strata: sample structure). One statistical
primitive in the engine; how strata are derived lives outside it.

### 15.1 Statistic
For stratum h with table `c^h`, every table sharing its (k−1)-way margins is `c^h − δ_h·s`.
Let `f_h(δ) = Σ_x s_x ln(c^h_x − δ s_x)` (strictly decreasing on the feasible interval).
- **Per-stratum null fit:** `δ_h(0)` = root of `f_h = 0`; `G²_h` as in §4.2.
- **`g2_sum` = Σ_h G²_h**, df = number of informative strata.
- **Common effect (`g2_common`, default ranking score, 1 df):** all lower-order terms free per
  stratum, one shared top-order contrast θ. For given θ each stratum's fit is the root
  `δ_h(θ)` of `f_h(δ) = θ`; the MLE `θ̂` is the unique root of `Σ_h δ_h(θ) = 0`
  (`dδ_h/dθ = 1/f_h'(δ_h) = −1/Σ_x 1/m^h_x`).
  `g2_het = Σ_h dev(c^h ‖ m^h(θ̂))`, `g2_common = g2_sum − g2_het ≥ 0`, signed z by sign of θ̂.
- **Heterogeneity:** `g2_het`, df = informative strata − 1.
- A stratum is **uninformative** if unidentifiable (a +cell and a −cell both zero) or below
  `min_stratum_size`; it contributes nothing. Report `n_informative` per hit; candidates with
  none score 0 and are counted (`n_unidentifiable`).
- **Exact conditional p (hits):** conditional on every stratum's (k−1)-margins, the statistic
  `T = Σ_h u_h` (integer shift along s per stratum) has the convolution of the per-stratum
  1-D distributions of §4.5; two-sided p sums `P(t) ≤ P(t_obs)(1+1e-7)`.
- Ranking by `g2_sum` is by p-value (candidate-dependent df).

### 15.2 Implementation
- Equivalent to ANDing stratum masks but cheaper: samples are **reordered so each stratum is
  a contiguous, word-aligned range** of the packed matrix (zero padding between strata), so
  per-stratum AND-monomial counts are popcounts over word ranges; no extra popcounts.
  The engine receives word offsets and sizes per stratum.
- Screening bound: `g2_common ≤ g2_sum ≤ Σ_h bound_h`.
- With `strata` unset: results bit-identical to before and zero cost (GPU throughput checked
  before/after).
- Order: oracle (`reference.py`) → CPU → CUDA, same identity gates. Histogram, `lambda_gc`,
  local null, twins, annotated Hits/Parquet work with strata; `block_permute` permutes within strata.

### 15.3 Around the engine (Python)
- Strata helpers: from labels; from principal components of the packed matrix (binned or
  clustered, tunable); from clade cuts for alignments (identity clustering). Direct labels accepted.
- Two-stage hook: fast scan, then an optional user-supplied model-based correction on survivors
  (continuous ancestry, phylogeny, relatedness, weights). Clean extension point, documented;
  built only if cheap.
- Diagnostics: inflation by order k with and without strata, next to the twins contrast.

### 15.4 Gates
- Synthetic 2-population mixture (where the site-side local null left 87–100% of datasets with
  a Bonferroni false positive at k=2–3): true labels as strata → family-wise rate ≈ 5%.
- Power cost on planted signals with/without strata, k=2..5, both combine rules, signal in
  all strata vs one.
- Real data (read-only, provided sets): 1000 Genomes pooled with super-population strata vs
  single-ancestry subsets on identical SNPs; PC strata vs label strata; clade strata on one or
  two protein alignments. Added to the validation suite and write-up.
- State where stratification does not fix the problem. Settle from data whether structure
  inflation is mainly a k=2–3 problem and recommend accordingly.

### 15.5 Documentation caveats
Stratification costs power (cells split; severe at k=5–6) and is pure loss in unstructured
data; never stratify on something downstream of the interaction; clade strata only partly
address phylogeny; duplicates/relatedness need deduplication; selection on a phenotype is not
a confounder in this sense.
